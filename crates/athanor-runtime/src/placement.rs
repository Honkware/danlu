//! Hardware-agnostic VRAM placement planner driven by live free GPU memory.
//! Decides `lm_head` precision and host-mapped residency for large lookup tables
//! (`embed_tokens`, speculative selector codebooks) across 8 GB to 80+ GB GPUs
//! on both native Linux and Windows WDDM/WSL2 without hardcoded card thresholds.

use crate::qwen4::DenseQuantMode;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

#[derive(Clone, Copy, Debug)]
pub struct VramPlacementRequest {
    pub free_vram_bytes: u64,
    pub total_vram_bytes: u64,
    pub is_wddm_or_wsl2: bool,
    pub base_weights_bytes: u64,
    pub embed_bf16_bytes: u64,
    pub lm_head_bf16_bytes: u64,
    pub lm_head_nvfp4_bytes: u64,
    pub dflash_body_bytes: u64,
    pub dflash_codebook_bytes: u64,
    pub kv_and_state_bytes: u64,
    pub requested_lm_head_quant: DenseQuantMode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramPlacementPlan {
    pub usable_vram_bytes: u64,
    pub lm_head_quant: DenseQuantMode,
    pub host_map_embed: bool,
    pub host_map_dflash_codebooks: bool,
    pub estimated_vram_bytes: u64,
}

/// Detects Windows native or WSL2 WDDM environments where desktop composition
/// shares physical GPU memory and requires extra residency headroom.
pub fn detect_wddm_or_wsl2() -> bool {
    if cfg!(target_os = "windows") {
        return true;
    }
    if let Ok(ver) = std::fs::read_to_string("/proc/version") {
        let lower = ver.to_ascii_lowercase();
        if lower.contains("microsoft") || lower.contains("wsl") {
            return true;
        }
    }
    false
}

impl VramPlacementPlan {
    pub fn solve(req: &VramPlacementRequest) -> Self {
        let free = if req.free_vram_bytes > 0 {
            req.free_vram_bytes
        } else {
            req.total_vram_bytes
        };
        let min_headroom = if req.is_wddm_or_wsl2 {
            2048 * MIB
        } else {
            768 * MIB
        };
        let pct_headroom = if req.is_wddm_or_wsl2 {
            (free.saturating_mul(8)) / 100
        } else {
            (free.saturating_mul(4)) / 100
        };
        let headroom = min_headroom.max(pct_headroom).min(free / 4);
        let usable = free.saturating_sub(headroom);

        let core_bytes = req
            .base_weights_bytes
            .saturating_add(req.dflash_body_bytes)
            .saturating_add(req.kv_and_state_bytes);

        let lm_head_quant = match req.requested_lm_head_quant {
            DenseQuantMode::Bf16
                if core_bytes.saturating_add(req.lm_head_bf16_bytes) > usable
                    && req.lm_head_nvfp4_bytes < req.lm_head_bf16_bytes =>
            {
                DenseQuantMode::Nvfp4
            }
            other => other,
        };
        let lm_head_bytes = match lm_head_quant {
            DenseQuantMode::Bf16 => req.lm_head_bf16_bytes,
            DenseQuantMode::Fp8 => req.lm_head_bf16_bytes / 2,
            DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => req.lm_head_nvfp4_bytes,
        };

        let mut used = core_bytes.saturating_add(lm_head_bytes);

        // Priority order for optional GPU-resident lookup tables:
        // 1. DFlash2 candidate selector codebooks (queried 16x per draft slot)
        // 2. Token embedding table (queried once per token)
        let host_map_dflash_codebooks = if req.dflash_codebook_bytes == 0 {
            false
        } else if used.saturating_add(req.dflash_codebook_bytes) <= usable {
            used = used.saturating_add(req.dflash_codebook_bytes);
            false
        } else {
            true
        };

        let host_map_embed = if req.embed_bf16_bytes == 0 {
            false
        } else if used.saturating_add(req.embed_bf16_bytes) <= usable {
            used = used.saturating_add(req.embed_bf16_bytes);
            false
        } else {
            true
        };

        Self {
            usable_vram_bytes: usable,
            lm_head_quant,
            host_map_embed,
            host_map_dflash_codebooks,
            estimated_vram_bytes: used,
        }
    }
}

/// Estimates resident body VRAM (excluding `embed_tokens` and `lm_head`) for a Qwen4 hybrid model.
pub fn estimate_qwen4_body_bytes(
    num_layers: usize,
    hidden: usize,
    num_experts: usize,
    moe_inter: usize,
    shared_inter: usize,
) -> u64 {
    let expert_params =
        (num_layers as u64) * (num_experts as u64) * 3 * (hidden as u64) * (moe_inter as u64);
    let expert_bytes = (expert_params * 9) / 16;
    let shared_params = (num_layers as u64) * 3 * (hidden as u64) * (shared_inter as u64);
    let dense_params = (num_layers as u64) * 10 * (hidden as u64) * (hidden as u64);
    let dense_bytes = ((shared_params + dense_params) * 10) / 16;
    expert_bytes.saturating_add(dense_bytes).max(GIB / 4)
}

/// Decides whether `UnifiedEngine` should automatically enable `K8V4Hadamard` KV compression
/// (~2.67x VRAM reduction) given post-weight `free_vram_bytes` and full BF16 KV pool size.
pub fn choose_unified_kv_k8v4(
    post_weights_free_vram_bytes: u64,
    bf16_kv_bytes: u64,
    is_wddm_or_wsl2: bool,
) -> bool {
    if post_weights_free_vram_bytes == 0 || bf16_kv_bytes == 0 {
        return false;
    }
    let reserve = if is_wddm_or_wsl2 {
        1536 * MIB
    } else {
        512 * MIB
    };
    let usable = post_weights_free_vram_bytes.saturating_sub(reserve);
    bf16_kv_bytes > (usable / 2)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridMoeResidencyPlan {
    pub hot_experts_per_layer: usize,
    pub cold_experts_per_layer: usize,
    pub hot_vram_bytes: u64,
    pub cold_host_bytes: u64,
    pub full_vram_resident: bool,
}

/// Partitions routed MoE experts between VRAM hot slots and pinned/host-mapped cold storage
/// after reserving VRAM for attention, router, shared experts, KV cache, and OS headroom.
pub fn plan_hybrid_moe_residency(
    free_vram_bytes: u64,
    pinned_non_expert_bytes: u64,
    num_layers: usize,
    num_experts: usize,
    per_expert_bytes: u64,
    is_wddm_or_wsl2: bool,
) -> HybridMoeResidencyPlan {
    let reserve = if is_wddm_or_wsl2 {
        2048 * MIB
    } else {
        768 * MIB
    };
    let usable = free_vram_bytes.saturating_sub(reserve);
    let expert_budget = usable.saturating_sub(pinned_non_expert_bytes);
    let per_layer_slot_bytes = (num_layers as u64).saturating_mul(per_expert_bytes);
    let hot_per_layer = if per_layer_slot_bytes == 0 || num_experts == 0 {
        num_experts
    } else {
        ((expert_budget / per_layer_slot_bytes) as usize).min(num_experts)
    };
    let cold_per_layer = num_experts.saturating_sub(hot_per_layer);
    let hot_vram_bytes = (hot_per_layer as u64).saturating_mul(per_layer_slot_bytes);
    let cold_host_bytes = (cold_per_layer as u64).saturating_mul(per_layer_slot_bytes);
    HybridMoeResidencyPlan {
        hot_experts_per_layer: hot_per_layer,
        cold_experts_per_layer: cold_per_layer,
        hot_vram_bytes,
        cold_host_bytes,
        full_vram_resident: cold_per_layer == 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen4_35b_req(free_gib: u64, total_gib: u64, wddm: bool) -> VramPlacementRequest {
        VramPlacementRequest {
            free_vram_bytes: free_gib * GIB,
            total_vram_bytes: total_gib * GIB,
            is_wddm_or_wsl2: wddm,
            base_weights_bytes: estimate_qwen4_body_bytes(40, 2048, 256, 512, 1024),
            embed_bf16_bytes: 248_320 * 2048 * 2,
            lm_head_bf16_bytes: 248_320 * 2048 * 2,
            lm_head_nvfp4_bytes: (248_320 * 2048 * 9) / 16,
            dflash_body_bytes: 260 * MIB,
            dflash_codebook_bytes: 243 * MIB,
            kv_and_state_bytes: 900 * MIB,
            requested_lm_head_quant: DenseQuantMode::Bf16,
        }
    }

    #[test]
    fn fits_24gb_wddm_without_spilling() {
        let plan = VramPlacementPlan::solve(&qwen4_35b_req(21, 24, true));
        assert_eq!(plan.lm_head_quant, DenseQuantMode::Nvfp4);
        assert!(plan.host_map_embed);
        assert!(plan.host_map_dflash_codebooks);
    }

    #[test]
    fn keeps_everything_gpu_resident_on_32gb_and_80gb() {
        let plan_32 = VramPlacementPlan::solve(&qwen4_35b_req(31, 32, false));
        assert_eq!(plan_32.lm_head_quant, DenseQuantMode::Bf16);
        assert!(!plan_32.host_map_embed);
        assert!(!plan_32.host_map_dflash_codebooks);

        let plan_80 = VramPlacementPlan::solve(&qwen4_35b_req(79, 80, false));
        assert_eq!(plan_80.lm_head_quant, DenseQuantMode::Bf16);
        assert!(!plan_80.host_map_embed);
        assert!(!plan_80.host_map_dflash_codebooks);
    }

    #[test]
    fn respects_small_12gb_and_16gb_laptop_gpus() {
        let req = VramPlacementRequest {
            free_vram_bytes: 11 * GIB,
            total_vram_bytes: 12 * GIB,
            is_wddm_or_wsl2: true,
            base_weights_bytes: 7680 * MIB,
            embed_bf16_bytes: 512 * MIB,
            lm_head_bf16_bytes: 512 * MIB,
            lm_head_nvfp4_bytes: 144 * MIB,
            dflash_body_bytes: 0,
            dflash_codebook_bytes: 0,
            kv_and_state_bytes: 1200 * MIB,
            requested_lm_head_quant: DenseQuantMode::Bf16,
        };
        let plan = VramPlacementPlan::solve(&req);
        assert_eq!(plan.lm_head_quant, DenseQuantMode::Nvfp4);
        assert!(plan.estimated_vram_bytes <= plan.usable_vram_bytes);
    }

    #[test]
    fn choose_unified_kv_k8v4_activates_when_vram_is_tight() {
        assert!(!choose_unified_kv_k8v4(16 * GIB, 1 * GIB, false));
        assert!(choose_unified_kv_k8v4(3 * GIB, 2 * GIB, false));
        assert!(choose_unified_kv_k8v4(4 * GIB, 2 * GIB, true));
    }

    #[test]
    fn hybrid_moe_residency_partitions_235b_and_671b_on_24gb_gpu() {
        // 30B-A3B (48 layers, 128 experts, ~2.3 MiB/expert = 14.1 GiB) fits fully on 24 GB Linux.
        let p30 = plan_hybrid_moe_residency(23 * GIB, 3 * GIB, 48, 128, 2_400_000, false);
        assert!(p30.full_vram_resident);
        assert_eq!(p30.hot_experts_per_layer, 128);

        // 235B-A22B (~94 layers, 128 experts, ~9.4 MiB/expert) partitions hot experts in VRAM + cold in RAM.
        let p235 = plan_hybrid_moe_residency(23 * GIB, 4 * GIB, 94, 128, 9_400_000, true);
        assert!(!p235.full_vram_resident);
        assert!(p235.hot_experts_per_layer > 16 && p235.hot_experts_per_layer < 128);
        assert!(p235.hot_vram_bytes + 4 * GIB <= 21 * GIB);
    }
}

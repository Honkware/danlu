pub mod forward;
pub mod kv_cache;
pub mod mla;
pub mod moe_cache;
pub mod mtp;
pub mod quest;
pub mod weights;

use crate::qwen4::DenseQuantMode;
use danlu_ir::model::ModelConfig;
use danlu_quant::ptx::build_all_unified_modules;
use danlu_quant::{CudaDriverContext, CudaFunction, CudaModule, PtxTarget, QuantError};
use std::collections::HashMap;
use std::path::PathBuf;

pub use forward::UnifiedEngine;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UnifiedQuantPref {
    #[default]
    Auto,
    Bf16,
    Fp8,
    Nvfp4,
}

impl UnifiedQuantPref {
    pub fn parse_str(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            "nvfp4" | "fp4" => Ok(Self::Nvfp4),
            other => Err(format!(
                "invalid quant mode '{other}': expected auto, bf16, fp8, or nvfp4"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UnifiedKvCacheMode {
    #[default]
    Auto,
    Bf16,
    K8V4Hadamard,
    Tq5,
    Tq6,
}

impl UnifiedKvCacheMode {
    pub fn parse_str(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "bf16" => Ok(Self::Bf16),
            "k8v4" | "k8v4_hadamard" | "k8v4-hadamard" => Ok(Self::K8V4Hadamard),
            "tq5" | "tq-5" => Ok(Self::Tq5),
            "tq6" | "tq-6" => Ok(Self::Tq6),
            other => Err(format!(
                "invalid unified kv cache mode '{other}': expected auto, bf16, k8v4, tq5, or tq6"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bf16 => "bf16",
            Self::K8V4Hadamard => "k8v4",
            Self::Tq5 => "tq5",
            Self::Tq6 => "tq6",
        }
    }

    pub const fn tq_bits(self) -> Option<u32> {
        match self {
            Self::Tq5 => Some(5),
            Self::Tq6 => Some(6),
            _ => None,
        }
    }

    /// Resolves effective KV cache mode for `cfg`, falling back to `Bf16` if any
    /// attention layer has an unsupported `head_dim`.
    pub fn resolve_for_config(self, cfg: &ModelConfig) -> Self {
        match self {
            Self::Bf16 | Self::Auto => Self::Bf16,
            Self::K8V4Hadamard => {
                let all_hd128 = (0..cfg.num_layers as usize).all(|l| {
                    matches!(
                        cfg.layer_kinds.get(l),
                        Some(danlu_ir::model::LayerKind::GatedDeltaNet { .. })
                    ) || cfg.layer_attn_spec(l).head_dim == 128
                });
                if all_hd128 {
                    Self::K8V4Hadamard
                } else {
                    Self::Bf16
                }
            }
            Self::Tq5 | Self::Tq6 => {
                let all_tq_ok = (0..cfg.num_layers as usize).all(|l| {
                    matches!(
                        cfg.layer_kinds.get(l),
                        Some(danlu_ir::model::LayerKind::GatedDeltaNet { .. })
                    ) || danlu_quant::tq_supported_head_dim(cfg.layer_attn_spec(l).head_dim as usize)
                });
                if all_tq_ok {
                    self
                } else {
                    Self::Bf16
                }
            }
        }
    }

    /// Resolves `Auto` for Metal unified memory budget: keeps `Bf16` when it fits,
    /// otherwise promotes to `Tq6` if supported by layer head dimensions.
    pub fn resolve_for_metal_budget(
        self,
        cfg: &ModelConfig,
        desired_tokens: usize,
        available_kv_bytes: u64,
    ) -> Self {
        match self {
            Self::Auto => {
                let bf16_bytes = estimate_kv_cache_bytes(cfg, desired_tokens);
                if available_kv_bytes > 0 && bf16_bytes > available_kv_bytes {
                    let tq6 = Self::Tq6.resolve_for_config(cfg);
                    if tq6 == Self::Tq6 {
                        return Self::Tq6;
                    }
                }
                Self::Bf16
            }
            other => other.resolve_for_config(cfg),
        }
    }

    /// Resolves `Auto` against post-weight free VRAM using `choose_unified_kv_k8v4`.
    pub fn resolve_with_vram(
        self,
        cfg: &ModelConfig,
        total_pages: usize,
        post_weights_free_vram_bytes: u64,
    ) -> Self {
        match self {
            Self::Bf16 => Self::Bf16,
            Self::K8V4Hadamard | Self::Tq5 | Self::Tq6 => self.resolve_for_config(cfg),
            Self::Auto => {
                let total_tokens = total_pages * crate::unified::kv_cache::UNIFIED_KV_PAGE_TOKENS;
                let bf16_kv_bytes = estimate_kv_cache_bytes(cfg, total_tokens);
                if crate::placement::choose_unified_kv_k8v4(
                    post_weights_free_vram_bytes,
                    bf16_kv_bytes,
                    crate::placement::detect_wddm_or_wsl2(),
                ) {
                    let k8v4 = Self::K8V4Hadamard.resolve_for_config(cfg);
                    if k8v4 == Self::K8V4Hadamard {
                        k8v4
                    } else {
                        Self::Tq6.resolve_for_config(cfg)
                    }
                } else {
                    Self::Bf16
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct UnifiedOptions {
    pub device_ordinal: i32,
    pub max_seq_len: usize,
    pub max_slots: usize,
    pub quant: UnifiedQuantPref,
    pub kv_cache: UnifiedKvCacheMode,
    pub use_graphs: bool,
    pub use_pdl: bool,
    pub memory_budget_bytes: Option<u64>,
    pub spec_enabled: bool,
    pub companion_mtp_path: Option<PathBuf>,
    pub dflash_dir: Option<PathBuf>,
}

impl Default for UnifiedOptions {
    fn default() -> Self {
        Self {
            device_ordinal: 0,
            max_seq_len: 8192,
            max_slots: 4,
            quant: UnifiedQuantPref::Auto,
            kv_cache: UnifiedKvCacheMode::Bf16,
            use_graphs: true,
            use_pdl: true,
            memory_budget_bytes: None,
            spec_enabled: true,
            companion_mtp_path: None,
            dflash_dir: None,
        }
    }
}

pub fn resolve_memory_budget_bytes(
    opt_bytes: Option<u64>,
    env_gib_raw: Option<&str>,
    default_device_bytes: u64,
    default_pct: u64,
) -> Option<u64> {
    if let Some(explicit) = opt_bytes {
        return (explicit > 0).then_some(explicit);
    }
    if let Some(raw) = env_gib_raw
        && let Ok(gib) = raw.trim().parse::<f64>()
        && gib.is_finite()
    {
        if gib <= 0.0 {
            return None;
        }
        return Some((gib * 1024.0 * 1024.0 * 1024.0) as u64);
    }
    (default_device_bytes > 0).then(|| default_device_bytes.saturating_mul(default_pct) / 100)
}

/// Gates CUDA Programmatic Dependent Launch (`PDL`) by architecture (`sm_90+`),
/// SM count, batch regime (`t_count`), and grid CTA count (`ninfer#2855890`).
#[inline]
pub fn should_enable_pdl(
    use_pdl: bool,
    cc_major: i32,
    sm_count: u32,
    t_count: usize,
    num_ctas: u32,
) -> bool {
    if !use_pdl || cc_major < 9 {
        return false;
    }
    let sms = sm_count.max(1);
    if t_count <= 4 {
        num_ctas <= sms.saturating_mul(6)
    } else if t_count < 16 {
        num_ctas <= sms.saturating_mul(2)
    } else {
        false
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureCalibratedKvPlan {
    pub max_pages: usize,
    pub capture_overhead_bytes: usize,
    pub kv_budget_bytes: u64,
}

/// Solves paged KV capacity after subtracting measured CUDA Graph capture overhead
/// (`ninfer` capture-calibrated solver) and safety headroom from post-weight free VRAM.
pub fn solve_capture_calibrated_kv_pages(
    post_weights_free_vram_bytes: u64,
    memory_budget_bytes: Option<u64>,
    used_before_kv_bytes: u64,
    capture_overhead_bytes: u64,
    per_page_bytes: u64,
    desired_pages: usize,
    is_wddm_or_wsl2: bool,
) -> CaptureCalibratedKvPlan {
    let safety_floor = if is_wddm_or_wsl2 {
        512u64 << 20
    } else {
        256u64 << 20
    };
    let ten_pct = post_weights_free_vram_bytes / 10;
    let reserve = safety_floor.min(ten_pct.max(32u64 << 20));
    let mut avail = post_weights_free_vram_bytes
        .saturating_sub(reserve)
        .saturating_sub(capture_overhead_bytes);
    if let Some(budget) = memory_budget_bytes {
        let budget_avail = budget
            .saturating_sub(used_before_kv_bytes)
            .saturating_sub(capture_overhead_bytes);
        avail = avail.min(budget_avail);
    }
    let page_sz = per_page_bytes.max(1);
    let max_fit = (avail / page_sz) as usize;
    let max_pages = if desired_pages == 0 {
        0
    } else {
        max_fit.min(desired_pages).max(1)
    };
    CaptureCalibratedKvPlan {
        max_pages,
        capture_overhead_bytes: capture_overhead_bytes as usize,
        kv_budget_bytes: avail,
    }
}

impl UnifiedOptions {
    pub fn effective_memory_budget_bytes(&self, default_device_bytes: u64, default_pct: u64) -> Option<u64> {
        let env_raw = std::env::var("DANLU_MEM_BUDGET_GIB").ok();
        resolve_memory_budget_bytes(
            self.memory_budget_bytes,
            env_raw.as_deref(),
            default_device_bytes,
            default_pct,
        )
    }
}

pub(crate) fn estimate_model_param_count(cfg: &ModelConfig) -> u64 {
    let vocab = cfg.vocab_size as u64;
    let hidden = cfg.hidden_size as u64;
    let mut params = vocab * hidden;
    if !cfg.tie_word_embeddings {
        params += vocab * hidden;
    }

    for l in 0..cfg.num_layers as usize {
        let spec = cfg.layer_attn_spec(l);
        let q_dim = (spec.num_heads * spec.head_dim) as u64;
        let kv_dim = (spec.num_kv_heads * spec.head_dim) as u64;
        params += q_dim * hidden + kv_dim * hidden + q_dim * hidden;
        if !spec.k_eq_v {
            params += kv_dim * hidden;
        }
        if let Some(moe) = &cfg.moe {
            let ne = moe.num_experts as u64;
            let e_inter = moe.moe_intermediate_size as u64;
            params += ne * hidden + ne * 3 * e_inter * hidden;
            if let Some(si) = moe.shared_expert_intermediate_size {
                params += 3 * (si as u64) * hidden;
            }
        } else {
            let inter = cfg.intermediate_size as u64;
            params += 3 * inter * hidden;
        }
    }
    params
}

pub(crate) fn estimate_kv_cache_bytes(cfg: &ModelConfig, seq_tokens: usize) -> u64 {
    estimate_kv_cache_bytes_for_mode(cfg, seq_tokens, 1, UnifiedKvCacheMode::Bf16)
}

pub(crate) fn estimate_kv_cache_bytes_for_mode(
    cfg: &ModelConfig,
    seq_tokens: usize,
    max_slots: usize,
    mode: UnifiedKvCacheMode,
) -> u64 {
    let eff = mode.resolve_for_config(cfg);
    let mut per_tok_bytes = 0u64;
    let mut overlay_bytes = 0u64;
    let ov_slots = danlu_quant::TQ_SINK_TOKENS + danlu_quant::TQ_WINDOW_TOKENS;
    for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
        if matches!(kind, danlu_ir::model::LayerKind::GatedDeltaNet { .. }) {
            continue;
        }
        let spec = cfg.layer_attn_spec(l);
        let n_kv = spec.num_kv_heads as u64;
        let hd = spec.head_dim as usize;
        if let Some(bits) = eff.tq_bits() {
            let words = (hd / 32) * (bits as usize);
            per_tok_bytes += n_kv * ((words as u64) * 4 + 2) * 2;
            overlay_bytes += (max_slots as u64)
                * (ov_slots as u64)
                * n_kv
                * ((hd as u64) * 2 * 2 + 8);
        } else if eff == UnifiedKvCacheMode::K8V4Hadamard {
            per_tok_bytes += n_kv * (128 + 64 + 8);
        } else {
            per_tok_bytes += (spec.num_kv_heads * spec.head_dim) as u64 * 2 * 2;
        }
    }
    if cfg.layer_kinds.is_empty() {
        for l in 0..cfg.num_layers as usize {
            let spec = cfg.layer_attn_spec(l);
            let n_kv = spec.num_kv_heads as u64;
            let hd = spec.head_dim as usize;
            if let Some(bits) = eff.tq_bits() {
                let words = (hd / 32) * (bits as usize);
                per_tok_bytes += n_kv * ((words as u64) * 4 + 2) * 2;
                overlay_bytes += (max_slots as u64)
                    * (ov_slots as u64)
                    * n_kv
                    * ((hd as u64) * 2 * 2 + 8);
            } else {
                per_tok_bytes += (spec.num_kv_heads * spec.head_dim) as u64 * 2 * 2;
            }
        }
    }
    per_tok_bytes * (seq_tokens as u64) + overlay_bytes
}

/// Resolves runtime weight quantization format from explicit preference, target SM, and free VRAM.
pub fn resolve_auto_quant(
    cfg: &ModelConfig,
    target: PtxTarget,
    free_vram_bytes: usize,
    pref: UnifiedQuantPref,
) -> DenseQuantMode {
    match pref {
        UnifiedQuantPref::Bf16 => DenseQuantMode::Bf16,
        UnifiedQuantPref::Fp8 => DenseQuantMode::Fp8,
        UnifiedQuantPref::Nvfp4 => DenseQuantMode::Nvfp4,
        UnifiedQuantPref::Auto => {
            let params = estimate_model_param_count(cfg);
            let kv_seq = (cfg.max_seq_len as usize).min(4096);
            let kv_bytes = estimate_kv_cache_bytes(cfg, kv_seq);
            let scratch_bytes = (512u64 << 20).min((free_vram_bytes as u64) / 8);

            let bf16_req = (params * 2 + kv_bytes + scratch_bytes)
                .saturating_mul(12)
                / 10;
            if bf16_req <= free_vram_bytes as u64 {
                return DenseQuantMode::Bf16;
            }

            let fp8_req = (params + kv_bytes + scratch_bytes)
                .saturating_mul(12)
                / 10;
            if fp8_req <= free_vram_bytes as u64 && !target.supports_fp4_cvt() {
                return DenseQuantMode::Fp8;
            }
            if fp8_req <= free_vram_bytes as u64 && target.supports_fp4_cvt() {
                return DenseQuantMode::Fp8;
            }
            DenseQuantMode::Nvfp4
        }
    }
}

pub struct UnifiedKernels {
    _modules: Vec<CudaModule>,
    pub reduce_absmax_bf16: CudaFunction,
    pub quantize_bf16_to_fp8: CudaFunction,
    pub quantize_bf16_to_nvfp4: CudaFunction,
    pub gemv_bf16_t1_bf16: CudaFunction,
    pub gemv_bf16_t1_f32: CudaFunction,
    pub gemv_bf16_t1_swiglu: CudaFunction,
    pub gemv_bf16_t1_geglu: CudaFunction,
    pub linear_bf16_bf16: CudaFunction,
    pub linear_bf16_f32: CudaFunction,
    pub linear_bf16_swiglu: CudaFunction,
    pub linear_bf16_geglu: CudaFunction,
    pub gemv_fp8_t1_bf16: CudaFunction,
    pub gemv_fp8_t1_f32: CudaFunction,
    pub gemv_fp8_t1_swiglu: CudaFunction,
    pub gemv_fp8_t1_geglu: CudaFunction,
    pub linear_fp8_bf16: CudaFunction,
    pub linear_fp8_f32: CudaFunction,
    pub linear_fp8_swiglu: CudaFunction,
    pub linear_fp8_geglu: CudaFunction,
    pub linear_fp8_t32_bf16: CudaFunction,
    pub linear_fp8_t32_swiglu: CudaFunction,
    pub linear_fp8_t32_geglu: CudaFunction,
    pub gemv_nvfp4_t1_bf16: CudaFunction,
    pub gemv_nvfp4_t1_f32: CudaFunction,
    pub gemv_nvfp4_t1_swiglu: CudaFunction,
    pub gemv_nvfp4_t1_geglu: CudaFunction,
    pub linear_nvfp4_bf16: CudaFunction,
    pub linear_nvfp4_f32: CudaFunction,
    pub linear_nvfp4_swiglu: CudaFunction,
    pub linear_nvfp4_geglu: CudaFunction,
    pub linear_nvfp4_t32_bf16: CudaFunction,
    pub linear_nvfp4_t32_swiglu: CudaFunction,
    pub linear_nvfp4_t32_geglu: CudaFunction,
    pub linear_nvfp4_4way_t1: CudaFunction,
    pub linear_nvfp4_4way_t8: CudaFunction,
    pub linear_nvfp4_4way_32r_t8: CudaFunction,
    pub embed_gather_scaled_bf16: CudaFunction,
    pub rmsnorm_bf16: CudaFunction,
    pub residual_add_rmsnorm_bf16: CudaFunction,
    pub post_norm_residual_pre_norm_bf16: CudaFunction,
    pub qk_norm_rope_paged_kv_append: CudaFunction,
    pub qk_norm_rope_paged_kv_append_k8v4: CudaFunction,
    pub qk_norm_rope_paged_kv_append_batch: CudaFunction,
    pub qk_norm_rope_paged_kv_append_batch_k8v4: CudaFunction,
    pub paged_gqa_flash_decode_direct: CudaFunction,
    pub paged_gqa_flash_decode_direct_k8v4: CudaFunction,
    pub paged_gqa_flash_decode_direct_batch: CudaFunction,
    pub paged_gqa_flash_decode_direct_batch_k8v4: CudaFunction,
    pub paged_gqa_flash_decode_splitk: CudaFunction,
    pub paged_gqa_flash_decode_splitk_k8v4: CudaFunction,
    pub paged_gqa_flash_decode_merge: CudaFunction,
    pub paged_gqa_flash_decode_merge_k8v4: CudaFunction,
    pub paged_gqa_prefill_causal: CudaFunction,
    pub paged_gqa_prefill_causal_k8v4: CudaFunction,
    pub qk_norm_rope_tq_kv_append: CudaFunction,
    pub paged_gqa_tq_decode_direct: CudaFunction,
    pub paged_gqa_tq_prefill_causal: CudaFunction,
    pub sage2pp_prefill_causal: CudaFunction,
    pub sage2pp_prefill_causal_k8v4: CudaFunction,
    pub supports_fp8_mma: bool,
    pub logit_softcap_f32: CudaFunction,
    pub moe_route_and_shared_gate: CudaFunction,
    pub moe_compact_unique: CudaFunction,
    pub moe_build_csr: CudaFunction,
    pub moe_up_act_bf16_t1: CudaFunction,
    pub moe_up_act_bf16_dedup: CudaFunction,
    pub moe_up_act_fp8_t1: CudaFunction,
    pub moe_up_act_fp8_dedup: CudaFunction,
    pub moe_up_act_nvfp4_t1: CudaFunction,
    pub moe_up_act_nvfp4_dedup: CudaFunction,
    pub moe_up_swiglu_nvfp4_csr: CudaFunction,
    pub moe_down_combine_bf16_t1: CudaFunction,
    pub moe_down_combine_bf16_dedup: CudaFunction,
    pub moe_down_combine_fp8_t1: CudaFunction,
    pub moe_down_combine_fp8_dedup: CudaFunction,
    pub moe_down_combine_nvfp4_t1: CudaFunction,
    pub moe_down_combine_nvfp4_dedup: CudaFunction,
    pub moe_down_combine_nvfp4_csr: CudaFunction,
    pub moe_nvfp4_blockscale_gemm: CudaFunction,
    pub moe_reduce_bf16: CudaFunction,
    pub lm_head_full_argmax_bf16: CudaFunction,
    pub lm_head_full_argmax_fp8: CudaFunction,
    pub lm_head_full_argmax_nvfp4: CudaFunction,
    pub lm_head_unpack_argmax: CudaFunction,
    pub lm_head_logits_bf16: CudaFunction,
    pub lm_head_logits_fp8: CudaFunction,
    pub lm_head_logits_nvfp4: CudaFunction,
    pub lm_head_topk_bf16: CudaFunction,
    pub lm_head_topk_fp8: CudaFunction,
    pub lm_head_topk_nvfp4: CudaFunction,
    pub lm_head_topk_reduce: CudaFunction,
    pub dequant_q4k_to_bf16: CudaFunction,
    pub gemv_q4k_t1_bf16: CudaFunction,
    pub gemv_iq4xs_t1_bf16: CudaFunction,
    pub dequant_q5k_to_bf16: CudaFunction,
    pub gemv_q5k_t1_bf16: CudaFunction,
    pub dequant_q6k_to_bf16: CudaFunction,
    pub gemv_q6k_t1_bf16: CudaFunction,
    pub dequant_q8_0_to_bf16: CudaFunction,
    pub gemv_q8_0_t1_bf16: CudaFunction,
    pub quantize_x_bf16_to_q8_1: CudaFunction,
    pub quantize_x_bf16_to_q8_1_batch: CudaFunction,
    pub gemv_q4k_q8_1_t1_bf16: CudaFunction,
    pub gemv_q4k_q8_1_swiglu_t1_bf16: CudaFunction,
    pub gemv_q4k_q8_1_kway2_t1_bf16: CudaFunction,
    pub gemv_q6k_q8_1_t1_bf16: CudaFunction,
    pub gemm_q4k_q8_1_mt8_bf16: CudaFunction,
    pub gemm_q6k_q8_1_mt8_bf16: CudaFunction,
    pub dequant_exl3_mul1_tiles_bf16: CudaFunction,
    pub exl3_wht128_rows_suh_bf16: CudaFunction,
    pub exl3_wht128_cols_svh_bf16: CudaFunction,
    pub gemv_exl3_4bit_t1_bf16: CudaFunction,
    pub gemv_exl3_4bit_batch_bf16: CudaFunction,
    pub gemv_exl3_kbit_batch_bf16: CudaFunction,
    pub gemm_exl3_mt8_bf16: CudaFunction,
    pub exl3_4bit_splitk_part_f32: CudaFunction,
    pub exl3_4bit_mul1_splitk_part_f32: CudaFunction,
    pub exl3_3bit_splitk_part_f32: CudaFunction,
    pub exl3_wht128_vec_f16: CudaFunction,
    pub exl3_3bit_lcg_splitk_part_f32: CudaFunction,
    pub exl3_kbit_splitk_part_f32: CudaFunction,
    pub exl3_splitk_wht128_svh_bf16: CudaFunction,
    pub moe_up_act_exl3_t1: CudaFunction,
    pub moe_down_combine_exl3_t1: CudaFunction,
    pub moe_up_act_exl3_dedup: CudaFunction,
    pub moe_down_combine_exl3_dedup: CudaFunction,
    pub act_mul_bf16: CudaFunction,
    pub mla_split_q_bf16: CudaFunction,
    pub mla_kv_rope_append_bf16: CudaFunction,
    pub mla_absorb_q_bf16: CudaFunction,
    pub mla_latent_decode_bf16: CudaFunction,
    pub mla_latent_decode_ptr_bf16: CudaFunction,
    pub mla_project_v_bf16: CudaFunction,
    pub quest_update_page_bounds_bf16: CudaFunction,
    pub quest_score_pages_bf16: CudaFunction,
    pub paged_gqa_quest_decode_bf16: CudaFunction,
}

impl UnifiedKernels {
    pub fn compile_and_load(ctx: &CudaDriverContext, target: PtxTarget) -> Result<Self, QuantError> {
        let srcs = build_all_unified_modules(target);
        let mut by_name: HashMap<&'static str, CudaModule> = HashMap::with_capacity(srcs.len());
        for (name, ptx) in srcs {
            by_name.insert(name, ctx.load_ptx(&ptx)?);
        }

        let m_lin = by_name
            .remove("linear")
            .ok_or_else(|| QuantError::CodecError("missing linear module".into()))?;
        let m_moe = by_name
            .remove("moe")
            .ok_or_else(|| QuantError::CodecError("missing moe module".into()))?;
        let m_df = by_name
            .remove("lm_head_dflash")
            .ok_or_else(|| QuantError::CodecError("missing lm_head_dflash module".into()))?;
        let m_tr = by_name
            .remove("transformer")
            .ok_or_else(|| QuantError::CodecError("missing transformer module".into()))?;
        let m_gguf = by_name
            .remove("gguf_native")
            .ok_or_else(|| QuantError::CodecError("missing gguf_native module".into()))?;
        let m_exl3 = by_name
            .remove("exl3")
            .ok_or_else(|| QuantError::CodecError("missing exl3 module".into()))?;

        let gemv_bf16_t1_bf16 = m_lin.function("gemv_bf16_t1_bf16")?;
        gemv_bf16_t1_bf16.set_max_dynamic_smem_bytes(49152)?;
        let gemv_bf16_t1_f32 = m_lin.function("gemv_bf16_t1_f32")?;
        gemv_bf16_t1_f32.set_max_dynamic_smem_bytes(49152)?;
        let gemv_bf16_t1_swiglu = m_lin.function("gemv_bf16_t1_swiglu")?;
        gemv_bf16_t1_swiglu.set_max_dynamic_smem_bytes(49152)?;
        let gemv_bf16_t1_geglu = m_lin.function("gemv_bf16_t1_geglu")?;
        gemv_bf16_t1_geglu.set_max_dynamic_smem_bytes(49152)?;

        let gemv_fp8_t1_bf16 = m_lin.function("gemv_fp8_t1_bf16")?;
        gemv_fp8_t1_bf16.set_max_dynamic_smem_bytes(49152)?;
        let gemv_fp8_t1_f32 = m_lin.function("gemv_fp8_t1_f32")?;
        gemv_fp8_t1_f32.set_max_dynamic_smem_bytes(49152)?;
        let gemv_fp8_t1_swiglu = m_lin.function("gemv_fp8_t1_swiglu")?;
        gemv_fp8_t1_swiglu.set_max_dynamic_smem_bytes(49152)?;
        let gemv_fp8_t1_geglu = m_lin.function("gemv_fp8_t1_geglu")?;
        gemv_fp8_t1_geglu.set_max_dynamic_smem_bytes(49152)?;

        let gemv_nvfp4_t1_bf16 = m_lin.function("gemv_nvfp4_t1_bf16")?;
        gemv_nvfp4_t1_bf16.set_max_dynamic_smem_bytes(65536)?;
        let gemv_nvfp4_t1_f32 = m_lin.function("gemv_nvfp4_t1_f32")?;
        gemv_nvfp4_t1_f32.set_max_dynamic_smem_bytes(65536)?;
        let gemv_nvfp4_t1_swiglu = m_lin.function("gemv_nvfp4_t1_swiglu")?;
        gemv_nvfp4_t1_swiglu.set_max_dynamic_smem_bytes(65536)?;
        let gemv_nvfp4_t1_geglu = m_lin.function("gemv_nvfp4_t1_geglu")?;
        gemv_nvfp4_t1_geglu.set_max_dynamic_smem_bytes(65536)?;
        let linear_nvfp4_4way_t1 = m_lin.function("linear_nvfp4_4way_t1")?;
        linear_nvfp4_4way_t1.set_max_dynamic_smem_bytes(65536)?;

        let lm_head_full_argmax_bf16 = m_df.function("lm_head_full_argmax_bf16")?;
        lm_head_full_argmax_bf16.set_max_dynamic_smem_bytes(49152)?;
        let lm_head_full_argmax_fp8 = m_df.function("lm_head_full_argmax_fp8")?;
        lm_head_full_argmax_fp8.set_max_dynamic_smem_bytes(49152)?;
        let lm_head_full_argmax_nvfp4 = m_df.function("lm_head_full_argmax_nvfp4")?;
        lm_head_full_argmax_nvfp4.set_max_dynamic_smem_bytes(49152)?;

        let dequant_q4k_to_bf16 = m_gguf.function("dequant_q4k_to_bf16")?;
        let gemv_q4k_t1_bf16 = m_gguf.function("gemv_q4k_t1_bf16")?;
        gemv_q4k_t1_bf16.set_max_dynamic_smem_bytes(49152)?;
        let gemv_iq4xs_t1_bf16 = m_gguf.function("gemv_iq4xs_t1_bf16")?;
        gemv_iq4xs_t1_bf16.set_max_dynamic_smem_bytes(49152)?;
        let dequant_q5k_to_bf16 = m_gguf.function("dequant_q5k_to_bf16")?;
        let gemv_q5k_t1_bf16 = m_gguf.function("gemv_q5k_t1_bf16")?;
        gemv_q5k_t1_bf16.set_max_dynamic_smem_bytes(49152)?;
        let dequant_q6k_to_bf16 = m_gguf.function("dequant_q6k_to_bf16")?;
        let gemv_q6k_t1_bf16 = m_gguf.function("gemv_q6k_t1_bf16")?;
        gemv_q6k_t1_bf16.set_max_dynamic_smem_bytes(49152)?;
        let dequant_q8_0_to_bf16 = m_gguf.function("dequant_q8_0_to_bf16")?;
        let gemv_q8_0_t1_bf16 = m_gguf.function("gemv_q8_0_t1_bf16")?;
        gemv_q8_0_t1_bf16.set_max_dynamic_smem_bytes(49152)?;
        let quantize_x_bf16_to_q8_1 = m_gguf.function("quantize_x_bf16_to_q8_1")?;
        let quantize_x_bf16_to_q8_1_batch = m_gguf.function("quantize_x_bf16_to_q8_1_batch")?;
        let gemv_q4k_q8_1_t1_bf16 = m_gguf.function("gemv_q4k_q8_1_t1_bf16")?;
        let gemv_q4k_q8_1_swiglu_t1_bf16 = m_gguf.function("gemv_q4k_q8_1_swiglu_t1_bf16")?;
        let gemv_q4k_q8_1_kway2_t1_bf16 = m_gguf.function("gemv_q4k_q8_1_kway2_t1_bf16")?;
        let gemv_q6k_q8_1_t1_bf16 = m_gguf.function("gemv_q6k_q8_1_t1_bf16")?;
        let gemm_q4k_q8_1_mt8_bf16 = m_gguf.function("gemm_q4k_q8_1_mt8_bf16")?;
        let gemm_q6k_q8_1_mt8_bf16 = m_gguf.function("gemm_q6k_q8_1_mt8_bf16")?;

        let dequant_exl3_mul1_tiles_bf16 = m_exl3.function("dequant_exl3_mul1_tiles_bf16")?;
        let exl3_wht128_rows_suh_bf16 = m_exl3.function("exl3_wht128_rows_suh_bf16")?;
        let exl3_wht128_cols_svh_bf16 = m_exl3.function("exl3_wht128_cols_svh_bf16")?;
        let gemv_exl3_4bit_t1_bf16 = m_exl3.function("gemv_exl3_4bit_t1_bf16")?;
        gemv_exl3_4bit_t1_bf16.set_max_dynamic_smem_bytes(65536)?;

        Ok(Self {
            reduce_absmax_bf16: m_lin.function("reduce_absmax_bf16")?,
            quantize_bf16_to_fp8: m_lin.function("quantize_bf16_to_fp8")?,
            quantize_bf16_to_nvfp4: m_lin.function("quantize_bf16_to_nvfp4")?,
            gemv_bf16_t1_bf16,
            gemv_bf16_t1_f32,
            gemv_bf16_t1_swiglu,
            gemv_bf16_t1_geglu,
            linear_bf16_bf16: m_lin.function("linear_bf16_bf16")?,
            linear_bf16_f32: m_lin.function("linear_bf16_f32")?,
            linear_bf16_swiglu: m_lin.function("linear_bf16_swiglu")?,
            linear_bf16_geglu: m_lin.function("linear_bf16_geglu")?,
            gemv_fp8_t1_bf16,
            gemv_fp8_t1_f32,
            gemv_fp8_t1_swiglu,
            gemv_fp8_t1_geglu,
            linear_fp8_bf16: m_lin.function("linear_fp8_bf16")?,
            linear_fp8_f32: m_lin.function("linear_fp8_f32")?,
            linear_fp8_swiglu: m_lin.function("linear_fp8_swiglu")?,
            linear_fp8_geglu: m_lin.function("linear_fp8_geglu")?,
            linear_fp8_t32_bf16: m_lin.function("linear_fp8_t32_bf16")?,
            linear_fp8_t32_swiglu: m_lin.function("linear_fp8_t32_swiglu")?,
            linear_fp8_t32_geglu: m_lin.function("linear_fp8_t32_geglu")?,
            gemv_nvfp4_t1_bf16,
            gemv_nvfp4_t1_f32,
            gemv_nvfp4_t1_swiglu,
            gemv_nvfp4_t1_geglu,
            linear_nvfp4_bf16: m_lin.function("linear_nvfp4_bf16")?,
            linear_nvfp4_f32: m_lin.function("linear_nvfp4_f32")?,
            linear_nvfp4_swiglu: m_lin.function("linear_nvfp4_swiglu")?,
            linear_nvfp4_geglu: m_lin.function("linear_nvfp4_geglu")?,
            linear_nvfp4_t32_bf16: m_lin.function("linear_nvfp4_t32_bf16")?,
            linear_nvfp4_t32_swiglu: m_lin.function("linear_nvfp4_t32_swiglu")?,
            linear_nvfp4_t32_geglu: m_lin.function("linear_nvfp4_t32_geglu")?,
            linear_nvfp4_4way_t1,
            linear_nvfp4_4way_t8: m_lin.function("linear_nvfp4_4way_t8")?,
            linear_nvfp4_4way_32r_t8: m_lin.function("linear_nvfp4_4way_32r_t8")?,
            embed_gather_scaled_bf16: m_tr.function("embed_gather_scaled_bf16")?,
            rmsnorm_bf16: m_tr.function("rmsnorm_bf16")?,
            residual_add_rmsnorm_bf16: m_tr.function("residual_add_rmsnorm_bf16")?,
            post_norm_residual_pre_norm_bf16: m_tr.function("post_norm_residual_pre_norm_bf16")?,
            qk_norm_rope_paged_kv_append: m_tr.function("qk_norm_rope_paged_kv_append")?,
            qk_norm_rope_paged_kv_append_k8v4: m_tr.function("qk_norm_rope_paged_kv_append_k8v4")?,
            qk_norm_rope_paged_kv_append_batch: m_tr
                .function("qk_norm_rope_paged_kv_append_batch")?,
            qk_norm_rope_paged_kv_append_batch_k8v4: m_tr
                .function("qk_norm_rope_paged_kv_append_batch_k8v4")?,
            paged_gqa_flash_decode_direct: m_tr.function("paged_gqa_flash_decode_direct")?,
            paged_gqa_flash_decode_direct_k8v4: m_tr
                .function("paged_gqa_flash_decode_direct_k8v4")?,
            paged_gqa_flash_decode_direct_batch: m_tr
                .function("paged_gqa_flash_decode_direct_batch")?,
            paged_gqa_flash_decode_direct_batch_k8v4: m_tr
                .function("paged_gqa_flash_decode_direct_batch_k8v4")?,
            paged_gqa_flash_decode_splitk: m_tr.function("paged_gqa_flash_decode_splitk")?,
            paged_gqa_flash_decode_splitk_k8v4: m_tr
                .function("paged_gqa_flash_decode_splitk_k8v4")?,
            paged_gqa_flash_decode_merge: m_tr.function("paged_gqa_flash_decode_merge")?,
            paged_gqa_flash_decode_merge_k8v4: m_tr
                .function("paged_gqa_flash_decode_merge_k8v4")?,
            paged_gqa_prefill_causal: m_tr.function("paged_gqa_prefill_causal")?,
            paged_gqa_prefill_causal_k8v4: m_tr.function("paged_gqa_prefill_causal_k8v4")?,
            qk_norm_rope_tq_kv_append: m_tr.function("qk_norm_rope_tq_kv_append")?,
            paged_gqa_tq_decode_direct: m_tr.function("paged_gqa_tq_decode_direct")?,
            paged_gqa_tq_prefill_causal: m_tr.function("paged_gqa_tq_prefill_causal")?,
            sage2pp_prefill_causal: m_tr.function("sage2pp_prefill_causal")?,
            sage2pp_prefill_causal_k8v4: m_tr.function("sage2pp_prefill_causal_k8v4")?,
            supports_fp8_mma: target.supports_fp8_cvt(),
            logit_softcap_f32: m_tr.function("logit_softcap_f32")?,
            moe_route_and_shared_gate: m_moe.function("moe_route_and_shared_gate")?,
            moe_compact_unique: m_moe.function("moe_compact_unique")?,
            moe_build_csr: m_moe.function("moe_build_csr")?,
            moe_up_act_bf16_t1: m_moe.function("moe_up_act_bf16_t1")?,
            moe_up_act_bf16_dedup: m_moe.function("moe_up_act_bf16_dedup")?,
            moe_up_act_fp8_t1: m_moe.function("moe_up_act_fp8_t1")?,
            moe_up_act_fp8_dedup: m_moe.function("moe_up_act_fp8_dedup")?,
            moe_up_act_nvfp4_t1: m_moe.function("moe_up_act_nvfp4_t1")?,
            moe_up_act_nvfp4_dedup: m_moe.function("moe_up_act_nvfp4_dedup")?,
            moe_up_swiglu_nvfp4_csr: m_moe.function("moe_up_swiglu_nvfp4_csr")?,
            moe_down_combine_bf16_t1: m_moe.function("moe_down_combine_bf16_t1")?,
            moe_down_combine_bf16_dedup: m_moe.function("moe_down_combine_bf16_dedup")?,
            moe_down_combine_fp8_t1: m_moe.function("moe_down_combine_fp8_t1")?,
            moe_down_combine_fp8_dedup: m_moe.function("moe_down_combine_fp8_dedup")?,
            moe_down_combine_nvfp4_t1: m_moe.function("moe_down_combine_nvfp4_t1")?,
            moe_down_combine_nvfp4_dedup: m_moe.function("moe_down_combine_nvfp4_dedup")?,
            moe_down_combine_nvfp4_csr: m_moe.function("moe_down_combine_nvfp4_csr")?,
            moe_nvfp4_blockscale_gemm: m_moe.function("moe_nvfp4_blockscale_gemm")?,
            moe_reduce_bf16: m_moe.function("moe_reduce_bf16")?,
            lm_head_full_argmax_bf16,
            lm_head_full_argmax_fp8,
            lm_head_full_argmax_nvfp4,
            lm_head_unpack_argmax: m_df.function("lm_head_unpack_argmax")?,
            lm_head_logits_bf16: m_df.function("lm_head_logits_bf16")?,
            lm_head_logits_fp8: m_df.function("lm_head_logits_fp8")?,
            lm_head_logits_nvfp4: m_df.function("lm_head_logits_nvfp4")?,
            lm_head_topk_bf16: m_df.function("lm_head_topk_bf16")?,
            lm_head_topk_fp8: m_df.function("lm_head_topk_fp8")?,
            lm_head_topk_nvfp4: m_df.function("lm_head_topk_nvfp4")?,
            lm_head_topk_reduce: m_df.function("lm_head_topk_reduce")?,
            dequant_q4k_to_bf16,
            gemv_q4k_t1_bf16,
            gemv_iq4xs_t1_bf16,
            dequant_q5k_to_bf16,
            gemv_q5k_t1_bf16,
            dequant_q6k_to_bf16,
            gemv_q6k_t1_bf16,
            dequant_q8_0_to_bf16,
            gemv_q8_0_t1_bf16,
            quantize_x_bf16_to_q8_1,
            quantize_x_bf16_to_q8_1_batch,
            gemv_q4k_q8_1_t1_bf16,
            gemv_q4k_q8_1_swiglu_t1_bf16,
            gemv_q4k_q8_1_kway2_t1_bf16,
            gemv_q6k_q8_1_t1_bf16,
            gemm_q4k_q8_1_mt8_bf16,
            gemm_q6k_q8_1_mt8_bf16,
            dequant_exl3_mul1_tiles_bf16,
            exl3_wht128_rows_suh_bf16,
            exl3_wht128_cols_svh_bf16,
            gemv_exl3_4bit_t1_bf16,
            gemv_exl3_4bit_batch_bf16: m_exl3.function("gemv_exl3_4bit_batch_bf16")?,
            gemv_exl3_kbit_batch_bf16: m_exl3.function("gemv_exl3_kbit_batch_bf16")?,
            gemm_exl3_mt8_bf16: m_exl3.function("gemm_exl3_mt8_bf16")?,
            exl3_4bit_splitk_part_f32: m_exl3.function("exl3_4bit_splitk_part_f32")?,
            exl3_4bit_mul1_splitk_part_f32: m_exl3.function("exl3_4bit_mul1_splitk_part_f32")?,
            exl3_3bit_splitk_part_f32: m_exl3.function("exl3_3bit_splitk_part_f32")?,
            exl3_wht128_vec_f16: m_exl3.function("exl3_wht128_vec_f16")?,
            exl3_3bit_lcg_splitk_part_f32: m_exl3.function("exl3_3bit_lcg_splitk_part_f32")?,
            exl3_kbit_splitk_part_f32: m_exl3.function("exl3_kbit_splitk_part_f32")?,
            exl3_splitk_wht128_svh_bf16: m_exl3.function("exl3_splitk_wht128_svh_bf16")?,
            moe_up_act_exl3_t1: m_exl3.function("moe_up_act_exl3_t1")?,
            moe_down_combine_exl3_t1: m_exl3.function("moe_down_combine_exl3_t1")?,
            moe_up_act_exl3_dedup: m_exl3.function("moe_up_act_exl3_dedup")?,
            moe_down_combine_exl3_dedup: m_exl3.function("moe_down_combine_exl3_dedup")?,
            act_mul_bf16: m_tr.function("act_mul_bf16")?,
            mla_split_q_bf16: m_tr.function("mla_split_q_bf16")?,
            mla_kv_rope_append_bf16: m_tr.function("mla_kv_rope_append_bf16")?,
            mla_absorb_q_bf16: m_tr.function("mla_absorb_q_bf16")?,
            mla_latent_decode_bf16: m_tr.function("mla_latent_decode_bf16")?,
            mla_latent_decode_ptr_bf16: m_tr.function("mla_latent_decode_ptr_bf16")?,
            mla_project_v_bf16: m_tr.function("mla_project_v_bf16")?,
            quest_update_page_bounds_bf16: m_tr.function("quest_update_page_bounds_bf16")?,
            quest_score_pages_bf16: m_tr.function("quest_score_pages_bf16")?,
            paged_gqa_quest_decode_bf16: m_tr.function("paged_gqa_quest_decode_bf16")?,
            _modules: vec![m_lin, m_moe, m_df, m_tr, m_gguf, m_exl3],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_auto_quant_respects_vram_budgets_and_overrides() {
        let cfg = ModelConfig::tiny_qwen3();
        let huge_vram = 64usize << 30;
        assert_eq!(
            resolve_auto_quant(&cfg, PtxTarget::Sm89, huge_vram, UnifiedQuantPref::Auto),
            DenseQuantMode::Bf16
        );
        assert_eq!(
            resolve_auto_quant(&cfg, PtxTarget::Sm120a, huge_vram, UnifiedQuantPref::Nvfp4),
            DenseQuantMode::Nvfp4
        );
        assert_eq!(
            resolve_auto_quant(&cfg, PtxTarget::Sm90a, huge_vram, UnifiedQuantPref::Fp8),
            DenseQuantMode::Fp8
        );

        let mut big = ModelConfig::tiny_qwen3();
        big.vocab_size = 128_000;
        big.hidden_size = 4096;
        big.intermediate_size = 14336;
        big.num_layers = 32;
        big.tie_word_embeddings = false;
        let p = estimate_model_param_count(&big);
        let fp8_sweet_spot = ((p * 3) / 2) as usize;
        assert_eq!(
            resolve_auto_quant(&big, PtxTarget::Sm89, fp8_sweet_spot, UnifiedQuantPref::Auto),
            DenseQuantMode::Fp8
        );
        let tight = (p * 3 / 4) as usize;
        for target in [PtxTarget::Sm80, PtxTarget::Sm89, PtxTarget::Sm90a, PtxTarget::Sm120a] {
            assert_eq!(
                resolve_auto_quant(&big, target, tight, UnifiedQuantPref::Auto),
                DenseQuantMode::Nvfp4
            );
        }
    }

    #[test]
    fn kv_cache_mode_falls_back_when_head_dim_ne_128() {
        let mut cfg = ModelConfig::tiny_qwen3();
        cfg.head_dim = 128;
        assert_eq!(
            UnifiedKvCacheMode::K8V4Hadamard.resolve_for_config(&cfg),
            UnifiedKvCacheMode::K8V4Hadamard
        );
        cfg.head_dim = 64;
        assert_eq!(
            UnifiedKvCacheMode::K8V4Hadamard.resolve_for_config(&cfg),
            UnifiedKvCacheMode::Bf16
        );
        assert_eq!(
            UnifiedKvCacheMode::Bf16.resolve_for_config(&cfg),
            UnifiedKvCacheMode::Bf16
        );
    }

    #[test]
    fn memory_budget_resolution_handles_explicit_env_and_disable() {
        let gib = 1024u64 * 1024 * 1024;
        assert_eq!(resolve_memory_budget_bytes(None, None, 100 * gib, 88), Some(88 * gib));
        assert_eq!(resolve_memory_budget_bytes(Some(0), None, 100 * gib, 88), None);
        assert_eq!(resolve_memory_budget_bytes(Some(32 * gib), Some("0"), 100 * gib, 88), Some(32 * gib));
        assert_eq!(resolve_memory_budget_bytes(None, Some("0"), 100 * gib, 88), None);
        assert_eq!(resolve_memory_budget_bytes(None, Some("24"), 100 * gib, 88), Some(24 * gib));
        assert_eq!(resolve_memory_budget_bytes(None, Some("bad"), 100 * gib, 90), Some(90 * gib));
    }

    #[test]
    fn pdl_gate_respects_arch_sm_count_and_batch_regime() {
        assert!(!should_enable_pdl(false, 12, 128, 1, 64));
        assert!(!should_enable_pdl(true, 8, 128, 1, 64));
        assert!(should_enable_pdl(true, 9, 128, 1, 256));
        assert!(should_enable_pdl(true, 12, 128, 4, 768));
        assert!(!should_enable_pdl(true, 12, 128, 4, 769));
        assert!(should_enable_pdl(true, 12, 64, 8, 128));
        assert!(!should_enable_pdl(true, 12, 64, 8, 129));
        assert!(!should_enable_pdl(true, 12, 128, 16, 64));
    }

    #[test]
    fn capture_calibrated_kv_solver_subtracts_graph_overhead_and_clamps() {
        let gib = 1024u64 << 20;
        let mib = 1024u64 << 10;
        let plan = solve_capture_calibrated_kv_pages(
            2 * gib,
            Some(20 * gib),
            18 * gib,
            256 * mib,
            16 * mib,
            128,
            false,
        );
        // Reserve = min(256 MiB, 10% of 2 GiB = 204.8 MiB) = 204.8 MiB; avail = 2048 - 204.8 - 256 = 1587.2 MiB -> 99 pages.
        // Budget cap = 20 GiB - 18 GiB - 256 MiB = 1792 MiB (larger), so clamped by free VRAM to 99 pages.
        assert_eq!(plan.max_pages, 99);
        assert_eq!(plan.capture_overhead_bytes, (256 * mib) as usize);

        let tight = solve_capture_calibrated_kv_pages(
            10 * gib,
            Some(10 * gib),
            9 * gib,
            256 * mib,
            16 * mib,
            128,
            false,
        );
        // Budget cap = 10 GiB - 9 GiB - 256 MiB = 768 MiB -> 48 pages.
        assert_eq!(tight.max_pages, 48);
    }
}

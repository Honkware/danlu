pub mod dflash2;
pub mod forward;
pub mod mtp;
pub mod qwen4;
pub mod weights;

use crate::qwen4::DenseQuantMode;
use crate::unified::{UnifiedOptions, UnifiedQuantPref, estimate_kv_cache_bytes, estimate_model_param_count};
use danlu_ir::model::ModelConfig;
use danlu_quant::msl::{build_all_unified_msl_modules, build_msl_nax_module};
use danlu_quant::{MetalContext, MetalLibrary, MetalPipeline, QuantError};
use std::collections::HashMap;
use std::sync::Arc;

pub use dflash2::{
    METAL_DFLASH_DEFAULT_BLOCK_SIZE, METAL_DFLASH_KV_CAP, METAL_DFLASH_TOPK_PARTS_CAP,
    MetalDFlash2DraftOutput, MetalDFlash2DynConvWeights, MetalDFlash2LayerWeights,
    MetalDFlash2Module, MetalDFlash2SelectorWeights, MetalDFlashSourcePaths,
    load_metal_dflash2_if_present, resolve_metal_dflash_paths,
};
pub use forward::{MetalScratch, UnifiedMetalEngine};
pub use mtp::MetalMtpEagleHead;
pub use qwen4::{Qwen4MetalEngine, Qwen4MetalKernels};
pub use weights::{
    MetalExperts, MetalFfnWeights, MetalGatedPair, MetalGdnWeights, MetalGgufExpertFormat,
    MetalLayerWeights, MetalLinear, MetalMlaWeights, MetalMoeWeights, MetalTokenMixerWeights,
    MetalUnifiedWeights, load_metal_unified_weights, quantize_bf16_to_fp8_host,
    quantize_bf16_to_nvfp4_host,
};

pub fn resolve_auto_quant_metal(
    cfg: &ModelConfig,
    opts: &UnifiedOptions,
    working_set_bytes: u64,
) -> DenseQuantMode {
    match opts.quant {
        UnifiedQuantPref::Bf16 => DenseQuantMode::Bf16,
        UnifiedQuantPref::Fp8 => DenseQuantMode::Fp8,
        UnifiedQuantPref::Nvfp4 => DenseQuantMode::Nvfp4,
        UnifiedQuantPref::Auto => {
            let params = estimate_model_param_count(cfg);
            let kv_bytes = estimate_kv_cache_bytes(cfg, opts.max_seq_len);
            let scratch_bytes = 256u64 << 20;
            let headroom = (working_set_bytes / 7).max(512 << 20);
            let avail = working_set_bytes.saturating_sub(kv_bytes + scratch_bytes + headroom);

            let bf16_bytes = params * 2;
            if bf16_bytes <= avail {
                return DenseQuantMode::Bf16;
            }
            let fp8_bytes = params.saturating_mul(11) / 10;
            if fp8_bytes <= avail {
                return DenseQuantMode::Fp8;
            }
            DenseQuantMode::Nvfp4
        }
    }
}

pub struct MetalKernels {
    _libs: Vec<Arc<MetalLibrary>>,
    pub supports_simdgroup_matrix: bool,
    pub gemv_bf16: MetalPipeline,
    pub linear_bf16: MetalPipeline,
    pub gemm_mma_bf16: MetalPipeline,
    pub gemv_fp8: MetalPipeline,
    pub linear_fp8: MetalPipeline,
    pub gemm_mma_fp8: MetalPipeline,
    pub gemv_nvfp4: MetalPipeline,
    pub gemv_nvfp4_vec: MetalPipeline,
    pub gemv_nvfp4_had: MetalPipeline,
    pub linear_nvfp4: MetalPipeline,
    pub gemm_mma_nvfp4: MetalPipeline,
    pub gemm_mma_few_nvfp4: MetalPipeline,
    pub gemv_q4k_t1_bf16: MetalPipeline,
    pub gemv_q4k_vec: MetalPipeline,
    pub linear_q4k_bf16: MetalPipeline,
    pub gemm_mma_q4k: MetalPipeline,
    pub gemv_iq4xs_t1_bf16: MetalPipeline,
    pub gemv_iq4xs_vec: MetalPipeline,
    pub linear_iq4xs_bf16: MetalPipeline,
    pub gemm_mma_iq4xs: MetalPipeline,
    pub gemm_mma_few_iq4xs: MetalPipeline,
    pub gemv_q5k_t1_bf16: MetalPipeline,
    pub gemv_q5k_vec: MetalPipeline,
    pub linear_q5k_bf16: MetalPipeline,
    pub gemm_mma_q5k: MetalPipeline,
    pub gemv_q6k_t1_bf16: MetalPipeline,
    pub gemv_q6k_vec: MetalPipeline,
    pub linear_q6k_bf16: MetalPipeline,
    pub gemm_mma_q6k: MetalPipeline,
    pub gemv_q8_0_t1_bf16: MetalPipeline,
    pub gemv_q8_0_vec: MetalPipeline,
    pub gemv_q8_0_multi: MetalPipeline,
    pub linear_q8_0_bf16: MetalPipeline,
    pub gemm_mma_q8_0: MetalPipeline,
    pub gemv_iq4nl_t1_bf16: MetalPipeline,
    pub gemv_iq4nl_vec: MetalPipeline,
    pub linear_iq4nl_bf16: MetalPipeline,
    pub gemm_mma_iq4nl: MetalPipeline,
    pub gemm_mma_few_iq4nl: MetalPipeline,
    pub gemm_mma_few_bf16: MetalPipeline,
    pub gemm_mma_few_fp8: MetalPipeline,
    pub gemm_mma_few_q4k: MetalPipeline,
    pub gemm_mma_few_q5k: MetalPipeline,
    pub gemm_mma_few_q6k: MetalPipeline,
    pub gemm_mma_few_q8_0: MetalPipeline,
    pub moe_up_act_q4k: MetalPipeline,
    pub moe_up_act_q5k: MetalPipeline,
    pub moe_up_act_q6k: MetalPipeline,
    pub moe_up_act_q8_0: MetalPipeline,
    pub moe_up_act_iq4xs: MetalPipeline,
    pub moe_up_act_iq4nl: MetalPipeline,
    pub moe_down_combine_q4k: MetalPipeline,
    pub moe_down_combine_q5k: MetalPipeline,
    pub moe_down_combine_q6k: MetalPipeline,
    pub moe_down_combine_q8_0: MetalPipeline,
    pub moe_down_combine_iq4xs: MetalPipeline,
    pub moe_down_combine_iq4nl: MetalPipeline,
    pub moe_up_act_q4k_grouped: MetalPipeline,
    pub moe_up_act_q5k_grouped: MetalPipeline,
    pub moe_up_act_q6k_grouped: MetalPipeline,
    pub moe_up_act_q8_0_grouped: MetalPipeline,
    pub moe_up_act_iq4xs_grouped: MetalPipeline,
    pub moe_up_act_iq4nl_grouped: MetalPipeline,
    pub moe_down_combine_q4k_grouped: MetalPipeline,
    pub moe_down_combine_q5k_grouped: MetalPipeline,
    pub moe_down_combine_q6k_grouped: MetalPipeline,
    pub moe_down_combine_q8_0_grouped: MetalPipeline,
    pub moe_down_combine_iq4xs_grouped: MetalPipeline,
    pub moe_down_combine_iq4nl_grouped: MetalPipeline,
    pub splitk_reduce_bf16: MetalPipeline,
    pub gemm_nax_bf16: Option<MetalPipeline>,
    pub embed_gather_scaled_bf16: MetalPipeline,
    pub rmsnorm_bf16: MetalPipeline,
    pub residual_add_rmsnorm_bf16: MetalPipeline,
    pub post_norm_residual_pre_norm_bf16: MetalPipeline,
    pub qk_norm_rope_paged_kv_append: MetalPipeline,
    pub qk_norm_rope_paged_kv_append_batch: MetalPipeline,
    pub paged_gqa_flash_decode: MetalPipeline,
    pub paged_gqa_flash_decode_batch: MetalPipeline,
    pub paged_gqa_prefill_causal: MetalPipeline,
    pub paged_gqa_steel_prefill_causal: MetalPipeline,
    pub paged_gqa_steel_prefill: MetalPipeline,
    pub sdpa_vector_2pass_stage1: MetalPipeline,
    pub sdpa_vector_2pass_reduce: MetalPipeline,
    pub qk_norm_rope_tq_kv_append: MetalPipeline,
    pub qk_norm_rope_tq_kv_append_batch: MetalPipeline,
    pub paged_gqa_tq_decode: MetalPipeline,
    pub paged_gqa_tq_decode_batch: MetalPipeline,
    pub paged_gqa_tq_prefill: MetalPipeline,
    pub logit_softcap_f32: MetalPipeline,
    pub mul_sigmoid_inplace_bf16: MetalPipeline,
    pub hadamard16_bf16: MetalPipeline,
    pub moe_route_and_shared_gate: MetalPipeline,
    pub moe_route_sigmoid_and_shared_gate: MetalPipeline,
    pub moe_group_active_experts: MetalPipeline,
    pub moe_up_act_bf16: MetalPipeline,
    pub moe_up_act_fp8: MetalPipeline,
    pub moe_up_act_nvfp4: MetalPipeline,
    pub moe_down_combine_bf16: MetalPipeline,
    pub moe_down_combine_fp8: MetalPipeline,
    pub moe_down_combine_nvfp4: MetalPipeline,
    pub moe_up_act_bf16_nr16: MetalPipeline,
    pub moe_up_act_fp8_nr16: MetalPipeline,
    pub moe_up_act_nvfp4_nr16: MetalPipeline,
    pub moe_down_combine_bf16_nr16: MetalPipeline,
    pub moe_down_combine_fp8_nr16: MetalPipeline,
    pub moe_down_combine_nvfp4_nr16: MetalPipeline,
    pub moe_reduce_bf16: MetalPipeline,
    pub lm_head_logits_bf16: MetalPipeline,
    pub lm_head_logits_fp8: MetalPipeline,
    pub lm_head_logits_nvfp4: MetalPipeline,
    pub lm_head_topk_stage1_bf16: MetalPipeline,
    pub lm_head_topk_stage1_fp8: MetalPipeline,
    pub lm_head_topk_stage1_nvfp4: MetalPipeline,
    pub lm_head_topk_reduce: MetalPipeline,
    pub exl3_lm_head_topk_stage1: [[MetalPipeline; 2]; 6],
    pub exl3_lm_head_topk_stage1_generic: MetalPipeline,
    pub exl3_lm_head_topk_stage1_tg256: [[MetalPipeline; 2]; 6],
    pub exl3_lm_head_topk_stage1_mt: [[MetalPipeline; 2]; 6],
    pub dequant_exl3_tiles_bf16: MetalPipeline,
    pub exl3_wht128_rows_suh_bf16: MetalPipeline,
    pub exl3_wht128_cols_svh_bf16: MetalPipeline,
    pub exl3_prep_wht128_bf16: MetalPipeline,
    pub exl3_prep_wht128_pair_bf16: MetalPipeline,
    pub exl3_prep_wht128_triple_bf16: MetalPipeline,
    pub exl3_prep_wht128_h16: MetalPipeline,
    pub exl3_prep_wht128_pair_h16: MetalPipeline,
    pub exl3_prep_wht128_triple_h16: MetalPipeline,
    pub rmsnorm_exl3_prep_wht128_h16: MetalPipeline,
    pub rmsnorm_exl3_prep_wht128_pair_h16: MetalPipeline,
    pub rmsnorm_exl3_prep_wht128_pair_xsum_h16: MetalPipeline,
    pub exl3_finish_wht128_svh: MetalPipeline,
    pub exl3_finish_wht128_svh_xsum: MetalPipeline,
    pub exl3_finish_gated_wht128_svh: MetalPipeline,
    pub exl3_finish_gated_silu_prep_down_h16: MetalPipeline,
    pub exl3_finish_gated_silu_prep_down_xsum_h16: MetalPipeline,
    pub exl3_v12_gemv: [[MetalPipeline; 2]; 6],
    pub exl3_v12_gemv_generic: MetalPipeline,
    pub exl3_v12_gemv_coal: [[MetalPipeline; 2]; 6],
    pub exl3_v12_gemv_coal_generic: MetalPipeline,
    pub exl3_v12_gemv_coal_h16: [[MetalPipeline; 2]; 6],
    pub exl3_v12_gemv_coal_h16_generic: MetalPipeline,
    pub exl3_v12_gemv_u4_1nt: [[MetalPipeline; 2]; 6],
    pub exl3_v12_gemv_1nt_128_nox: [MetalPipeline; 6],
    pub exl3_gated_coal: MetalPipeline,
    pub exl3_gated_coal_t1: [[MetalPipeline; 2]; 6],
    pub exl3_gated_coal_t1_generic: MetalPipeline,
    pub exl3_gated_coal_t1_interleaved: [[MetalPipeline; 2]; 6],
    pub exl3_gated_u4_1nt: [[MetalPipeline; 2]; 6],
    pub exl3_gated_pk_nox: [MetalPipeline; 6],
    pub exl3_mma_few_coal: MetalPipeline,
    pub exl3_mma_few_coal_h16: MetalPipeline,
    pub exl3_gated_coal_interleaved_mt: MetalPipeline,
    pub exl3_v12_gemm_coal_h16_t4: [[MetalPipeline; 2]; 6],
    pub exl3_v12_gemm_coal_h16_t4_generic: MetalPipeline,
    pub exl3_v12_gemm_coal_h16_t8: [[MetalPipeline; 2]; 6],
    pub exl3_v12_gemm_coal_h16_t8_generic: MetalPipeline,
    pub exl3_v12_gemm_nox_t4: [MetalPipeline; 6],
    pub exl3_v12_gemm_nox_t8: [MetalPipeline; 6],
    pub exl3_v12_gemm_1nt_nox_t16: [MetalPipeline; 6],
    pub exl3_gated_coal_interleaved_t4: [[MetalPipeline; 2]; 6],
    pub exl3_gated_coal_interleaved_t4_generic: MetalPipeline,
    pub exl3_gated_coal_interleaved_t8: [[MetalPipeline; 2]; 6],
    pub exl3_gated_coal_interleaved_t8_generic: MetalPipeline,
    pub exl3_gated_pk_nox_t4: [MetalPipeline; 6],
    pub exl3_gated_pk_nox_t8: [MetalPipeline; 6],
    pub exl3_gemm_mt8: MetalPipeline,
    pub exl3_mma_gemm_8x8: MetalPipeline,
    pub exl3_mma_gemm_mt32: MetalPipeline,
    pub exl3_moe_prep_wht128: MetalPipeline,
    pub moe_up_exl3_a2: MetalPipeline,
    pub moe_down_combine_exl3_b2: MetalPipeline,
    pub exl3_moe_glu_prep_down: MetalPipeline,
    pub moe_down_combine_exl3_wide: MetalPipeline,
    pub mla_absorb_q_bf16: MetalPipeline,
    pub mla_latent_decode_bf16: MetalPipeline,
    pub mla_latent_decode_splitk_stage1: MetalPipeline,
    pub mla_latent_decode_splitk_reduce: MetalPipeline,
    pub mla_project_v_bf16: MetalPipeline,
    pub quest_update_page_bounds_bf16: MetalPipeline,
    pub quest_append_unrotated_bounds_bf16: MetalPipeline,
    pub quest_score_pages_bf16: MetalPipeline,
    pub quest_select_gqa_shared_pages: MetalPipeline,
    pub paged_gqa_quest_decode_bf16: MetalPipeline,
    pub swa_qk_norm_rope_ring_write_bf16: MetalPipeline,
    pub paged_gqa_swa_ring_decode: MetalPipeline,
    pub paged_gqa_swa_ring_decode_splitk_stage1: MetalPipeline,
    pub paged_gqa_swa_ring_prefill: MetalPipeline,
    pub mla_kv_rope_append_bf16: MetalPipeline,
    pub mla_kv_rope_tree_append_bf16: MetalPipeline,
    pub mla_split_q_bf16: MetalPipeline,
    pub mla_absorb_q_batch_bf16: MetalPipeline,
    pub mla_latent_prefill_bf16: MetalPipeline,
    pub mla_latent_tree_verify_bf16: MetalPipeline,
    pub mla_project_v_batch_bf16: MetalPipeline,
    pub qk_norm_rope_tree_kv_append: MetalPipeline,
    pub paged_gqa_tree_verify: MetalPipeline,
    pub swa_qk_norm_rope_tree_write_bf16: MetalPipeline,
    pub paged_gqa_swa_ring_tree_verify: MetalPipeline,
    pub spec_verify_reject_sample: MetalPipeline,
}

fn exl3_kbits_slot(k_bits: u32) -> Option<usize> {
    match k_bits {
        2 => Some(0),
        3 => Some(1),
        4 => Some(2),
        5 => Some(3),
        6 => Some(4),
        8 => Some(5),
        _ => None,
    }
}

impl MetalKernels {
    pub fn exl3_v12_pipeline(&self, k_bits: u32, cb_id: u32) -> &MetalPipeline {
        let is_mul1 = usize::from(cb_id == 2);
        match k_bits {
            2 => &self.exl3_v12_gemv[0][is_mul1],
            3 => &self.exl3_v12_gemv[1][is_mul1],
            4 => &self.exl3_v12_gemv[2][is_mul1],
            5 => &self.exl3_v12_gemv[3][is_mul1],
            6 => &self.exl3_v12_gemv[4][is_mul1],
            8 => &self.exl3_v12_gemv[5][is_mul1],
            _ => &self.exl3_v12_gemv_generic,
        }
    }

    pub fn exl3_v12_coal_pipeline(&self, k_bits: u32, cb_id: u32) -> &MetalPipeline {
        let is_mul1 = usize::from(cb_id == 2);
        match k_bits {
            2 => &self.exl3_v12_gemv_coal[0][is_mul1],
            3 => &self.exl3_v12_gemv_coal[1][is_mul1],
            4 => &self.exl3_v12_gemv_coal[2][is_mul1],
            5 => &self.exl3_v12_gemv_coal[3][is_mul1],
            6 => &self.exl3_v12_gemv_coal[4][is_mul1],
            8 => &self.exl3_v12_gemv_coal[5][is_mul1],
            _ => &self.exl3_v12_gemv_coal_generic,
        }
    }

    pub fn exl3_v12_coal_h16_pipeline(&self, k_bits: u32, cb_id: u32) -> &MetalPipeline {
        let is_mul1 = usize::from(cb_id == 2);
        match k_bits {
            2 => &self.exl3_v12_gemv_coal_h16[0][is_mul1],
            3 => &self.exl3_v12_gemv_coal_h16[1][is_mul1],
            4 => &self.exl3_v12_gemv_coal_h16[2][is_mul1],
            5 => &self.exl3_v12_gemv_coal_h16[3][is_mul1],
            6 => &self.exl3_v12_gemv_coal_h16[4][is_mul1],
            8 => &self.exl3_v12_gemv_coal_h16[5][is_mul1],
            _ => &self.exl3_v12_gemv_coal_h16_generic,
        }
    }

    pub fn exl3_v12_u4_1nt_pipeline(&self, k_bits: u32, cb_id: u32) -> Option<&MetalPipeline> {
        let is_mul1 = usize::from(cb_id == 2);
        match k_bits {
            2 => Some(&self.exl3_v12_gemv_u4_1nt[0][is_mul1]),
            3 => Some(&self.exl3_v12_gemv_u4_1nt[1][is_mul1]),
            4 => Some(&self.exl3_v12_gemv_u4_1nt[2][is_mul1]),
            5 => Some(&self.exl3_v12_gemv_u4_1nt[3][is_mul1]),
            6 => Some(&self.exl3_v12_gemv_u4_1nt[4][is_mul1]),
            8 => Some(&self.exl3_v12_gemv_u4_1nt[5][is_mul1]),
            _ => None,
        }
    }

    pub fn exl3_v12_1nt_128_nox_pipeline(
        &self,
        k_bits: u32,
        cb_id: u32,
    ) -> Option<&MetalPipeline> {
        if cb_id != 2 {
            return None;
        }
        match k_bits {
            2 => Some(&self.exl3_v12_gemv_1nt_128_nox[0]),
            3 => Some(&self.exl3_v12_gemv_1nt_128_nox[1]),
            4 => Some(&self.exl3_v12_gemv_1nt_128_nox[2]),
            5 => Some(&self.exl3_v12_gemv_1nt_128_nox[3]),
            6 => Some(&self.exl3_v12_gemv_1nt_128_nox[4]),
            8 => Some(&self.exl3_v12_gemv_1nt_128_nox[5]),
            _ => None,
        }
    }

    pub fn exl3_gated_pk_nox_pipeline(
        &self,
        k_bits: u32,
        cb_id: u32,
    ) -> Option<&MetalPipeline> {
        if cb_id != 2 {
            return None;
        }
        match k_bits {
            2 => Some(&self.exl3_gated_pk_nox[0]),
            3 => Some(&self.exl3_gated_pk_nox[1]),
            4 => Some(&self.exl3_gated_pk_nox[2]),
            5 => Some(&self.exl3_gated_pk_nox[3]),
            6 => Some(&self.exl3_gated_pk_nox[4]),
            8 => Some(&self.exl3_gated_pk_nox[5]),
            _ => None,
        }
    }

    pub fn exl3_lm_head_topk_stage1_pipeline(&self, k_bits: u32, cb_id: u32) -> &MetalPipeline {
        let is_mul1 = usize::from(cb_id == 2);
        match k_bits {
            2 => &self.exl3_lm_head_topk_stage1[0][is_mul1],
            3 => &self.exl3_lm_head_topk_stage1[1][is_mul1],
            4 => &self.exl3_lm_head_topk_stage1[2][is_mul1],
            5 => &self.exl3_lm_head_topk_stage1[3][is_mul1],
            6 => &self.exl3_lm_head_topk_stage1[4][is_mul1],
            8 => &self.exl3_lm_head_topk_stage1[5][is_mul1],
            _ => &self.exl3_lm_head_topk_stage1_generic,
        }
    }

    pub fn exl3_lm_head_topk_stage1_tg256_pipeline(
        &self,
        k_bits: u32,
        cb_id: u32,
    ) -> Option<&MetalPipeline> {
        let is_mul1 = usize::from(cb_id == 2);
        exl3_kbits_slot(k_bits).map(|s| &self.exl3_lm_head_topk_stage1_tg256[s][is_mul1])
    }

    pub fn exl3_lm_head_topk_stage1_mt_pipeline(
        &self,
        k_bits: u32,
        cb_id: u32,
    ) -> Option<&MetalPipeline> {
        let is_mul1 = usize::from(cb_id == 2);
        exl3_kbits_slot(k_bits).map(|s| &self.exl3_lm_head_topk_stage1_mt[s][is_mul1])
    }

    pub fn exl3_v12_gemm_nox_pipeline(
        &self,
        t_count: usize,
        k_bits: u32,
        cb_id: u32,
    ) -> Option<&MetalPipeline> {
        if cb_id != 2 {
            return None;
        }
        let table = if t_count <= 4 {
            &self.exl3_v12_gemm_nox_t4
        } else {
            &self.exl3_v12_gemm_nox_t8
        };
        exl3_kbits_slot(k_bits).map(|s| &table[s])
    }

    pub fn exl3_v12_gemm_1nt_nox_t16_pipeline(
        &self,
        k_bits: u32,
        cb_id: u32,
    ) -> Option<&MetalPipeline> {
        if cb_id != 2 {
            return None;
        }
        exl3_kbits_slot(k_bits).map(|s| &self.exl3_v12_gemm_1nt_nox_t16[s])
    }

    pub fn exl3_gated_pk_nox_mt_pipeline(
        &self,
        t_count: usize,
        k_bits: u32,
        cb_id: u32,
    ) -> Option<&MetalPipeline> {
        if cb_id != 2 {
            return None;
        }
        let table = if t_count <= 4 {
            &self.exl3_gated_pk_nox_t4
        } else {
            &self.exl3_gated_pk_nox_t8
        };
        exl3_kbits_slot(k_bits).map(|s| &table[s])
    }

    pub fn exl3_gated_t1_interleaved_pipeline(
        &self,
        k_bits: u32,
        cb_id: u32,
    ) -> Option<&MetalPipeline> {
        let is_mul1 = usize::from(cb_id == 2);
        match k_bits {
            2 => Some(&self.exl3_gated_coal_t1_interleaved[0][is_mul1]),
            3 => Some(&self.exl3_gated_coal_t1_interleaved[1][is_mul1]),
            4 => Some(&self.exl3_gated_coal_t1_interleaved[2][is_mul1]),
            5 => Some(&self.exl3_gated_coal_t1_interleaved[3][is_mul1]),
            6 => Some(&self.exl3_gated_coal_t1_interleaved[4][is_mul1]),
            8 => Some(&self.exl3_gated_coal_t1_interleaved[5][is_mul1]),
            _ => None,
        }
    }

    pub fn exl3_gated_u4_1nt_pipeline(
        &self,
        k_bits: u32,
        cb_id: u32,
    ) -> Option<&MetalPipeline> {
        let is_mul1 = usize::from(cb_id == 2);
        match k_bits {
            2 => Some(&self.exl3_gated_u4_1nt[0][is_mul1]),
            3 => Some(&self.exl3_gated_u4_1nt[1][is_mul1]),
            4 => Some(&self.exl3_gated_u4_1nt[2][is_mul1]),
            5 => Some(&self.exl3_gated_u4_1nt[3][is_mul1]),
            6 => Some(&self.exl3_gated_u4_1nt[4][is_mul1]),
            8 => Some(&self.exl3_gated_u4_1nt[5][is_mul1]),
            _ => None,
        }
    }

    pub fn exl3_v12_gemm_h16_pipeline(
        &self,
        t_count: usize,
        k_bits: u32,
        cb_id: u32,
    ) -> &MetalPipeline {
        let is_mul1 = usize::from(cb_id == 2);
        let (table, generic) = if t_count <= 4 {
            (
                &self.exl3_v12_gemm_coal_h16_t4,
                &self.exl3_v12_gemm_coal_h16_t4_generic,
            )
        } else {
            (
                &self.exl3_v12_gemm_coal_h16_t8,
                &self.exl3_v12_gemm_coal_h16_t8_generic,
            )
        };
        match k_bits {
            2 => &table[0][is_mul1],
            3 => &table[1][is_mul1],
            4 => &table[2][is_mul1],
            5 => &table[3][is_mul1],
            6 => &table[4][is_mul1],
            8 => &table[5][is_mul1],
            _ => generic,
        }
    }

    pub fn exl3_gated_interleaved_mt_reg_pipeline(
        &self,
        t_count: usize,
        k_bits: u32,
        cb_id: u32,
    ) -> &MetalPipeline {
        let is_mul1 = usize::from(cb_id == 2);
        let (table, generic) = if t_count <= 4 {
            (
                &self.exl3_gated_coal_interleaved_t4,
                &self.exl3_gated_coal_interleaved_t4_generic,
            )
        } else {
            (
                &self.exl3_gated_coal_interleaved_t8,
                &self.exl3_gated_coal_interleaved_t8_generic,
            )
        };
        match k_bits {
            2 => &table[0][is_mul1],
            3 => &table[1][is_mul1],
            4 => &table[2][is_mul1],
            5 => &table[3][is_mul1],
            6 => &table[4][is_mul1],
            8 => &table[5][is_mul1],
            _ => generic,
        }
    }

    pub fn exl3_gated_t1_pipeline(
        &self,
        gate_k_bits: u32,
        gate_cb_id: u32,
        up_k_bits: u32,
        up_cb_id: u32,
    ) -> &MetalPipeline {
        if gate_k_bits == up_k_bits && (gate_cb_id == 2) == (up_cb_id == 2) {
            let is_mul1 = usize::from(gate_cb_id == 2);
            match gate_k_bits {
                2 => &self.exl3_gated_coal_t1[0][is_mul1],
                3 => &self.exl3_gated_coal_t1[1][is_mul1],
                4 => &self.exl3_gated_coal_t1[2][is_mul1],
                5 => &self.exl3_gated_coal_t1[3][is_mul1],
                6 => &self.exl3_gated_coal_t1[4][is_mul1],
                8 => &self.exl3_gated_coal_t1[5][is_mul1],
                _ => &self.exl3_gated_coal_t1_generic,
            }
        } else {
            &self.exl3_gated_coal_t1_generic
        }
    }

    pub fn compile_and_load(ctx: &Arc<MetalContext>) -> Result<Self, QuantError> {
        let mut by_name: HashMap<&'static str, Arc<MetalLibrary>> = HashMap::new();
        let mut libs = Vec::with_capacity(6);
        for (name, src) in build_all_unified_msl_modules() {
            let lib = ctx.compile_library(&src)?;
            by_name.insert(name, Arc::clone(&lib));
            libs.push(lib);
        }

        let m_lin = by_name
            .get("msl_linear")
            .ok_or_else(|| QuantError::CodecError("missing compiled library msl_linear".into()))?;
        let m_gguf = by_name
            .get("msl_gguf_native")
            .ok_or_else(|| QuantError::CodecError("missing compiled library msl_gguf_native".into()))?;
        let m_exl3 = by_name
            .get("msl_exl3")
            .ok_or_else(|| QuantError::CodecError("missing compiled library msl_exl3".into()))?;
        let m_tr = by_name
            .get("msl_transformer")
            .ok_or_else(|| QuantError::CodecError("missing compiled library msl_transformer".into()))?;
        let m_moe = by_name
            .get("msl_moe_lmhead")
            .ok_or_else(|| QuantError::CodecError("missing compiled library msl_moe_lmhead".into()))?;
        let m_mla_quest = by_name
            .get("msl_mla_quest")
            .ok_or_else(|| QuantError::CodecError("missing compiled library msl_mla_quest".into()))?;

        let exl3_v12_gemv = [
            [
                m_exl3.pipeline("exl3_v12_gemv_k2_m0")?,
                m_exl3.pipeline("exl3_v12_gemv_k2_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_v12_gemv_k3_m0")?,
                m_exl3.pipeline("exl3_v12_gemv_k3_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_v12_gemv_k4_m0")?,
                m_exl3.pipeline("exl3_v12_gemv_k4_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_v12_gemv_k5_m0")?,
                m_exl3.pipeline("exl3_v12_gemv_k5_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_v12_gemv_k6_m0")?,
                m_exl3.pipeline("exl3_v12_gemv_k6_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_v12_gemv_k8_m0")?,
                m_exl3.pipeline("exl3_v12_gemv_k8_m1")?,
            ],
        ];

        let exl3_v12_gemv_coal = [
            [
                m_exl3.pipeline("exl3_v12_gemv_coal_k2_m0")?,
                m_exl3.pipeline("exl3_v12_gemv_coal_k2_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_v12_gemv_coal_k3_m0")?,
                m_exl3.pipeline("exl3_v12_gemv_coal_k3_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_v12_gemv_coal_k4_m0")?,
                m_exl3.pipeline("exl3_v12_gemv_coal_k4_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_v12_gemv_coal_k5_m0")?,
                m_exl3.pipeline("exl3_v12_gemv_coal_k5_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_v12_gemv_coal_k6_m0")?,
                m_exl3.pipeline("exl3_v12_gemv_coal_k6_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_v12_gemv_coal_k8_m0")?,
                m_exl3.pipeline("exl3_v12_gemv_coal_k8_m1")?,
            ],
        ];

        let exl3_gated_coal_t1 = [
            [
                m_exl3.pipeline("exl3_gated_coal_t1_k2_m0")?,
                m_exl3.pipeline("exl3_gated_coal_t1_k2_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_gated_coal_t1_k3_m0")?,
                m_exl3.pipeline("exl3_gated_coal_t1_k3_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_gated_coal_t1_k4_m0")?,
                m_exl3.pipeline("exl3_gated_coal_t1_k4_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_gated_coal_t1_k5_m0")?,
                m_exl3.pipeline("exl3_gated_coal_t1_k5_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_gated_coal_t1_k6_m0")?,
                m_exl3.pipeline("exl3_gated_coal_t1_k6_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_gated_coal_t1_k8_m0")?,
                m_exl3.pipeline("exl3_gated_coal_t1_k8_m1")?,
            ],
        ];
        let exl3_v12_gemv_coal_h16 = [
            [
                m_exl3.pipeline("exl3_v12_gemv_coal_h16_k2_m0")?,
                m_exl3.pipeline("exl3_v12_gemv_coal_h16_k2_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_v12_gemv_coal_h16_k3_m0")?,
                m_exl3.pipeline("exl3_v12_gemv_coal_h16_k3_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_v12_gemv_coal_h16_k4_m0")?,
                m_exl3.pipeline("exl3_v12_gemv_coal_h16_k4_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_v12_gemv_coal_h16_k5_m0")?,
                m_exl3.pipeline("exl3_v12_gemv_coal_h16_k5_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_v12_gemv_coal_h16_k6_m0")?,
                m_exl3.pipeline("exl3_v12_gemv_coal_h16_k6_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_v12_gemv_coal_h16_k8_m0")?,
                m_exl3.pipeline("exl3_v12_gemv_coal_h16_k8_m1")?,
            ],
        ];
        let exl3_gated_coal_t1_interleaved = [
            [
                m_exl3.pipeline("exl3_gated_coal_t1_interleaved_k2_m0")?,
                m_exl3.pipeline("exl3_gated_coal_t1_interleaved_k2_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_gated_coal_t1_interleaved_k3_m0")?,
                m_exl3.pipeline("exl3_gated_coal_t1_interleaved_k3_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_gated_coal_t1_interleaved_k4_m0")?,
                m_exl3.pipeline("exl3_gated_coal_t1_interleaved_k4_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_gated_coal_t1_interleaved_k5_m0")?,
                m_exl3.pipeline("exl3_gated_coal_t1_interleaved_k5_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_gated_coal_t1_interleaved_k6_m0")?,
                m_exl3.pipeline("exl3_gated_coal_t1_interleaved_k6_m1")?,
            ],
            [
                m_exl3.pipeline("exl3_gated_coal_t1_interleaved_k8_m0")?,
                m_exl3.pipeline("exl3_gated_coal_t1_interleaved_k8_m1")?,
            ],
        ];
        let load_exl3_grid = |prefix: &str| -> Result<[[MetalPipeline; 2]; 6], QuantError> {
            Ok([
                [
                    m_exl3.pipeline(&format!("{prefix}_k2_m0"))?,
                    m_exl3.pipeline(&format!("{prefix}_k2_m1"))?,
                ],
                [
                    m_exl3.pipeline(&format!("{prefix}_k3_m0"))?,
                    m_exl3.pipeline(&format!("{prefix}_k3_m1"))?,
                ],
                [
                    m_exl3.pipeline(&format!("{prefix}_k4_m0"))?,
                    m_exl3.pipeline(&format!("{prefix}_k4_m1"))?,
                ],
                [
                    m_exl3.pipeline(&format!("{prefix}_k5_m0"))?,
                    m_exl3.pipeline(&format!("{prefix}_k5_m1"))?,
                ],
                [
                    m_exl3.pipeline(&format!("{prefix}_k6_m0"))?,
                    m_exl3.pipeline(&format!("{prefix}_k6_m1"))?,
                ],
                [
                    m_exl3.pipeline(&format!("{prefix}_k8_m0"))?,
                    m_exl3.pipeline(&format!("{prefix}_k8_m1"))?,
                ],
            ])
        };
        let exl3_v12_gemm_coal_h16_t4 = load_exl3_grid("exl3_v12_gemm_coal_h16_t4")?;
        let exl3_v12_gemm_coal_h16_t8 = load_exl3_grid("exl3_v12_gemm_coal_h16_t8")?;
        let exl3_gated_coal_interleaved_t4 = load_exl3_grid("exl3_gated_coal_interleaved_t4")?;
        let exl3_gated_coal_interleaved_t8 = load_exl3_grid("exl3_gated_coal_interleaved_t8")?;
        let exl3_lm_head_topk_stage1 = load_exl3_grid("exl3_lm_head_topk_stage1")?;
        let exl3_lm_head_topk_stage1_tg256 = load_exl3_grid("exl3_lm_head_topk_stage1_tg256")?;
        let exl3_lm_head_topk_stage1_mt = load_exl3_grid("exl3_lm_head_topk_stage1_mt")?;
        let exl3_v12_gemv_u4_1nt = load_exl3_grid("exl3_v12_gemv_u4_1nt")?;
        let exl3_gated_u4_1nt = load_exl3_grid("exl3_gated_u4_1nt")?;
        let load_exl3_k6 = |prefix: &str| -> Result<[MetalPipeline; 6], QuantError> {
            Ok([
                m_exl3.pipeline(&format!("{prefix}_k2"))?,
                m_exl3.pipeline(&format!("{prefix}_k3"))?,
                m_exl3.pipeline(&format!("{prefix}_k4"))?,
                m_exl3.pipeline(&format!("{prefix}_k5"))?,
                m_exl3.pipeline(&format!("{prefix}_k6"))?,
                m_exl3.pipeline(&format!("{prefix}_k8"))?,
            ])
        };
        let exl3_v12_gemv_1nt_128_nox = load_exl3_k6("exl3_v12_gemv_1nt_128_nox")?;
        let exl3_gated_pk_nox = load_exl3_k6("exl3_gated_pk_nox")?;
        let exl3_v12_gemm_nox_t4 = load_exl3_k6("exl3_v12_gemm_nox_t4")?;
        let exl3_v12_gemm_nox_t8 = load_exl3_k6("exl3_v12_gemm_nox_t8")?;
        let exl3_v12_gemm_1nt_nox_t16 = load_exl3_k6("exl3_v12_gemm_1nt_nox_t16")?;
        let exl3_gated_pk_nox_t4 = load_exl3_k6("exl3_gated_pk_nox_t4")?;
        let exl3_gated_pk_nox_t8 = load_exl3_k6("exl3_gated_pk_nox_t8")?;

        let gemm_nax_bf16 = if let Some(m_nax) = ctx.compile_library_nax(&build_msl_nax_module())? {
            let p = m_nax.pipeline("gemm_nax_bf16")?;
            libs.push(m_nax);
            Some(p)
        } else {
            None
        };

        let mma_enabled = ctx.info.supports_simdgroup_matrix
            && !matches!(
                std::env::var("DANLU_METAL_MMA").ok()
                    .as_deref()
                    .map(str::trim),
                Some("0" | "false" | "FALSE" | "off" | "OFF")
            );

        Ok(Self {
            _libs: libs,
            supports_simdgroup_matrix: mma_enabled,
            gemv_bf16: m_lin.pipeline("gemv_bf16")?,
            linear_bf16: m_lin.pipeline("linear_bf16")?,
            gemm_mma_bf16: m_lin.pipeline("gemm_mma_bf16")?,
            gemv_fp8: m_lin.pipeline("gemv_fp8")?,
            linear_fp8: m_lin.pipeline("linear_fp8")?,
            gemm_mma_fp8: m_lin.pipeline("gemm_mma_fp8")?,
            gemv_nvfp4: m_lin.pipeline("gemv_nvfp4")?,
            gemv_nvfp4_vec: m_lin.pipeline("gemv_nvfp4_vec")?,
            gemv_nvfp4_had: m_lin.pipeline("gemv_nvfp4_had")?,
            linear_nvfp4: m_lin.pipeline("linear_nvfp4")?,
            gemm_mma_nvfp4: m_lin.pipeline("gemm_mma_nvfp4")?,
            gemm_mma_few_nvfp4: m_lin.pipeline("gemm_mma_few_nvfp4")?,
            gemv_q4k_t1_bf16: m_gguf.pipeline("gemv_q4k_t1_bf16")?,
            gemv_q4k_vec: m_gguf.pipeline("gemv_q4k_vec")?,
            linear_q4k_bf16: m_gguf.pipeline("linear_q4k_bf16")?,
            gemm_mma_q4k: m_gguf.pipeline("gemm_mma_q4k")?,
            gemv_iq4xs_t1_bf16: m_gguf.pipeline("gemv_iq4xs_t1_bf16")?,
            gemv_iq4xs_vec: m_gguf.pipeline("gemv_iq4xs_vec")?,
            linear_iq4xs_bf16: m_gguf.pipeline("linear_iq4xs_bf16")?,
            gemm_mma_iq4xs: m_gguf.pipeline("gemm_mma_iq4xs")?,
            gemm_mma_few_iq4xs: m_gguf.pipeline("gemm_mma_few_iq4xs")?,
            gemv_q5k_t1_bf16: m_gguf.pipeline("gemv_q5k_t1_bf16")?,
            gemv_q5k_vec: m_gguf.pipeline("gemv_q5k_vec")?,
            linear_q5k_bf16: m_gguf.pipeline("linear_q5k_bf16")?,
            gemm_mma_q5k: m_gguf.pipeline("gemm_mma_q5k")?,
            gemv_q6k_t1_bf16: m_gguf.pipeline("gemv_q6k_t1_bf16")?,
            gemv_q6k_vec: m_gguf.pipeline("gemv_q6k_vec")?,
            linear_q6k_bf16: m_gguf.pipeline("linear_q6k_bf16")?,
            gemm_mma_q6k: m_gguf.pipeline("gemm_mma_q6k")?,
            gemv_q8_0_t1_bf16: m_gguf.pipeline("gemv_q8_0_t1_bf16")?,
            gemv_q8_0_vec: m_gguf.pipeline("gemv_q8_0_vec")?,
            gemv_q8_0_multi: m_gguf.pipeline("gemv_q8_0_multi")?,
            linear_q8_0_bf16: m_gguf.pipeline("linear_q8_0_bf16")?,
            gemm_mma_q8_0: m_gguf.pipeline("gemm_mma_q8_0")?,
            gemv_iq4nl_t1_bf16: m_gguf.pipeline("gemv_iq4nl_t1_bf16")?,
            gemv_iq4nl_vec: m_gguf.pipeline("gemv_iq4nl_vec")?,
            linear_iq4nl_bf16: m_gguf.pipeline("linear_iq4nl_bf16")?,
            gemm_mma_iq4nl: m_gguf.pipeline("gemm_mma_iq4nl")?,
            gemm_mma_few_iq4nl: m_gguf.pipeline("gemm_mma_few_iq4nl")?,
            gemm_mma_few_bf16: m_lin.pipeline("gemm_mma_few_bf16")?,
            gemm_mma_few_fp8: m_lin.pipeline("gemm_mma_few_fp8")?,
            gemm_mma_few_q4k: m_gguf.pipeline("gemm_mma_few_q4k")?,
            gemm_mma_few_q5k: m_gguf.pipeline("gemm_mma_few_q5k")?,
            gemm_mma_few_q6k: m_gguf.pipeline("gemm_mma_few_q6k")?,
            gemm_mma_few_q8_0: m_gguf.pipeline("gemm_mma_few_q8_0")?,
            moe_up_act_q4k: m_gguf.pipeline("moe_up_act_q4k")?,
            moe_up_act_q5k: m_gguf.pipeline("moe_up_act_q5k")?,
            moe_up_act_q6k: m_gguf.pipeline("moe_up_act_q6k")?,
            moe_up_act_q8_0: m_gguf.pipeline("moe_up_act_q8_0")?,
            moe_up_act_iq4xs: m_gguf.pipeline("moe_up_act_iq4xs")?,
            moe_up_act_iq4nl: m_gguf.pipeline("moe_up_act_iq4nl")?,
            moe_down_combine_q4k: m_gguf.pipeline("moe_down_combine_q4k")?,
            moe_down_combine_q5k: m_gguf.pipeline("moe_down_combine_q5k")?,
            moe_down_combine_q6k: m_gguf.pipeline("moe_down_combine_q6k")?,
            moe_down_combine_q8_0: m_gguf.pipeline("moe_down_combine_q8_0")?,
            moe_down_combine_iq4xs: m_gguf.pipeline("moe_down_combine_iq4xs")?,
            moe_down_combine_iq4nl: m_gguf.pipeline("moe_down_combine_iq4nl")?,
            moe_up_act_q4k_grouped: m_gguf.pipeline("moe_up_act_q4k_grouped")?,
            moe_up_act_q5k_grouped: m_gguf.pipeline("moe_up_act_q5k_grouped")?,
            moe_up_act_q6k_grouped: m_gguf.pipeline("moe_up_act_q6k_grouped")?,
            moe_up_act_q8_0_grouped: m_gguf.pipeline("moe_up_act_q8_0_grouped")?,
            moe_up_act_iq4xs_grouped: m_gguf.pipeline("moe_up_act_iq4xs_grouped")?,
            moe_up_act_iq4nl_grouped: m_gguf.pipeline("moe_up_act_iq4nl_grouped")?,
            moe_down_combine_q4k_grouped: m_gguf.pipeline("moe_down_combine_q4k_grouped")?,
            moe_down_combine_q5k_grouped: m_gguf.pipeline("moe_down_combine_q5k_grouped")?,
            moe_down_combine_q6k_grouped: m_gguf.pipeline("moe_down_combine_q6k_grouped")?,
            moe_down_combine_q8_0_grouped: m_gguf.pipeline("moe_down_combine_q8_0_grouped")?,
            moe_down_combine_iq4xs_grouped: m_gguf.pipeline("moe_down_combine_iq4xs_grouped")?,
            moe_down_combine_iq4nl_grouped: m_gguf.pipeline("moe_down_combine_iq4nl_grouped")?,
            splitk_reduce_bf16: m_lin.pipeline("splitk_reduce_bf16")?,
            gemm_nax_bf16,
            embed_gather_scaled_bf16: m_tr.pipeline("embed_gather_scaled_bf16")?,
            rmsnorm_bf16: m_tr.pipeline("rmsnorm_bf16")?,
            residual_add_rmsnorm_bf16: m_tr.pipeline("residual_add_rmsnorm_bf16")?,
            post_norm_residual_pre_norm_bf16: m_tr.pipeline("post_norm_residual_pre_norm_bf16")?,
            qk_norm_rope_paged_kv_append: m_tr.pipeline("qk_norm_rope_paged_kv_append")?,
            qk_norm_rope_paged_kv_append_batch: m_tr.pipeline("qk_norm_rope_paged_kv_append_batch")?,
            paged_gqa_flash_decode: m_tr.pipeline("paged_gqa_flash_decode")?,
            paged_gqa_flash_decode_batch: m_tr.pipeline("paged_gqa_flash_decode_batch")?,
            paged_gqa_prefill_causal: m_tr.pipeline("paged_gqa_prefill_causal")?,
            paged_gqa_steel_prefill_causal: m_tr.pipeline_with_constants(
                "paged_gqa_steel_prefill",
                &[(0, true)],
            )?,
            paged_gqa_steel_prefill: m_tr.pipeline_with_constants(
                "paged_gqa_steel_prefill",
                &[(0, false)],
            )?,
            sdpa_vector_2pass_stage1: m_tr.pipeline("sdpa_vector_2pass_stage1")?,
            sdpa_vector_2pass_reduce: m_tr.pipeline("sdpa_vector_2pass_reduce")?,
            qk_norm_rope_tq_kv_append: m_tr.pipeline("qk_norm_rope_tq_kv_append")?,
            qk_norm_rope_tq_kv_append_batch: m_tr.pipeline("qk_norm_rope_tq_kv_append_batch")?,
            paged_gqa_tq_decode: m_tr.pipeline("paged_gqa_tq_decode")?,
            paged_gqa_tq_decode_batch: m_tr.pipeline("paged_gqa_tq_decode_batch")?,
            paged_gqa_tq_prefill: m_tr.pipeline("paged_gqa_tq_prefill")?,
            logit_softcap_f32: m_tr.pipeline("logit_softcap_f32")?,
            mul_sigmoid_inplace_bf16: m_tr.pipeline("mul_sigmoid_inplace_bf16")?,
            hadamard16_bf16: m_tr.pipeline("hadamard16_bf16")?,
            moe_route_and_shared_gate: m_moe.pipeline("moe_route_and_shared_gate")?,
            moe_route_sigmoid_and_shared_gate: m_moe.pipeline("moe_route_sigmoid_and_shared_gate")?,
            moe_group_active_experts: m_moe.pipeline("moe_group_active_experts")?,
            moe_up_act_bf16: m_moe.pipeline("moe_up_act_bf16")?,
            moe_up_act_fp8: m_moe.pipeline("moe_up_act_fp8")?,
            moe_up_act_nvfp4: m_moe.pipeline("moe_up_act_nvfp4")?,
            moe_down_combine_bf16: m_moe.pipeline("moe_down_combine_bf16")?,
            moe_down_combine_fp8: m_moe.pipeline("moe_down_combine_fp8")?,
            moe_down_combine_nvfp4: m_moe.pipeline("moe_down_combine_nvfp4")?,
            moe_up_act_bf16_nr16: m_moe.pipeline("moe_up_act_bf16_nr16")?,
            moe_up_act_fp8_nr16: m_moe.pipeline("moe_up_act_fp8_nr16")?,
            moe_up_act_nvfp4_nr16: m_moe.pipeline("moe_up_act_nvfp4_nr16")?,
            moe_down_combine_bf16_nr16: m_moe.pipeline("moe_down_combine_bf16_nr16")?,
            moe_down_combine_fp8_nr16: m_moe.pipeline("moe_down_combine_fp8_nr16")?,
            moe_down_combine_nvfp4_nr16: m_moe.pipeline("moe_down_combine_nvfp4_nr16")?,
            moe_reduce_bf16: m_moe.pipeline("moe_reduce_bf16")?,
            lm_head_logits_bf16: m_moe.pipeline("lm_head_logits_bf16")?,
            lm_head_logits_fp8: m_moe.pipeline("lm_head_logits_fp8")?,
            lm_head_logits_nvfp4: m_moe.pipeline("lm_head_logits_nvfp4")?,
            lm_head_topk_stage1_bf16: m_moe.pipeline("lm_head_topk_stage1_bf16")?,
            lm_head_topk_stage1_fp8: m_moe.pipeline("lm_head_topk_stage1_fp8")?,
            lm_head_topk_stage1_nvfp4: m_moe.pipeline("lm_head_topk_stage1_nvfp4")?,
            lm_head_topk_reduce: m_moe.pipeline("lm_head_topk_reduce")?,
            dequant_exl3_tiles_bf16: m_exl3.pipeline("dequant_exl3_tiles_bf16")?,
            exl3_wht128_rows_suh_bf16: m_exl3.pipeline("exl3_wht128_rows_suh_bf16")?,
            exl3_wht128_cols_svh_bf16: m_exl3.pipeline("exl3_wht128_cols_svh_bf16")?,
            exl3_prep_wht128_bf16: m_exl3.pipeline("exl3_prep_wht128_bf16")?,
            exl3_prep_wht128_pair_bf16: m_exl3.pipeline("exl3_prep_wht128_pair_bf16")?,
            exl3_prep_wht128_triple_bf16: m_exl3.pipeline("exl3_prep_wht128_triple_bf16")?,
            exl3_prep_wht128_h16: m_exl3.pipeline("exl3_prep_wht128_h16")?,
            exl3_prep_wht128_pair_h16: m_exl3.pipeline("exl3_prep_wht128_pair_h16")?,
            exl3_prep_wht128_triple_h16: m_exl3.pipeline("exl3_prep_wht128_triple_h16")?,
            rmsnorm_exl3_prep_wht128_h16: m_exl3.pipeline("rmsnorm_exl3_prep_wht128_h16")?,
            rmsnorm_exl3_prep_wht128_pair_h16: m_exl3
                .pipeline("rmsnorm_exl3_prep_wht128_pair_h16")?,
            rmsnorm_exl3_prep_wht128_pair_xsum_h16: m_exl3
                .pipeline("rmsnorm_exl3_prep_wht128_pair_xsum_h16")?,
            exl3_finish_wht128_svh: m_exl3.pipeline("exl3_finish_wht128_svh")?,
            exl3_finish_wht128_svh_xsum: m_exl3.pipeline("exl3_finish_wht128_svh_xsum")?,
            exl3_finish_gated_wht128_svh: m_exl3.pipeline("exl3_finish_gated_wht128_svh")?,
            exl3_finish_gated_silu_prep_down_h16: m_exl3
                .pipeline("exl3_finish_gated_silu_prep_down_h16")?,
            exl3_finish_gated_silu_prep_down_xsum_h16: m_exl3
                .pipeline("exl3_finish_gated_silu_prep_down_xsum_h16")?,
            exl3_v12_gemv,
            exl3_v12_gemv_generic: m_exl3.pipeline("exl3_v12_gemv_generic")?,
            exl3_v12_gemv_coal,
            exl3_v12_gemv_coal_generic: m_exl3.pipeline("exl3_v12_gemv_coal_generic")?,
            exl3_v12_gemv_coal_h16,
            exl3_v12_gemv_coal_h16_generic: m_exl3.pipeline("exl3_v12_gemv_coal_h16_generic")?,
            exl3_v12_gemv_u4_1nt,
            exl3_v12_gemv_1nt_128_nox,
            exl3_lm_head_topk_stage1,
            exl3_lm_head_topk_stage1_generic: m_exl3
                .pipeline("exl3_lm_head_topk_stage1_generic")?,
            exl3_lm_head_topk_stage1_tg256,
            exl3_lm_head_topk_stage1_mt,
            exl3_gated_coal: m_exl3.pipeline("exl3_gated_coal")?,
            exl3_gated_coal_t1,
            exl3_gated_coal_t1_generic: m_exl3.pipeline("exl3_gated_coal_t1_generic")?,
            exl3_gated_coal_t1_interleaved,
            exl3_gated_u4_1nt,
            exl3_gated_pk_nox,
            exl3_mma_few_coal: m_exl3.pipeline("exl3_mma_few_coal")?,
            exl3_mma_few_coal_h16: m_exl3.pipeline("exl3_mma_few_coal_h16")?,
            exl3_gated_coal_interleaved_mt: m_exl3.pipeline("exl3_gated_coal_interleaved_mt")?,
            exl3_v12_gemm_coal_h16_t4,
            exl3_v12_gemm_coal_h16_t4_generic: m_exl3
                .pipeline("exl3_v12_gemm_coal_h16_t4_generic")?,
            exl3_v12_gemm_coal_h16_t8,
            exl3_v12_gemm_coal_h16_t8_generic: m_exl3
                .pipeline("exl3_v12_gemm_coal_h16_t8_generic")?,
            exl3_v12_gemm_nox_t4,
            exl3_v12_gemm_nox_t8,
            exl3_v12_gemm_1nt_nox_t16,
            exl3_gated_coal_interleaved_t4,
            exl3_gated_coal_interleaved_t4_generic: m_exl3
                .pipeline("exl3_gated_coal_interleaved_t4_generic")?,
            exl3_gated_coal_interleaved_t8,
            exl3_gated_coal_interleaved_t8_generic: m_exl3
                .pipeline("exl3_gated_coal_interleaved_t8_generic")?,
            exl3_gated_pk_nox_t4,
            exl3_gated_pk_nox_t8,
            exl3_gemm_mt8: m_exl3.pipeline("exl3_gemm_mt8")?,
            exl3_mma_gemm_8x8: m_exl3.pipeline("exl3_mma_gemm_8x8")?,
            exl3_mma_gemm_mt32: m_exl3.pipeline("exl3_mma_gemm_mt32")?,
            exl3_moe_prep_wht128: m_exl3.pipeline("exl3_moe_prep_wht128")?,
            moe_up_exl3_a2: m_exl3.pipeline("moe_up_exl3_a2")?,
            moe_down_combine_exl3_b2: m_exl3.pipeline("moe_down_combine_exl3_b2")?,
            exl3_moe_glu_prep_down: m_exl3.pipeline("exl3_moe_glu_prep_down")?,
            moe_down_combine_exl3_wide: m_exl3.pipeline("moe_down_combine_exl3_wide")?,
            mla_absorb_q_bf16: m_mla_quest.pipeline("mla_absorb_q_bf16")?,
            mla_latent_decode_bf16: m_mla_quest.pipeline("mla_latent_decode_bf16")?,
            mla_latent_decode_splitk_stage1: m_mla_quest
                .pipeline("mla_latent_decode_splitk_stage1")?,
            mla_latent_decode_splitk_reduce: m_mla_quest
                .pipeline("mla_latent_decode_splitk_reduce")?,
            mla_project_v_bf16: m_mla_quest.pipeline("mla_project_v_bf16")?,
            quest_update_page_bounds_bf16: m_mla_quest.pipeline("quest_update_page_bounds_bf16")?,
            quest_append_unrotated_bounds_bf16: m_mla_quest
                .pipeline("quest_append_unrotated_bounds_bf16")?,
            quest_score_pages_bf16: m_mla_quest.pipeline("quest_score_pages_bf16")?,
            quest_select_gqa_shared_pages: m_mla_quest.pipeline("quest_select_gqa_shared_pages")?,
            paged_gqa_quest_decode_bf16: m_mla_quest.pipeline("paged_gqa_quest_decode_bf16")?,
            swa_qk_norm_rope_ring_write_bf16: m_mla_quest
                .pipeline("swa_qk_norm_rope_ring_write_bf16")?,
            paged_gqa_swa_ring_decode: m_mla_quest.pipeline("paged_gqa_swa_ring_decode")?,
            paged_gqa_swa_ring_decode_splitk_stage1: m_mla_quest
                .pipeline("paged_gqa_swa_ring_decode_splitk_stage1")?,
            paged_gqa_swa_ring_prefill: m_mla_quest.pipeline("paged_gqa_swa_ring_prefill")?,
            mla_kv_rope_append_bf16: m_mla_quest.pipeline("mla_kv_rope_append_bf16")?,
            mla_kv_rope_tree_append_bf16: m_mla_quest.pipeline("mla_kv_rope_tree_append_bf16")?,
            mla_split_q_bf16: m_mla_quest.pipeline("mla_split_q_bf16")?,
            mla_absorb_q_batch_bf16: m_mla_quest.pipeline("mla_absorb_q_batch_bf16")?,
            mla_latent_prefill_bf16: m_mla_quest.pipeline("mla_latent_prefill_bf16")?,
            mla_latent_tree_verify_bf16: m_mla_quest.pipeline("mla_latent_tree_verify_bf16")?,
            mla_project_v_batch_bf16: m_mla_quest.pipeline("mla_project_v_batch_bf16")?,
            qk_norm_rope_tree_kv_append: m_tr.pipeline("qk_norm_rope_tree_kv_append")?,
            paged_gqa_tree_verify: m_tr.pipeline("paged_gqa_tree_verify")?,
            swa_qk_norm_rope_tree_write_bf16: m_mla_quest
                .pipeline("swa_qk_norm_rope_tree_write_bf16")?,
            paged_gqa_swa_ring_tree_verify: m_mla_quest
                .pipeline("paged_gqa_swa_ring_tree_verify")?,
            spec_verify_reject_sample: m_moe.pipeline("spec_verify_reject_sample")?,
        })
    }
}

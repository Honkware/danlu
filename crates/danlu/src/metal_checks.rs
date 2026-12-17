use danlu_ir::quant::WeightFormat;
use danlu_quant::blocks::{
    BlockIq4Nl, BlockIq4Xs, BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8_0, dequantize_tensor_to_f32,
    had_128_inplace,
};
use danlu_quant::msl::{
    MslAttnParams, MslEmbedParams, MslExl3GatedParams, MslExl3LinearParams, MslExl3MoeParams,
    MslLinearParams, MslLmHeadParams, MslMlaAppendParams, MslMlaParams, MslMlaPrefillParams,
    MslMoeFfnParams, MslNormParams, MslQkNormRopeParams, MslQkNormRopeTqParams, MslQuestParams,
    MslQuestSelectParams, MslQwen4EmbedParams, MslQwen4GdnConvParams, MslQwen4GdnFrontendParams,
    MslQwen4GdnOutNormParams, MslQwen4GdnRecParams, MslQwen4GdnRingCommitParams,
    MslQwen4GdnRingVerifyParams, MslQwen4GrDownParams, MslQwen4GrInjectParams,
    MslQwen4GrNormParams, MslQwen4GrUpParams, MslQwen4PleConvParams, MslQwen4PleDequantParams,
    MslQwen4PleGateParams, MslQwen4QsaAttnParams, MslQwen4QsaIdxParams, MslQwen4QsaMergeParams,
    MslQwen4QsaPrepParams, MslQwen4QsaTopkParams, MslSdpa2PassParams, MslSoftcapParams,
    MslSpecVerifyParams, MslSplitKReduceParams, MslTqAttnParams, MslTreeAttnParams,
    build_all_qwen4_msl_modules, build_all_unified_msl_modules, build_msl_nax_module,
    build_msl_qwen4_module,
};
use danlu_quant::tq::tq_packed_words_per_vec;
use danlu_quant::{
    MetalContext, MtlSize, TQ_SINK_TOKENS, TQ_WINDOW_TOKENS, tq_rotated_attention_oracle,
};
use danlu_runtime::metal::{
    MetalKernels, Qwen4MetalKernels, quantize_bf16_to_fp8_host, quantize_bf16_to_nvfp4_host,
};
use danlu_verify::kernel_check::CellTracker;

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

#[inline]
fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn lcg_next(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let top = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    top * 2.0 - 1.0
}

fn make_bf16_vec(len: usize, seed: u64, scale: f32) -> Vec<u16> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| f32_to_bf16_bits(lcg_next(&mut s) * scale))
        .collect()
}

fn make_f32_vec(len: usize, seed: u64, scale: f32, bias: f32) -> Vec<f32> {
    let mut s = seed ^ 0xA24B_AED4_963E_E407;
    (0..len)
        .map(|_| lcg_next(&mut s) * scale + bias)
        .collect()
}

fn cosine_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na <= 0.0 || nb <= 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn compare_vectors(label: &str, got: &[f32], expected: &[f32], min_cos: f64, max_allowed_abs: Option<f32>) -> Result<(), String> {
    if got.len() != expected.len() {
        return Err(format!("{label}: length mismatch ({} vs {})", got.len(), expected.len()));
    }
    let mut max_abs = 0.0f32;
    for (&g, &e) in got.iter().zip(expected) {
        if !g.is_finite() {
            return Err(format!("{label}: non-finite GPU output {g}"));
        }
        max_abs = max_abs.max((g - e).abs());
    }
    let cos = cosine_f64(got, expected);
    if cos < min_cos {
        return Err(format!("{label}: cosine {cos:.6} < {min_cos:.6} (max_abs={max_abs:.5})"));
    }
    if let Some(limit) = max_allowed_abs
        && max_abs > limit
    {
        return Err(format!("{label}: max_abs {max_abs:.5} > {limit:.5} (cos={cos:.6})"));
    }
    Ok(())
}

fn check_balanced_delimiters(src: &str, name: &str) -> Result<(), String> {
    let mut braces = 0isize;
    let mut parens = 0isize;
    for ch in src.chars() {
        match ch {
            '{' => braces += 1,
            '}' => {
                braces -= 1;
                if braces < 0 {
                    return Err(format!("{name}: unmatched closing brace"));
                }
            }
            '(' => parens += 1,
            ')' => {
                parens -= 1;
                if parens < 0 {
                    return Err(format!("{name}: unmatched closing paren"));
                }
            }
            _ => {}
        }
    }
    if braces != 0 || parens != 0 {
        return Err(format!("{name}: unbalanced delimiters (braces={braces}, parens={parens})"));
    }
    Ok(())
}

pub fn run_metal_checks(
    tracker: &mut CellTracker,
    matches_filter: &dyn Fn(&str) -> bool,
    has_metal_driver: bool,
) -> anyhow::Result<()> {
    if matches_filter("msl.static_oracle") {
        tracker.run_cell("msl.static_oracle", cell_msl_static_oracle)?;
    }

    if has_metal_driver {
        if matches_filter("metal.shader_compile_all") {
            tracker.run_cell("metal.shader_compile_all", cell_shader_compile_all)?;
        }
        if matches_filter("metal.linear_parity") {
            tracker.run_cell("metal.linear_parity", cell_linear_parity)?;
        }
        if matches_filter("metal.gguf_native_parity") {
            tracker.run_cell("metal.gguf_native_parity", cell_gguf_native_parity)?;
        }
        if matches_filter("metal.exl3_parity") {
            tracker.run_cell("metal.exl3_parity", cell_exl3_parity)?;
        }
        if matches_filter("metal.transformer_parity") {
            tracker.run_cell("metal.transformer_parity", cell_transformer_parity)?;
        }
        if matches_filter("metal.tq_kv_parity") {
            tracker.run_cell("metal.tq_kv_parity", cell_tq_kv_parity)?;
        }
        if matches_filter("metal.gdn_fused_parity") {
            tracker.run_cell("metal.gdn_fused_parity", cell_gdn_fused_parity)?;
        }
        if matches_filter("metal.qwen4_parity") {
            tracker.run_cell("metal.qwen4_parity", cell_qwen4_parity)?;
        }
        if matches_filter("metal.mla_quest_parity") {
            tracker.run_cell("metal.mla_quest_parity", cell_mla_quest_parity)?;
        }
    }

    Ok(())
}

fn cell_msl_static_oracle() -> Result<(), String> {
    let modules = build_all_unified_msl_modules();
    if modules.len() != 6 {
        return Err(format!("expected 6 unified MSL modules, got {}", modules.len()));
    }
    let expected = [
        (
            "msl_linear",
            [
                "gemv_bf16",
                "linear_bf16",
                "gemm_mma_bf16",
                "gemv_fp8",
                "linear_fp8",
                "gemm_mma_fp8",
                "gemv_nvfp4",
                "gemv_nvfp4_had",
                "linear_nvfp4",
                "gemm_mma_nvfp4",
                "gemm_mma_few_bf16",
                "gemm_mma_few_fp8",
                "splitk_reduce_bf16",
                "gemv_nvfp4_vec",
                "gemm_mma_few_nvfp4",
            ]
            .as_slice(),
        ),
        (
            "msl_gguf_native",
            [
                "gemv_q4k_t1_bf16",
                "linear_q4k_bf16",
                "gemm_mma_q4k",
                "gemv_iq4nl_t1_bf16",
                "linear_iq4nl_bf16",
                "gemm_mma_iq4nl",
                "gemv_iq4xs_t1_bf16",
                "linear_iq4xs_bf16",
                "gemm_mma_iq4xs",
                "gemv_q5k_t1_bf16",
                "linear_q5k_bf16",
                "gemm_mma_q5k",
                "gemv_q6k_t1_bf16",
                "linear_q6k_bf16",
                "gemm_mma_q6k",
                "gemv_q8_0_t1_bf16",
                "linear_q8_0_bf16",
                "gemm_mma_q8_0",
                "gemm_mma_few_q4k",
                "gemm_mma_few_q5k",
                "gemm_mma_few_q6k",
                "gemm_mma_few_q8_0",
                "gemv_q4k_vec",
                "gemv_q5k_vec",
                "gemv_q6k_vec",
                "gemv_q8_0_vec",
                "gemv_iq4xs_vec",
                "gemv_iq4nl_vec",
                "gemm_mma_few_iq4xs",
                "gemm_mma_few_iq4nl",
                "moe_up_act_q4k",
                "moe_up_act_q5k",
                "moe_up_act_q6k",
                "moe_up_act_q8_0",
                "moe_up_act_iq4xs",
                "moe_up_act_iq4nl",
                "moe_down_combine_q4k",
                "moe_down_combine_q5k",
                "moe_down_combine_q6k",
                "moe_down_combine_q8_0",
                "moe_down_combine_iq4xs",
                "moe_down_combine_iq4nl",
                "gemv_q8_0_multi",
                "moe_up_act_q4k_grouped",
                "moe_up_act_q5k_grouped",
                "moe_up_act_q6k_grouped",
                "moe_up_act_q8_0_grouped",
                "moe_up_act_iq4xs_grouped",
                "moe_up_act_iq4nl_grouped",
                "moe_down_combine_q4k_grouped",
                "moe_down_combine_q5k_grouped",
                "moe_down_combine_q6k_grouped",
                "moe_down_combine_q8_0_grouped",
                "moe_down_combine_iq4xs_grouped",
                "moe_down_combine_iq4nl_grouped",
                "gemv_mlx_affine_vec",
                "linear_mlx_affine_bf16",
                "gemm_mma_mlx_affine",
                "gemm_mma_few_mlx_affine",
            ]
            .as_slice(),
        ),
        (
            "msl_exl3",
            [
                "dequant_exl3_tiles_bf16",
                "exl3_wht128_rows_suh_bf16",
                "exl3_wht128_cols_svh_bf16",
                "exl3_prep_wht128_bf16",
                "exl3_prep_wht128_pair_bf16",
                "exl3_prep_wht128_triple_bf16",
                "exl3_prep_wht128_h16",
                "exl3_prep_wht128_pair_h16",
                "exl3_prep_wht128_triple_h16",
                "rmsnorm_exl3_prep_wht128_h16",
                "rmsnorm_exl3_prep_wht128_pair_h16",
                "exl3_finish_wht128_svh",
                "exl3_finish_gated_wht128_svh",
                "exl3_finish_gated_silu_prep_down_h16",
                "exl3_v12_gemv_k2_m0",
                "exl3_v12_gemv_k2_m1",
                "exl3_v12_gemv_k3_m0",
                "exl3_v12_gemv_k3_m1",
                "exl3_v12_gemv_k4_m0",
                "exl3_v12_gemv_k4_m1",
                "exl3_v12_gemv_k5_m0",
                "exl3_v12_gemv_k5_m1",
                "exl3_v12_gemv_k6_m0",
                "exl3_v12_gemv_k6_m1",
                "exl3_v12_gemv_k8_m0",
                "exl3_v12_gemv_k8_m1",
                "exl3_v12_gemv_generic",
                "exl3_gemm_mt8",
                "exl3_mma_gemm_8x8",
                "exl3_mma_gemm_mt32",
                "exl3_moe_prep_wht128",
                "moe_up_exl3_a2",
                "moe_down_combine_exl3_b2",
                "exl3_moe_glu_prep_down",
                "moe_down_combine_exl3_wide",
                "exl3_v12_gemv_coal_k2_m0",
                "exl3_v12_gemv_coal_k2_m1",
                "exl3_v12_gemv_coal_k3_m0",
                "exl3_v12_gemv_coal_k3_m1",
                "exl3_v12_gemv_coal_k4_m0",
                "exl3_v12_gemv_coal_k4_m1",
                "exl3_v12_gemv_coal_k5_m0",
                "exl3_v12_gemv_coal_k5_m1",
                "exl3_v12_gemv_coal_k6_m0",
                "exl3_v12_gemv_coal_k6_m1",
                "exl3_v12_gemv_coal_k8_m0",
                "exl3_v12_gemv_coal_k8_m1",
                "exl3_v12_gemv_coal_generic",
                "exl3_v12_gemv_coal_h16_k2_m0",
                "exl3_v12_gemv_coal_h16_k2_m1",
                "exl3_v12_gemv_coal_h16_k3_m0",
                "exl3_v12_gemv_coal_h16_k3_m1",
                "exl3_v12_gemv_coal_h16_k4_m0",
                "exl3_v12_gemv_coal_h16_k4_m1",
                "exl3_v12_gemv_coal_h16_k5_m0",
                "exl3_v12_gemv_coal_h16_k5_m1",
                "exl3_v12_gemv_coal_h16_k6_m0",
                "exl3_v12_gemv_coal_h16_k6_m1",
                "exl3_v12_gemv_coal_h16_k8_m0",
                "exl3_v12_gemv_coal_h16_k8_m1",
                "exl3_v12_gemv_coal_h16_generic",
                "exl3_gated_coal",
                "exl3_gated_coal_t1_k2_m0",
                "exl3_gated_coal_t1_k2_m1",
                "exl3_gated_coal_t1_k3_m0",
                "exl3_gated_coal_t1_k3_m1",
                "exl3_gated_coal_t1_k4_m0",
                "exl3_gated_coal_t1_k4_m1",
                "exl3_gated_coal_t1_k5_m0",
                "exl3_gated_coal_t1_k5_m1",
                "exl3_gated_coal_t1_k6_m0",
                "exl3_gated_coal_t1_k6_m1",
                "exl3_gated_coal_t1_k8_m0",
                "exl3_gated_coal_t1_k8_m1",
                "exl3_gated_coal_t1_generic",
                "exl3_gated_coal_t1_interleaved_k2_m0",
                "exl3_gated_coal_t1_interleaved_k2_m1",
                "exl3_gated_coal_t1_interleaved_k3_m0",
                "exl3_gated_coal_t1_interleaved_k3_m1",
                "exl3_gated_coal_t1_interleaved_k4_m0",
                "exl3_gated_coal_t1_interleaved_k4_m1",
                "exl3_gated_coal_t1_interleaved_k5_m0",
                "exl3_gated_coal_t1_interleaved_k5_m1",
                "exl3_gated_coal_t1_interleaved_k6_m0",
                "exl3_gated_coal_t1_interleaved_k6_m1",
                "exl3_gated_coal_t1_interleaved_k8_m0",
                "exl3_gated_coal_t1_interleaved_k8_m1",
                "exl3_mma_few_coal",
                "exl3_mma_few_coal_h16",
                "exl3_gated_coal_interleaved_mt",
                "exl3_v12_gemm_coal_h16_t4_k2_m0",
                "exl3_v12_gemm_coal_h16_t4_k2_m1",
                "exl3_v12_gemm_coal_h16_t4_k3_m0",
                "exl3_v12_gemm_coal_h16_t4_k3_m1",
                "exl3_v12_gemm_coal_h16_t4_k4_m0",
                "exl3_v12_gemm_coal_h16_t4_k4_m1",
                "exl3_v12_gemm_coal_h16_t4_k5_m0",
                "exl3_v12_gemm_coal_h16_t4_k5_m1",
                "exl3_v12_gemm_coal_h16_t4_k6_m0",
                "exl3_v12_gemm_coal_h16_t4_k6_m1",
                "exl3_v12_gemm_coal_h16_t4_k8_m0",
                "exl3_v12_gemm_coal_h16_t4_k8_m1",
                "exl3_v12_gemm_coal_h16_t4_generic",
                "exl3_v12_gemm_coal_h16_t8_k2_m0",
                "exl3_v12_gemm_coal_h16_t8_k2_m1",
                "exl3_v12_gemm_coal_h16_t8_k3_m0",
                "exl3_v12_gemm_coal_h16_t8_k3_m1",
                "exl3_v12_gemm_coal_h16_t8_k4_m0",
                "exl3_v12_gemm_coal_h16_t8_k4_m1",
                "exl3_v12_gemm_coal_h16_t8_k5_m0",
                "exl3_v12_gemm_coal_h16_t8_k5_m1",
                "exl3_v12_gemm_coal_h16_t8_k6_m0",
                "exl3_v12_gemm_coal_h16_t8_k6_m1",
                "exl3_v12_gemm_coal_h16_t8_k8_m0",
                "exl3_v12_gemm_coal_h16_t8_k8_m1",
                "exl3_v12_gemm_coal_h16_t8_generic",
                "exl3_gated_coal_interleaved_t4_k2_m0",
                "exl3_gated_coal_interleaved_t4_k2_m1",
                "exl3_gated_coal_interleaved_t4_k3_m0",
                "exl3_gated_coal_interleaved_t4_k3_m1",
                "exl3_gated_coal_interleaved_t4_k4_m0",
                "exl3_gated_coal_interleaved_t4_k4_m1",
                "exl3_gated_coal_interleaved_t4_k5_m0",
                "exl3_gated_coal_interleaved_t4_k5_m1",
                "exl3_gated_coal_interleaved_t4_k6_m0",
                "exl3_gated_coal_interleaved_t4_k6_m1",
                "exl3_gated_coal_interleaved_t4_k8_m0",
                "exl3_gated_coal_interleaved_t4_k8_m1",
                "exl3_gated_coal_interleaved_t4_generic",
                "exl3_gated_coal_interleaved_t8_k2_m0",
                "exl3_gated_coal_interleaved_t8_k2_m1",
                "exl3_gated_coal_interleaved_t8_k3_m0",
                "exl3_gated_coal_interleaved_t8_k3_m1",
                "exl3_gated_coal_interleaved_t8_k4_m0",
                "exl3_gated_coal_interleaved_t8_k4_m1",
                "exl3_gated_coal_interleaved_t8_k5_m0",
                "exl3_gated_coal_interleaved_t8_k5_m1",
                "exl3_gated_coal_interleaved_t8_k6_m0",
                "exl3_gated_coal_interleaved_t8_k6_m1",
                "exl3_gated_coal_interleaved_t8_k8_m0",
                "exl3_gated_coal_interleaved_t8_k8_m1",
                "exl3_gated_coal_interleaved_t8_generic",
            ]
            .as_slice(),
        ),
        (
            "msl_transformer",
            [
                "embed_gather_scaled_bf16",
                "rmsnorm_bf16",
                "residual_add_rmsnorm_bf16",
                "post_norm_residual_pre_norm_bf16",
                "qk_norm_rope_paged_kv_append",
                "qk_norm_rope_tree_kv_append",
                "qk_norm_rope_paged_kv_append_batch",
                "paged_gqa_flash_decode",
                "paged_gqa_tree_verify",
                "paged_gqa_flash_decode_batch",
                "paged_gqa_prefill_causal",
                "sdpa_vector_2pass_stage1",
                "sdpa_vector_2pass_reduce",
                "paged_gqa_steel_prefill",
                "qk_norm_rope_tq_kv_append",
                "qk_norm_rope_tq_kv_append_batch",
                "paged_gqa_tq_decode",
                "paged_gqa_tq_decode_batch",
                "paged_gqa_tq_prefill",
                "logit_softcap_f32",
                "mul_sigmoid_inplace_bf16",
                "hadamard16_bf16",
            ]
            .as_slice(),
        ),
        (
            "msl_moe_lmhead",
            [
                "moe_route_and_shared_gate",
                "moe_route_sigmoid_and_shared_gate",
                "moe_group_active_experts",
                "moe_up_act_bf16",
                "moe_up_act_fp8",
                "moe_up_act_nvfp4",
                "moe_down_combine_bf16",
                "moe_down_combine_fp8",
                "moe_down_combine_nvfp4",
                "moe_up_act_bf16_nr16",
                "moe_up_act_fp8_nr16",
                "moe_up_act_nvfp4_nr16",
                "moe_down_combine_bf16_nr16",
                "moe_down_combine_fp8_nr16",
                "moe_down_combine_nvfp4_nr16",
                "moe_reduce_bf16",
                "lm_head_logits_bf16",
                "lm_head_logits_fp8",
                "lm_head_logits_nvfp4",
                "lm_head_topk_stage1_bf16",
                "lm_head_topk_stage1_fp8",
                "lm_head_topk_stage1_nvfp4",
                "lm_head_topk_reduce",
                "spec_verify_reject_sample",
            ]
            .as_slice(),
        ),
        (
            "msl_mla_quest",
            [
                "mla_absorb_q_bf16",
                "mla_latent_decode_bf16",
                "mla_latent_decode_splitk_stage1",
                "mla_latent_decode_splitk_reduce",
                "mla_project_v_bf16",
                "quest_update_page_bounds_bf16",
                "quest_append_unrotated_bounds_bf16",
                "quest_score_pages_bf16",
                "quest_select_gqa_shared_pages",
                "paged_gqa_quest_decode_bf16",
                "swa_qk_norm_rope_ring_write_bf16",
                "swa_qk_norm_rope_tree_write_bf16",
                "paged_gqa_swa_ring_decode",
                "paged_gqa_swa_ring_decode_splitk_stage1",
                "paged_gqa_swa_ring_prefill",
                "paged_gqa_swa_ring_tree_verify",
                "mla_kv_rope_append_bf16",
                "mla_kv_rope_tree_append_bf16",
                "mla_absorb_q_batch_bf16",
                "mla_latent_prefill_bf16",
                "mla_latent_tree_verify_bf16",
                "mla_project_v_batch_bf16",
                "mla_split_q_bf16",
            ]
            .as_slice(),
        ),
    ];

    let mut total_kernels = 0usize;
    for ((mod_name, src), (exp_name, kernels)) in modules.iter().zip(expected.iter()) {
        if mod_name != exp_name {
            return Err(format!("unexpected MSL module name {mod_name}, expected {exp_name}"));
        }
        if src.is_empty() {
            return Err(format!("empty MSL module {mod_name}"));
        }
        if !src.contains("#include <metal_stdlib>") || !src.contains("using namespace metal;") {
            return Err(format!("{mod_name}: missing Metal stdlib header"));
        }
        for forbidden in ["bfloat", "INFINITY", "isnan(", "div_ceil"] {
            if src.contains(forbidden) {
                return Err(format!("{mod_name}: contains forbidden token `{forbidden}`"));
            }
        }
        check_balanced_delimiters(src, mod_name)?;
        for &kernel in *kernels {
            let decl = format!("kernel void {kernel}(");
            if !src.contains(&decl) {
                return Err(format!("{mod_name}: missing `{decl}`"));
            }
            total_kernels += 1;
        }
    }
    if total_kernels < 129 {
        return Err(format!("expected >= 129 MSL kernels, verified {total_kernels}"));
    }

    let nax_src = build_msl_nax_module();
    check_balanced_delimiters(&nax_src, "msl_nax")?;
    if !nax_src.contains("kernel void gemm_nax_bf16(") {
        return Err("msl_nax missing gemm_nax_bf16".into());
    }

    let qwen4_modules = build_all_qwen4_msl_modules();
    if qwen4_modules.len() != 7 {
        return Err(format!("expected 7 Qwen4 MSL modules, got {}", qwen4_modules.len()));
    }
    let mut qwen4_total_kernels = 0usize;
    for (name, src) in &qwen4_modules {
        check_balanced_delimiters(src, name)?;
        for forbidden in ["bfloat", "INFINITY", "isnan(", "div_ceil"] {
            if src.contains(forbidden) {
                return Err(format!("Qwen4 MSL module `{name}` contains forbidden `{forbidden}`"));
            }
        }
        qwen4_total_kernels += src.matches("kernel void ").count();
    }
    if qwen4_total_kernels < 148 {
        return Err(format!(
            "expected >= 148 total Qwen4 MSL kernels, verified {qwen4_total_kernels}"
        ));
    }
    Ok(())
}

fn cell_shader_compile_all() -> Result<(), String> {
    let ctx = MetalContext::open(0).map_err(|e| e.to_string())?;
    MetalKernels::compile_all_eager(&ctx).map_err(|e| e.to_string())?;
    Qwen4MetalKernels::compile_and_load(&ctx).map_err(|e| e.to_string())?;
    Ok(())
}

fn cpu_linear_ref(x: &[f32], w: &[f32], t_count: usize, rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; t_count * rows];
    for t in 0..t_count {
        let xr = &x[t * cols..(t + 1) * cols];
        for r in 0..rows {
            let wr = &w[r * cols..(r + 1) * cols];
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc += xr[c] * wr[c];
            }
            out[t * rows + r] = acc;
        }
    }
    out
}

fn cell_linear_parity() -> Result<(), String> {
    let ctx = MetalContext::open(0).map_err(|e| e.to_string())?;
    let kernels = MetalKernels::compile_and_load(&ctx).map_err(|e| e.to_string())?;

    let rows = 64usize;
    let cols = 256usize;
    let t_max = 4usize;

    let x_bf16 = make_bf16_vec(t_max * cols, 101, 0.25);
    let w_bf16 = make_bf16_vec(rows * cols, 202, 0.2);
    let w_gated_bf16 = make_bf16_vec(2 * rows * cols, 303, 0.2);

    let x_f32: Vec<f32> = x_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
    let w_f32: Vec<f32> = w_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
    let w_gated_f32: Vec<f32> = w_gated_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();

    let x_dev = ctx.upload_pod(&x_bf16).map_err(|e| e.to_string())?;
    let w_dev = ctx.upload_pod(&w_bf16).map_err(|e| e.to_string())?;
    let w_gated_dev = ctx.upload_pod(&w_gated_bf16).map_err(|e| e.to_string())?;
    let out_bf16 = ctx.alloc_zeroed(t_max * rows * 2).map_err(|e| e.to_string())?;
    let out_f32 = ctx.alloc_zeroed(t_max * rows * 4).map_err(|e| e.to_string())?;
    let tg = MtlSize::new(256, 1, 1);

    let ref_t1 = cpu_linear_ref(&x_f32, &w_f32, 1, rows, cols);
    let ref_t4 = cpu_linear_ref(&x_f32, &w_f32, t_max, rows, cols);

    // BF16 gemv (T=1), linear (T=4), f32 epilogue (epilogue=1), and SiLU gated pair (epilogue=2).
    {
        let p_t1 = MslLinearParams {
            t_count: 1,
            rows: rows as u32,
            cols: cols as u32,
            epilogue: 0,
            use_hadamard: 0,
            _pad0: 0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.gemv_bf16);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &w_dev, 0);
            enc.set_buffer(2, &out_bf16, 0);
            enc.set_buffer(3, &out_f32, 0);
            enc.set_bytes(4, &p_t1);
            enc.dispatch_threadgroups(MtlSize::grid_1d(rows.div_ceil(8)), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut got_b = vec![0u16; rows];
        out_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
        let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        compare_vectors("gemv_bf16", &got, &ref_t1, 0.9999, Some(0.05))?;

        let p_t4 = MslLinearParams {
            t_count: t_max as u32,
            rows: rows as u32,
            cols: cols as u32,
            epilogue: 0,
            use_hadamard: 0,
            _pad0: 0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.linear_bf16);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &w_dev, 0);
            enc.set_buffer(2, &out_bf16, 0);
            enc.set_buffer(3, &out_f32, 0);
            enc.set_bytes(4, &p_t4);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows.div_ceil(8), t_max.div_ceil(8)), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut got_b = vec![0u16; t_max * rows];
        out_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
        let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        compare_vectors("linear_bf16", &got, &ref_t4, 0.9999, Some(0.05))?;

        let p_f32 = MslLinearParams { epilogue: 1, ..p_t4 };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.linear_bf16);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &w_dev, 0);
            enc.set_buffer(2, &out_bf16, 0);
            enc.set_buffer(3, &out_f32, 0);
            enc.set_bytes(4, &p_f32);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows.div_ceil(8), t_max.div_ceil(8)), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut got_f32 = vec![0.0f32; t_max * rows];
        out_f32.read_pod(0, &mut got_f32).map_err(|e| e.to_string())?;
        compare_vectors("linear_bf16_epilogue1", &got_f32, &ref_t4, 0.9999, Some(0.05))?;

        let p_silu = MslLinearParams { epilogue: 2, ..p_t4 };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.linear_bf16);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &w_gated_dev, 0);
            enc.set_buffer(2, &out_bf16, 0);
            enc.set_buffer(3, &out_f32, 0);
            enc.set_bytes(4, &p_silu);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows.div_ceil(8), t_max.div_ceil(8)), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut got_b = vec![0u16; t_max * rows];
        out_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
        let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let mut ref_silu = vec![0.0f32; t_max * rows];
        for t in 0..t_max {
            let xr = &x_f32[t * cols..(t + 1) * cols];
            for r in 0..rows {
                let wr_gate = &w_gated_f32[r * cols..(r + 1) * cols];
                let wr_up = &w_gated_f32[(r + rows) * cols..(r + rows + 1) * cols];
                let mut g_acc = 0.0f32;
                let mut u_acc = 0.0f32;
                for c in 0..cols {
                    g_acc += xr[c] * wr_gate[c];
                    u_acc += xr[c] * wr_up[c];
                }
                let silu = g_acc / (1.0 + (-g_acc).exp());
                ref_silu[t * rows + r] = silu * u_acc;
            }
        }
        compare_vectors("linear_bf16_epilogue2_silu", &got, &ref_silu, 0.9999, Some(0.05))?;
    }

    // FP8 gemv + linear.
    {
        let (w_fp8, scales_fp8) = quantize_bf16_to_fp8_host(&w_bf16, rows, cols);
        let w_fp8_dev = ctx.upload_bytes(&w_fp8).map_err(|e| e.to_string())?;
        let s_fp8_dev = ctx.upload_pod(&scales_fp8).map_err(|e| e.to_string())?;

        let p_t1 = MslLinearParams {
            t_count: 1,
            rows: rows as u32,
            cols: cols as u32,
            epilogue: 0,
            use_hadamard: 0,
            _pad0: 0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.gemv_fp8);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &w_fp8_dev, 0);
            enc.set_buffer(2, &s_fp8_dev, 0);
            enc.set_buffer(3, &out_bf16, 0);
            enc.set_buffer(4, &out_f32, 0);
            enc.set_bytes(5, &p_t1);
            enc.dispatch_threadgroups(MtlSize::grid_1d(rows.div_ceil(8)), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut got_b = vec![0u16; rows];
        out_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
        let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        compare_vectors("gemv_fp8", &got, &ref_t1, 0.995, None)?;

        let p_t4 = MslLinearParams { t_count: t_max as u32, ..p_t1 };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.linear_fp8);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &w_fp8_dev, 0);
            enc.set_buffer(2, &s_fp8_dev, 0);
            enc.set_buffer(3, &out_bf16, 0);
            enc.set_buffer(4, &out_f32, 0);
            enc.set_bytes(5, &p_t4);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows.div_ceil(8), t_max.div_ceil(8)), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut got_b = vec![0u16; t_max * rows];
        out_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
        let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        compare_vectors("linear_fp8", &got, &ref_t4, 0.995, None)?;
    }

    // NVFP4 gemv (pre-Hadamard + fallback had + non-Hadamard + gated tail) + linear (with Hadamard).
    let x_had_dev = ctx.alloc_zeroed(cols * 2).map_err(|e| e.to_string())?;
    let tg_nv = MtlSize::grid_1d(128);
    for use_had in [true, false] {
        let (packed, scales, scale2) = quantize_bf16_to_nvfp4_host(&w_bf16, rows, cols, use_had);
        let p_dev = ctx.upload_bytes(&packed).map_err(|e| e.to_string())?;
        let s_dev = ctx.upload_bytes(&scales).map_err(|e| e.to_string())?;
        let s2_dev = ctx.upload_pod(&[scale2]).map_err(|e| e.to_string())?;
        let had_u = u32::from(use_had);

        let p_t1 = MslLinearParams {
            t_count: 1,
            rows: rows as u32,
            cols: cols as u32,
            epilogue: 0,
            use_hadamard: had_u,
            _pad0: 0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            if use_had {
                let hp = MslSoftcapParams {
                    n: cols as u32,
                    softcap: 0.0,
                };
                enc.set_pipeline(&kernels.hadamard16_bf16);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &x_had_dev, 0);
                enc.set_bytes(2, &hp);
                enc.dispatch_threadgroups(MtlSize::grid_1d((cols / 16).div_ceil(256)), tg);
            }
            let p_nohad = MslLinearParams { use_hadamard: 0, ..p_t1 };
            enc.set_pipeline(&kernels.gemv_nvfp4);
            enc.set_buffer(0, if use_had { &x_had_dev } else { &x_dev }, 0);
            enc.set_buffer(1, &p_dev, 0);
            enc.set_buffer(2, &s_dev, 0);
            enc.set_buffer(3, &s2_dev, 0);
            enc.set_buffer(4, &out_bf16, 0);
            enc.set_buffer(5, &out_f32, 0);
            enc.set_bytes(6, &p_nohad);
            enc.dispatch_threadgroups(MtlSize::grid_1d(rows.div_ceil(8)), tg_nv);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut got_b = vec![0u16; rows];
        out_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
        let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        compare_vectors(
            if use_had { "gemv_nvfp4_prehad" } else { "gemv_nvfp4_nohad" },
            &got,
            &ref_t1,
            0.97,
            None,
        )?;

        if use_had {
            let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
            {
                let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                enc.set_pipeline(&kernels.gemv_nvfp4_had);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &p_dev, 0);
                enc.set_buffer(2, &s_dev, 0);
                enc.set_buffer(3, &s2_dev, 0);
                enc.set_buffer(4, &out_bf16, 0);
                enc.set_buffer(5, &out_f32, 0);
                enc.set_bytes(6, &p_t1);
                enc.dispatch_threadgroups(MtlSize::grid_1d(rows.div_ceil(8)), tg_nv);
                enc.end();
            }
            cmd.commit_and_wait().map_err(|e| e.to_string())?;
            let mut got_b = vec![0u16; rows];
            out_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
            let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
            compare_vectors("gemv_nvfp4_had", &got, &ref_t1, 0.97, None)?;

            let p_t4 = MslLinearParams { t_count: t_max as u32, ..p_t1 };
            let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
            {
                let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                enc.set_pipeline(&kernels.linear_nvfp4);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &p_dev, 0);
                enc.set_buffer(2, &s_dev, 0);
                enc.set_buffer(3, &s2_dev, 0);
                enc.set_buffer(4, &out_bf16, 0);
                enc.set_buffer(5, &out_f32, 0);
                enc.set_bytes(6, &p_t4);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows.div_ceil(8), t_max.div_ceil(8)), tg);
                enc.end();
            }
            cmd.commit_and_wait().map_err(|e| e.to_string())?;
            let mut got_b = vec![0u16; t_max * rows];
            out_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
            let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
            compare_vectors("linear_nvfp4_had", &got, &ref_t4, 0.97, None)?;
        }
    }

    // Exact E2M1 nibble-0..15 (incl +/-0.5) & gated tail-row check on gemv_nvfp4.
    {
        let nib_rows = 19usize;
        let nib_cols = 4096usize;
        let blks = nib_cols / 16;
        let x_nibs: Vec<u16> = (0..nib_cols)
            .map(|i| f32_to_bf16_bits(((i as f32) * 0.17).sin() * 0.002))
            .collect();
        let x_nibs_f: Vec<f32> = x_nibs.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let mut wp = vec![0u8; nib_rows * 2 * (nib_cols / 2)];
        let mut ws = vec![0u8; nib_rows * 2 * blks];
        const E2M1: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
            -6.0,
        ];
        let mut ref_lin = vec![0.0f32; nib_rows];
        for r in 0..(nib_rows * 2) {
            let mut row_acc = 0.0f32;
            for b in 0..blks {
                let mut lo = 0u32;
                let mut hi = 0u32;
                for i in 0..8 {
                    let n0 = (r + b * 3 + i) & 0xF;
                    let n1 = (r * 5 + b + i + 1) & 0xF;
                    lo |= (n0 as u32) << (i * 4);
                    hi |= (n1 as u32) << (i * 4);
                }
                if r == 0 && b == 0 {
                    lo = 0x7654_3210;
                    hi = 0xFEDC_BA98;
                }
                let sc = ((r * 7 + b * 11) % 127) as u8;
                let p_off = (r * blks + b) * 8;
                wp[p_off..p_off + 4].copy_from_slice(&lo.to_le_bytes());
                wp[p_off + 4..p_off + 8].copy_from_slice(&hi.to_le_bytes());
                ws[r * blks + b] = sc;
                let mut blk_acc = 0.0f32;
                for i in 0..8 {
                    blk_acc += E2M1[((lo >> (i * 4)) & 0xF) as usize] * x_nibs_f[b * 16 + i];
                    blk_acc += E2M1[((hi >> (i * 4)) & 0xF) as usize] * x_nibs_f[b * 16 + 8 + i];
                }
                row_acc += blk_acc * danlu_quant::blocks::UE4M3_LUT[(sc & 0x7F) as usize];
            }
            if r < nib_rows {
                ref_lin[r] = row_acc * 0.5;
            }
        }
        let xn_dev = ctx.upload_pod(&x_nibs).map_err(|e| e.to_string())?;
        let wp_dev = ctx.upload_bytes(&wp).map_err(|e| e.to_string())?;
        let ws_dev = ctx.upload_bytes(&ws).map_err(|e| e.to_string())?;
        let s2_dev = ctx.upload_pod(&[0.5f32, 0.5f32]).map_err(|e| e.to_string())?;
        let out_n = ctx.alloc_zeroed(nib_rows * 2).map_err(|e| e.to_string())?;
        let p_lin = MslLinearParams {
            t_count: 1,
            rows: nib_rows as u32,
            cols: nib_cols as u32,
            epilogue: 0,
            use_hadamard: 0,
            _pad0: 0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.gemv_nvfp4);
            enc.set_buffer(0, &xn_dev, 0);
            enc.set_buffer(1, &wp_dev, 0);
            enc.set_buffer(2, &ws_dev, 0);
            enc.set_buffer(3, &s2_dev, 0);
            enc.set_buffer(4, &out_n, 0);
            enc.set_buffer(5, &out_f32, 0);
            enc.set_bytes(6, &p_lin);
            enc.dispatch_threadgroups(MtlSize::grid_1d(nib_rows.div_ceil(8)), tg_nv);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut got_n = vec![0u16; nib_rows];
        out_n.read_pod(0, &mut got_n).map_err(|e| e.to_string())?;
        let got: Vec<f32> = got_n.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        compare_vectors("gemv_nvfp4_e2m1_tail", &got, &ref_lin, 0.99999, Some(0.25))?;

        let mut ref_gat = vec![0.0f32; nib_rows];
        for r in 0..nib_rows {
            let mut g_acc = 0.0f32;
            let mut u_acc = 0.0f32;
            for b in 0..blks {
                let mut g_blk = 0.0f32;
                let mut u_blk = 0.0f32;
                let gp = (r * blks + b) * 8;
                let up = ((r + nib_rows) * blks + b) * 8;
                for i in 0..8 {
                    let gb = wp[gp + i];
                    let ub = wp[up + i];
                    g_blk += E2M1[(gb & 0xF) as usize] * x_nibs_f[b * 16 + i * 2]
                        + E2M1[(gb >> 4) as usize] * x_nibs_f[b * 16 + i * 2 + 1];
                    u_blk += E2M1[(ub & 0xF) as usize] * x_nibs_f[b * 16 + i * 2]
                        + E2M1[(ub >> 4) as usize] * x_nibs_f[b * 16 + i * 2 + 1];
                }
                g_acc += g_blk * danlu_quant::blocks::UE4M3_LUT[(ws[r * blks + b] & 0x7F) as usize];
                u_acc += u_blk
                    * danlu_quant::blocks::UE4M3_LUT[(ws[(r + nib_rows) * blks + b] & 0x7F) as usize];
            }
            let gv = g_acc * 0.5;
            let uv = u_acc * 0.5;
            ref_gat[r] = (gv / (1.0 + (-gv).exp())) * uv;
        }
        let p_gat = MslLinearParams { epilogue: 2, ..p_lin };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.gemv_nvfp4);
            enc.set_buffer(0, &xn_dev, 0);
            enc.set_buffer(1, &wp_dev, 0);
            enc.set_buffer(2, &ws_dev, 0);
            enc.set_buffer(3, &s2_dev, 0);
            enc.set_buffer(4, &out_n, 0);
            enc.set_buffer(5, &out_f32, 0);
            enc.set_bytes(6, &p_gat);
            enc.dispatch_threadgroups(MtlSize::grid_1d(nib_rows.div_ceil(4)), tg_nv);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        out_n.read_pod(0, &mut got_n).map_err(|e| e.to_string())?;
        let got_g: Vec<f32> = got_n.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        compare_vectors("gemv_nvfp4_e2m1_gated_tail", &got_g, &ref_gat, 0.99999, Some(0.25))?;
    }

    // BM=32 simdgroup_matrix GEMM parity (BF16, FP8, NVFP4) across t=16,32,47 and non-32-aligned tail geometry.
    if ctx.info.supports_simdgroup_matrix {
        let mma_rows = 77usize;
        let mma_cols = 272usize;
        let w_mma_bf16 = make_bf16_vec(mma_rows * mma_cols, 1313, 0.18);
        let w_mma_gated_bf16 = make_bf16_vec(2 * mma_rows * mma_cols, 1414, 0.18);
        let w_mma_f32: Vec<f32> = w_mma_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let w_mma_gated_f32: Vec<f32> = w_mma_gated_bf16
            .iter()
            .map(|&b| bf16_bits_to_f32(b))
            .collect();
        let w_mma_dev = ctx.upload_pod(&w_mma_bf16).map_err(|e| e.to_string())?;
        let w_mma_g_dev = ctx.upload_pod(&w_mma_gated_bf16).map_err(|e| e.to_string())?;
        let (w_fp8_m, s_fp8_m) = quantize_bf16_to_fp8_host(&w_mma_bf16, mma_rows, mma_cols);
        let (w_fp8_g, s_fp8_g) =
            quantize_bf16_to_fp8_host(&w_mma_gated_bf16, 2 * mma_rows, mma_cols);
        let w_fp8_m_dev = ctx.upload_bytes(&w_fp8_m).map_err(|e| e.to_string())?;
        let s_fp8_m_dev = ctx.upload_pod(&s_fp8_m).map_err(|e| e.to_string())?;
        let w_fp8_g_dev = ctx.upload_bytes(&w_fp8_g).map_err(|e| e.to_string())?;
        let s_fp8_g_dev = ctx.upload_pod(&s_fp8_g).map_err(|e| e.to_string())?;

        for t_cnt in [16usize, 32usize, 47usize] {
            let x_m_bf16 = make_bf16_vec(t_cnt * mma_cols, 1515 + t_cnt as u64, 0.22);
            let x_m_f32: Vec<f32> = x_m_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
            let y_m_ref = cpu_linear_ref(&x_m_f32, &w_mma_f32, t_cnt, mma_rows, mma_cols);
            let mut y_silu_ref = vec![0.0f32; t_cnt * mma_rows];
            let mut y_gelu_ref = vec![0.0f32; t_cnt * mma_rows];
            for t in 0..t_cnt {
                let xr = &x_m_f32[t * mma_cols..(t + 1) * mma_cols];
                for r in 0..mma_rows {
                    let wg = &w_mma_gated_f32[r * mma_cols..(r + 1) * mma_cols];
                    let wu =
                        &w_mma_gated_f32[(r + mma_rows) * mma_cols..(r + mma_rows + 1) * mma_cols];
                    let mut g = 0.0f32;
                    let mut u = 0.0f32;
                    for c in 0..mma_cols {
                        g += xr[c] * wg[c];
                        u += xr[c] * wu[c];
                    }
                    let silu = g / (1.0 + (-g).exp());
                    let inner = 0.797_884_6f32 * (g + 0.044_715f32 * g * g * g);
                    let gelu = 0.5f32 * g * (1.0 + inner.tanh());
                    y_silu_ref[t * mma_rows + r] = silu * u;
                    y_gelu_ref[t * mma_rows + r] = gelu * u;
                }
            }

            let xm_dev = ctx.upload_pod(&x_m_bf16).map_err(|e| e.to_string())?;
            let om_bf16 = ctx.alloc_zeroed(t_cnt * mma_rows * 2).map_err(|e| e.to_string())?;
            let om_f32 = ctx.alloc_zeroed(t_cnt * mma_rows * 4).map_err(|e| e.to_string())?;
            let grid_mma = MtlSize::grid_2d(mma_rows.div_ceil(32), t_cnt.div_ceil(32));

            for ep in [0u32, 1u32, 2u32, 3u32] {
                let p = MslLinearParams {
                    t_count: t_cnt as u32,
                    rows: mma_rows as u32,
                    cols: mma_cols as u32,
                    epilogue: ep,
                    use_hadamard: 0,
                    _pad0: 0,
                };
                let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
                {
                    let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                    enc.set_pipeline(&kernels.gemm_mma_bf16);
                    enc.set_buffer(0, &xm_dev, 0);
                    enc.set_buffer(1, if ep >= 2 { &w_mma_g_dev } else { &w_mma_dev }, 0);
                    enc.set_buffer(2, &om_bf16, 0);
                    enc.set_buffer(3, &om_f32, 0);
                    enc.set_bytes(4, &p);
                    enc.dispatch_threadgroups(grid_mma, tg_nv);
                    enc.end();
                }
                cmd.commit_and_wait().map_err(|e| e.to_string())?;
                if ep == 1 {
                    let mut got = vec![0.0f32; t_cnt * mma_rows];
                    om_f32.read_pod(0, &mut got).map_err(|e| e.to_string())?;
                    compare_vectors(&format!("gemm_mma_bf16_ep1(t={t_cnt})"), &got, &y_m_ref, 0.999, Some(0.08))?;
                } else {
                    let mut got_b = vec![0u16; t_cnt * mma_rows];
                    om_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
                    let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
                    let exp = match ep {
                        0 => &y_m_ref,
                        2 => &y_silu_ref,
                        _ => &y_gelu_ref,
                    };
                    compare_vectors(&format!("gemm_mma_bf16_ep{ep}(t={t_cnt})"), &got, exp, 0.999, Some(0.08))?;
                }
            }

            for ep in [0u32, 2u32] {
                let p = MslLinearParams {
                    t_count: t_cnt as u32,
                    rows: mma_rows as u32,
                    cols: mma_cols as u32,
                    epilogue: ep,
                    use_hadamard: 0,
                    _pad0: 0,
                };
                let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
                {
                    let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                    enc.set_pipeline(&kernels.gemm_mma_fp8);
                    enc.set_buffer(0, &xm_dev, 0);
                    enc.set_buffer(1, if ep >= 2 { &w_fp8_g_dev } else { &w_fp8_m_dev }, 0);
                    enc.set_buffer(2, if ep >= 2 { &s_fp8_g_dev } else { &s_fp8_m_dev }, 0);
                    enc.set_buffer(3, &om_bf16, 0);
                    enc.set_buffer(4, &om_f32, 0);
                    enc.set_bytes(5, &p);
                    enc.dispatch_threadgroups(grid_mma, tg_nv);
                    enc.end();
                }
                cmd.commit_and_wait().map_err(|e| e.to_string())?;
                let mut got_b = vec![0u16; t_cnt * mma_rows];
                om_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
                let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
                let exp = if ep == 0 { &y_m_ref } else { &y_silu_ref };
                compare_vectors(&format!("gemm_mma_fp8_ep{ep}(t={t_cnt})"), &got, exp, 0.995, None)?;
            }

            for use_had in [false, true] {
                let (p_m, s_m, s2_m) =
                    quantize_bf16_to_nvfp4_host(&w_mma_bf16, mma_rows, mma_cols, use_had);
                let (pg_m, sg_m, sg2_m) = quantize_bf16_to_nvfp4_host(
                    &w_mma_gated_bf16[..mma_rows * mma_cols],
                    mma_rows,
                    mma_cols,
                    use_had,
                );
                let (pu_m, su_m, su2_m) = quantize_bf16_to_nvfp4_host(
                    &w_mma_gated_bf16[mma_rows * mma_cols..],
                    mma_rows,
                    mma_cols,
                    use_had,
                );
                let mut cp_m = pg_m;
                cp_m.extend_from_slice(&pu_m);
                let mut cs_m = sg_m;
                cs_m.extend_from_slice(&su_m);

                let pm_dev = ctx.upload_bytes(&p_m).map_err(|e| e.to_string())?;
                let sm_dev = ctx.upload_bytes(&s_m).map_err(|e| e.to_string())?;
                let s2m_dev = ctx.upload_pod(&[s2_m]).map_err(|e| e.to_string())?;
                let pgm_dev = ctx.upload_bytes(&cp_m).map_err(|e| e.to_string())?;
                let sgm_dev = ctx.upload_bytes(&cs_m).map_err(|e| e.to_string())?;
                let s2gm_dev = ctx.upload_pod(&[sg2_m, su2_m]).map_err(|e| e.to_string())?;

                for ep in [0u32, 2u32] {
                    let p = MslLinearParams {
                        t_count: t_cnt as u32,
                        rows: mma_rows as u32,
                        cols: mma_cols as u32,
                        epilogue: ep,
                        use_hadamard: u32::from(use_had),
                        _pad0: 0,
                    };
                    let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
                    {
                        let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                        enc.set_pipeline(&kernels.gemm_mma_nvfp4);
                        enc.set_buffer(0, &xm_dev, 0);
                        enc.set_buffer(1, if ep >= 2 { &pgm_dev } else { &pm_dev }, 0);
                        enc.set_buffer(2, if ep >= 2 { &sgm_dev } else { &sm_dev }, 0);
                        enc.set_buffer(3, if ep >= 2 { &s2gm_dev } else { &s2m_dev }, 0);
                        enc.set_buffer(4, &om_bf16, 0);
                        enc.set_buffer(5, &om_f32, 0);
                        enc.set_bytes(6, &p);
                        enc.dispatch_threadgroups(grid_mma, tg_nv);
                        enc.end();
                    }
                    cmd.commit_and_wait().map_err(|e| e.to_string())?;
                    let mut got_b = vec![0u16; t_cnt * mma_rows];
                    om_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
                    let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
                    let exp = if ep == 0 { &y_m_ref } else { &y_silu_ref };
                    compare_vectors(
                        &format!("gemm_mma_nvfp4_had{}_ep{ep}(t={t_cnt})", u8::from(use_had)),
                        &got,
                        exp,
                        0.97,
                        None,
                    )?;
                }
            }
        }
    }

    // 5. Few-row simdgroup MMA (T=5,11) + Dynamic Split-K for BF16 and FP8.
    if ctx.info.supports_simdgroup_matrix {
        let f_rows = 131usize;
        let f_cols = 2048usize;
        let w_f_bf16 = make_bf16_vec(2 * f_rows * f_cols, 311, 0.12);
        let w_f_f32: Vec<f32> = w_f_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let w_f_dev = ctx.upload_pod(&w_f_bf16).map_err(|e| e.to_string())?;
        let (fp8_w, fp8_sc) = quantize_bf16_to_fp8_host(&w_f_bf16, 2 * f_rows, f_cols);
        let fp8_w_dev = ctx.upload_bytes(&fp8_w).map_err(|e| e.to_string())?;
        let fp8_sc_dev = ctx.upload_pod(&fp8_sc).map_err(|e| e.to_string())?;
        let sc_per_row = fp8_sc.len() / (2 * f_rows);
        let blk_sz = f_cols / sc_per_row;
        let mut fp8_ref_w = vec![0.0f32; 2 * f_rows * f_cols];
        for r in 0..(2 * f_rows) {
            for c in 0..f_cols {
                fp8_ref_w[r * f_cols + c] =
                    e4m3_bits_to_f32(fp8_w[r * f_cols + c]) * fp8_sc[r * sc_per_row + c / blk_sz];
            }
        }

        for t_cnt in [5usize, 11usize] {
            let x_f_bf16 = make_bf16_vec(t_cnt * f_cols, 320 + t_cnt as u64, 0.25);
            let x_f_f32: Vec<f32> = x_f_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
            let x_f_dev = ctx.upload_pod(&x_f_bf16).map_err(|e| e.to_string())?;
            let out_bf = ctx.alloc_zeroed(t_cnt * f_rows * 2).map_err(|e| e.to_string())?;
            let dummy_f32 = ctx.alloc_zeroed(16).map_err(|e| e.to_string())?;
            let part_f32 = ctx.alloc_zeroed(4 * t_cnt * f_rows * 4).map_err(|e| e.to_string())?;

            let y_bf_ref = cpu_linear_ref(&x_f_f32, &w_f_f32[..f_rows * f_cols], t_cnt, f_rows, f_cols);
            let y_fp8_ref = cpu_linear_ref(&x_f_f32, &fp8_ref_w[..f_rows * f_cols], t_cnt, f_rows, f_cols);
            let y_bf_silu = gated_linear_refs(&x_f_f32, &w_f_f32, t_cnt, f_rows, f_cols).0;
            let y_fp8_silu = gated_linear_refs(&x_f_f32, &fp8_ref_w, t_cnt, f_rows, f_cols).0;

            for (ep, ks) in [(0u32, 1usize), (0u32, 4usize), (2u32, 1usize)] {
                let p = MslLinearParams {
                    t_count: t_cnt as u32,
                    rows: f_rows as u32,
                    cols: f_cols as u32,
                    epilogue: ep,
                    use_hadamard: 0,
                    _pad0: ks as u32,
                };
                let red_p = MslSplitKReduceParams {
                    t_count: t_cnt as u32,
                    rows: f_rows as u32,
                    k_splits: ks as u32,
                    epilogue: ep,
                };
                let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
                {
                    let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                    enc.set_pipeline(&kernels.gemm_mma_few_bf16);
                    enc.set_buffer(0, &x_f_dev, 0);
                    enc.set_buffer(1, &w_f_dev, 0);
                    enc.set_buffer(2, &out_bf, 0);
                    enc.set_buffer(3, if ks > 1 { &part_f32 } else { &dummy_f32 }, 0);
                    enc.set_bytes(4, &p);
                    enc.dispatch_threadgroups(MtlSize::new(f_rows.div_ceil(64), 1, ks), MtlSize::grid_1d(128));
                    if ks > 1 {
                        enc.set_pipeline(&kernels.splitk_reduce_bf16);
                        enc.set_buffer(0, &part_f32, 0);
                        enc.set_buffer(1, &out_bf, 0);
                        enc.set_buffer(2, &dummy_f32, 0);
                        enc.set_bytes(3, &red_p);
                        enc.dispatch_threadgroups(MtlSize::grid_2d(f_rows.div_ceil(256), t_cnt), MtlSize::grid_1d(256));
                    }
                    enc.end();
                }
                cmd.commit_and_wait().map_err(|e| e.to_string())?;
                let mut got_u16 = vec![0u16; t_cnt * f_rows];
                out_bf.read_pod(0, &mut got_u16).map_err(|e| e.to_string())?;
                let got_f: Vec<f32> = got_u16.iter().copied().map(bf16_bits_to_f32).collect();
                let exp = if ep == 0 { &y_bf_ref } else { &y_bf_silu };
                compare_vectors(&format!("gemm_mma_few_bf16(t={t_cnt},ep={ep},ks={ks})"), &got_f, exp, 0.999, None)?;

                let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
                {
                    let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                    enc.set_pipeline(&kernels.gemm_mma_few_fp8);
                    enc.set_buffer(0, &x_f_dev, 0);
                    enc.set_buffer(1, &fp8_w_dev, 0);
                    enc.set_buffer(2, &fp8_sc_dev, 0);
                    enc.set_buffer(3, &out_bf, 0);
                    enc.set_buffer(4, if ks > 1 { &part_f32 } else { &dummy_f32 }, 0);
                    enc.set_bytes(5, &p);
                    enc.dispatch_threadgroups(MtlSize::new(f_rows.div_ceil(64), 1, ks), MtlSize::grid_1d(128));
                    if ks > 1 {
                        enc.set_pipeline(&kernels.splitk_reduce_bf16);
                        enc.set_buffer(0, &part_f32, 0);
                        enc.set_buffer(1, &out_bf, 0);
                        enc.set_buffer(2, &dummy_f32, 0);
                        enc.set_bytes(3, &red_p);
                        enc.dispatch_threadgroups(MtlSize::grid_2d(f_rows.div_ceil(256), t_cnt), MtlSize::grid_1d(256));
                    }
                    enc.end();
                }
                cmd.commit_and_wait().map_err(|e| e.to_string())?;
                out_bf.read_pod(0, &mut got_u16).map_err(|e| e.to_string())?;
                let got_f: Vec<f32> = got_u16.iter().copied().map(bf16_bits_to_f32).collect();
                let exp = if ep == 0 { &y_fp8_ref } else { &y_fp8_silu };
                compare_vectors(&format!("gemm_mma_few_fp8(t={t_cnt},ep={ep},ks={ks})"), &got_f, exp, 0.995, None)?;
            }
        }
    }

    Ok(())
}

fn cpu_rmsnorm_rows(x: &[f32], weight: &[f32], t_count: usize, h_dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; t_count * h_dim];
    for t in 0..t_count {
        let xr = &x[t * h_dim..(t + 1) * h_dim];
        let mut sq = 0.0f32;
        for &v in xr {
            sq += v * v;
        }
        let inv_rms = 1.0 / (sq / (h_dim as f32) + eps).sqrt();
        for d in 0..h_dim {
            out[t * h_dim + d] = xr[d] * inv_rms * weight[d];
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn cpu_apply_neox_rope_and_norm(
    head_vecs: &mut [f32],
    norm_w: &[f32],
    inv_freq: &[f32],
    t_count: usize,
    heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos_start: usize,
    eps: f32,
) {
    let half_rot = rotary_dim / 2;
    for t in 0..t_count {
        let pos = (pos_start + t) as f32;
        for h in 0..heads {
            let base = (t * heads + h) * head_dim;
            let vec = &mut head_vecs[base..base + head_dim];
            let mut sq = 0.0f32;
            for &v in vec.iter() {
                sq += v * v;
            }
            let inv_rms = 1.0 / (sq / (head_dim as f32) + eps).sqrt();
            for d in 0..head_dim {
                vec[d] = vec[d] * inv_rms * norm_w[d];
            }
            for i in 0..half_rot {
                let angle = pos * inv_freq[i];
                let (sn, cs) = angle.sin_cos();
                let x0 = vec[i];
                let x1 = vec[i + half_rot];
                vec[i] = x0 * cs - x1 * sn;
                vec[i + half_rot] = x0 * sn + x1 * cs;
            }
        }
    }
}

fn cell_transformer_parity() -> Result<(), String> {
    let ctx = MetalContext::open(0).map_err(|e| e.to_string())?;
    let kernels = MetalKernels::compile_and_load(&ctx).map_err(|e| e.to_string())?;
    let tg = MtlSize::new(256, 1, 1);

    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 64usize;
    let rotary_dim = 64usize;
    let hidden = num_heads * head_dim;
    let vocab = 256usize;
    let t_prefill = 4usize;
    let eps = 1e-6f32;
    let scale = 1.0 / (head_dim as f32).sqrt();

    // 1. Embedding gather + RMSNorm.
    let tokens_pre: [u32; 4] = [3, 17, 42, 9];
    let embed_bf16 = make_bf16_vec(vocab * hidden, 501, 0.3);
    let norm_w = make_f32_vec(hidden, 502, 0.2, 1.0);
    let embed_scale = 1.25f32;

    let tok_dev = ctx.upload_pod(&tokens_pre).map_err(|e| e.to_string())?;
    let embed_dev = ctx.upload_pod(&embed_bf16).map_err(|e| e.to_string())?;
    let norm_w_dev = ctx.upload_pod(&norm_w).map_err(|e| e.to_string())?;
    let x_res_dev = ctx.alloc_zeroed(t_prefill * hidden * 2).map_err(|e| e.to_string())?;
    let x_norm_dev = ctx.alloc_zeroed(t_prefill * hidden * 2).map_err(|e| e.to_string())?;

    {
        let embed_p = MslEmbedParams {
            t_count: t_prefill as u32,
            h_dim: hidden as u32,
            vocab_size: vocab as u32,
            _pad0: 0,
            scale: embed_scale,
        };
        let norm_p = MslNormParams {
            t_count: t_prefill as u32,
            h_dim: hidden as u32,
            has_weight: 1,
            has_next: 0,
            has_next_weight: 0,
            eps,
            add_one: 0.0,
            layer_scalar: 1.0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.embed_gather_scaled_bf16);
            enc.set_buffer(0, &tok_dev, 0);
            enc.set_buffer(1, &embed_dev, 0);
            enc.set_buffer(2, &x_res_dev, 0);
            enc.set_bytes(3, &embed_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(hidden.div_ceil(256), t_prefill), tg);

            enc.set_pipeline(&kernels.rmsnorm_bf16);
            enc.set_buffer(0, &x_res_dev, 0);
            enc.set_buffer(1, &norm_w_dev, 0);
            enc.set_buffer(2, &x_norm_dev, 0);
            enc.set_bytes(3, &norm_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(t_prefill), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
    }

    let mut x_res_ref = vec![0.0f32; t_prefill * hidden];
    for (t, &tok) in tokens_pre.iter().enumerate() {
        let base = (tok as usize) * hidden;
        for d in 0..hidden {
            x_res_ref[t * hidden + d] = bf16_bits_to_f32(embed_bf16[base + d]) * embed_scale;
        }
    }
    let x_norm_ref = cpu_rmsnorm_rows(&x_res_ref, &norm_w, t_prefill, hidden, eps);

    let mut norm_got_b = vec![0u16; t_prefill * hidden];
    x_norm_dev.read_pod(0, &mut norm_got_b).map_err(|e| e.to_string())?;
    let norm_got: Vec<f32> = norm_got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
    compare_vectors("embed+rmsnorm_bf16", &norm_got, &x_norm_ref, 0.999, Some(0.05))?;

    // 2. QK-norm + NeoX RoPE + Paged GQA prefill causal (T=4) + flash decode (T=1, pos=4).
    let q_pre_bf16 = make_bf16_vec(t_prefill * num_heads * head_dim, 601, 0.35);
    let k_pre_bf16 = make_bf16_vec(t_prefill * num_kv_heads * head_dim, 602, 0.35);
    let v_pre_bf16 = make_bf16_vec(t_prefill * num_kv_heads * head_dim, 603, 0.35);
    let q_dec_bf16 = make_bf16_vec(num_heads * head_dim, 604, 0.35);
    let k_dec_bf16 = make_bf16_vec(num_kv_heads * head_dim, 605, 0.35);
    let v_dec_bf16 = make_bf16_vec(num_kv_heads * head_dim, 606, 0.35);
    let q_norm_w = make_f32_vec(head_dim, 607, 0.2, 1.0);
    let k_norm_w = make_f32_vec(head_dim, 608, 0.2, 1.0);
    let inv_freq: Vec<f32> = (0..rotary_dim / 2)
        .map(|i| 1.0 / 10000.0f32.powf((2 * i) as f32 / (rotary_dim as f32)))
        .collect();

    let dummy = ctx.alloc_zeroed(16).map_err(|e| e.to_string())?;
    let q_buf = ctx.upload_pod(&q_pre_bf16).map_err(|e| e.to_string())?;
    let k_buf = ctx.upload_pod(&k_pre_bf16).map_err(|e| e.to_string())?;
    let v_buf = ctx.upload_pod(&v_pre_bf16).map_err(|e| e.to_string())?;
    let q_norm_dev = ctx.upload_pod(&q_norm_w).map_err(|e| e.to_string())?;
    let k_norm_dev = ctx.upload_pod(&k_norm_w).map_err(|e| e.to_string())?;
    let inv_freq_dev = ctx.upload_pod(&inv_freq).map_err(|e| e.to_string())?;
    let pt_dev = ctx.upload_pod(&[0u32]).map_err(|e| e.to_string())?;
    let kv_pool_bytes = num_kv_heads * 64 * head_dim * 2;
    let k_pool = ctx.alloc_zeroed(kv_pool_bytes).map_err(|e| e.to_string())?;
    let v_pool = ctx.alloc_zeroed(kv_pool_bytes).map_err(|e| e.to_string())?;
    let attn_out = ctx.alloc_zeroed(t_prefill * hidden * 2).map_err(|e| e.to_string())?;

    {
        let qk_p = MslQkNormRopeParams {
            t_count: t_prefill as u32,
            num_heads: num_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            rotary_dim: rotary_dim as u32,
            pos_start: 0,
            flags: 1,
            has_q_bias: 0,
            has_k_bias: 0,
            has_v_bias: 0,
            has_q_norm: 1,
            has_k_norm: 1,
            eps,
            add_one: 0.0,
        };
        let attn_p = MslAttnParams {
            t_count: t_prefill as u32,
            num_heads: num_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            pos_start: 0,
            sliding_window: 0,
            scale,
            softcap: 0.0,
        };
        let total_qk = num_heads + 2 * num_kv_heads;
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.qk_norm_rope_paged_kv_append);
            enc.set_buffer(0, &q_buf, 0);
            enc.set_buffer(1, &k_buf, 0);
            enc.set_buffer(2, &v_buf, 0);
            enc.set_buffer(3, &dummy, 0);
            enc.set_buffer(4, &dummy, 0);
            enc.set_buffer(5, &dummy, 0);
            enc.set_buffer(6, &q_norm_dev, 0);
            enc.set_buffer(7, &k_norm_dev, 0);
            enc.set_buffer(8, &inv_freq_dev, 0);
            enc.set_buffer(9, &pt_dev, 0);
            enc.set_buffer(10, &k_pool, 0);
            enc.set_buffer(11, &v_pool, 0);
            enc.set_bytes(12, &qk_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(total_qk, t_prefill), tg);

            enc.set_pipeline(&kernels.paged_gqa_prefill_causal);
            enc.set_buffer(0, &q_buf, 0);
            enc.set_buffer(1, &k_pool, 0);
            enc.set_buffer(2, &v_pool, 0);
            enc.set_buffer(3, &pt_dev, 0);
            enc.set_buffer(4, &attn_out, 0);
            enc.set_bytes(5, &attn_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(num_heads, t_prefill), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
    }

    let mut q_all = q_pre_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect::<Vec<_>>();
    let mut k_all = k_pre_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect::<Vec<_>>();
    let mut v_all = v_pre_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect::<Vec<_>>();
    cpu_apply_neox_rope_and_norm(&mut q_all, &q_norm_w, &inv_freq, t_prefill, num_heads, head_dim, rotary_dim, 0, eps);
    cpu_apply_neox_rope_and_norm(&mut k_all, &k_norm_w, &inv_freq, t_prefill, num_kv_heads, head_dim, rotary_dim, 0, eps);

    let gqa_ratio = num_heads / num_kv_heads;
    let mut prefill_ref = vec![0.0f32; t_prefill * hidden];
    for q_pos in 0..t_prefill {
        for h in 0..num_heads {
            let kvh = h / gqa_ratio;
            let qv = &q_all[(q_pos * num_heads + h) * head_dim..][..head_dim];
            let mut scores = Vec::with_capacity(q_pos + 1);
            let mut max_s = f32::NEG_INFINITY;
            for k_pos in 0..=q_pos {
                let kv = &k_all[(k_pos * num_kv_heads + kvh) * head_dim..][..head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qv[d] * kv[d];
                }
                let s = dot * scale;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let mut sum_e = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_e += *s;
            }
            let out_slice = &mut prefill_ref[(q_pos * num_heads + h) * head_dim..][..head_dim];
            for (k_pos, &w) in scores.iter().enumerate() {
                let prob = w / sum_e;
                let vv = &v_all[(k_pos * num_kv_heads + kvh) * head_dim..][..head_dim];
                for d in 0..head_dim {
                    out_slice[d] += prob * vv[d];
                }
            }
        }
    }

    let mut pre_got_b = vec![0u16; t_prefill * hidden];
    attn_out.read_pod(0, &mut pre_got_b).map_err(|e| e.to_string())?;
    let pre_got: Vec<f32> = pre_got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
    compare_vectors("paged_gqa_prefill_causal", &pre_got, &prefill_ref, 0.999, Some(0.05))?;

    // Flash decode step at pos_start=4 attending to positions 0..=4.
    q_buf.write_pod(0, &q_dec_bf16).map_err(|e| e.to_string())?;
    k_buf.write_pod(0, &k_dec_bf16).map_err(|e| e.to_string())?;
    v_buf.write_pod(0, &v_dec_bf16).map_err(|e| e.to_string())?;
    {
        let qk_p = MslQkNormRopeParams {
            t_count: 1,
            num_heads: num_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            rotary_dim: rotary_dim as u32,
            pos_start: t_prefill as u32,
            flags: 1,
            has_q_bias: 0,
            has_k_bias: 0,
            has_v_bias: 0,
            has_q_norm: 1,
            has_k_norm: 1,
            eps,
            add_one: 0.0,
        };
        let attn_p = MslAttnParams {
            t_count: 1,
            num_heads: num_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            pos_start: t_prefill as u32,
            sliding_window: 0,
            scale,
            softcap: 0.0,
        };
        let total_qk = num_heads + 2 * num_kv_heads;
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.qk_norm_rope_paged_kv_append);
            enc.set_buffer(0, &q_buf, 0);
            enc.set_buffer(1, &k_buf, 0);
            enc.set_buffer(2, &v_buf, 0);
            enc.set_buffer(3, &dummy, 0);
            enc.set_buffer(4, &dummy, 0);
            enc.set_buffer(5, &dummy, 0);
            enc.set_buffer(6, &q_norm_dev, 0);
            enc.set_buffer(7, &k_norm_dev, 0);
            enc.set_buffer(8, &inv_freq_dev, 0);
            enc.set_buffer(9, &pt_dev, 0);
            enc.set_buffer(10, &k_pool, 0);
            enc.set_buffer(11, &v_pool, 0);
            enc.set_bytes(12, &qk_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(total_qk, 1), tg);

            enc.set_pipeline(&kernels.paged_gqa_flash_decode);
            enc.set_buffer(0, &q_buf, 0);
            enc.set_buffer(1, &k_pool, 0);
            enc.set_buffer(2, &v_pool, 0);
            enc.set_buffer(3, &pt_dev, 0);
            enc.set_buffer(4, &attn_out, 0);
            enc.set_bytes(5, &attn_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(num_heads, 1), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
    }

    let mut q_dec_ref = q_dec_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect::<Vec<_>>();
    let mut k_dec_ref = k_dec_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect::<Vec<_>>();
    cpu_apply_neox_rope_and_norm(&mut q_dec_ref, &q_norm_w, &inv_freq, 1, num_heads, head_dim, rotary_dim, t_prefill, eps);
    cpu_apply_neox_rope_and_norm(&mut k_dec_ref, &k_norm_w, &inv_freq, 1, num_kv_heads, head_dim, rotary_dim, t_prefill, eps);
    k_all.extend_from_slice(&k_dec_ref);
    v_all.extend(v_dec_bf16.iter().map(|&b| bf16_bits_to_f32(b)));

    let mut dec_ref = vec![0.0f32; hidden];
    for h in 0..num_heads {
        let kvh = h / gqa_ratio;
        let qv = &q_dec_ref[h * head_dim..(h + 1) * head_dim];
        let mut scores = Vec::with_capacity(t_prefill + 1);
        let mut max_s = f32::NEG_INFINITY;
        for k_pos in 0..=t_prefill {
            let kv = &k_all[(k_pos * num_kv_heads + kvh) * head_dim..][..head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += qv[d] * kv[d];
            }
            let s = dot * scale;
            max_s = max_s.max(s);
            scores.push(s);
        }
        let mut sum_e = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_e += *s;
        }
        let out_slice = &mut dec_ref[h * head_dim..(h + 1) * head_dim];
        for (k_pos, &w) in scores.iter().enumerate() {
            let prob = w / sum_e;
            let vv = &v_all[(k_pos * num_kv_heads + kvh) * head_dim..][..head_dim];
            for d in 0..head_dim {
                out_slice[d] += prob * vv[d];
            }
        }
    }

    let mut dec_got_b = vec![0u16; hidden];
    attn_out.read_pod(0, &mut dec_got_b).map_err(|e| e.to_string())?;
    let dec_got: Vec<f32> = dec_got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
    compare_vectors("paged_gqa_flash_decode", &dec_got, &dec_ref, 0.999, Some(0.05))?;

    // 2b. Multi-slot batched KV append + flash decode vs single-slot across page boundaries.
    {
        let b_slots = [2u32, 0u32, 3u32, 1u32];
        let b_pos = [3u32, 64u32, 67u32, 130u32];
        let pt_stride = 64usize;
        let max_slots = 4usize;
        let pages_per_slot = 3usize;
        let total_pages = max_slots * pages_per_slot;
        let mut pt_all = vec![0u32; max_slots * pt_stride];
        for s in 0..max_slots {
            for p_i in 0..pages_per_slot {
                pt_all[s * pt_stride + p_i] = (s * pages_per_slot + p_i) as u32;
            }
        }
        let max_p = 132usize;
        let pool_vecs = total_pages * 64 * num_kv_heads * head_dim;
        let k_hist_seed = make_bf16_vec(max_slots * max_p * num_kv_heads * head_dim, 6101, 0.35);
        let v_hist_seed = make_bf16_vec(max_slots * max_p * num_kv_heads * head_dim, 6102, 0.35);
        let mut init_pool_k = vec![0u16; pool_vecs];
        let mut init_pool_v = vec![0u16; pool_vecs];
        for s in 0..max_slots {
            for pos in 0..max_p {
                let page_idx = pos >> 6;
                let slot_in_page = pos & 63;
                let phys = pt_all[s * pt_stride + page_idx] as usize;
                for kvh in 0..num_kv_heads {
                    let src_off = ((s * max_p + pos) * num_kv_heads + kvh) * head_dim;
                    let dst_off = ((phys * num_kv_heads + kvh) * 64 + slot_in_page) * head_dim;
                    init_pool_k[dst_off..dst_off + head_dim]
                        .copy_from_slice(&k_hist_seed[src_off..src_off + head_dim]);
                    init_pool_v[dst_off..dst_off + head_dim]
                        .copy_from_slice(&v_hist_seed[src_off..src_off + head_dim]);
                }
            }
        }

        let b_cnt = b_slots.len();
        let q_batch = make_bf16_vec(b_cnt * num_heads * head_dim, 6201, 0.35);
        let k_batch = make_bf16_vec(b_cnt * num_kv_heads * head_dim, 6202, 0.35);
        let v_batch = make_bf16_vec(b_cnt * num_kv_heads * head_dim, 6203, 0.35);

        let pt_all_dev = ctx.upload_pod(&pt_all).map_err(|e| e.to_string())?;
        let bs_dev = ctx.upload_pod(&b_slots).map_err(|e| e.to_string())?;
        let bp_dev = ctx.upload_pod(&b_pos).map_err(|e| e.to_string())?;

        // Single-slot sequential reference on copy A.
        let k_pool_a = ctx.upload_pod(&init_pool_k).map_err(|e| e.to_string())?;
        let v_pool_a = ctx.upload_pod(&init_pool_v).map_err(|e| e.to_string())?;
        let mut seq_out_all = Vec::with_capacity(b_cnt * hidden);
        let total_qk = num_heads + 2 * num_kv_heads;
        for bi in 0..b_cnt {
            let s_id = b_slots[bi] as usize;
            let pos = b_pos[bi];
            let q_s = ctx
                .upload_pod(&q_batch[bi * num_heads * head_dim..(bi + 1) * num_heads * head_dim])
                .map_err(|e| e.to_string())?;
            let k_s = ctx
                .upload_pod(&k_batch[bi * num_kv_heads * head_dim..(bi + 1) * num_kv_heads * head_dim])
                .map_err(|e| e.to_string())?;
            let v_s = ctx
                .upload_pod(&v_batch[bi * num_kv_heads * head_dim..(bi + 1) * num_kv_heads * head_dim])
                .map_err(|e| e.to_string())?;
            let out_s = ctx.alloc_zeroed(hidden * 2).map_err(|e| e.to_string())?;
            let pt_off_bytes = s_id * pt_stride * 4;
            let qk_p = MslQkNormRopeParams {
                t_count: 1,
                num_heads: num_heads as u32,
                num_kv_heads: num_kv_heads as u32,
                head_dim: head_dim as u32,
                rotary_dim: rotary_dim as u32,
                pos_start: pos,
                flags: 1,
                has_q_bias: 0,
                has_k_bias: 0,
                has_v_bias: 0,
                has_q_norm: 1,
                has_k_norm: 1,
                eps,
                add_one: 0.0,
            };
            let attn_p = MslAttnParams {
                t_count: 1,
                num_heads: num_heads as u32,
                num_kv_heads: num_kv_heads as u32,
                head_dim: head_dim as u32,
                pos_start: pos,
                sliding_window: 0,
                scale,
                softcap: 0.0,
            };
            let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
            {
                let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                enc.set_pipeline(&kernels.qk_norm_rope_paged_kv_append);
                enc.set_buffer(0, &q_s, 0);
                enc.set_buffer(1, &k_s, 0);
                enc.set_buffer(2, &v_s, 0);
                enc.set_buffer(3, &dummy, 0);
                enc.set_buffer(4, &dummy, 0);
                enc.set_buffer(5, &dummy, 0);
                enc.set_buffer(6, &q_norm_dev, 0);
                enc.set_buffer(7, &k_norm_dev, 0);
                enc.set_buffer(8, &inv_freq_dev, 0);
                enc.set_buffer(9, &pt_all_dev, pt_off_bytes);
                enc.set_buffer(10, &k_pool_a, 0);
                enc.set_buffer(11, &v_pool_a, 0);
                enc.set_bytes(12, &qk_p);
                enc.dispatch_threadgroups(MtlSize::grid_2d(total_qk, 1), tg);

                enc.set_pipeline(&kernels.paged_gqa_flash_decode);
                enc.set_buffer(0, &q_s, 0);
                enc.set_buffer(1, &k_pool_a, 0);
                enc.set_buffer(2, &v_pool_a, 0);
                enc.set_buffer(3, &pt_all_dev, pt_off_bytes);
                enc.set_buffer(4, &out_s, 0);
                enc.set_bytes(5, &attn_p);
                enc.dispatch_threadgroups(MtlSize::grid_2d(num_heads, 1), tg);
                enc.end();
            }
            cmd.commit_and_wait().map_err(|e| e.to_string())?;
            let mut out_u = vec![0u16; hidden];
            out_s.read_pod(0, &mut out_u).map_err(|e| e.to_string())?;
            seq_out_all.extend(out_u.into_iter().map(bf16_bits_to_f32));
        }

        // Batched decode on copy B.
        let k_pool_b = ctx.upload_pod(&init_pool_k).map_err(|e| e.to_string())?;
        let v_pool_b = ctx.upload_pod(&init_pool_v).map_err(|e| e.to_string())?;
        let q_b_dev = ctx.upload_pod(&q_batch).map_err(|e| e.to_string())?;
        let k_b_dev = ctx.upload_pod(&k_batch).map_err(|e| e.to_string())?;
        let v_b_dev = ctx.upload_pod(&v_batch).map_err(|e| e.to_string())?;
        let out_b_dev = ctx.alloc_zeroed(b_cnt * hidden * 2).map_err(|e| e.to_string())?;
        let qk_bp = MslQkNormRopeParams {
            t_count: b_cnt as u32,
            num_heads: num_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            rotary_dim: rotary_dim as u32,
            pos_start: pt_stride as u32,
            flags: 1,
            has_q_bias: 0,
            has_k_bias: 0,
            has_v_bias: 0,
            has_q_norm: 1,
            has_k_norm: 1,
            eps,
            add_one: 0.0,
        };
        let attn_bp = MslAttnParams {
            t_count: b_cnt as u32,
            num_heads: num_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            pos_start: pt_stride as u32,
            sliding_window: 0,
            scale,
            softcap: 0.0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.qk_norm_rope_paged_kv_append_batch);
            enc.set_buffer(0, &q_b_dev, 0);
            enc.set_buffer(1, &k_b_dev, 0);
            enc.set_buffer(2, &v_b_dev, 0);
            enc.set_buffer(3, &dummy, 0);
            enc.set_buffer(4, &dummy, 0);
            enc.set_buffer(5, &dummy, 0);
            enc.set_buffer(6, &q_norm_dev, 0);
            enc.set_buffer(7, &k_norm_dev, 0);
            enc.set_buffer(8, &inv_freq_dev, 0);
            enc.set_buffer(9, &pt_all_dev, 0);
            enc.set_buffer(10, &k_pool_b, 0);
            enc.set_buffer(11, &v_pool_b, 0);
            enc.set_buffer(12, &bs_dev, 0);
            enc.set_buffer(13, &bp_dev, 0);
            enc.set_bytes(14, &qk_bp);
            enc.dispatch_threadgroups(MtlSize::grid_2d(total_qk, b_cnt), tg);

            enc.set_pipeline(&kernels.paged_gqa_flash_decode_batch);
            enc.set_buffer(0, &q_b_dev, 0);
            enc.set_buffer(1, &k_pool_b, 0);
            enc.set_buffer(2, &v_pool_b, 0);
            enc.set_buffer(3, &pt_all_dev, 0);
            enc.set_buffer(4, &out_b_dev, 0);
            enc.set_buffer(5, &bs_dev, 0);
            enc.set_buffer(6, &bp_dev, 0);
            enc.set_bytes(7, &attn_bp);
            enc.dispatch_threadgroups(MtlSize::grid_2d(num_heads, b_cnt), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;

        let mut batch_u = vec![0u16; b_cnt * hidden];
        out_b_dev.read_pod(0, &mut batch_u).map_err(|e| e.to_string())?;
        let batch_got: Vec<f32> = batch_u.into_iter().map(bf16_bits_to_f32).collect();
        compare_vectors(
            "paged_gqa_flash_decode_batch_vs_single",
            &batch_got,
            &seq_out_all,
            0.9999,
            Some(1e-2),
        )?;
    }

    // 3. LM head full logits + stage1/stage2 GPU top-K.
    let h_vec_bf16 = make_bf16_vec(hidden, 701, 0.25);
    let lm_w_bf16 = make_bf16_vec(vocab * hidden, 702, 0.2);
    let h_dev = ctx.upload_pod(&h_vec_bf16).map_err(|e| e.to_string())?;
    let lm_w_dev = ctx.upload_pod(&lm_w_bf16).map_err(|e| e.to_string())?;
    let logits_dev = ctx.alloc_zeroed(vocab * 4).map_err(|e| e.to_string())?;
    let n_parts = vocab.div_ceil(8).clamp(1, 256);
    let k_top = 8usize;
    let part_scores_dev = ctx.alloc_zeroed(n_parts * 16 * 4).map_err(|e| e.to_string())?;
    let part_ids_dev = ctx.alloc_zeroed(n_parts * 16 * 4).map_err(|e| e.to_string())?;
    let top_scores_dev = ctx.alloc_zeroed(k_top * 4).map_err(|e| e.to_string())?;
    let top_ids_dev = ctx.alloc_zeroed(k_top * 4).map_err(|e| e.to_string())?;

    let lm_p = MslLmHeadParams {
        t_count: 1,
        vocab: vocab as u32,
        h_dim: hidden as u32,
        n_parts: n_parts as u32,
        k_top: k_top as u32,
        use_hadamard: 0,
        softcap: 0.0,
        tensor_scale: 1.0,
    };
    {
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.lm_head_logits_bf16);
            enc.set_buffer(0, &h_dev, 0);
            enc.set_buffer(1, &lm_w_dev, 0);
            enc.set_buffer(2, &logits_dev, 0);
            enc.set_bytes(3, &lm_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(vocab.div_ceil(8), 1), tg);

            enc.set_pipeline(&kernels.lm_head_topk_stage1_bf16);
            enc.set_buffer(0, &h_dev, 0);
            enc.set_buffer(1, &lm_w_dev, 0);
            enc.set_buffer(2, &part_scores_dev, 0);
            enc.set_buffer(3, &part_ids_dev, 0);
            enc.set_bytes(4, &lm_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_parts, 1usize.div_ceil(8)), tg);

            enc.set_pipeline(&kernels.lm_head_topk_reduce);
            enc.set_buffer(0, &part_scores_dev, 0);
            enc.set_buffer(1, &part_ids_dev, 0);
            enc.set_buffer(2, &top_scores_dev, 0);
            enc.set_buffer(3, &top_ids_dev, 0);
            enc.set_bytes(4, &lm_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(1), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
    }

    let h_f32: Vec<f32> = h_vec_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
    let lm_w_f32: Vec<f32> = lm_w_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
    let logits_ref = cpu_linear_ref(&h_f32, &lm_w_f32, 1, vocab, hidden);

    let mut logits_got = vec![0.0f32; vocab];
    logits_dev.read_pod(0, &mut logits_got).map_err(|e| e.to_string())?;
    compare_vectors("lm_head_logits_bf16", &logits_got, &logits_ref, 0.999, Some(0.05))?;

    let ref_argmax = logits_ref
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .map(|(i, _)| i as u32)
        .unwrap_or(0);
    let mut top_scores = vec![0.0f32; k_top];
    let mut top_ids = vec![0u32; k_top];
    top_scores_dev.read_pod(0, &mut top_scores).map_err(|e| e.to_string())?;
    top_ids_dev.read_pod(0, &mut top_ids).map_err(|e| e.to_string())?;
    if top_ids[0] != ref_argmax {
        return Err(format!(
            "lm_head_topk argmax mismatch: gpu={} vs cpu={ref_argmax} (scores: gpu={} vs cpu={})",
            top_ids[0], top_scores[0], logits_ref[ref_argmax as usize]
        ));
    }

    // 4. Multi-token (t_count = 7) LM head logits + stage1/stage2 top-K parity (BF16, FP8, NVFP4).
    let mt_t = 7usize;
    let mt_vocab = 2061usize;
    let mt_n_parts = mt_vocab.div_ceil(8).clamp(1, 256);
    let mt_k_top = 8usize;
    let mt_h_bf16 = make_bf16_vec(mt_t * hidden, 711, 0.25);
    let mt_w_bf16 = make_bf16_vec(mt_vocab * hidden, 712, 0.2);
    let mt_h_dev = ctx.upload_pod(&mt_h_bf16).map_err(|e| e.to_string())?;
    let mt_logits_dev = ctx.alloc_zeroed(mt_t * mt_vocab * 4).map_err(|e| e.to_string())?;
    let mt_part_scores_dev = ctx.alloc_zeroed(mt_t * mt_n_parts * 16 * 4).map_err(|e| e.to_string())?;
    let mt_part_ids_dev = ctx.alloc_zeroed(mt_t * mt_n_parts * 16 * 4).map_err(|e| e.to_string())?;
    let mt_top_scores_dev = ctx.alloc_zeroed(mt_t * mt_k_top * 4).map_err(|e| e.to_string())?;
    let mt_top_ids_dev = ctx.alloc_zeroed(mt_t * mt_k_top * 4).map_err(|e| e.to_string())?;

    let mt_h_f32: Vec<f32> = mt_h_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
    let mt_w_f32: Vec<f32> = mt_w_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
    let mt_logits_ref = cpu_linear_ref(&mt_h_f32, &mt_w_f32, mt_t, mt_vocab, hidden);

    let check_mt_results = |label: &str,
                            min_cos: f64,
                            max_abs: Option<f32>,
                            score_tol: f32|
     -> Result<(), String> {
        let mut logits_got = vec![0.0f32; mt_t * mt_vocab];
        mt_logits_dev
            .read_pod(0, &mut logits_got)
            .map_err(|e| e.to_string())?;
        compare_vectors(
            &format!("{label}_logits"),
            &logits_got,
            &mt_logits_ref,
            min_cos,
            max_abs,
        )?;

        let mut got_scores = vec![0.0f32; mt_t * mt_k_top];
        let mut got_ids = vec![0u32; mt_t * mt_k_top];
        mt_top_scores_dev
            .read_pod(0, &mut got_scores)
            .map_err(|e| e.to_string())?;
        mt_top_ids_dev
            .read_pod(0, &mut got_ids)
            .map_err(|e| e.to_string())?;

        for tok in 0..mt_t {
            let row_logits = &logits_got[tok * mt_vocab..(tok + 1) * mt_vocab];
            let mut pairs: Vec<(f32, u32)> = row_logits
                .iter()
                .copied()
                .enumerate()
                .map(|(i, s)| (s, i as u32))
                .collect();
            pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for m in 0..mt_k_top {
                let g_id = got_ids[tok * mt_k_top + m];
                let g_sc = got_scores[tok * mt_k_top + m];
                let (r_sc, r_id) = pairs[m];
                if g_id != r_id || (g_sc - r_sc).abs() > score_tol {
                    return Err(format!(
                        "{label} token {tok} rank {m} mismatch: gpu=(id={g_id}, score={g_sc}) vs logits=(id={r_id}, score={r_sc})"
                    ));
                }
            }
        }
        Ok(())
    };

    // 4a. Multi-token BF16 LM head + top-K (t_count = 7).
    {
        let mt_w_dev = ctx.upload_pod(&mt_w_bf16).map_err(|e| e.to_string())?;
        let mt_p = MslLmHeadParams {
            t_count: mt_t as u32,
            vocab: mt_vocab as u32,
            h_dim: hidden as u32,
            n_parts: mt_n_parts as u32,
            k_top: mt_k_top as u32,
            use_hadamard: 0,
            softcap: 0.0,
            tensor_scale: 1.0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.lm_head_logits_bf16);
            enc.set_buffer(0, &mt_h_dev, 0);
            enc.set_buffer(1, &mt_w_dev, 0);
            enc.set_buffer(2, &mt_logits_dev, 0);
            enc.set_bytes(3, &mt_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(mt_vocab.div_ceil(8), mt_t), tg);

            enc.set_pipeline(&kernels.lm_head_topk_stage1_bf16);
            enc.set_buffer(0, &mt_h_dev, 0);
            enc.set_buffer(1, &mt_w_dev, 0);
            enc.set_buffer(2, &mt_part_scores_dev, 0);
            enc.set_buffer(3, &mt_part_ids_dev, 0);
            enc.set_bytes(4, &mt_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(mt_n_parts, mt_t.div_ceil(8)), tg);

            enc.set_pipeline(&kernels.lm_head_topk_reduce);
            enc.set_buffer(0, &mt_part_scores_dev, 0);
            enc.set_buffer(1, &mt_part_ids_dev, 0);
            enc.set_buffer(2, &mt_top_scores_dev, 0);
            enc.set_buffer(3, &mt_top_ids_dev, 0);
            enc.set_bytes(4, &mt_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(mt_t), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        check_mt_results("lm_head_mt7_bf16", 0.999, Some(0.05), 1e-4)?;
    }

    // 4b. Multi-token FP8 LM head + top-K (t_count = 7).
    {
        let (mt_w_fp8, mt_s_fp8) = quantize_bf16_to_fp8_host(&mt_w_bf16, mt_vocab, hidden);
        let mt_w_fp8_dev = ctx.upload_bytes(&mt_w_fp8).map_err(|e| e.to_string())?;
        let mt_s_fp8_dev = ctx.upload_pod(&mt_s_fp8).map_err(|e| e.to_string())?;
        let mt_p = MslLmHeadParams {
            t_count: mt_t as u32,
            vocab: mt_vocab as u32,
            h_dim: hidden as u32,
            n_parts: mt_n_parts as u32,
            k_top: mt_k_top as u32,
            use_hadamard: 0,
            softcap: 0.0,
            tensor_scale: 1.0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.lm_head_logits_fp8);
            enc.set_buffer(0, &mt_h_dev, 0);
            enc.set_buffer(1, &mt_w_fp8_dev, 0);
            enc.set_buffer(2, &mt_s_fp8_dev, 0);
            enc.set_buffer(3, &mt_logits_dev, 0);
            enc.set_bytes(4, &mt_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(mt_vocab.div_ceil(8), mt_t), tg);

            enc.set_pipeline(&kernels.lm_head_topk_stage1_fp8);
            enc.set_buffer(0, &mt_h_dev, 0);
            enc.set_buffer(1, &mt_w_fp8_dev, 0);
            enc.set_buffer(2, &mt_s_fp8_dev, 0);
            enc.set_buffer(3, &mt_part_scores_dev, 0);
            enc.set_buffer(4, &mt_part_ids_dev, 0);
            enc.set_bytes(5, &mt_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(mt_n_parts, mt_t.div_ceil(8)), tg);

            enc.set_pipeline(&kernels.lm_head_topk_reduce);
            enc.set_buffer(0, &mt_part_scores_dev, 0);
            enc.set_buffer(1, &mt_part_ids_dev, 0);
            enc.set_buffer(2, &mt_top_scores_dev, 0);
            enc.set_buffer(3, &mt_top_ids_dev, 0);
            enc.set_bytes(4, &mt_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(mt_t), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        check_mt_results("lm_head_mt7_fp8", 0.995, None, 1e-4)?;
    }

    // 4c. Multi-token NVFP4 LM head + top-K (t_count = 7, non-Hadamard & Hadamard).
    for use_had in [false, true] {
        let (mt_packed, mt_scales, mt_scale2) =
            quantize_bf16_to_nvfp4_host(&mt_w_bf16, mt_vocab, hidden, use_had);
        let mt_p_dev = ctx.upload_bytes(&mt_packed).map_err(|e| e.to_string())?;
        let mt_s_dev = ctx.upload_bytes(&mt_scales).map_err(|e| e.to_string())?;
        let mt_p = MslLmHeadParams {
            t_count: mt_t as u32,
            vocab: mt_vocab as u32,
            h_dim: hidden as u32,
            n_parts: mt_n_parts as u32,
            k_top: mt_k_top as u32,
            use_hadamard: u32::from(use_had),
            softcap: 0.0,
            tensor_scale: mt_scale2,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.lm_head_logits_nvfp4);
            enc.set_buffer(0, &mt_h_dev, 0);
            enc.set_buffer(1, &mt_p_dev, 0);
            enc.set_buffer(2, &mt_s_dev, 0);
            enc.set_buffer(3, &mt_logits_dev, 0);
            enc.set_bytes(4, &mt_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(mt_vocab.div_ceil(8), mt_t), tg);

            enc.set_pipeline(&kernels.lm_head_topk_stage1_nvfp4);
            enc.set_buffer(0, &mt_h_dev, 0);
            enc.set_buffer(1, &mt_p_dev, 0);
            enc.set_buffer(2, &mt_s_dev, 0);
            enc.set_buffer(3, &mt_part_scores_dev, 0);
            enc.set_buffer(4, &mt_part_ids_dev, 0);
            enc.set_bytes(5, &mt_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(mt_n_parts, mt_t.div_ceil(8)), tg);

            enc.set_pipeline(&kernels.lm_head_topk_reduce);
            enc.set_buffer(0, &mt_part_scores_dev, 0);
            enc.set_buffer(1, &mt_part_ids_dev, 0);
            enc.set_buffer(2, &mt_top_scores_dev, 0);
            enc.set_buffer(3, &mt_top_ids_dev, 0);
            enc.set_bytes(4, &mt_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(mt_t), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let label = if use_had {
            "lm_head_mt7_nvfp4_had"
        } else {
            "lm_head_mt7_nvfp4_nohad"
        };
        let tol = if use_had { 5e-4 } else { 1e-4 };
        check_mt_results(label, 0.97, None, tol)?;
    }

    // 5. Steel tiled FlashPrefill (t_count = 35, head_dim = 128), 2-pass Split-K SDPA (seq_len = 1280),
    // and MoE NR16 BF16 parity against NR8 baseline.
    {
        let n_h = 4usize;
        let n_kv = 2usize;
        let hd = 128usize;
        let gqa = n_h / n_kv;
        let pre_t = 35usize;
        let ctx_len = 1280usize;
        let page_tokens = 64usize;
        let n_pages = ctx_len.div_ceil(page_tokens);
        let scale = 1.0f32 / (hd as f32).sqrt();

        let k_pool_bf16 = make_bf16_vec(n_pages * n_kv * page_tokens * hd, 811, 0.2);
        let v_pool_bf16 = make_bf16_vec(n_pages * n_kv * page_tokens * hd, 812, 0.2);
        let k_pool_f32: Vec<f32> = k_pool_bf16.iter().copied().map(bf16_bits_to_f32).collect();
        let v_pool_f32: Vec<f32> = v_pool_bf16.iter().copied().map(bf16_bits_to_f32).collect();
        let pt: Vec<u32> = (0..n_pages as u32).collect();
        let kp_dev = ctx.upload_pod(&k_pool_bf16).map_err(|e| e.to_string())?;
        let vp_dev = ctx.upload_pod(&v_pool_bf16).map_err(|e| e.to_string())?;
        let pt_dev = ctx.upload_pod(&pt).map_err(|e| e.to_string())?;

        // 5a. SDPA 2-pass split-K vector decode (k_len = 1280).
        let q1_bf16 = make_bf16_vec(n_h * hd, 813, 0.25);
        let q1_f32: Vec<f32> = q1_bf16.iter().copied().map(bf16_bits_to_f32).collect();
        let q1_dev = ctx.upload_pod(&q1_bf16).map_err(|e| e.to_string())?;
        let n_splits = 5usize;
        let part_o = ctx.alloc_zeroed(n_h * n_splits * hd * 4).map_err(|e| e.to_string())?;
        let part_m = ctx.alloc_zeroed(n_h * n_splits * 4).map_err(|e| e.to_string())?;
        let part_l = ctx.alloc_zeroed(n_h * n_splits * 4).map_err(|e| e.to_string())?;
        let out1_dev = ctx.alloc_zeroed(n_h * hd * 2).map_err(|e| e.to_string())?;
        let sdpa_p = MslSdpa2PassParams {
            t_count: 1,
            num_heads: n_h as u32,
            num_kv_heads: n_kv as u32,
            head_dim: hd as u32,
            pos_start: (ctx_len - 1) as u32,
            sliding_window: 0,
            n_splits: n_splits as u32,
            _pad0: 0,
            scale,
            softcap: 0.0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.sdpa_vector_2pass_stage1);
            enc.set_buffer(0, &q1_dev, 0);
            enc.set_buffer(1, &kp_dev, 0);
            enc.set_buffer(2, &vp_dev, 0);
            enc.set_buffer(3, &pt_dev, 0);
            enc.set_buffer(4, &part_o, 0);
            enc.set_buffer(5, &part_m, 0);
            enc.set_buffer(6, &part_l, 0);
            enc.set_bytes(7, &sdpa_p);
            enc.dispatch_threadgroups(MtlSize::new(n_h, n_splits, 1), MtlSize::grid_1d(256));

            enc.set_pipeline(&kernels.sdpa_vector_2pass_reduce);
            enc.set_buffer(0, &part_o, 0);
            enc.set_buffer(1, &part_m, 0);
            enc.set_buffer(2, &part_l, 0);
            enc.set_buffer(3, &out1_dev, 0);
            enc.set_bytes(4, &sdpa_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_h, 1), MtlSize::grid_1d(256));
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut out1_u16 = vec![0u16; n_h * hd];
        out1_dev.read_pod(0, &mut out1_u16).map_err(|e| e.to_string())?;
        let out1_got: Vec<f32> = out1_u16.iter().copied().map(bf16_bits_to_f32).collect();
        let mut out1_ref = vec![0.0f32; n_h * hd];
        for h in 0..n_h {
            let kvh = h / gqa;
            let qh = &q1_f32[h * hd..(h + 1) * hd];
            let mut sc = vec![0.0f32; ctx_len];
            let mut mx = f32::NEG_INFINITY;
            for (kp, sc_v) in sc.iter_mut().enumerate() {
                let pg = kp / page_tokens;
                let sip = kp % page_tokens;
                let base = ((pg * n_kv + kvh) * page_tokens + sip) * hd;
                let dot: f32 = qh.iter().zip(&k_pool_f32[base..base + hd]).map(|(a, b)| a * b).sum();
                *sc_v = dot * scale;
                mx = mx.max(*sc_v);
            }
            let exps: Vec<f32> = sc.iter().map(|&v| (v - mx).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            for (kp, &e) in exps.iter().enumerate() {
                let w = e / sum_e;
                let pg = kp / page_tokens;
                let sip = kp % page_tokens;
                let base = ((pg * n_kv + kvh) * page_tokens + sip) * hd;
                for d in 0..hd {
                    out1_ref[h * hd + d] += w * v_pool_f32[base + d];
                }
            }
        }
        compare_vectors("sdpa_vector_2pass", &out1_got, &out1_ref, 0.999, Some(0.02))?;

        // 5b. Steel tiled FlashPrefill causal parity (t_count = 35, head_dim = 128).
        if ctx.info.supports_simdgroup_matrix {
            let q_pre_bf16 = make_bf16_vec(pre_t * n_h * hd, 814, 0.25);
            let q_pre_f32: Vec<f32> = q_pre_bf16.iter().copied().map(bf16_bits_to_f32).collect();
            let q_pre_dev = ctx.upload_pod(&q_pre_bf16).map_err(|e| e.to_string())?;
            let out_pre_dev = ctx.alloc_zeroed(pre_t * n_h * hd * 2).map_err(|e| e.to_string())?;
            let pre_start = 96usize;
            let steel_p = MslAttnParams {
                t_count: pre_t as u32,
                num_heads: n_h as u32,
                num_kv_heads: n_kv as u32,
                head_dim: hd as u32,
                pos_start: pre_start as u32,
                sliding_window: 0,
                scale,
                softcap: 0.0,
            };
            let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
            {
                let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                enc.set_pipeline(&kernels.paged_gqa_steel_prefill_causal);
                enc.set_buffer(0, &q_pre_dev, 0);
                enc.set_buffer(1, &kp_dev, 0);
                enc.set_buffer(2, &vp_dev, 0);
                enc.set_buffer(3, &pt_dev, 0);
                enc.set_buffer(4, &out_pre_dev, 0);
                enc.set_bytes(5, &steel_p);
                enc.dispatch_threadgroups(MtlSize::grid_2d(n_h, pre_t.div_ceil(32)), MtlSize::grid_1d(128));
                enc.end();
            }
            cmd.commit_and_wait().map_err(|e| e.to_string())?;
            let mut pre_u16 = vec![0u16; pre_t * n_h * hd];
            out_pre_dev.read_pod(0, &mut pre_u16).map_err(|e| e.to_string())?;
            let pre_got: Vec<f32> = pre_u16.iter().copied().map(bf16_bits_to_f32).collect();
            let mut pre_ref = vec![0.0f32; pre_t * n_h * hd];
            for tq in 0..pre_t {
                let q_pos = pre_start + tq;
                for h in 0..n_h {
                    let kvh = h / gqa;
                    let q_off = (tq * n_h + h) * hd;
                    let qh = &q_pre_f32[q_off..q_off + hd];
                    let mut sc = vec![0.0f32; q_pos + 1];
                    let mut mx = f32::NEG_INFINITY;
                    for (kp, sc_v) in sc.iter_mut().enumerate() {
                        let base = (((kp / page_tokens) * n_kv + kvh) * page_tokens + (kp % page_tokens)) * hd;
                        let dot: f32 = qh.iter().zip(&k_pool_f32[base..base + hd]).map(|(a, b)| a * b).sum();
                        *sc_v = dot * scale;
                        mx = mx.max(*sc_v);
                    }
                    let exps: Vec<f32> = sc.iter().map(|&v| (v - mx).exp()).collect();
                    let sum_e: f32 = exps.iter().sum();
                    for (kp, &e) in exps.iter().enumerate() {
                        let w = e / sum_e;
                        let base = (((kp / page_tokens) * n_kv + kvh) * page_tokens + (kp % page_tokens)) * hd;
                        for d in 0..hd {
                            pre_ref[q_off + d] += w * v_pool_f32[base + d];
                        }
                    }
                }
            }
            compare_vectors("paged_gqa_steel_prefill_causal", &pre_got, &pre_ref, 0.999, Some(0.02))?;
        }

        // 5c. MoE NR16 BF16 parity vs NR8 baseline.
        let m_t = 3usize;
        let m_tk = 2usize;
        let m_e = 4usize;
        let m_h = 128usize;
        let m_inter = 144usize;
        let m_x = make_bf16_vec(m_t * m_h, 821, 0.25);
        let m_gu = make_bf16_vec(m_e * 2 * m_inter * m_h, 822, 0.2);
        let m_dn = make_bf16_vec(m_e * m_h * m_inter, 823, 0.2);
        let m_ids = vec![0u32, 2, 1, 3, 2, 0];
        let m_wts = vec![0.6f32, 0.4, 0.7, 0.3, 0.55, 0.45];
        let mx_dev = ctx.upload_pod(&m_x).map_err(|e| e.to_string())?;
        let mgu_dev = ctx.upload_pod(&m_gu).map_err(|e| e.to_string())?;
        let mdn_dev = ctx.upload_pod(&m_dn).map_err(|e| e.to_string())?;
        let mids_dev = ctx.upload_pod(&m_ids).map_err(|e| e.to_string())?;
        let mwts_dev = ctx.upload_pod(&m_wts).map_err(|e| e.to_string())?;
        let mh8 = ctx.alloc_zeroed(m_t * m_tk * m_inter * 2).map_err(|e| e.to_string())?;
        let mh16 = ctx.alloc_zeroed(m_t * m_tk * m_inter * 2).map_err(|e| e.to_string())?;
        let y8 = ctx.alloc_zeroed(m_t * m_tk * m_h * 4).map_err(|e| e.to_string())?;
        let y16 = ctx.alloc_zeroed(m_t * m_tk * m_h * 4).map_err(|e| e.to_string())?;
        let moe_p = MslMoeFfnParams {
            t_count: m_t as u32,
            top_k: m_tk as u32,
            h_dim: m_h as u32,
            inter_dim: m_inter as u32,
            act_kind: 0,
            _pad0: 0,
        };
        let tk_tot = m_t * m_tk;
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.moe_up_act_bf16);
            enc.set_buffer(0, &mx_dev, 0);
            enc.set_buffer(1, &mids_dev, 0);
            enc.set_buffer(2, &mgu_dev, 0);
            enc.set_buffer(3, &mh8, 0);
            enc.set_bytes(4, &moe_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(m_inter.div_ceil(8), tk_tot), tg);

            enc.set_pipeline(&kernels.moe_down_combine_bf16);
            enc.set_buffer(0, &mh8, 0);
            enc.set_buffer(1, &mids_dev, 0);
            enc.set_buffer(2, &mwts_dev, 0);
            enc.set_buffer(3, &mdn_dev, 0);
            enc.set_buffer(4, &y8, 0);
            enc.set_bytes(5, &moe_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(m_h.div_ceil(8), tk_tot), tg);

            enc.set_pipeline(&kernels.moe_up_act_bf16_nr16);
            enc.set_buffer(0, &mx_dev, 0);
            enc.set_buffer(1, &mids_dev, 0);
            enc.set_buffer(2, &mgu_dev, 0);
            enc.set_buffer(3, &mh16, 0);
            enc.set_bytes(4, &moe_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(m_inter.div_ceil(16), tk_tot), tg);

            enc.set_pipeline(&kernels.moe_down_combine_bf16_nr16);
            enc.set_buffer(0, &mh16, 0);
            enc.set_buffer(1, &mids_dev, 0);
            enc.set_buffer(2, &mwts_dev, 0);
            enc.set_buffer(3, &mdn_dev, 0);
            enc.set_buffer(4, &y16, 0);
            enc.set_bytes(5, &moe_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(m_h.div_ceil(16), tk_tot), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut y8_f = vec![0.0f32; m_t * m_tk * m_h];
        let mut y16_f = vec![0.0f32; m_t * m_tk * m_h];
        y8.read_pod(0, &mut y8_f).map_err(|e| e.to_string())?;
        y16.read_pod(0, &mut y16_f).map_err(|e| e.to_string())?;
        compare_vectors("moe_bf16_nr16_vs_nr8", &y16_f, &y8_f, 0.99999, Some(1e-4))?;
    }

    Ok(())
}

fn e4m3_bits_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0f) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        sign * (mant * 0.125) * 2.0f32.powi(-6)
    } else if exp == 15 && (b & 0x07) == 7 {
        0.0
    } else {
        sign * (1.0 + mant * 0.125) * 2.0f32.powi(exp - 7)
    }
}

fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-40.0, 40.0)).exp())
}

fn bf16_roundtrip_f64(v: f64) -> f64 {
    bf16_bits_to_f32(f32_to_bf16_bits(v as f32)) as f64
}

fn check_qwen4_hyperconn_parity(
    ctx: &std::sync::Arc<MetalContext>,
    kernels: &Qwen4MetalKernels,
) -> Result<(), String> {
    let t_count = 3usize;
    let h_dim = 128usize;
    let s_streams = 4usize;
    let sh_dim = s_streams * h_dim;
    let lowrank = 32usize;
    let vocab_size = 16usize;
    let eps = 1e-6f32;
    let top_k = 3usize;

    let tok_ids = vec![2u32, 7, 13];
    let embed_bf16 = make_bf16_vec(vocab_size * h_dim, 810, 0.35);
    let hc_norm_w = make_f32_vec(s_streams * h_dim, 811, 0.25, 0.9);
    let down_bf16 = make_bf16_vec(lowrank * sh_dim, 812, 0.12);
    let inj_bf16 = make_bf16_vec(s_streams * sh_dim, 813, 0.15);
    let up_perm_bf16 = make_bf16_vec(sh_dim * lowrank, 814, 0.14);
    let branch_bf16 = make_bf16_vec(t_count * h_dim, 815, 0.2);
    let y_accum_f32 = make_f32_vec(t_count * top_k * h_dim, 816, 0.18, 0.02);
    let shared_bf16 = make_bf16_vec(t_count * h_dim, 817, 0.16);
    let shared_scale_f32 = vec![0.35f32, 0.65, 0.9];

    let (down_fp8_bytes, down_fp8_scales) = quantize_bf16_to_fp8_host(&down_bf16, lowrank, sh_dim);
    let (up_fp8_bytes, up_fp8_scales) = quantize_bf16_to_fp8_host(&up_perm_bf16, sh_dim, lowrank);

    let tok_dev = ctx.upload_pod(&tok_ids).map_err(|e| e.to_string())?;
    let embed_dev = ctx.upload_pod(&embed_bf16).map_err(|e| e.to_string())?;
    let r_dev = ctx.alloc_zeroed(t_count * sh_dim * 2).map_err(|e| e.to_string())?;
    let hc_norm_dev = ctx.upload_pod(&hc_norm_w).map_err(|e| e.to_string())?;
    let xn_dev = ctx.alloc_zeroed(t_count * sh_dim * 2).map_err(|e| e.to_string())?;

    let down_bf16_dev = ctx.upload_pod(&down_bf16).map_err(|e| e.to_string())?;
    let down_fp8_dev = ctx.upload_bytes(&down_fp8_bytes).map_err(|e| e.to_string())?;
    let down_sc_dev = ctx.upload_pod(&down_fp8_scales).map_err(|e| e.to_string())?;
    let inj_dev = ctx.upload_pod(&inj_bf16).map_err(|e| e.to_string())?;
    let r_lat_bf16_dev = ctx.alloc_zeroed(t_count * lowrank * 2).map_err(|e| e.to_string())?;
    let r_lat_fp8_dev = ctx.alloc_zeroed(t_count * lowrank * 2).map_err(|e| e.to_string())?;
    let gr_inj_bf16_dev = ctx.alloc_zeroed(t_count * s_streams * 4).map_err(|e| e.to_string())?;
    let gr_inj_fp8_dev = ctx.alloc_zeroed(t_count * s_streams * 4).map_err(|e| e.to_string())?;

    let up_bf16_dev = ctx.upload_pod(&up_perm_bf16).map_err(|e| e.to_string())?;
    let up_fp8_dev = ctx.upload_bytes(&up_fp8_bytes).map_err(|e| e.to_string())?;
    let up_sc_dev = ctx.upload_pod(&up_fp8_scales).map_err(|e| e.to_string())?;
    let x_bf16_dev = ctx.alloc_zeroed(t_count * h_dim * 2).map_err(|e| e.to_string())?;
    let x_fp8_dev = ctx.alloc_zeroed(t_count * h_dim * 2).map_err(|e| e.to_string())?;

    let branch_dev = ctx.upload_pod(&branch_bf16).map_err(|e| e.to_string())?;
    let y_accum_dev = ctx.upload_pod(&y_accum_f32).map_err(|e| e.to_string())?;
    let shared_dev = ctx.upload_pod(&shared_bf16).map_err(|e| e.to_string())?;
    let shared_scale_dev = ctx.upload_pod(&shared_scale_f32).map_err(|e| e.to_string())?;

    let embed_p = MslQwen4EmbedParams {
        t_count: t_count as u32,
        h_dim: h_dim as u32,
        s_streams: s_streams as u32,
        vocab_size: vocab_size as u32,
    };
    let norm_p = MslQwen4GrNormParams {
        t_count: t_count as u32,
        h_dim: h_dim as u32,
        s_streams: s_streams as u32,
        w_stride: h_dim as u32,
        eps,
        add_one: 1.0,
    };
    let down_p = MslQwen4GrDownParams {
        t_count: t_count as u32,
        sh_dim: sh_dim as u32,
        lowrank: lowrank as u32,
        s_streams: s_streams as u32,
        with_inject: 1,
        _pad0: 0,
    };
    let up_p = MslQwen4GrUpParams {
        t_count: t_count as u32,
        h_dim: h_dim as u32,
        lowrank: lowrank as u32,
        s_streams: s_streams as u32,
    };
    let inj_p = MslQwen4GrInjectParams {
        t_count: t_count as u32,
        h_dim: h_dim as u32,
        s_streams: s_streams as u32,
        top_k: top_k as u32,
    };
    let tg256 = MtlSize::grid_1d(256);

    let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
    {
        let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
        enc.set_pipeline(&kernels.embed_gather_4stream);
        enc.set_buffer(0, &tok_dev, 0);
        enc.set_buffer(1, &embed_dev, 0);
        enc.set_buffer(2, &r_dev, 0);
        enc.set_bytes(3, &embed_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(h_dim.div_ceil(256), t_count), tg256);

        enc.set_pipeline(&kernels.gr_norm_grouped);
        enc.set_buffer(0, &r_dev, 0);
        enc.set_buffer(1, &hc_norm_dev, 0);
        enc.set_buffer(2, &xn_dev, 0);
        enc.set_bytes(3, &norm_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count * s_streams), tg256);

        enc.set_pipeline(&kernels.gr_down_silu_inject_bf16);
        enc.set_buffer(0, &xn_dev, 0);
        enc.set_buffer(1, &down_bf16_dev, 0);
        enc.set_buffer(2, &inj_dev, 0);
        enc.set_buffer(3, &r_lat_bf16_dev, 0);
        enc.set_buffer(4, &gr_inj_bf16_dev, 0);
        enc.set_bytes(5, &down_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(lowrank + s_streams, t_count), tg256);

        enc.set_pipeline(&kernels.gr_down_silu_inject_fp8);
        enc.set_buffer(0, &xn_dev, 0);
        enc.set_buffer(1, &down_fp8_dev, 0);
        enc.set_buffer(2, &down_sc_dev, 0);
        enc.set_buffer(3, &inj_dev, 0);
        enc.set_buffer(4, &r_lat_fp8_dev, 0);
        enc.set_buffer(5, &gr_inj_fp8_dev, 0);
        enc.set_bytes(6, &down_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(lowrank + s_streams, t_count), tg256);

        enc.set_pipeline(&kernels.gr_up_mix_reduce_bf16);
        enc.set_buffer(0, &xn_dev, 0);
        enc.set_buffer(1, &r_lat_bf16_dev, 0);
        enc.set_buffer(2, &up_bf16_dev, 0);
        enc.set_buffer(3, &x_bf16_dev, 0);
        enc.set_bytes(4, &up_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(h_dim.div_ceil(8), t_count), tg256);

        enc.set_pipeline(&kernels.gr_up_mix_reduce_fp8);
        enc.set_buffer(0, &xn_dev, 0);
        enc.set_buffer(1, &r_lat_bf16_dev, 0);
        enc.set_buffer(2, &up_fp8_dev, 0);
        enc.set_buffer(3, &up_sc_dev, 0);
        enc.set_buffer(4, &x_fp8_dev, 0);
        enc.set_bytes(5, &up_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(h_dim.div_ceil(8), t_count), tg256);

        enc.set_pipeline(&kernels.gr_residual_inject);
        enc.set_buffer(0, &r_dev, 0);
        enc.set_buffer(1, &branch_dev, 0);
        enc.set_buffer(2, &gr_inj_bf16_dev, 0);
        enc.set_bytes(3, &inj_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(h_dim.div_ceil(256), t_count), tg256);

        enc.set_pipeline(&kernels.moe_shared_gr_finalize);
        enc.set_buffer(0, &r_dev, 0);
        enc.set_buffer(1, &y_accum_dev, 0);
        enc.set_buffer(2, &shared_dev, 0);
        enc.set_buffer(3, &shared_scale_dev, 0);
        enc.set_buffer(4, &gr_inj_bf16_dev, 0);
        enc.set_bytes(5, &inj_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(h_dim.div_ceil(256), t_count), tg256);
        enc.end();
    }
    cmd.commit_and_wait().map_err(|e| e.to_string())?;

    // Independent CPU FP64 oracle for HyperConn chain.
    let mut r_ref = vec![0.0f64; t_count * sh_dim];
    for (t, &tok) in tok_ids.iter().enumerate() {
        for s in 0..s_streams {
            for d in 0..h_dim {
                let v = bf16_bits_to_f32(embed_bf16[(tok as usize) * h_dim + d]) as f64;
                r_ref[t * sh_dim + s * h_dim + d] = v;
            }
        }
    }
    let mut xn_ref = vec![0.0f64; t_count * sh_dim];
    for t in 0..t_count {
        for s in 0..s_streams {
            let base = t * sh_dim + s * h_dim;
            let sq: f64 = (0..h_dim).map(|d| r_ref[base + d] * r_ref[base + d]).sum();
            let inv = 1.0 / (sq / (h_dim as f64) + eps as f64).sqrt();
            for d in 0..h_dim {
                let w = hc_norm_w[s * h_dim + d] as f64 + 1.0;
                xn_ref[base + d] = bf16_roundtrip_f64(r_ref[base + d] * inv * w);
            }
        }
    }

    let mut r_lat_bf16_ref = vec![0.0f64; t_count * lowrank];
    let mut r_lat_fp8_ref = vec![0.0f64; t_count * lowrank];
    let mut inj_ref = vec![0.0f64; t_count * s_streams];
    for t in 0..t_count {
        for row in 0..lowrank {
            let mut acc_bf = 0.0f64;
            let mut acc_fp8 = 0.0f64;
            for d in 0..sh_dim {
                let xv = xn_ref[t * sh_dim + d];
                acc_bf += xv * (bf16_bits_to_f32(down_bf16[row * sh_dim + d]) as f64);
                acc_fp8 += xv * (e4m3_bits_to_f32(down_fp8_bytes[row * sh_dim + d]) as f64);
            }
            r_lat_bf16_ref[t * lowrank + row] = bf16_roundtrip_f64(silu_f64(acc_bf / s_streams as f64));
            let scaled_fp8 = (acc_fp8 * down_fp8_scales[row] as f64) / (s_streams as f64);
            r_lat_fp8_ref[t * lowrank + row] = bf16_roundtrip_f64(silu_f64(scaled_fp8));
        }
        for s in 0..s_streams {
            let mut acc = 0.0f64;
            for d in 0..sh_dim {
                acc += xn_ref[t * sh_dim + d] * (bf16_bits_to_f32(inj_bf16[s * sh_dim + d]) as f64);
            }
            inj_ref[t * s_streams + s] = 2.0 * sigmoid_f64(acc / s_streams as f64);
        }
    }

    let mut x_bf16_ref = vec![0.0f64; t_count * h_dim];
    let mut x_fp8_ref = vec![0.0f64; t_count * h_dim];
    for t in 0..t_count {
        for d in 0..h_dim {
            let mut sum_bf = 0.0f64;
            let mut sum_fp8 = 0.0f64;
            for s in 0..s_streams {
                let row = d * s_streams + s;
                let mut dot_bf = 0.0f64;
                let mut dot_fp8 = 0.0f64;
                for lr in 0..lowrank {
                    let rv = r_lat_bf16_ref[t * lowrank + lr];
                    dot_bf += rv * (bf16_bits_to_f32(up_perm_bf16[row * lowrank + lr]) as f64);
                    dot_fp8 += rv * (e4m3_bits_to_f32(up_fp8_bytes[row * lowrank + lr]) as f64);
                }
                let xv = xn_ref[t * sh_dim + s * h_dim + d];
                sum_bf += sigmoid_f64(dot_bf) * xv;
                sum_fp8 += sigmoid_f64(dot_fp8 * up_fp8_scales[row] as f64) * xv;
            }
            x_bf16_ref[t * h_dim + d] = sum_bf / (s_streams as f64);
            x_fp8_ref[t * h_dim + d] = sum_fp8 / (s_streams as f64);
        }
    }

    for t in 0..t_count {
        for d in 0..h_dim {
            let br = bf16_bits_to_f32(branch_bf16[t * h_dim + d]) as f64;
            let mut moe_acc = 0.0f64;
            for k in 0..top_k {
                moe_acc += y_accum_f32[(t * top_k + k) * h_dim + d] as f64;
            }
            moe_acc += (shared_scale_f32[t] as f64) * (bf16_bits_to_f32(shared_bf16[t * h_dim + d]) as f64);
            for s in 0..s_streams {
                let idx = t * sh_dim + s * h_dim + d;
                let g = inj_ref[t * s_streams + s];
                let r1 = bf16_roundtrip_f64(r_ref[idx] + g * br);
                r_ref[idx] = bf16_roundtrip_f64(r1 + g * moe_acc);
            }
        }
    }

    let read_bf16 = |buf: &danlu_quant::MetalBuffer, len: usize| -> Result<Vec<f32>, String> {
        let mut raw = vec![0u16; len];
        buf.read_pod(0, &mut raw).map_err(|e| e.to_string())?;
        Ok(raw.into_iter().map(bf16_bits_to_f32).collect())
    };
    let read_f32 = |buf: &danlu_quant::MetalBuffer, len: usize| -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; len];
        buf.read_pod(0, &mut out).map_err(|e| e.to_string())?;
        Ok(out)
    };
    let to_f32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };

    compare_vectors("qwen4_gr_norm_grouped", &read_bf16(&xn_dev, t_count * sh_dim)?, &to_f32(&xn_ref), 0.9995, Some(0.03))?;
    compare_vectors("qwen4_gr_down_silu_inject_bf16(r)", &read_bf16(&r_lat_bf16_dev, t_count * lowrank)?, &to_f32(&r_lat_bf16_ref), 0.9995, Some(0.03))?;
    compare_vectors("qwen4_gr_down_silu_inject_fp8(r)", &read_bf16(&r_lat_fp8_dev, t_count * lowrank)?, &to_f32(&r_lat_fp8_ref), 0.9995, Some(0.03))?;
    compare_vectors("qwen4_gr_down_silu_inject(inj)", &read_f32(&gr_inj_bf16_dev, t_count * s_streams)?, &to_f32(&inj_ref), 0.9999, Some(0.01))?;
    compare_vectors("qwen4_gr_down_silu_inject_fp8(inj)", &read_f32(&gr_inj_fp8_dev, t_count * s_streams)?, &to_f32(&inj_ref), 0.9999, Some(0.01))?;
    compare_vectors("qwen4_gr_up_mix_reduce_bf16", &read_bf16(&x_bf16_dev, t_count * h_dim)?, &to_f32(&x_bf16_ref), 0.9995, Some(0.03))?;
    compare_vectors("qwen4_gr_up_mix_reduce_fp8", &read_bf16(&x_fp8_dev, t_count * h_dim)?, &to_f32(&x_fp8_ref), 0.9995, Some(0.03))?;
    compare_vectors("qwen4_moe_shared_gr_finalize(r)", &read_bf16(&r_dev, t_count * sh_dim)?, &to_f32(&r_ref), 0.9995, Some(0.04))?;
    Ok(())
}

fn check_qwen4_ple_parity(
    ctx: &std::sync::Arc<MetalContext>,
    kernels: &Qwen4MetalKernels,
) -> Result<(), String> {
    let t_count = 3usize;
    let h_dim = 64usize;
    let s_streams = 4usize;
    let sh_dim = s_streams * h_dim;
    let eps = 1e-6f32;
    let ple_scale = 0.125f32;

    let ple_raw_bf16 = make_bf16_vec(t_count * h_dim, 820, 0.4);
    let (ple_fp8, _) = quantize_bf16_to_fp8_host(&ple_raw_bf16, t_count, h_dim);
    let r_init_bf16 = make_bf16_vec(t_count * sh_dim, 821, 0.3);
    let k_proj_bf16 = make_bf16_vec(t_count * sh_dim, 822, 0.28);
    let norm_k_p1 = make_f32_vec(sh_dim, 823, 0.2, 0.9);
    let norm_q_p1 = make_f32_vec(sh_dim, 824, 0.2, 0.9);
    let norm_c_p1 = make_f32_vec(sh_dim, 825, 0.2, 0.9);
    let conv_w = make_f32_vec(sh_dim * 4, 826, 0.25, 0.05);
    let conv_state_init = make_bf16_vec(9 * sh_dim, 827, 0.2);

    let ple_fp8_dev = ctx.upload_bytes(&ple_fp8).map_err(|e| e.to_string())?;
    let v_proj_dev = ctx.alloc_zeroed(t_count * h_dim * 2).map_err(|e| e.to_string())?;
    let r_dev = ctx.upload_pod(&r_init_bf16).map_err(|e| e.to_string())?;
    let k_proj_dev = ctx.upload_pod(&k_proj_bf16).map_err(|e| e.to_string())?;
    let nk_dev = ctx.upload_pod(&norm_k_p1).map_err(|e| e.to_string())?;
    let nq_dev = ctx.upload_pod(&norm_q_p1).map_err(|e| e.to_string())?;
    let nc_dev = ctx.upload_pod(&norm_c_p1).map_err(|e| e.to_string())?;
    let u_dev = ctx.alloc_zeroed(t_count * sh_dim * 2).map_err(|e| e.to_string())?;
    let c_dev = ctx.alloc_zeroed(t_count * sh_dim * 2).map_err(|e| e.to_string())?;
    let conv_w_dev = ctx.upload_pod(&conv_w).map_err(|e| e.to_string())?;
    let conv_st_dev = ctx.upload_pod(&conv_state_init).map_err(|e| e.to_string())?;

    let dq_p = MslQwen4PleDequantParams {
        total_elems: (t_count * h_dim) as u32,
        weight_scale: ple_scale,
    };
    let gate_p = MslQwen4PleGateParams {
        t_count: t_count as u32,
        h_dim: h_dim as u32,
        s_streams: s_streams as u32,
        eps,
    };
    let conv_p = MslQwen4PleConvParams {
        t_count: t_count as u32,
        sh_dim: sh_dim as u32,
        write_state: 1,
        _pad0: 0,
    };
    let tg256 = MtlSize::grid_1d(256);

    let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
    {
        let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
        enc.set_pipeline(&kernels.ple_dequant_fp8);
        enc.set_buffer(0, &ple_fp8_dev, 0);
        enc.set_buffer(1, &v_proj_dev, 0);
        enc.set_bytes(2, &dq_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d((t_count * h_dim).div_ceil(256)), tg256);

        enc.set_pipeline(&kernels.ple_gate_gv_conv_norm);
        enc.set_buffer(0, &r_dev, 0);
        enc.set_buffer(1, &k_proj_dev, 0);
        enc.set_buffer(2, &v_proj_dev, 0);
        enc.set_buffer(3, &nk_dev, 0);
        enc.set_buffer(4, &nq_dev, 0);
        enc.set_buffer(5, &nc_dev, 0);
        enc.set_buffer(6, &u_dev, 0);
        enc.set_buffer(7, &c_dev, 0);
        enc.set_bytes(8, &gate_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count * s_streams), tg256);

        enc.set_pipeline(&kernels.ple_dilated_conv_inject);
        enc.set_buffer(0, &r_dev, 0);
        enc.set_buffer(1, &u_dev, 0);
        enc.set_buffer(2, &c_dev, 0);
        enc.set_buffer(3, &conv_w_dev, 0);
        enc.set_buffer(4, &conv_st_dev, 0);
        enc.set_bytes(5, &conv_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(sh_dim.div_ceil(256)), tg256);
        enc.end();
    }
    cmd.commit_and_wait().map_err(|e| e.to_string())?;

    let v_ref: Vec<f64> = ple_fp8
        .iter()
        .map(|&b| bf16_roundtrip_f64((e4m3_bits_to_f32(b) * ple_scale) as f64))
        .collect();
    let mut u_ref = vec![0.0f64; t_count * sh_dim];
    let mut c_ref = vec![0.0f64; t_count * sh_dim];
    let mut r_ref: Vec<f64> = r_init_bf16.iter().map(|&b| bf16_bits_to_f32(b) as f64).collect();
    let mut st_ref: Vec<f64> = conv_state_init.iter().map(|&b| bf16_bits_to_f32(b) as f64).collect();

    for t in 0..t_count {
        for s in 0..s_streams {
            let ts_base = t * sh_dim + s * h_dim;
            let s_base = s * h_dim;
            let mut ksq = 0.0f64;
            let mut qsq = 0.0f64;
            let mut kq = 0.0f64;
            for d in 0..h_dim {
                let kv = bf16_bits_to_f32(k_proj_bf16[ts_base + d]) as f64;
                let qv = r_ref[ts_base + d];
                ksq += kv * kv;
                qsq += qv * qv;
                kq += kv * (norm_k_p1[s_base + d] as f64) * qv * (norm_q_p1[s_base + d] as f64);
            }
            let inv_k = 1.0 / (ksq / (h_dim as f64) + eps as f64).sqrt();
            let inv_q = 1.0 / (qsq / (h_dim as f64) + eps as f64).sqrt();
            let dot = kq * inv_k * inv_q / (h_dim as f64).sqrt();
            let g_abs = dot.abs().max(1e-6).sqrt();
            let sig = sigmoid_f64(if dot >= 0.0 { g_abs } else { -g_abs });
            let mut usq = 0.0f64;
            for d in 0..h_dim {
                let uv = sig * v_ref[t * h_dim + d];
                u_ref[ts_base + d] = bf16_roundtrip_f64(uv);
                usq += uv * uv;
            }
            let inv_u = 1.0 / (usq / (h_dim as f64) + eps as f64).sqrt();
            for d in 0..h_dim {
                let uv = sig * v_ref[t * h_dim + d];
                c_ref[ts_base + d] = bf16_roundtrip_f64(uv * inv_u * (norm_c_p1[s_base + d] as f64));
            }
        }
    }

    for d in 0..sh_dim {
        let mut h = [0.0f64; 9];
        for f in 0..9 {
            h[f] = st_ref[f * sh_dim + d];
        }
        for t in 0..t_count {
            let idx = t * sh_dim + d;
            let conv = (conv_w[d * 4] as f64) * h[0]
                + (conv_w[d * 4 + 1] as f64) * h[3]
                + (conv_w[d * 4 + 2] as f64) * h[6]
                + (conv_w[d * 4 + 3] as f64) * c_ref[idx];
            r_ref[idx] = bf16_roundtrip_f64(r_ref[idx] + u_ref[idx] + silu_f64(conv));
            for f in 0..8 {
                h[f] = h[f + 1];
            }
            h[8] = c_ref[idx];
        }
        for f in 0..9 {
            st_ref[f * sh_dim + d] = bf16_roundtrip_f64(h[f]);
        }
    }

    let mut r_got_b = vec![0u16; t_count * sh_dim];
    let mut st_got_b = vec![0u16; 9 * sh_dim];
    r_dev.read_pod(0, &mut r_got_b).map_err(|e| e.to_string())?;
    conv_st_dev.read_pod(0, &mut st_got_b).map_err(|e| e.to_string())?;
    let r_got: Vec<f32> = r_got_b.into_iter().map(bf16_bits_to_f32).collect();
    let st_got: Vec<f32> = st_got_b.into_iter().map(bf16_bits_to_f32).collect();
    let r_exp: Vec<f32> = r_ref.into_iter().map(|x| x as f32).collect();
    let st_exp: Vec<f32> = st_ref.into_iter().map(|x| x as f32).collect();
    compare_vectors("qwen4_ple_dilated_conv_inject(r)", &r_got, &r_exp, 0.9995, Some(0.03))?;
    compare_vectors("qwen4_ple_dilated_conv_inject(state)", &st_got, &st_exp, 0.9995, Some(0.03))?;
    Ok(())
}

fn check_qwen4_gdn_parity(
    ctx: &std::sync::Arc<MetalContext>,
    kernels: &Qwen4MetalKernels,
) -> Result<(), String> {
    let t_count = 4usize;
    let qk_heads = 2usize;
    let v_heads = 4usize;
    let head_dim = 64usize;
    let d_tot = (2 * qk_heads + v_heads) * head_dim;
    let eps = 1e-6f32;

    let qkv_init = make_bf16_vec(t_count * d_tot, 830, 0.25);
    let conv_w = make_f32_vec(d_tot * 4, 831, 0.2, 0.05);
    let conv_st_init = make_bf16_vec(3 * d_tot, 832, 0.18);
    let a_in = make_bf16_vec(t_count * v_heads, 833, 0.3);
    let b_in = make_bf16_vec(t_count * v_heads, 834, 0.35);
    let dt_bias = make_f32_vec(v_heads, 835, 0.15, 0.1);
    let a_log = make_f32_vec(v_heads, 836, 0.2, -1.2);
    let state_init = make_f32_vec(v_heads * head_dim * head_dim, 837, 0.05, 0.01);
    let z_in = make_bf16_vec(t_count * v_heads * head_dim, 838, 0.25);
    let norm_w = make_f32_vec(head_dim, 839, 0.2, 1.0);

    let qkv_dev = ctx.upload_pod(&qkv_init).map_err(|e| e.to_string())?;
    let conv_w_dev = ctx.upload_pod(&conv_w).map_err(|e| e.to_string())?;
    let conv_st_dev = ctx.upload_pod(&conv_st_init).map_err(|e| e.to_string())?;
    let a_dev = ctx.upload_pod(&a_in).map_err(|e| e.to_string())?;
    let b_dev = ctx.upload_pod(&b_in).map_err(|e| e.to_string())?;
    let dt_dev = ctx.upload_pod(&dt_bias).map_err(|e| e.to_string())?;
    let alog_dev = ctx.upload_pod(&a_log).map_err(|e| e.to_string())?;
    let st_batch_dev = ctx.upload_pod(&state_init).map_err(|e| e.to_string())?;
    let st_step_dev = ctx.upload_pod(&state_init).map_err(|e| e.to_string())?;
    let y_batch_dev = ctx.alloc_zeroed(t_count * v_heads * head_dim * 2).map_err(|e| e.to_string())?;
    let y_step_dev = ctx.alloc_zeroed(t_count * v_heads * head_dim * 2).map_err(|e| e.to_string())?;
    let z_dev = ctx.upload_pod(&z_in).map_err(|e| e.to_string())?;
    let norm_dev = ctx.upload_pod(&norm_w).map_err(|e| e.to_string())?;
    let out_norm_dev = ctx.alloc_zeroed(t_count * v_heads * head_dim * 2).map_err(|e| e.to_string())?;
    let out_silu_dev = ctx.alloc_zeroed(t_count * v_heads * head_dim * 2).map_err(|e| e.to_string())?;

    let conv_p = MslQwen4GdnConvParams {
        t_count: t_count as u32,
        d_tot: d_tot as u32,
        write_in_place: 1,
        _pad0: 0,
    };
    let rec_p = MslQwen4GdnRecParams {
        t_count: t_count as u32,
        qk_heads: qk_heads as u32,
        v_heads: v_heads as u32,
        head_dim: head_dim as u32,
        write_in_place: 1,
        tiled_heads: 0,
    };
    let onorm_p = MslQwen4GdnOutNormParams {
        t_count: t_count as u32,
        v_heads: v_heads as u32,
        head_dim: head_dim as u32,
        eps,
    };

    let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
    {
        let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
        enc.set_pipeline(&kernels.gdn_conv4_silu);
        enc.set_buffer(0, &qkv_dev, 0);
        enc.set_buffer(1, &conv_w_dev, 0);
        enc.set_buffer(2, &conv_st_dev, 0);
        enc.set_bytes(3, &conv_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(d_tot.div_ceil(256)), MtlSize::grid_1d(256));

        enc.set_pipeline(&kernels.gdn_recurrent_fp32);
        enc.set_buffer(0, &qkv_dev, 0);
        enc.set_buffer(1, &a_dev, 0);
        enc.set_buffer(2, &b_dev, 0);
        enc.set_buffer(3, &dt_dev, 0);
        enc.set_buffer(4, &alog_dev, 0);
        enc.set_buffer(5, &st_batch_dev, 0);
        enc.set_buffer(6, &y_batch_dev, 0);
        enc.set_bytes(7, &rec_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(v_heads, head_dim), MtlSize::grid_1d(32));

        for t in 0..t_count {
            let step_p = MslQwen4GdnRecParams { t_count: 1, ..rec_p };
            enc.set_pipeline(&kernels.gdn_recurrent_fp32);
            enc.set_buffer(0, &qkv_dev, t * d_tot * 2);
            enc.set_buffer(1, &a_dev, t * v_heads * 2);
            enc.set_buffer(2, &b_dev, t * v_heads * 2);
            enc.set_buffer(3, &dt_dev, 0);
            enc.set_buffer(4, &alog_dev, 0);
            enc.set_buffer(5, &st_step_dev, 0);
            enc.set_buffer(6, &y_step_dev, t * v_heads * head_dim * 2);
            enc.set_bytes(7, &step_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(v_heads, head_dim), MtlSize::grid_1d(32));
        }

        enc.set_pipeline(&kernels.gdn_out_norm_sigmoid);
        enc.set_buffer(0, &y_batch_dev, 0);
        enc.set_buffer(1, &z_dev, 0);
        enc.set_buffer(2, &norm_dev, 0);
        enc.set_buffer(3, &out_norm_dev, 0);
        enc.set_bytes(4, &onorm_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count * v_heads), MtlSize::grid_1d(256));

        enc.set_pipeline(&kernels.gdn_out_norm_silu);
        enc.set_buffer(0, &y_batch_dev, 0);
        enc.set_buffer(1, &z_dev, 0);
        enc.set_buffer(2, &norm_dev, 0);
        enc.set_buffer(3, &out_silu_dev, 0);
        enc.set_bytes(4, &onorm_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count * v_heads), MtlSize::grid_1d(256));
        enc.end();
    }
    cmd.commit_and_wait().map_err(|e| e.to_string())?;

    // Independent CPU FP64 oracle for GDN.
    let mut qkv_ref = vec![0.0f64; t_count * d_tot];
    let mut conv_st_ref: Vec<f64> = conv_st_init.iter().map(|&b| bf16_bits_to_f32(b) as f64).collect();
    for d in 0..d_tot {
        let mut h0 = conv_st_ref[d];
        let mut h1 = conv_st_ref[d_tot + d];
        let mut h2 = conv_st_ref[2 * d_tot + d];
        for t in 0..t_count {
            let td = t * d_tot + d;
            let cur = bf16_bits_to_f32(qkv_init[td]) as f64;
            let c = (conv_w[d * 4] as f64) * h0
                + (conv_w[d * 4 + 1] as f64) * h1
                + (conv_w[d * 4 + 2] as f64) * h2
                + (conv_w[d * 4 + 3] as f64) * cur;
            qkv_ref[td] = bf16_roundtrip_f64(silu_f64(c));
            h0 = h1;
            h1 = h2;
            h2 = cur;
        }
        conv_st_ref[d] = bf16_roundtrip_f64(h0);
        conv_st_ref[d_tot + d] = bf16_roundtrip_f64(h1);
        conv_st_ref[2 * d_tot + d] = bf16_roundtrip_f64(h2);
    }

    let mut st_ref: Vec<f64> = state_init.iter().map(|&x| x as f64).collect();
    let mut y_ref = vec![0.0f64; t_count * v_heads * head_dim];
    let ratio = v_heads / qk_heads;
    let q_scale = 1.0 / (head_dim as f64).sqrt();
    for vh in 0..v_heads {
        let qkh = vh / ratio;
        let q_off = qkh * head_dim;
        let k_off = qk_heads * head_dim + qkh * head_dim;
        let v_base = 2 * qk_heads * head_dim + vh * head_dim;
        let dt_b = dt_bias[vh] as f64;
        let neg_exp_a = -(a_log[vh] as f64).clamp(-40.0, 40.0).exp();
        for t in 0..t_count {
            let a_v = (bf16_bits_to_f32(a_in[t * v_heads + vh]) as f64) + dt_b;
            let sp = if a_v > 20.0 { a_v } else { (1.0 + a_v.max(-80.0).exp()).ln() };
            let decay = (neg_exp_a * sp).max(-80.0).exp();
            let beta = sigmoid_f64(bf16_bits_to_f32(b_in[t * v_heads + vh]) as f64);

            let t_base = t * d_tot;
            let q_sq: f64 = (0..head_dim).map(|dk| qkv_ref[t_base + q_off + dk].powi(2)).sum();
            let k_sq: f64 = (0..head_dim).map(|dk| qkv_ref[t_base + k_off + dk].powi(2)).sum();
            let inv_q = 1.0 / (q_sq + 1e-6).sqrt() * q_scale;
            let inv_k = 1.0 / (k_sq + 1e-6).sqrt();
            for dv in 0..head_dim {
                let row = (vh * head_dim + dv) * head_dim;
                let mut sk = 0.0f64;
                for dk in 0..head_dim {
                    st_ref[row + dk] *= decay;
                    sk += st_ref[row + dk] * (qkv_ref[t_base + k_off + dk] * inv_k);
                }
                let delta = (qkv_ref[t_base + v_base + dv] - sk) * beta;
                let mut o = 0.0f64;
                for dk in 0..head_dim {
                    st_ref[row + dk] += qkv_ref[t_base + k_off + dk] * inv_k * delta;
                    o += st_ref[row + dk] * (qkv_ref[t_base + q_off + dk] * inv_q);
                }
                y_ref[(t * v_heads + vh) * head_dim + dv] = bf16_roundtrip_f64(o);
            }
        }
    }

    let mut out_norm_ref = vec![0.0f64; t_count * v_heads * head_dim];
    let mut out_silu_ref = vec![0.0f64; t_count * v_heads * head_dim];
    for t in 0..t_count {
        for vh in 0..v_heads {
            let base = (t * v_heads + vh) * head_dim;
            let sq: f64 = (0..head_dim).map(|d| y_ref[base + d].powi(2)).sum();
            let inv = 1.0 / (sq / (head_dim as f64) + eps as f64).sqrt();
            for d in 0..head_dim {
                let zv = bf16_bits_to_f32(z_in[base + d]) as f64;
                out_norm_ref[base + d] =
                    bf16_roundtrip_f64(y_ref[base + d] * inv * (norm_w[d] as f64) * sigmoid_f64(zv));
                out_silu_ref[base + d] =
                    bf16_roundtrip_f64(y_ref[base + d] * inv * (norm_w[d] as f64) * silu_f64(zv));
            }
        }
    }

    let mut qkv_got_b = vec![0u16; t_count * d_tot];
    let mut y_batch_b = vec![0u16; t_count * v_heads * head_dim];
    let mut y_step_b = vec![0u16; t_count * v_heads * head_dim];
    let mut onorm_b = vec![0u16; t_count * v_heads * head_dim];
    let mut osilu_b = vec![0u16; t_count * v_heads * head_dim];
    let mut st_batch_got = vec![0.0f32; v_heads * head_dim * head_dim];
    let mut st_step_got = vec![0.0f32; v_heads * head_dim * head_dim];
    qkv_dev.read_pod(0, &mut qkv_got_b).map_err(|e| e.to_string())?;
    y_batch_dev.read_pod(0, &mut y_batch_b).map_err(|e| e.to_string())?;
    y_step_dev.read_pod(0, &mut y_step_b).map_err(|e| e.to_string())?;
    out_norm_dev.read_pod(0, &mut onorm_b).map_err(|e| e.to_string())?;
    out_silu_dev.read_pod(0, &mut osilu_b).map_err(|e| e.to_string())?;
    st_batch_dev.read_pod(0, &mut st_batch_got).map_err(|e| e.to_string())?;
    st_step_dev.read_pod(0, &mut st_step_got).map_err(|e| e.to_string())?;

    let to_f32_vec = |b: Vec<u16>| b.into_iter().map(bf16_bits_to_f32).collect::<Vec<_>>();
    let exp_f32 = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect::<Vec<_>>();
    compare_vectors("qwen4_gdn_conv4_silu", &to_f32_vec(qkv_got_b), &exp_f32(qkv_ref), 0.9995, Some(0.03))?;
    let y_batch_f32 = to_f32_vec(y_batch_b);
    let y_step_f32 = to_f32_vec(y_step_b);
    let y_exp_f32 = exp_f32(y_ref);
    compare_vectors("qwen4_gdn_recurrent_fp32(batch)", &y_batch_f32, &y_exp_f32, 0.9995, Some(0.03))?;
    compare_vectors("qwen4_gdn_recurrent_fp32(step)", &y_step_f32, &y_batch_f32, 0.9999, Some(0.02))?;
    compare_vectors("qwen4_gdn_recurrent_fp32(state)", &st_batch_got, &exp_f32(st_ref), 0.9999, Some(0.01))?;
    compare_vectors("qwen4_gdn_recurrent_fp32(state_batch_vs_step)", &st_step_got, &st_batch_got, 0.99999, Some(1e-4))?;
    compare_vectors("qwen4_gdn_out_norm_sigmoid", &to_f32_vec(onorm_b), &exp_f32(out_norm_ref), 0.9995, Some(0.03))?;
    compare_vectors("qwen4_gdn_out_norm_silu", &to_f32_vec(osilu_b), &exp_f32(out_silu_ref), 0.9995, Some(0.03))?;
    Ok(())
}

fn check_qwen4_qsa_parity(
    ctx: &std::sync::Arc<MetalContext>,
    kernels: &Qwen4MetalKernels,
) -> Result<(), String> {
    // 1. Standalone deterministic tie-breaking test on qsa_indexer_top512 with num_blocks > budget_blocks.
    {
        let t_cnt = 1usize;
        let max_blocks = 20usize;
        let budget_blocks = 6usize;
        // Ties at 5.0 across indices {2, 7, 11, 15, 19} plus larger scores {12.0 @ 1, 9.0 @ 14, 7.0 @ 4}.
        let mut scores = vec![0.5f32; max_blocks];
        scores[1] = 12.0;
        scores[14] = 9.0;
        scores[4] = 7.0;
        for &idx in &[2usize, 7, 11, 15, 19] {
            scores[idx] = 5.0;
        }
        let sc_dev = ctx.upload_pod(&scores).map_err(|e| e.to_string())?;
        let sel_dev = ctx.alloc_zeroed(budget_blocks * 4).map_err(|e| e.to_string())?;
        let cnt_dev = ctx.alloc_zeroed(4).map_err(|e| e.to_string())?;
        let topk_p = MslQwen4QsaTopkParams {
            t_count: t_cnt as u32,
            start_pos: (max_blocks * 4 - 1) as u32,
            max_blocks: max_blocks as u32,
            budget_blocks: budget_blocks as u32,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.qsa_indexer_top512);
            enc.set_buffer(0, &sc_dev, 0);
            enc.set_buffer(1, &sel_dev, 0);
            enc.set_buffer(2, &cnt_dev, 0);
            enc.set_bytes(3, &topk_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(t_cnt), MtlSize::grid_1d(256));
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut sel = vec![0u32; budget_blocks];
        let mut cnt = vec![0u32; 1];
        sel_dev.read_pod(0, &mut sel).map_err(|e| e.to_string())?;
        cnt_dev.read_pod(0, &mut cnt).map_err(|e| e.to_string())?;
        sel.sort_unstable();
        if cnt[0] != budget_blocks as u32 || sel != vec![1, 2, 4, 7, 11, 14] {
            return Err(format!(
                "qsa_indexer_top512 tie-break mismatch: cnt={} sel={:?} expected=[1, 2, 4, 7, 11, 14]",
                cnt[0], sel
            ));
        }
    }

    // 2. End-to-end QSA pipeline (prefill 16 tokens dense -> sparse decode/prefill over 6 tokens with budget=4 blocks).
    let n_q = 4usize;
    let n_kv = 2usize;
    let n_idx = 2usize;
    let head_dim = 64usize;
    let idx_head_dim = 64usize;
    let rotary_dim = 32usize;
    let budget_blocks = 4usize;
    let total_t = 22usize;
    let split1 = 16usize;
    let split2 = total_t - split1;
    let max_blocks = total_t / 4;
    let num_splits = 4usize;
    let eps = 1e-6f32;
    let attn_scale = 1.0f32 / (head_dim as f32).sqrt();

    let q_gate_all = make_bf16_vec(total_t * n_q * head_dim * 2, 840, 0.25);
    let k_all = make_bf16_vec(total_t * n_kv * head_dim, 841, 0.25);
    let v_all = make_bf16_vec(total_t * n_kv * head_dim, 842, 0.25);
    let iqk_all = make_bf16_vec(total_t * (n_idx + 1) * idx_head_dim, 843, 0.25);
    let q_norm = make_f32_vec(head_dim, 844, 0.2, 0.9);
    let k_norm = make_f32_vec(head_dim, 845, 0.2, 0.9);
    let iq_norm = make_f32_vec(idx_head_dim, 846, 0.2, 0.9);
    let k_ln_p1 = make_f32_vec(idx_head_dim, 847, 0.2, 0.9);
    let inv_freq: Vec<f32> = (0..(rotary_dim / 2))
        .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / rotary_dim as f32))
        .collect();

    let q_norm_dev = ctx.upload_pod(&q_norm).map_err(|e| e.to_string())?;
    let k_norm_dev = ctx.upload_pod(&k_norm).map_err(|e| e.to_string())?;
    let iq_norm_dev = ctx.upload_pod(&iq_norm).map_err(|e| e.to_string())?;
    let k_ln_dev = ctx.upload_pod(&k_ln_p1).map_err(|e| e.to_string())?;
    let inv_freq_dev = ctx.upload_pod(&inv_freq).map_err(|e| e.to_string())?;

    let qg_dev = ctx.upload_pod(&q_gate_all).map_err(|e| e.to_string())?;
    let k_dev = ctx.upload_pod(&k_all).map_err(|e| e.to_string())?;
    let v_dev = ctx.upload_pod(&v_all).map_err(|e| e.to_string())?;
    let iqk_dev = ctx.upload_pod(&iqk_all).map_err(|e| e.to_string())?;

    for &kv_is_int8 in &[0u32, 1u32] {
        let kv_elem_bytes = if kv_is_int8 != 0 { 1usize } else { 2usize };
        let kv_k_dev = ctx.alloc_zeroed(total_t * n_kv * head_dim * kv_elem_bytes).map_err(|e| e.to_string())?;
        let kv_v_dev = ctx.alloc_zeroed(total_t * n_kv * head_dim * kv_elem_bytes).map_err(|e| e.to_string())?;
        let kv_sk_dev = ctx.alloc_zeroed(total_t * n_kv * 4).map_err(|e| e.to_string())?;
        let kv_sv_dev = ctx.alloc_zeroed(total_t * n_kv * 4).map_err(|e| e.to_string())?;
        let raw_ik_dev = ctx.alloc_zeroed(total_t * idx_head_dim * 2).map_err(|e| e.to_string())?;
        let pooled_k_dev = ctx.alloc_zeroed(max_blocks.max(1) * idx_head_dim * 2).map_err(|e| e.to_string())?;

        // Scratch buffers sized for split1 (max chunk).
        let out_q_dev = ctx.alloc_zeroed(split1 * n_q * head_dim * 2).map_err(|e| e.to_string())?;
        let out_gate_dev = ctx.alloc_zeroed(split1 * n_q * head_dim * 2).map_err(|e| e.to_string())?;
        let out_iq_dev = ctx.alloc_zeroed(split1 * n_idx * idx_head_dim * 2).map_err(|e| e.to_string())?;
        let scores_dev = ctx.alloc_zeroed(split1 * max_blocks.max(1) * 4).map_err(|e| e.to_string())?;
        let sel_dev = ctx.alloc_zeroed(split1 * budget_blocks * 4).map_err(|e| e.to_string())?;
        let sel_cnt_dev = ctx.alloc_zeroed(split1 * 4).map_err(|e| e.to_string())?;
        let part_o_dev = ctx.alloc_zeroed(split1 * n_q * num_splits * head_dim * 4).map_err(|e| e.to_string())?;
        let part_m_dev = ctx.alloc_zeroed(split1 * n_q * num_splits * 4).map_err(|e| e.to_string())?;
        let part_l_dev = ctx.alloc_zeroed(split1 * n_q * num_splits * 4).map_err(|e| e.to_string())?;
        let out_y2_dev = ctx.alloc_zeroed(split2 * n_q * head_dim * 2).map_err(|e| e.to_string())?;

        let encode_chunk = |enc: &mut danlu_quant::MetalComputeEncoder, start_pos: usize, t_cnt: usize, y_dst: &danlu_quant::MetalBuffer| {
            let prep_p = MslQwen4QsaPrepParams {
                t_count: t_cnt as u32,
                start_pos: start_pos as u32,
                n_q: n_q as u32,
                n_kv: n_kv as u32,
                n_idx: n_idx as u32,
                head_dim: head_dim as u32,
                idx_head_dim: idx_head_dim as u32,
                rotary_dim: rotary_dim as u32,
                kv_is_int8,
                eps,
            };
            enc.set_pipeline(&kernels.qsa_qk_norm_rope_kv_append);
            enc.set_buffer(0, &qg_dev, start_pos * n_q * head_dim * 2 * 2);
            enc.set_buffer(1, &k_dev, start_pos * n_kv * head_dim * 2);
            enc.set_buffer(2, &v_dev, start_pos * n_kv * head_dim * 2);
            enc.set_buffer(3, &iqk_dev, start_pos * (n_idx + 1) * idx_head_dim * 2);
            enc.set_buffer(4, &q_norm_dev, 0);
            enc.set_buffer(5, &k_norm_dev, 0);
            enc.set_buffer(6, &iq_norm_dev, 0);
            enc.set_buffer(7, &inv_freq_dev, 0);
            enc.set_buffer(8, &out_q_dev, 0);
            enc.set_buffer(9, &out_gate_dev, 0);
            enc.set_buffer(10, &kv_k_dev, 0);
            enc.set_buffer(11, &kv_v_dev, 0);
            enc.set_buffer(12, &kv_sk_dev, 0);
            enc.set_buffer(13, &kv_sv_dev, 0);
            enc.set_buffer(14, &out_iq_dev, 0);
            enc.set_buffer(15, &raw_ik_dev, 0);
            enc.set_bytes(16, &prep_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_q + 2 * n_kv + n_idx + 1, t_cnt), MtlSize::grid_1d(256));

            let end_blocks = (start_pos + t_cnt) >> 2;
            let idx_p = MslQwen4QsaIdxParams {
                t_count: t_cnt as u32,
                start_pos: start_pos as u32,
                n_idx: n_idx as u32,
                idx_head_dim: idx_head_dim as u32,
                rotary_dim: rotary_dim as u32,
                max_blocks: max_blocks as u32,
                budget_blocks: budget_blocks as u32,
                eps,
            };
            enc.set_pipeline(&kernels.qsa_indexer_update_and_score);
            enc.set_buffer(0, &raw_ik_dev, 0);
            enc.set_buffer(1, &k_ln_dev, 0);
            enc.set_buffer(2, &inv_freq_dev, 0);
            enc.set_buffer(3, &pooled_k_dev, 0);
            enc.set_buffer(4, &out_iq_dev, 0);
            enc.set_buffer(5, &scores_dev, 0);
            enc.set_bytes(6, &idx_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(end_blocks.div_ceil(4).max(1), t_cnt), MtlSize::grid_1d(128));

            let top_p = MslQwen4QsaTopkParams {
                t_count: t_cnt as u32,
                start_pos: start_pos as u32,
                max_blocks: max_blocks as u32,
                budget_blocks: budget_blocks as u32,
            };
            enc.set_pipeline(&kernels.qsa_indexer_top512);
            enc.set_buffer(0, &scores_dev, 0);
            enc.set_buffer(1, &sel_dev, 0);
            enc.set_buffer(2, &sel_cnt_dev, 0);
            enc.set_bytes(3, &top_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(t_cnt), MtlSize::grid_1d(256));

            let attn_p = MslQwen4QsaAttnParams {
                t_count: t_cnt as u32,
                start_pos: start_pos as u32,
                n_q: n_q as u32,
                n_kv: n_kv as u32,
                head_dim: head_dim as u32,
                num_splits: num_splits as u32,
                kv_is_int8,
                budget_blocks: budget_blocks as u32,
                attn_scale,
                _pad0: 0,
            };
            enc.set_pipeline(&kernels.qsa_attention_splitk);
            enc.set_buffer(0, &out_q_dev, 0);
            enc.set_buffer(1, &kv_k_dev, 0);
            enc.set_buffer(2, &kv_v_dev, 0);
            enc.set_buffer(3, &kv_sk_dev, 0);
            enc.set_buffer(4, &kv_sv_dev, 0);
            enc.set_buffer(5, &sel_dev, 0);
            enc.set_buffer(6, &sel_cnt_dev, 0);
            enc.set_buffer(7, &part_o_dev, 0);
            enc.set_buffer(8, &part_m_dev, 0);
            enc.set_buffer(9, &part_l_dev, 0);
            enc.set_bytes(10, &attn_p);
            enc.dispatch_threadgroups(MtlSize::new(num_splits, n_q, t_cnt), MtlSize::grid_1d(256));

            let merge_p = MslQwen4QsaMergeParams {
                t_count: t_cnt as u32,
                n_q: n_q as u32,
                head_dim: head_dim as u32,
                num_splits: num_splits as u32,
            };
            enc.set_pipeline(&kernels.qsa_attention_merge_sigmoid);
            enc.set_buffer(0, &part_o_dev, 0);
            enc.set_buffer(1, &part_m_dev, 0);
            enc.set_buffer(2, &part_l_dev, 0);
            enc.set_buffer(3, &out_gate_dev, 0);
            enc.set_buffer(4, y_dst, 0);
            enc.set_bytes(5, &merge_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_q, t_cnt), MtlSize::grid_1d(256));
        };

        let out_y1_dev = ctx.alloc_zeroed(split1 * n_q * head_dim * 2).map_err(|e| e.to_string())?;
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            encode_chunk(&mut enc, 0, split1, &out_y1_dev);
            encode_chunk(&mut enc, split1, split2, &out_y2_dev);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;

        // Independent CPU FP64 oracle for split2 (covers both dense prefix blocks and sparse top-K selection).
        let norm_rope = |vals: &[f64], w: &[f32], dim: usize, pos: usize| -> Vec<f64> {
            let sq: f64 = vals.iter().map(|v| v * v).sum();
            let inv = 1.0 / (sq / (dim as f64) + eps as f64).sqrt();
            let mut out: Vec<f64> = (0..dim).map(|d| vals[d] * inv * (w[d] as f64)).collect();
            let half = rotary_dim / 2;
            for i in 0..half {
                let ang = (pos as f64) * (inv_freq[i] as f64);
                let (sn, cs) = ang.sin_cos();
                let x0 = out[i];
                let x1 = out[i + half];
                out[i] = x0 * cs - x1 * sn;
                out[i + half] = x1 * cs + x0 * sn;
            }
            out
        };

        let mut k_cache_f64 = vec![vec![0.0f64; head_dim]; total_t * n_kv];
        let mut v_cache_f64 = vec![vec![0.0f64; head_dim]; total_t * n_kv];
        for pos in 0..total_t {
            for kh in 0..n_kv {
                let base = (pos * n_kv + kh) * head_dim;
                let kf: Vec<f64> = (0..head_dim).map(|d| bf16_bits_to_f32(k_all[base + d]) as f64).collect();
                let vf: Vec<f64> = (0..head_dim).map(|d| bf16_bits_to_f32(v_all[base + d]) as f64).collect();
                k_cache_f64[pos * n_kv + kh] = norm_rope(&kf, &k_norm, head_dim, pos);
                v_cache_f64[pos * n_kv + kh] = vf;
            }
        }
        let mut pooled_k_f64 = vec![vec![0.0f64; idx_head_dim]; max_blocks];
        for (b, pooled_k) in pooled_k_f64.iter_mut().enumerate() {
            let mut mean4 = vec![0.0f64; idx_head_dim];
            for sub in 0..4 {
                let pos = b * 4 + sub;
                let base = pos * (n_idx + 1) * idx_head_dim + n_idx * idx_head_dim;
                for d in 0..idx_head_dim {
                    mean4[d] += (bf16_bits_to_f32(iqk_all[base + d]) as f64) * 0.25;
                }
            }
            *pooled_k = norm_rope(&mean4, &k_ln_p1, idx_head_dim, b * 4);
        }

        let mut y2_ref = vec![0.0f64; split2 * n_q * head_dim];
        let q_per_kv = n_q / n_kv;
        for t in 0..split2 {
            let pos = split1 + t;
            let seq_len = pos + 1;
            let num_blocks = seq_len >> 2;
            let tail_start = num_blocks << 2;
            let selected_blocks: Vec<usize> = if num_blocks <= budget_blocks {
                (0..num_blocks).collect()
            } else {
                let mut iq_heads = Vec::with_capacity(n_idx);
                for ih in 0..n_idx {
                    let base = pos * (n_idx + 1) * idx_head_dim + ih * idx_head_dim;
                    let iv: Vec<f64> = (0..idx_head_dim).map(|d| bf16_bits_to_f32(iqk_all[base + d]) as f64).collect();
                    iq_heads.push(norm_rope(&iv, &iq_norm, idx_head_dim, pos));
                }
                let mut blk_scores: Vec<(f32, usize)> = (0..num_blocks)
                    .map(|b| {
                        let mut sc = 0.0f64;
                        for iq in &iq_heads {
                            let dot: f64 = (0..idx_head_dim).map(|d| iq[d] * pooled_k_f64[b][d]).sum();
                            sc += dot.max(0.0);
                        }
                        let s = (sc * 0.088388348f64) as f32;
                        (if s <= 0.0 { 0.0 } else { s }, b)
                    })
                    .collect();
                blk_scores.sort_by(|a, b| {
                    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                });
                blk_scores.into_iter().take(budget_blocks).map(|(_, b)| b).collect()
            };

            let mut vis_positions = Vec::new();
            for b in selected_blocks {
                for sub in 0..4 {
                    vis_positions.push(b * 4 + sub);
                }
            }
            for vp in tail_start..seq_len {
                vis_positions.push(vp);
            }

            for qh in 0..n_q {
                let kvh = qh / q_per_kv;
                let base_in = (pos * n_q + qh) * head_dim * 2;
                let qf: Vec<f64> = (0..head_dim).map(|d| bf16_bits_to_f32(q_gate_all[base_in + d]) as f64).collect();
                let qr = norm_rope(&qf, &q_norm, head_dim, pos);
                let mut logits = Vec::with_capacity(vis_positions.len());
                let mut max_l = f64::NEG_INFINITY;
                for &vp in &vis_positions {
                    let dot: f64 = (0..head_dim).map(|d| qr[d] * k_cache_f64[vp * n_kv + kvh][d]).sum();
                    let s = dot * (attn_scale as f64);
                    max_l = max_l.max(s);
                    logits.push(s);
                }
                let exps: Vec<f64> = logits.iter().map(|&s| (s - max_l).exp()).collect();
                let sum_e: f64 = exps.iter().sum();
                let out_base = (t * n_q + qh) * head_dim;
                for d in 0..head_dim {
                    let mut o = 0.0f64;
                    for (vi, &vp) in vis_positions.iter().enumerate() {
                        o += (exps[vi] / sum_e) * v_cache_f64[vp * n_kv + kvh][d];
                    }
                    let gv = bf16_bits_to_f32(q_gate_all[base_in + head_dim + d]) as f64;
                    y2_ref[out_base + d] = o * sigmoid_f64(gv);
                }
            }
        }

        let mut y2_got_b = vec![0u16; split2 * n_q * head_dim];
        out_y2_dev.read_pod(0, &mut y2_got_b).map_err(|e| e.to_string())?;
        let y2_got: Vec<f32> = y2_got_b.into_iter().map(bf16_bits_to_f32).collect();
        let y2_exp: Vec<f32> = y2_ref.into_iter().map(|x| x as f32).collect();
        let min_cos = if kv_is_int8 != 0 { 0.995 } else { 0.9995 };
        let max_abs = if kv_is_int8 != 0 { Some(0.05) } else { Some(0.03) };
        compare_vectors(&format!("qwen4_qsa_end_to_end(kv_is_int8={kv_is_int8})"), &y2_got, &y2_exp, min_cos, max_abs)?;
    }

    Ok(())
}

fn cell_qwen4_parity() -> Result<(), String> {
    let ctx = MetalContext::open(0).map_err(|e| e.to_string())?;
    let kernels = Qwen4MetalKernels::compile_and_load(&ctx).map_err(|e| e.to_string())?;
    check_qwen4_hyperconn_parity(&ctx, &kernels)?;
    check_qwen4_ple_parity(&ctx, &kernels)?;
    check_qwen4_gdn_parity(&ctx, &kernels)?;
    check_qwen4_qsa_parity(&ctx, &kernels)?;
    Ok(())
}

#[inline]
fn f16_bits_to_f32_ref(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = (bits & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * (1.0f32 / ((1u32 << 24) as f32));
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | (((exp as u32) + 112) << 23) | (mant << 13))
}

#[inline]
fn cpu_exl3_codebook_value(state_u16: u16, cb_id: u32) -> f32 {
    let m = state_u16 as u32;
    if cb_id == 2 {
        let x = m.wrapping_mul(0x83DC_D12D);
        let bsum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24);
        let s = f16_bits_to_f32_ref((0x6400u32 + bsum) as u16);
        let ki = f16_bits_to_f32_ref(0x1eee);
        let kb = f16_bits_to_f32_ref(0xc931);
        return s.mul_add(ki, kb);
    }
    let (mul_c, add_c) = if cb_id == 1 {
        (0xCBAC_1FEDu32, 0u32)
    } else {
        (89_226_354u32, 64_248_484u32)
    };
    let x = (m.wrapping_mul(mul_c).wrapping_add(add_c) & 0x8fff_8fff) ^ 0x3b60_3b60;
    f16_bits_to_f32_ref((x & 0xFFFF) as u16) + f16_bits_to_f32_ref((x >> 16) as u16)
}

fn cpu_dequant_exl3_matrix(
    trellis: &[u8],
    suh_f16: &[u16],
    svh_f16: &[u16],
    rows: usize,
    cols: usize,
    k_bits: u32,
    cb_id: u32,
) -> Vec<f32> {
    let n_tiles = rows / 16;
    let k_tiles = cols / 16;
    let tile_words = (8 * k_bits) as usize;
    let total_bits = 256 * k_bits;
    let mut w = vec![0.0f32; rows * cols];

    for tk in 0..k_tiles {
        for tn in 0..n_tiles {
            let tile_idx = tk * n_tiles + tn;
            let byte_off = tile_idx * tile_words * 4;
            let words: Vec<u32> = (0..tile_words)
                .map(|i| {
                    let b = &trellis[byte_off + i * 4..byte_off + i * 4 + 4];
                    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
                })
                .collect();
            for lane in 0..32u32 {
                let c_base = total_bits - (lane + 1) * (tile_words as u32);
                let mut vals = [0.0f32; 8];
                for p in 0..8u32 {
                    let c = c_base + k_bits * p;
                    let rev_w = (c >> 5) as usize;
                    let b_off = c & 31;
                    let w_lo_idx = tile_words - 1 - rev_w;
                    let w_hi_idx = if w_lo_idx == 0 {
                        tile_words - 1
                    } else {
                        w_lo_idx - 1
                    };
                    let word = if b_off == 0 {
                        words[w_lo_idx]
                    } else {
                        (words[w_lo_idx] >> b_off) | (words[w_hi_idx] << (32 - b_off))
                    };
                    vals[(7 - p) as usize] = cpu_exl3_codebook_value((word & 0xFFFF) as u16, cb_id);
                }
                let g = (lane >> 2) as usize;
                let t4 = (lane & 3) as usize;
                let n0 = tn * 16 + g;
                let n1 = n0 + 8;
                let k0 = tk * 16 + t4 * 2;
                let k1 = k0 + 8;
                w[n0 * cols + k0] = vals[0];
                w[n0 * cols + k0 + 1] = vals[1];
                w[n0 * cols + k1] = vals[2];
                w[n0 * cols + k1 + 1] = vals[3];
                w[n1 * cols + k0] = vals[4];
                w[n1 * cols + k0 + 1] = vals[5];
                w[n1 * cols + k1] = vals[6];
                w[n1 * cols + k1 + 1] = vals[7];
            }
        }
    }

    // Apply rowwise WHT-128 + suh.
    let mut blk = [0.0f32; 128];
    for r in 0..rows {
        for cb in 0..(cols / 128) {
            let c_base = cb * 128;
            blk.copy_from_slice(&w[r * cols + c_base..r * cols + c_base + 128]);
            had_128_inplace(&mut blk);
            for i in 0..128 {
                w[r * cols + c_base + i] = blk[i] * f16_bits_to_f32_ref(suh_f16[c_base + i]);
            }
        }
    }

    // Apply colwise WHT-128 + svh.
    for rb in 0..(rows / 128) {
        let r_base = rb * 128;
        for c in 0..cols {
            for i in 0..128 {
                blk[i] = w[(r_base + i) * cols + c];
            }
            had_128_inplace(&mut blk);
            for i in 0..128 {
                w[(r_base + i) * cols + c] = blk[i] * f16_bits_to_f32_ref(svh_f16[r_base + i]);
            }
        }
    }
    w
}

fn make_exl3_fixture(
    rows: usize,
    cols: usize,
    k_bits: u32,
    seed: u64,
) -> (Vec<u8>, Vec<u16>, Vec<u16>) {
    let mut st = seed ^ 0x4558_4C33_9E37_79B9;
    let mut next_u8 = || -> u8 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (st >> 56) as u8
    };
    let trellis_bytes = (rows * cols * k_bits as usize) / 8;
    let trellis: Vec<u8> = (0..trellis_bytes).map(|_| next_u8()).collect();
    let suh: Vec<u16> = (0..cols)
        .map(|_| if next_u8() & 1 == 0 { 0x3800u16 } else { 0xB800u16 })
        .collect();
    let svh: Vec<u16> = (0..rows)
        .map(|_| if next_u8() & 1 == 0 { 0x3C00u16 } else { 0xBC00u16 })
        .collect();
    (trellis, suh, svh)
}

fn cell_exl3_parity() -> Result<(), String> {
    let ctx = MetalContext::open(0).map_err(|e| e.to_string())?;
    let kernels = MetalKernels::compile_and_load(&ctx).map_err(|e| e.to_string())?;
    let dummy = ctx.alloc_zeroed(16).map_err(|e| e.to_string())?;

    // Subchecks A & B: Dequant+WHT128 and barrier-free v12 GEMV across ALL k_bits 2..=8 and codebooks 0..=2.
    {
        let rows = 128usize;
        let cols = 512usize;
        let x_bf16 = make_bf16_vec(cols, 8101, 0.35);
        let x_f32: Vec<f32> = x_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let x_dev = ctx.upload_pod(&x_bf16).map_err(|e| e.to_string())?;
        let x_rot_dev = ctx.alloc_zeroed(cols * 4).map_err(|e| e.to_string())?;
        let dst_w_dev = ctx.alloc_zeroed(rows * cols * 2).map_err(|e| e.to_string())?;
        let part_dev = ctx.alloc_zeroed(4 * rows * 4).map_err(|e| e.to_string())?;
        let y_bf16_dev = ctx.alloc_zeroed(rows * 2).map_err(|e| e.to_string())?;
        let y_f32_dev = ctx.alloc_zeroed(rows * 4).map_err(|e| e.to_string())?;

        for k_bits in 2u32..=8 {
            for cb_id in [0u32, 1u32, 2u32] {
                let seed = (k_bits as u64) * 131 + (cb_id as u64) * 37 + 7001;
                let (trellis, suh, svh) = make_exl3_fixture(rows, cols, k_bits, seed);
                let w_cpu = cpu_dequant_exl3_matrix(&trellis, &suh, &svh, rows, cols, k_bits, cb_id);
                let y_ref = cpu_linear_ref(&x_f32, &w_cpu, 1, rows, cols);

                let tr_dev = ctx.upload_bytes(&trellis).map_err(|e| e.to_string())?;
                let suh_dev = ctx.upload_pod(&suh).map_err(|e| e.to_string())?;
                let svh_dev = ctx.upload_pod(&svh).map_err(|e| e.to_string())?;

                for k_splits in [1u32, 4u32] {
                    let p_bf16 = MslExl3LinearParams {
                        t_count: 1,
                        rows: rows as u32,
                        cols: cols as u32,
                        k_bits,
                        cb_id,
                        epilogue: 0,
                        k_splits,
                        _pad0: 0,
                    };
                    let p_f32 = MslExl3LinearParams {
                        epilogue: 1,
                        ..p_bf16
                    };

                    let tot_tiles = (rows / 16) * (cols / 16);
                    let suh_items = rows * (cols / 128);
                    let svh_items = (rows / 128) * cols;

                    let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
                    {
                        let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                        if k_splits == 1 {
                            enc.set_pipeline(&kernels.exl3().dequant_exl3_tiles_bf16);
                            enc.set_buffer(0, &tr_dev, 0);
                            enc.set_buffer(1, &dst_w_dev, 0);
                            enc.set_bytes(2, &p_bf16);
                            enc.dispatch_threadgroups(MtlSize::grid_1d(tot_tiles.div_ceil(4)), MtlSize::grid_1d(128));

                            enc.set_pipeline(&kernels.exl3().exl3_wht128_rows_suh_bf16);
                            enc.set_buffer(0, &dst_w_dev, 0);
                            enc.set_buffer(1, &suh_dev, 0);
                            enc.set_bytes(2, &p_bf16);
                            enc.dispatch_threadgroups(MtlSize::grid_1d(suh_items.div_ceil(4)), MtlSize::grid_1d(128));

                            enc.set_pipeline(&kernels.exl3().exl3_wht128_cols_svh_bf16);
                            enc.set_buffer(0, &dst_w_dev, 0);
                            enc.set_buffer(1, &svh_dev, 0);
                            enc.set_bytes(2, &p_bf16);
                            enc.dispatch_threadgroups(MtlSize::grid_1d(svh_items.div_ceil(4)), MtlSize::grid_1d(128));
                        }

                        enc.set_pipeline(&kernels.exl3().exl3_prep_wht128_bf16);
                        enc.set_buffer(0, &x_dev, 0);
                        enc.set_buffer(1, &suh_dev, 0);
                        enc.set_buffer(2, &x_rot_dev, 0);
                        enc.set_bytes(3, &p_bf16);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d((cols / 128).div_ceil(4), 1),
                            MtlSize::grid_1d(128),
                        );

                        enc.set_pipeline(kernels.exl3_v12_pipeline(k_bits, cb_id));
                        enc.set_buffer(0, &x_rot_dev, 0);
                        enc.set_buffer(1, &tr_dev, 0);
                        enc.set_buffer(2, &part_dev, 0);
                        enc.set_bytes(3, &p_bf16);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d(rows / 16, k_splits as usize),
                            MtlSize::grid_1d(128),
                        );

                        enc.set_pipeline(&kernels.exl3().exl3_finish_wht128_svh);
                        enc.set_buffer(0, &part_dev, 0);
                        enc.set_buffer(1, &svh_dev, 0);
                        enc.set_buffer(2, &y_bf16_dev, 0);
                        enc.set_buffer(3, &dummy, 0);
                        enc.set_bytes(4, &p_bf16);
                        enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));

                        enc.set_pipeline(&kernels.exl3().exl3_finish_wht128_svh);
                        enc.set_buffer(0, &part_dev, 0);
                        enc.set_buffer(1, &svh_dev, 0);
                        enc.set_buffer(2, &dummy, 0);
                        enc.set_buffer(3, &y_f32_dev, 0);
                        enc.set_bytes(4, &p_f32);
                        enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));

                        enc.end();
                    }
                    cmd.commit_and_wait().map_err(|e| e.to_string())?;

                    if k_splits == 1 {
                        let mut w_gpu_u16 = vec![0u16; rows * cols];
                        dst_w_dev.read_pod(0, &mut w_gpu_u16).map_err(|e| e.to_string())?;
                        let w_gpu: Vec<f32> = w_gpu_u16.into_iter().map(bf16_bits_to_f32).collect();
                        compare_vectors(
                            &format!("exl3_dequant_wht128(k={k_bits},cb={cb_id})"),
                            &w_gpu,
                            &w_cpu,
                            0.9995,
                            Some(0.03),
                        )?;
                    }

                    let mut y_bf16_u16 = vec![0u16; rows];
                    y_bf16_dev.read_pod(0, &mut y_bf16_u16).map_err(|e| e.to_string())?;
                    let y_bf16_got: Vec<f32> = y_bf16_u16.into_iter().map(bf16_bits_to_f32).collect();
                    let mut y_f32_got = vec![0.0f32; rows];
                    y_f32_dev.read_pod(0, &mut y_f32_got).map_err(|e| e.to_string())?;

                    compare_vectors(
                        &format!("exl3_v12_gemv_bf16(k={k_bits},cb={cb_id},ks={k_splits})"),
                        &y_bf16_got,
                        &y_ref,
                        0.999,
                        Some(0.05),
                    )?;
                    compare_vectors(
                        &format!("exl3_v12_gemv_f32(k={k_bits},cb={cb_id},ks={k_splits})"),
                        &y_f32_got,
                        &y_ref,
                        0.9995,
                        Some(0.04),
                    )?;
                }
            }
        }
    }

    // Subcheck C: Multi-token exl3_gemm_mt8 vs CPU reference across partial/full tiles & codebooks.
    {
        let rows = 128usize;
        let cols = 512usize;
        for &(k_bits, cb_id) in &[(4u32, 2u32), (5u32, 1u32), (6u32, 0u32), (7u32, 2u32)] {
            let (trellis, suh, svh) = make_exl3_fixture(rows, cols, k_bits, 8200 + k_bits as u64);
            let w_cpu = cpu_dequant_exl3_matrix(&trellis, &suh, &svh, rows, cols, k_bits, cb_id);
            let tr_dev = ctx.upload_bytes(&trellis).map_err(|e| e.to_string())?;
            let suh_dev = ctx.upload_pod(&suh).map_err(|e| e.to_string())?;
            let svh_dev = ctx.upload_pod(&svh).map_err(|e| e.to_string())?;

            for t_count in [3usize, 8usize, 13usize, 16usize, 32usize, 47usize] {
                let x_bf16 = make_bf16_vec(t_count * cols, 8250 + t_count as u64, 0.25);
                let x_f32: Vec<f32> = x_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
                let y_ref = cpu_linear_ref(&x_f32, &w_cpu, t_count, rows, cols);

                let x_dev = ctx.upload_pod(&x_bf16).map_err(|e| e.to_string())?;
                let x_rot_dev = ctx.alloc_zeroed(t_count * cols * 4).map_err(|e| e.to_string())?;
                let y_raw_dev = ctx.alloc_zeroed(t_count * rows * 4).map_err(|e| e.to_string())?;
                let out_bf16_dev = ctx.alloc_zeroed(t_count * rows * 2).map_err(|e| e.to_string())?;
                let out_f32_dev = ctx.alloc_zeroed(t_count * rows * 4).map_err(|e| e.to_string())?;

                let p_bf16 = MslExl3LinearParams {
                    t_count: t_count as u32,
                    rows: rows as u32,
                    cols: cols as u32,
                    k_bits,
                    cb_id,
                    epilogue: 0,
                    k_splits: 1,
                    _pad0: 0,
                };
                let p_f32 = MslExl3LinearParams {
                    epilogue: 1,
                    ..p_bf16
                };

                let y_raw_mma_dev = ctx.alloc_zeroed(t_count * rows * 4).map_err(|e| e.to_string())?;
                let out_mma_bf16_dev = ctx.alloc_zeroed(t_count * rows * 2).map_err(|e| e.to_string())?;
                let out_mma_f32_dev = ctx.alloc_zeroed(t_count * rows * 4).map_err(|e| e.to_string())?;

                let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
                {
                    let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                    enc.set_pipeline(&kernels.exl3().exl3_prep_wht128_bf16);
                    enc.set_buffer(0, &x_dev, 0);
                    enc.set_buffer(1, &suh_dev, 0);
                    enc.set_buffer(2, &x_rot_dev, 0);
                    enc.set_bytes(3, &p_bf16);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d((cols / 128).div_ceil(4), t_count),
                        MtlSize::grid_1d(128),
                    );

                    enc.set_pipeline(&kernels.exl3().exl3_gemm_mt8);
                    enc.set_buffer(0, &x_rot_dev, 0);
                    enc.set_buffer(1, &tr_dev, 0);
                    enc.set_buffer(2, &y_raw_dev, 0);
                    enc.set_bytes(3, &p_bf16);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d(rows / 16, t_count.div_ceil(8)),
                        MtlSize::grid_1d(128),
                    );

                    if t_count >= 16 {
                        enc.set_pipeline(&kernels.exl3().exl3_mma_gemm_mt32);
                        enc.set_buffer(0, &x_rot_dev, 0);
                        enc.set_buffer(1, &tr_dev, 0);
                        enc.set_buffer(2, &y_raw_mma_dev, 0);
                        enc.set_bytes(3, &p_bf16);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d(rows / 16, t_count.div_ceil(32)),
                            MtlSize::grid_1d(128),
                        );
                    } else {
                        enc.set_pipeline(&kernels.exl3().exl3_mma_gemm_8x8);
                        enc.set_buffer(0, &x_rot_dev, 0);
                        enc.set_buffer(1, &tr_dev, 0);
                        enc.set_buffer(2, &y_raw_mma_dev, 0);
                        enc.set_bytes(3, &p_bf16);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d(rows / 16, t_count.div_ceil(8)),
                            MtlSize::grid_1d(128),
                        );
                    }

                    enc.set_pipeline(&kernels.exl3().exl3_finish_wht128_svh);
                    enc.set_buffer(0, &y_raw_dev, 0);
                    enc.set_buffer(1, &svh_dev, 0);
                    enc.set_buffer(2, &out_bf16_dev, 0);
                    enc.set_buffer(3, &dummy, 0);
                    enc.set_bytes(4, &p_bf16);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, t_count), MtlSize::grid_1d(32));

                    enc.set_pipeline(&kernels.exl3().exl3_finish_wht128_svh);
                    enc.set_buffer(0, &y_raw_dev, 0);
                    enc.set_buffer(1, &svh_dev, 0);
                    enc.set_buffer(2, &dummy, 0);
                    enc.set_buffer(3, &out_f32_dev, 0);
                    enc.set_bytes(4, &p_f32);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, t_count), MtlSize::grid_1d(32));

                    enc.set_pipeline(&kernels.exl3().exl3_finish_wht128_svh);
                    enc.set_buffer(0, &y_raw_mma_dev, 0);
                    enc.set_buffer(1, &svh_dev, 0);
                    enc.set_buffer(2, &out_mma_bf16_dev, 0);
                    enc.set_buffer(3, &dummy, 0);
                    enc.set_bytes(4, &p_bf16);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, t_count), MtlSize::grid_1d(32));

                    enc.set_pipeline(&kernels.exl3().exl3_finish_wht128_svh);
                    enc.set_buffer(0, &y_raw_mma_dev, 0);
                    enc.set_buffer(1, &svh_dev, 0);
                    enc.set_buffer(2, &dummy, 0);
                    enc.set_buffer(3, &out_mma_f32_dev, 0);
                    enc.set_bytes(4, &p_f32);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, t_count), MtlSize::grid_1d(32));
                    enc.end();
                }
                cmd.commit_and_wait().map_err(|e| e.to_string())?;

                let mut got_b = vec![0u16; t_count * rows];
                out_bf16_dev.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
                let got_bf16: Vec<f32> = got_b.into_iter().map(bf16_bits_to_f32).collect();
                let mut got_f32 = vec![0.0f32; t_count * rows];
                out_f32_dev.read_pod(0, &mut got_f32).map_err(|e| e.to_string())?;

                let mut got_mma_b = vec![0u16; t_count * rows];
                out_mma_bf16_dev.read_pod(0, &mut got_mma_b).map_err(|e| e.to_string())?;
                let got_mma_bf16: Vec<f32> = got_mma_b.into_iter().map(bf16_bits_to_f32).collect();
                let mut got_mma_f32 = vec![0.0f32; t_count * rows];
                out_mma_f32_dev.read_pod(0, &mut got_mma_f32).map_err(|e| e.to_string())?;

                let mma_tag = if t_count >= 16 { "exl3_mma_gemm_mt32" } else { "exl3_mma_gemm_8x8" };
                compare_vectors(
                    &format!("exl3_gemm_mt8_bf16(t={t_count},k={k_bits},cb={cb_id})"),
                    &got_bf16,
                    &y_ref,
                    0.999,
                    None,
                )?;
                compare_vectors(
                    &format!("exl3_gemm_mt8_f32(t={t_count},k={k_bits},cb={cb_id})"),
                    &got_f32,
                    &y_ref,
                    0.9995,
                    None,
                )?;
                compare_vectors(
                    &format!("{mma_tag}_bf16(t={t_count},k={k_bits},cb={cb_id})"),
                    &got_mma_bf16,
                    &y_ref,
                    0.9985,
                    None,
                )?;
                compare_vectors(
                    &format!("{mma_tag}_f32(t={t_count},k={k_bits},cb={cb_id})"),
                    &got_mma_f32,
                    &y_ref,
                    0.9985,
                    None,
                )?;
            }
        }
    }

    // Subcheck D: Decoupled v12/mt8 gated FFN + exl3_finish_gated_wht128_svh across SiLU & GeLU-tanh.
    {
        let inter = 128usize;
        let cols = 512usize;
        let (g_tr, g_suh, g_svh) = make_exl3_fixture(inter, cols, 4, 8301);
        let (u_tr, u_suh, u_svh) = make_exl3_fixture(inter, cols, 5, 8302);
        let g_w = cpu_dequant_exl3_matrix(&g_tr, &g_suh, &g_svh, inter, cols, 4, 2);
        let u_w = cpu_dequant_exl3_matrix(&u_tr, &u_suh, &u_svh, inter, cols, 5, 1);

        let g_tr_dev = ctx.upload_bytes(&g_tr).map_err(|e| e.to_string())?;
        let g_suh_dev = ctx.upload_pod(&g_suh).map_err(|e| e.to_string())?;
        let g_svh_dev = ctx.upload_pod(&g_svh).map_err(|e| e.to_string())?;
        let u_tr_dev = ctx.upload_bytes(&u_tr).map_err(|e| e.to_string())?;
        let u_suh_dev = ctx.upload_pod(&u_suh).map_err(|e| e.to_string())?;
        let u_svh_dev = ctx.upload_pod(&u_svh).map_err(|e| e.to_string())?;

        for t_count in [1usize, 3usize, 9usize] {
            let x_bf16 = make_bf16_vec(t_count * cols, 8310 + t_count as u64, 0.35);
            let x_f32: Vec<f32> = x_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
            let g_ref = cpu_linear_ref(&x_f32, &g_w, t_count, inter, cols);
            let u_ref = cpu_linear_ref(&x_f32, &u_w, t_count, inter, cols);

            let k_splits = if t_count == 1 { 4u32 } else { 1u32 };
            let x_dev = ctx.upload_pod(&x_bf16).map_err(|e| e.to_string())?;
            let x_rot_dev = ctx.alloc_zeroed(t_count * cols * 4).map_err(|e| e.to_string())?;
            let x_rot_b_dev = ctx.alloc_zeroed(t_count * cols * 4).map_err(|e| e.to_string())?;
            let x_rot_c_dev = ctx.alloc_zeroed(t_count * cols * 4).map_err(|e| e.to_string())?;
            let x_rot_ref_dev = ctx.alloc_zeroed(t_count * cols * 4).map_err(|e| e.to_string())?;
            let part_g_dev = ctx.alloc_zeroed(t_count.max(k_splits as usize) * inter * 4).map_err(|e| e.to_string())?;
            let part_u_dev = ctx.alloc_zeroed(t_count.max(k_splits as usize) * inter * 4).map_err(|e| e.to_string())?;
            let out_dev = ctx.alloc_zeroed(t_count * inter * 2).map_err(|e| e.to_string())?;

            for epilogue in [2u32, 3u32] {
                let p_gate = MslExl3LinearParams {
                    t_count: t_count as u32,
                    rows: inter as u32,
                    cols: cols as u32,
                    k_bits: 4,
                    cb_id: 2,
                    epilogue: 0,
                    k_splits,
                    _pad0: 0,
                };
                let p_up = MslExl3LinearParams {
                    k_bits: 5,
                    cb_id: 1,
                    ..p_gate
                };
                let gp = MslExl3GatedParams {
                    t_count: t_count as u32,
                    inter: inter as u32,
                    cols: cols as u32,
                    gate_k_bits: 4,
                    gate_cb_id: 2,
                    up_k_bits: 5,
                    up_cb_id: 1,
                    epilogue,
                    _pad0: k_splits,
                    _pad1: 0,
                };
                let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
                {
                    let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                    enc.set_pipeline(&kernels.exl3().exl3_prep_wht128_pair_bf16);
                    enc.set_buffer(0, &x_dev, 0);
                    enc.set_buffer(1, &g_suh_dev, 0);
                    enc.set_buffer(2, &u_suh_dev, 0);
                    enc.set_buffer(3, &x_rot_dev, 0);
                    enc.set_buffer(4, &x_rot_b_dev, 0);
                    enc.set_bytes(5, &p_gate);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d((cols / 128).div_ceil(4), t_count),
                        MtlSize::grid_1d(128),
                    );
                    if t_count == 1 {
                        enc.set_pipeline(kernels.exl3_v12_pipeline(4, 2));
                        enc.set_buffer(0, &x_rot_dev, 0);
                        enc.set_buffer(1, &g_tr_dev, 0);
                        enc.set_buffer(2, &part_g_dev, 0);
                        enc.set_bytes(3, &p_gate);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d(inter / 16, k_splits as usize),
                            MtlSize::grid_1d(128),
                        );
                    } else {
                        enc.set_pipeline(&kernels.exl3().exl3_mma_gemm_8x8);
                        enc.set_buffer(0, &x_rot_dev, 0);
                        enc.set_buffer(1, &g_tr_dev, 0);
                        enc.set_buffer(2, &part_g_dev, 0);
                        enc.set_bytes(3, &p_gate);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d(inter / 16, t_count.div_ceil(8)),
                            MtlSize::grid_1d(128),
                        );
                    }

                    if t_count == 1 {
                        enc.set_pipeline(kernels.exl3_v12_pipeline(5, 1));
                        enc.set_buffer(0, &x_rot_b_dev, 0);
                        enc.set_buffer(1, &u_tr_dev, 0);
                        enc.set_buffer(2, &part_u_dev, 0);
                        enc.set_bytes(3, &p_up);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d(inter / 16, k_splits as usize),
                            MtlSize::grid_1d(128),
                        );
                    } else {
                        enc.set_pipeline(&kernels.exl3().exl3_mma_gemm_8x8);
                        enc.set_buffer(0, &x_rot_b_dev, 0);
                        enc.set_buffer(1, &u_tr_dev, 0);
                        enc.set_buffer(2, &part_u_dev, 0);
                        enc.set_bytes(3, &p_up);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d(inter / 16, t_count.div_ceil(8)),
                            MtlSize::grid_1d(128),
                        );
                    }

                    // Also exercise exl3_prep_wht128_triple_bf16 parity on third suh against single prep.
                    if epilogue == 2 {
                        enc.set_pipeline(&kernels.exl3().exl3_prep_wht128_triple_bf16);
                        enc.set_buffer(0, &x_dev, 0);
                        enc.set_buffer(1, &g_suh_dev, 0);
                        enc.set_buffer(2, &u_suh_dev, 0);
                        enc.set_buffer(3, &u_suh_dev, 0);
                        enc.set_buffer(4, &x_rot_dev, 0);
                        enc.set_buffer(5, &x_rot_b_dev, 0);
                        enc.set_buffer(6, &x_rot_c_dev, 0);
                        enc.set_bytes(7, &p_gate);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d((cols / 128).div_ceil(4), t_count),
                            MtlSize::grid_1d(128),
                        );

                        enc.set_pipeline(&kernels.exl3().exl3_prep_wht128_bf16);
                        enc.set_buffer(0, &x_dev, 0);
                        enc.set_buffer(1, &u_suh_dev, 0);
                        enc.set_buffer(2, &x_rot_ref_dev, 0);
                        enc.set_bytes(3, &p_up);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d((cols / 128).div_ceil(4), t_count),
                            MtlSize::grid_1d(128),
                        );
                    }

                    enc.set_pipeline(&kernels.exl3().exl3_finish_gated_wht128_svh);
                    enc.set_buffer(0, &part_g_dev, 0);
                    enc.set_buffer(1, &part_u_dev, 0);
                    enc.set_buffer(2, &g_svh_dev, 0);
                    enc.set_buffer(3, &u_svh_dev, 0);
                    enc.set_buffer(4, &out_dev, 0);
                    enc.set_bytes(5, &gp);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(inter / 128, t_count), MtlSize::grid_1d(32));
                    enc.end();
                }
                cmd.commit_and_wait().map_err(|e| e.to_string())?;
                if epilogue == 2 {
                    let mut rot_b_got = vec![0.0f32; t_count * cols];
                    let mut rot_c_got = vec![0.0f32; t_count * cols];
                    let mut rot_ref = vec![0.0f32; t_count * cols];
                    x_rot_b_dev.read_pod(0, &mut rot_b_got).map_err(|e| e.to_string())?;
                    x_rot_c_dev.read_pod(0, &mut rot_c_got).map_err(|e| e.to_string())?;
                    x_rot_ref_dev.read_pod(0, &mut rot_ref).map_err(|e| e.to_string())?;
                    compare_vectors(
                        &format!("exl3_prep_wht128_triple_b(t={t_count})"),
                        &rot_b_got,
                        &rot_ref,
                        0.99999,
                        Some(1e-5),
                    )?;
                    compare_vectors(
                        &format!("exl3_prep_wht128_triple_c(t={t_count})"),
                        &rot_c_got,
                        &rot_ref,
                        0.99999,
                        Some(1e-5),
                    )?;
                }

                let mut out_b = vec![0u16; t_count * inter];
                out_dev.read_pod(0, &mut out_b).map_err(|e| e.to_string())?;
                let got: Vec<f32> = out_b.into_iter().map(bf16_bits_to_f32).collect();
                let exp: Vec<f32> = g_ref
                    .iter()
                    .zip(u_ref.iter())
                    .map(|(&gv, &uv)| {
                        let act = if epilogue == 2 {
                            gv / (1.0 + (-gv).exp())
                        } else {
                            let inner = 0.7978846f32 * (gv + 0.044715f32 * gv * gv * gv);
                            0.5 * gv * (1.0 + inner.tanh())
                        };
                        act * uv
                    })
                    .collect();
                compare_vectors(
                    &format!("gated_exl3_v12_mt8(t={t_count},epi={epilogue})"),
                    &got,
                    &exp,
                    0.9985,
                    None,
                )?;
            }
        }
    }

    // Subcheck E: MoE A2/B2 (inter=256) AND wide-expert fallback (exl3_moe_glu_prep_down + wide).
    {
        let ne = 4usize;
        let top_k = 2usize;
        let hidden = 128usize;
        let inter = 256usize;
        let (gate_k, gate_cb) = (4u32, 2u32);
        let (up_k, up_cb) = (6u32, 1u32);
        let (dn_k, dn_cb) = (3u32, 0u32);

        let mut g_tr = Vec::new();
        let mut g_suh = Vec::new();
        let mut g_svh = Vec::new();
        let mut u_tr = Vec::new();
        let mut u_suh = Vec::new();
        let mut u_svh = Vec::new();
        let mut d_tr = Vec::new();
        let mut d_suh = Vec::new();
        let mut d_svh = Vec::new();
        let mut g_w_all = Vec::with_capacity(ne);
        let mut u_w_all = Vec::with_capacity(ne);
        let mut d_w_all = Vec::with_capacity(ne);

        for e in 0..ne {
            let (gt, gsu, gsv) = make_exl3_fixture(inter, hidden, gate_k, 8400 + e as u64);
            let (ut, usu, usv) = make_exl3_fixture(inter, hidden, up_k, 8500 + e as u64);
            let (dt, dsu, dsv) = make_exl3_fixture(hidden, inter, dn_k, 8600 + e as u64);
            g_w_all.push(cpu_dequant_exl3_matrix(&gt, &gsu, &gsv, inter, hidden, gate_k, gate_cb));
            u_w_all.push(cpu_dequant_exl3_matrix(&ut, &usu, &usv, inter, hidden, up_k, up_cb));
            d_w_all.push(cpu_dequant_exl3_matrix(&dt, &dsu, &dsv, hidden, inter, dn_k, dn_cb));
            g_tr.extend_from_slice(&gt);
            g_suh.extend_from_slice(&gsu);
            g_svh.extend_from_slice(&gsv);
            u_tr.extend_from_slice(&ut);
            u_suh.extend_from_slice(&usu);
            u_svh.extend_from_slice(&usv);
            d_tr.extend_from_slice(&dt);
            d_suh.extend_from_slice(&dsu);
            d_svh.extend_from_slice(&dsv);
        }

        let g_tr_dev = ctx.upload_bytes(&g_tr).map_err(|e| e.to_string())?;
        let g_su_dev = ctx.upload_pod(&g_suh).map_err(|e| e.to_string())?;
        let g_sv_dev = ctx.upload_pod(&g_svh).map_err(|e| e.to_string())?;
        let u_tr_dev = ctx.upload_bytes(&u_tr).map_err(|e| e.to_string())?;
        let u_su_dev = ctx.upload_pod(&u_suh).map_err(|e| e.to_string())?;
        let u_sv_dev = ctx.upload_pod(&u_svh).map_err(|e| e.to_string())?;
        let d_tr_dev = ctx.upload_bytes(&d_tr).map_err(|e| e.to_string())?;
        let d_su_dev = ctx.upload_pod(&d_suh).map_err(|e| e.to_string())?;
        let d_sv_dev = ctx.upload_pod(&d_svh).map_err(|e| e.to_string())?;

        for t_count in [1usize, 3usize] {
            let tk_total = t_count * top_k;
            let topk_ids: Vec<u32> = (0..tk_total).map(|i| ((i * 3 + 1) % ne) as u32).collect();
            let topk_wts: Vec<f32> = (0..tk_total).map(|i| if i % 2 == 0 { 0.65 } else { 0.35 }).collect();
            let x_bf16 = make_bf16_vec(t_count * hidden, 8700 + t_count as u64, 0.35);
            let x_f32: Vec<f32> = x_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();

            let x_dev = ctx.upload_pod(&x_bf16).map_err(|e| e.to_string())?;
            let tids_dev = ctx.upload_pod(&topk_ids).map_err(|e| e.to_string())?;
            let tw_dev = ctx.upload_pod(&topk_wts).map_err(|e| e.to_string())?;
            let moe_x_rot_dev = ctx.alloc_zeroed(tk_total * 2 * hidden.max(inter) * 4).map_err(|e| e.to_string())?;
            let moe_raw_dev = ctx.alloc_zeroed(tk_total * 2 * inter * 4).map_err(|e| e.to_string())?;
            let y_b2_dev = ctx.alloc_zeroed(tk_total * hidden * 4).map_err(|e| e.to_string())?;
            let y_wide_dev = ctx.alloc_zeroed(tk_total * hidden * 4).map_err(|e| e.to_string())?;

            for act_kind in [0u32, 1u32, 2u32] {
                let up_p = MslExl3MoeParams {
                    t_count: t_count as u32,
                    top_k: top_k as u32,
                    h_dim: hidden as u32,
                    inter_dim: inter as u32,
                    act_kind,
                    gate_k_bits: gate_k,
                    gate_cb_id: gate_cb,
                    up_k_bits: up_k,
                    up_cb_id: up_cb,
                    _pad0: 0,
                };
                let dn_p = MslExl3MoeParams {
                    t_count: t_count as u32,
                    top_k: top_k as u32,
                    h_dim: hidden as u32,
                    inter_dim: inter as u32,
                    act_kind,
                    gate_k_bits: dn_k,
                    gate_cb_id: dn_cb,
                    up_k_bits: 0,
                    up_cb_id: 0,
                    _pad0: 0,
                };

                let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
                {
                    let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                    enc.set_pipeline(&kernels.exl3().exl3_moe_prep_wht128);
                    enc.set_buffer(0, &x_dev, 0);
                    enc.set_buffer(1, &tids_dev, 0);
                    enc.set_buffer(2, &g_su_dev, 0);
                    enc.set_buffer(3, &u_su_dev, 0);
                    enc.set_buffer(4, &moe_x_rot_dev, 0);
                    enc.set_bytes(5, &up_p);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d((hidden / 128).div_ceil(4), tk_total * 2),
                        MtlSize::grid_1d(128),
                    );

                    enc.set_pipeline(&kernels.exl3().moe_up_exl3_a2);
                    enc.set_buffer(0, &moe_x_rot_dev, 0);
                    enc.set_buffer(1, &tids_dev, 0);
                    enc.set_buffer(2, &g_tr_dev, 0);
                    enc.set_buffer(3, &u_tr_dev, 0);
                    enc.set_buffer(4, &moe_raw_dev, 0);
                    enc.set_bytes(5, &up_p);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d(2 * (inter / 16), tk_total),
                        MtlSize::grid_1d(128),
                    );

                    enc.set_pipeline(&kernels.exl3().moe_down_combine_exl3_b2);
                    enc.set_buffer(0, &moe_raw_dev, 0);
                    enc.set_buffer(1, &tids_dev, 0);
                    enc.set_buffer(2, &tw_dev, 0);
                    enc.set_buffer(3, &g_sv_dev, 0);
                    enc.set_buffer(4, &u_sv_dev, 0);
                    enc.set_buffer(5, &d_tr_dev, 0);
                    enc.set_buffer(6, &d_su_dev, 0);
                    enc.set_buffer(7, &d_sv_dev, 0);
                    enc.set_buffer(8, &y_b2_dev, 0);
                    enc.set_bytes(9, &dn_p);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(hidden / 128, tk_total), MtlSize::grid_1d(128));

                    enc.set_pipeline(&kernels.exl3().exl3_moe_glu_prep_down);
                    enc.set_buffer(0, &moe_raw_dev, 0);
                    enc.set_buffer(1, &tids_dev, 0);
                    enc.set_buffer(2, &g_sv_dev, 0);
                    enc.set_buffer(3, &u_sv_dev, 0);
                    enc.set_buffer(4, &d_su_dev, 0);
                    enc.set_buffer(5, &moe_x_rot_dev, 0);
                    enc.set_bytes(6, &dn_p);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d((inter / 128).div_ceil(4), tk_total),
                        MtlSize::grid_1d(128),
                    );

                    enc.set_pipeline(&kernels.exl3().moe_down_combine_exl3_wide);
                    enc.set_buffer(0, &moe_x_rot_dev, 0);
                    enc.set_buffer(1, &tids_dev, 0);
                    enc.set_buffer(2, &tw_dev, 0);
                    enc.set_buffer(3, &d_tr_dev, 0);
                    enc.set_buffer(4, &d_sv_dev, 0);
                    enc.set_buffer(5, &y_wide_dev, 0);
                    enc.set_bytes(6, &dn_p);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(hidden / 128, tk_total), MtlSize::grid_1d(128));
                    enc.end();
                }
                cmd.commit_and_wait().map_err(|e| e.to_string())?;

                let mut got_b2 = vec![0.0f32; tk_total * hidden];
                y_b2_dev.read_pod(0, &mut got_b2).map_err(|e| e.to_string())?;
                let mut got_wide = vec![0.0f32; tk_total * hidden];
                y_wide_dev.read_pod(0, &mut got_wide).map_err(|e| e.to_string())?;

                let mut exp_y = vec![0.0f32; tk_total * hidden];
                for slot in 0..tk_total {
                    let t = slot / top_k;
                    let eid = topk_ids[slot] as usize;
                    let rw = topk_wts[slot];
                    let xt = &x_f32[t * hidden..(t + 1) * hidden];
                    let g_lin = cpu_linear_ref(xt, &g_w_all[eid], 1, inter, hidden);
                    let u_lin = cpu_linear_ref(xt, &u_w_all[eid], 1, inter, hidden);
                    let mut h_slot = vec![0.0f32; inter];
                    for i in 0..inter {
                        let gv = g_lin[i];
                        let act = match act_kind {
                            0 => gv / (1.0 + (-gv).exp()),
                            1 => {
                                let inner = 0.7978846f32 * (gv + 0.044715f32 * gv * gv * gv);
                                0.5 * gv * (1.0 + inner.tanh())
                            }
                            _ => {
                                let z = gv * std::f32::consts::FRAC_1_SQRT_2;
                                let az = z.abs();
                                let tv = 1.0 / (1.0 + 0.3275911 * az);
                                let pv = (((((1.0614054 * tv - 1.453152) * tv) + 1.4214137) * tv
                                    - 0.28449674)
                                    * tv
                                    + 0.2548296)
                                    * tv;
                                let erf_abs = 1.0 - pv * (-(az * az).min(80.0)).exp();
                                let erf_v = if z < 0.0 { -erf_abs } else { erf_abs };
                                0.5 * gv * (1.0 + erf_v)
                            }
                        };
                        h_slot[i] = act * u_lin[i];
                    }
                    let d_lin = cpu_linear_ref(&h_slot, &d_w_all[eid], 1, hidden, inter);
                    for i in 0..hidden {
                        exp_y[slot * hidden + i] = d_lin[i] * rw;
                    }
                }
                compare_vectors(
                    &format!("moe_exl3_a2_b2(t={t_count},act={act_kind})"),
                    &got_b2,
                    &exp_y,
                    0.9985,
                    None,
                )?;
                compare_vectors(
                    &format!("moe_exl3_a2_wide(t={t_count},act={act_kind})"),
                    &got_wide,
                    &exp_y,
                    0.9985,
                    None,
                )?;
            }
        }
    }

    Ok(())
}

fn cell_tq_kv_parity() -> Result<(), String> {
    let ctx = MetalContext::open(0).map_err(|e| e.to_string())?;
    let kernels = MetalKernels::compile_and_load(&ctx).map_err(|e| e.to_string())?;

    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let seq_len = 140usize;
    let page_table = [2u32, 0u32, 1u32];
    let total_pages = 3usize;
    let ov_slots = TQ_SINK_TOKENS + TQ_WINDOW_TOKENS;
    let dummy_f32 = ctx.alloc_zeroed(256 * 4).map_err(|e| e.to_string())?;
    let pt_dev = ctx.upload_pod(&page_table).map_err(|e| e.to_string())?;

    for bits in [5u32, 6u32] {
        for head_dim in [64usize, 128usize, 256usize] {
            let words_per_vec = tq_packed_words_per_vec(head_dim, bits).map_err(|e| e.to_string())?;
            let q_seq = make_bf16_vec(seq_len * num_heads * head_dim, 9101 + bits as u64 + head_dim as u64, 0.7);
            let k_seq = make_bf16_vec(seq_len * num_kv_heads * head_dim, 9201 + bits as u64 + head_dim as u64, 0.8);
            let v_seq = make_bf16_vec(seq_len * num_kv_heads * head_dim, 9301 + bits as u64 + head_dim as u64, 0.75);

            let total_vecs = total_pages * num_kv_heads * 64;
            let k_pool_dev = ctx.alloc_zeroed(total_vecs * words_per_vec * 4).map_err(|e| e.to_string())?;
            let v_pool_dev = ctx.alloc_zeroed(total_vecs * words_per_vec * 4).map_err(|e| e.to_string())?;
            let k_scales_dev = ctx.alloc_zeroed(total_vecs * 2).map_err(|e| e.to_string())?;
            let v_scales_dev = ctx.alloc_zeroed(total_vecs * 2).map_err(|e| e.to_string())?;

            let ov_elems = ov_slots * num_kv_heads * head_dim;
            let ov_k_dev = ctx.alloc_zeroed(ov_elems * 2).map_err(|e| e.to_string())?;
            let ov_v_dev = ctx.alloc_zeroed(ov_elems * 2).map_err(|e| e.to_string())?;
            let ov_tag_bytes = ov_slots * num_kv_heads * 2 * 4;
            let ov_tags_dev = ctx.alloc(ov_tag_bytes).map_err(|e| e.to_string())?;
            ov_tags_dev
                .fill_bytes(0, ov_tag_bytes, 0xFF)
                .map_err(|e| e.to_string())?;

            let q_dev = ctx.upload_pod(&q_seq).map_err(|e| e.to_string())?;
            let k_dev = ctx.upload_pod(&k_seq).map_err(|e| e.to_string())?;
            let v_dev = ctx.upload_pod(&v_seq).map_err(|e| e.to_string())?;
            let prefill_out_dev = ctx.alloc_zeroed(12 * num_heads * head_dim * 2).map_err(|e| e.to_string())?;
            let decode_out_dev = ctx.alloc_zeroed(num_heads * head_dim * 2).map_err(|e| e.to_string())?;
            let attn_scale = 1.0f32 / (head_dim as f32).sqrt();

            let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
            {
                let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                for &(chunk_start, chunk_t) in &[(0usize, 64usize), (64usize, 64usize), (128usize, 12usize)] {
                    let q_byte_off = chunk_start * num_heads * head_dim * 2;
                    let kv_byte_off = chunk_start * num_kv_heads * head_dim * 2;
                    let ap = MslQkNormRopeTqParams {
                        t_count: chunk_t as u32,
                        num_heads: num_heads as u32,
                        num_kv_heads: num_kv_heads as u32,
                        head_dim: head_dim as u32,
                        rotary_dim: 0,
                        pos_start: chunk_start as u32,
                        flags: 0,
                        has_q_bias: 0,
                        has_k_bias: 0,
                        has_v_bias: 0,
                        has_q_norm: 0,
                        has_k_norm: 0,
                        slot_id: 0,
                        tq_bits: bits,
                        eps: 1e-6,
                        add_one: 0.0,
                    };
                    enc.set_pipeline(&kernels.qk_norm_rope_tq_kv_append);
                    enc.set_buffer(0, &q_dev, q_byte_off);
                    enc.set_buffer(1, &k_dev, kv_byte_off);
                    enc.set_buffer(2, &v_dev, kv_byte_off);
                    enc.set_buffer(3, &dummy_f32, 0);
                    enc.set_buffer(4, &dummy_f32, 0);
                    enc.set_buffer(5, &dummy_f32, 0);
                    enc.set_buffer(6, &dummy_f32, 0);
                    enc.set_buffer(7, &dummy_f32, 0);
                    enc.set_buffer(8, &dummy_f32, 0);
                    enc.set_buffer(9, &pt_dev, 0);
                    enc.set_buffer(10, &k_pool_dev, 0);
                    enc.set_buffer(11, &v_pool_dev, 0);
                    enc.set_buffer(12, &k_scales_dev, 0);
                    enc.set_buffer(13, &v_scales_dev, 0);
                    enc.set_buffer(14, &ov_k_dev, 0);
                    enc.set_buffer(15, &ov_v_dev, 0);
                    enc.set_buffer(16, &ov_tags_dev, 0);
                    enc.set_bytes(17, &ap);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d(num_heads + 2 * num_kv_heads, chunk_t),
                        MtlSize::grid_1d(256),
                    );
                }

                let prefill_p = MslTqAttnParams {
                    t_count: 12,
                    num_heads: num_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    pos_start: 128,
                    sliding_window: 0,
                    slot_id: 0,
                    tq_bits: bits,
                    scale: attn_scale,
                    softcap: 0.0,
                };
                let prefill_q_off = 128 * num_heads * head_dim * 2;
                enc.set_pipeline(&kernels.paged_gqa_tq_prefill);
                enc.set_buffer(0, &q_dev, prefill_q_off);
                enc.set_buffer(1, &k_pool_dev, 0);
                enc.set_buffer(2, &v_pool_dev, 0);
                enc.set_buffer(3, &k_scales_dev, 0);
                enc.set_buffer(4, &v_scales_dev, 0);
                enc.set_buffer(5, &pt_dev, 0);
                enc.set_buffer(6, &ov_k_dev, 0);
                enc.set_buffer(7, &ov_v_dev, 0);
                enc.set_buffer(8, &ov_tags_dev, 0);
                enc.set_buffer(9, &prefill_out_dev, 0);
                enc.set_bytes(10, &prefill_p);
                enc.dispatch_threadgroups(MtlSize::grid_2d(num_heads, 12), MtlSize::grid_1d(256));

                let decode_p = MslTqAttnParams {
                    t_count: 1,
                    num_heads: num_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    pos_start: (seq_len - 1) as u32,
                    sliding_window: 0,
                    slot_id: 0,
                    tq_bits: bits,
                    scale: attn_scale,
                    softcap: 0.0,
                };
                let decode_q_off = (seq_len - 1) * num_heads * head_dim * 2;
                enc.set_pipeline(&kernels.paged_gqa_tq_decode);
                enc.set_buffer(0, &q_dev, decode_q_off);
                enc.set_buffer(1, &k_pool_dev, 0);
                enc.set_buffer(2, &v_pool_dev, 0);
                enc.set_buffer(3, &k_scales_dev, 0);
                enc.set_buffer(4, &v_scales_dev, 0);
                enc.set_buffer(5, &pt_dev, 0);
                enc.set_buffer(6, &ov_k_dev, 0);
                enc.set_buffer(7, &ov_v_dev, 0);
                enc.set_buffer(8, &ov_tags_dev, 0);
                enc.set_buffer(9, &decode_out_dev, 0);
                enc.set_bytes(10, &decode_p);
                enc.dispatch_threadgroups(MtlSize::grid_2d(num_heads, 1), MtlSize::grid_1d(256));
                enc.end();
            }
            cmd.commit_and_wait().map_err(|e| e.to_string())?;

            let mut prefill_u16 = vec![0u16; 12 * num_heads * head_dim];
            prefill_out_dev.read_pod(0, &mut prefill_u16).map_err(|e| e.to_string())?;
            let mut decode_u16 = vec![0u16; num_heads * head_dim];
            decode_out_dev.read_pod(0, &mut decode_u16).map_err(|e| e.to_string())?;

            let prefill_last: Vec<f32> = prefill_u16[11 * num_heads * head_dim..]
                .iter()
                .map(|&b| bf16_bits_to_f32(b))
                .collect();
            let decode_f32: Vec<f32> = decode_u16.iter().map(|&b| bf16_bits_to_f32(b)).collect();

            let mut oracle_out = Vec::with_capacity(num_heads * head_dim);
            let mut exact_out = Vec::with_capacity(num_heads * head_dim);
            let gqa_group = num_heads / num_kv_heads;
            for qh in 0..num_heads {
                let kvh = qh / gqa_group;
                let q_off = ((seq_len - 1) * num_heads + qh) * head_dim;
                let q_raw: Vec<f32> = q_seq[q_off..q_off + head_dim]
                    .iter()
                    .map(|&b| bf16_bits_to_f32(b))
                    .collect();
                let mut k_hist = Vec::with_capacity(seq_len);
                let mut v_hist = Vec::with_capacity(seq_len);
                for pos in 0..seq_len {
                    let kv_off = (pos * num_kv_heads + kvh) * head_dim;
                    k_hist.push(
                        k_seq[kv_off..kv_off + head_dim]
                            .iter()
                            .map(|&b| bf16_bits_to_f32(b))
                            .collect::<Vec<f32>>(),
                    );
                    v_hist.push(
                        v_seq[kv_off..kv_off + head_dim]
                            .iter()
                            .map(|&b| bf16_bits_to_f32(b))
                            .collect::<Vec<f32>>(),
                    );
                }
                let ref_vec = tq_rotated_attention_oracle(
                    &q_raw,
                    &k_hist,
                    &v_hist,
                    bits,
                    TQ_SINK_TOKENS,
                    TQ_WINDOW_TOKENS,
                    attn_scale,
                )
                .map_err(|e| e.to_string())?;
                oracle_out.extend_from_slice(&ref_vec);

                let mut scores = Vec::with_capacity(seq_len);
                let mut max_s = f32::NEG_INFINITY;
                for k_row in k_hist.iter().take(seq_len) {
                    let dot: f32 = q_raw.iter().zip(k_row.iter()).map(|(&a, &b)| a * b).sum();
                    let sc = dot * attn_scale;
                    max_s = max_s.max(sc);
                    scores.push(sc);
                }
                let mut exp_s = Vec::with_capacity(seq_len);
                let mut denom = 0.0f32;
                for sc in scores {
                    let e = (sc - max_s).exp();
                    denom += e;
                    exp_s.push(e);
                }
                let mut head_exact = vec![0.0f32; head_dim];
                for pos in 0..seq_len {
                    let w = exp_s[pos] / denom;
                    for d in 0..head_dim {
                        head_exact[d] += w * v_hist[pos][d];
                    }
                }
                exact_out.extend_from_slice(&head_exact);
            }

            compare_vectors(
                &format!("tq_prefill_vs_oracle(bits={bits},D={head_dim})"),
                &prefill_last,
                &oracle_out,
                0.998,
                None,
            )?;
            compare_vectors(
                &format!("tq_decode_vs_oracle(bits={bits},D={head_dim})"),
                &decode_f32,
                &oracle_out,
                0.998,
                None,
            )?;
            let exact_min = if bits == 6 { 0.995 } else { 0.990 };
            compare_vectors(
                &format!("tq_decode_vs_exact_bf16(bits={bits},D={head_dim})"),
                &decode_f32,
                &exact_out,
                exact_min,
                None,
            )?;
        }
    }

    // Batched multi-slot TQ5 & TQ6 parity against single-slot TQ append + decode (mixing
    // within-overlay and past-128 quantized-pool positions across 4 independent slots).
    {
        let head_dim = 64usize;
        let max_slots = 4usize;
        let pages_per_slot = 3usize;
        let total_pages = max_slots * pages_per_slot;
        let pt_stride = 64usize;
        let mut pt_all = vec![0u32; max_slots * pt_stride];
        for s in 0..max_slots {
            for p_i in 0..pages_per_slot {
                pt_all[s * pt_stride + p_i] = (s * pages_per_slot + p_i) as u32;
            }
        }
        let b_slots = [1u32, 3u32, 0u32, 2u32];
        let slot_hist_lens = [70usize, 134usize, 140usize, 8usize];
        let b_cnt = b_slots.len();
        let b_pos: Vec<u32> = b_slots
            .iter()
            .map(|&s| slot_hist_lens[s as usize] as u32)
            .collect();
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        let pt_all_dev = ctx.upload_pod(&pt_all).map_err(|e| e.to_string())?;
        let bs_dev = ctx.upload_pod(&b_slots).map_err(|e| e.to_string())?;
        let bp_dev = ctx.upload_pod(&b_pos).map_err(|e| e.to_string())?;

        for bits in [5u32, 6u32] {
            let words_per_vec = tq_packed_words_per_vec(head_dim, bits).map_err(|e| e.to_string())?;
            let total_vecs = total_pages * num_kv_heads * 64;
            let ov_tag_bytes = max_slots * ov_slots * num_kv_heads * 2 * 4;

            let build_pair = || -> Result<_, String> {
                let kp = ctx.alloc_zeroed(total_vecs * words_per_vec * 4).map_err(|e| e.to_string())?;
                let vp = ctx.alloc_zeroed(total_vecs * words_per_vec * 4).map_err(|e| e.to_string())?;
                let ks = ctx.alloc_zeroed(total_vecs * 2).map_err(|e| e.to_string())?;
                let vs = ctx.alloc_zeroed(total_vecs * 2).map_err(|e| e.to_string())?;
                let ovk = ctx.alloc_zeroed(max_slots * ov_slots * num_kv_heads * head_dim * 2).map_err(|e| e.to_string())?;
                let ovv = ctx.alloc_zeroed(max_slots * ov_slots * num_kv_heads * head_dim * 2).map_err(|e| e.to_string())?;
                let ovt = ctx.alloc(ov_tag_bytes).map_err(|e| e.to_string())?;
                ovt.fill_bytes(0, ov_tag_bytes, 0xFF).map_err(|e| e.to_string())?;
                Ok((kp, vp, ks, vs, ovk, ovv, ovt))
            };
            let (kp_a, vp_a, ks_a, vs_a, ovk_a, ovv_a, ovt_a) = build_pair()?;
            let (kp_b, vp_b, ks_b, vs_b, ovk_b, ovv_b, ovt_b) = build_pair()?;

            // Populate identical history in both pools via single-slot append.
            for (kp, vp, ks, vs, ovk, ovv, ovt) in [
                (&kp_a, &vp_a, &ks_a, &vs_a, &ovk_a, &ovv_a, &ovt_a),
                (&kp_b, &vp_b, &ks_b, &vs_b, &ovk_b, &ovv_b, &ovt_b),
            ] {
                for (s, &hlen) in slot_hist_lens.iter().enumerate().take(max_slots) {
                    let qh = make_bf16_vec(hlen * num_heads * head_dim, 9400 + s as u64, 0.7);
                    let kh = make_bf16_vec(hlen * num_kv_heads * head_dim, 9500 + s as u64, 0.75);
                    let vh = make_bf16_vec(hlen * num_kv_heads * head_dim, 9600 + s as u64, 0.75);
                    let qh_dev = ctx.upload_pod(&qh).map_err(|e| e.to_string())?;
                    let kh_dev = ctx.upload_pod(&kh).map_err(|e| e.to_string())?;
                    let vh_dev = ctx.upload_pod(&vh).map_err(|e| e.to_string())?;
                    let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
                    {
                        let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                        let mut c_start = 0usize;
                        while c_start < hlen {
                            let c_t = (hlen - c_start).min(64);
                            let ap = MslQkNormRopeTqParams {
                                t_count: c_t as u32,
                                num_heads: num_heads as u32,
                                num_kv_heads: num_kv_heads as u32,
                                head_dim: head_dim as u32,
                                rotary_dim: 0,
                                pos_start: c_start as u32,
                                flags: 0,
                                has_q_bias: 0,
                                has_k_bias: 0,
                                has_v_bias: 0,
                                has_q_norm: 0,
                                has_k_norm: 0,
                                slot_id: s as u32,
                                tq_bits: bits,
                                eps: 1e-6,
                                add_one: 0.0,
                            };
                            enc.set_pipeline(&kernels.qk_norm_rope_tq_kv_append);
                            enc.set_buffer(0, &qh_dev, c_start * num_heads * head_dim * 2);
                            enc.set_buffer(1, &kh_dev, c_start * num_kv_heads * head_dim * 2);
                            enc.set_buffer(2, &vh_dev, c_start * num_kv_heads * head_dim * 2);
                            enc.set_buffer(3, &dummy_f32, 0);
                            enc.set_buffer(4, &dummy_f32, 0);
                            enc.set_buffer(5, &dummy_f32, 0);
                            enc.set_buffer(6, &dummy_f32, 0);
                            enc.set_buffer(7, &dummy_f32, 0);
                            enc.set_buffer(8, &dummy_f32, 0);
                            enc.set_buffer(9, &pt_all_dev, s * pt_stride * 4);
                            enc.set_buffer(10, kp, 0);
                            enc.set_buffer(11, vp, 0);
                            enc.set_buffer(12, ks, 0);
                            enc.set_buffer(13, vs, 0);
                            enc.set_buffer(14, ovk, 0);
                            enc.set_buffer(15, ovv, 0);
                            enc.set_buffer(16, ovt, 0);
                            enc.set_bytes(17, &ap);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d(num_heads + 2 * num_kv_heads, c_t),
                                MtlSize::grid_1d(256),
                            );
                            c_start += c_t;
                        }
                        enc.end();
                    }
                    cmd.commit_and_wait().map_err(|e| e.to_string())?;
                }
            }

            let q_step = make_bf16_vec(b_cnt * num_heads * head_dim, 9701 + bits as u64, 0.7);
            let k_step = make_bf16_vec(b_cnt * num_kv_heads * head_dim, 9702 + bits as u64, 0.75);
            let v_step = make_bf16_vec(b_cnt * num_kv_heads * head_dim, 9703 + bits as u64, 0.75);
            let step_hidden = num_heads * head_dim;

            // Single-slot reference.
            let mut single_out = Vec::with_capacity(b_cnt * step_hidden);
            for bi in 0..b_cnt {
                let s = b_slots[bi] as usize;
                let pos = b_pos[bi];
                let q_s = ctx
                    .upload_pod(&q_step[bi * step_hidden..(bi + 1) * step_hidden])
                    .map_err(|e| e.to_string())?;
                let k_s = ctx
                    .upload_pod(&k_step[bi * num_kv_heads * head_dim..(bi + 1) * num_kv_heads * head_dim])
                    .map_err(|e| e.to_string())?;
                let v_s = ctx
                    .upload_pod(&v_step[bi * num_kv_heads * head_dim..(bi + 1) * num_kv_heads * head_dim])
                    .map_err(|e| e.to_string())?;
                let out_s = ctx.alloc_zeroed(step_hidden * 2).map_err(|e| e.to_string())?;
                let ap = MslQkNormRopeTqParams {
                    t_count: 1,
                    num_heads: num_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    rotary_dim: 0,
                    pos_start: pos,
                    flags: 0,
                    has_q_bias: 0,
                    has_k_bias: 0,
                    has_v_bias: 0,
                    has_q_norm: 0,
                    has_k_norm: 0,
                    slot_id: s as u32,
                    tq_bits: bits,
                    eps: 1e-6,
                    add_one: 0.0,
                };
                let dp = MslTqAttnParams {
                    t_count: 1,
                    num_heads: num_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    pos_start: pos,
                    sliding_window: 0,
                    slot_id: s as u32,
                    tq_bits: bits,
                    scale: attn_scale,
                    softcap: 0.0,
                };
                let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
                {
                    let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                    enc.set_pipeline(&kernels.qk_norm_rope_tq_kv_append);
                    enc.set_buffer(0, &q_s, 0);
                    enc.set_buffer(1, &k_s, 0);
                    enc.set_buffer(2, &v_s, 0);
                    enc.set_buffer(3, &dummy_f32, 0);
                    enc.set_buffer(4, &dummy_f32, 0);
                    enc.set_buffer(5, &dummy_f32, 0);
                    enc.set_buffer(6, &dummy_f32, 0);
                    enc.set_buffer(7, &dummy_f32, 0);
                    enc.set_buffer(8, &dummy_f32, 0);
                    enc.set_buffer(9, &pt_all_dev, s * pt_stride * 4);
                    enc.set_buffer(10, &kp_a, 0);
                    enc.set_buffer(11, &vp_a, 0);
                    enc.set_buffer(12, &ks_a, 0);
                    enc.set_buffer(13, &vs_a, 0);
                    enc.set_buffer(14, &ovk_a, 0);
                    enc.set_buffer(15, &ovv_a, 0);
                    enc.set_buffer(16, &ovt_a, 0);
                    enc.set_bytes(17, &ap);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d(num_heads + 2 * num_kv_heads, 1),
                        MtlSize::grid_1d(256),
                    );

                    enc.set_pipeline(&kernels.paged_gqa_tq_decode);
                    enc.set_buffer(0, &q_s, 0);
                    enc.set_buffer(1, &kp_a, 0);
                    enc.set_buffer(2, &vp_a, 0);
                    enc.set_buffer(3, &ks_a, 0);
                    enc.set_buffer(4, &vs_a, 0);
                    enc.set_buffer(5, &pt_all_dev, s * pt_stride * 4);
                    enc.set_buffer(6, &ovk_a, 0);
                    enc.set_buffer(7, &ovv_a, 0);
                    enc.set_buffer(8, &ovt_a, 0);
                    enc.set_buffer(9, &out_s, 0);
                    enc.set_bytes(10, &dp);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(num_heads, 1), MtlSize::grid_1d(256));
                    enc.end();
                }
                cmd.commit_and_wait().map_err(|e| e.to_string())?;
                let mut u = vec![0u16; step_hidden];
                out_s.read_pod(0, &mut u).map_err(|e| e.to_string())?;
                single_out.extend(u.into_iter().map(bf16_bits_to_f32));
            }

            // Batched multi-slot TQ kernel.
            let q_bd = ctx.upload_pod(&q_step).map_err(|e| e.to_string())?;
            let k_bd = ctx.upload_pod(&k_step).map_err(|e| e.to_string())?;
            let v_bd = ctx.upload_pod(&v_step).map_err(|e| e.to_string())?;
            let out_bd = ctx.alloc_zeroed(b_cnt * step_hidden * 2).map_err(|e| e.to_string())?;
            let ap_b = MslQkNormRopeTqParams {
                t_count: b_cnt as u32,
                num_heads: num_heads as u32,
                num_kv_heads: num_kv_heads as u32,
                head_dim: head_dim as u32,
                rotary_dim: 0,
                pos_start: pt_stride as u32,
                flags: 0,
                has_q_bias: 0,
                has_k_bias: 0,
                has_v_bias: 0,
                has_q_norm: 0,
                has_k_norm: 0,
                slot_id: 0,
                tq_bits: bits,
                eps: 1e-6,
                add_one: 0.0,
            };
            let dp_b = MslTqAttnParams {
                t_count: b_cnt as u32,
                num_heads: num_heads as u32,
                num_kv_heads: num_kv_heads as u32,
                head_dim: head_dim as u32,
                pos_start: pt_stride as u32,
                sliding_window: 0,
                slot_id: 0,
                tq_bits: bits,
                scale: attn_scale,
                softcap: 0.0,
            };
            let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
            {
                let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                enc.set_pipeline(&kernels.qk_norm_rope_tq_kv_append_batch);
                enc.set_buffer(0, &q_bd, 0);
                enc.set_buffer(1, &k_bd, 0);
                enc.set_buffer(2, &v_bd, 0);
                enc.set_buffer(3, &dummy_f32, 0);
                enc.set_buffer(4, &dummy_f32, 0);
                enc.set_buffer(5, &dummy_f32, 0);
                enc.set_buffer(6, &dummy_f32, 0);
                enc.set_buffer(7, &dummy_f32, 0);
                enc.set_buffer(8, &dummy_f32, 0);
                enc.set_buffer(9, &pt_all_dev, 0);
                enc.set_buffer(10, &kp_b, 0);
                enc.set_buffer(11, &vp_b, 0);
                enc.set_buffer(12, &ks_b, 0);
                enc.set_buffer(13, &vs_b, 0);
                enc.set_buffer(14, &ovk_b, 0);
                enc.set_buffer(15, &ovv_b, 0);
                enc.set_buffer(16, &ovt_b, 0);
                enc.set_buffer(17, &bs_dev, 0);
                enc.set_buffer(18, &bp_dev, 0);
                enc.set_bytes(19, &ap_b);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(num_heads + 2 * num_kv_heads, b_cnt),
                    MtlSize::grid_1d(256),
                );

                enc.set_pipeline(&kernels.paged_gqa_tq_decode_batch);
                enc.set_buffer(0, &q_bd, 0);
                enc.set_buffer(1, &kp_b, 0);
                enc.set_buffer(2, &vp_b, 0);
                enc.set_buffer(3, &ks_b, 0);
                enc.set_buffer(4, &vs_b, 0);
                enc.set_buffer(5, &pt_all_dev, 0);
                enc.set_buffer(6, &ovk_b, 0);
                enc.set_buffer(7, &ovv_b, 0);
                enc.set_buffer(8, &ovt_b, 0);
                enc.set_buffer(9, &out_bd, 0);
                enc.set_buffer(10, &bs_dev, 0);
                enc.set_buffer(11, &bp_dev, 0);
                enc.set_bytes(12, &dp_b);
                enc.dispatch_threadgroups(MtlSize::grid_2d(num_heads, b_cnt), MtlSize::grid_1d(256));
                enc.end();
            }
            cmd.commit_and_wait().map_err(|e| e.to_string())?;
            let mut batch_u = vec![0u16; b_cnt * step_hidden];
            out_bd.read_pod(0, &mut batch_u).map_err(|e| e.to_string())?;
            let batch_out: Vec<f32> = batch_u.into_iter().map(bf16_bits_to_f32).collect();
            compare_vectors(
                &format!("tq_decode_batch_vs_single(bits={bits})"),
                &batch_out,
                &single_out,
                0.9999,
                Some(1e-2),
            )?;
        }
    }

    Ok(())
}

fn cell_gdn_fused_parity() -> Result<(), String> {
    let ctx = MetalContext::open(0).map_err(|e| e.to_string())?;
    let kernels = Qwen4MetalKernels::compile_and_load(&ctx).map_err(|e| e.to_string())?;

    let qk_heads = 2usize;
    let v_heads = 4usize;
    let head_dim = 128usize;
    let d_tot = (2 * qk_heads + v_heads) * head_dim;

    for t_count in [1usize, 5usize] {
        let qkv_init = make_bf16_vec(t_count * d_tot, 9601 + t_count as u64, 0.35);
        let conv_w = make_f32_vec(d_tot * 4, 9602 + t_count as u64, 0.25, 0.05);
        let conv_st_init = make_bf16_vec(3 * d_tot, 9603 + t_count as u64, 0.25);
        let a_in = make_bf16_vec(t_count * v_heads, 9604 + t_count as u64, 0.3);
        let b_in = make_bf16_vec(t_count * v_heads, 9605 + t_count as u64, 0.35);
        let dt_bias = make_f32_vec(v_heads, 9606 + t_count as u64, 0.15, 0.1);
        let a_log = make_f32_vec(v_heads, 9607 + t_count as u64, 0.2, -1.2);
        let st_init = make_f32_vec(v_heads * head_dim * head_dim, 9608 + t_count as u64, 0.05, 0.01);

        let conv_w_dev = ctx.upload_pod(&conv_w).map_err(|e| e.to_string())?;
        let a_dev = ctx.upload_pod(&a_in).map_err(|e| e.to_string())?;
        let b_dev = ctx.upload_pod(&b_in).map_err(|e| e.to_string())?;
        let dt_dev = ctx.upload_pod(&dt_bias).map_err(|e| e.to_string())?;
        let alog_dev = ctx.upload_pod(&a_log).map_err(|e| e.to_string())?;

        // Reference path: conv4_silu + gdn_recurrent_fp32
        let qkv_ref_dev = ctx.upload_pod(&qkv_init).map_err(|e| e.to_string())?;
        let cst_ref_dev = ctx.upload_pod(&conv_st_init).map_err(|e| e.to_string())?;
        let st_ref_dev = ctx.upload_pod(&st_init).map_err(|e| e.to_string())?;
        let y_ref_dev = ctx.alloc_zeroed(t_count * v_heads * head_dim * 2).map_err(|e| e.to_string())?;

        // Fused path: gdn_fused_frontend_bf16 + gdn_recurrent_fp32_prenorm
        let qkv_fused_dev = ctx.upload_pod(&qkv_init).map_err(|e| e.to_string())?;
        let cst_fused_dev = ctx.upload_pod(&conv_st_init).map_err(|e| e.to_string())?;
        let st_fused_dev = ctx.upload_pod(&st_init).map_err(|e| e.to_string())?;
        let decay_dev = ctx.alloc_zeroed(t_count * v_heads * 4).map_err(|e| e.to_string())?;
        let beta_dev = ctx.alloc_zeroed(t_count * v_heads * 4).map_err(|e| e.to_string())?;
        let y_fused_dev = ctx.alloc_zeroed(t_count * v_heads * head_dim * 2).map_err(|e| e.to_string())?;

        let conv_p = MslQwen4GdnConvParams {
            t_count: t_count as u32,
            d_tot: d_tot as u32,
            write_in_place: 1,
            _pad0: 0,
        };
        let fe_p = MslQwen4GdnFrontendParams {
            t_count: t_count as u32,
            qk_heads: qk_heads as u32,
            v_heads: v_heads as u32,
            head_dim: head_dim as u32,
            write_in_place: 1,
            _pad0: 0,
        };
        let rec_p = MslQwen4GdnRecParams {
            t_count: t_count as u32,
            qk_heads: qk_heads as u32,
            v_heads: v_heads as u32,
            head_dim: head_dim as u32,
            write_in_place: 1,
            tiled_heads: 0,
        };

        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.gdn_conv4_silu);
            enc.set_buffer(0, &qkv_ref_dev, 0);
            enc.set_buffer(1, &conv_w_dev, 0);
            enc.set_buffer(2, &cst_ref_dev, 0);
            enc.set_bytes(3, &conv_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(d_tot.div_ceil(256)), MtlSize::grid_1d(256));

            enc.set_pipeline(&kernels.gdn_recurrent_fp32);
            enc.set_buffer(0, &qkv_ref_dev, 0);
            enc.set_buffer(1, &a_dev, 0);
            enc.set_buffer(2, &b_dev, 0);
            enc.set_buffer(3, &dt_dev, 0);
            enc.set_buffer(4, &alog_dev, 0);
            enc.set_buffer(5, &st_ref_dev, 0);
            enc.set_buffer(6, &y_ref_dev, 0);
            enc.set_bytes(7, &rec_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(v_heads, head_dim), MtlSize::grid_1d(32));

            enc.set_pipeline(&kernels.gdn_fused_frontend_bf16);
            enc.set_buffer(0, &qkv_fused_dev, 0);
            enc.set_buffer(1, &conv_w_dev, 0);
            enc.set_buffer(2, &cst_fused_dev, 0);
            enc.set_buffer(3, &a_dev, 0);
            enc.set_buffer(4, &b_dev, 0);
            enc.set_buffer(5, &dt_dev, 0);
            enc.set_buffer(6, &alog_dev, 0);
            enc.set_buffer(7, &decay_dev, 0);
            enc.set_buffer(8, &beta_dev, 0);
            enc.set_bytes(9, &fe_p);
            enc.dispatch_threadgroups(
                MtlSize::grid_1d(2 * qk_heads + v_heads),
                MtlSize::grid_1d(256),
            );

            enc.set_pipeline(&kernels.gdn_recurrent_fp32_prenorm);
            enc.set_buffer(0, &qkv_fused_dev, 0);
            enc.set_buffer(1, &decay_dev, 0);
            enc.set_buffer(2, &beta_dev, 0);
            enc.set_buffer(3, &st_fused_dev, 0);
            enc.set_buffer(4, &y_fused_dev, 0);
            enc.set_bytes(5, &rec_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(v_heads, head_dim), MtlSize::grid_1d(32));
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;

        let mut y_ref_u16 = vec![0u16; t_count * v_heads * head_dim];
        let mut y_fused_u16 = vec![0u16; t_count * v_heads * head_dim];
        y_ref_dev.read_pod(0, &mut y_ref_u16).map_err(|e| e.to_string())?;
        y_fused_dev.read_pod(0, &mut y_fused_u16).map_err(|e| e.to_string())?;
        let y_ref: Vec<f32> = y_ref_u16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let y_fused: Vec<f32> = y_fused_u16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        compare_vectors(&format!("gdn_fused_y(t={t_count})"), &y_fused, &y_ref, 0.9999, Some(0.02))?;

        let mut cst_ref_u16 = vec![0u16; 3 * d_tot];
        let mut cst_fused_u16 = vec![0u16; 3 * d_tot];
        cst_ref_dev.read_pod(0, &mut cst_ref_u16).map_err(|e| e.to_string())?;
        cst_fused_dev.read_pod(0, &mut cst_fused_u16).map_err(|e| e.to_string())?;
        let cst_ref: Vec<f32> = cst_ref_u16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let cst_fused: Vec<f32> = cst_fused_u16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        compare_vectors(
            &format!("gdn_fused_conv_state(t={t_count})"),
            &cst_fused,
            &cst_ref,
            0.99999,
            Some(1e-4),
        )?;

        let mut st_ref = vec![0.0f32; v_heads * head_dim * head_dim];
        let mut st_fused = vec![0.0f32; v_heads * head_dim * head_dim];
        st_ref_dev.read_pod(0, &mut st_ref).map_err(|e| e.to_string())?;
        st_fused_dev.read_pod(0, &mut st_fused).map_err(|e| e.to_string())?;
        compare_vectors(&format!("gdn_fused_state(t={t_count})"), &st_fused, &st_ref, 0.9999, Some(0.02))?;
    }

    // Subcheck B: ReplaySSM W=16 TreeWY verify (non-mutating) + partial GPU ring commit parity.
    {
        let gdn_lib = ctx
            .compile_library(&build_msl_qwen4_module())
            .map_err(|e| e.to_string())?;
        let conv_verify = gdn_lib
            .pipeline("qwen4_gdn_conv_verify_bf16")
            .map_err(|e| e.to_string())?;
        let tree_wy = gdn_lib
            .pipeline("qwen4_gdn_tree_wy_verify_fp32")
            .map_err(|e| e.to_string())?;
        let ring_commit = gdn_lib
            .pipeline("qwen4_gdn_ring_commit_fp32")
            .map_err(|e| e.to_string())?;
        let conv_commit = gdn_lib
            .pipeline("qwen4_gdn_conv_ring_commit_bf16")
            .map_err(|e| e.to_string())?;

        let verify_t = 7usize;
        let commit_steps = 4usize;
        let ring_cap = 16usize;
        let qkv_init = make_bf16_vec(verify_t * d_tot, 9701, 0.35);
        let conv_w = make_f32_vec(d_tot * 4, 9702, 0.25, 0.05);
        let conv_st_init = make_bf16_vec(3 * d_tot, 9703, 0.25);
        let a_in = make_bf16_vec(verify_t * v_heads, 9704, 0.3);
        let b_in = make_bf16_vec(verify_t * v_heads, 9705, 0.35);
        let dt_bias = make_f32_vec(v_heads, 9706, 0.15, 0.1);
        let a_log = make_f32_vec(v_heads, 9707, 0.2, -1.2);
        let st_init = make_f32_vec(v_heads * head_dim * head_dim, 9708, 0.05, 0.01);

        let conv_w_dev = ctx.upload_pod(&conv_w).map_err(|e| e.to_string())?;
        let a_dev = ctx.upload_pod(&a_in).map_err(|e| e.to_string())?;
        let b_dev = ctx.upload_pod(&b_in).map_err(|e| e.to_string())?;
        let dt_dev = ctx.upload_pod(&dt_bias).map_err(|e| e.to_string())?;
        let alog_dev = ctx.upload_pod(&a_log).map_err(|e| e.to_string())?;

        let qkv_ref_dev = ctx.upload_pod(&qkv_init).map_err(|e| e.to_string())?;
        let cst_ref_dev = ctx.upload_pod(&conv_st_init).map_err(|e| e.to_string())?;
        let st_ref_dev = ctx.upload_pod(&st_init).map_err(|e| e.to_string())?;
        let y_ref_dev = ctx.alloc_zeroed(verify_t * v_heads * head_dim * 2).map_err(|e| e.to_string())?;

        let qkv_c4_dev = ctx.upload_pod(&qkv_init[..commit_steps * d_tot]).map_err(|e| e.to_string())?;
        let cst_c4_dev = ctx.upload_pod(&conv_st_init).map_err(|e| e.to_string())?;
        let st_c4_dev = ctx.upload_pod(&st_init).map_err(|e| e.to_string())?;
        let y_c4_dev = ctx.alloc_zeroed(commit_steps * v_heads * head_dim * 2).map_err(|e| e.to_string())?;

        let qkv_wy_dev = ctx.upload_pod(&qkv_init).map_err(|e| e.to_string())?;
        let cst_wy_dev = ctx.upload_pod(&conv_st_init).map_err(|e| e.to_string())?;
        let st_wy_dev = ctx.upload_pod(&st_init).map_err(|e| e.to_string())?;
        let y_wy_dev = ctx.alloc_zeroed(verify_t * v_heads * head_dim * 2).map_err(|e| e.to_string())?;
        let ring_qkv_dev = ctx.alloc_zeroed(ring_cap * d_tot * 2).map_err(|e| e.to_string())?;
        let ring_raw_dev = ctx.alloc_zeroed(ring_cap * d_tot * 2).map_err(|e| e.to_string())?;
        let ring_decay_dev = ctx.alloc_zeroed(ring_cap * v_heads * 4).map_err(|e| e.to_string())?;
        let ring_beta_dev = ctx.alloc_zeroed(ring_cap * v_heads * 4).map_err(|e| e.to_string())?;

        let vp = MslQwen4GdnRingVerifyParams {
            t_count: verify_t as u32,
            qk_heads: qk_heads as u32,
            v_heads: v_heads as u32,
            head_dim: head_dim as u32,
            d_tot: d_tot as u32,
            ring_head: 11,
            ring_cap: ring_cap as u32,
            tiled_heads: 0,
        };
        let cp = MslQwen4GdnRingCommitParams {
            commit_steps: commit_steps as u32,
            qk_heads: qk_heads as u32,
            v_heads: v_heads as u32,
            head_dim: head_dim as u32,
            d_tot: d_tot as u32,
            ring_head: 11,
            ring_cap: ring_cap as u32,
            tiled_heads: 0,
        };
        let conv_p7 = MslQwen4GdnConvParams { t_count: verify_t as u32, d_tot: d_tot as u32, write_in_place: 1, _pad0: 0 };
        let rec_p7 = MslQwen4GdnRecParams { t_count: verify_t as u32, qk_heads: qk_heads as u32, v_heads: v_heads as u32, head_dim: head_dim as u32, write_in_place: 1, tiled_heads: 0 };
        let conv_p4 = MslQwen4GdnConvParams { t_count: commit_steps as u32, d_tot: d_tot as u32, write_in_place: 1, _pad0: 0 };
        let rec_p4 = MslQwen4GdnRecParams { t_count: commit_steps as u32, qk_heads: qk_heads as u32, v_heads: v_heads as u32, head_dim: head_dim as u32, write_in_place: 1, tiled_heads: 0 };

        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.gdn_conv4_silu);
            enc.set_buffer(0, &qkv_ref_dev, 0);
            enc.set_buffer(1, &conv_w_dev, 0);
            enc.set_buffer(2, &cst_ref_dev, 0);
            enc.set_bytes(3, &conv_p7);
            enc.dispatch_threadgroups(MtlSize::grid_1d(d_tot.div_ceil(256)), MtlSize::grid_1d(256));

            enc.set_pipeline(&kernels.gdn_recurrent_fp32);
            enc.set_buffer(0, &qkv_ref_dev, 0);
            enc.set_buffer(1, &a_dev, 0);
            enc.set_buffer(2, &b_dev, 0);
            enc.set_buffer(3, &dt_dev, 0);
            enc.set_buffer(4, &alog_dev, 0);
            enc.set_buffer(5, &st_ref_dev, 0);
            enc.set_buffer(6, &y_ref_dev, 0);
            enc.set_bytes(7, &rec_p7);
            enc.dispatch_threadgroups(MtlSize::grid_2d(v_heads, head_dim), MtlSize::grid_1d(32));

            enc.set_pipeline(&kernels.gdn_conv4_silu);
            enc.set_buffer(0, &qkv_c4_dev, 0);
            enc.set_buffer(1, &conv_w_dev, 0);
            enc.set_buffer(2, &cst_c4_dev, 0);
            enc.set_bytes(3, &conv_p4);
            enc.dispatch_threadgroups(MtlSize::grid_1d(d_tot.div_ceil(256)), MtlSize::grid_1d(256));

            enc.set_pipeline(&kernels.gdn_recurrent_fp32);
            enc.set_buffer(0, &qkv_c4_dev, 0);
            enc.set_buffer(1, &a_dev, 0);
            enc.set_buffer(2, &b_dev, 0);
            enc.set_buffer(3, &dt_dev, 0);
            enc.set_buffer(4, &alog_dev, 0);
            enc.set_buffer(5, &st_c4_dev, 0);
            enc.set_buffer(6, &y_c4_dev, 0);
            enc.set_bytes(7, &rec_p4);
            enc.dispatch_threadgroups(MtlSize::grid_2d(v_heads, head_dim), MtlSize::grid_1d(32));

            enc.set_pipeline(&conv_verify);
            enc.set_buffer(0, &qkv_wy_dev, 0);
            enc.set_buffer(1, &conv_w_dev, 0);
            enc.set_buffer(2, &cst_wy_dev, 0);
            enc.set_buffer(3, &ring_raw_dev, 0);
            enc.set_bytes(4, &vp);
            enc.dispatch_threadgroups(MtlSize::grid_1d(d_tot.div_ceil(256)), MtlSize::grid_1d(256));

            enc.set_pipeline(&tree_wy);
            enc.set_buffer(0, &qkv_wy_dev, 0);
            enc.set_buffer(1, &a_dev, 0);
            enc.set_buffer(2, &b_dev, 0);
            enc.set_buffer(3, &dt_dev, 0);
            enc.set_buffer(4, &alog_dev, 0);
            enc.set_buffer(5, &st_wy_dev, 0);
            enc.set_buffer(6, &y_wy_dev, 0);
            enc.set_buffer(7, &ring_qkv_dev, 0);
            enc.set_buffer(8, &ring_decay_dev, 0);
            enc.set_buffer(9, &ring_beta_dev, 0);
            enc.set_bytes(10, &vp);
            enc.dispatch_threadgroups(MtlSize::grid_2d(v_heads, head_dim.div_ceil(4)), MtlSize::new(32, 4, 1));
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;

        let mut cst_after_v = vec![0u16; 3 * d_tot];
        let mut st_after_v = vec![0.0f32; v_heads * head_dim * head_dim];
        cst_wy_dev.read_pod(0, &mut cst_after_v).map_err(|e| e.to_string())?;
        st_wy_dev.read_pod(0, &mut st_after_v).map_err(|e| e.to_string())?;
        if cst_after_v != conv_st_init {
            return Err("TreeWY verify mutated conv_state prematurely".into());
        }
        if st_after_v != st_init {
            return Err("TreeWY verify mutated s_state prematurely".into());
        }
        let mut y_ref_u16 = vec![0u16; verify_t * v_heads * head_dim];
        let mut y_wy_u16 = vec![0u16; verify_t * v_heads * head_dim];
        y_ref_dev.read_pod(0, &mut y_ref_u16).map_err(|e| e.to_string())?;
        y_wy_dev.read_pod(0, &mut y_wy_u16).map_err(|e| e.to_string())?;
        let y_ref_f: Vec<f32> = y_ref_u16.into_iter().map(bf16_bits_to_f32).collect();
        let y_wy_f: Vec<f32> = y_wy_u16.into_iter().map(bf16_bits_to_f32).collect();
        compare_vectors("qwen4_gdn_tree_wy_verify", &y_wy_f, &y_ref_f, 0.9999, Some(0.02))?;

        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&conv_commit);
            enc.set_buffer(0, &ring_raw_dev, 0);
            enc.set_buffer(1, &cst_wy_dev, 0);
            enc.set_bytes(2, &cp);
            enc.dispatch_threadgroups(MtlSize::grid_1d(d_tot.div_ceil(256)), MtlSize::grid_1d(256));

            enc.set_pipeline(&ring_commit);
            enc.set_buffer(0, &ring_qkv_dev, 0);
            enc.set_buffer(1, &ring_decay_dev, 0);
            enc.set_buffer(2, &ring_beta_dev, 0);
            enc.set_buffer(3, &st_wy_dev, 0);
            enc.set_bytes(4, &cp);
            enc.dispatch_threadgroups(MtlSize::grid_2d(v_heads, head_dim), MtlSize::grid_1d(32));
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;

        let mut cst_c4_u16 = vec![0u16; 3 * d_tot];
        let mut cst_wy_u16 = vec![0u16; 3 * d_tot];
        cst_c4_dev.read_pod(0, &mut cst_c4_u16).map_err(|e| e.to_string())?;
        cst_wy_dev.read_pod(0, &mut cst_wy_u16).map_err(|e| e.to_string())?;
        if cst_wy_u16 != cst_c4_u16 {
            return Err("qwen4_gdn_conv_ring_commit_bf16 mismatch vs conv4_silu(t=4)".into());
        }
        let mut st_c4_f = vec![0.0f32; v_heads * head_dim * head_dim];
        let mut st_wy_f = vec![0.0f32; v_heads * head_dim * head_dim];
        st_c4_dev.read_pod(0, &mut st_c4_f).map_err(|e| e.to_string())?;
        st_wy_dev.read_pod(0, &mut st_wy_f).map_err(|e| e.to_string())?;
        compare_vectors("qwen4_gdn_ring_commit_fp32", &st_wy_f, &st_c4_f, 0.9999, Some(0.02))?;
    }

    Ok(())
}

fn gated_linear_refs(
    x: &[f32],
    w_gated: &[f32],
    t_count: usize,
    rows: usize,
    cols: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut y_silu = vec![0.0f32; t_count * rows];
    let mut y_gelu = vec![0.0f32; t_count * rows];
    for t in 0..t_count {
        let xr = &x[t * cols..(t + 1) * cols];
        for r in 0..rows {
            let wg = &w_gated[r * cols..(r + 1) * cols];
            let wu = &w_gated[(r + rows) * cols..(r + rows + 1) * cols];
            let mut g = 0.0f32;
            let mut u = 0.0f32;
            for c in 0..cols {
                g += xr[c] * wg[c];
                u += xr[c] * wu[c];
            }
            let silu = g / (1.0 + (-g).exp());
            let inner = 0.797_884_6f32 * (g + 0.044_715f32 * g * g * g);
            let gelu = 0.5f32 * g * (1.0 + inner.tanh());
            y_silu[t * rows + r] = silu * u;
            y_gelu[t * rows + r] = gelu * u;
        }
    }
    (y_silu, y_gelu)
}

fn cell_gguf_native_parity() -> Result<(), String> {
    let ctx = MetalContext::open(0).map_err(|e| e.to_string())?;
    let kernels = MetalKernels::compile_and_load(&ctx).map_err(|e| e.to_string())?;

    let rows = 65usize;
    let total_rows = rows * 2;
    let cols = 512usize;
    let n_blk = cols / 256;
    let n_blk_q8 = cols / 32;

    let mut q4k_gated_bytes = vec![0u8; total_rows * n_blk * 144];
    let mut iq4_gated_bytes = vec![0u8; total_rows * n_blk * 136];
    let mut q5k_gated_bytes = vec![0u8; total_rows * n_blk * 176];
    let mut q6k_gated_bytes = vec![0u8; total_rows * n_blk * 210];
    let mut q8_0_gated_bytes = vec![0u8; total_rows * n_blk_q8 * 34];

    let mut rng = 0x517c_c1b7_2722_0a95u64;
    let mut next_u8 = || -> u8 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 56) as u8
    };
    let d_h: u16 = 0x2C00; // f16(0.0625) = 2^-4
    let dm_h: u16 = 0x2800; // f16(0.03125) = 2^-5

    for r in 0..total_rows {
        for b in 0..n_blk {
            let mut scales = [0u8; 12];
            for s in &mut scales {
                *s = next_u8();
            }
            let mut qs = [0u8; 128];
            for q in &mut qs {
                *q = next_u8();
            }
            let q4 = BlockQ4K {
                d: d_h,
                dmin: dm_h,
                scales,
                qs,
            };
            let q4_off = (r * n_blk + b) * 144;
            q4k_gated_bytes[q4_off..q4_off + 144].copy_from_slice(bytemuck::bytes_of(&q4));

            let iq4 = BlockIq4Xs {
                d: d_h,
                scales_h: u16::from(next_u8()) | (u16::from(next_u8()) << 8),
                scales_l: [next_u8(), next_u8(), next_u8(), next_u8()],
                qs,
            };
            let iq_off = (r * n_blk + b) * 136;
            iq4_gated_bytes[iq_off..iq_off + 136].copy_from_slice(bytemuck::bytes_of(&iq4));

            let mut qh5 = [0u8; 32];
            for h in &mut qh5 {
                *h = next_u8();
            }
            let q5 = BlockQ5K {
                d: d_h,
                dmin: dm_h,
                scales,
                qh: qh5,
                qs,
            };
            let q5_off = (r * n_blk + b) * 176;
            q5k_gated_bytes[q5_off..q5_off + 176].copy_from_slice(bytemuck::bytes_of(&q5));

            let mut qh6 = [0u8; 64];
            for h in &mut qh6 {
                *h = next_u8();
            }
            let mut sc6 = [0i8; 16];
            for s in &mut sc6 {
                *s = (next_u8() as i8) >> 2;
            }
            let q6 = BlockQ6K {
                ql: qs,
                qh: qh6,
                scales: sc6,
                d: d_h,
            };
            let q6_off = (r * n_blk + b) * 210;
            q6k_gated_bytes[q6_off..q6_off + 210].copy_from_slice(bytemuck::bytes_of(&q6));
        }

        for b in 0..n_blk_q8 {
            let mut qs8 = [0i8; 32];
            for q in &mut qs8 {
                *q = (next_u8() as i8) >> 1;
            }
            let q8 = BlockQ8_0 { d: d_h, qs: qs8 };
            let q8_off = (r * n_blk_q8 + b) * 34;
            q8_0_gated_bytes[q8_off..q8_off + 34].copy_from_slice(bytemuck::bytes_of(&q8));
        }
    }

    let shape_gated = [total_rows as u64, cols as u64];
    let w_q4k_gated_f32 = dequantize_tensor_to_f32(WeightFormat::Q4K, &q4k_gated_bytes, &shape_gated)
        .map_err(|e| e.to_string())?;
    let w_iq4_gated_f32 =
        dequantize_tensor_to_f32(WeightFormat::Iq4Xs, &iq4_gated_bytes, &shape_gated)
            .map_err(|e| e.to_string())?;
    let w_q5k_gated_f32 = dequantize_tensor_to_f32(WeightFormat::Q5K, &q5k_gated_bytes, &shape_gated)
        .map_err(|e| e.to_string())?;
    let w_q6k_gated_f32 = dequantize_tensor_to_f32(WeightFormat::Q6K, &q6k_gated_bytes, &shape_gated)
        .map_err(|e| e.to_string())?;
    let w_q8_0_gated_f32 =
        dequantize_tensor_to_f32(WeightFormat::Q8_0, &q8_0_gated_bytes, &shape_gated)
            .map_err(|e| e.to_string())?;

    struct GgufParityCase<'a> {
        label: &'a str,
        w_dev: danlu_quant::MetalBuffer,
        w_g_dev: danlu_quant::MetalBuffer,
        w_gated_f32: &'a [f32],
        gemv_pso: &'a danlu_quant::MetalPipeline,
        linear_pso: &'a danlu_quant::MetalPipeline,
        mma_pso: &'a danlu_quant::MetalPipeline,
        t4_ep0: Option<Vec<u16>>,
        t4_ep2: Option<Vec<u16>>,
    }

    let mut cases = [
        GgufParityCase {
            label: "gguf_q4k",
            w_dev: ctx
                .upload_bytes(&q4k_gated_bytes[..rows * n_blk * 144])
                .map_err(|e| e.to_string())?,
            w_g_dev: ctx.upload_bytes(&q4k_gated_bytes).map_err(|e| e.to_string())?,
            w_gated_f32: &w_q4k_gated_f32,
            gemv_pso: &kernels.gguf().gemv_q4k_t1_bf16,
            linear_pso: &kernels.gguf().linear_q4k_bf16,
            mma_pso: &kernels.gguf().gemm_mma_q4k,
            t4_ep0: None,
            t4_ep2: None,
        },
        GgufParityCase {
            label: "gguf_iq4xs",
            w_dev: ctx
                .upload_bytes(&iq4_gated_bytes[..rows * n_blk * 136])
                .map_err(|e| e.to_string())?,
            w_g_dev: ctx.upload_bytes(&iq4_gated_bytes).map_err(|e| e.to_string())?,
            w_gated_f32: &w_iq4_gated_f32,
            gemv_pso: &kernels.gguf().gemv_iq4xs_t1_bf16,
            linear_pso: &kernels.gguf().linear_iq4xs_bf16,
            mma_pso: &kernels.gguf().gemm_mma_iq4xs,
            t4_ep0: None,
            t4_ep2: None,
        },
        GgufParityCase {
            label: "gguf_q5k",
            w_dev: ctx
                .upload_bytes(&q5k_gated_bytes[..rows * n_blk * 176])
                .map_err(|e| e.to_string())?,
            w_g_dev: ctx.upload_bytes(&q5k_gated_bytes).map_err(|e| e.to_string())?,
            w_gated_f32: &w_q5k_gated_f32,
            gemv_pso: &kernels.gguf().gemv_q5k_t1_bf16,
            linear_pso: &kernels.gguf().linear_q5k_bf16,
            mma_pso: &kernels.gguf().gemm_mma_q5k,
            t4_ep0: None,
            t4_ep2: None,
        },
        GgufParityCase {
            label: "gguf_q6k",
            w_dev: ctx
                .upload_bytes(&q6k_gated_bytes[..rows * n_blk * 210])
                .map_err(|e| e.to_string())?,
            w_g_dev: ctx.upload_bytes(&q6k_gated_bytes).map_err(|e| e.to_string())?,
            w_gated_f32: &w_q6k_gated_f32,
            gemv_pso: &kernels.gguf().gemv_q6k_t1_bf16,
            linear_pso: &kernels.gguf().linear_q6k_bf16,
            mma_pso: &kernels.gguf().gemm_mma_q6k,
            t4_ep0: None,
            t4_ep2: None,
        },
        GgufParityCase {
            label: "gguf_q8_0",
            w_dev: ctx
                .upload_bytes(&q8_0_gated_bytes[..rows * n_blk_q8 * 34])
                .map_err(|e| e.to_string())?,
            w_g_dev: ctx.upload_bytes(&q8_0_gated_bytes).map_err(|e| e.to_string())?,
            w_gated_f32: &w_q8_0_gated_f32,
            gemv_pso: &kernels.gguf().gemv_q8_0_t1_bf16,
            linear_pso: &kernels.gguf().linear_q8_0_bf16,
            mma_pso: &kernels.gguf().gemm_mma_q8_0,
            t4_ep0: None,
            t4_ep2: None,
        },
    ];

    let mut x4_dev_saved = None;
    for t_count in [1usize, 4usize, 11usize, 16usize, 32usize, 47usize] {
        let x_u16 = make_bf16_vec(t_count * cols, 9800 + t_count as u64, 0.25);
        let x_f32: Vec<f32> = x_u16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let x_dev = ctx.upload_pod(&x_u16).map_err(|e| e.to_string())?;
        let min_cos = if t_count >= 16 { 0.999 } else { 0.9995 };

        for case in &mut cases {
            let y_ref = cpu_linear_ref(&x_f32, &case.w_gated_f32[..rows * cols], t_count, rows, cols);
            let (y_silu, y_gelu) =
                gated_linear_refs(&x_f32, case.w_gated_f32, t_count, rows, cols);

            for epilogue in [0u32, 1u32, 2u32, 3u32] {
                let out_bf16_dev = ctx.alloc_zeroed(t_count * rows * 2).map_err(|e| e.to_string())?;
                let out_f32_dev = ctx.alloc_zeroed(t_count * rows * 4).map_err(|e| e.to_string())?;
                let params = MslLinearParams {
                    t_count: t_count as u32,
                    rows: rows as u32,
                    cols: cols as u32,
                    epilogue,
                    use_hadamard: 0,
                    _pad0: 0,
                };
                let (pso, grid) = if t_count == 1 {
                    (case.gemv_pso, MtlSize::grid_1d(rows.div_ceil(4)))
                } else if t_count >= 16 {
                    (
                        case.mma_pso,
                        MtlSize::grid_2d(rows.div_ceil(32), t_count.div_ceil(32)),
                    )
                } else {
                    (
                        case.linear_pso,
                        MtlSize::grid_2d(rows.div_ceil(4), t_count.div_ceil(8)),
                    )
                };
                let w_buf = if epilogue >= 2 { &case.w_g_dev } else { &case.w_dev };

                let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
                {
                    let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                    enc.set_pipeline(pso);
                    enc.set_buffer(0, &x_dev, 0);
                    enc.set_buffer(1, w_buf, 0);
                    enc.set_buffer(2, &out_bf16_dev, 0);
                    enc.set_buffer(3, &out_f32_dev, 0);
                    enc.set_bytes(4, &params);
                    enc.set_buffer(5, w_buf, 0);
                    enc.dispatch_threadgroups(grid, MtlSize::grid_1d(128));
                    enc.end();
                }
                cmd.commit_and_wait().map_err(|e| e.to_string())?;

                let (got_f32, got_u16) = if epilogue == 1 {
                    let mut f = vec![0.0f32; t_count * rows];
                    out_f32_dev.read_pod(0, &mut f).map_err(|e| e.to_string())?;
                    (f, Vec::new())
                } else {
                    let mut u = vec![0u16; t_count * rows];
                    out_bf16_dev.read_pod(0, &mut u).map_err(|e| e.to_string())?;
                    let f = u.iter().copied().map(bf16_bits_to_f32).collect();
                    (f, u)
                };

                if t_count == 4 {
                    if epilogue == 0 {
                        case.t4_ep0 = Some(got_u16[..rows].to_vec());
                    } else if epilogue == 2 {
                        case.t4_ep2 = Some(got_u16[..rows].to_vec());
                    }
                }

                let exp = match epilogue {
                    2 => &y_silu,
                    3 => &y_gelu,
                    _ => &y_ref,
                };
                compare_vectors(
                    &format!("{}(t={t_count},epi={epilogue})", case.label),
                    &got_f32,
                    exp,
                    min_cos,
                    None,
                )?;
            }
        }

        if t_count == 4 {
            x4_dev_saved = Some(x_dev);
        }
    }

    // Verify token-0 bit-exact parity between t=1 GEMV and t=4 weight-reusing linear.
    let x4_dev = x4_dev_saved.ok_or_else(|| "missing t=4 input buffer".to_string())?;
    for case in &cases {
        for epilogue in [0u32, 2u32] {
            let out_bf = ctx.alloc_zeroed(rows * 2).map_err(|e| e.to_string())?;
            let dummy_f32 = ctx.alloc_zeroed(rows * 4).map_err(|e| e.to_string())?;
            let params = MslLinearParams {
                t_count: 1,
                rows: rows as u32,
                cols: cols as u32,
                epilogue,
                use_hadamard: 0,
                _pad0: 0,
            };
            let w_buf = if epilogue >= 2 { &case.w_g_dev } else { &case.w_dev };

            let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
            {
                let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                enc.set_pipeline(case.gemv_pso);
                enc.set_buffer(0, &x4_dev, 0);
                enc.set_buffer(1, w_buf, 0);
                enc.set_buffer(2, &out_bf, 0);
                enc.set_buffer(3, &dummy_f32, 0);
                enc.set_bytes(4, &params);
                enc.set_buffer(5, w_buf, 0);
                enc.dispatch_threadgroups(MtlSize::grid_1d(rows.div_ceil(4)), MtlSize::grid_1d(128));
                enc.end();
            }
            cmd.commit_and_wait().map_err(|e| e.to_string())?;

            let mut t1_u16 = vec![0u16; rows];
            out_bf.read_pod(0, &mut t1_u16).map_err(|e| e.to_string())?;
            let exp_t0 = if epilogue == 0 {
                case.t4_ep0.as_ref()
            } else {
                case.t4_ep2.as_ref()
            }
            .ok_or_else(|| format!("missing t=4 {} reference", case.label))?;
            if &t1_u16 != exp_t0 {
                return Err(format!(
                    "{} bit-exact t=1 vs t=4 token-0 mismatch at epi={epilogue}",
                    case.label
                ));
            }
        }
    }

    // Odd-block alignment & non-256-aligned Q8_0 (cols=96, 3 blocks) + 1-block Q6_K (cols=256, 210 B stride).
    {
        let odd_rows = 33usize;
        let q6_cols = 256usize;
        let mut q6_bytes = vec![0u8; odd_rows * 210];
        for r in 0..odd_rows {
            let mut ql = [0u8; 128];
            for q in &mut ql {
                *q = next_u8();
            }
            let mut qh = [0u8; 64];
            for h in &mut qh {
                *h = next_u8();
            }
            let mut sc = [0i8; 16];
            for s in &mut sc {
                *s = (next_u8() as i8) >> 2;
            }
            let blk = BlockQ6K { ql, qh, scales: sc, d: d_h };
            q6_bytes[r * 210..(r + 1) * 210].copy_from_slice(bytemuck::bytes_of(&blk));
        }
        let q6_f32 =
            dequantize_tensor_to_f32(WeightFormat::Q6K, &q6_bytes, &[odd_rows as u64, q6_cols as u64])
                .map_err(|e| e.to_string())?;
        let q6_dev = ctx.upload_bytes(&q6_bytes).map_err(|e| e.to_string())?;
        for t_cnt in [1usize, 4usize, 16usize] {
            let x_u = make_bf16_vec(t_cnt * q6_cols, 9910 + t_cnt as u64, 0.25);
            let x_f: Vec<f32> = x_u.iter().map(|&b| bf16_bits_to_f32(b)).collect();
            let x_d = ctx.upload_pod(&x_u).map_err(|e| e.to_string())?;
            let out_bf = ctx.alloc_zeroed(t_cnt * odd_rows * 2).map_err(|e| e.to_string())?;
            let out_f = ctx.alloc_zeroed(t_cnt * odd_rows * 4).map_err(|e| e.to_string())?;
            let p = MslLinearParams {
                t_count: t_cnt as u32,
                rows: odd_rows as u32,
                cols: q6_cols as u32,
                epilogue: 0,
                use_hadamard: 0,
                _pad0: 0,
            };
            let (pso, grid) = if t_cnt == 1 {
                (&kernels.gguf().gemv_q6k_t1_bf16, MtlSize::grid_1d(odd_rows.div_ceil(4)))
            } else if t_cnt >= 16 {
                (&kernels.gguf().gemm_mma_q6k, MtlSize::grid_2d(odd_rows.div_ceil(32), t_cnt.div_ceil(32)))
            } else {
                (&kernels.gguf().linear_q6k_bf16, MtlSize::grid_2d(odd_rows.div_ceil(4), t_cnt.div_ceil(8)))
            };
            let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
            {
                let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                enc.set_pipeline(pso);
                enc.set_buffer(0, &x_d, 0);
                enc.set_buffer(1, &q6_dev, 0);
                enc.set_buffer(2, &out_bf, 0);
                enc.set_buffer(3, &out_f, 0);
                enc.set_bytes(4, &p);
                enc.set_buffer(5, &q6_dev, 0);
                enc.dispatch_threadgroups(grid, MtlSize::grid_1d(128));
                enc.end();
            }
            cmd.commit_and_wait().map_err(|e| e.to_string())?;
            let mut got_u = vec![0u16; t_cnt * odd_rows];
            out_bf.read_pod(0, &mut got_u).map_err(|e| e.to_string())?;
            let got_f: Vec<f32> = got_u.into_iter().map(bf16_bits_to_f32).collect();
            let y_ref = cpu_linear_ref(&x_f, &q6_f32, t_cnt, odd_rows, q6_cols);
            compare_vectors(&format!("gguf_q6k_odd1blk(t={t_cnt})"), &got_f, &y_ref, 0.999, None)?;
        }

        let q8_cols = 96usize;
        let q8_blks = q8_cols / 32;
        let mut q8_bytes = vec![0u8; odd_rows * q8_blks * 34];
        for r in 0..odd_rows {
            for b in 0..q8_blks {
                let mut qs8 = [0i8; 32];
                for q in &mut qs8 {
                    *q = (next_u8() as i8) >> 1;
                }
                let blk = BlockQ8_0 { d: d_h, qs: qs8 };
                let off = (r * q8_blks + b) * 34;
                q8_bytes[off..off + 34].copy_from_slice(bytemuck::bytes_of(&blk));
            }
        }
        let q8_f32 =
            dequantize_tensor_to_f32(WeightFormat::Q8_0, &q8_bytes, &[odd_rows as u64, q8_cols as u64])
                .map_err(|e| e.to_string())?;
        let q8_dev = ctx.upload_bytes(&q8_bytes).map_err(|e| e.to_string())?;
        for t_cnt in [1usize, 4usize] {
            let x_u = make_bf16_vec(t_cnt * q8_cols, 9950 + t_cnt as u64, 0.25);
            let x_f: Vec<f32> = x_u.iter().map(|&b| bf16_bits_to_f32(b)).collect();
            let x_d = ctx.upload_pod(&x_u).map_err(|e| e.to_string())?;
            let out_bf = ctx.alloc_zeroed(t_cnt * odd_rows * 2).map_err(|e| e.to_string())?;
            let out_f = ctx.alloc_zeroed(t_cnt * odd_rows * 4).map_err(|e| e.to_string())?;
            let p = MslLinearParams {
                t_count: t_cnt as u32,
                rows: odd_rows as u32,
                cols: q8_cols as u32,
                epilogue: 0,
                use_hadamard: 0,
                _pad0: 0,
            };
            let (pso, grid) = if t_cnt == 1 {
                (&kernels.gguf().gemv_q8_0_t1_bf16, MtlSize::grid_1d(odd_rows.div_ceil(4)))
            } else {
                (&kernels.gguf().linear_q8_0_bf16, MtlSize::grid_2d(odd_rows.div_ceil(4), t_cnt.div_ceil(8)))
            };
            let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
            {
                let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                enc.set_pipeline(pso);
                enc.set_buffer(0, &x_d, 0);
                enc.set_buffer(1, &q8_dev, 0);
                enc.set_buffer(2, &out_bf, 0);
                enc.set_buffer(3, &out_f, 0);
                enc.set_bytes(4, &p);
                enc.set_buffer(5, &q8_dev, 0);
                enc.dispatch_threadgroups(grid, MtlSize::grid_1d(128));
                enc.end();
            }
            cmd.commit_and_wait().map_err(|e| e.to_string())?;
            let mut got_u = vec![0u16; t_cnt * odd_rows];
            out_bf.read_pod(0, &mut got_u).map_err(|e| e.to_string())?;
            let got_f: Vec<f32> = got_u.into_iter().map(bf16_bits_to_f32).collect();
            let y_ref = cpu_linear_ref(&x_f, &q8_f32, t_cnt, odd_rows, q8_cols);
            compare_vectors(&format!("gguf_q8_0_cols96(t={t_cnt})"), &got_f, &y_ref, 0.9995, None)?;
        }
    }

    // IQ4_NL (gemv, linear, gemm_mma, bit-exact token-0) + few-row MMA (T=5, Split-K) for Q4_K/Q5_K/Q6_K/Q8_0.
    {
        let iq_rows = 65usize;
        let iq_cols = 512usize;
        let iq_blks = iq_cols / 32;
        let mut iq_bytes = vec![0u8; 2 * iq_rows * iq_blks * 18];
        let mut rng_iq = 0x243f_6a88_85a3_08d3u64;
        for blk_idx in 0..(2 * iq_rows * iq_blks) {
            let mut qs = [0u8; 16];
            for b in &mut qs {
                rng_iq = rng_iq.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = (rng_iq >> 56) as u8;
            }
            let blk = BlockIq4Nl { d: 0x2C00, qs };
            let off = blk_idx * 18;
            iq_bytes[off..off + 2].copy_from_slice(&blk.d.to_le_bytes());
            iq_bytes[off + 2..off + 18].copy_from_slice(&blk.qs);
        }
        let iq_shape = [(2 * iq_rows) as u64, iq_cols as u64];
        let iq_f32 = dequantize_tensor_to_f32(WeightFormat::Iq4Nl, &iq_bytes, &iq_shape)
            .map_err(|e| e.to_string())?;
        let iq_dev = ctx.upload_bytes(&iq_bytes).map_err(|e| e.to_string())?;

        let mut iq_t4_ep0 = Vec::new();
        for t_cnt in [1usize, 4usize, 17usize] {
            if t_cnt == 17 && !ctx.info.supports_simdgroup_matrix {
                continue;
            }
            let x_b = make_bf16_vec(t_cnt * iq_cols, 4900 + t_cnt as u64, 0.2);
            let x_f: Vec<f32> = x_b.iter().copied().map(bf16_bits_to_f32).collect();
            let x_dev = ctx.upload_pod(&x_b).map_err(|e| e.to_string())?;
            let out_bf = ctx.alloc_zeroed(t_cnt * iq_rows * 2).map_err(|e| e.to_string())?;
            let out_f = ctx.alloc_zeroed(t_cnt * iq_rows * 4).map_err(|e| e.to_string())?;
            for ep in [0u32, 2u32] {
                let p = MslLinearParams {
                    t_count: t_cnt as u32,
                    rows: iq_rows as u32,
                    cols: iq_cols as u32,
                    epilogue: ep,
                    use_hadamard: 0,
                    _pad0: 0,
                };
                let (pso, grid) = if t_cnt == 1 {
                    (&kernels.gguf().gemv_iq4nl_t1_bf16, MtlSize::grid_1d(iq_rows.div_ceil(4)))
                } else if t_cnt >= 16 {
                    (&kernels.gguf().gemm_mma_iq4nl, MtlSize::grid_2d(iq_rows.div_ceil(32), t_cnt.div_ceil(32)))
                } else {
                    (&kernels.gguf().linear_iq4nl_bf16, MtlSize::grid_2d(iq_rows.div_ceil(4), t_cnt.div_ceil(8)))
                };
                let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
                {
                    let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                    enc.set_pipeline(pso);
                    enc.set_buffer(0, &x_dev, 0);
                    enc.set_buffer(1, &iq_dev, 0);
                    enc.set_buffer(2, &out_bf, 0);
                    enc.set_buffer(3, &out_f, 0);
                    enc.set_bytes(4, &p);
                    enc.set_buffer(5, &iq_dev, 0);
                    enc.dispatch_threadgroups(grid, MtlSize::grid_1d(128));
                    enc.end();
                }
                cmd.commit_and_wait().map_err(|e| e.to_string())?;
                let mut got_u = vec![0u16; t_cnt * iq_rows];
                out_bf.read_pod(0, &mut got_u).map_err(|e| e.to_string())?;
                if t_cnt == 4 && ep == 0 {
                    iq_t4_ep0 = got_u[..iq_rows].to_vec();
                } else if t_cnt == 1 && ep == 0 && !iq_t4_ep0.is_empty() {
                    let x4_b = make_bf16_vec(4 * iq_cols, 4904, 0.2);
                    let x4_dev = ctx.upload_pod(&x4_b).map_err(|e| e.to_string())?;
                    let out1 = ctx.alloc_zeroed(iq_rows * 2).map_err(|e| e.to_string())?;
                    let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
                    {
                        let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                        enc.set_pipeline(&kernels.gguf().gemv_iq4nl_t1_bf16);
                        enc.set_buffer(0, &x4_dev, 0);
                        enc.set_buffer(1, &iq_dev, 0);
                        enc.set_buffer(2, &out1, 0);
                        enc.set_buffer(3, &out_f, 0);
                        enc.set_bytes(4, &p);
                        enc.set_buffer(5, &iq_dev, 0);
                        enc.dispatch_threadgroups(MtlSize::grid_1d(iq_rows.div_ceil(4)), MtlSize::grid_1d(128));
                        enc.end();
                    }
                    cmd.commit_and_wait().map_err(|e| e.to_string())?;
                    let mut u1 = vec![0u16; iq_rows];
                    out1.read_pod(0, &mut u1).map_err(|e| e.to_string())?;
                    if u1 != iq_t4_ep0 {
                        return Err("IQ4_NL t=1 vs t=4 token-0 bit-exact mismatch".into());
                    }
                }
                let got_f: Vec<f32> = got_u.into_iter().map(bf16_bits_to_f32).collect();
                let exp = if ep == 0 {
                    cpu_linear_ref(&x_f, &iq_f32[..iq_rows * iq_cols], t_cnt, iq_rows, iq_cols)
                } else {
                    gated_linear_refs(&x_f, &iq_f32, t_cnt, iq_rows, iq_cols).0
                };
                compare_vectors(&format!("gguf_iq4nl(t={t_cnt},ep={ep})"), &got_f, &exp, 0.999, None)?;
            }
        }

        if ctx.info.supports_simdgroup_matrix {
            let few_t = 5usize;
            let x5_b = make_bf16_vec(few_t * cols, 4950, 0.2);
            let x5_f: Vec<f32> = x5_b.iter().copied().map(bf16_bits_to_f32).collect();
            let x5_dev = ctx.upload_pod(&x5_b).map_err(|e| e.to_string())?;
            let out_bf = ctx.alloc_zeroed(few_t * rows * 2).map_err(|e| e.to_string())?;
            let part_f32 = ctx.alloc_zeroed(2 * few_t * rows * 4).map_err(|e| e.to_string())?;
            let dummy_f = ctx.alloc_zeroed(16).map_err(|e| e.to_string())?;
            for (label, pso, w_dev, w_ref) in [
                ("q4k_few", &kernels.gguf().gemm_mma_few_q4k, &cases[0].w_dev, cases[0].w_gated_f32),
                ("q5k_few", &kernels.gguf().gemm_mma_few_q5k, &cases[2].w_dev, cases[2].w_gated_f32),
                ("q6k_few", &kernels.gguf().gemm_mma_few_q6k, &cases[3].w_dev, cases[3].w_gated_f32),
                ("q8_0_few", &kernels.gguf().gemm_mma_few_q8_0, &cases[4].w_dev, cases[4].w_gated_f32),
            ] {
                let p = MslLinearParams {
                    t_count: few_t as u32,
                    rows: rows as u32,
                    cols: cols as u32,
                    epilogue: 0,
                    use_hadamard: 0,
                    _pad0: 2,
                };
                let red_p = MslSplitKReduceParams {
                    t_count: few_t as u32,
                    rows: rows as u32,
                    k_splits: 2,
                    epilogue: 0,
                };
                let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
                {
                    let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                    enc.set_pipeline(pso);
                    enc.set_buffer(0, &x5_dev, 0);
                    enc.set_buffer(1, w_dev, 0);
                    enc.set_buffer(2, &out_bf, 0);
                    enc.set_buffer(3, &part_f32, 0);
                    enc.set_bytes(4, &p);
                    enc.set_buffer(5, w_dev, 0);
                    enc.dispatch_threadgroups(MtlSize::new(rows.div_ceil(32), 1, 2), MtlSize::grid_1d(128));

                    enc.set_pipeline(&kernels.splitk_reduce_bf16);
                    enc.set_buffer(0, &part_f32, 0);
                    enc.set_buffer(1, &out_bf, 0);
                    enc.set_buffer(2, &dummy_f, 0);
                    enc.set_bytes(3, &red_p);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(rows.div_ceil(256), few_t), MtlSize::grid_1d(256));
                    enc.end();
                }
                cmd.commit_and_wait().map_err(|e| e.to_string())?;
                let mut got_u = vec![0u16; few_t * rows];
                out_bf.read_pod(0, &mut got_u).map_err(|e| e.to_string())?;
                let got_f: Vec<f32> = got_u.into_iter().map(bf16_bits_to_f32).collect();
                let exp = cpu_linear_ref(&x5_f, &w_ref[..rows * cols], few_t, rows, cols);
                compare_vectors(label, &got_f, &exp, 0.999, None)?;
            }
        }
    }

    Ok(())
}

fn cell_mla_quest_parity() -> Result<(), String> {
    use danlu_ir::model::MlaConfig;
    use danlu_runtime::unified::mla::MlaLatentCache;
    use danlu_runtime::unified::quest::QuestPageIndex;
    use std::cmp::Ordering;

    let ctx = MetalContext::open(0).map_err(|e| e.to_string())?;
    let kernels = MetalKernels::compile_and_load(&ctx).map_err(|e| e.to_string())?;

    // Subcheck A: FlashMLA absorbed latent decode (absorb_q -> latent_decode -> project_v).
    {
        let num_heads = 4usize;
        let seq_len = 97usize;
        let d_nope = 32usize;
        let d_rope = 16usize;
        let d_kv_lora = 64usize;
        let d_v = 32usize;
        let mla_scale = 1.0f32 / ((d_nope + d_rope) as f32).sqrt();
        let stride = d_kv_lora + d_rope;

        let q_nope_u16 = make_bf16_vec(num_heads * d_nope, 7101, 0.35);
        let q_rope_u16 = make_bf16_vec(num_heads * d_rope, 7102, 0.35);
        let w_uk_u16 = make_bf16_vec(num_heads * d_nope * d_kv_lora, 7103, 0.25);
        let w_uv_u16 = make_bf16_vec(num_heads * d_v * d_kv_lora, 7104, 0.25);
        let latent_kv_u16 = make_bf16_vec(seq_len * stride, 7105, 0.3);

        let q_nope_f32: Vec<f32> = q_nope_u16.iter().copied().map(bf16_bits_to_f32).collect();
        let q_rope_f32: Vec<f32> = q_rope_u16.iter().copied().map(bf16_bits_to_f32).collect();
        let w_uk_f32: Vec<f32> = w_uk_u16.iter().copied().map(bf16_bits_to_f32).collect();
        let w_uv_f32: Vec<f32> = w_uv_u16.iter().copied().map(bf16_bits_to_f32).collect();
        let latent_f32: Vec<f32> = latent_kv_u16.iter().copied().map(bf16_bits_to_f32).collect();

        let cfg = MlaConfig {
            kv_lora_rank: d_kv_lora as u32,
            q_lora_rank: Some(d_kv_lora as u32),
            qk_nope_head_dim: d_nope as u32,
            qk_rope_head_dim: d_rope as u32,
            v_head_dim: d_v as u32,
        };
        let mut cache = MlaLatentCache::new(cfg, seq_len);
        for t in 0..seq_len {
            let row = &latent_f32[t * stride..(t + 1) * stride];
            cache.append(&row[..d_kv_lora], &row[d_kv_lora..]);
        }

        let mut mla_ref = Vec::with_capacity(num_heads * d_v);
        for h in 0..num_heads {
            let qn = &q_nope_f32[h * d_nope..(h + 1) * d_nope];
            let qp = &q_rope_f32[h * d_rope..(h + 1) * d_rope];
            let wuk = &w_uk_f32[h * d_nope * d_kv_lora..(h + 1) * d_nope * d_kv_lora];
            let wuv = &w_uv_f32[h * d_v * d_kv_lora..(h + 1) * d_v * d_kv_lora];
            mla_ref.extend_from_slice(&cache.decode_head_absorbed(qn, qp, wuk, wuv, mla_scale));
        }

        let q_nope_dev = ctx.upload_pod(&q_nope_u16).map_err(|e| e.to_string())?;
        let q_rope_dev = ctx.upload_pod(&q_rope_u16).map_err(|e| e.to_string())?;
        let w_uk_dev = ctx.upload_pod(&w_uk_u16).map_err(|e| e.to_string())?;
        let w_uv_dev = ctx.upload_pod(&w_uv_u16).map_err(|e| e.to_string())?;
        let latent_dev = ctx.upload_pod(&latent_kv_u16).map_err(|e| e.to_string())?;
        let q_abs_dev = ctx.alloc_zeroed(num_heads * d_kv_lora * 2).map_err(|e| e.to_string())?;
        let out_lat_dev = ctx.alloc_zeroed(num_heads * d_kv_lora * 4).map_err(|e| e.to_string())?;
        let out_v_dev = ctx.alloc_zeroed(num_heads * d_v * 2).map_err(|e| e.to_string())?;

        let mla_p = MslMlaParams {
            num_heads: num_heads as u32,
            seq_len: seq_len as u32,
            d_nope: d_nope as u32,
            d_rope: d_rope as u32,
            d_kv_lora: d_kv_lora as u32,
            d_v: d_v as u32,
            scale: mla_scale,
            _pad0: 0,
        };

        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.mla_quest().mla_absorb_q_bf16);
            enc.set_buffer(0, &q_nope_dev, 0);
            enc.set_buffer(1, &w_uk_dev, 0);
            enc.set_buffer(2, &q_abs_dev, 0);
            enc.set_bytes(3, &mla_p);
            enc.dispatch_threadgroups(
                MtlSize::grid_2d(d_kv_lora.div_ceil(128), num_heads),
                MtlSize::grid_1d(128),
            );

            enc.set_pipeline(&kernels.mla_quest().mla_latent_decode_bf16);
            enc.set_buffer(0, &q_abs_dev, 0);
            enc.set_buffer(1, &q_rope_dev, 0);
            enc.set_buffer(2, &latent_dev, 0);
            enc.set_buffer(3, &out_lat_dev, 0);
            enc.set_bytes(4, &mla_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(num_heads), MtlSize::grid_1d(128));

            enc.set_pipeline(&kernels.mla_quest().mla_project_v_bf16);
            enc.set_buffer(0, &out_lat_dev, 0);
            enc.set_buffer(1, &w_uv_dev, 0);
            enc.set_buffer(2, &out_v_dev, 0);
            enc.set_bytes(3, &mla_p);
            enc.dispatch_threadgroups(
                MtlSize::grid_2d(d_v.div_ceil(4), num_heads),
                MtlSize::grid_1d(128),
            );
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;

        let mut out_v_u16 = vec![0u16; num_heads * d_v];
        out_v_dev.read_pod(0, &mut out_v_u16).map_err(|e| e.to_string())?;
        let out_v_f32: Vec<f32> = out_v_u16.iter().copied().map(bf16_bits_to_f32).collect();
        compare_vectors("flash_mla_decode_bf16", &out_v_f32, &mla_ref, 0.999, Some(0.05))?;

        // Split-K FlashMLA parity vs CPU reference across 4 splits.
        let n_splits = 4usize;
        let part_o = ctx.alloc_zeroed(num_heads * n_splits * d_kv_lora * 4).map_err(|e| e.to_string())?;
        let part_m = ctx.alloc_zeroed(num_heads * n_splits * 4).map_err(|e| e.to_string())?;
        let part_l = ctx.alloc_zeroed(num_heads * n_splits * 4).map_err(|e| e.to_string())?;
        let out_lat_sk = ctx.alloc_zeroed(num_heads * d_kv_lora * 4).map_err(|e| e.to_string())?;
        let out_v_sk = ctx.alloc_zeroed(num_heads * d_v * 2).map_err(|e| e.to_string())?;
        let mla_sk_p = MslMlaParams {
            _pad0: n_splits as u32,
            ..mla_p
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.mla_quest().mla_latent_decode_splitk_stage1);
            enc.set_buffer(0, &q_abs_dev, 0);
            enc.set_buffer(1, &q_rope_dev, 0);
            enc.set_buffer(2, &latent_dev, 0);
            enc.set_buffer(3, &part_o, 0);
            enc.set_buffer(4, &part_m, 0);
            enc.set_buffer(5, &part_l, 0);
            enc.set_bytes(6, &mla_sk_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(num_heads, n_splits), MtlSize::grid_1d(256));

            enc.set_pipeline(&kernels.mla_quest().mla_latent_decode_splitk_reduce);
            enc.set_buffer(0, &part_o, 0);
            enc.set_buffer(1, &part_m, 0);
            enc.set_buffer(2, &part_l, 0);
            enc.set_buffer(3, &out_lat_sk, 0);
            enc.set_bytes(4, &mla_sk_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(num_heads), MtlSize::grid_1d(256));

            enc.set_pipeline(&kernels.mla_quest().mla_project_v_bf16);
            enc.set_buffer(0, &out_lat_sk, 0);
            enc.set_buffer(1, &w_uv_dev, 0);
            enc.set_buffer(2, &out_v_sk, 0);
            enc.set_bytes(3, &mla_p);
            enc.dispatch_threadgroups(
                MtlSize::grid_2d(d_v.div_ceil(4), num_heads),
                MtlSize::grid_1d(128),
            );
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut out_v_sk_u16 = vec![0u16; num_heads * d_v];
        out_v_sk.read_pod(0, &mut out_v_sk_u16).map_err(|e| e.to_string())?;
        let out_v_sk_f32: Vec<f32> = out_v_sk_u16.iter().copied().map(bf16_bits_to_f32).collect();
        compare_vectors("flash_mla_decode_splitk_bf16", &out_v_sk_f32, &mla_ref, 0.999, Some(0.05))?;
    }

    // Subcheck B & C: Quest page bounds + upper-bound scoring + needle recall + sparse paged GQA decode.
    {
        let num_pages = 16usize;
        let page_tokens = 64usize;
        let seq_len = 1000usize;
        let num_heads = 8usize;
        let num_kv_heads = 2usize;
        let head_dim = 64usize;
        let top_k_pages = 4usize;
        let gqa_ratio = num_heads / num_kv_heads;
        let quest_scale = 1.0f32 / (head_dim as f32).sqrt();

        // Permuted physical page table to validate non-identity page indirection.
        let page_table: [u32; 16] = [3, 11, 0, 14, 7, 2, 15, 9, 5, 13, 1, 10, 4, 12, 6, 8];

        let mut q_u16 = make_bf16_vec(num_heads * head_dim, 8101, 0.25);
        for h in 0..num_heads {
            for d in 0..16 {
                let v = bf16_bits_to_f32(q_u16[h * head_dim + d]) + 0.4;
                q_u16[h * head_dim + d] = f32_to_bf16_bits(v);
            }
        }
        let q_f32: Vec<f32> = q_u16.iter().copied().map(bf16_bits_to_f32).collect();

        // Populate k_pool and v_pool; plant strong needle key in logical page 9 at token 23,
        // and poison unused tail slots in partial page 15 to verify valid-token clamping.
        let pool_len = num_pages * num_kv_heads * page_tokens * head_dim;
        let mut k_pool_u16 = make_bf16_vec(pool_len, 8102, 0.12);
        let v_pool_u16 = make_bf16_vec(pool_len, 8103, 0.35);

        let needle_page = 9usize;
        let needle_tok = 23usize;
        let needle_phys = page_table[needle_page] as usize;
        for kv_h in 0..num_kv_heads {
            let base = ((needle_phys * num_kv_heads + kv_h) * page_tokens + needle_tok) * head_dim;
            for d in 0..16 {
                k_pool_u16[base + d] = f32_to_bf16_bits(2.0);
            }
            for d in 16..head_dim {
                k_pool_u16[base + d] = f32_to_bf16_bits(0.0);
            }
        }
        let last_phys = page_table[num_pages - 1] as usize;
        let valid_last = seq_len - (num_pages - 1) * page_tokens;
        for kv_h in 0..num_kv_heads {
            for tok in valid_last..page_tokens {
                let base = ((last_phys * num_kv_heads + kv_h) * page_tokens + tok) * head_dim;
                for d in 0..head_dim {
                    k_pool_u16[base + d] = f32_to_bf16_bits(50.0);
                }
            }
        }

        let k_pool_f32: Vec<f32> = k_pool_u16.iter().copied().map(bf16_bits_to_f32).collect();
        let v_pool_f32: Vec<f32> = v_pool_u16.iter().copied().map(bf16_bits_to_f32).collect();

        let mut quest_idx = QuestPageIndex::new(num_pages, num_kv_heads, head_dim);
        for (lp, &phys_u32) in page_table.iter().enumerate().take(num_pages) {
            let phys = phys_u32 as usize;
            let start_tok = lp * page_tokens;
            let valid = page_tokens.min(seq_len.saturating_sub(start_tok));
            for kv_h in 0..num_kv_heads {
                for tok in 0..valid {
                    let base = ((phys * num_kv_heads + kv_h) * page_tokens + tok) * head_dim;
                    quest_idx.observe_key(lp as u32, kv_h, &k_pool_f32[base..base + head_dim]);
                }
            }
        }

        let mut scores_ref = vec![0.0f32; num_heads * num_pages];
        for h in 0..num_heads {
            let kv_h = h / gqa_ratio;
            let q_h = &q_f32[h * head_dim..(h + 1) * head_dim];
            for lp in 0..num_pages {
                scores_ref[h * num_pages + lp] = quest_idx.upper_bound_score(lp as u32, kv_h, q_h);
            }
        }

        let q_dev = ctx.upload_pod(&q_u16).map_err(|e| e.to_string())?;
        let k_pool_dev = ctx.upload_pod(&k_pool_u16).map_err(|e| e.to_string())?;
        let v_pool_dev = ctx.upload_pod(&v_pool_u16).map_err(|e| e.to_string())?;
        let pt_dev = ctx.upload_pod(&page_table).map_err(|e| e.to_string())?;
        let k_min_dev = ctx
            .alloc_zeroed(num_pages * num_kv_heads * head_dim * 2)
            .map_err(|e| e.to_string())?;
        let k_max_dev = ctx
            .alloc_zeroed(num_pages * num_kv_heads * head_dim * 2)
            .map_err(|e| e.to_string())?;
        let scores_dev = ctx.alloc_zeroed(num_heads * num_pages * 4).map_err(|e| e.to_string())?;
        let out_dev = ctx.alloc_zeroed(num_heads * head_dim * 2).map_err(|e| e.to_string())?;

        let quest_p = MslQuestParams {
            num_heads: num_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            num_pages: num_pages as u32,
            seq_len: seq_len as u32,
            top_k_pages: top_k_pages as u32,
            page_tokens: page_tokens as u32,
            scale: quest_scale,
        };

        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.mla_quest().quest_update_page_bounds_bf16);
            enc.set_buffer(0, &k_pool_dev, 0);
            enc.set_buffer(1, &pt_dev, 0);
            enc.set_buffer(2, &k_min_dev, 0);
            enc.set_buffer(3, &k_max_dev, 0);
            enc.set_bytes(4, &quest_p);
            enc.dispatch_threadgroups(
                MtlSize::grid_3d(head_dim.div_ceil(64), num_kv_heads, num_pages),
                MtlSize::grid_1d(64),
            );

            enc.set_pipeline(&kernels.mla_quest().quest_score_pages_bf16);
            enc.set_buffer(0, &q_dev, 0);
            enc.set_buffer(1, &k_min_dev, 0);
            enc.set_buffer(2, &k_max_dev, 0);
            enc.set_buffer(3, &scores_dev, 0);
            enc.set_bytes(4, &quest_p);
            enc.dispatch_threadgroups(
                MtlSize::grid_2d(num_pages.div_ceil(4), num_heads),
                MtlSize::grid_1d(128),
            );
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;

        let mut scores_got = vec![0.0f32; num_heads * num_pages];
        scores_dev.read_pod(0, &mut scores_got).map_err(|e| e.to_string())?;
        compare_vectors("quest_score_pages_bf16", &scores_got, &scores_ref, 0.9999, Some(0.05))?;

        // Select top-4 pages per head (pin sink page 0 and recent page 15, plus top-2 middle pages)
        // and verify needle page 9 is recalled for every head.
        let mut selected_pages = vec![0u32; num_heads * top_k_pages];
        let logical_pages: Vec<u32> = (0..num_pages as u32).collect();
        for h in 0..num_heads {
            let kv_h = h / gqa_ratio;
            let q_h = &q_f32[h * head_dim..(h + 1) * head_dim];
            let oracle_chosen =
                quest_idx.select_critical_pages(&logical_pages, kv_h, q_h, top_k_pages, 1, 1);

            let head_scores = &scores_got[h * num_pages..(h + 1) * num_pages];
            let mut mid: Vec<(usize, f32)> = (1..num_pages - 1)
                .map(|p| (p, head_scores[p]))
                .collect();
            mid.sort_unstable_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            let mut chosen = vec![0u32, mid[0].0 as u32, mid[1].0 as u32, (num_pages - 1) as u32];
            chosen.sort_unstable();
            if !chosen.contains(&(needle_page as u32)) {
                return Err(format!(
                    "quest_score_pages_bf16(head={h}): needle page {needle_page} missing from top-{top_k_pages}: {chosen:?}"
                ));
            }
            if chosen != oracle_chosen {
                return Err(format!(
                    "quest_score_pages_bf16(head={h}): top-{top_k_pages} mismatch gpu={chosen:?} vs oracle={oracle_chosen:?}"
                ));
            }
            selected_pages[h * top_k_pages..(h + 1) * top_k_pages].copy_from_slice(&chosen);
        }

        let sel_dev = ctx.upload_pod(&selected_pages).map_err(|e| e.to_string())?;
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.mla_quest().paged_gqa_quest_decode_bf16);
            enc.set_buffer(0, &q_dev, 0);
            enc.set_buffer(1, &k_pool_dev, 0);
            enc.set_buffer(2, &v_pool_dev, 0);
            enc.set_buffer(3, &pt_dev, 0);
            enc.set_buffer(4, &sel_dev, 0);
            enc.set_buffer(5, &out_dev, 0);
            enc.set_bytes(6, &quest_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(num_heads), MtlSize::grid_1d(128));
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;

        // CPU sparse attention oracle over the exact 4 selected pages per head.
        let mut sparse_ref = vec![0.0f32; num_heads * head_dim];
        for h in 0..num_heads {
            let kv_h = h / gqa_ratio;
            let q_h = &q_f32[h * head_dim..(h + 1) * head_dim];
            let mut logits = Vec::new();
            let mut vals: Vec<&[f32]> = Vec::new();
            let mut max_l = f32::NEG_INFINITY;
            for s in 0..top_k_pages {
                let lp = selected_pages[h * top_k_pages + s] as usize;
                let phys = page_table[lp] as usize;
                let valid = page_tokens.min(seq_len.saturating_sub(lp * page_tokens));
                for tok in 0..valid {
                    let base = ((phys * num_kv_heads + kv_h) * page_tokens + tok) * head_dim;
                    let k_vec = &k_pool_f32[base..base + head_dim];
                    let v_vec = &v_pool_f32[base..base + head_dim];
                    let dot: f32 = q_h.iter().zip(k_vec.iter()).map(|(a, b)| a * b).sum();
                    let sc = dot * quest_scale;
                    max_l = max_l.max(sc);
                    logits.push(sc);
                    vals.push(v_vec);
                }
            }
            let exps: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            let out_h = &mut sparse_ref[h * head_dim..(h + 1) * head_dim];
            for (w, v_vec) in exps.iter().zip(vals.iter()) {
                let p = *w / sum_e;
                for d in 0..head_dim {
                    out_h[d] += p * v_vec[d];
                }
            }
        }

        let mut out_u16 = vec![0u16; num_heads * head_dim];
        out_dev.read_pod(0, &mut out_u16).map_err(|e| e.to_string())?;
        let out_f32: Vec<f32> = out_u16.iter().copied().map(bf16_bits_to_f32).collect();
        compare_vectors(
            "paged_gqa_quest_decode_bf16",
            &out_f32,
            &sparse_ref,
            0.999,
            Some(0.02),
        )?;
    }

    // Subcheck C: Quest unrotated-bounds incremental append + GQA-shared GPU Top-K selection.
    {
        let n_h = 8usize;
        let n_kv = 2usize;
        let hd = 64usize;
        let page_tokens = 16usize;
        let n_pages = 12usize;
        let k_unrot_bf16 = make_bf16_vec(n_pages * page_tokens * n_kv * hd, 9801, 0.35);
        let k_unrot_dev = ctx.upload_pod(&k_unrot_bf16).map_err(|e| e.to_string())?;
        let k_min_dev = ctx.alloc_zeroed(n_pages * n_kv * hd * 2).map_err(|e| e.to_string())?;
        let k_max_dev = ctx.alloc_zeroed(n_pages * n_kv * hd * 2).map_err(|e| e.to_string())?;
        let q_bf16 = make_bf16_vec(n_h * hd, 9802, 0.25);
        let q_dev = ctx.upload_pod(&q_bf16).map_err(|e| e.to_string())?;
        let scores_dev = ctx.alloc_zeroed(n_h * n_pages * 4).map_err(|e| e.to_string())?;
        let top_k = 5usize;
        let sel_dev = ctx.alloc_zeroed(n_h * top_k * 4).map_err(|e| e.to_string())?;

        let app_p = MslQuestParams {
            num_heads: n_h as u32,
            num_kv_heads: n_kv as u32,
            head_dim: hd as u32,
            num_pages: (n_pages * page_tokens) as u32,
            seq_len: 0,
            top_k_pages: top_k as u32,
            page_tokens: page_tokens as u32,
            scale: 1.0,
        };
        let sc_p = MslQuestParams {
            num_heads: n_h as u32,
            num_kv_heads: n_kv as u32,
            head_dim: hd as u32,
            num_pages: n_pages as u32,
            seq_len: (n_pages * page_tokens) as u32,
            top_k_pages: top_k as u32,
            page_tokens: page_tokens as u32,
            scale: 1.0,
        };
        let sel_p = MslQuestSelectParams {
            num_heads: n_h as u32,
            num_kv_heads: n_kv as u32,
            num_pages: n_pages as u32,
            top_k_pages: top_k as u32,
            pin_sink_pages: 1,
            pin_tail_pages: 2,
            _pad0: 0,
            _pad1: 0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.mla_quest().quest_append_unrotated_bounds_bf16);
            enc.set_buffer(0, &k_unrot_dev, 0);
            enc.set_buffer(1, &k_min_dev, 0);
            enc.set_buffer(2, &k_max_dev, 0);
            enc.set_bytes(3, &app_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(hd.div_ceil(64), n_kv), MtlSize::grid_1d(64));

            enc.set_pipeline(&kernels.mla_quest().quest_score_pages_bf16);
            enc.set_buffer(0, &q_dev, 0);
            enc.set_buffer(1, &k_min_dev, 0);
            enc.set_buffer(2, &k_max_dev, 0);
            enc.set_buffer(3, &scores_dev, 0);
            enc.set_bytes(4, &sc_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_pages.div_ceil(4), n_h), MtlSize::grid_1d(128));

            enc.set_pipeline(&kernels.mla_quest().quest_select_gqa_shared_pages);
            enc.set_buffer(0, &scores_dev, 0);
            enc.set_buffer(1, &sel_dev, 0);
            enc.set_bytes(2, &sel_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(n_kv), MtlSize::grid_1d(256));
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;

        let mut sel = vec![0u32; n_h * top_k];
        sel_dev.read_pod(0, &mut sel).map_err(|e| e.to_string())?;
        let gqa = n_h / n_kv;
        for kv_h in 0..n_kv {
            let grp0 = &sel[kv_h * gqa * top_k..(kv_h * gqa + 1) * top_k];
            if grp0[0] != 0 || !grp0.contains(&((n_pages - 2) as u32)) || !grp0.contains(&((n_pages - 1) as u32)) {
                return Err(format!("quest_select_gqa_shared_pages missing pinned sink/tail: {grp0:?}"));
            }
            for g in 1..gqa {
                let grp_g = &sel[(kv_h * gqa + g) * top_k..(kv_h * gqa + g + 1) * top_k];
                if grp_g != grp0 {
                    return Err("quest_select_gqa_shared_pages diverged within GQA group".into());
                }
            }
        }
    }

    // Subcheck D: Per-sequence SWA circular ring KV append + causal prefill + wraparound decode.
    {
        let n_h = 4usize;
        let n_kv = 2usize;
        let hd = 64usize;
        let gqa = n_h / n_kv;
        let win = 24usize;
        let ring_cap = win + 16;
        let pre_t = 30usize;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let q_pre_b = make_bf16_vec(pre_t * n_h * hd, 9811, 0.25);
        let k_pre_b = make_bf16_vec(pre_t * n_kv * hd, 9812, 0.25);
        let v_pre_b = make_bf16_vec(pre_t * n_kv * hd, 9813, 0.25);
        let inv_freq = vec![0.0f32; hd / 2];
        let dummy_b = ctx.alloc_zeroed(16).map_err(|e| e.to_string())?;
        let inv_dev = ctx.upload_pod(&inv_freq).map_err(|e| e.to_string())?;
        let q_dev = ctx.upload_pod(&q_pre_b).map_err(|e| e.to_string())?;
        let k_dev = ctx.upload_pod(&k_pre_b).map_err(|e| e.to_string())?;
        let v_dev = ctx.upload_pod(&v_pre_b).map_err(|e| e.to_string())?;
        let k_ring = ctx.alloc_zeroed(ring_cap * n_kv * hd * 2).map_err(|e| e.to_string())?;
        let v_ring = ctx.alloc_zeroed(ring_cap * n_kv * hd * 2).map_err(|e| e.to_string())?;
        let out_pre = ctx.alloc_zeroed(pre_t * n_h * hd * 2).map_err(|e| e.to_string())?;

        let qk_p = MslQkNormRopeTqParams {
            t_count: pre_t as u32,
            num_heads: n_h as u32,
            num_kv_heads: n_kv as u32,
            head_dim: hd as u32,
            rotary_dim: hd as u32,
            pos_start: 0,
            flags: 1,
            has_q_bias: 0,
            has_k_bias: 0,
            has_v_bias: 0,
            has_q_norm: 0,
            has_k_norm: 0,
            slot_id: ring_cap as u32,
            tq_bits: 0,
            eps: 1e-6,
            add_one: 0.0,
        };
        let swa_p = MslSdpa2PassParams {
            t_count: pre_t as u32,
            num_heads: n_h as u32,
            num_kv_heads: n_kv as u32,
            head_dim: hd as u32,
            pos_start: 0,
            sliding_window: win as u32,
            n_splits: ring_cap as u32,
            _pad0: 0,
            scale,
            softcap: 0.0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.mla_quest().swa_qk_norm_rope_ring_write_bf16);
            enc.set_buffer(0, &q_dev, 0);
            enc.set_buffer(1, &k_dev, 0);
            enc.set_buffer(2, &v_dev, 0);
            for slot in 3..=7 {
                enc.set_buffer(slot, &dummy_b, 0);
            }
            enc.set_buffer(8, &inv_dev, 0);
            enc.set_buffer(9, &k_ring, 0);
            enc.set_buffer(10, &v_ring, 0);
            enc.set_bytes(11, &qk_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_h + 2 * n_kv, pre_t), MtlSize::grid_1d(256));

            enc.set_pipeline(&kernels.mla_quest().paged_gqa_swa_ring_prefill);
            enc.set_buffer(0, &q_dev, 0);
            enc.set_buffer(1, &k_ring, 0);
            enc.set_buffer(2, &v_ring, 0);
            enc.set_buffer(3, &out_pre, 0);
            enc.set_bytes(4, &swa_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_h, pre_t), MtlSize::grid_1d(128));
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;

        let mut swa_u16 = vec![0u16; pre_t * n_h * hd];
        out_pre.read_pod(0, &mut swa_u16).map_err(|e| e.to_string())?;
        let swa_got: Vec<f32> = swa_u16.into_iter().map(bf16_bits_to_f32).collect();
        let q_f: Vec<f32> = q_pre_b.iter().copied().map(bf16_bits_to_f32).collect();
        let k_f: Vec<f32> = k_pre_b.iter().copied().map(bf16_bits_to_f32).collect();
        let v_f: Vec<f32> = v_pre_b.iter().copied().map(bf16_bits_to_f32).collect();
        let mut swa_ref = vec![0.0f32; pre_t * n_h * hd];
        for tq in 0..pre_t {
            let min_pos = (tq + 1).saturating_sub(win);
            for h in 0..n_h {
                let kvh = h / gqa;
                let qh = &q_f[(tq * n_h + h) * hd..(tq * n_h + h + 1) * hd];
                let mut sc = Vec::with_capacity(tq - min_pos + 1);
                let mut mx = f32::NEG_INFINITY;
                for kp in min_pos..=tq {
                    let k_off = (kp * n_kv + kvh) * hd;
                    let dot: f32 = qh.iter().zip(&k_f[k_off..k_off + hd]).map(|(a, b)| a * b).sum();
                    let s = dot * scale;
                    mx = mx.max(s);
                    sc.push(s);
                }
                let exps: Vec<f32> = sc.iter().map(|&s| (s - mx).exp()).collect();
                let sum_e: f32 = exps.iter().sum();
                for (idx, kp) in (min_pos..=tq).enumerate() {
                    let w = exps[idx] / sum_e;
                    let v_off = (kp * n_kv + kvh) * hd;
                    for d in 0..hd {
                        swa_ref[(tq * n_h + h) * hd + d] += w * v_f[v_off + d];
                    }
                }
            }
        }
        compare_vectors("paged_gqa_swa_ring_prefill", &swa_got, &swa_ref, 0.999, Some(0.02))?;

        // Verify Split-K SWA ring decode matches last prefill position.
        let n_splits = 4usize;
        let part_o = ctx.alloc_zeroed(n_h * n_splits * hd * 4).map_err(|e| e.to_string())?;
        let part_m = ctx.alloc_zeroed(n_h * n_splits * 4).map_err(|e| e.to_string())?;
        let part_l = ctx.alloc_zeroed(n_h * n_splits * 4).map_err(|e| e.to_string())?;
        let out_sk = ctx.alloc_zeroed(n_h * hd * 2).map_err(|e| e.to_string())?;
        let q_last_b = q_pre_b[(pre_t - 1) * n_h * hd..pre_t * n_h * hd].to_vec();
        let q_last_dev = ctx.upload_pod(&q_last_b).map_err(|e| e.to_string())?;
        let ring_cap_u32 = ring_cap as u32;
        let swa_sk_p = MslSdpa2PassParams {
            t_count: 1,
            num_heads: n_h as u32,
            num_kv_heads: n_kv as u32,
            head_dim: hd as u32,
            pos_start: (pre_t - 1) as u32,
            sliding_window: win as u32,
            n_splits: n_splits as u32,
            _pad0: 0,
            scale,
            softcap: 0.0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.mla_quest().paged_gqa_swa_ring_decode_splitk_stage1);
            enc.set_buffer(0, &q_last_dev, 0);
            enc.set_buffer(1, &k_ring, 0);
            enc.set_buffer(2, &v_ring, 0);
            enc.set_buffer(3, &part_o, 0);
            enc.set_buffer(4, &part_m, 0);
            enc.set_buffer(5, &part_l, 0);
            enc.set_bytes(6, &swa_sk_p);
            enc.set_bytes(7, &ring_cap_u32);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_h, n_splits), MtlSize::grid_1d(256));

            enc.set_pipeline(&kernels.sdpa_vector_2pass_reduce);
            enc.set_buffer(0, &part_o, 0);
            enc.set_buffer(1, &part_m, 0);
            enc.set_buffer(2, &part_l, 0);
            enc.set_buffer(3, &out_sk, 0);
            enc.set_bytes(4, &swa_sk_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_h, 1), MtlSize::grid_1d(256));
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut sk_u16 = vec![0u16; n_h * hd];
        out_sk.read_pod(0, &mut sk_u16).map_err(|e| e.to_string())?;
        let sk_got: Vec<f32> = sk_u16.into_iter().map(bf16_bits_to_f32).collect();
        compare_vectors(
            "paged_gqa_swa_ring_decode_splitk",
            &sk_got,
            &swa_ref[(pre_t - 1) * n_h * hd..],
            0.999,
            Some(0.02),
        )?;
    }

    // Subcheck E: Multi-token FlashMLA causal prefill (split_q + kv_rope_append + absorb_q_batch + latent_prefill + project_v_batch).
    {
        let num_heads = 4usize;
        let t_cnt = 4usize;
        let start_pos = 3usize;
        let d_nope = 32usize;
        let d_rope = 16usize;
        let d_kv_lora = 64usize;
        let d_v = 32usize;
        let mla_scale = 1.0f32 / ((d_nope + d_rope) as f32).sqrt();

        let q_full_b = make_bf16_vec(t_cnt * num_heads * (d_nope + d_rope), 9821, 0.25);
        let kv_a_b = make_bf16_vec(t_cnt * (d_kv_lora + d_rope), 9822, 0.25);
        let kv_norm_w = make_f32_vec(d_kv_lora, 9823, 0.2, 1.0);
        let inv_freq = vec![0.0f32; d_rope / 2];
        let w_uk_b = make_bf16_vec(num_heads * d_nope * d_kv_lora, 9824, 0.15);
        let w_uv_b = make_bf16_vec(num_heads * d_v * d_kv_lora, 9825, 0.15);
        let latent_init_b = make_bf16_vec((start_pos + t_cnt) * (d_kv_lora + d_rope), 9826, 0.2);

        let q_full_dev = ctx.upload_pod(&q_full_b).map_err(|e| e.to_string())?;
        let kv_a_dev = ctx.upload_pod(&kv_a_b).map_err(|e| e.to_string())?;
        let kv_norm_dev = ctx.upload_pod(&kv_norm_w).map_err(|e| e.to_string())?;
        let inv_dev = ctx.upload_pod(&inv_freq).map_err(|e| e.to_string())?;
        let w_uk_dev = ctx.upload_pod(&w_uk_b).map_err(|e| e.to_string())?;
        let w_uv_dev = ctx.upload_pod(&w_uv_b).map_err(|e| e.to_string())?;
        let latent_dev = ctx.upload_pod(&latent_init_b).map_err(|e| e.to_string())?;
        let q_nope_dev = ctx.alloc_zeroed(t_cnt * num_heads * d_nope * 2).map_err(|e| e.to_string())?;
        let q_rope_dev = ctx.alloc_zeroed(t_cnt * num_heads * d_rope * 2).map_err(|e| e.to_string())?;
        let q_abs_dev = ctx.alloc_zeroed(t_cnt * num_heads * d_kv_lora * 2).map_err(|e| e.to_string())?;
        let out_lat_dev = ctx.alloc_zeroed(t_cnt * num_heads * d_kv_lora * 4).map_err(|e| e.to_string())?;
        let out_v_dev = ctx.alloc_zeroed(t_cnt * num_heads * d_v * 2).map_err(|e| e.to_string())?;

        let pre_p = MslMlaPrefillParams {
            t_count: t_cnt as u32,
            num_heads: num_heads as u32,
            start_pos: start_pos as u32,
            d_nope: d_nope as u32,
            d_rope: d_rope as u32,
            d_kv_lora: d_kv_lora as u32,
            d_v: d_v as u32,
            scale: mla_scale,
        };
        let app_p = MslMlaAppendParams {
            t_count: t_cnt as u32,
            num_heads: num_heads as u32,
            start_pos: start_pos as u32,
            d_nope: d_nope as u32,
            d_rope: d_rope as u32,
            d_kv_lora: d_kv_lora as u32,
            rotary_dim: d_rope as u32,
            rope_neox: 1,
            eps: 1e-6,
            _pad0: 0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.mla_quest().mla_split_q_bf16);
            enc.set_buffer(0, &q_full_dev, 0);
            enc.set_buffer(1, &q_nope_dev, 0);
            enc.set_buffer(2, &q_rope_dev, 0);
            enc.set_bytes(3, &pre_p);
            enc.dispatch_threadgroups(MtlSize::new((d_nope + d_rope).div_ceil(256), num_heads, t_cnt), MtlSize::grid_1d(256));

            enc.set_pipeline(&kernels.mla_quest().mla_kv_rope_append_bf16);
            enc.set_buffer(0, &kv_a_dev, 0);
            enc.set_buffer(1, &kv_norm_dev, 0);
            enc.set_buffer(2, &inv_dev, 0);
            enc.set_buffer(3, &q_rope_dev, 0);
            enc.set_buffer(4, &latent_dev, 0);
            enc.set_bytes(5, &app_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(t_cnt), MtlSize::grid_1d(256));

            enc.set_pipeline(&kernels.mla_quest().mla_absorb_q_batch_bf16);
            enc.set_buffer(0, &q_nope_dev, 0);
            enc.set_buffer(1, &w_uk_dev, 0);
            enc.set_buffer(2, &q_abs_dev, 0);
            enc.set_bytes(3, &pre_p);
            enc.dispatch_threadgroups(MtlSize::new(d_kv_lora.div_ceil(128), num_heads, t_cnt), MtlSize::grid_1d(128));

            enc.set_pipeline(&kernels.mla_quest().mla_latent_prefill_bf16);
            enc.set_buffer(0, &q_abs_dev, 0);
            enc.set_buffer(1, &q_rope_dev, 0);
            enc.set_buffer(2, &latent_dev, 0);
            enc.set_buffer(3, &out_lat_dev, 0);
            enc.set_bytes(4, &pre_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(num_heads, t_cnt), MtlSize::grid_1d(128));

            enc.set_pipeline(&kernels.mla_quest().mla_project_v_batch_bf16);
            enc.set_buffer(0, &out_lat_dev, 0);
            enc.set_buffer(1, &w_uv_dev, 0);
            enc.set_buffer(2, &out_v_dev, 0);
            enc.set_bytes(3, &pre_p);
            enc.dispatch_threadgroups(MtlSize::new(d_v.div_ceil(4), num_heads, t_cnt), MtlSize::grid_1d(128));
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;

        let mut out_v_u16 = vec![0u16; t_cnt * num_heads * d_v];
        out_v_dev.read_pod(0, &mut out_v_u16).map_err(|e| e.to_string())?;
        let out_v_got: Vec<f32> = out_v_u16.into_iter().map(bf16_bits_to_f32).collect();
        let mut lat_host_u16 = vec![0u16; (start_pos + t_cnt) * (d_kv_lora + d_rope)];
        latent_dev.read_pod(0, &mut lat_host_u16).map_err(|e| e.to_string())?;
        let lat_f: Vec<f32> = lat_host_u16.into_iter().map(bf16_bits_to_f32).collect();
        let qf_f: Vec<f32> = q_full_b.iter().copied().map(bf16_bits_to_f32).collect();
        let wuk_f: Vec<f32> = w_uk_b.iter().copied().map(bf16_bits_to_f32).collect();
        let wuv_f: Vec<f32> = w_uv_b.iter().copied().map(bf16_bits_to_f32).collect();

        let mut out_v_ref = vec![0.0f32; t_cnt * num_heads * d_v];
        let stride = d_kv_lora + d_rope;
        for tq in 0..t_cnt {
            for h in 0..num_heads {
                let q_base = (tq * num_heads + h) * (d_nope + d_rope);
                let q_nope = &qf_f[q_base..q_base + d_nope];
                let q_rope = &qf_f[q_base + d_nope..q_base + d_nope + d_rope];
                let mut q_abs = vec![0.0f32; d_kv_lora];
                for l in 0..d_kv_lora {
                    for d in 0..d_nope {
                        q_abs[l] += q_nope[d] * wuk_f[(h * d_nope + d) * d_kv_lora + l];
                    }
                }
                let k_end = start_pos + tq + 1;
                let mut sc = vec![0.0f32; k_end];
                let mut mx = f32::NEG_INFINITY;
                for kp in 0..k_end {
                    let c_kv = &lat_f[kp * stride..kp * stride + d_kv_lora];
                    let k_pe = &lat_f[kp * stride + d_kv_lora..(kp + 1) * stride];
                    let d1: f32 = q_abs.iter().zip(c_kv.iter()).map(|(a, b)| a * b).sum();
                    let d2: f32 = q_rope.iter().zip(k_pe.iter()).map(|(a, b)| a * b).sum();
                    sc[kp] = (d1 + d2) * mla_scale;
                    mx = mx.max(sc[kp]);
                }
                let exps: Vec<f32> = sc.iter().map(|&s| (s - mx).exp()).collect();
                let sum_e: f32 = exps.iter().sum();
                let mut lat_out = vec![0.0f32; d_kv_lora];
                for kp in 0..k_end {
                    let w = exps[kp] / sum_e;
                    let c_kv = &lat_f[kp * stride..kp * stride + d_kv_lora];
                    for l in 0..d_kv_lora {
                        lat_out[l] += w * c_kv[l];
                    }
                }
                let out_off = (tq * num_heads + h) * d_v;
                for v in 0..d_v {
                    let acc: f32 = lat_out
                        .iter()
                        .enumerate()
                        .map(|(l, &val)| val * wuv_f[(h * d_v + v) * d_kv_lora + l])
                        .sum();
                    out_v_ref[out_off + v] = acc;
                }
            }
        }
        compare_vectors("mla_multitoken_prefill", &out_v_got, &out_v_ref, 0.999, Some(0.02))?;
    }

    verify_tree_attn_and_spec_verify(&ctx, &kernels)?;

    Ok(())
}

fn pack_tree_masks(masks: &[u16], depths: &[u8]) -> ([u32; 8], [u32; 4]) {
    let mut mask_packed = [0u32; 8];
    let mut depth_packed = [0u32; 4];
    for (i, &m) in masks.iter().take(16).enumerate() {
        mask_packed[i >> 1] |= u32::from(m) << ((i & 1) * 16);
    }
    for (i, &d) in depths.iter().take(16).enumerate() {
        depth_packed[i >> 2] |= u32::from(d) << ((i & 3) * 8);
    }
    (mask_packed, depth_packed)
}

fn cpu_softmax_f32(logits: &[f32], inv_temp: f32) -> Vec<f32> {
    let mut mx = f32::NEG_INFINITY;
    for &x in logits {
        mx = mx.max(x * inv_temp);
    }
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &x in logits {
        let e = (x * inv_temp - mx).exp();
        sum += e;
        probs.push(e);
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for p in &mut probs {
            *p *= inv;
        }
    }
    probs
}

fn verify_tree_attn_and_spec_verify(ctx: &MetalContext, kernels: &MetalKernels) -> Result<(), String> {
    // 5-node branching tree: 0 (depth 0), 1->0 (d1), 2->0 (d1), 3->1 (d2), 4->2 (d2).
    let masks: [u16; 5] = [
        0b00001,
        0b00011,
        0b00101,
        0b01011,
        0b10101,
    ];
    let depths: [u8; 5] = [0, 1, 1, 2, 2];
    let (tree_mask_packed, tree_depth_packed) = pack_tree_masks(&masks, &depths);

    // 1. Paged GQA tree verification (`qk_norm_rope_tree_kv_append` + `paged_gqa_tree_verify`).
    {
        let n_h = 4usize;
        let n_kv = 2usize;
        let hd = 64usize;
        let gqa = n_h / n_kv;
        let pos_start = 62usize;
        let t_n = 5usize;
        let total_kv = pos_start + t_n;
        let page_tokens = 64usize;
        let n_pages = total_kv.div_ceil(page_tokens);
        let scale = 1.0f32 / (hd as f32).sqrt();

        let k_pre_b = make_bf16_vec(pos_start * n_kv * hd, 9901, 0.25);
        let v_pre_b = make_bf16_vec(pos_start * n_kv * hd, 9902, 0.25);
        let q_tree_b = make_bf16_vec(t_n * n_h * hd, 9903, 0.25);
        let k_tree_b = make_bf16_vec(t_n * n_kv * hd, 9904, 0.25);
        let v_tree_b = make_bf16_vec(t_n * n_kv * hd, 9905, 0.25);
        let q_norm_w = vec![1.0f32; hd];
        let k_norm_w = vec![1.0f32; hd];
        let inv_freq: Vec<f32> = (0..(hd / 2))
            .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / hd as f32))
            .collect();
        let page_table: Vec<u32> = (0..n_pages).map(|p| (n_pages - 1 - p) as u32).collect();

        let mut k_pool_init = vec![0u16; n_pages * n_kv * page_tokens * hd];
        let mut v_pool_init = vec![0u16; n_pages * n_kv * page_tokens * hd];
        for pos in 0..pos_start {
            let pid = page_table[pos / page_tokens] as usize;
            let p_off = pos % page_tokens;
            for kvh in 0..n_kv {
                let src_off = (pos * n_kv + kvh) * hd;
                let dst_off = (((pid * n_kv + kvh) * page_tokens) + p_off) * hd;
                k_pool_init[dst_off..dst_off + hd].copy_from_slice(&k_pre_b[src_off..src_off + hd]);
                v_pool_init[dst_off..dst_off + hd].copy_from_slice(&v_pre_b[src_off..src_off + hd]);
            }
        }

        let dummy_b = ctx.alloc_zeroed(16).map_err(|e| e.to_string())?;
        let q_dev = ctx.upload_pod(&q_tree_b).map_err(|e| e.to_string())?;
        let k_dev = ctx.upload_pod(&k_tree_b).map_err(|e| e.to_string())?;
        let v_dev = ctx.upload_pod(&v_tree_b).map_err(|e| e.to_string())?;
        let qn_dev = ctx.upload_pod(&q_norm_w).map_err(|e| e.to_string())?;
        let kn_dev = ctx.upload_pod(&k_norm_w).map_err(|e| e.to_string())?;
        let inv_dev = ctx.upload_pod(&inv_freq).map_err(|e| e.to_string())?;
        let pt_dev = ctx.upload_pod(&page_table).map_err(|e| e.to_string())?;
        let kp_dev = ctx.upload_pod(&k_pool_init).map_err(|e| e.to_string())?;
        let vp_dev = ctx.upload_pod(&v_pool_init).map_err(|e| e.to_string())?;
        let out_dev = ctx.alloc_zeroed(t_n * n_h * hd * 2).map_err(|e| e.to_string())?;

        let qk_p = MslQkNormRopeParams {
            t_count: t_n as u32,
            num_heads: n_h as u32,
            num_kv_heads: n_kv as u32,
            head_dim: hd as u32,
            rotary_dim: hd as u32,
            pos_start: pos_start as u32,
            flags: 1,
            has_q_bias: 0,
            has_k_bias: 0,
            has_v_bias: 0,
            has_q_norm: 1,
            has_k_norm: 1,
            eps: 1e-6,
            add_one: 0.0,
        };
        let tree_p = MslTreeAttnParams {
            t_count: t_n as u32,
            num_heads: n_h as u32,
            num_kv_heads: n_kv as u32,
            head_dim: hd as u32,
            pos_start: pos_start as u32,
            sliding_window: 0,
            scale,
            softcap: 0.0,
            tree_mask_packed,
            tree_depth_packed,
        };

        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.qk_norm_rope_tree_kv_append);
            enc.set_buffer(0, &q_dev, 0);
            enc.set_buffer(1, &k_dev, 0);
            enc.set_buffer(2, &v_dev, 0);
            enc.set_buffer(3, &dummy_b, 0);
            enc.set_buffer(4, &dummy_b, 0);
            enc.set_buffer(5, &dummy_b, 0);
            enc.set_buffer(6, &qn_dev, 0);
            enc.set_buffer(7, &kn_dev, 0);
            enc.set_buffer(8, &inv_dev, 0);
            enc.set_buffer(9, &pt_dev, 0);
            enc.set_buffer(10, &kp_dev, 0);
            enc.set_buffer(11, &vp_dev, 0);
            enc.set_bytes(12, &qk_p);
            enc.set_bytes(13, &tree_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_h + 2 * n_kv, t_n), MtlSize::grid_1d(256));

            enc.set_pipeline(&kernels.paged_gqa_tree_verify);
            enc.set_buffer(0, &q_dev, 0);
            enc.set_buffer(1, &kp_dev, 0);
            enc.set_buffer(2, &vp_dev, 0);
            enc.set_buffer(3, &pt_dev, 0);
            enc.set_buffer(4, &out_dev, 0);
            enc.set_bytes(5, &tree_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_h, t_n), MtlSize::grid_1d(256));
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;

        let mut q_rot_u16 = vec![0u16; t_n * n_h * hd];
        let mut kp_u16 = vec![0u16; n_pages * page_tokens * n_kv * hd];
        let mut vp_u16 = vec![0u16; n_pages * page_tokens * n_kv * hd];
        let mut out_u16 = vec![0u16; t_n * n_h * hd];
        q_dev.read_pod(0, &mut q_rot_u16).map_err(|e| e.to_string())?;
        kp_dev.read_pod(0, &mut kp_u16).map_err(|e| e.to_string())?;
        vp_dev.read_pod(0, &mut vp_u16).map_err(|e| e.to_string())?;
        out_dev.read_pod(0, &mut out_u16).map_err(|e| e.to_string())?;

        let out_got: Vec<f32> = out_u16.into_iter().map(bf16_bits_to_f32).collect();
        let mut out_ref = vec![0.0f32; t_n * n_h * hd];
        for (tq, &mask_q) in masks.iter().enumerate() {
            for h in 0..n_h {
                let kvh = h / gqa;
                let q_off = (tq * n_h + h) * hd;
                let q_vec: Vec<f32> = q_rot_u16[q_off..q_off + hd]
                    .iter()
                    .copied()
                    .map(bf16_bits_to_f32)
                    .collect();
                let mut valid_positions: Vec<usize> = (0..pos_start).collect();
                for tj in 0..t_n {
                    if ((mask_q >> tj) & 1) != 0 {
                        valid_positions.push(pos_start + tj);
                    }
                }
                let mut scores = Vec::with_capacity(valid_positions.len());
                for &kp in &valid_positions {
                    let pid = page_table[kp / page_tokens] as usize;
                    let p_off = kp % page_tokens;
                    let kv_off = (((pid * n_kv + kvh) * page_tokens) + p_off) * hd;
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q_vec[d] * bf16_bits_to_f32(kp_u16[kv_off + d]);
                    }
                    scores.push(dot * scale);
                }
                let probs = cpu_softmax_f32(&scores, 1.0);
                for (idx, &kp) in valid_positions.iter().enumerate() {
                    let pid = page_table[kp / page_tokens] as usize;
                    let p_off = kp % page_tokens;
                    let kv_off = (((pid * n_kv + kvh) * page_tokens) + p_off) * hd;
                    for d in 0..hd {
                        out_ref[q_off + d] += probs[idx] * bf16_bits_to_f32(vp_u16[kv_off + d]);
                    }
                }
            }
        }
        compare_vectors("paged_gqa_tree_verify", &out_got, &out_ref, 0.999, Some(0.02))?;
    }

    // 2. SWA circular ring tree verification (`swa_qk_norm_rope_tree_write_bf16` + `paged_gqa_swa_ring_tree_verify`).
    {
        let n_h = 4usize;
        let n_kv = 2usize;
        let hd = 64usize;
        let gqa = n_h / n_kv;
        let win = 4usize;
        let ring_cap = 16usize;
        let pos_start = 5usize;
        let t_n = 5usize;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let k_pre_b = make_bf16_vec(pos_start * n_kv * hd, 9911, 0.25);
        let v_pre_b = make_bf16_vec(pos_start * n_kv * hd, 9912, 0.25);
        let q_tree_b = make_bf16_vec(t_n * n_h * hd, 9913, 0.25);
        let k_tree_b = make_bf16_vec(t_n * n_kv * hd, 9914, 0.25);
        let v_tree_b = make_bf16_vec(t_n * n_kv * hd, 9915, 0.25);
        let inv_freq = vec![0.0f32; hd / 2];

        let mut k_ring_init = vec![0u16; ring_cap * n_kv * hd];
        let mut v_ring_init = vec![0u16; ring_cap * n_kv * hd];
        for kp in 0..pos_start {
            let rp = kp % ring_cap;
            for kvh in 0..n_kv {
                let src = (kp * n_kv + kvh) * hd;
                let dst = (rp * n_kv + kvh) * hd;
                k_ring_init[dst..dst + hd].copy_from_slice(&k_pre_b[src..src + hd]);
                v_ring_init[dst..dst + hd].copy_from_slice(&v_pre_b[src..src + hd]);
            }
        }

        let dummy_b = ctx.alloc_zeroed(16).map_err(|e| e.to_string())?;
        let q_dev = ctx.upload_pod(&q_tree_b).map_err(|e| e.to_string())?;
        let k_dev = ctx.upload_pod(&k_tree_b).map_err(|e| e.to_string())?;
        let v_dev = ctx.upload_pod(&v_tree_b).map_err(|e| e.to_string())?;
        let inv_dev = ctx.upload_pod(&inv_freq).map_err(|e| e.to_string())?;
        let kr_dev = ctx.upload_pod(&k_ring_init).map_err(|e| e.to_string())?;
        let vr_dev = ctx.upload_pod(&v_ring_init).map_err(|e| e.to_string())?;
        let out_dev = ctx.alloc_zeroed(t_n * n_h * hd * 2).map_err(|e| e.to_string())?;

        let qk_p = MslQkNormRopeTqParams {
            t_count: t_n as u32,
            num_heads: n_h as u32,
            num_kv_heads: n_kv as u32,
            head_dim: hd as u32,
            rotary_dim: hd as u32,
            pos_start: pos_start as u32,
            flags: 1,
            has_q_bias: 0,
            has_k_bias: 0,
            has_v_bias: 0,
            has_q_norm: 0,
            has_k_norm: 0,
            slot_id: ring_cap as u32,
            tq_bits: 0,
            eps: 1e-6,
            add_one: 0.0,
        };
        let tree_p = MslTreeAttnParams {
            t_count: t_n as u32,
            num_heads: n_h as u32,
            num_kv_heads: n_kv as u32,
            head_dim: hd as u32,
            pos_start: pos_start as u32,
            sliding_window: win as u32,
            scale,
            softcap: 0.0,
            tree_mask_packed,
            tree_depth_packed,
        };
        let ring_cap_u32 = ring_cap as u32;

        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.mla_quest().swa_qk_norm_rope_tree_write_bf16);
            enc.set_buffer(0, &q_dev, 0);
            enc.set_buffer(1, &k_dev, 0);
            enc.set_buffer(2, &v_dev, 0);
            for slot in 3..=7 {
                enc.set_buffer(slot, &dummy_b, 0);
            }
            enc.set_buffer(8, &inv_dev, 0);
            enc.set_buffer(9, &kr_dev, 0);
            enc.set_buffer(10, &vr_dev, 0);
            enc.set_bytes(11, &qk_p);
            enc.set_bytes(12, &tree_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_h + 2 * n_kv, t_n), MtlSize::grid_1d(256));

            enc.set_pipeline(&kernels.mla_quest().paged_gqa_swa_ring_tree_verify);
            enc.set_buffer(0, &q_dev, 0);
            enc.set_buffer(1, &kr_dev, 0);
            enc.set_buffer(2, &vr_dev, 0);
            enc.set_buffer(3, &out_dev, 0);
            enc.set_bytes(4, &tree_p);
            enc.set_bytes(5, &ring_cap_u32);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_h, t_n), MtlSize::grid_1d(128));
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;

        let mut kr_u16 = vec![0u16; ring_cap * n_kv * hd];
        let mut vr_u16 = vec![0u16; ring_cap * n_kv * hd];
        let mut out_u16 = vec![0u16; t_n * n_h * hd];
        kr_dev.read_pod(0, &mut kr_u16).map_err(|e| e.to_string())?;
        vr_dev.read_pod(0, &mut vr_u16).map_err(|e| e.to_string())?;
        out_dev.read_pod(0, &mut out_u16).map_err(|e| e.to_string())?;

        let out_got: Vec<f32> = out_u16.into_iter().map(bf16_bits_to_f32).collect();
        let mut out_ref = vec![0.0f32; t_n * n_h * hd];
        for tq in 0..t_n {
            let win_end = pos_start + depths[tq] as usize + 1;
            let min_pos = win_end.saturating_sub(win);
            for h in 0..n_h {
                let kvh = h / gqa;
                let q_off = (tq * n_h + h) * hd;
                let mut valid_positions = Vec::new();
                for kp in min_pos..pos_start {
                    valid_positions.push(kp);
                }
                for tj in 0..t_n {
                    if pos_start + tj >= min_pos && ((masks[tq] >> tj) & 1) != 0 {
                        valid_positions.push(pos_start + tj);
                    }
                }
                let mut scores = Vec::with_capacity(valid_positions.len());
                for &kp in &valid_positions {
                    let rp = kp % ring_cap;
                    let kv_off = (rp * n_kv + kvh) * hd;
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += bf16_bits_to_f32(q_tree_b[q_off + d])
                            * bf16_bits_to_f32(kr_u16[kv_off + d]);
                    }
                    scores.push(dot * scale);
                }
                let probs = cpu_softmax_f32(&scores, 1.0);
                for (idx, &kp) in valid_positions.iter().enumerate() {
                    let rp = kp % ring_cap;
                    let kv_off = (rp * n_kv + kvh) * hd;
                    for d in 0..hd {
                        out_ref[q_off + d] += probs[idx] * bf16_bits_to_f32(vr_u16[kv_off + d]);
                    }
                }
            }
        }
        compare_vectors("paged_gqa_swa_ring_tree_verify", &out_got, &out_ref, 0.999, Some(0.02))?;
    }

    // 3. MLA tree append + tree verify (`mla_kv_rope_tree_append_bf16` + `mla_latent_tree_verify_bf16`).
    {
        let num_heads = 2usize;
        let d_nope = 64usize;
        let d_rope = 32usize;
        let d_kv_lora = 128usize;
        let d_v = 64usize;
        let start_pos = 3usize;
        let t_n = 4usize;
        let mla_masks: [u16; 4] = [0b0001, 0b0011, 0b0101, 0b1011];
        let mla_depths: [u8; 4] = [0, 1, 1, 2];
        let (mla_mask_p, mla_depth_p) = pack_tree_masks(&mla_masks, &mla_depths);
        let mla_scale = 1.0f32 / ((d_nope + d_rope) as f32).sqrt();

        let q_full_b = make_bf16_vec(t_n * num_heads * (d_nope + d_rope), 9921, 0.2);
        let kv_a_b = make_bf16_vec(t_n * (d_kv_lora + d_rope), 9922, 0.2);
        let w_uk_b = make_bf16_vec(num_heads * d_nope * d_kv_lora, 9923, 0.15);
        let w_uv_b = make_bf16_vec(num_heads * d_v * d_kv_lora, 9924, 0.15);
        let kv_norm_w = vec![1.0f32; d_kv_lora];
        let inv_freq = vec![0.0f32; d_rope / 2];

        let mut latent_init = make_bf16_vec((start_pos + t_n) * (d_kv_lora + d_rope), 9925, 0.2);
        for v in &mut latent_init[start_pos * (d_kv_lora + d_rope)..] {
            *v = 0;
        }

        let q_full_dev = ctx.upload_pod(&q_full_b).map_err(|e| e.to_string())?;
        let kv_a_dev = ctx.upload_pod(&kv_a_b).map_err(|e| e.to_string())?;
        let w_uk_dev = ctx.upload_pod(&w_uk_b).map_err(|e| e.to_string())?;
        let w_uv_dev = ctx.upload_pod(&w_uv_b).map_err(|e| e.to_string())?;
        let kv_norm_dev = ctx.upload_pod(&kv_norm_w).map_err(|e| e.to_string())?;
        let inv_dev = ctx.upload_pod(&inv_freq).map_err(|e| e.to_string())?;
        let latent_dev = ctx.upload_pod(&latent_init).map_err(|e| e.to_string())?;

        let q_nope_dev = ctx.alloc_zeroed(t_n * num_heads * d_nope * 2).map_err(|e| e.to_string())?;
        let q_rope_dev = ctx.alloc_zeroed(t_n * num_heads * d_rope * 2).map_err(|e| e.to_string())?;
        let q_abs_dev = ctx.alloc_zeroed(t_n * num_heads * d_kv_lora * 2).map_err(|e| e.to_string())?;
        let out_lat_dev = ctx.alloc_zeroed(t_n * num_heads * d_kv_lora * 4).map_err(|e| e.to_string())?;
        let out_v_dev = ctx.alloc_zeroed(t_n * num_heads * d_v * 2).map_err(|e| e.to_string())?;

        let app_p = MslMlaAppendParams {
            t_count: t_n as u32,
            num_heads: num_heads as u32,
            start_pos: start_pos as u32,
            d_nope: d_nope as u32,
            d_rope: d_rope as u32,
            d_kv_lora: d_kv_lora as u32,
            rotary_dim: d_rope as u32,
            rope_neox: 0,
            eps: 1e-6,
            _pad0: 0,
        };
        let pre_p = MslMlaPrefillParams {
            t_count: t_n as u32,
            num_heads: num_heads as u32,
            start_pos: start_pos as u32,
            d_nope: d_nope as u32,
            d_rope: d_rope as u32,
            d_kv_lora: d_kv_lora as u32,
            d_v: d_v as u32,
            scale: mla_scale,
        };
        let mla_tree_p = MslTreeAttnParams {
            t_count: t_n as u32,
            num_heads: num_heads as u32,
            num_kv_heads: 1,
            head_dim: (d_kv_lora + d_rope) as u32,
            pos_start: start_pos as u32,
            sliding_window: 0,
            scale: mla_scale,
            softcap: 0.0,
            tree_mask_packed: mla_mask_p,
            tree_depth_packed: mla_depth_p,
        };

        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.mla_quest().mla_split_q_bf16);
            enc.set_buffer(0, &q_full_dev, 0);
            enc.set_buffer(1, &q_nope_dev, 0);
            enc.set_buffer(2, &q_rope_dev, 0);
            enc.set_bytes(3, &pre_p);
            enc.dispatch_threadgroups(
                MtlSize::new((d_nope + d_rope).div_ceil(256), num_heads, t_n),
                MtlSize::grid_1d(256),
            );

            enc.set_pipeline(&kernels.mla_quest().mla_absorb_q_batch_bf16);
            enc.set_buffer(0, &q_nope_dev, 0);
            enc.set_buffer(1, &w_uk_dev, 0);
            enc.set_buffer(2, &q_abs_dev, 0);
            enc.set_bytes(3, &pre_p);
            enc.dispatch_threadgroups(
                MtlSize::new(d_kv_lora.div_ceil(128), num_heads, t_n),
                MtlSize::grid_1d(128),
            );

            enc.set_pipeline(&kernels.mla_quest().mla_kv_rope_tree_append_bf16);
            enc.set_buffer(0, &kv_a_dev, 0);
            enc.set_buffer(1, &kv_norm_dev, 0);
            enc.set_buffer(2, &inv_dev, 0);
            enc.set_buffer(3, &q_rope_dev, 0);
            enc.set_buffer(4, &latent_dev, 0);
            enc.set_bytes(5, &app_p);
            enc.set_bytes(6, &mla_tree_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(t_n), MtlSize::grid_1d(256));

            enc.set_pipeline(&kernels.mla_quest().mla_latent_tree_verify_bf16);
            enc.set_buffer(0, &q_abs_dev, 0);
            enc.set_buffer(1, &q_rope_dev, 0);
            enc.set_buffer(2, &latent_dev, 0);
            enc.set_buffer(3, &out_lat_dev, 0);
            enc.set_bytes(4, &pre_p);
            enc.set_bytes(5, &mla_tree_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(num_heads, t_n), MtlSize::grid_1d(128));

            enc.set_pipeline(&kernels.mla_quest().mla_project_v_batch_bf16);
            enc.set_buffer(0, &out_lat_dev, 0);
            enc.set_buffer(1, &w_uv_dev, 0);
            enc.set_buffer(2, &out_v_dev, 0);
            enc.set_bytes(3, &pre_p);
            enc.dispatch_threadgroups(
                MtlSize::new(d_v.div_ceil(4), num_heads, t_n),
                MtlSize::grid_1d(128),
            );
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;

        let mut out_v_u16 = vec![0u16; t_n * num_heads * d_v];
        let mut lat_u16 = vec![0u16; (start_pos + t_n) * (d_kv_lora + d_rope)];
        out_v_dev.read_pod(0, &mut out_v_u16).map_err(|e| e.to_string())?;
        latent_dev.read_pod(0, &mut lat_u16).map_err(|e| e.to_string())?;

        let out_v_got: Vec<f32> = out_v_u16.into_iter().map(bf16_bits_to_f32).collect();
        let lat_f: Vec<f32> = lat_u16.into_iter().map(bf16_bits_to_f32).collect();
        let qf_f: Vec<f32> = q_full_b.iter().copied().map(bf16_bits_to_f32).collect();
        let wuk_f: Vec<f32> = w_uk_b.iter().copied().map(bf16_bits_to_f32).collect();
        let wuv_f: Vec<f32> = w_uv_b.iter().copied().map(bf16_bits_to_f32).collect();

        let mut out_v_ref = vec![0.0f32; t_n * num_heads * d_v];
        let stride = d_kv_lora + d_rope;
        for (tq, &mask_q) in mla_masks.iter().enumerate() {
            let mut valid_k: Vec<usize> = (0..start_pos).collect();
            for tj in 0..t_n {
                if ((mask_q >> tj) & 1) != 0 {
                    valid_k.push(start_pos + tj);
                }
            }
            for h in 0..num_heads {
                let q_base = (tq * num_heads + h) * (d_nope + d_rope);
                let q_nope = &qf_f[q_base..q_base + d_nope];
                let q_rope = &qf_f[q_base + d_nope..q_base + d_nope + d_rope];
                let mut q_abs = vec![0.0f32; d_kv_lora];
                for l in 0..d_kv_lora {
                    for d in 0..d_nope {
                        q_abs[l] += q_nope[d] * wuk_f[(h * d_nope + d) * d_kv_lora + l];
                    }
                }
                let mut scores = Vec::with_capacity(valid_k.len());
                for &kp in &valid_k {
                    let c_kv = &lat_f[kp * stride..kp * stride + d_kv_lora];
                    let k_pe = &lat_f[kp * stride + d_kv_lora..(kp + 1) * stride];
                    let d1: f32 = q_abs.iter().zip(c_kv.iter()).map(|(a, b)| a * b).sum();
                    let d2: f32 = q_rope.iter().zip(k_pe.iter()).map(|(a, b)| a * b).sum();
                    scores.push((d1 + d2) * mla_scale);
                }
                let probs = cpu_softmax_f32(&scores, 1.0);
                let mut lat_out = vec![0.0f32; d_kv_lora];
                for (idx, &kp) in valid_k.iter().enumerate() {
                    let c_kv = &lat_f[kp * stride..kp * stride + d_kv_lora];
                    for l in 0..d_kv_lora {
                        lat_out[l] += probs[idx] * c_kv[l];
                    }
                }
                let out_off = (tq * num_heads + h) * d_v;
                for v in 0..d_v {
                    out_v_ref[out_off + v] = lat_out
                        .iter()
                        .enumerate()
                        .map(|(l, &val)| val * wuv_f[(h * d_v + v) * d_kv_lora + l])
                        .sum();
                }
            }
        }
        compare_vectors("mla_latent_tree_verify_bf16", &out_v_got, &out_v_ref, 0.999, Some(0.02))?;
    }

    // 4. GPU `spec_verify_reject_sample` parity: greedy (`inv_temp=0`) and stochastic Leviathan (`inv_temp>0`).
    {
        let n_nodes = 4usize;
        let vocab = 640usize;
        let mut target_logits = vec![-2.0f32; n_nodes * vocab];
        let mut draft_logits = vec![-2.0f32; n_nodes * vocab];
        let draft_toks: Vec<u32> = vec![17, 305, 512, 88];
        let draft_probs = vec![0.4f32; n_nodes];

        for n in 0..n_nodes {
            for v in 0..vocab {
                let phase = ((n * 131 + v * 37) % 29) as f32 * 0.05;
                target_logits[n * vocab + v] = phase;
                draft_logits[n * vocab + v] = ((n * 73 + v * 19) % 23) as f32 * 0.04;
            }
        }
        // Node 0: draft token 17 matches target peak.
        target_logits[17] = 5.5;
        draft_logits[17] = 3.0;
        // Node 1: target prefers 420 over draft 305.
        target_logits[vocab + 420] = 4.2;
        draft_logits[vocab + 305] = 6.0;
        // Node 2: target peaks across multiple vocab tokens so residual rejection picks non-draft token cleanly.
        target_logits[2 * vocab + 100] = 3.5;
        target_logits[2 * vocab + 500] = 3.8;
        draft_logits[2 * vocab + 512] = 6.5;
        // Node 3: draft token 88 wins.
        target_logits[3 * vocab + 88] = 6.0;

        let t_dev = ctx.upload_pod(&target_logits).map_err(|e| e.to_string())?;
        let d_dev = ctx.upload_pod(&draft_logits).map_err(|e| e.to_string())?;
        let dtok_dev = ctx.upload_pod(&draft_toks).map_err(|e| e.to_string())?;
        let dprob_dev = ctx.upload_pod(&draft_probs).map_err(|e| e.to_string())?;
        let u_acc = vec![0.05f32, 0.99f32, 0.99f32, 0.1f32];
        let u_smp = vec![0.25f32, 0.62f32, 0.37f32, 0.50f32];
        let u_acc_dev = ctx.upload_pod(&u_acc).map_err(|e| e.to_string())?;
        let u_smp_dev = ctx.upload_pod(&u_smp).map_err(|e| e.to_string())?;
        let out_acc_dev = ctx.alloc_zeroed(n_nodes * 4).map_err(|e| e.to_string())?;
        let out_tok_dev = ctx.alloc_zeroed(n_nodes * 4).map_err(|e| e.to_string())?;

        // 4a. Greedy mode (`inv_temp = 0.0`).
        let greedy_p = MslSpecVerifyParams {
            n_nodes: n_nodes as u32,
            vocab: vocab as u32,
            inv_temp: 0.0,
            has_full_draft: 1,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.spec_verify_reject_sample);
            enc.set_buffer(0, &t_dev, 0);
            enc.set_buffer(1, &d_dev, 0);
            enc.set_buffer(2, &dtok_dev, 0);
            enc.set_buffer(3, &dprob_dev, 0);
            enc.set_buffer(4, &u_acc_dev, 0);
            enc.set_buffer(5, &u_smp_dev, 0);
            enc.set_buffer(6, &out_acc_dev, 0);
            enc.set_buffer(7, &out_tok_dev, 0);
            enc.set_bytes(8, &greedy_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(n_nodes), MtlSize::grid_1d(256));
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;

        let mut got_acc = vec![0u32; n_nodes];
        let mut got_tok = vec![0u32; n_nodes];
        out_acc_dev.read_pod(0, &mut got_acc).map_err(|e| e.to_string())?;
        out_tok_dev.read_pod(0, &mut got_tok).map_err(|e| e.to_string())?;
        let exp_greedy_tok = [17u32, 420u32, 500u32, 88u32];
        let exp_greedy_acc = [1u32, 0u32, 0u32, 1u32];
        if got_tok != exp_greedy_tok || got_acc != exp_greedy_acc {
            return Err(format!(
                "spec_verify_reject_sample greedy mismatch: tok={got_tok:?} acc={got_acc:?}, expected tok={exp_greedy_tok:?} acc={exp_greedy_acc:?}"
            ));
        }

        // 4b. Stochastic Leviathan rejection + normalized residual inverse-CDF (`inv_temp = 1.25`).
        let inv_temp = 1.25f32;
        let stoch_p = MslSpecVerifyParams {
            n_nodes: n_nodes as u32,
            vocab: vocab as u32,
            inv_temp,
            has_full_draft: 1,
        };
        let mut cmd2 = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd2.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.spec_verify_reject_sample);
            enc.set_buffer(0, &t_dev, 0);
            enc.set_buffer(1, &d_dev, 0);
            enc.set_buffer(2, &dtok_dev, 0);
            enc.set_buffer(3, &dprob_dev, 0);
            enc.set_buffer(4, &u_acc_dev, 0);
            enc.set_buffer(5, &u_smp_dev, 0);
            enc.set_buffer(6, &out_acc_dev, 0);
            enc.set_buffer(7, &out_tok_dev, 0);
            enc.set_bytes(8, &stoch_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(n_nodes), MtlSize::grid_1d(256));
            enc.end();
        }
        cmd2.commit_and_wait().map_err(|e| e.to_string())?;

        out_acc_dev.read_pod(0, &mut got_acc).map_err(|e| e.to_string())?;
        out_tok_dev.read_pod(0, &mut got_tok).map_err(|e| e.to_string())?;

        for n in 0..n_nodes {
            let p = cpu_softmax_f32(&target_logits[n * vocab..(n + 1) * vocab], inv_temp);
            let q = cpu_softmax_f32(&draft_logits[n * vocab..(n + 1) * vocab], inv_temp);
            let d_tok = draft_toks[n] as usize;
            let exp_acc = u32::from(u_acc[n] * q[d_tok] <= p[d_tok]);
            let exp_tok = if exp_acc == 1 {
                d_tok as u32
            } else {
                let res: Vec<f32> = p.iter().zip(q.iter()).map(|(&pv, &qv)| (pv - qv).max(0.0)).collect();
                let z_res: f32 = res.iter().sum();
                let target_u = u_smp[n].clamp(0.0, 0.999_999_94);
                let mut cdf = 0.0f32;
                let mut chosen = 0u32;
                for (v, &r) in res.iter().enumerate() {
                    if z_res > 1e-20 {
                        cdf += r / z_res;
                    } else {
                        cdf += p[v];
                    }
                    if r > 0.0 && cdf >= target_u {
                        chosen = v as u32;
                        break;
                    }
                }
                chosen
            };
            if got_acc[n] != exp_acc || got_tok[n] != exp_tok {
                return Err(format!(
                    "spec_verify_reject_sample stochastic node {n} mismatch: got=(acc={}, tok={}) vs cpu=(acc={}, tok={})",
                    got_acc[n], got_tok[n], exp_acc, exp_tok
                ));
            }
        }
    }

    Ok(())
}

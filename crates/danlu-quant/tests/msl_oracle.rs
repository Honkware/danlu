use danlu_quant::msl::{
    MslAttnParams, MslEmbedParams, MslExl3GatedParams, MslExl3LinearParams, MslExl3MoeParams,
    MslGgufGroupedMoeParams, MslLinearParams, MslLmHeadParams, MslMlaAppendParams, MslMlaParams,
    MslMlaPrefillParams, MslMoeFfnParams, MslMoeReduceParams, MslMoeRouteParams, MslNormParams,
    MslQkNormRopeParams, MslQkNormRopeTqParams, MslQuestParams, MslQuestSelectParams,
    MslQwen4EmbedParams, MslQwen4GdnConvParams, MslQwen4GdnFrontendParams, MslQwen4GdnOutNormParams,
    MslQwen4GdnRecParams, MslQwen4GdnRingCommitParams, MslQwen4GdnRingVerifyParams,
    MslQwen4GrDownParams, MslQwen4GrInjectParams, MslQwen4GrNormParams, MslQwen4GrUpParams,
    MslQwen4PleConvParams, MslQwen4PleDequantParams, MslQwen4PleGateParams, MslQwen4QsaAttnParams,
    MslQwen4QsaIdxParams, MslQwen4QsaMergeParams, MslQwen4QsaPrepParams, MslQwen4QsaTopkParams,
    MslSdpa2PassParams, MslSoftcapParams, MslSpecVerifyParams, MslSplitKReduceParams,
    MslTqAttnParams, MslTreeAttnParams, build_all_qwen4_msl_modules,
    build_all_unified_msl_modules, build_msl_nax_module, build_msl_qwen4_module,
};
use danlu_quant::{
    MetalContext, MetalEncodeQosGuard, current_thread_qos_class, metal_device_count,
    probe_metal_device,
};
use std::mem::{align_of, size_of};

fn check_balanced_delimiters(src: &str, name: &str) {
    let mut brace_depth = 0isize;
    let mut paren_depth = 0isize;
    for ch in src.chars() {
        match ch {
            '{' => brace_depth += 1,
            '}' => {
                brace_depth -= 1;
                assert!(brace_depth >= 0, "{name}: unmatched closing brace");
            }
            '(' => paren_depth += 1,
            ')' => {
                paren_depth -= 1;
                assert!(paren_depth >= 0, "{name}: unmatched closing paren");
            }
            _ => {}
        }
    }
    assert_eq!(brace_depth, 0, "{name}: unclosed braces ({brace_depth})");
    assert_eq!(paren_depth, 0, "{name}: unclosed parens ({paren_depth})");
}

#[test]
fn msl_unified_modules_emit_cleanly_and_expose_all_kernels() {
    let modules = build_all_unified_msl_modules();
    assert_eq!(modules.len(), 6);

    let expected = [
        (
            "msl_linear",
            vec![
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
            ],
        ),
        (
            "msl_gguf_native",
            vec![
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
            ],
        ),
        (
            "msl_exl3",
            vec![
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
            ],
        ),
        (
            "msl_transformer",
            vec![
                "embed_gather_scaled_bf16",
                "rmsnorm_bf16",
                "residual_add_rmsnorm_bf16",
                "post_norm_residual_pre_norm_bf16",
                "qk_norm_rope_paged_kv_append",
                "qk_norm_rope_paged_kv_append_batch",
                "qk_norm_rope_tree_kv_append",
                "paged_gqa_flash_decode",
                "paged_gqa_flash_decode_batch",
                "paged_gqa_prefill_causal",
                "paged_gqa_tree_verify",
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
            ],
        ),
        (
            "msl_moe_lmhead",
            vec![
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
            ],
        ),
        (
            "msl_mla_quest",
            vec![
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
            ],
        ),
    ];

    let mut total_kernels = 0usize;
    for ((mod_name, src), (exp_name, kernels)) in modules.iter().zip(expected.iter()) {
        assert_eq!(mod_name, exp_name);
        assert!(src.contains("#include <metal_stdlib>"));
        assert!(src.contains("using namespace metal;"));
        assert!(!src.contains("bfloat"), "{mod_name} must use ushort for BF16 portability");
        assert!(!src.contains("INFINITY"), "{mod_name} must use finite NEG_INF_SENTINEL");
        assert!(!src.contains("isnan("), "{mod_name} must not rely on isnan under fast-math");
        assert!(!src.contains("div_ceil"), "{mod_name} leaked Rust method syntax");
        check_balanced_delimiters(src, mod_name);

        for kernel in kernels {
            let decl = format!("kernel void {kernel}(");
            assert!(
                src.contains(&decl),
                "{mod_name} missing kernel declaration `{decl}`"
            );
            total_kernels += 1;
        }
    }
    assert!(total_kernels >= 129);

    let nax_src = build_msl_nax_module();
    assert!(nax_src.contains("#include <metal_stdlib>"));
    assert!(nax_src.contains("#include <metal_tensor>"));
    assert!(nax_src.contains("MPPTensorOpsMatMul2d.h"));
    assert!(nax_src.contains("kernel void gemm_nax_bf16("));
    check_balanced_delimiters(&nax_src, "msl_nax");
}

#[test]
fn msl_param_structs_match_four_byte_aligned_abi() {
    assert_eq!(align_of::<MslLinearParams>(), 4);
    assert_eq!(size_of::<MslLinearParams>(), 24);
    assert_eq!(align_of::<MslEmbedParams>(), 4);
    assert_eq!(size_of::<MslEmbedParams>(), 20);
    assert_eq!(align_of::<MslNormParams>(), 4);
    assert_eq!(size_of::<MslNormParams>(), 32);
    assert_eq!(align_of::<MslQkNormRopeParams>(), 4);
    assert_eq!(size_of::<MslQkNormRopeParams>(), 56);
    assert_eq!(align_of::<MslAttnParams>(), 4);
    assert_eq!(size_of::<MslAttnParams>(), 32);
    assert_eq!(align_of::<MslQkNormRopeTqParams>(), 4);
    assert_eq!(size_of::<MslQkNormRopeTqParams>(), 64);
    assert_eq!(align_of::<MslTqAttnParams>(), 4);
    assert_eq!(size_of::<MslTqAttnParams>(), 40);
    assert_eq!(align_of::<MslSoftcapParams>(), 4);
    assert_eq!(size_of::<MslSoftcapParams>(), 8);
    assert_eq!(align_of::<MslMoeRouteParams>(), 4);
    assert_eq!(size_of::<MslMoeRouteParams>(), 24);
    assert_eq!(align_of::<MslMoeFfnParams>(), 4);
    assert_eq!(size_of::<MslMoeFfnParams>(), 24);
    assert_eq!(align_of::<MslMoeReduceParams>(), 4);
    assert_eq!(size_of::<MslMoeReduceParams>(), 24);
    assert_eq!(align_of::<MslLmHeadParams>(), 4);
    assert_eq!(size_of::<MslLmHeadParams>(), 32);
    assert_eq!(align_of::<MslExl3LinearParams>(), 4);
    assert_eq!(size_of::<MslExl3LinearParams>(), 32);
    assert_eq!(align_of::<MslExl3GatedParams>(), 4);
    assert_eq!(size_of::<MslExl3GatedParams>(), 40);
    assert_eq!(align_of::<MslExl3MoeParams>(), 4);
    assert_eq!(size_of::<MslExl3MoeParams>(), 40);
    assert_eq!(align_of::<MslTreeAttnParams>(), 4);
    assert_eq!(size_of::<MslTreeAttnParams>(), 80);
    assert_eq!(align_of::<MslSpecVerifyParams>(), 4);
    assert_eq!(size_of::<MslSpecVerifyParams>(), 16);
    assert_eq!(align_of::<MslGgufGroupedMoeParams>(), 4);
    assert_eq!(size_of::<MslGgufGroupedMoeParams>(), 24);

    assert_eq!(align_of::<MslQwen4EmbedParams>(), 4);
    assert_eq!(size_of::<MslQwen4EmbedParams>(), 16);
    assert_eq!(align_of::<MslQwen4GrNormParams>(), 4);
    assert_eq!(size_of::<MslQwen4GrNormParams>(), 24);
    assert_eq!(align_of::<MslQwen4GrDownParams>(), 4);
    assert_eq!(size_of::<MslQwen4GrDownParams>(), 24);
    assert_eq!(align_of::<MslQwen4GrUpParams>(), 4);
    assert_eq!(size_of::<MslQwen4GrUpParams>(), 16);
    assert_eq!(align_of::<MslQwen4GrInjectParams>(), 4);
    assert_eq!(size_of::<MslQwen4GrInjectParams>(), 16);
    assert_eq!(align_of::<MslQwen4PleDequantParams>(), 4);
    assert_eq!(size_of::<MslQwen4PleDequantParams>(), 8);
    assert_eq!(align_of::<MslQwen4PleGateParams>(), 4);
    assert_eq!(size_of::<MslQwen4PleGateParams>(), 16);
    assert_eq!(align_of::<MslQwen4PleConvParams>(), 4);
    assert_eq!(size_of::<MslQwen4PleConvParams>(), 16);
    assert_eq!(align_of::<MslQwen4GdnConvParams>(), 4);
    assert_eq!(size_of::<MslQwen4GdnConvParams>(), 16);
    assert_eq!(align_of::<MslQwen4GdnFrontendParams>(), 4);
    assert_eq!(size_of::<MslQwen4GdnFrontendParams>(), 24);
    assert_eq!(align_of::<MslQwen4GdnRecParams>(), 4);
    assert_eq!(size_of::<MslQwen4GdnRecParams>(), 24);
    assert_eq!(align_of::<MslQwen4GdnOutNormParams>(), 4);
    assert_eq!(size_of::<MslQwen4GdnOutNormParams>(), 16);
    assert_eq!(align_of::<MslQwen4QsaPrepParams>(), 4);
    assert_eq!(size_of::<MslQwen4QsaPrepParams>(), 40);
    assert_eq!(align_of::<MslQwen4QsaIdxParams>(), 4);
    assert_eq!(size_of::<MslQwen4QsaIdxParams>(), 32);
    assert_eq!(align_of::<MslQwen4QsaTopkParams>(), 4);
    assert_eq!(size_of::<MslQwen4QsaTopkParams>(), 16);
    assert_eq!(align_of::<MslQwen4QsaAttnParams>(), 4);
    assert_eq!(size_of::<MslQwen4QsaAttnParams>(), 40);
    assert_eq!(align_of::<MslQwen4QsaMergeParams>(), 4);
    assert_eq!(size_of::<MslQwen4QsaMergeParams>(), 16);
    assert_eq!(align_of::<MslMlaParams>(), 4);
    assert_eq!(size_of::<MslMlaParams>(), 32);
    assert_eq!(align_of::<MslQuestParams>(), 4);
    assert_eq!(size_of::<MslQuestParams>(), 32);
    assert_eq!(align_of::<MslSplitKReduceParams>(), 4);
    assert_eq!(size_of::<MslSplitKReduceParams>(), 16);
    assert_eq!(align_of::<MslSdpa2PassParams>(), 4);
    assert_eq!(size_of::<MslSdpa2PassParams>(), 40);
    assert_eq!(align_of::<MslQwen4GdnRingVerifyParams>(), 4);
    assert_eq!(size_of::<MslQwen4GdnRingVerifyParams>(), 32);
    assert_eq!(align_of::<MslQwen4GdnRingCommitParams>(), 4);
    assert_eq!(size_of::<MslQwen4GdnRingCommitParams>(), 32);
    assert_eq!(align_of::<MslQuestSelectParams>(), 4);
    assert_eq!(size_of::<MslQuestSelectParams>(), 32);
    assert_eq!(align_of::<MslMlaPrefillParams>(), 4);
    assert_eq!(size_of::<MslMlaPrefillParams>(), 32);
    assert_eq!(align_of::<MslMlaAppendParams>(), 4);
    assert_eq!(size_of::<MslMlaAppendParams>(), 40);
}

#[test]
fn qwen4_msl_module_matches_static_oracle_and_exports_all_kernels() {
    let qwen4_src = build_msl_qwen4_module();
    let expected_kernels = [
        "qwen4_embed_gather_4stream",
        "qwen4_gr_norm_grouped",
        "qwen4_gr_down_silu_inject_bf16",
        "qwen4_gr_down_silu_inject_fp8",
        "qwen4_gr_up_mix_reduce_bf16",
        "qwen4_gr_up_mix_reduce_fp8",
        "qwen4_gr_residual_inject",
        "qwen4_moe_shared_gr_finalize",
        "qwen4_ple_dequant_fp8",
        "qwen4_ple_gate_gv_conv_norm",
        "qwen4_ple_dilated_conv_inject",
        "qwen4_gdn_conv4_silu",
        "qwen4_gdn_recurrent_fp32",
        "qwen4_gdn_fused_frontend_bf16",
        "qwen4_gdn_recurrent_fp32_prenorm",
        "qwen4_gdn_out_norm_sigmoid",
        "qwen4_gdn_out_norm_silu",
        "qwen4_gdn_tree_wy_verify_fp32",
        "qwen4_gdn_ring_commit_fp32",
        "qwen4_gdn_conv_ring_commit_bf16",
        "qwen4_gdn_conv_verify_bf16",
        "qwen4_qsa_qk_norm_rope_kv_append",
        "qwen4_qsa_indexer_update_and_score",
        "qwen4_qsa_indexer_top512",
        "qwen4_qsa_attention_splitk",
        "qwen4_qsa_attention_merge_sigmoid",
    ];
    for name in expected_kernels {
        assert!(
            qwen4_src.contains(&format!("kernel void {name}(")),
            "missing expected Qwen4 MSL kernel `{name}`"
        );
    }

    let modules = build_all_qwen4_msl_modules();
    assert_eq!(modules.len(), 7);
    let mut total_kernels = 0usize;
    for (mod_name, src) in modules {
        assert!(src.contains("#include <metal_stdlib>"), "{mod_name} missing header");
        for forbidden in ["bfloat", "INFINITY", "isnan(", "div_ceil"] {
            assert!(!src.contains(forbidden), "{mod_name} contains forbidden token `{forbidden}`");
        }
        assert_eq!(src.matches('{').count(), src.matches('}').count(), "{mod_name} unbalanced braces");
        assert_eq!(src.matches('(').count(), src.matches(')').count(), "{mod_name} unbalanced parens");
        total_kernels += src.matches("kernel void ").count();
    }
    assert!(total_kernels >= 148);
}

#[test]
fn metal_probe_and_open_handle_missing_framework_safely() {
    let count = metal_device_count();
    if cfg!(not(target_os = "macos")) {
        assert_eq!(count, 0);
        assert!(probe_metal_device(0).is_none());
        assert!(MetalContext::open(0).is_err());
    } else if count > 0 {
        let info = probe_metal_device(0).expect("macOS with Metal devices must probe ordinal 0");
        assert!(!info.name.is_empty());
        assert_eq!(info.supports_simdgroup_matrix, info.apple_gpu_family >= 7);
        if info.supports_nax_tensor_ops {
            assert!(info.apple_gpu_family >= 10);
        }
        let ctx = MetalContext::open(0).expect("Metal context opens on active macOS device");
        assert_eq!(ctx.info.registry_id, info.registry_id);
        let nax_lib = ctx
            .compile_library_nax(&build_msl_nax_module())
            .expect("compile_library_nax must not fail gate check");
        assert_eq!(nax_lib.is_some(), info.supports_nax_tensor_ops);
        let _guard = MetalEncodeQosGuard::enter_user_interactive();
        assert!(current_thread_qos_class().is_some());
    }
}

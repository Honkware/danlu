use danlu_ir::arena::{ARENA_ALIGN, LayoutBuilder};
use danlu_ir::model::{
    ActivationKind, ArchitectureKind, AttnOutputGateKind, DType, GgufMetaValue, LayerKind,
    ModelConfig, Qwen4HyperConnConfig, RopeScaling,
};
use danlu_ir::plan::{BatchLadder, ContextBucket, build_decode_plan};
use danlu_ir::quant::{
    Exl3Codebook, PrecisionClass, SmartQuantPolicy, SmartQuantReason, SmartQuantTier,
    WeightFormat, classify_tensor_name,
};
use danlu_ir::vram::{
    CardClass, HardwareProbe, LayerTopology, LinuxSysfsProbe, MoeResidencyMode,
    SyntheticHardwareProbe, TopologyPlan, plan_vram,
};
use std::collections::HashMap;

#[test]
fn oracle_arena_alignment_determinism() {
    let mut b = LayoutBuilder::new();
    let r0 = b.alloc(DType::U8, [7, 1, 1, 1], 16);
    let r1 = b.alloc(DType::F32, [33, 1, 1, 1], ARENA_ALIGN);
    let ckpt = b.checkpoint();
    let r2 = b.alloc(DType::Bf16, [512, 1, 1, 1], ARENA_ALIGN);
    b.rewind(ckpt);
    let r3 = b.alloc(DType::Bf16, [512, 1, 1, 1], ARENA_ALIGN);
    let layout = b.finish();

    for r in &layout.regions {
        assert_eq!(r.offset % ARENA_ALIGN, 0);
    }
    assert_eq!(layout.region(r0).offset, 0);
    assert_eq!(layout.region(r1).offset, 256);
    assert_eq!(layout.region(r2).offset, layout.region(r3).offset);
}

#[test]
fn oracle_batch_ladder_quarter_octave() {
    assert_eq!(
        BatchLadder::build(32),
        vec![1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32]
    );
    assert_eq!(BatchLadder::build(5), vec![1, 2, 3, 4, 5]);
    assert_eq!(ContextBucket::for_seq_len(2048), ContextBucket::K2);
    assert_eq!(ContextBucket::for_seq_len(2049), ContextBucket::K8);
    assert_eq!(ContextBucket::M1.max_tokens(), 1_048_576);
}

#[test]
fn oracle_precision_classification_and_row_gather() {
    assert_eq!(
        classify_tensor_name("model.layers.3.linear_attn.a_log", Some(3), 64),
        PrecisionClass::NeverQuantizeF32
    );
    assert_eq!(
        classify_tensor_name("model.layers.3.linear_attn.conv1d.weight", Some(3), 64),
        PrecisionClass::NeverQuantizeBf16
    );
    assert_eq!(
        classify_tensor_name("model.layers.5.mlp.gate.weight", Some(5), 64),
        PrecisionClass::NeverQuantizeBf16
    );
    assert_eq!(
        classify_tensor_name("lm_head.weight", None, 64),
        PrecisionClass::HighPrecisionWeight
    );
    assert_eq!(
        classify_tensor_name("model.layers.0.self_attn.q_proj.weight", Some(0), 64),
        PrecisionClass::HighPrecisionWeight
    );
    assert_eq!(
        classify_tensor_name("model.layers.12.mlp.experts.4.down_proj.weight", Some(12), 64),
        PrecisionClass::LowBitWeight
    );

    assert!(!WeightFormat::Q4KR4.allows_row_gather());
    assert!(!WeightFormat::Iq4KsR4.allows_row_gather());
    assert!(WeightFormat::Q4K.allows_row_gather());
}

#[test]
fn oracle_hf_config_and_vram_planning_profiles() {
    let hybrid_json = r#"{
        "model_type": "qwen3_next",
        "hidden_size": 5120,
        "intermediate_size": 14336,
        "num_hidden_layers": 64,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 248320,
        "max_position_embeddings": 262144,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_conv_kernel_dim": 4
    }"#;
    let cfg = ModelConfig::from_hf_config_json(hybrid_json).unwrap();
    assert_eq!(cfg.arch, ArchitectureKind::HybridAttentionGdn);
    assert!(cfg.rms_norm_add_one);
    assert_eq!(cfg.gdn_layer_count(), 48);
    assert_eq!(cfg.kv_layer_count(), 16);

    let hw_5090 = SyntheticHardwareProbe::with_single_card(32, 64, (12, 0))
        .probe()
        .unwrap();
    assert_eq!(hw_5090.cards[0].card_class, CardClass::Rtx5090_32Gb);

    let plan = plan_vram(&cfg, &hw_5090, None).unwrap();
    // 48 * 128 * 128 * 48 * 4 B = 144 MiB recurrent + conv state per slot
    assert!(plan.gdn_state_bytes_per_slot >= 144 * 1024 * 1024);
    assert_eq!(plan.weight_format, WeightFormat::Q8_0);
    assert!(plan.max_kv_tokens > 0);

    let mut cfg_27b = cfg.clone();
    cfg_27b.intermediate_size = 22_016;
    let plan_27b = plan_vram(&cfg_27b, &hw_5090, None).unwrap();
    assert_eq!(plan_27b.weight_format, WeightFormat::Nvfp4Sm120Swizzled);
    assert!(plan_27b.max_kv_tokens > 0);

    let hw_cpu = LinuxSysfsProbe.probe().unwrap();
    let cpu_plan = plan_vram(&ModelConfig::tiny_moe(), &hw_cpu, Some(0)).unwrap();
    assert_eq!(cpu_plan.moe_residency, MoeResidencyMode::AllVram);

    let big_moe_json = r#"{
        "model_type": "qwen3_moe",
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 48,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "vocab_size": 151936,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 1536,
        "shared_expert_intermediate_size": 3072
    }"#;
    let big_moe = ModelConfig::from_hf_config_json(big_moe_json).unwrap();
    let hw_16g = SyntheticHardwareProbe::with_single_card(16, 64, (8, 9))
        .probe()
        .unwrap();
    let moe_plan = plan_vram(&big_moe, &hw_16g, None).unwrap();
    assert_ne!(moe_plan.moe_residency, MoeResidencyMode::AllVram);
    assert!(moe_plan.moe_gpu_resident_fraction < 1.0);
}

#[test]
fn oracle_decode_plan_signature_and_topology_override() {
    let cfg = ModelConfig::tiny_hybrid_gdn();
    assert!(matches!(cfg.layer_kinds[0], LayerKind::GatedDeltaNet { .. }));
    let p1 = build_decode_plan(&cfg, 4, 8, 64);
    let p2 = build_decode_plan(&cfg, 4, 8, 64);
    let p3 = build_decode_plan(&cfg, 8, 8, 64);
    assert_eq!(p1.topology_signature(), p2.topology_signature());
    assert_ne!(p1.topology_signature(), p3.topology_signature());

    let mut topo = TopologyPlan::empty(4);
    topo.add_regex_override(
        r"lm_head",
        LayerTopology {
            quant: Some(WeightFormat::Q8_0),
            device_ordinal: Some(0),
        },
    )
    .unwrap();
    assert_eq!(
        topo.resolve(0, "lm_head.weight").unwrap().quant,
        Some(WeightFormat::Q8_0)
    );
}

#[test]
fn oracle_qwen4_hf_config_and_vram_fit() {
    let q4_json = r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "full_attention_interval": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "heads_per_ngram": 8,
            "ngram_size": 3,
            "ngram_vocab_size_base": 10000000,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2048,
            "split_ngram_parts": 128,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "partial_rotary_factor": 0.25,
            "output_gate_type": "sigmoid",
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "rope_parameters": {
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25
            }
        }
    }"#;
    let cfg = ModelConfig::from_hf_config_json(q4_json).unwrap();
    assert!(cfg.is_qwen4_moe());
    assert_eq!(cfg.gdn_layer_count(), 30);
    assert_eq!(cfg.kv_layer_count(), 10);
    assert_eq!(cfg.rope_theta, 10_000_000.0);
    assert_eq!(cfg.qwen4_hc.unwrap().hc_count, 4);
    assert_eq!(cfg.qsa.unwrap().indexer_budget, 2048);
    assert_eq!(cfg.ple.unwrap().conv_dilation, 3);

    let hw_5090 = SyntheticHardwareProbe::with_single_card(32, 64, (12, 0))
        .probe()
        .unwrap();
    let plan = plan_vram(&cfg, &hw_5090, None).unwrap();
    assert!(plan.fits_in_vram);
    assert_eq!(plan.weight_format, WeightFormat::Nvfp4Sm120Swizzled);
    assert_eq!(plan.moe_residency, MoeResidencyMode::AllVram);
    assert!(plan.max_kv_tokens >= 16_384);
}

#[test]
fn oracle_hf_llama3_mistral_qwen2_qwen3_parsing() {
    let llama3_json = r#"{
        "model_type": "llama",
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "vocab_size": 128256,
        "rope_theta": 500000.0,
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192
        }
    }"#;
    let l3 = ModelConfig::from_hf_config_json(llama3_json).unwrap();
    assert_eq!(l3.activation, ActivationKind::SiLu);
    assert!(!l3.has_qkv_bias);
    assert!(!l3.has_qk_norm);
    assert!(matches!(
        l3.rope_scaling,
        RopeScaling::Llama3 {
            factor,
            original_max_position_embeddings: 8192,
            ..
        } if (factor - 8.0).abs() < 1e-6
    ));
    let l3_inv = l3.compute_rope_inv_freq(0);
    assert_eq!(l3_inv.len(), 64);
    assert!(l3_inv[0] > l3_inv[63]);

    let mistral_json = r#"{
        "model_type": "mistral",
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_hidden_layers": 4,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "vocab_size": 32000,
        "sliding_window": 4096
    }"#;
    let mis = ModelConfig::from_hf_config_json(mistral_json).unwrap();
    assert!(
        mis.layer_kinds
            .iter()
            .all(|k| matches!(k, LayerKind::SlidingWindowAttention { window: 4096 }))
    );

    let qwen2_json = r#"{
        "model_type": "qwen2",
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "vocab_size": 152064
    }"#;
    let q2 = ModelConfig::from_hf_config_json(qwen2_json).unwrap();
    assert!(q2.has_qkv_bias);
    assert!(!q2.has_qk_norm);

    let qwen3_json = r#"{
        "model_type": "qwen3",
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936
    }"#;
    let q3 = ModelConfig::from_hf_config_json(qwen3_json).unwrap();
    assert!(!q3.has_qkv_bias);
    assert!(q3.has_qk_norm);
}

#[test]
fn oracle_hf_and_gguf_gemma2_gemma3_gemma4_and_proportional_rope() {
    let gemma2_json = r#"{
        "model_type": "gemma2",
        "hidden_size": 2304,
        "intermediate_size": 9216,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "vocab_size": 256000,
        "sliding_window": 4096,
        "query_pre_attn_scalar": 256,
        "attn_logit_softcapping": 50.0,
        "final_logit_softcapping": 30.0
    }"#;
    let g2 = ModelConfig::from_hf_config_json(gemma2_json).unwrap();
    assert!(g2.rms_norm_add_one);
    assert!(g2.has_post_attn_norm);
    assert!(g2.has_post_ffn_norm);
    assert_eq!(g2.activation, ActivationKind::GeLuTanh);
    assert_eq!(g2.attn_logit_softcapping, Some(50.0));
    assert_eq!(g2.final_logit_softcapping, Some(30.0));
    assert!((g2.attn_scale(0) - 1.0 / 16.0).abs() < 1e-6);
    assert!(matches!(
        g2.layer_kinds[0],
        LayerKind::SlidingWindowAttention { window: 4096 }
    ));
    assert!(matches!(g2.layer_kinds[1], LayerKind::FullAttention));

    let gemma4_json = r#"{
        "model_type": "gemma4",
        "tie_word_embeddings": true,
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 2816,
            "intermediate_size": 2112,
            "num_hidden_layers": 6,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 2,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": true,
            "vocab_size": 262144,
            "sliding_window": 1024,
            "num_experts": 128,
            "top_k_experts": 8,
            "moe_intermediate_size": 704,
            "final_logit_softcapping": 30.0,
            "layer_types": [
                "sliding_attention", "sliding_attention", "sliding_attention",
                "sliding_attention", "sliding_attention", "full_attention"
            ],
            "rope_parameters": {
                "sliding_attention": { "rope_theta": 10000.0 },
                "full_attention": {
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                    "partial_rotary_factor": 0.25
                }
            }
        }
    }"#;
    let g4 = ModelConfig::from_hf_config_json(gemma4_json).unwrap();
    assert!(!g4.rms_norm_add_one);
    assert!(g4.has_post_attn_norm);
    assert!(g4.has_post_ffn_norm);
    assert!(g4.has_qk_norm);
    assert!(g4.has_v_norm);
    assert!(g4.global_k_eq_v);
    assert!(g4.parallel_dense_and_moe);
    assert_eq!(g4.attn_logit_softcapping, None);
    assert_eq!(g4.final_logit_softcapping, Some(30.0));
    assert!((g4.attn_scale(0) - 1.0).abs() < 1e-6);
    assert!((g4.attn_scale(5) - 1.0).abs() < 1e-6);
    assert_eq!(g4.moe.as_ref().unwrap().num_experts_per_tok, 8);

    let local_spec = g4.layer_attn_spec(0);
    assert_eq!(local_spec.num_kv_heads, 8);
    assert_eq!(local_spec.head_dim, 256);
    assert!(!local_spec.k_eq_v);
    assert_eq!(local_spec.rope_theta, 10_000.0);

    let global_spec = g4.layer_attn_spec(5);
    assert_eq!(global_spec.num_kv_heads, 2);
    assert_eq!(global_spec.head_dim, 512);
    assert!(global_spec.k_eq_v);
    assert!(global_spec.proportional_rope);
    assert_eq!(global_spec.rope_theta, 1_000_000.0);

    let g4_global_inv = g4.compute_rope_inv_freq(5);
    assert_eq!(g4_global_inv.len(), 256);
    // Proportional RoPE: denominator is full head_dim=512, only first 64 pairs rotate.
    assert!((g4_global_inv[0] - 1.0).abs() < 1e-6);
    let expected_pair1 = 1.0 / 1_000_000.0_f32.powf(2.0 / 512.0);
    assert!((g4_global_inv[1] - expected_pair1).abs() < 1e-6);
    assert_eq!(g4_global_inv[64], 0.0);
    assert_eq!(g4_global_inv[255], 0.0);

    let mut kv = HashMap::new();
    kv.insert("general.architecture".into(), GgufMetaValue::String("gemma4".into()));
    kv.insert("gemma4.embedding_length".into(), GgufMetaValue::U32(2816));
    kv.insert("gemma4.block_count".into(), GgufMetaValue::U32(6));
    kv.insert("gemma4.attention.head_count".into(), GgufMetaValue::U32(16));
    kv.insert("gemma4.attention.head_count_kv".into(), GgufMetaValue::U32(2));
    kv.insert("gemma4.attention.head_count_kv_swa".into(), GgufMetaValue::U32(8));
    kv.insert("gemma4.attention.key_length".into(), GgufMetaValue::U32(512));
    kv.insert("gemma4.attention.key_length_swa".into(), GgufMetaValue::U32(256));
    kv.insert("gemma4.attention.sliding_window".into(), GgufMetaValue::U32(1024));
    kv.insert("gemma4.attention.sliding_window_pattern".into(), GgufMetaValue::U32(6));
    kv.insert("gemma4.attention.k_eq_v".into(), GgufMetaValue::Bool(true));
    kv.insert("gemma4.rope.freq_base".into(), GgufMetaValue::F32(1_000_000.0));
    kv.insert("gemma4.rope.dimension_count".into(), GgufMetaValue::U32(128));
    kv.insert("gemma4.final_logit_softcapping".into(), GgufMetaValue::F32(30.0));
    kv.insert("gemma4.vocab_size".into(), GgufMetaValue::U32(262144));
    let g4_gguf = ModelConfig::from_gguf_kv(&kv).unwrap();
    assert!(!g4_gguf.rms_norm_add_one);
    assert!(g4_gguf.has_v_norm);
    assert!(!g4_gguf.parallel_dense_and_moe);
    assert!(g4_gguf.tie_word_embeddings);
    assert_eq!(g4_gguf.layer_attn_spec(0).head_dim, 256);
    assert_eq!(g4_gguf.layer_attn_spec(5).head_dim, 512);
    assert_eq!(g4_gguf.layer_attn_spec(5).num_kv_heads, 2);
    assert!(g4_gguf.layer_attn_spec(5).proportional_rope);
    assert!((g4_gguf.compute_rope_inv_freq(5)[1] - expected_pair1).abs() < 1e-6);

    let hw_5090 = SyntheticHardwareProbe::with_single_card(32, 64, (12, 0))
        .probe()
        .unwrap();
    let plan = plan_vram(&g4, &hw_5090, None).unwrap();
    assert!(plan.max_kv_tokens > 0);
}

#[test]
fn oracle_yarn_and_linear_rope_scaling() {
    let mut cfg = ModelConfig::tiny_dense();
    cfg.rope_scaling = RopeScaling::Yarn {
        factor: 4.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
        original_max_position_embeddings: 32_768,
        mscale: 1.0,
        mscale_all_dim: 0.0,
    };
    assert!(cfg.yarn_attention_factor(0) > 1.0);
    let inv = cfg.compute_rope_inv_freq(0);
    assert_eq!(inv.len(), 8);
    assert!(inv.iter().all(|v| v.is_finite() && *v > 0.0));
}

#[test]
fn oracle_qwen35_gguf_parsing_and_nextn_trim() {
    let mut kv = HashMap::new();
    kv.insert("general.architecture".into(), GgufMetaValue::String("qwen35".into()));
    kv.insert("qwen35.block_count".into(), GgufMetaValue::U32(65));
    kv.insert("qwen35.nextn_predict_layers".into(), GgufMetaValue::U32(1));
    kv.insert("qwen35.embedding_length".into(), GgufMetaValue::U32(5120));
    kv.insert("qwen35.feed_forward_length".into(), GgufMetaValue::U32(17408));
    kv.insert("qwen35.attention.head_count".into(), GgufMetaValue::U32(24));
    kv.insert("qwen35.attention.head_count_kv".into(), GgufMetaValue::U32(4));
    kv.insert("qwen35.attention.key_length".into(), GgufMetaValue::U32(256));
    kv.insert("qwen35.rope.dimension_count".into(), GgufMetaValue::U32(64));
    kv.insert("qwen35.rope.freq_base".into(), GgufMetaValue::F32(10_000_000.0));
    kv.insert("qwen35.ssm.conv_kernel".into(), GgufMetaValue::U32(4));
    kv.insert("qwen35.ssm.state_size".into(), GgufMetaValue::U32(128));
    kv.insert("qwen35.ssm.group_count".into(), GgufMetaValue::U32(16));
    kv.insert("qwen35.ssm.time_step_rank".into(), GgufMetaValue::U32(48));
    kv.insert("qwen35.full_attention_interval".into(), GgufMetaValue::U32(4));
    kv.insert("qwen35.vocab_size".into(), GgufMetaValue::U32(248320));

    let cfg27 = ModelConfig::from_gguf_kv(&kv).unwrap();
    assert_eq!(cfg27.num_layers, 64);
    assert_eq!(cfg27.gdn_layer_count(), 48);
    assert_eq!(cfg27.kv_layer_count(), 16);
    assert!(cfg27.has_qk_norm);
    assert!(cfg27.gdn_tiled_heads);
    assert!(!cfg27.rms_norm_add_one);
    assert!((cfg27.layer_attn_spec(3).partial_rotary_factor - 0.25).abs() < 1e-6);

    // Omitting full_attention_interval and nextn_predict_layers (e.g., qwen3.6-12b) defaults to interval 4.
    kv.remove("qwen35.full_attention_interval");
    kv.remove("qwen35.nextn_predict_layers");
    kv.insert("qwen35.block_count".into(), GgufMetaValue::U32(24));
    let cfg12 = ModelConfig::from_gguf_kv(&kv).unwrap();
    assert_eq!(cfg12.num_layers, 24);
    assert_eq!(cfg12.gdn_layer_count(), 18);
    assert_eq!(cfg12.kv_layer_count(), 6);
}

#[test]
fn oracle_qwen3_6_27b_and_35b_a3b_hf_config() {
    let qwen3_6_27b_json = r#"{
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "output_gate_type": "swish",
            "mtp_num_hidden_layers": 1
        }
    }"#;
    let cfg_27b = ModelConfig::from_hf_config_json(qwen3_6_27b_json).unwrap();
    assert!(cfg_27b.has_qk_norm);
    assert!(cfg_27b.rms_norm_add_one);
    assert!(!cfg_27b.is_qwen4_moe());
    assert!(cfg_27b.qsa.is_none());
    assert_eq!(cfg_27b.attn_output_gate, Some(AttnOutputGateKind::Swish));
    assert_eq!(cfg_27b.mtp_num_hidden_layers, 1);
    assert_eq!(cfg_27b.arch, ArchitectureKind::HybridAttentionGdn);
    assert_eq!(cfg_27b.gdn_layer_count(), 48);
    assert_eq!(cfg_27b.kv_layer_count(), 16);

    let qwen3_6_35b_json = r#"{
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "attn_output_gate": true,
            "num_nextn_predict_layers": 2
        }
    }"#;
    let cfg_35b = ModelConfig::from_hf_config_json(qwen3_6_35b_json).unwrap();
    assert!(cfg_35b.has_qk_norm);
    assert!(cfg_35b.rms_norm_add_one);
    assert!(!cfg_35b.is_qwen4_moe());
    assert!(cfg_35b.qsa.is_none());
    assert_eq!(cfg_35b.attn_output_gate, Some(AttnOutputGateKind::Sigmoid));
    assert_eq!(cfg_35b.mtp_num_hidden_layers, 2);
    assert_eq!(cfg_35b.arch, ArchitectureKind::HybridAttentionGdn);
    assert_eq!(cfg_35b.moe.as_ref().unwrap().num_experts, 256);

    let roundtrip: ModelConfig =
        serde_json::from_str(&serde_json::to_string(&cfg_27b).unwrap()).unwrap();
    assert_eq!(roundtrip, cfg_27b);
}

#[test]
fn oracle_qwen3_8_flash_next_and_qwen4_gguf_metadata() {
    let qwen3_8_json = r#"{
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "full_attention_interval": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "partial_rotary_factor": 0.25,
            "output_gate_type": "sigmoid",
            "ngram_vocab_size_base": 10000000,
            "ple_embed_dim": 2048,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "mtp_num_hidden_layers": 1
        }
    }"#;
    let q38 = ModelConfig::from_hf_config_json(qwen3_8_json).unwrap();
    assert!(q38.has_qk_norm);
    assert!(q38.is_qwen4_moe());
    assert_eq!(q38.attn_output_gate, Some(AttnOutputGateKind::Sigmoid));
    assert_eq!(q38.mtp_num_hidden_layers, 1);
    assert_eq!(
        q38.qwen4_hc,
        Some(Qwen4HyperConnConfig {
            hc_count: 4,
            hc_lowrank: 256,
        })
    );
    assert_eq!(q38.qsa.unwrap().indexer_n_heads, 4);
    assert_eq!(q38.ple.unwrap().embed_dim, 2048);

    let mut kv_q4 = HashMap::new();
    kv_q4.insert(
        "general.architecture".into(),
        GgufMetaValue::String("qwen4moe".into()),
    );
    kv_q4.insert("qwen4moe.embedding_length".into(), GgufMetaValue::U32(2048));
    kv_q4.insert("qwen4moe.block_count".into(), GgufMetaValue::U32(40));
    kv_q4.insert(
        "qwen4moe.attention.head_count".into(),
        GgufMetaValue::U32(16),
    );
    kv_q4.insert(
        "qwen4moe.attention.head_count_kv".into(),
        GgufMetaValue::U32(2),
    );
    kv_q4.insert(
        "qwen4moe.attention.key_length".into(),
        GgufMetaValue::U32(256),
    );
    kv_q4.insert(
        "qwen4moe.rope.dimension_count".into(),
        GgufMetaValue::U32(64),
    );
    kv_q4.insert("qwen4moe.vocab_size".into(), GgufMetaValue::U32(248320));
    kv_q4.insert(
        "qwen4moe.full_attention_interval".into(),
        GgufMetaValue::U32(4),
    );
    kv_q4.insert("qwen4moe.ssm.state_size".into(), GgufMetaValue::U32(128));
    kv_q4.insert("qwen4moe.ssm.group_count".into(), GgufMetaValue::U32(16));
    kv_q4.insert(
        "qwen4moe.ssm.time_step_rank".into(),
        GgufMetaValue::U32(32),
    );
    kv_q4.insert("qwen4moe.ssm.conv_kernel".into(), GgufMetaValue::U32(4));
    kv_q4.insert("qwen4moe.expert_count".into(), GgufMetaValue::U32(256));
    kv_q4.insert("qwen4moe.expert_used_count".into(), GgufMetaValue::U32(8));
    kv_q4.insert(
        "qwen4moe.expert_feed_forward_length".into(),
        GgufMetaValue::U32(512),
    );
    kv_q4.insert("qwen4moe.hc_count".into(), GgufMetaValue::U32(4));
    kv_q4.insert("qwen4moe.hc_lowrank".into(), GgufMetaValue::U32(256));
    kv_q4.insert("qwen4moe.indexer_n_heads".into(), GgufMetaValue::U32(4));
    kv_q4.insert("qwen4moe.indexer_budget".into(), GgufMetaValue::U32(2048));
    kv_q4.insert(
        "qwen4moe.ngram_vocab_size_base".into(),
        GgufMetaValue::U64(10_000_000),
    );
    kv_q4.insert(
        "qwen4moe.nextn_predict_layers".into(),
        GgufMetaValue::U32(1),
    );
    kv_q4.insert(
        "qwen4moe.attention.output_gate_type".into(),
        GgufMetaValue::String("sigmoid".into()),
    );
    let q4_gguf = ModelConfig::from_gguf_kv(&kv_q4).unwrap();
    assert!(q4_gguf.has_qk_norm);
    assert!(q4_gguf.is_qwen4_moe());
    assert_eq!(q4_gguf.attn_output_gate, Some(AttnOutputGateKind::Sigmoid));
    assert_eq!(q4_gguf.mtp_num_hidden_layers, 1);
    assert_eq!(
        q4_gguf.qwen4_hc,
        Some(Qwen4HyperConnConfig {
            hc_count: 4,
            hc_lowrank: 256,
        })
    );
    let q4_qsa = q4_gguf.qsa.unwrap();
    assert_eq!(q4_qsa.indexer_n_heads, 4);
    assert_eq!(q4_qsa.indexer_budget, 2048);
    assert!((q4_qsa.partial_rotary_factor - 0.25).abs() < 1e-6);
    assert!(q4_qsa.output_gate_sigmoid);
    let q4_ple = q4_gguf.ple.unwrap();
    assert_eq!(q4_ple.ngram_size, 3);
    assert_eq!(q4_ple.conv_dilation, 3);
    assert_eq!(q4_ple.embed_dim, 2048);

    let mut kv_exp = HashMap::new();
    kv_exp.insert(
        "general.architecture".into(),
        GgufMetaValue::String("qwen4exp".into()),
    );
    kv_exp.insert("qwen4exp.embedding_length".into(), GgufMetaValue::U32(2048));
    kv_exp.insert("qwen4exp.block_count".into(), GgufMetaValue::U32(8));
    kv_exp.insert(
        "qwen4exp.attention.head_count".into(),
        GgufMetaValue::U32(16),
    );
    kv_exp.insert(
        "qwen4exp.attention.head_count_kv".into(),
        GgufMetaValue::U32(2),
    );
    kv_exp.insert("qwen4exp.vocab_size".into(), GgufMetaValue::U32(248320));
    kv_exp.insert(
        "qwen4exp.hyper_connection".into(),
        GgufMetaValue::Bool(true),
    );
    kv_exp.insert("qwen4exp.qsa".into(), GgufMetaValue::Bool(true));
    kv_exp.insert("qwen4exp.ple".into(), GgufMetaValue::Bool(true));
    kv_exp.insert(
        "qwen4exp.mtp_num_hidden_layers".into(),
        GgufMetaValue::U32(2),
    );
    kv_exp.insert(
        "qwen4exp.attention.output_gate_type".into(),
        GgufMetaValue::String("swish".into()),
    );
    let q4exp_gguf = ModelConfig::from_gguf_kv(&kv_exp).unwrap();
    assert!(q4exp_gguf.has_qk_norm);
    assert!(q4exp_gguf.is_qwen4_moe());
    assert_eq!(
        q4exp_gguf.attn_output_gate,
        Some(AttnOutputGateKind::Swish)
    );
    assert_eq!(q4exp_gguf.mtp_num_hidden_layers, 2);
    assert_eq!(q4exp_gguf.qwen4_hc.unwrap().hc_count, 4);
    assert_eq!(q4exp_gguf.qsa.unwrap().indexer_n_heads, 4);
    assert!(!q4exp_gguf.qsa.unwrap().output_gate_sigmoid);
    assert_eq!(q4exp_gguf.ple.unwrap().embed_dim, 2048);

    for arch in ["qwen35", "qwen35moe"] {
        let mut kv_35 = HashMap::new();
        kv_35.insert(
            "general.architecture".into(),
            GgufMetaValue::String(arch.into()),
        );
        kv_35.insert(
            format!("{arch}.embedding_length"),
            GgufMetaValue::U32(2048),
        );
        kv_35.insert(format!("{arch}.block_count"), GgufMetaValue::U32(4));
        kv_35.insert(
            format!("{arch}.attention.head_count"),
            GgufMetaValue::U32(16),
        );
        kv_35.insert(
            format!("{arch}.attention.head_count_kv"),
            GgufMetaValue::U32(2),
        );
        kv_35.insert(format!("{arch}.vocab_size"), GgufMetaValue::U32(248320));
        let cfg_35 = ModelConfig::from_gguf_kv(&kv_35).unwrap();
        assert!(cfg_35.has_qk_norm);
        assert!(!cfg_35.is_qwen4_moe());
        assert!(cfg_35.qwen4_hc.is_none());
        assert!(cfg_35.qsa.is_none());
        assert!(cfg_35.ple.is_none());
    }
}

#[test]
fn oracle_unsloth_qwen4exp_gguf_metadata() {
    let mut kv = HashMap::new();
    kv.insert("general.architecture".into(), GgufMetaValue::String("qwen4exp".into()));
    kv.insert("qwen4exp.embedding_length".into(), GgufMetaValue::U32(2048));
    kv.insert("qwen4exp.block_count".into(), GgufMetaValue::U32(41));
    kv.insert("qwen4exp.nextn_predict_layers".into(), GgufMetaValue::U32(1));
    kv.insert("qwen4exp.attention.head_count".into(), GgufMetaValue::U32(16));
    kv.insert("qwen4exp.attention.head_count_kv".into(), GgufMetaValue::U32(2));
    kv.insert("qwen4exp.attention.key_length".into(), GgufMetaValue::U32(256));
    kv.insert("qwen4exp.rope.dimension_count".into(), GgufMetaValue::U32(64));
    kv.insert("qwen4exp.rope.freq_base".into(), GgufMetaValue::F32(10_000_000.0));
    kv.insert("qwen4exp.vocab_size".into(), GgufMetaValue::U32(248320));
    kv.insert("qwen4exp.ple.layers".into(), GgufMetaValue::ArrayLen(1));
    kv.insert("qwen4exp.ple.embed_dim".into(), GgufMetaValue::U32(2048));
    kv.insert("qwen4exp.hyper_connection.count".into(), GgufMetaValue::U32(4));
    kv.insert("qwen4exp.hyper_connection.low_rank".into(), GgufMetaValue::U32(256));
    kv.insert("qwen4exp.attention.indexer.head_count".into(), GgufMetaValue::U32(4));
    kv.insert("qwen4exp.attention.indexer.head_count_kv".into(), GgufMetaValue::U32(1));
    kv.insert("qwen4exp.attention.indexer.key_length".into(), GgufMetaValue::U32(128));
    kv.insert("qwen4exp.attention.indexer.budget".into(), GgufMetaValue::U32(2048));
    kv.insert("qwen4exp.compress_ratios".into(), GgufMetaValue::U32(4));
    kv.insert("qwen4exp.ssm.state_size".into(), GgufMetaValue::U32(128));
    kv.insert("qwen4exp.ssm.group_count".into(), GgufMetaValue::U32(16));
    kv.insert("qwen4exp.ssm.inner_size".into(), GgufMetaValue::U32(4096));
    kv.insert("qwen4exp.ssm.conv_kernel".into(), GgufMetaValue::U32(4));
    kv.insert("qwen4exp.expert_count".into(), GgufMetaValue::U32(256));
    kv.insert("qwen4exp.expert_used_count".into(), GgufMetaValue::U32(8));
    kv.insert("qwen4exp.expert_feed_forward_length".into(), GgufMetaValue::U32(512));
    kv.insert(
        "qwen4exp.expert_shared_feed_forward_length".into(),
        GgufMetaValue::U32(512),
    );

    let cfg = ModelConfig::from_gguf_kv(&kv).unwrap();
    assert!(cfg.is_qwen4_moe());
    assert_eq!(cfg.arch, ArchitectureKind::HybridAttentionGdn);
    assert_eq!(cfg.num_layers, 40);
    assert_eq!(cfg.mtp_num_hidden_layers, 1);
    assert_eq!(cfg.gdn_layer_count(), 30);
    assert_eq!(cfg.kv_layer_count(), 10);
    let gdn = cfg.gdn_defaults.unwrap();
    assert_eq!(gdn.qk_heads, 16);
    assert_eq!(gdn.value_heads, 32);
    assert_eq!(gdn.state_dim, 128);
    assert_eq!(gdn.conv_width, 3);
    assert_eq!(
        cfg.qwen4_hc,
        Some(Qwen4HyperConnConfig {
            hc_count: 4,
            hc_lowrank: 256,
        })
    );
    let qsa = cfg.qsa.unwrap();
    assert_eq!(qsa.indexer_n_heads, 4);
    assert_eq!(qsa.indexer_kv_heads, 1);
    assert_eq!(qsa.indexer_head_dim, 128);
    assert_eq!(qsa.indexer_compress_ratio, 4);
    assert_eq!(qsa.indexer_budget, 2048);
    assert!((qsa.partial_rotary_factor - 0.25).abs() < 1e-6);
    let ple = cfg.ple.unwrap();
    assert_eq!(ple.layer_id, 1);
    assert_eq!(ple.embed_dim, 2048);
}

#[test]
fn oracle_dflash_gguf_and_hf_metadata() {
    let mut kv = HashMap::new();
    kv.insert("general.architecture".into(), GgufMetaValue::String("dflash".into()));
    kv.insert("dflash.embedding_length".into(), GgufMetaValue::U32(2048));
    kv.insert("dflash.feed_forward_length".into(), GgufMetaValue::U32(6144));
    kv.insert("dflash.block_count".into(), GgufMetaValue::U32(5));
    kv.insert("dflash.attention.head_count".into(), GgufMetaValue::U32(16));
    kv.insert("dflash.attention.head_count_kv".into(), GgufMetaValue::U32(2));
    kv.insert("dflash.attention.key_length".into(), GgufMetaValue::U32(128));
    kv.insert("dflash.attention.sliding_window".into(), GgufMetaValue::U32(2048));
    kv.insert("dflash.target_layers".into(), GgufMetaValue::ArrayLen(5));
    kv.insert("dflash.block_size".into(), GgufMetaValue::U32(8));
    kv.insert("dflash.mask_token_id".into(), GgufMetaValue::U32(248077));

    let cfg = ModelConfig::from_gguf_kv(&kv).unwrap();
    assert_eq!(cfg.model_type, "dflash");
    assert_eq!(cfg.num_layers, 5);
    assert!(cfg.has_qk_norm);
    assert!(
        cfg.layer_kinds
            .iter()
            .all(|k| matches!(k, LayerKind::SlidingWindowAttention { window: 2048 }))
    );
    let df = cfg.dflash.as_ref().unwrap();
    assert_eq!(df.target_layers_count, 5);
    assert_eq!(df.block_size, 8);
    assert_eq!(df.mask_token_id, Some(248077));

    kv.insert("dflash.target_layers".into(), GgufMetaValue::String("19,23,27,31,35".into()));
    let cfg_ids = ModelConfig::from_gguf_kv(&kv).unwrap();
    assert_eq!(
        cfg_ids.dflash.as_ref().unwrap().target_layer_ids,
        vec![19, 23, 27, 31, 35]
    );
    assert_eq!(cfg_ids.dflash.as_ref().unwrap().target_layers_count, 5);

    // Unsloth DFlash GGUF style: U32Array target_layers, tokenizer.ggml.mask_token_id fallback,
    // and dflash.attention.causal flag.
    kv.remove("dflash.mask_token_id");
    kv.insert("tokenizer.ggml.mask_token_id".into(), GgufMetaValue::U32(248077));
    kv.insert(
        "dflash.target_layers".into(),
        GgufMetaValue::U32Array(vec![20, 24, 28, 32, 36]),
    );
    kv.insert("dflash.attention.causal".into(), GgufMetaValue::Bool(false));
    let cfg_u32_arr = ModelConfig::from_gguf_kv(&kv).unwrap();
    let df_u32 = cfg_u32_arr.dflash.as_ref().unwrap();
    assert_eq!(df_u32.target_layer_ids, vec![20, 24, 28, 32, 36]);
    assert_eq!(df_u32.target_layers_count, 5);
    assert_eq!(df_u32.mask_token_id, Some(248077));
    assert!(!df_u32.is_causal);

    let df_json = r#"{
        "model_type": "dflash",
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 5,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "sliding_window": 2048,
        "dflash_config": {
            "target_layer_ids": [19, 23, 27, 31, 35],
            "block_size": 8,
            "mask_token_id": 248077,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "is_causal": false
        }
    }"#;
    let hf_df = ModelConfig::from_hf_config_json(df_json).unwrap();
    let hf_meta = hf_df.dflash.as_ref().unwrap();
    assert_eq!(hf_meta.target_layer_ids, vec![19, 23, 27, 31, 35]);
    assert_eq!(hf_meta.target_layers_count, 5);
    assert!(!hf_meta.is_causal);
}

#[test]
fn oracle_deepseek2_glm4_moe_lite_mla_metadata() {
    let mut kv = HashMap::new();
    kv.insert("general.architecture".into(), GgufMetaValue::String("deepseek2".into()));
    kv.insert("deepseek2.embedding_length".into(), GgufMetaValue::U32(2048));
    kv.insert("deepseek2.feed_forward_length".into(), GgufMetaValue::U32(10240));
    kv.insert("deepseek2.block_count".into(), GgufMetaValue::U32(47));
    kv.insert("deepseek2.leading_dense_block_count".into(), GgufMetaValue::U32(1));
    kv.insert("deepseek2.attention.head_count".into(), GgufMetaValue::U32(20));
    kv.insert("deepseek2.attention.head_count_kv".into(), GgufMetaValue::U32(1));
    kv.insert("deepseek2.attention.kv_lora_rank".into(), GgufMetaValue::U32(512));
    kv.insert("deepseek2.attention.q_lora_rank".into(), GgufMetaValue::U32(768));
    kv.insert("deepseek2.attention.key_length_mla".into(), GgufMetaValue::U32(192));
    kv.insert("deepseek2.attention.value_length_mla".into(), GgufMetaValue::U32(256));
    kv.insert("deepseek2.rope.dimension_count".into(), GgufMetaValue::U32(64));
    kv.insert("deepseek2.rope.freq_base".into(), GgufMetaValue::F32(1_000_000.0));
    kv.insert("deepseek2.expert_count".into(), GgufMetaValue::U32(64));
    kv.insert("deepseek2.expert_used_count".into(), GgufMetaValue::U32(4));
    kv.insert("deepseek2.expert_feed_forward_length".into(), GgufMetaValue::U32(1536));
    kv.insert("deepseek2.expert_shared_count".into(), GgufMetaValue::U32(1));
    kv.insert("deepseek2.vocab_size".into(), GgufMetaValue::U32(154880));

    let cfg = ModelConfig::from_gguf_kv(&kv).unwrap();
    assert_eq!(cfg.arch, ArchitectureKind::MixtureOfExperts);
    assert_eq!(cfg.num_kv_heads, 1);
    assert!(!cfg.rope_neox);
    assert_eq!(cfg.leading_dense_layers, 1);
    let mla = cfg.mla.unwrap();
    assert_eq!(mla.kv_lora_rank, 512);
    assert_eq!(mla.q_lora_rank, Some(768));
    assert_eq!(mla.qk_nope_head_dim, 192);
    assert_eq!(mla.qk_rope_head_dim, 64);
    assert_eq!(mla.v_head_dim, 256);
    assert_eq!(mla.latent_kv_dim(), 576);
    let moe = cfg.moe.as_ref().unwrap();
    assert_eq!(moe.num_experts, 64);
    assert_eq!(moe.num_experts_per_tok, 4);
    assert_eq!(moe.shared_expert_intermediate_size, Some(1536));

    let hf_json = r#"{
        "model_type": "glm4_moe_lite",
        "hidden_size": 2048,
        "intermediate_size": 10240,
        "num_hidden_layers": 47,
        "first_k_dense_replace": 1,
        "num_attention_heads": 20,
        "num_key_value_heads": 1,
        "vocab_size": 154880,
        "kv_lora_rank": 512,
        "q_lora_rank": 768,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "n_routed_experts": 64,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 1536,
        "n_shared_experts": 1,
        "scoring_func": "sigmoid",
        "routed_scaling_factor": 1.8
    }"#;
    let hf_cfg = ModelConfig::from_hf_config_json(hf_json).unwrap();
    assert!(!hf_cfg.rope_neox);
    assert_eq!(hf_cfg.leading_dense_layers, 1);
    assert_eq!(hf_cfg.mla, cfg.mla);
    assert_eq!(hf_cfg.moe.as_ref().unwrap().shared_expert_intermediate_size, Some(1536));
    assert!(hf_cfg.moe_sigmoid_router);
    assert!((hf_cfg.moe_routed_scaling_factor - 1.8).abs() < 1e-6);

    // Real llama.cpp GLM-4.7-Flash GGUF sets key_length_mla = qk_nope + qk_rope (= 256).
    let mut kv_glm = kv.clone();
    kv_glm.insert("deepseek2.attention.key_length_mla".into(), GgufMetaValue::U32(256));
    kv_glm.insert("deepseek2.expert_gating_func".into(), GgufMetaValue::U32(2));
    kv_glm.insert("deepseek2.expert_weights_scale".into(), GgufMetaValue::F32(1.8));
    let glm_cfg = ModelConfig::from_gguf_kv(&kv_glm).unwrap();
    assert_eq!(glm_cfg.mla, cfg.mla);
    assert_eq!(glm_cfg.leading_dense_layers, 1);
    assert!(glm_cfg.moe_sigmoid_router);
    assert!((glm_cfg.moe_routed_scaling_factor - 1.8).abs() < 1e-6);
}

#[test]
fn oracle_deepseek2_lite_yarn_mscale_and_unnormalized_topk() {
    let mut kv = HashMap::new();
    kv.insert("general.architecture".into(), GgufMetaValue::String("deepseek2".into()));
    kv.insert("deepseek2.embedding_length".into(), GgufMetaValue::U32(2048));
    kv.insert("deepseek2.feed_forward_length".into(), GgufMetaValue::U32(10944));
    kv.insert("deepseek2.block_count".into(), GgufMetaValue::U32(27));
    kv.insert("deepseek2.leading_dense_block_count".into(), GgufMetaValue::U32(1));
    kv.insert("deepseek2.attention.head_count".into(), GgufMetaValue::U32(16));
    kv.insert("deepseek2.attention.head_count_kv".into(), GgufMetaValue::U32(16));
    kv.insert("deepseek2.attention.kv_lora_rank".into(), GgufMetaValue::U32(512));
    kv.insert("deepseek2.attention.key_length".into(), GgufMetaValue::U32(192));
    kv.insert("deepseek2.attention.value_length".into(), GgufMetaValue::U32(128));
    kv.insert("deepseek2.rope.dimension_count".into(), GgufMetaValue::U32(64));
    kv.insert("deepseek2.rope.freq_base".into(), GgufMetaValue::F32(10_000.0));
    kv.insert("deepseek2.rope.scaling.type".into(), GgufMetaValue::String("yarn".into()));
    kv.insert("deepseek2.rope.scaling.factor".into(), GgufMetaValue::F32(40.0));
    kv.insert("deepseek2.rope.scaling.original_context_length".into(), GgufMetaValue::U32(4096));
    kv.insert("deepseek2.rope.scaling.yarn_log_multiplier".into(), GgufMetaValue::F32(0.0707));
    kv.insert("deepseek2.expert_count".into(), GgufMetaValue::U32(64));
    kv.insert("deepseek2.expert_used_count".into(), GgufMetaValue::U32(6));
    kv.insert("deepseek2.expert_feed_forward_length".into(), GgufMetaValue::U32(1408));
    kv.insert("deepseek2.expert_shared_count".into(), GgufMetaValue::U32(2));
    kv.insert("deepseek2.vocab_size".into(), GgufMetaValue::U32(102_400));

    let cfg = ModelConfig::from_gguf_kv(&kv).unwrap();
    let moe = cfg.moe.as_ref().unwrap();
    assert!(!moe.norm_topk_prob);
    let mla = cfg.mla.as_ref().unwrap();
    assert_eq!(mla.qk_nope_head_dim, 128);
    assert_eq!(mla.qk_rope_head_dim, 64);
    assert_eq!(mla.v_head_dim, 128);
    assert!((cfg.yarn_attention_factor(0) - 1.0).abs() < 1e-6);
    let exp_mscale = 0.1 * 0.707 * 40.0f32.ln() + 1.0;
    let exp_scale = (exp_mscale * exp_mscale) / 192.0f32.sqrt();
    assert!((cfg.mla_attn_scale(0) - exp_scale).abs() < 1e-6);

    let mut kv_norm = kv.clone();
    kv_norm.insert("deepseek2.expert_weights_norm".into(), GgufMetaValue::Bool(true));
    assert!(ModelConfig::from_gguf_kv(&kv_norm).unwrap().moe.unwrap().norm_topk_prob);
}

#[test]
fn oracle_gemma4_shared_kv_layers_and_attention_k_eq_v() {
    let mut kv = HashMap::new();
    kv.insert("general.architecture".into(), GgufMetaValue::String("gemma4".into()));
    kv.insert("gemma4.embedding_length".into(), GgufMetaValue::U32(2560));
    kv.insert("gemma4.block_count".into(), GgufMetaValue::U32(12));
    kv.insert("gemma4.attention.head_count".into(), GgufMetaValue::U32(8));
    kv.insert("gemma4.attention.head_count_kv".into(), GgufMetaValue::U32(2));
    kv.insert("gemma4.attention.head_count_kv_swa".into(), GgufMetaValue::U32(4));
    kv.insert("gemma4.attention.key_length".into(), GgufMetaValue::U32(512));
    kv.insert("gemma4.attention.key_length_swa".into(), GgufMetaValue::U32(256));
    kv.insert("gemma4.attention.sliding_window".into(), GgufMetaValue::U32(512));
    kv.insert("gemma4.attention.sliding_window_pattern".into(), GgufMetaValue::U32(6));
    kv.insert("gemma4.attention_k_eq_v".into(), GgufMetaValue::Bool(true));
    kv.insert("gemma4.attention.shared_kv_layers".into(), GgufMetaValue::U32(4));
    kv.insert("gemma4.vocab_size".into(), GgufMetaValue::U32(262144));

    let cfg = ModelConfig::from_gguf_kv(&kv).unwrap();
    assert!(cfg.global_k_eq_v);
    assert_eq!(cfg.shared_kv_layers, 4);
    assert_eq!(cfg.kv_layer_count(), 12);
    assert_eq!(cfg.unique_kv_layer_count(), 8);
    assert!(!cfg.is_kv_shared_layer(7));
    assert!(cfg.is_kv_shared_layer(8));
    assert!(cfg.is_kv_shared_layer(11));
    assert!(matches!(
        cfg.layer_kinds[4],
        LayerKind::SlidingWindowAttention { window: 512 }
    ));
    assert!(matches!(cfg.layer_kinds[5], LayerKind::FullAttention));
    assert!(matches!(cfg.layer_kinds[11], LayerKind::FullAttention));
    assert!(cfg.layer_attn_spec(5).k_eq_v);
    assert!(!cfg.layer_attn_spec(4).k_eq_v);

    let mut cfg_unshared = cfg.clone();
    cfg_unshared.shared_kv_layers = 0;
    let hw = SyntheticHardwareProbe::with_single_card(32, 64, (8, 9))
        .probe()
        .unwrap();
    let plan_shared = plan_vram(&cfg, &hw, None).unwrap();
    let plan_unshared = plan_vram(&cfg_unshared, &hw, None).unwrap();
    assert!(plan_shared.max_kv_tokens > plan_unshared.max_kv_tokens);
}

#[test]
fn oracle_smart_quant_policy_tiers() {
    let policy = SmartQuantPolicy::for_gguf_q4k().with_spike_layers(vec![14]);

    assert_eq!(
        policy.classify("model.layers.3.linear_attn.in_proj_a.weight", Some(3), 40).tier,
        SmartQuantTier::Tier0Critical
    );
    assert_eq!(
        policy.classify("blk.3.attention.indexer.wk.weight", None, 40).reason,
        SmartQuantReason::QsaIndexer
    );
    assert_eq!(
        policy.classify("blk.1.ffn_down.weight", None, 40).tier,
        SmartQuantTier::Tier0Critical
    );
    assert_eq!(
        policy.classify("blk.14.ffn_down_exps.weight", None, 40).reason,
        SmartQuantReason::SuperWeightDownProj
    );
    assert_eq!(
        policy.classify("blk.15.attn_v.weight", None, 40).tier,
        SmartQuantTier::Tier1HighPrecision
    );
    assert_eq!(
        policy.classify("blk.15.ffn_down_shexp.weight", None, 40).tier,
        SmartQuantTier::Tier1HighPrecision
    );
    assert_eq!(
        policy.classify("blk.15.ffn_gate_exps.weight", None, 40).format,
        WeightFormat::Q4K
    );
    assert_eq!(
        SmartQuantPolicy::for_exl3(8, Exl3Codebook::Mul1)
            .classify("blk.15.ffn_up_exps.weight", None, 40)
            .format,
        WeightFormat::Exl3Trellis {
            k_x2: 8,
            codebook: Exl3Codebook::Mul1,
        }
    );
}

#[test]
fn oracle_gemma4_26b_a4b_gguf_array_kv_schema() {
    let mut kv = HashMap::new();
    let mut head_count_kv = Vec::with_capacity(30);
    let mut swa_pattern = Vec::with_capacity(30);
    for l in 0..30usize {
        let is_swa = (l + 1) % 6 != 0;
        swa_pattern.push(is_swa);
        head_count_kv.push(if is_swa { 8 } else { 2 });
    }
    kv.insert("general.architecture".into(), GgufMetaValue::String("gemma4".into()));
    kv.insert("gemma4.block_count".into(), GgufMetaValue::U32(30));
    kv.insert("gemma4.context_length".into(), GgufMetaValue::U32(262_144));
    kv.insert("gemma4.embedding_length".into(), GgufMetaValue::U32(2816));
    kv.insert("gemma4.feed_forward_length".into(), GgufMetaValue::U32(2112));
    kv.insert("gemma4.attention.head_count".into(), GgufMetaValue::U32(16));
    kv.insert("gemma4.attention.head_count_kv".into(), GgufMetaValue::U32Array(head_count_kv));
    kv.insert("gemma4.attention.key_length".into(), GgufMetaValue::U32(512));
    kv.insert("gemma4.attention.value_length".into(), GgufMetaValue::U32(512));
    kv.insert("gemma4.attention.key_length_swa".into(), GgufMetaValue::U32(256));
    kv.insert("gemma4.attention.value_length_swa".into(), GgufMetaValue::U32(256));
    kv.insert("gemma4.attention.sliding_window".into(), GgufMetaValue::U32(1024));
    kv.insert("gemma4.attention.sliding_window_pattern".into(), GgufMetaValue::BoolArray(swa_pattern));
    kv.insert("gemma4.attention.shared_kv_layers".into(), GgufMetaValue::U32(0));
    kv.insert("gemma4.rope.dimension_count".into(), GgufMetaValue::U32(512));
    kv.insert("gemma4.rope.dimension_count_swa".into(), GgufMetaValue::U32(256));
    kv.insert("gemma4.rope.freq_base".into(), GgufMetaValue::F32(1_000_000.0));
    kv.insert("gemma4.rope.freq_base_swa".into(), GgufMetaValue::F32(10_000.0));
    kv.insert("gemma4.attention.layer_norm_rms_epsilon".into(), GgufMetaValue::F32(1e-6));
    kv.insert("gemma4.expert_count".into(), GgufMetaValue::U32(128));
    kv.insert("gemma4.expert_used_count".into(), GgufMetaValue::U32(8));
    kv.insert("gemma4.expert_feed_forward_length".into(), GgufMetaValue::U32(704));
    kv.insert("gemma4.final_logit_softcapping".into(), GgufMetaValue::F32(30.0));
    kv.insert("tokenizer.ggml.tokens".into(), GgufMetaValue::ArrayLen(262_144));

    let cfg = ModelConfig::from_gguf_kv(&kv).unwrap();
    assert_eq!(cfg.num_layers, 30);
    assert_eq!(cfg.hidden_size, 2816);
    assert_eq!(cfg.intermediate_size, 2112);
    assert_eq!(cfg.vocab_size, 262_144);
    assert!(cfg.parallel_dense_and_moe);
    assert!(cfg.tie_word_embeddings);
    assert!(!cfg.rms_norm_add_one);
    assert_eq!(cfg.shared_kv_layers, 0);
    assert_eq!(cfg.final_logit_softcapping, Some(30.0));
    assert_eq!(cfg.moe.as_ref().unwrap().num_experts, 128);
    assert_eq!(cfg.moe.as_ref().unwrap().num_experts_per_tok, 8);
    assert_eq!(cfg.moe.as_ref().unwrap().moe_intermediate_size, 704);

    let swa = cfg.layer_attn_spec(0);
    assert_eq!(swa.num_kv_heads, 8);
    assert_eq!(swa.head_dim, 256);
    assert_eq!(swa.sliding_window, Some(1024));
    assert!(!swa.k_eq_v);
    assert!((swa.rope_theta - 10_000.0).abs() < 1e-3);
    assert!((swa.partial_rotary_factor - 1.0).abs() < 1e-6);

    let glob = cfg.layer_attn_spec(5);
    assert_eq!(glob.num_kv_heads, 2);
    assert_eq!(glob.head_dim, 512);
    assert_eq!(glob.sliding_window, None);
    assert!(glob.k_eq_v);
    assert!((glob.rope_theta - 1_000_000.0).abs() < 1e-1);
    assert_eq!(cfg.compute_rope_inv_freq(5).len(), 256);
}

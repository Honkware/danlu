use crate::IrError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArchitectureKind {
    DenseTransformer,
    MixtureOfExperts,
    HybridAttentionGdn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LayerKind {
    FullAttention,
    SlidingWindowAttention { window: u32 },
    GatedDeltaNet {
        qk_heads: u32,
        value_heads: u32,
        state_dim: u32,
        conv_width: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    F32,
    F16,
    Bf16,
    F8E4m3,
    U8,
    I8,
    I16,
    I32,
    I64,
    U32,
}

impl DType {
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::Bf16 | Self::I16 => 2,
            Self::F8E4m3 | Self::U8 | Self::I8 => 1,
            Self::I64 => 8,
        }
    }

    pub fn byte_len(self, shape: [u32; 4]) -> usize {
        let mut elems: usize = 1;
        for d in shape {
            elems = elems.checked_mul(d.max(1) as usize).expect("shape overflow");
        }
        elems.checked_mul(self.byte_size()).expect("byte_len overflow")
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeConfig {
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub moe_intermediate_size: u32,
    pub shared_expert_intermediate_size: Option<u32>,
    pub norm_topk_prob: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GdnDefaults {
    pub qk_heads: u32,
    pub value_heads: u32,
    pub state_dim: u32,
    pub conv_width: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4HyperConnConfig {
    pub hc_count: u32,
    pub hc_lowrank: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct QsaConfig {
    pub partial_rotary_factor: f32,
    pub output_gate_sigmoid: bool,
    pub indexer_n_heads: u32,
    pub indexer_kv_heads: u32,
    pub indexer_head_dim: u32,
    pub indexer_compress_ratio: u32,
    pub indexer_budget: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleConfig {
    pub layer_id: u32,
    pub ngram_size: u32,
    pub heads_per_ngram: u32,
    pub split_ngram_parts: u32,
    pub conv_kernel_size: u32,
    pub conv_dilation: u32,
    pub embed_dim: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActivationKind {
    #[default]
    SiLu,
    GeLuTanh,
    GeLu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AttnOutputGateKind {
    Sigmoid,
    Swish,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum RopeScaling {
    #[default]
    None,
    Linear {
        factor: f32,
    },
    Llama3 {
        factor: f32,
        low_freq_factor: f32,
        high_freq_factor: f32,
        original_max_position_embeddings: u32,
    },
    Yarn {
        factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        original_max_position_embeddings: u32,
        mscale: f32,
        mscale_all_dim: f32,
    },
    Proportional {
        partial_rotary_factor: f32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerAttentionSpec {
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub proportional_rope: bool,
    pub rope_scaling: RopeScaling,
    pub sliding_window: Option<u32>,
    pub k_eq_v: bool,
}

fn default_rope_neox() -> bool {
    true
}

fn default_moe_routed_scaling_factor() -> f32 {
    1.0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlaConfig {
    pub kv_lora_rank: u32,
    pub q_lora_rank: Option<u32>,
    pub qk_nope_head_dim: u32,
    pub qk_rope_head_dim: u32,
    pub v_head_dim: u32,
}

impl MlaConfig {
    /// Total compressed latent elements stored per token per layer (`kv_lora_rank + qk_rope_head_dim`).
    pub const fn latent_kv_dim(&self) -> u32 {
        self.kv_lora_rank + self.qk_rope_head_dim
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DFlashConfig {
    pub target_layers_count: u32,
    pub target_layer_ids: Vec<u32>,
    pub block_size: u32,
    pub mask_token_id: Option<u32>,
    pub conv_group_size: u32,
    pub selector_rank: u32,
    pub selector_top_k: u32,
    pub is_causal: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    pub arch: ArchitectureKind,
    pub model_type: String,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_layers: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    #[serde(default = "default_rope_neox")]
    pub rope_neox: bool,
    pub max_seq_len: u32,
    pub layer_kinds: Vec<LayerKind>,
    pub moe: Option<MoeConfig>,
    pub tie_word_embeddings: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub gdn_defaults: Option<GdnDefaults>,
    #[serde(default)]
    pub gdn_tiled_heads: bool,
    #[serde(default)]
    pub qwen4_hc: Option<Qwen4HyperConnConfig>,
    #[serde(default)]
    pub qsa: Option<QsaConfig>,
    #[serde(default)]
    pub ple: Option<PleConfig>,
    #[serde(default)]
    pub activation: ActivationKind,
    #[serde(default)]
    pub rms_norm_add_one: bool,
    #[serde(default)]
    pub has_post_attn_norm: bool,
    #[serde(default)]
    pub has_post_ffn_norm: bool,
    #[serde(default)]
    pub has_qkv_bias: bool,
    #[serde(default)]
    pub has_qk_norm: bool,
    #[serde(default)]
    pub has_v_norm: bool,
    #[serde(default)]
    pub embed_scale: Option<f32>,
    #[serde(default)]
    pub query_pre_attn_scalar: Option<f32>,
    #[serde(default)]
    pub attn_logit_softcapping: Option<f32>,
    #[serde(default)]
    pub final_logit_softcapping: Option<f32>,
    #[serde(default)]
    pub rope_local_theta: Option<f32>,
    #[serde(default)]
    pub rope_scaling: RopeScaling,
    #[serde(default)]
    pub global_head_dim: Option<u32>,
    #[serde(default)]
    pub num_global_kv_heads: Option<u32>,
    #[serde(default)]
    pub global_k_eq_v: bool,
    #[serde(default)]
    pub global_partial_rotary_factor: Option<f32>,
    #[serde(default)]
    pub attn_output_gate: Option<AttnOutputGateKind>,
    #[serde(default)]
    pub mtp_num_hidden_layers: u32,
    #[serde(default)]
    pub mla: Option<MlaConfig>,
    #[serde(default)]
    pub shared_kv_layers: u32,
    #[serde(default)]
    pub leading_dense_layers: u32,
    #[serde(default)]
    pub moe_sigmoid_router: bool,
    #[serde(default = "default_moe_routed_scaling_factor")]
    pub moe_routed_scaling_factor: f32,
    #[serde(default)]
    pub parallel_dense_and_moe: bool,
    #[serde(default)]
    pub swa_partial_rotary_factor: Option<f32>,
    #[serde(default)]
    pub dflash: Option<DFlashConfig>,
    #[serde(default)]
    pub mlx_quant_bits: Option<u32>,
    #[serde(default)]
    pub mlx_quant_group_size: Option<u32>,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            arch: ArchitectureKind::DenseTransformer,
            model_type: "llama".into(),
            vocab_size: 256,
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 1,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            rope_neox: true,
            max_seq_len: 512,
            layer_kinds: vec![LayerKind::FullAttention],
            moe: None,
            tie_word_embeddings: false,
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
            gdn_defaults: None,
            gdn_tiled_heads: false,
            qwen4_hc: None,
            qsa: None,
            ple: None,
            activation: ActivationKind::SiLu,
            rms_norm_add_one: false,
            has_post_attn_norm: false,
            has_post_ffn_norm: false,
            has_qkv_bias: false,
            has_qk_norm: false,
            has_v_norm: false,
            embed_scale: None,
            query_pre_attn_scalar: None,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            rope_local_theta: None,
            rope_scaling: RopeScaling::None,
            global_head_dim: None,
            num_global_kv_heads: None,
            global_k_eq_v: false,
            global_partial_rotary_factor: None,
            attn_output_gate: None,
            mtp_num_hidden_layers: 0,
            mla: None,
            shared_kv_layers: 0,
            leading_dense_layers: 0,
            moe_sigmoid_router: false,
            moe_routed_scaling_factor: 1.0,
            parallel_dense_and_moe: false,
            swa_partial_rotary_factor: None,
            dflash: None,
            mlx_quant_bits: None,
            mlx_quant_group_size: None,
        }
    }
}

impl ModelConfig {
    pub fn is_qwen4_moe(&self) -> bool {
        matches!(
            self.model_type.as_str(),
            "qwen4_moe"
                | "qwen4_moe_text"
                | "qwen4_exp"
                | "qwen4_exp_text"
                | "qwen4moe"
                | "qwen4exp"
        ) || self.qwen4_hc.is_some()
    }

    pub fn kv_layer_count(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|k| !matches!(k, LayerKind::GatedDeltaNet { .. }))
            .count()
    }

    pub fn gdn_layer_count(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|k| matches!(k, LayerKind::GatedDeltaNet { .. }))
            .count()
    }

    pub fn is_kv_shared_layer(&self, layer_idx: usize) -> bool {
        if self.shared_kv_layers == 0 {
            return false;
        }
        let n = self.num_layers as usize;
        layer_idx < n && layer_idx >= n.saturating_sub(self.shared_kv_layers as usize)
    }

    pub fn unique_kv_layer_count(&self) -> usize {
        self.kv_layer_count()
            .saturating_sub(self.shared_kv_layers as usize)
    }

    pub fn layer_attn_spec(&self, layer_idx: usize) -> LayerAttentionSpec {
        let kind = self
            .layer_kinds
            .get(layer_idx)
            .copied()
            .unwrap_or(LayerKind::FullAttention);
        let sliding_window = match kind {
            LayerKind::SlidingWindowAttention { window } => Some(window),
            _ => None,
        };
        let is_global_full = matches!(kind, LayerKind::FullAttention);
        let head_dim = if is_global_full {
            self.global_head_dim.unwrap_or(self.head_dim)
        } else {
            self.head_dim
        };
        let num_kv_heads = if is_global_full {
            self.num_global_kv_heads.unwrap_or(self.num_kv_heads)
        } else {
            self.num_kv_heads
        };
        let rope_theta = if sliding_window.is_some() {
            self.rope_local_theta.unwrap_or(self.rope_theta)
        } else {
            self.rope_theta
        };
        let (partial_rotary_factor, proportional_rope, rope_scaling) = if sliding_window.is_some() {
            (
                self.swa_partial_rotary_factor
                    .or_else(|| self.qsa.map(|q| q.partial_rotary_factor))
                    .unwrap_or(1.0),
                false,
                RopeScaling::None,
            )
        } else {
            match self.rope_scaling {
                RopeScaling::Proportional {
                    partial_rotary_factor,
                } => (
                    self.global_partial_rotary_factor
                        .unwrap_or(partial_rotary_factor),
                    true,
                    self.rope_scaling,
                ),
                other => {
                    let prf = self
                        .global_partial_rotary_factor
                        .or_else(|| self.qsa.map(|q| q.partial_rotary_factor))
                        .unwrap_or(1.0);
                    (prf, false, other)
                }
            }
        };
        LayerAttentionSpec {
            num_heads: self.num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            partial_rotary_factor,
            proportional_rope,
            rope_scaling,
            sliding_window,
            k_eq_v: is_global_full && self.global_k_eq_v,
        }
    }

    pub fn attn_scale(&self, layer_idx: usize) -> f32 {
        if let Some(scalar) = self.query_pre_attn_scalar
            && scalar > 0.0
        {
            return 1.0 / scalar.sqrt();
        }
        let hd = self.layer_attn_spec(layer_idx).head_dim.max(1) as f32;
        1.0 / hd.sqrt()
    }

    pub fn yarn_attention_factor(&self, layer_idx: usize) -> f32 {
        let spec = self.layer_attn_spec(layer_idx);
        if let RopeScaling::Yarn {
            factor,
            mscale,
            mscale_all_dim,
            ..
        } = spec.rope_scaling
        {
            if factor <= 1.0 {
                return 1.0;
            }
            let get_m = |m: f32| 0.1 * m * factor.ln() + 1.0;
            if mscale != 0.0 && mscale_all_dim != 0.0 {
                get_m(mscale) / get_m(mscale_all_dim)
            } else {
                get_m(if mscale != 0.0 { mscale } else { 1.0 })
            }
        } else {
            1.0
        }
    }

    pub fn mla_attn_scale(&self, layer_idx: usize) -> f32 {
        let base = if let Some(scalar) = self.query_pre_attn_scalar.filter(|&s| s > 0.0) {
            1.0 / scalar.sqrt()
        } else if let Some(mla) = &self.mla {
            1.0 / ((mla.qk_nope_head_dim + mla.qk_rope_head_dim).max(1) as f32).sqrt()
        } else {
            self.attn_scale(layer_idx)
        };
        let spec = self.layer_attn_spec(layer_idx);
        if let RopeScaling::Yarn {
            factor,
            mscale,
            mscale_all_dim,
            ..
        } = spec.rope_scaling
            && factor > 1.0
        {
            let get_m = |m: f32| 0.1 * m * factor.ln() + 1.0;
            let eff = if mscale_all_dim != 0.0 {
                get_m(mscale_all_dim)
            } else {
                get_m(if mscale != 0.0 { mscale } else { 1.0 })
            };
            base * eff * eff
        } else {
            base
        }
    }

    pub fn compute_rope_inv_freq(&self, layer_idx: usize) -> Vec<f32> {
        let spec = self.layer_attn_spec(layer_idx);
        let head_dim = spec.head_dim as usize;
        let half = head_dim / 2;
        if half == 0 {
            return Vec::new();
        }
        let prf = spec.partial_rotary_factor.clamp(0.0, 1.0);
        let rotary_pairs = (((head_dim as f32 * prf).round() as usize) / 2).clamp(1, half);
        let rotary_dim = rotary_pairs * 2;
        let denom_dim = if spec.proportional_rope {
            head_dim as f32
        } else {
            rotary_dim as f32
        };
        let mut inv_freq = vec![0.0f32; half];
        for (i, slot) in inv_freq.iter_mut().take(rotary_pairs).enumerate() {
            *slot = 1.0 / spec.rope_theta.powf((2 * i) as f32 / denom_dim);
        }

        match spec.rope_scaling {
            RopeScaling::None | RopeScaling::Proportional { .. } => {}
            RopeScaling::Linear { factor } => {
                if factor > 0.0 {
                    for v in inv_freq.iter_mut().take(rotary_pairs) {
                        *v /= factor;
                    }
                }
            }
            RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            } => {
                let old_ctx = original_max_position_embeddings as f32;
                let low_wavelen = old_ctx / low_freq_factor.max(1e-6);
                let high_wavelen = old_ctx / high_freq_factor.max(1e-6);
                let span = (high_freq_factor - low_freq_factor).max(1e-6);
                for v in inv_freq.iter_mut().take(rotary_pairs) {
                    let wavelen = 2.0 * std::f32::consts::PI / *v;
                    if wavelen > low_wavelen {
                        *v /= factor;
                    } else if wavelen >= high_wavelen {
                        let smooth = (old_ctx / wavelen - low_freq_factor) / span;
                        *v = (1.0 - smooth) * (*v / factor) + smooth * (*v);
                    }
                }
            }
            RopeScaling::Yarn {
                factor,
                beta_fast,
                beta_slow,
                original_max_position_embeddings,
                ..
            } => {
                if factor > 1.0 {
                    let old_ctx = original_max_position_embeddings.max(1) as f32;
                    let ln_base = spec.rope_theta.ln().max(1e-6);
                    let corr = |rot: f32| {
                        (rotary_dim as f32 * (old_ctx / (rot * 2.0 * std::f32::consts::PI)).ln())
                            / (2.0 * ln_base)
                    };
                    let low = corr(beta_fast).floor().max(0.0);
                    let mut high = corr(beta_slow).ceil().min((rotary_dim.saturating_sub(1)) as f32);
                    if (low - high).abs() < 1e-6 {
                        high += 0.001;
                    }
                    let diff = (high - low).max(1e-6);
                    for (i, v) in inv_freq.iter_mut().take(rotary_pairs).enumerate() {
                        let ramp = ((i as f32 - low) / diff).clamp(0.0, 1.0);
                        let extrap = 1.0 - ramp;
                        *v = (*v / factor) * (1.0 - extrap) + (*v) * extrap;
                    }
                }
            }
        }
        inv_freq
    }

    pub fn from_hf_config_json(raw: &str) -> Result<Self, IrError> {
        let root: Value =
            serde_json::from_str(raw).map_err(|e| IrError::InvalidConfig(e.to_string()))?;
        let text = root.get("text_config").unwrap_or(&root);

        let model_type = root
            .get("model_type")
            .or_else(|| text.get("model_type"))
            .and_then(Value::as_str)
            .unwrap_or("llama")
            .to_string();
        let arch_norm = text
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or(model_type.as_str());

        let hidden_size = req_u32(text, "hidden_size")?;
        let num_layers = req_u32(text, "num_hidden_layers")?;
        let num_heads = req_u32(text, "num_attention_heads")?;
        let num_kv_heads = text
            .get("num_key_value_heads")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or(num_heads);
        let head_dim = text
            .get("head_dim")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or_else(|| hidden_size / num_heads.max(1));
        let is_dflash = arch_norm == "dflash" || root.get("dflash_config").is_some();
        let vocab_size = if is_dflash {
            text.get("vocab_size")
                .or_else(|| root.get("vocab_size"))
                .and_then(Value::as_u64)
                .map(|v| v as u32)
                .unwrap_or(0)
        } else {
            req_u32(text, "vocab_size")?
        };
        let intermediate_size = text
            .get("intermediate_size")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or(hidden_size * 4);
        let rms_norm_eps = text
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-6) as f32;
        let rope_params = text.get("rope_parameters");
        let rope_full = rope_params
            .and_then(|rp| rp.get("full_attention"))
            .or(rope_params);
        let rope_sliding = rope_params.and_then(|rp| rp.get("sliding_attention"));
        let rope_scaling_obj = text.get("rope_scaling").or(rope_full);
        let rope_theta = text
            .get("rope_theta")
            .or_else(|| rope_full.and_then(|rp| rp.get("rope_theta")))
            .and_then(Value::as_f64)
            .unwrap_or(10_000.0) as f32;
        let rope_local_theta = text
            .get("rope_local_base_freq")
            .or_else(|| rope_sliding.and_then(|rs| rs.get("rope_theta")))
            .and_then(Value::as_f64)
            .map(|v| v as f32);
        let max_seq_len = text
            .get("max_position_embeddings")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or(32_768);
        let tie_word_embeddings = text
            .get("tie_word_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let bos_token_id = text
            .get("bos_token_id")
            .and_then(Value::as_u64)
            .map(|v| v as u32);

        let mut eos_token_ids = Vec::new();
        if let Some(eos) = text.get("eos_token_id").or_else(|| root.get("eos_token_id")) {
            match eos {
                Value::Number(n) => {
                    if let Some(id) = n.as_u64() {
                        eos_token_ids.push(id as u32);
                    }
                }
                Value::Array(arr) => {
                    for item in arr {
                        if let Some(id) = item.as_u64() {
                            eos_token_ids.push(id as u32);
                        }
                    }
                }
                _ => {}
            }
        }

        let num_experts = text
            .get("num_experts")
            .or_else(|| text.get("num_local_experts"))
            .or_else(|| text.get("n_routed_experts"))
            .and_then(Value::as_u64)
            .map(|v| v as u32);
        let moe = num_experts.map(|ne| {
            let moe_inter = text
                .get("moe_intermediate_size")
                .and_then(Value::as_u64)
                .map(|v| v as u32)
                .unwrap_or(intermediate_size);
            let shared_inter = text
                .get("shared_expert_intermediate_size")
                .and_then(Value::as_u64)
                .map(|v| v as u32)
                .or_else(|| {
                    text.get("n_shared_experts")
                        .and_then(Value::as_u64)
                        .filter(|&n| n > 0)
                        .map(|n| (n as u32) * moe_inter)
                });
            MoeConfig {
                num_experts: ne,
                num_experts_per_tok: text
                    .get("num_experts_per_tok")
                    .or_else(|| text.get("top_k_experts"))
                    .or_else(|| text.get("num_selected_experts"))
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(2),
                moe_intermediate_size: moe_inter,
                shared_expert_intermediate_size: shared_inter,
                norm_topk_prob: text
                    .get("norm_topk_prob")
                    .and_then(Value::as_bool)
                    .unwrap_or(!matches!(
                        arch_norm,
                        "olmoe" | "qwen2_moe" | "deepseek2" | "deepseek_v2"
                    )),
            }
        });

        let gdn_defaults = if text.get("linear_num_value_heads").is_some()
            || text.get("layer_types").and_then(Value::as_array).is_some_and(|arr| {
                arr.iter().any(|v| {
                    matches!(
                        v.as_str(),
                        Some("linear_attention" | "gated_delta_net" | "mamba")
                    )
                })
            }) {
            Some(GdnDefaults {
                qk_heads: text
                    .get("linear_num_key_heads")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(num_kv_heads),
                value_heads: text
                    .get("linear_num_value_heads")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(num_heads),
                state_dim: text
                    .get("linear_key_head_dim")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(128),
                conv_width: text
                    .get("linear_conv_kernel_dim")
                    .and_then(Value::as_u64)
                    .map(|v| v.saturating_sub(1) as u32)
                    .unwrap_or(3),
            })
        } else {
            None
        };

        let qwen4_hc = text
            .get("hc_count")
            .and_then(Value::as_u64)
            .map(|hc| Qwen4HyperConnConfig {
                hc_count: hc as u32,
                hc_lowrank: text
                    .get("hc_lowrank")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(256),
            });

        let qsa = text
            .get("indexer_n_heads")
            .and_then(Value::as_u64)
            .map(|inh| QsaConfig {
                partial_rotary_factor: text
                    .get("partial_rotary_factor")
                    .or_else(|| rope_full.and_then(|rp| rp.get("partial_rotary_factor")))
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0) as f32,
                output_gate_sigmoid: text
                    .get("output_gate_type")
                    .and_then(Value::as_str)
                    .is_some_and(|s| s == "sigmoid"),
                indexer_n_heads: inh as u32,
                indexer_kv_heads: text
                    .get("indexer_kv_heads")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(1),
                indexer_head_dim: text
                    .get("indexer_head_dim")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(128),
                indexer_compress_ratio: text
                    .get("indexer_compress_ratio")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(4),
                indexer_budget: text
                    .get("indexer_budget")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(2048),
            });

        let ple = text
            .get("ngram_vocab_size_base")
            .and_then(Value::as_u64)
            .map(|_| PleConfig {
                layer_id: 1,
                ngram_size: text
                    .get("ngram_size")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(3),
                heads_per_ngram: text
                    .get("heads_per_ngram")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(8),
                split_ngram_parts: text
                    .get("split_ngram_parts")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(128),
                conv_kernel_size: text
                    .get("ple_conv_kernel_size")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(4),
                conv_dilation: 3,
                embed_dim: text
                    .get("ple_embed_dim")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(hidden_size),
            });

        let sliding_window = text
            .get("sliding_window")
            .and_then(Value::as_u64)
            .map(|v| v as u32);
        let layer_kinds =
            build_layer_kinds(text, arch_norm, num_layers, sliding_window, gdn_defaults)?;

        let arch = if layer_kinds
            .iter()
            .any(|k| matches!(k, LayerKind::GatedDeltaNet { .. }))
        {
            ArchitectureKind::HybridAttentionGdn
        } else if moe.is_some() {
            ArchitectureKind::MixtureOfExperts
        } else {
            ArchitectureKind::DenseTransformer
        };

        let is_gemma123 = matches!(
            arch_norm,
            "gemma" | "gemma2" | "gemma3" | "gemma3_text" | "gemma3n" | "gemma3n_text"
        );
        let is_gemma4 = matches!(arch_norm, "gemma4" | "gemma4_text");
        let is_any_gemma = is_gemma123 || is_gemma4;
        let activation = match text
            .get("hidden_activation")
            .or_else(|| text.get("hidden_act"))
            .and_then(Value::as_str)
        {
            Some("gelu_pytorch_tanh" | "gelu_new" | "gelu_fast") => ActivationKind::GeLuTanh,
            Some("gelu") => ActivationKind::GeLu,
            Some("silu" | "swiglu") => ActivationKind::SiLu,
            _ if is_any_gemma => ActivationKind::GeLuTanh,
            _ => ActivationKind::SiLu,
        };
        let parse_mlx_affine = |q: &Value, require_explicit_mode: bool| -> Option<(u32, u32)> {
            if let Some(method) = q
                .get("quant_method")
                .or_else(|| q.get("quant_type"))
                .and_then(Value::as_str)
                && !method.eq_ignore_ascii_case("mlx")
            {
                return None;
            }
            let mode = q.get("mode").and_then(Value::as_str);
            let mode_ok = match mode {
                Some(m) => m.eq_ignore_ascii_case("affine"),
                None => !require_explicit_mode,
            };
            if !mode_ok {
                return None;
            }
            let bits = q.get("bits").and_then(Value::as_u64).map(|v| v as u32)?;
            let gs = q
                .get("group_size")
                .and_then(Value::as_u64)
                .map(|v| v as u32)?;
            if matches!(bits, 2 | 3 | 4 | 6 | 8) && matches!(gs, 32 | 64 | 128) {
                Some((bits, gs))
            } else {
                None
            }
        };
        let (mlx_quant_bits, mlx_quant_group_size) = root
            .get("quantization")
            .and_then(|q| parse_mlx_affine(q, false))
            .or_else(|| {
                text.get("quantization")
                    .and_then(|q| parse_mlx_affine(q, false))
            })
            .or_else(|| {
                root.get("quantization_config")
                    .and_then(|q| parse_mlx_affine(q, true))
            })
            .or_else(|| {
                text.get("quantization_config")
                    .and_then(|q| parse_mlx_affine(q, true))
            })
            .map(|(b, g)| (Some(b), Some(g)))
            .unwrap_or((None, None));
        let is_qwen3_next_or_35 = matches!(
            arch_norm,
            "qwen3_next" | "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen3_5_moe_text"
        );
        // mlx-lm sanitize() pre-adds +1.0 to qwen3_5 / qwen3_next RMSNorm weights
        // so they use standard nn.RMSNorm rather than zero-centered (1 + w).
        let rms_norm_add_one =
            is_gemma123 || (is_qwen3_next_or_35 && mlx_quant_bits.is_none());
        let has_post_attn_norm = matches!(
            arch_norm,
            "gemma2"
                | "gemma3"
                | "gemma3_text"
                | "gemma3n"
                | "gemma3n_text"
                | "gemma4"
                | "gemma4_text"
        );
        let has_post_ffn_norm = has_post_attn_norm;
        let has_qkv_bias = text
            .get("attention_bias")
            .and_then(Value::as_bool)
            .unwrap_or(matches!(arch_norm, "qwen2" | "qwen2_moe"));
        let has_qk_norm = text
            .get("qk_norm")
            .and_then(Value::as_bool)
            .unwrap_or(matches!(
                arch_norm,
                "qwen3"
                    | "qwen3_moe"
                    | "qwen3_next"
                    | "qwen3_5"
                    | "qwen3_5_text"
                    | "qwen3_5_moe"
                    | "qwen3_5_moe_text"
                    | "qwen4_moe"
                    | "qwen4_moe_text"
                    | "qwen4_exp"
                    | "qwen4_exp_text"
                    | "gemma3"
                    | "gemma3_text"
                    | "gemma4"
                    | "gemma4_text"
                    | "olmoe"
                    | "dflash"
            ));
        let has_v_norm = is_gemma4;
        let embed_scale = text
            .get("embedding_multiplier")
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .or_else(|| is_any_gemma.then(|| (hidden_size as f32).sqrt()));
        let query_pre_attn_scalar = text
            .get("query_pre_attn_scalar")
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .or_else(|| is_gemma4.then_some(1.0));
        let attn_logit_softcapping = text
            .get("attn_logit_softcapping")
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .filter(|v| *v > 0.0);
        let final_logit_softcapping = text
            .get("final_logit_softcapping")
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .filter(|v| *v > 0.0);
        let global_head_dim = text
            .get("global_head_dim")
            .and_then(Value::as_u64)
            .map(|v| v as u32);
        let num_global_kv_heads = text
            .get("num_global_key_value_heads")
            .and_then(Value::as_u64)
            .map(|v| v as u32);
        let global_k_eq_v = text
            .get("attention_k_eq_v")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let global_partial_rotary_factor = rope_full
            .and_then(|rf| rf.get("partial_rotary_factor"))
            .or_else(|| text.get("partial_rotary_factor"))
            .and_then(Value::as_f64)
            .map(|v| v as f32);
        let attn_output_gate = match text.get("output_gate_type").and_then(Value::as_str) {
            Some("sigmoid") => Some(AttnOutputGateKind::Sigmoid),
            Some("swish" | "silu") => Some(AttnOutputGateKind::Swish),
            Some("none") => None,
            _ => text
                .get("attn_output_gate")
                .and_then(Value::as_bool)
                .filter(|&v| v)
                .map(|_| AttnOutputGateKind::Sigmoid),
        };
        let mtp_num_hidden_layers = text
            .get("mtp_num_hidden_layers")
            .or_else(|| text.get("num_nextn_predict_layers"))
            .or_else(|| root.get("mtp_num_hidden_layers"))
            .or_else(|| root.get("num_nextn_predict_layers"))
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or(0);
        let mla = text
            .get("kv_lora_rank")
            .or_else(|| root.get("kv_lora_rank"))
            .and_then(Value::as_u64)
            .filter(|&v| v > 0)
            .map(|kv_lora| {
                let q_lora_rank = text
                    .get("q_lora_rank")
                    .or_else(|| root.get("q_lora_rank"))
                    .and_then(Value::as_u64)
                    .filter(|&v| v > 0)
                    .map(|v| v as u32);
                let qk_nope_head_dim = text
                    .get("qk_nope_head_dim")
                    .or_else(|| root.get("qk_nope_head_dim"))
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(128);
                let qk_rope_head_dim = text
                    .get("qk_rope_head_dim")
                    .or_else(|| root.get("qk_rope_head_dim"))
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(64);
                let v_head_dim = text
                    .get("v_head_dim")
                    .or_else(|| root.get("v_head_dim"))
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(128);
                MlaConfig {
                    kv_lora_rank: kv_lora as u32,
                    q_lora_rank,
                    qk_nope_head_dim,
                    qk_rope_head_dim,
                    v_head_dim,
                }
            });

        let shared_kv_layers = text
            .get("num_kv_shared_layers")
            .or_else(|| text.get("shared_kv_layers"))
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or(0);
        let leading_dense_layers = text
            .get("first_k_dense_replace")
            .or_else(|| root.get("first_k_dense_replace"))
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or(0);
        let moe_sigmoid_router = text
            .get("scoring_func")
            .or_else(|| root.get("scoring_func"))
            .and_then(Value::as_str)
            .is_some_and(|s| s.eq_ignore_ascii_case("sigmoid"));
        let moe_routed_scaling_factor = text
            .get("routed_scaling_factor")
            .or_else(|| root.get("routed_scaling_factor"))
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0);
        let parallel_dense_and_moe = is_gemma4 && moe.is_some() && intermediate_size > 0;
        let dflash = if is_dflash {
            let df_cfg = root
                .get("dflash_config")
                .or_else(|| text.get("dflash_config"))
                .unwrap_or(text);
            let target_layer_ids: Vec<u32> = df_cfg
                .get("target_layer_ids")
                .or_else(|| df_cfg.get("target_layers"))
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_u64().map(|x| x as u32))
                        .collect()
                })
                .unwrap_or_default();
            let target_layers_count = if target_layer_ids.is_empty() {
                df_cfg
                    .get("target_layers")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(0)
            } else {
                target_layer_ids.len() as u32
            };
            Some(DFlashConfig {
                target_layers_count,
                target_layer_ids,
                block_size: df_cfg
                    .get("block_size")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(8),
                mask_token_id: df_cfg
                    .get("mask_token_id")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32),
                conv_group_size: df_cfg
                    .get("conv_group_size")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(16),
                selector_rank: df_cfg
                    .get("selector_rank")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(256),
                selector_top_k: df_cfg
                    .get("selector_top_k")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(16),
                is_causal: text
                    .get("is_causal")
                    .and_then(Value::as_bool)
                    .or_else(|| df_cfg.get("is_causal").and_then(Value::as_bool))
                    .unwrap_or(true),
            })
        } else {
            None
        };
        let rope_neox = !matches!(
            arch_norm,
            "deepseek2"
                | "deepseek_v2"
                | "deepseek_v3"
                | "deepseek_v32"
                | "deepseek_v4"
                | "kimi_k2"
                | "kimi_k25"
                | "moonshot"
                | "glm4_moe_lite"
        );
        let mut rope_scaling = parse_hf_rope_scaling(rope_scaling_obj);
        if is_gemma4
            && matches!(rope_scaling, RopeScaling::None)
            && let Some(prf) = global_partial_rotary_factor
        {
            rope_scaling = RopeScaling::Proportional {
                partial_rotary_factor: prf,
            };
        }

        Ok(Self {
            arch,
            model_type,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            rope_neox,
            max_seq_len,
            layer_kinds,
            moe,
            tie_word_embeddings,
            bos_token_id,
            eos_token_ids,
            gdn_defaults,
            gdn_tiled_heads: false,
            qwen4_hc,
            qsa,
            ple,
            activation,
            rms_norm_add_one,
            has_post_attn_norm,
            has_post_ffn_norm,
            has_qkv_bias,
            has_qk_norm,
            has_v_norm,
            embed_scale,
            query_pre_attn_scalar,
            attn_logit_softcapping,
            final_logit_softcapping,
            rope_local_theta,
            rope_scaling,
            global_head_dim,
            num_global_kv_heads,
            global_k_eq_v,
            global_partial_rotary_factor,
            attn_output_gate,
            mtp_num_hidden_layers,
            mla,
            shared_kv_layers,
            leading_dense_layers,
            moe_sigmoid_router,
            moe_routed_scaling_factor,
            parallel_dense_and_moe,
            swa_partial_rotary_factor: None,
            dflash,
            mlx_quant_bits,
            mlx_quant_group_size,
        })
    }

    pub fn from_gguf_kv(kv: &HashMap<String, GgufMetaValue>) -> Result<Self, IrError> {
        let arch_str = kv
            .get("general.architecture")
            .and_then(GgufMetaValue::as_str)
            .unwrap_or("llama")
            .to_string();

        let key = |suffix: &str| format!("{arch_str}.{suffix}");
        let hidden_size = kv_u32(kv, &key("embedding_length"))?;
        let num_layers = kv_u32(kv, &key("block_count"))?;
        let num_heads = kv_u32(kv, &key("attention.head_count"))?;
        let sliding_pattern_bools = kv
            .get(&key("attention.sliding_window_pattern"))
            .or_else(|| kv.get(&key("sliding_window_pattern")))
            .and_then(GgufMetaValue::as_bool_slice);
        let raw_kv_heads_val = kv.get(&key("attention.head_count_kv"));
        let raw_kv_heads_arr = raw_kv_heads_val.and_then(GgufMetaValue::as_u32_slice);
        let raw_kv_heads = raw_kv_heads_val
            .and_then(GgufMetaValue::as_u32)
            .or_else(|| raw_kv_heads_arr.and_then(|arr| arr.first().copied()))
            .unwrap_or(num_heads);
        let raw_head_dim = kv
            .get(&key("attention.key_length"))
            .and_then(GgufMetaValue::as_u32)
            .unwrap_or_else(|| hidden_size / num_heads.max(1));
        let (num_kv_heads, num_global_kv_heads) = if let Some(swa_kv) = kv
            .get(&key("attention.head_count_kv_swa"))
            .and_then(GgufMetaValue::as_u32)
        {
            (swa_kv, Some(raw_kv_heads))
        } else if let Some(glob_kv) = kv
            .get(&key("attention.head_count_kv_global"))
            .and_then(GgufMetaValue::as_u32)
        {
            (raw_kv_heads, Some(glob_kv))
        } else if let Some(arr) = raw_kv_heads_arr
            && !arr.is_empty()
        {
            let swa_kv = sliding_pattern_bools
                .and_then(|pat| {
                    arr.iter()
                        .zip(pat.iter())
                        .find_map(|(&kv_c, &is_swa)| is_swa.then_some(kv_c))
                })
                .unwrap_or(arr[0]);
            let glob_kv = sliding_pattern_bools
                .and_then(|pat| {
                    arr.iter()
                        .zip(pat.iter())
                        .find_map(|(&kv_c, &is_swa)| (!is_swa).then_some(kv_c))
                })
                .or_else(|| arr.iter().copied().find(|&kv_c| kv_c != swa_kv));
            (swa_kv, glob_kv)
        } else {
            (raw_kv_heads, None)
        };
        let (head_dim, global_head_dim) = if let Some(swa_hd) = kv
            .get(&key("attention.key_length_swa"))
            .and_then(GgufMetaValue::as_u32)
        {
            (swa_hd, Some(raw_head_dim))
        } else if let Some(glob_hd) = kv
            .get(&key("attention.key_length_global"))
            .and_then(GgufMetaValue::as_u32)
        {
            (raw_head_dim, Some(glob_hd))
        } else {
            (raw_head_dim, None)
        };

        let intermediate_size = kv
            .get(&key("feed_forward_length"))
            .and_then(GgufMetaValue::as_u32)
            .unwrap_or(hidden_size * 4);
        let vocab_size = kv
            .get(&key("vocab_size"))
            .and_then(GgufMetaValue::as_u32)
            .or_else(|| kv.get("tokenizer.ggml.tokens").and_then(GgufMetaValue::array_len))
            .or_else(|| (arch_str == "dflash").then_some(0))
            .ok_or_else(|| IrError::InvalidConfig("missing vocab_size in GGUF".into()))?;
        let rms_norm_eps = kv
            .get(&key("attention.layer_norm_rms_epsilon"))
            .and_then(GgufMetaValue::as_f32)
            .unwrap_or(1e-6);
        let rope_theta = kv
            .get(&key("rope.freq_base"))
            .and_then(GgufMetaValue::as_f32)
            .unwrap_or(10_000.0);
        let rope_local_theta = kv
            .get(&key("rope.freq_base_swa"))
            .or_else(|| kv.get(&key("rope.local_freq_base")))
            .and_then(GgufMetaValue::as_f32)
            .or_else(|| {
                matches!(
                    arch_str.as_str(),
                    "gemma3" | "gemma3_text" | "gemma4" | "gemma4_text"
                )
                .then_some(10_000.0)
            });
        let max_seq_len = kv
            .get(&key("context_length"))
            .and_then(GgufMetaValue::as_u32)
            .unwrap_or(32_768);
        let bos_token_id = kv
            .get("tokenizer.ggml.bos_token_id")
            .and_then(GgufMetaValue::as_u32);
        let mut eos_token_ids = Vec::new();
        if let Some(eos) = kv
            .get("tokenizer.ggml.eos_token_id")
            .and_then(GgufMetaValue::as_u32)
        {
            eos_token_ids.push(eos);
        }

        let moe = kv
            .get(&key("expert_count"))
            .and_then(GgufMetaValue::as_u32)
            .map(|num_experts| {
                let moe_inter = kv
                    .get(&key("expert_feed_forward_length"))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(intermediate_size);
                let shared_inter = kv
                    .get(&key("expert_shared_feed_forward_length"))
                    .and_then(GgufMetaValue::as_u32)
                    .or_else(|| {
                        kv.get(&key("expert_shared_count"))
                            .and_then(GgufMetaValue::as_u32)
                            .filter(|&c| c > 0)
                            .map(|c| c * moe_inter)
                    });
                MoeConfig {
                    num_experts,
                    num_experts_per_tok: kv
                        .get(&key("expert_used_count"))
                        .and_then(GgufMetaValue::as_u32)
                        .unwrap_or(2),
                    moe_intermediate_size: moe_inter,
                    shared_expert_intermediate_size: shared_inter,
                    norm_topk_prob: kv
                        .get(&key("expert_weights_norm"))
                        .and_then(GgufMetaValue::as_bool)
                        .unwrap_or(!matches!(
                            arch_str.as_str(),
                            "olmoe" | "qwen2moe" | "deepseek2" | "deepseek_v2"
                        )),
                }
            });

        let ssm_inner = kv
            .get(&key("ssm.state_size"))
            .and_then(GgufMetaValue::as_u32);
        let ssm_inner_dim = kv
            .get(&key("ssm.inner_size"))
            .and_then(GgufMetaValue::as_u32);
        let has_ssm = ssm_inner.is_some() || ssm_inner_dim.is_some();
        let gdn_interval = kv
            .get(&key("full_attention_interval"))
            .and_then(GgufMetaValue::as_u32)
            .or_else(|| {
                (matches!(
                    arch_str.as_str(),
                    "qwen35" | "qwen35moe" | "qwen3next" | "qwen4moe" | "qwen4exp"
                ) && has_ssm)
                    .then_some(4)
            });
        let nextn_layers = kv
            .get(&key("nextn_predict_layers"))
            .and_then(GgufMetaValue::as_u32)
            .unwrap_or(0);
        let mut num_layers = num_layers;
        if nextn_layers > 0
            && num_layers > nextn_layers
            && let Some(iv) = gdn_interval
            && iv > 1
            && !num_layers.is_multiple_of(iv)
            && (num_layers - nextn_layers).is_multiple_of(iv)
        {
            num_layers -= nextn_layers;
        }
        let gdn_defaults = if gdn_interval.is_some() || has_ssm {
            let state_dim = ssm_inner.unwrap_or(128);
            let value_heads = kv
                .get(&key("ssm.time_step_rank"))
                .and_then(GgufMetaValue::as_u32)
                .or_else(|| {
                    ssm_inner_dim.and_then(|d| {
                        if state_dim > 0 && d.is_multiple_of(state_dim) {
                            Some(d / state_dim)
                        } else {
                            None
                        }
                    })
                })
                .unwrap_or(num_heads);
            Some(GdnDefaults {
                qk_heads: kv
                    .get(&key("ssm.group_count"))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(num_kv_heads),
                value_heads,
                state_dim,
                conv_width: kv
                    .get(&key("ssm.conv_kernel"))
                    .and_then(GgufMetaValue::as_u32)
                    .map(|k| k.saturating_sub(1))
                    .unwrap_or(3),
            })
        } else {
            None
        };

        let is_gemma4 = matches!(arch_str.as_str(), "gemma4" | "gemma4_text");
        let sliding_window = kv
            .get(&key("attention.sliding_window"))
            .and_then(GgufMetaValue::as_u32);
        let sliding_pattern = kv
            .get(&key("attention.sliding_window_pattern"))
            .or_else(|| kv.get(&key("sliding_window_pattern")))
            .and_then(GgufMetaValue::as_u32)
            .or_else(|| {
                (is_gemma4 && global_head_dim.is_some() && num_layers >= 6).then_some(6)
            });
        let mut layer_kinds = Vec::with_capacity(num_layers as usize);
        for l in 0..num_layers {
            if let (Some(interval), Some(gdn)) = (gdn_interval, gdn_defaults)
                && interval > 1
                && (l + 1) % interval != 0
            {
                layer_kinds.push(LayerKind::GatedDeltaNet {
                    qk_heads: gdn.qk_heads,
                    value_heads: gdn.value_heads,
                    state_dim: gdn.state_dim,
                    conv_width: gdn.conv_width,
                });
            } else if let Some(pat) = sliding_pattern_bools
                && !pat.is_empty()
            {
                if pat.get(l as usize).copied().unwrap_or(false) {
                    layer_kinds.push(LayerKind::SlidingWindowAttention {
                        window: sliding_window.unwrap_or(512),
                    });
                } else {
                    layer_kinds.push(LayerKind::FullAttention);
                }
            } else if let Some(pat) = sliding_pattern
                && pat > 1
            {
                if (l + 1) % pat == 0 {
                    layer_kinds.push(LayerKind::FullAttention);
                } else {
                    layer_kinds.push(LayerKind::SlidingWindowAttention {
                        window: sliding_window.unwrap_or(512),
                    });
                }
            } else if let Some(w) = sliding_window
                && w > 0
            {
                let is_sliding = match arch_str.as_str() {
                    "gemma2" => l % 2 == 0,
                    "mistral" | "mixtral" | "mistral3" | "dflash" => true,
                    _ => l % 2 == 1,
                };
                if is_sliding {
                    layer_kinds.push(LayerKind::SlidingWindowAttention { window: w });
                } else {
                    layer_kinds.push(LayerKind::FullAttention);
                }
            } else {
                layer_kinds.push(LayerKind::FullAttention);
            }
        }

        let arch = if layer_kinds
            .iter()
            .any(|k| matches!(k, LayerKind::GatedDeltaNet { .. }))
        {
            ArchitectureKind::HybridAttentionGdn
        } else if moe.is_some() {
            ArchitectureKind::MixtureOfExperts
        } else {
            ArchitectureKind::DenseTransformer
        };

        let is_any_gemma = arch_str.starts_with("gemma");
        let tie_word_embeddings = kv
            .get(&key("tie_word_embeddings"))
            .and_then(GgufMetaValue::as_bool)
            .unwrap_or(is_any_gemma);
        let rope_neox = kv
            .get(&key("rope.neox"))
            .and_then(GgufMetaValue::as_bool)
            .unwrap_or(!matches!(
                arch_str.as_str(),
                "llama"
                    | "mistral"
                    | "baichuan"
                    | "internlm2"
                    | "deepseek2"
                    | "deepseek_v32"
                    | "deepseek_v4"
                    | "kimi_k2"
                    | "kimi_k25"
                    | "moonshot"
            ));

        let activation = match kv
            .get(&key("feed_forward.activation"))
            .and_then(GgufMetaValue::as_str)
        {
            Some("gelu_pytorch_tanh" | "gelu_new") => ActivationKind::GeLuTanh,
            Some("gelu") => ActivationKind::GeLu,
            Some("silu" | "swiglu") => ActivationKind::SiLu,
            _ if is_any_gemma => ActivationKind::GeLuTanh,
            _ => ActivationKind::SiLu,
        };
        let rms_norm_add_one = false;
        let has_post_attn_norm = matches!(
            arch_str.as_str(),
            "gemma2" | "gemma3" | "gemma3_text" | "gemma4" | "gemma4_text"
        );
        let has_post_ffn_norm = has_post_attn_norm;
        let has_qkv_bias = kv
            .get(&key("attention.bias"))
            .and_then(GgufMetaValue::as_bool)
            .unwrap_or(matches!(arch_str.as_str(), "qwen2" | "qwen2moe"));
        let has_qk_norm = kv
            .get(&key("attention.qk_norm"))
            .and_then(GgufMetaValue::as_bool)
            .unwrap_or(matches!(
                arch_str.as_str(),
                "qwen3"
                    | "qwen3moe"
                    | "qwen3next"
                    | "qwen35"
                    | "qwen35moe"
                    | "qwen4moe"
                    | "qwen4exp"
                    | "gemma3"
                    | "gemma3_text"
                    | "gemma4"
                    | "gemma4_text"
                    | "olmoe"
                    | "dflash"
            ));
        let has_v_norm = is_gemma4;
        let embed_scale = is_any_gemma.then(|| (hidden_size as f32).sqrt());
        let query_pre_attn_scalar = kv
            .get(&key("attention.scale"))
            .and_then(GgufMetaValue::as_f32)
            .filter(|s| *s > 0.0)
            .map(|s| 1.0 / (s * s))
            .or_else(|| {
                kv.get(&key("query_pre_attn_scalar"))
                    .and_then(GgufMetaValue::as_f32)
                    .filter(|s| *s > 0.0)
            })
            .or_else(|| is_gemma4.then_some(1.0));
        let attn_logit_softcapping = kv
            .get(&key("attn_logit_softcapping"))
            .or_else(|| kv.get(&key("attention.logit_softcap")))
            .and_then(GgufMetaValue::as_f32)
            .filter(|v| *v > 0.0);
        let final_logit_softcapping = kv
            .get(&key("final_logit_softcapping"))
            .and_then(GgufMetaValue::as_f32)
            .filter(|v| *v > 0.0);
        let global_k_eq_v = kv
            .get(&key("attention.k_eq_v"))
            .or_else(|| kv.get(&key("attention_k_eq_v")))
            .and_then(GgufMetaValue::as_bool)
            .unwrap_or(is_gemma4 && global_head_dim.is_some());

        let eff_global_hd = global_head_dim.unwrap_or(head_dim).max(1);
        let global_partial_rotary_factor = kv
            .get(&key("rope.dimension_count"))
            .and_then(GgufMetaValue::as_u32)
            .filter(|rd| *rd > 0 && *rd < eff_global_hd)
            .map(|rd| rd as f32 / eff_global_hd as f32);
        let swa_partial_rotary_factor = kv
            .get(&key("rope.dimension_count_swa"))
            .and_then(GgufMetaValue::as_u32)
            .filter(|rd| *rd > 0 && *rd < head_dim)
            .map(|rd| rd as f32 / head_dim.max(1) as f32);

        let scale_factor = kv
            .get(&key("rope.scaling.factor"))
            .and_then(GgufMetaValue::as_f32)
            .unwrap_or(1.0);
        let orig_ctx = kv
            .get(&key("rope.scaling.original_context_length"))
            .and_then(GgufMetaValue::as_u32)
            .unwrap_or(max_seq_len);
        let rope_scaling = match kv
            .get(&key("rope.scaling.type"))
            .and_then(GgufMetaValue::as_str)
        {
            Some("linear") => RopeScaling::Linear {
                factor: scale_factor,
            },
            Some("llama3") => RopeScaling::Llama3 {
                factor: scale_factor,
                low_freq_factor: kv
                    .get(&key("rope.scaling.low_freq_factor"))
                    .and_then(GgufMetaValue::as_f32)
                    .unwrap_or(1.0),
                high_freq_factor: kv
                    .get(&key("rope.scaling.high_freq_factor"))
                    .and_then(GgufMetaValue::as_f32)
                    .unwrap_or(4.0),
                original_max_position_embeddings: orig_ctx,
            },
            Some("yarn") => {
                let raw_log_mul = kv
                    .get(&key("rope.scaling.yarn_log_multiplier"))
                    .and_then(GgufMetaValue::as_f32);
                let is_deepseek_mla_arch = matches!(
                    arch_str.as_str(),
                    "deepseek2"
                        | "deepseek_v2"
                        | "deepseek_v3"
                        | "deepseek_v32"
                        | "deepseek_v4"
                        | "kimi_k2"
                        | "kimi_k25"
                        | "moonshot"
                        | "glm4_moe_lite"
                );
                let (mscale, mscale_all_dim) = if is_deepseek_mla_arch {
                    raw_log_mul.map(|v| (v / 0.1, v / 0.1)).unwrap_or((1.0, 0.0))
                } else {
                    (raw_log_mul.unwrap_or(1.0), 0.0)
                };
                RopeScaling::Yarn {
                    factor: scale_factor,
                    beta_fast: kv
                        .get(&key("rope.scaling.yarn_beta_fast"))
                        .and_then(GgufMetaValue::as_f32)
                        .unwrap_or(32.0),
                    beta_slow: kv
                        .get(&key("rope.scaling.yarn_beta_slow"))
                        .and_then(GgufMetaValue::as_f32)
                        .unwrap_or(1.0),
                    original_max_position_embeddings: orig_ctx,
                    mscale,
                    mscale_all_dim,
                }
            }
            Some("proportional") => RopeScaling::Proportional {
                partial_rotary_factor: global_partial_rotary_factor.unwrap_or(1.0),
            },
            _ if is_gemma4 && global_partial_rotary_factor.is_some() => RopeScaling::Proportional {
                partial_rotary_factor: global_partial_rotary_factor.unwrap_or(1.0),
            },
            _ => RopeScaling::None,
        };

        let gdn_tiled_heads = matches!(arch_str.as_str(), "qwen35" | "qwen35moe");
        let is_qwen4_arch = matches!(arch_str.as_str(), "qwen4moe" | "qwen4exp");
        let attn_output_gate = match kv
            .get(&key("attention.output_gate_type"))
            .or_else(|| kv.get(&key("output_gate_type")))
            .and_then(GgufMetaValue::as_str)
        {
            Some("sigmoid") => Some(AttnOutputGateKind::Sigmoid),
            Some("swish" | "silu") => Some(AttnOutputGateKind::Swish),
            Some("none") => None,
            _ => kv
                .get(&key("attention.output_gate"))
                .or_else(|| kv.get(&key("attn_output_gate")))
                .and_then(GgufMetaValue::as_bool)
                .filter(|&v| v)
                .map(|_| AttnOutputGateKind::Sigmoid),
        };
        let mtp_num_hidden_layers = kv
            .get(&key("nextn_predict_layers"))
            .or_else(|| kv.get(&key("mtp_num_hidden_layers")))
            .and_then(GgufMetaValue::as_u32)
            .unwrap_or(0);

        let hc_count = kv
            .get(&key("hc_count"))
            .or_else(|| kv.get(&key("hyper_connection.count")))
            .or_else(|| kv.get(&key("hyper_connection_count")))
            .or_else(|| kv.get(&key("hc.count")))
            .and_then(GgufMetaValue::as_u32);
        let hc_lowrank = kv
            .get(&key("hc_lowrank"))
            .or_else(|| kv.get(&key("hc_low_rank")))
            .or_else(|| kv.get(&key("hyper_connection.low_rank")))
            .or_else(|| kv.get(&key("hyper_connection.lowrank")))
            .or_else(|| kv.get(&key("hyper_connection_low_rank")))
            .or_else(|| kv.get(&key("hyper_connection_lowrank")))
            .or_else(|| kv.get(&key("hc.low_rank")))
            .or_else(|| kv.get(&key("hc.lowrank")))
            .and_then(GgufMetaValue::as_u32);
        let hc_flag = kv
            .get(&key("hyper_connection"))
            .and_then(GgufMetaValue::as_bool)
            .unwrap_or(false);
        let qwen4_hc = if hc_count.is_some() || hc_flag || (is_qwen4_arch && hc_lowrank.is_some()) {
            Some(Qwen4HyperConnConfig {
                hc_count: hc_count.unwrap_or(4),
                hc_lowrank: hc_lowrank.unwrap_or(256),
            })
        } else {
            None
        };

        let indexer_n_heads = kv
            .get(&key("attention.indexer.head_count"))
            .or_else(|| kv.get(&key("attention.indexer.n_heads")))
            .or_else(|| kv.get(&key("indexer_n_heads")))
            .or_else(|| kv.get(&key("qsa.indexer_n_heads")))
            .or_else(|| kv.get(&key("qsa.indexer_head_count")))
            .and_then(GgufMetaValue::as_u32);
        let qsa_flag = kv
            .get(&key("qsa"))
            .and_then(GgufMetaValue::as_bool)
            .unwrap_or(false);
        let has_qsa_keys = kv.contains_key(&key("indexer_budget"))
            || kv.contains_key(&key("qsa.indexer_budget"))
            || kv.contains_key(&key("attention.indexer.budget"))
            || kv.contains_key(&key("attention.indexer.top_k"))
            || kv.contains_key(&key("attention.indexer.compress_ratio"))
            || kv.contains_key(&key("attention.indexer.compress_ratios"))
            || kv.contains_key(&key("compress_ratios"));
        let indexer_head_dim = kv
            .get(&key("attention.indexer.key_length"))
            .or_else(|| kv.get(&key("attention.indexer.head_dim")))
            .or_else(|| kv.get(&key("indexer_head_dim")))
            .or_else(|| kv.get(&key("qsa.indexer_head_dim")))
            .or_else(|| kv.get(&key("qsa.indexer_key_length")))
            .and_then(GgufMetaValue::as_u32)
            .unwrap_or(128);
        let qsa = if indexer_n_heads.is_some() || qsa_flag || (is_qwen4_arch && has_qsa_keys) {
            let indexer_prf = kv
                .get(&key("attention.indexer.partial_rotary_factor"))
                .or_else(|| kv.get(&key("qsa.partial_rotary_factor")))
                .or_else(|| kv.get(&key("partial_rotary_factor")))
                .and_then(GgufMetaValue::as_f32)
                .or_else(|| {
                    kv.get(&key("attention.indexer.rope.dimension_count"))
                        .and_then(GgufMetaValue::as_u32)
                        .filter(|&rd| rd > 0 && indexer_head_dim > 0)
                        .map(|rd| rd as f32 / indexer_head_dim as f32)
                })
                .or(global_partial_rotary_factor)
                .unwrap_or(if is_qwen4_arch { 0.25 } else { 1.0 });
            Some(QsaConfig {
                partial_rotary_factor: indexer_prf,
                output_gate_sigmoid: kv
                    .get(&key("qsa.output_gate_sigmoid"))
                    .and_then(GgufMetaValue::as_bool)
                    .unwrap_or_else(|| {
                        matches!(attn_output_gate, Some(AttnOutputGateKind::Sigmoid))
                            || (is_qwen4_arch && attn_output_gate.is_none())
                    }),
                indexer_n_heads: indexer_n_heads.unwrap_or(4),
                indexer_kv_heads: kv
                    .get(&key("attention.indexer.head_count_kv"))
                    .or_else(|| kv.get(&key("attention.indexer.kv_heads")))
                    .or_else(|| kv.get(&key("indexer_kv_heads")))
                    .or_else(|| kv.get(&key("qsa.indexer_kv_heads")))
                    .or_else(|| kv.get(&key("qsa.indexer_head_count_kv")))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(1),
                indexer_head_dim,
                indexer_compress_ratio: kv
                    .get(&key("attention.indexer.compress_ratio"))
                    .or_else(|| kv.get(&key("attention.indexer.compress_ratios")))
                    .or_else(|| kv.get(&key("compress_ratios")))
                    .or_else(|| kv.get(&key("compress_ratio")))
                    .or_else(|| kv.get(&key("indexer_compress_ratio")))
                    .or_else(|| kv.get(&key("qsa.indexer_compress_ratio")))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(4),
                indexer_budget: kv
                    .get(&key("attention.indexer.budget"))
                    .or_else(|| kv.get(&key("attention.indexer.top_k")))
                    .or_else(|| kv.get(&key("attention.indexer.sparse_budget")))
                    .or_else(|| kv.get(&key("indexer_budget")))
                    .or_else(|| kv.get(&key("qsa.indexer_budget")))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(2048),
            })
        } else {
            None
        };

        let ple_flag = kv
            .get(&key("ple"))
            .and_then(GgufMetaValue::as_bool)
            .unwrap_or(false);
        let ple_layers_present = kv.get(&key("ple.layers")).is_some_and(|v| {
            v.as_bool().unwrap_or(true)
                && v.as_u32() != Some(0)
                && v.array_len() != Some(0)
        });
        let has_ple_keys = ple_layers_present
            || kv.contains_key(&key("ngram_vocab_size_base"))
            || kv.contains_key(&key("ple.ngram_vocab_size_base"))
            || kv.contains_key(&key("ple_embed_dim"))
            || kv.contains_key(&key("ple.embed_dim"))
            || (is_qwen4_arch
                && (kv.contains_key(&key("ngram_size"))
                    || kv.contains_key(&key("ple.ngram_size"))));
        let ple = if ple_flag || has_ple_keys {
            Some(PleConfig {
                layer_id: kv
                    .get(&key("ple.layer_id"))
                    .or_else(|| kv.get(&key("ple_layer_id")))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(1),
                ngram_size: kv
                    .get(&key("ple.ngram_size"))
                    .or_else(|| kv.get(&key("ngram_size")))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(3),
                heads_per_ngram: kv
                    .get(&key("ple.heads_per_ngram"))
                    .or_else(|| kv.get(&key("heads_per_ngram")))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(8),
                split_ngram_parts: kv
                    .get(&key("ple.split_ngram_parts"))
                    .or_else(|| kv.get(&key("split_ngram_parts")))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(128),
                conv_kernel_size: kv
                    .get(&key("ple.conv_kernel_size"))
                    .or_else(|| kv.get(&key("ple_conv_kernel_size")))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(4),
                conv_dilation: kv
                    .get(&key("ple.conv_dilation"))
                    .or_else(|| kv.get(&key("ple_conv_dilation")))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(3),
                embed_dim: kv
                    .get(&key("ple.embed_dim"))
                    .or_else(|| kv.get(&key("ple_embed_dim")))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(hidden_size),
            })
        } else {
            None
        };

        let mla = kv
            .get(&key("attention.kv_lora_rank"))
            .and_then(GgufMetaValue::as_u32)
            .filter(|&v| v > 0)
            .map(|kv_lora| {
                let qk_rope_head_dim = kv
                    .get(&key("rope.dimension_count"))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(64);
                let v_head_dim = kv
                    .get(&key("attention.value_length_mla"))
                    .or_else(|| kv.get(&key("attention.v_head_dim")))
                    .or_else(|| kv.get(&key("attention.value_length")))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(128);
                let qk_nope_head_dim = kv
                    .get(&key("attention.qk_nope_head_dim"))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or_else(|| {
                        match kv
                            .get(&key("attention.key_length_mla"))
                            .and_then(GgufMetaValue::as_u32)
                        {
                            Some(kl_mla) if kl_mla >= v_head_dim && kl_mla > qk_rope_head_dim => {
                                kl_mla - qk_rope_head_dim
                            }
                            Some(kl_mla) => kl_mla,
                            None if raw_head_dim > qk_rope_head_dim => {
                                raw_head_dim - qk_rope_head_dim
                            }
                            None => 128,
                        }
                    });
                MlaConfig {
                    kv_lora_rank: kv_lora,
                    q_lora_rank: kv
                        .get(&key("attention.q_lora_rank"))
                        .and_then(GgufMetaValue::as_u32)
                        .filter(|&v| v > 0),
                    qk_nope_head_dim,
                    qk_rope_head_dim,
                    v_head_dim,
                }
            });

        let shared_kv_layers = kv
            .get(&key("attention.shared_kv_layers"))
            .or_else(|| kv.get(&key("shared_kv_layers")))
            .or_else(|| kv.get(&key("num_kv_shared_layers")))
            .and_then(GgufMetaValue::as_u32)
            .unwrap_or(0);
        let leading_dense_layers = kv
            .get(&key("leading_dense_block_count"))
            .or_else(|| kv.get(&key("first_k_dense_replace")))
            .and_then(GgufMetaValue::as_u32)
            .unwrap_or(0);
        let moe_sigmoid_router = kv
            .get(&key("expert_gating_func"))
            .and_then(GgufMetaValue::as_u32)
            .is_some_and(|v| v == 2);
        let moe_routed_scaling_factor = kv
            .get(&key("expert_weights_scale"))
            .and_then(GgufMetaValue::as_f32)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0);
        let parallel_dense_and_moe = is_gemma4 && moe.is_some() && intermediate_size > 0;
        let dflash = if arch_str == "dflash"
            || kv.contains_key(&key("target_layers"))
            || kv.contains_key("dflash.target_layers")
        {
            let df_kv = |suffix: &str| {
                kv.get(&key(suffix))
                    .or_else(|| kv.get(&format!("dflash.{suffix}")))
            };
            let target_val = df_kv("target_layers")
                .or_else(|| df_kv("target_layer_ids"));
            // GGUF exports integer arrays (U8/U16/U32/I32/U64) as U32Array; also keep string fallback.
            let target_layer_ids = target_val
                .and_then(|v| {
                    v.as_u32_slice().map(|s| s.to_vec()).or_else(|| {
                        v.as_str().map(|s| {
                            s.split(',')
                                .filter_map(|p| p.trim().parse::<u32>().ok())
                                .collect::<Vec<u32>>()
                        })
                    })
                })
                .unwrap_or_default();
            let target_layers_count = if !target_layer_ids.is_empty() {
                target_layer_ids.len() as u32
            } else {
                target_val
                    .and_then(|v| v.array_len().or_else(|| v.as_u32()))
                    .unwrap_or(0)
            };
            Some(DFlashConfig {
                target_layers_count,
                target_layer_ids,
                block_size: df_kv("block_size")
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(8),
                mask_token_id: df_kv("mask_token_id")
                    .and_then(GgufMetaValue::as_u32)
                    .or_else(|| {
                        kv.get("tokenizer.ggml.mask_token_id")
                            .and_then(GgufMetaValue::as_u32)
                    }),
                conv_group_size: df_kv("conv_group_size")
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(16),
                selector_rank: df_kv("selector_rank")
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(256),
                selector_top_k: df_kv("selector_top_k")
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(16),
                is_causal: df_kv("is_causal")
                    .or_else(|| df_kv("attention.causal"))
                    .and_then(GgufMetaValue::as_bool)
                    .unwrap_or(true),
            })
        } else {
            None
        };

        Ok(Self {
            arch,
            model_type: arch_str,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            rope_neox,
            max_seq_len,
            layer_kinds,
            moe,
            tie_word_embeddings,
            bos_token_id,
            eos_token_ids,
            gdn_defaults,
            gdn_tiled_heads,
            qwen4_hc,
            qsa,
            ple,
            activation,
            rms_norm_add_one,
            has_post_attn_norm,
            has_post_ffn_norm,
            has_qkv_bias,
            has_qk_norm,
            has_v_norm,
            embed_scale,
            query_pre_attn_scalar,
            attn_logit_softcapping,
            final_logit_softcapping,
            rope_local_theta,
            rope_scaling,
            global_head_dim,
            num_global_kv_heads,
            global_k_eq_v,
            global_partial_rotary_factor,
            attn_output_gate,
            mtp_num_hidden_layers,
            mla,
            shared_kv_layers,
            leading_dense_layers,
            moe_sigmoid_router,
            moe_routed_scaling_factor,
            parallel_dense_and_moe,
            swa_partial_rotary_factor,
            dflash,
            mlx_quant_bits: None,
            mlx_quant_group_size: None,
        })
    }

    pub fn tiny_dense() -> Self {
        Self {
            arch: ArchitectureKind::DenseTransformer,
            model_type: "llama".into(),
            vocab_size: 256,
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            rope_neox: true,
            max_seq_len: 512,
            layer_kinds: vec![LayerKind::FullAttention, LayerKind::FullAttention],
            moe: None,
            tie_word_embeddings: false,
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
            gdn_defaults: None,
            gdn_tiled_heads: false,
            qwen4_hc: None,
            qsa: None,
            ple: None,
            ..Self::default()
        }
    }

    pub fn tiny_moe() -> Self {
        Self {
            arch: ArchitectureKind::MixtureOfExperts,
            model_type: "qwen3_moe".into(),
            vocab_size: 256,
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            rope_neox: true,
            max_seq_len: 512,
            layer_kinds: vec![LayerKind::FullAttention, LayerKind::FullAttention],
            moe: Some(MoeConfig {
                num_experts: 4,
                num_experts_per_tok: 2,
                moe_intermediate_size: 64,
                shared_expert_intermediate_size: Some(64),
                norm_topk_prob: true,
            }),
            tie_word_embeddings: false,
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
            gdn_defaults: None,
            gdn_tiled_heads: false,
            qwen4_hc: None,
            qsa: None,
            ple: None,
            ..Self::default()
        }
    }

    pub fn tiny_qwen3() -> Self {
        Self {
            model_type: "qwen3".into(),
            num_layers: 2,
            layer_kinds: vec![LayerKind::FullAttention, LayerKind::FullAttention],
            has_qk_norm: true,
            ..Self::default()
        }
    }

    pub fn tiny_mistral() -> Self {
        Self {
            model_type: "mistral".into(),
            num_layers: 2,
            rope_neox: true,
            layer_kinds: vec![
                LayerKind::SlidingWindowAttention { window: 32 },
                LayerKind::SlidingWindowAttention { window: 32 },
            ],
            ..Self::default()
        }
    }

    pub fn tiny_gemma2() -> Self {
        Self {
            model_type: "gemma2".into(),
            num_layers: 2,
            layer_kinds: vec![
                LayerKind::SlidingWindowAttention { window: 32 },
                LayerKind::FullAttention,
            ],
            activation: ActivationKind::GeLuTanh,
            rms_norm_add_one: true,
            has_post_attn_norm: true,
            has_post_ffn_norm: true,
            embed_scale: Some(8.0),
            query_pre_attn_scalar: Some(16.0),
            attn_logit_softcapping: Some(50.0),
            final_logit_softcapping: Some(30.0),
            tie_word_embeddings: true,
            ..Self::default()
        }
    }

    pub fn tiny_gemma3() -> Self {
        Self {
            model_type: "gemma3_text".into(),
            num_layers: 2,
            layer_kinds: vec![
                LayerKind::SlidingWindowAttention { window: 32 },
                LayerKind::FullAttention,
            ],
            activation: ActivationKind::GeLuTanh,
            rms_norm_add_one: true,
            has_post_attn_norm: true,
            has_post_ffn_norm: true,
            has_qk_norm: true,
            embed_scale: Some(8.0),
            query_pre_attn_scalar: Some(16.0),
            rope_theta: 1_000_000.0,
            rope_local_theta: Some(10_000.0),
            tie_word_embeddings: true,
            ..Self::default()
        }
    }

    pub fn tiny_gemma4() -> Self {
        Self {
            model_type: "gemma4_text".into(),
            num_layers: 2,
            layer_kinds: vec![
                LayerKind::SlidingWindowAttention { window: 32 },
                LayerKind::FullAttention,
            ],
            activation: ActivationKind::GeLuTanh,
            rms_norm_add_one: false,
            has_post_attn_norm: true,
            has_post_ffn_norm: true,
            has_qk_norm: true,
            has_v_norm: true,
            embed_scale: Some(8.0),
            query_pre_attn_scalar: Some(1.0),
            final_logit_softcapping: Some(30.0),
            rope_theta: 1_000_000.0,
            rope_local_theta: Some(10_000.0),
            rope_scaling: RopeScaling::Proportional {
                partial_rotary_factor: 0.25,
            },
            global_head_dim: Some(32),
            num_global_kv_heads: Some(1),
            global_k_eq_v: true,
            global_partial_rotary_factor: Some(0.25),
            tie_word_embeddings: true,
            ..Self::default()
        }
    }

    pub fn tiny_hybrid_gdn() -> Self {
        let gdn = GdnDefaults {
            qk_heads: 2,
            value_heads: 4,
            state_dim: 16,
            conv_width: 3,
        };
        Self {
            arch: ArchitectureKind::HybridAttentionGdn,
            model_type: "qwen3_next".into(),
            vocab_size: 256,
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            rope_neox: true,
            max_seq_len: 512,
            layer_kinds: vec![
                LayerKind::GatedDeltaNet {
                    qk_heads: gdn.qk_heads,
                    value_heads: gdn.value_heads,
                    state_dim: gdn.state_dim,
                    conv_width: gdn.conv_width,
                },
                LayerKind::FullAttention,
            ],
            moe: None,
            tie_word_embeddings: false,
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
            gdn_defaults: Some(gdn),
            qwen4_hc: None,
            qsa: None,
            ple: None,
            ..Self::default()
        }
    }

    pub fn qwen4_35b_a3b() -> Self {
        let gdn = GdnDefaults {
            qk_heads: 16,
            value_heads: 32,
            state_dim: 128,
            conv_width: 3,
        };
        let mut layer_kinds = Vec::with_capacity(40);
        for l in 0..40 {
            if (l + 1) % 4 == 0 {
                layer_kinds.push(LayerKind::FullAttention);
            } else {
                layer_kinds.push(LayerKind::GatedDeltaNet {
                    qk_heads: gdn.qk_heads,
                    value_heads: gdn.value_heads,
                    state_dim: gdn.state_dim,
                    conv_width: gdn.conv_width,
                });
            }
        }
        Self {
            arch: ArchitectureKind::HybridAttentionGdn,
            model_type: "qwen4_moe".into(),
            vocab_size: 248_320,
            hidden_size: 2048,
            intermediate_size: 8192,
            num_layers: 40,
            num_heads: 16,
            num_kv_heads: 2,
            head_dim: 256,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            rope_neox: true,
            max_seq_len: 1_048_576,
            layer_kinds,
            moe: Some(MoeConfig {
                num_experts: 256,
                num_experts_per_tok: 8,
                moe_intermediate_size: 512,
                shared_expert_intermediate_size: Some(512),
                norm_topk_prob: true,
            }),
            tie_word_embeddings: false,
            bos_token_id: Some(248_044),
            eos_token_ids: vec![248_044, 248_046],
            gdn_defaults: Some(gdn),
            qwen4_hc: Some(Qwen4HyperConnConfig {
                hc_count: 4,
                hc_lowrank: 256,
            }),
            qsa: Some(QsaConfig {
                partial_rotary_factor: 0.25,
                output_gate_sigmoid: true,
                indexer_n_heads: 4,
                indexer_kv_heads: 1,
                indexer_head_dim: 128,
                indexer_compress_ratio: 4,
                indexer_budget: 2048,
            }),
            ple: Some(PleConfig {
                layer_id: 1,
                ngram_size: 3,
                heads_per_ngram: 8,
                split_ngram_parts: 128,
                conv_kernel_size: 4,
                conv_dilation: 3,
                embed_dim: 2048,
            }),
            has_qk_norm: true,
            attn_output_gate: Some(AttnOutputGateKind::Sigmoid),
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum GgufMetaValue {
    U32(u32),
    I32(i32),
    F32(f32),
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    String(String),
    ArrayLen(u32),
    U32Array(Vec<u32>),
    BoolArray(Vec<bool>),
}

impl GgufMetaValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::I64(v) if v >= 0 => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u32_slice(&self) -> Option<&[u32]> {
        match self {
            Self::U32Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_bool_slice(&self) -> Option<&[bool]> {
        match self {
            Self::BoolArray(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn array_len(&self) -> Option<u32> {
        match self {
            Self::ArrayLen(n) => Some(*n),
            Self::U32Array(v) => u32::try_from(v.len()).ok(),
            Self::BoolArray(v) => u32::try_from(v.len()).ok(),
            _ => None,
        }
    }
}

fn req_u32(val: &Value, key: &str) -> Result<u32, IrError> {
    val.get(key)
        .and_then(Value::as_u64)
        .map(|v| v as u32)
        .ok_or_else(|| IrError::InvalidConfig(format!("missing integer field {key}")))
}

fn kv_u32(kv: &HashMap<String, GgufMetaValue>, key: &str) -> Result<u32, IrError> {
    kv.get(key)
        .and_then(GgufMetaValue::as_u32)
        .ok_or_else(|| IrError::InvalidConfig(format!("missing GGUF key {key}")))
}

fn parse_hf_rope_scaling(obj: Option<&Value>) -> RopeScaling {
    let Some(rs) = obj else {
        return RopeScaling::None;
    };
    let rtype = rs
        .get("rope_type")
        .or_else(|| rs.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("default");
    let factor = rs.get("factor").and_then(Value::as_f64).unwrap_or(1.0) as f32;
    match rtype {
        "linear" => RopeScaling::Linear { factor },
        "llama3" => RopeScaling::Llama3 {
            factor,
            low_freq_factor: rs
                .get("low_freq_factor")
                .and_then(Value::as_f64)
                .unwrap_or(1.0) as f32,
            high_freq_factor: rs
                .get("high_freq_factor")
                .and_then(Value::as_f64)
                .unwrap_or(4.0) as f32,
            original_max_position_embeddings: rs
                .get("original_max_position_embeddings")
                .and_then(Value::as_u64)
                .unwrap_or(8192) as u32,
        },
        "yarn" => RopeScaling::Yarn {
            factor,
            beta_fast: rs
                .get("beta_fast")
                .and_then(Value::as_f64)
                .unwrap_or(32.0) as f32,
            beta_slow: rs
                .get("beta_slow")
                .and_then(Value::as_f64)
                .unwrap_or(1.0) as f32,
            original_max_position_embeddings: rs
                .get("original_max_position_embeddings")
                .and_then(Value::as_u64)
                .unwrap_or(32_768) as u32,
            mscale: rs.get("mscale").and_then(Value::as_f64).unwrap_or(1.0) as f32,
            mscale_all_dim: rs
                .get("mscale_all_dim")
                .and_then(Value::as_f64)
                .unwrap_or(0.0) as f32,
        },
        "proportional" => RopeScaling::Proportional {
            partial_rotary_factor: rs
                .get("partial_rotary_factor")
                .and_then(Value::as_f64)
                .unwrap_or(1.0) as f32,
        },
        _ => RopeScaling::None,
    }
}

fn build_layer_kinds(
    text: &Value,
    arch_norm: &str,
    num_layers: u32,
    sliding_window: Option<u32>,
    gdn_defaults: Option<GdnDefaults>,
) -> Result<Vec<LayerKind>, IrError> {
    if let Some(arr) = text.get("layer_types").and_then(Value::as_array) {
        if arr.len() != num_layers as usize {
            return Err(IrError::InvalidConfig(format!(
                "layer_types len {} != num_hidden_layers {}",
                arr.len(),
                num_layers
            )));
        }
        let gdn = gdn_defaults.unwrap_or(GdnDefaults {
            qk_heads: 16,
            value_heads: 48,
            state_dim: 128,
            conv_width: 3,
        });
        let mut out = Vec::with_capacity(arr.len());
        for entry in arr {
            let kind = match entry.as_str().unwrap_or("full_attention") {
                "linear_attention" | "gated_delta_net" | "mamba" => LayerKind::GatedDeltaNet {
                    qk_heads: gdn.qk_heads,
                    value_heads: gdn.value_heads,
                    state_dim: gdn.state_dim,
                    conv_width: gdn.conv_width,
                },
                "sliding_attention" => LayerKind::SlidingWindowAttention {
                    window: sliding_window.unwrap_or(512),
                },
                _ => LayerKind::FullAttention,
            };
            out.push(kind);
        }
        return Ok(out);
    }

    let full_interval = text
        .get("full_attention_interval")
        .and_then(Value::as_u64)
        .map(|v| v as u32);
    let sliding_pattern = text
        .get("sliding_window_pattern")
        .or_else(|| text.get("_sliding_window_pattern"))
        .and_then(Value::as_u64)
        .map(|v| v as u32);
    let mut out = Vec::with_capacity(num_layers as usize);
    for l in 0..num_layers {
        if let (Some(interval), Some(gdn)) = (full_interval, gdn_defaults)
            && interval > 1
            && (l + 1) % interval != 0
        {
            out.push(LayerKind::GatedDeltaNet {
                qk_heads: gdn.qk_heads,
                value_heads: gdn.value_heads,
                state_dim: gdn.state_dim,
                conv_width: gdn.conv_width,
            });
        } else if let Some(pat) = sliding_pattern
            && pat > 1
        {
            if (l + 1) % pat == 0 {
                out.push(LayerKind::FullAttention);
            } else {
                out.push(LayerKind::SlidingWindowAttention {
                    window: sliding_window.unwrap_or(512),
                });
            }
        } else if let Some(w) = sliding_window
            && w > 0
        {
            let is_sliding = match arch_norm {
                "gemma2" => l % 2 == 0,
                "mistral" | "mixtral" | "mistral3" => true,
                _ => l % 2 == 1,
            };
            if is_sliding {
                out.push(LayerKind::SlidingWindowAttention { window: w });
            } else {
                out.push(LayerKind::FullAttention);
            }
        } else {
            out.push(LayerKind::FullAttention);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod mlx_config_tests {
    use super::ModelConfig;

    #[test]
    fn parses_mlx_affine_and_ignores_awq_gptq_quant_config() {
        let mlx_json = r#"{
            "model_type": "qwen2",
            "vocab_size": 1024,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "quantization": {"bits": 6, "group_size": 64, "mode": "affine"}
        }"#;
        let cfg = ModelConfig::from_hf_config_json(mlx_json).unwrap();
        assert_eq!(cfg.mlx_quant_bits, Some(6));
        assert_eq!(cfg.mlx_quant_group_size, Some(64));

        let awq_json = r#"{
            "model_type": "qwen2",
            "vocab_size": 1024,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "quantization_config": {"bits": 4, "group_size": 128, "quant_method": "awq"}
        }"#;
        let awq = ModelConfig::from_hf_config_json(awq_json).unwrap();
        assert_eq!(awq.mlx_quant_bits, None);
        assert_eq!(awq.mlx_quant_group_size, None);
    }
}

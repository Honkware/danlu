use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrecisionClass {
    NeverQuantizeF32,
    NeverQuantizeBf16,
    HighPrecisionWeight,
    LowBitWeight,
}

// SOURCE_REF: ikawrakow/ik_llama.cpp/src/llama-quantize.cpp
// SOURCE_REF: gpillon/ignis/crates/artifact/src/inventory.rs
pub fn classify_tensor_name(
    name: &str,
    layer: Option<u32>,
    num_layers: u32,
) -> PrecisionClass {
    let lower = name.to_ascii_lowercase();
    if lower.contains("a_log")
        || lower.contains("dt_bias")
        || lower.contains("ssm_a")
        || lower.contains("ssm_dt")
        || lower.contains("scale_divisor")
    {
        return PrecisionClass::NeverQuantizeF32;
    }
    if lower.contains("norm")
        || lower.contains("conv1d")
        || lower.contains("shortconv")
        || lower.contains("a_b_proj")
        || lower.contains("ffn_gate_inp")
        || lower.contains(".gate.weight")
        || lower.contains("shared_expert_gate")
        || lower.contains("hc_attn")
        || lower.contains("hc_ffn")
    {
        return PrecisionClass::NeverQuantizeBf16;
    }
    if lower.contains("token_embd")
        || lower.contains("embed_tokens")
        || lower.contains("lm_head")
        || lower.contains("output.weight")
        || lower.contains("mtp")
        || lower.contains("dflash")
        || lower.contains("shared_expert")
    {
        return PrecisionClass::HighPrecisionWeight;
    }
    if let Some(l) = layer
        && num_layers >= 4
        && (l == 0 || l + 1 == num_layers)
        && (lower.contains("q_proj")
            || lower.contains("k_proj")
            || lower.contains("v_proj")
            || lower.contains("o_proj")
            || lower.contains("attn_"))
    {
        return PrecisionClass::HighPrecisionWeight;
    }
    PrecisionClass::LowBitWeight
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Exl3Codebook {
    ThreeInst = 0,
    Mcg = 1,
    Mul1 = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightFormat {
    Bf16,
    F16,
    F32,
    Q4_0,
    Q5_0,
    Q8_0,
    Q4K,
    Q4KR4,
    Q5K,
    Q6K,
    Q6KR4,
    Iq4Nl,
    Iq4Xs,
    Iq4Ks,
    Iq4KsR4,
    Nvfp4Gguf,
    Nvfp4RowMajor,
    Nvfp4Sm120Swizzled,
    Exl3Trellis { k_x2: u8, codebook: Exl3Codebook },
}

impl WeightFormat {
    pub const fn bits_per_weight(self) -> f64 {
        match self {
            Self::F32 => 32.0,
            Self::Bf16 | Self::F16 => 16.0,
            Self::Q8_0 => 8.5,
            Self::Q6K | Self::Q6KR4 => 6.5625,
            Self::Q5_0 | Self::Q5K => 5.5,
            Self::Q4_0 | Self::Q4K | Self::Q4KR4 | Self::Iq4Nl => 4.5,
            Self::Iq4Xs | Self::Iq4Ks | Self::Iq4KsR4 => 4.25,
            Self::Nvfp4Gguf | Self::Nvfp4RowMajor | Self::Nvfp4Sm120Swizzled => 4.5,
            Self::Exl3Trellis { k_x2, .. } => (k_x2 as f64) * 0.5,
        }
    }

    // SOURCE_REF: ikawrakow/ik_llama.cpp/src/llama-quantize.cpp
    pub const fn allows_row_gather(self) -> bool {
        !matches!(
            self,
            Self::Q4KR4 | Self::Q6KR4 | Self::Iq4KsR4 | Self::Nvfp4Sm120Swizzled
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvCodecKind {
    Bf16,
    Nvfp4Row144,
    PlanarRot { k_bits: u8, v_bits: u8 },
    IsoRot { k_bits: u8, v_bits: u8 },
    TurboQjl { k_bits: u8, v_bits: u8 },
    HqE8_2b,
}

impl KvCodecKind {
    // Total bytes for K + V of one head at one token position.
    pub const fn bytes_per_head_token(self, head_dim: u32) -> usize {
        let d = head_dim as usize;
        match self {
            Self::Bf16 => d * 4,
            Self::Nvfp4Row144 => 2 * (d / 2 + d / 16),
            Self::PlanarRot { k_bits, v_bits }
            | Self::IsoRot { k_bits, v_bits }
            | Self::TurboQjl { k_bits, v_bits } => {
                let k_bytes = (d * k_bits as usize).div_ceil(8) + 4;
                let v_bytes = (d * v_bits as usize).div_ceil(8) + 4;
                k_bytes + v_bytes
            }
            // SOURCE_REF: gpillon/ignis/crates/core/src/kv_format.rs
            Self::HqE8_2b => ((d * 2).div_ceil(8) + 8) * 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvLayerPolicy {
    SwaRingExact {
        window: u32,
    },
    GlobalDirectCompressed {
        codec: KvCodecKind,
        sink_tokens: u32,
        recent_ring: u32,
        band_keys: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HarvestMode {
    MaskFill,
    Shifted,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DraftPlan {
    pub harvest_mode: HarvestMode,
    pub tap_layer_ids: Vec<u32>,
    pub block_size: u32,
    pub conv_kernel_size: u32,
    pub conv_group_size: u32,
    pub xpress_rank: u32,
    pub xpress_passes: u32,
    pub vocab_trim_size: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SmartQuantTier {
    /// Critical control, norm, router, GDN, MLA latent, QSA indexer, and super-weight tensors.
    Tier0Critical,
    /// Sensitive embeddings, output head, boundary layers, V/O projections, and shared experts.
    Tier1HighPrecision,
    /// Bulk middle-layer routed MoE experts, dense FFN, and Q/K projections.
    Tier2BulkQuant,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SmartQuantReason {
    ScalarState,
    Norm,
    MoeRouter,
    GdnControl,
    MlaLatentOrRope,
    QsaIndexer,
    SuperWeightDownProj,
    EmbeddingOrHead,
    DraftOrMtp,
    BoundaryLayer,
    AttnValueOrOut,
    SharedExpert,
    BulkExpertOrFfn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SmartTensorDecision {
    pub tier: SmartQuantTier,
    pub precision: PrecisionClass,
    pub format: WeightFormat,
    pub reason: SmartQuantReason,
}

/// Sensitivity-aware mixed-precision policy (`--quant smart`) combining Unsloth Dynamic 3.0,
/// Super Weights (arXiv:2411.07191), and `lookatmyquant` thinking-trace sensitivity tiers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmartQuantPolicy {
    pub tier0_control_format: WeightFormat,
    pub tier0_proj_format: WeightFormat,
    pub tier1_format: WeightFormat,
    pub tier1_attn_format: WeightFormat,
    pub tier2_format: WeightFormat,
    pub super_weight_layers: u32,
    pub boundary_layers: u32,
    pub spike_layers: Vec<u32>,
    pub thinking_trace_boost: bool,
}

impl Default for SmartQuantPolicy {
    fn default() -> Self {
        Self::for_gguf_q4k()
    }
}

impl SmartQuantPolicy {
    pub fn for_gguf_q4k() -> Self {
        Self {
            tier0_control_format: WeightFormat::F16,
            tier0_proj_format: WeightFormat::Q8_0,
            tier1_format: WeightFormat::Q6K,
            tier1_attn_format: WeightFormat::Q8_0,
            tier2_format: WeightFormat::Q4K,
            super_weight_layers: 3,
            boundary_layers: 1,
            spike_layers: Vec::new(),
            thinking_trace_boost: true,
        }
    }

    pub fn for_nvfp4() -> Self {
        Self {
            tier0_control_format: WeightFormat::F16,
            tier0_proj_format: WeightFormat::Q8_0,
            tier1_format: WeightFormat::Q8_0,
            tier1_attn_format: WeightFormat::Q8_0,
            tier2_format: WeightFormat::Nvfp4Sm120Swizzled,
            super_weight_layers: 3,
            boundary_layers: 1,
            spike_layers: Vec::new(),
            thinking_trace_boost: true,
        }
    }

    pub fn for_exl3(k_x2: u8, codebook: Exl3Codebook) -> Self {
        Self {
            tier0_control_format: WeightFormat::F16,
            tier0_proj_format: WeightFormat::Q8_0,
            tier1_format: WeightFormat::Q6K,
            tier1_attn_format: WeightFormat::Q8_0,
            tier2_format: WeightFormat::Exl3Trellis { k_x2, codebook },
            super_weight_layers: 3,
            boundary_layers: 1,
            spike_layers: Vec::new(),
            thinking_trace_boost: true,
        }
    }

    pub fn with_super_weight_layers(mut self, layers: u32) -> Self {
        self.super_weight_layers = layers;
        self
    }

    pub fn with_spike_layers(mut self, layers: Vec<u32>) -> Self {
        self.spike_layers = layers;
        self
    }

    pub fn with_thinking_trace_boost(mut self, boost: bool) -> Self {
        self.thinking_trace_boost = boost;
        self
    }

    pub fn parse_layer_from_name(name: &str) -> Option<u32> {
        for marker in ["layers.", "blk."] {
            if let Some(pos) = name.find(marker) {
                let rest = &name[pos + marker.len()..];
                let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                if !digits.is_empty()
                    && let Ok(idx) = digits.parse::<u32>()
                {
                    return Some(idx);
                }
            }
        }
        None
    }

    pub fn classify(
        &self,
        name: &str,
        layer: Option<u32>,
        num_layers: u32,
    ) -> SmartTensorDecision {
        let lower = name.to_ascii_lowercase();
        let eff_layer = layer.or_else(|| Self::parse_layer_from_name(&lower));

        if lower.contains("a_log")
            || lower.contains("dt_bias")
            || lower.contains("ssm_a")
            || lower.contains("ssm_dt")
            || lower.contains("scale_divisor")
        {
            return SmartTensorDecision {
                tier: SmartQuantTier::Tier0Critical,
                precision: PrecisionClass::NeverQuantizeF32,
                format: WeightFormat::F32,
                reason: SmartQuantReason::ScalarState,
            };
        }

        if lower.contains("norm") {
            return SmartTensorDecision {
                tier: SmartQuantTier::Tier0Critical,
                precision: PrecisionClass::NeverQuantizeBf16,
                format: self.tier0_control_format,
                reason: SmartQuantReason::Norm,
            };
        }

        if lower.contains("ffn_gate_inp")
            || lower.contains(".gate.weight")
            || lower.contains(".router.")
            || lower.contains("mlp.gate.")
            || lower.contains("shared_expert_gate")
        {
            return SmartTensorDecision {
                tier: SmartQuantTier::Tier0Critical,
                precision: PrecisionClass::NeverQuantizeBf16,
                format: self.tier0_control_format,
                reason: SmartQuantReason::MoeRouter,
            };
        }

        if lower.contains("in_proj_a")
            || lower.contains("in_proj_b")
            || lower.contains("a_b_proj")
            || lower.contains("ssm_alpha")
            || lower.contains("ssm_beta")
            || lower.contains("conv1d")
            || lower.contains("shortconv")
            || lower.contains("ssm_out")
            || lower.contains("linear_attn.out_proj")
            || lower.contains("hc_attn")
            || lower.contains("hc_ffn")
            || lower.contains("hyper_conn")
        {
            let fmt = if lower.contains("conv1d")
                || lower.contains("shortconv")
                || lower.contains("hc_attn")
                || lower.contains("hc_ffn")
            {
                self.tier0_control_format
            } else {
                self.tier0_proj_format
            };
            return SmartTensorDecision {
                tier: SmartQuantTier::Tier0Critical,
                precision: PrecisionClass::NeverQuantizeBf16,
                format: fmt,
                reason: SmartQuantReason::GdnControl,
            };
        }

        if lower.contains("kv_a_proj")
            || lower.contains("attn_kv_a")
            || lower.contains("wkv_a")
            || lower.contains("q_a_proj")
            || lower.contains("attn_q_a")
            || lower.contains("k_rope")
            || lower.contains("k_pe")
        {
            return SmartTensorDecision {
                tier: SmartQuantTier::Tier0Critical,
                precision: PrecisionClass::HighPrecisionWeight,
                format: self.tier0_proj_format,
                reason: SmartQuantReason::MlaLatentOrRope,
            };
        }

        if lower.contains("indexer") {
            return SmartTensorDecision {
                tier: SmartQuantTier::Tier0Critical,
                precision: PrecisionClass::HighPrecisionWeight,
                format: self.tier0_proj_format,
                reason: SmartQuantReason::QsaIndexer,
            };
        }

        let is_down_proj = lower.contains("down_proj") || lower.contains("ffn_down");
        let is_routed_expert = lower.contains("experts.")
            || lower.contains("experts_")
            || lower.contains("_exps");
        if is_down_proj
            && let Some(l) = eff_layer
            && (self.spike_layers.contains(&l)
                || (!is_routed_expert && l < self.super_weight_layers))
        {
            return SmartTensorDecision {
                tier: SmartQuantTier::Tier0Critical,
                precision: PrecisionClass::HighPrecisionWeight,
                format: self.tier0_proj_format,
                reason: SmartQuantReason::SuperWeightDownProj,
            };
        }

        if lower.contains("token_embd")
            || lower.contains("embed_tokens")
            || lower.contains("tok_embd")
            || lower.contains("lm_head")
            || lower.contains("output.weight")
            || lower.contains("per_layer_token_embd")
            || lower.contains("ple_embedding")
        {
            return SmartTensorDecision {
                tier: SmartQuantTier::Tier1HighPrecision,
                precision: PrecisionClass::HighPrecisionWeight,
                format: self.tier1_format,
                reason: SmartQuantReason::EmbeddingOrHead,
            };
        }

        if lower.contains("mtp") || lower.contains("nextn") || lower.contains("dflash") {
            return SmartTensorDecision {
                tier: SmartQuantTier::Tier1HighPrecision,
                precision: PrecisionClass::HighPrecisionWeight,
                format: self.tier1_format,
                reason: SmartQuantReason::DraftOrMtp,
            };
        }

        if let Some(l) = eff_layer
            && num_layers >= 4
            && self.boundary_layers > 0
            && (l < self.boundary_layers || l + self.boundary_layers >= num_layers)
        {
            return SmartTensorDecision {
                tier: SmartQuantTier::Tier1HighPrecision,
                precision: PrecisionClass::HighPrecisionWeight,
                format: self.tier1_format,
                reason: SmartQuantReason::BoundaryLayer,
            };
        }

        let is_attn_vo = lower.contains("v_proj")
            || lower.contains("o_proj")
            || lower.contains("attn_v")
            || lower.contains("attn_o")
            || lower.contains("attn_output")
            || lower.contains("kv_b_proj")
            || lower.contains("attn_kv_b")
            || (self.thinking_trace_boost
                && (lower.contains("attn_qkv") || lower.contains("qkv_proj")));
        if is_attn_vo {
            let fmt = if self.thinking_trace_boost {
                self.tier1_attn_format
            } else {
                self.tier1_format
            };
            return SmartTensorDecision {
                tier: SmartQuantTier::Tier1HighPrecision,
                precision: PrecisionClass::HighPrecisionWeight,
                format: fmt,
                reason: SmartQuantReason::AttnValueOrOut,
            };
        }

        if lower.contains("shared_expert") || lower.contains("shexp") {
            return SmartTensorDecision {
                tier: SmartQuantTier::Tier1HighPrecision,
                precision: PrecisionClass::HighPrecisionWeight,
                format: self.tier1_format,
                reason: SmartQuantReason::SharedExpert,
            };
        }

        SmartTensorDecision {
            tier: SmartQuantTier::Tier2BulkQuant,
            precision: PrecisionClass::LowBitWeight,
            format: self.tier2_format,
            reason: SmartQuantReason::BulkExpertOrFfn,
        }
    }

    pub fn quant_format_for(
        &self,
        name: &str,
        layer: Option<u32>,
        num_layers: u32,
    ) -> WeightFormat {
        self.classify(name, layer, num_layers).format
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_quant_tier0_critical_tensors() {
        let policy = SmartQuantPolicy::for_gguf_q4k();

        let cases = [
            ("blk.5.attn_norm.weight", Some(5), 40, SmartQuantReason::Norm),
            ("blk.5.ffn_gate_inp.weight", Some(5), 40, SmartQuantReason::MoeRouter),
            ("model.layers.4.mlp.gate.weight", Some(4), 40, SmartQuantReason::MoeRouter),
            ("model.layers.3.linear_attn.in_proj_a.weight", Some(3), 40, SmartQuantReason::GdnControl),
            ("model.layers.3.linear_attn.in_proj_b.weight", Some(3), 40, SmartQuantReason::GdnControl),
            ("model.layers.3.linear_attn.conv1d.weight", Some(3), 40, SmartQuantReason::GdnControl),
            ("blk.3.ssm_out.weight", Some(3), 40, SmartQuantReason::GdnControl),
            ("blk.7.attn_kv_a_mqa.weight", Some(7), 47, SmartQuantReason::MlaLatentOrRope),
            ("model.layers.7.self_attn.kv_a_proj_with_mqa.weight", Some(7), 47, SmartQuantReason::MlaLatentOrRope),
            ("blk.7.attn_k_rope.weight", Some(7), 47, SmartQuantReason::MlaLatentOrRope),
            ("blk.3.attention.indexer.wq_b.weight", Some(3), 40, SmartQuantReason::QsaIndexer),
            ("model.layers.1.mlp.down_proj.weight", Some(1), 40, SmartQuantReason::SuperWeightDownProj),
            ("blk.2.ffn_down.weight", Some(2), 40, SmartQuantReason::SuperWeightDownProj),
        ];

        for (name, layer, n_layers, expected_reason) in cases {
            let d = policy.classify(name, layer, n_layers);
            assert_eq!(d.tier, SmartQuantTier::Tier0Critical, "for {name}");
            assert_eq!(d.reason, expected_reason, "for {name}");
            assert!(
                matches!(
                    d.format,
                    WeightFormat::F32 | WeightFormat::F16 | WeightFormat::Bf16 | WeightFormat::Q8_0
                ),
                "unexpected tier0 format {:?} for {name}",
                d.format
            );
        }
    }

    #[test]
    fn smart_quant_tier1_and_tier2_and_spike_override() {
        let nvfp4 = SmartQuantPolicy::for_nvfp4().with_spike_layers(vec![11]);

        let emb = nvfp4.classify("token_embd.weight", None, 40);
        assert_eq!(emb.tier, SmartQuantTier::Tier1HighPrecision);
        assert_eq!(emb.format, WeightFormat::Q8_0);

        let head = nvfp4.classify("lm_head.weight", None, 40);
        assert_eq!(head.tier, SmartQuantTier::Tier1HighPrecision);
        assert_eq!(head.reason, SmartQuantReason::EmbeddingOrHead);

        let first = nvfp4.classify("blk.0.ffn_gate_exps.weight", None, 40);
        assert_eq!(first.tier, SmartQuantTier::Tier1HighPrecision);
        assert_eq!(first.reason, SmartQuantReason::BoundaryLayer);

        let last = nvfp4.classify("blk.39.ffn_up_exps.weight", None, 40);
        assert_eq!(last.tier, SmartQuantTier::Tier1HighPrecision);
        assert_eq!(last.reason, SmartQuantReason::BoundaryLayer);

        let attn_v = nvfp4.classify("blk.15.attn_v.weight", None, 40);
        assert_eq!(attn_v.tier, SmartQuantTier::Tier1HighPrecision);
        assert_eq!(attn_v.reason, SmartQuantReason::AttnValueOrOut);

        let attn_o = nvfp4.classify("model.layers.15.self_attn.o_proj.weight", None, 40);
        assert_eq!(attn_o.tier, SmartQuantTier::Tier1HighPrecision);
        assert_eq!(attn_o.reason, SmartQuantReason::AttnValueOrOut);

        let shexp = nvfp4.classify("blk.15.ffn_down_shexp.weight", None, 40);
        assert_eq!(shexp.tier, SmartQuantTier::Tier1HighPrecision);
        assert_eq!(shexp.reason, SmartQuantReason::SharedExpert);

        let spike_down = nvfp4.classify("blk.11.ffn_down_exps.weight", None, 40);
        assert_eq!(spike_down.tier, SmartQuantTier::Tier0Critical);
        assert_eq!(spike_down.reason, SmartQuantReason::SuperWeightDownProj);

        let mid_exps = nvfp4.classify("blk.15.ffn_gate_exps.weight", None, 40);
        assert_eq!(mid_exps.tier, SmartQuantTier::Tier2BulkQuant);
        assert_eq!(mid_exps.format, WeightFormat::Nvfp4Sm120Swizzled);
        assert_eq!(mid_exps.reason, SmartQuantReason::BulkExpertOrFfn);

        let exl3 = SmartQuantPolicy::for_exl3(9, Exl3Codebook::Mcg);
        let mid_ffn = exl3.classify("model.layers.15.mlp.up_proj.weight", None, 40);
        assert_eq!(mid_ffn.tier, SmartQuantTier::Tier2BulkQuant);
        assert_eq!(
            mid_ffn.format,
            WeightFormat::Exl3Trellis {
                k_x2: 9,
                codebook: Exl3Codebook::Mcg,
            }
        );
    }
}

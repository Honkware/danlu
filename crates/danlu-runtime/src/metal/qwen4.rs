use crate::loop_guard::{GuardAction, LoopGuard};
use crate::metal::dflash2::{
    MetalDFlash2Module, MetalDFlashSourcePaths, load_metal_dflash2_if_present,
    resolve_metal_dflash_paths,
};
use crate::metal::forward::{
    Exl3ScratchRefs, METAL_TOPK_CANDIDATES, METAL_TOPK_PARTS_CAP, encode_exl3_moe_experts,
    encode_gated_pair, encode_linear, encode_lm_head_logits, encode_lm_head_topk,
    push_metal_experts_bufs, push_metal_gated_pair_bufs, push_metal_linear_bufs, tg_1d,
};
use crate::metal::weights::{
    try_upload_metal_experts_raw_exl3, try_upload_metal_experts_raw_gguf, upload_bf16_linear,
    upload_metal_experts, upload_metal_gated_pair_with_gguf, upload_metal_linear_with_gguf,
};
use crate::metal::{
    MetalExperts, MetalGatedPair, MetalGgufExpertFormat, MetalKernels, MetalLinear,
    quantize_bf16_to_fp8_host,
};
use crate::qwen4::weights::read_f32_scalar;
use crate::qwen4::{
    DenseQuantMode, KvCacheMode, Qwen4Dims, Qwen4Options, Qwen4Profile, Qwen4RunStats, SpecMode,
};
use crate::sampling::{
    SamplingParams, TopKAdjustedOutcome, sample_logits_with_bias, sample_topk_candidates,
    sample_topk_candidates_with_adjustments,
};
use crate::suffix_spec::SuffixDrafter;
use crate::unified::forward::decode_guard_piece;
use crate::unified::weights::{
    load_expert_triples, load_f32_candidates, load_matrix_candidates, try_load_f32_candidates,
    try_load_matrix_candidates,
};
use crate::engine::RuntimeError;
use danlu_ir::model::ModelConfig;
use danlu_quant::msl::{
    MslGgufGroupedMoeParams, MslMoeFfnParams, MslMoeRouteParams, MslQwen4EmbedParams,
    MslQwen4GdnConvParams, MslQwen4GdnFrontendParams, MslQwen4GdnOutNormParams, MslQwen4GdnRecParams,
    MslQwen4GrDownParams, MslQwen4GrInjectParams, MslQwen4GrNormParams, MslQwen4GrUpParams,
    MslQwen4PleConvParams, MslQwen4PleDequantParams, MslQwen4PleGateParams, MslQwen4QsaAttnParams,
    MslQwen4QsaIdxParams, MslQwen4QsaMergeParams, MslQwen4QsaPrepParams, MslQwen4QsaTopkParams,
    build_msl_qwen4_module,
};
use danlu_quant::ple::{
    ExternalPleReader, PLE_INT4_ROW_BYTES, PLE_ROW_BYTES, PleInt4Row, PleIoMode, PleParams,
    decode_ple_row_int4, f32_to_e4m3fn,
};
use danlu_quant::{
    GgufArchive, HostPleStore, MetalBuffer, MetalComputeEncoder, MetalContext, MetalEncodeQosGuard,
    MetalLibrary, MetalPipeline, MetalResidencyGuard, MtlSize, NgramHistory, PLE_NGRAM_HEADS,
    PLE_TOKEN_BYTES, QuantError, SafetensorsArchive, TensorSource, Tokenizer,
};
use danlu_sched::spec::{
    AdaptiveDraftConfig, AdaptiveDraftPolicy, DraftScratch, SpecTreeVerifyOutcome,
    SpeculativeVerifier, SplitMix64,
};
use danlu_sched::voi::{
    BayesianCeilingReport, BayesianVoiArbiter, MAX_SPEC_TREE_NODES, SpecDrafterSource,
    SpecTreeCandidate, SpecTreePlan,
};
use danlu_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, MaskResult, TokenBitmask};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub const QWEN4_METAL_T_CHUNK: usize = 16;
pub const QWEN4_METAL_QSA_SPLITS: usize = 16;
const QWEN4_MAX_DFLASH_TAPS: usize = 16;
type Qwen4TreeVerifyOutput = (Vec<f32>, Vec<u32>, [NgramHistory; QWEN4_METAL_T_CHUNK]);

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MslQwen4TreeGdnParams {
    parent_idx: [i32; 16],
    commit_nodes: [u32; 16],
    t_count: u32,
    d_tot: u32,
    qk_heads: u32,
    v_heads: u32,
    head_dim: u32,
    commit_len: u32,
    tiled_heads: u32,
    ring_cap: u32,
    ring_head: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MslQwen4TreePleConvParams {
    parent_idx: [i32; 16],
    commit_nodes: [u32; 16],
    t_count: u32,
    sh_dim: u32,
    commit_len: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MslQwen4TreeQsaPrepParams {
    tree_depth: [u32; 16],
    t_count: u32,
    start_pos: u32,
    n_q: u32,
    n_kv: u32,
    n_idx: u32,
    head_dim: u32,
    idx_head_dim: u32,
    rotary_dim: u32,
    kv_is_int8: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MslQwen4TreeQsaAttnParams {
    tree_mask: [u32; 16],
    t_count: u32,
    start_pos: u32,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    num_splits: u32,
    kv_is_int8: u32,
    budget_blocks: u32,
    attn_scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MslQwen4TreeQsaCompactParams {
    commit_nodes: [u32; 16],
    start_pos: u32,
    commit_len: u32,
    n_kv: u32,
    head_dim: u32,
    idx_head_dim: u32,
    kv_is_int8: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MslQwen4MtpPrepParams {
    t_count: u32,
    h_dim: u32,
    s_streams: u32,
    eps: f32,
    add_one: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MslQwen4TapScatterParams {
    t_count: u32,
    h_dim: u32,
    n_taps: u32,
    tap_idx: u32,
}

pub struct Qwen4MetalKernels {
    pub unified: MetalKernels,
    _qwen4_lib: Arc<MetalLibrary>,
    pub embed_gather_4stream: MetalPipeline,
    pub gr_norm_grouped: MetalPipeline,
    pub gr_down_silu_inject_bf16: MetalPipeline,
    pub gr_down_silu_inject_fp8: MetalPipeline,
    pub gr_down_silu_inject_bf16_vec: MetalPipeline,
    pub gr_down_silu_inject_fp8_vec: MetalPipeline,
    pub gr_up_mix_reduce_bf16: MetalPipeline,
    pub gr_up_mix_reduce_fp8: MetalPipeline,
    pub gr_up_mix_reduce_bf16_vec: MetalPipeline,
    pub gr_up_mix_reduce_fp8_vec: MetalPipeline,
    pub gr_down_silu_inject_bf16_t1: MetalPipeline,
    pub gr_down_silu_inject_fp8_t1: MetalPipeline,
    pub gr_down_silu_inject_bf16_multi: MetalPipeline,
    pub gr_down_silu_inject_fp8_multi: MetalPipeline,
    pub gr_up_mix_reduce_bf16_multi: MetalPipeline,
    pub gr_up_mix_reduce_fp8_multi: MetalPipeline,
    pub moe_up_act_nvfp4_grouped: MetalPipeline,
    pub moe_down_combine_nvfp4_grouped: MetalPipeline,
    pub gr_residual_inject: MetalPipeline,
    pub moe_shared_gr_finalize: MetalPipeline,
    pub ple_dequant_fp8: MetalPipeline,
    pub ple_gate_gv_conv_norm: MetalPipeline,
    pub ple_dilated_conv_inject: MetalPipeline,
    pub gdn_conv4_silu: MetalPipeline,
    pub gdn_fused_frontend_bf16: MetalPipeline,
    pub gdn_recurrent_fp32: MetalPipeline,
    pub gdn_recurrent_fp32_prenorm: MetalPipeline,
    pub gdn_recurrent_fp32_prenorm_vec4: MetalPipeline,
    pub gdn_out_norm_sigmoid: MetalPipeline,
    pub gdn_out_norm_silu: MetalPipeline,
    pub qsa_qk_norm_rope_kv_append: MetalPipeline,
    pub qsa_indexer_update_and_score: MetalPipeline,
    pub qsa_indexer_top512: MetalPipeline,
    pub qsa_attention_splitk: MetalPipeline,
    pub qsa_attention_merge_sigmoid: MetalPipeline,
    pub gdn_tree_conv_verify_bf16: MetalPipeline,
    pub gdn_tree_verify_fp32: MetalPipeline,
    pub gdn_tree_commit_fp32: MetalPipeline,
    pub gdn_tree_conv_commit_bf16: MetalPipeline,
    pub ple_tree_dilated_conv_inject: MetalPipeline,
    pub ple_tree_conv_commit: MetalPipeline,
    pub qsa_tree_qk_norm_rope_kv_append: MetalPipeline,
    pub qsa_tree_indexer_score: MetalPipeline,
    pub qsa_tree_indexer_top512: MetalPipeline,
    pub qsa_attention_tree_splitk: MetalPipeline,
    pub qsa_kv_tree_compact: MetalPipeline,
    pub mtp_norm_collapse_bf16: MetalPipeline,
    pub tap_scatter_bf16: MetalPipeline,
}

impl Qwen4MetalKernels {
    pub fn compile_and_load(ctx: &Arc<MetalContext>) -> Result<Self, QuantError> {
        let unified = MetalKernels::compile_and_load(ctx)?;
        let qwen4_lib = ctx.compile_library(&build_msl_qwen4_module())?;
        Ok(Self {
            unified,
            embed_gather_4stream: qwen4_lib.pipeline("qwen4_embed_gather_4stream")?,
            gr_norm_grouped: qwen4_lib.pipeline("qwen4_gr_norm_grouped")?,
            gr_down_silu_inject_bf16: qwen4_lib.pipeline("qwen4_gr_down_silu_inject_bf16")?,
            gr_down_silu_inject_fp8: qwen4_lib.pipeline("qwen4_gr_down_silu_inject_fp8")?,
            gr_down_silu_inject_bf16_vec: qwen4_lib
                .pipeline("qwen4_gr_down_silu_inject_bf16_vec")?,
            gr_down_silu_inject_fp8_vec: qwen4_lib.pipeline("qwen4_gr_down_silu_inject_fp8_vec")?,
            gr_up_mix_reduce_bf16: qwen4_lib.pipeline("qwen4_gr_up_mix_reduce_bf16")?,
            gr_up_mix_reduce_fp8: qwen4_lib.pipeline("qwen4_gr_up_mix_reduce_fp8")?,
            gr_up_mix_reduce_bf16_vec: qwen4_lib.pipeline("qwen4_gr_up_mix_reduce_bf16_vec")?,
            gr_up_mix_reduce_fp8_vec: qwen4_lib.pipeline("qwen4_gr_up_mix_reduce_fp8_vec")?,
            gr_down_silu_inject_bf16_t1: qwen4_lib
                .pipeline("qwen4_gr_down_silu_inject_bf16_t1")?,
            gr_down_silu_inject_fp8_t1: qwen4_lib.pipeline("qwen4_gr_down_silu_inject_fp8_t1")?,
            gr_down_silu_inject_bf16_multi: qwen4_lib
                .pipeline("qwen4_gr_down_silu_inject_bf16_multi")?,
            gr_down_silu_inject_fp8_multi: qwen4_lib
                .pipeline("qwen4_gr_down_silu_inject_fp8_multi")?,
            gr_up_mix_reduce_bf16_multi: qwen4_lib
                .pipeline("qwen4_gr_up_mix_reduce_bf16_multi")?,
            gr_up_mix_reduce_fp8_multi: qwen4_lib.pipeline("qwen4_gr_up_mix_reduce_fp8_multi")?,
            moe_up_act_nvfp4_grouped: qwen4_lib.pipeline("qwen4_moe_up_act_nvfp4_grouped")?,
            moe_down_combine_nvfp4_grouped: qwen4_lib
                .pipeline("qwen4_moe_down_combine_nvfp4_grouped")?,
            gr_residual_inject: qwen4_lib.pipeline("qwen4_gr_residual_inject")?,
            moe_shared_gr_finalize: qwen4_lib.pipeline("qwen4_moe_shared_gr_finalize")?,
            ple_dequant_fp8: qwen4_lib.pipeline("qwen4_ple_dequant_fp8")?,
            ple_gate_gv_conv_norm: qwen4_lib.pipeline("qwen4_ple_gate_gv_conv_norm")?,
            ple_dilated_conv_inject: qwen4_lib.pipeline("qwen4_ple_dilated_conv_inject")?,
            gdn_conv4_silu: qwen4_lib.pipeline("qwen4_gdn_conv4_silu")?,
            gdn_fused_frontend_bf16: qwen4_lib.pipeline("qwen4_gdn_fused_frontend_bf16")?,
            gdn_recurrent_fp32: qwen4_lib.pipeline("qwen4_gdn_recurrent_fp32")?,
            gdn_recurrent_fp32_prenorm: qwen4_lib.pipeline("qwen4_gdn_recurrent_fp32_prenorm")?,
            gdn_recurrent_fp32_prenorm_vec4: qwen4_lib
                .pipeline("qwen4_gdn_recurrent_fp32_prenorm_vec4")?,
            gdn_out_norm_sigmoid: qwen4_lib.pipeline("qwen4_gdn_out_norm_sigmoid")?,
            gdn_out_norm_silu: qwen4_lib.pipeline("qwen4_gdn_out_norm_silu")?,
            qsa_qk_norm_rope_kv_append: qwen4_lib.pipeline("qwen4_qsa_qk_norm_rope_kv_append")?,
            qsa_indexer_update_and_score: qwen4_lib
                .pipeline("qwen4_qsa_indexer_update_and_score")?,
            qsa_indexer_top512: qwen4_lib.pipeline("qwen4_qsa_indexer_top512")?,
            qsa_attention_splitk: qwen4_lib.pipeline("qwen4_qsa_attention_splitk")?,
            qsa_attention_merge_sigmoid: qwen4_lib.pipeline("qwen4_qsa_attention_merge_sigmoid")?,
            gdn_tree_conv_verify_bf16: qwen4_lib.pipeline("qwen4_gdn_tree_conv_verify_bf16")?,
            gdn_tree_verify_fp32: qwen4_lib.pipeline("qwen4_gdn_tree_verify_fp32")?,
            gdn_tree_commit_fp32: qwen4_lib.pipeline("qwen4_gdn_tree_commit_fp32")?,
            gdn_tree_conv_commit_bf16: qwen4_lib.pipeline("qwen4_gdn_tree_conv_commit_bf16")?,
            ple_tree_dilated_conv_inject: qwen4_lib
                .pipeline("qwen4_ple_tree_dilated_conv_inject")?,
            ple_tree_conv_commit: qwen4_lib.pipeline("qwen4_ple_tree_conv_commit")?,
            qsa_tree_qk_norm_rope_kv_append: qwen4_lib
                .pipeline("qwen4_qsa_tree_qk_norm_rope_kv_append")?,
            qsa_tree_indexer_score: qwen4_lib.pipeline("qwen4_qsa_tree_indexer_score")?,
            qsa_tree_indexer_top512: qwen4_lib.pipeline("qwen4_qsa_tree_indexer_top512")?,
            qsa_attention_tree_splitk: qwen4_lib.pipeline("qwen4_qsa_attention_tree_splitk")?,
            qsa_kv_tree_compact: qwen4_lib.pipeline("qwen4_qsa_kv_tree_compact")?,
            mtp_norm_collapse_bf16: qwen4_lib.pipeline("qwen4_mtp_norm_collapse_bf16")?,
            tap_scatter_bf16: qwen4_lib.pipeline("qwen4_tap_scatter_bf16")?,
            _qwen4_lib: qwen4_lib,
        })
    }
}

pub enum MetalGrMatrix {
    Bf16(MetalBuffer),
    Fp8 { w: MetalBuffer, scales: MetalBuffer },
}

impl MetalGrMatrix {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Bf16(b) => b.bytes,
            Self::Fp8 { w, scales } => w.bytes + scales.bytes,
        }
    }
}

pub struct MetalGrMixerWeights {
    pub hc_norm: MetalBuffer,
    pub down_w: MetalGrMatrix,
    pub up_perm: MetalGrMatrix,
    pub inj_w: Option<MetalBuffer>,
    pub hc_norm_add_one: f32,
}

impl MetalGrMixerWeights {
    pub fn byte_len(&self) -> usize {
        self.hc_norm.bytes
            + self.down_w.byte_len()
            + self.up_perm.byte_len()
            + self.inj_w.as_ref().map_or(0, |b| b.bytes)
    }
}

pub struct MetalPleWeights {
    pub key_proj: MetalLinear,
    pub value_proj: MetalLinear,
    pub conv_w: MetalBuffer,
    pub norm_key_p1: MetalBuffer,
    pub norm_query_p1: MetalBuffer,
    pub norm_conv_p1: MetalBuffer,
}

impl MetalPleWeights {
    pub fn byte_len(&self) -> usize {
        self.key_proj.byte_len()
            + self.value_proj.byte_len()
            + self.conv_w.bytes
            + self.norm_key_p1.bytes
            + self.norm_query_p1.bytes
            + self.norm_conv_p1.bytes
    }
}

pub struct MetalGdnLayerWeights {
    pub in_proj_qkv: MetalLinear,
    pub in_proj_z: MetalLinear,
    pub in_proj_a: MetalLinear,
    pub in_proj_b: MetalLinear,
    pub conv_w: MetalBuffer,
    pub dt_bias: MetalBuffer,
    pub a_log: MetalBuffer,
    pub norm_w: MetalBuffer,
    pub out_proj: MetalLinear,
}

impl MetalGdnLayerWeights {
    pub fn byte_len(&self) -> usize {
        self.in_proj_qkv.byte_len()
            + self.in_proj_z.byte_len()
            + self.in_proj_a.byte_len()
            + self.in_proj_b.byte_len()
            + self.conv_w.bytes
            + self.dt_bias.bytes
            + self.a_log.bytes
            + self.norm_w.bytes
            + self.out_proj.byte_len()
    }
}

pub struct MetalQsaLayerWeights {
    pub q_proj: MetalLinear,
    pub k_proj: MetalLinear,
    pub v_proj: MetalLinear,
    pub o_proj: MetalLinear,
    pub q_norm_p1: MetalBuffer,
    pub k_norm_p1: MetalBuffer,
    pub index_qk_proj: MetalLinear,
    pub idx_q_norm_p1: MetalBuffer,
    pub idx_k_norm_p1: MetalBuffer,
}

impl MetalQsaLayerWeights {
    pub fn byte_len(&self) -> usize {
        self.q_proj.byte_len()
            + self.k_proj.byte_len()
            + self.v_proj.byte_len()
            + self.o_proj.byte_len()
            + self.q_norm_p1.bytes
            + self.k_norm_p1.bytes
            + self.index_qk_proj.byte_len()
            + self.idx_q_norm_p1.bytes
            + self.idx_k_norm_p1.bytes
    }
}

pub enum MetalAttnBranchWeights {
    Gdn(MetalGdnLayerWeights),
    Qsa(MetalQsaLayerWeights),
}

impl MetalAttnBranchWeights {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Gdn(g) => g.byte_len(),
            Self::Qsa(q) => q.byte_len(),
        }
    }
}

pub struct MetalQwen4MoeWeights {
    pub router_gate: MetalLinear,
    pub shared_gate_w: MetalBuffer,
    pub shared_gate_up: MetalGatedPair,
    pub shared_down: MetalLinear,
    pub experts: MetalExperts,
}

impl MetalQwen4MoeWeights {
    pub fn byte_len(&self) -> usize {
        self.router_gate.byte_len()
            + self.shared_gate_w.bytes
            + self.shared_gate_up.byte_len()
            + self.shared_down.byte_len()
            + self.experts.byte_len()
    }
}

pub struct Qwen4MetalLayerWeights {
    pub attn_hc: MetalGrMixerWeights,
    pub attn: MetalAttnBranchWeights,
    pub mlp_hc: MetalGrMixerWeights,
    pub moe: MetalQwen4MoeWeights,
    pub ple: Option<MetalPleWeights>,
}

impl Qwen4MetalLayerWeights {
    pub fn byte_len(&self) -> usize {
        self.attn_hc.byte_len()
            + self.attn.byte_len()
            + self.mlp_hc.byte_len()
            + self.moe.byte_len()
            + self.ple.as_ref().map_or(0, MetalPleWeights::byte_len)
    }
}

pub struct MetalExternalPleStore {
    pub reader: ExternalPleReader,
    pub weight_scale: f32,
    pub use_int4: bool,
}

pub struct MetalQwen4NextnWeights {
    pub enorm: MetalBuffer,
    pub hnorm: Option<MetalBuffer>,
    pub eh_proj: Option<MetalLinear>,
    pub shared_head_norm: Option<MetalBuffer>,
    pub attn_q: Option<MetalLinear>,
    pub attn_k: Option<MetalLinear>,
    pub attn_v: Option<MetalLinear>,
    pub attn_o: Option<MetalLinear>,
    pub ffn_gate_up: Option<MetalGatedPair>,
    pub ffn_down: Option<MetalLinear>,
    pub qsa_layer: Option<Box<Qwen4MetalLayerWeights>>,
    pub head_mixer: Option<MetalGrMixerWeights>,
}

impl MetalQwen4NextnWeights {
    pub fn has_full_layer(&self) -> bool {
        self.qsa_layer.is_some() && self.eh_proj.is_some() && self.hnorm.is_some()
    }

    pub fn byte_len(&self) -> usize {
        self.enorm.bytes
            + self.hnorm.as_ref().map_or(0, |b| b.bytes)
            + self.eh_proj.as_ref().map_or(0, MetalLinear::byte_len)
            + self.shared_head_norm.as_ref().map_or(0, |b| b.bytes)
            + self.attn_q.as_ref().map_or(0, MetalLinear::byte_len)
            + self.attn_k.as_ref().map_or(0, MetalLinear::byte_len)
            + self.attn_v.as_ref().map_or(0, MetalLinear::byte_len)
            + self.attn_o.as_ref().map_or(0, MetalLinear::byte_len)
            + self.ffn_gate_up.as_ref().map_or(0, MetalGatedPair::byte_len)
            + self.ffn_down.as_ref().map_or(0, MetalLinear::byte_len)
            + self.qsa_layer.as_ref().map_or(0, |l| l.byte_len())
            + self.head_mixer.as_ref().map_or(0, MetalGrMixerWeights::byte_len)
    }

    pub fn push_residency_bufs<'a>(&'a self, out: &mut Vec<&'a MetalBuffer>) {
        out.push(&self.enorm);
        if let Some(b) = &self.hnorm {
            out.push(b);
        }
        if let Some(lin) = &self.eh_proj {
            push_metal_linear_bufs(lin, out);
        }
        if let Some(b) = &self.shared_head_norm {
            out.push(b);
        }
        for lin in [&self.attn_q, &self.attn_k, &self.attn_v, &self.attn_o]
            .into_iter()
            .flatten()
        {
            push_metal_linear_bufs(lin, out);
        }
        if let Some(pair) = &self.ffn_gate_up {
            push_metal_gated_pair_bufs(pair, out);
        }
        if let Some(lin) = &self.ffn_down {
            push_metal_linear_bufs(lin, out);
        }
        if let Some(ref layer) = self.qsa_layer {
            push_gr_mixer_bufs(&layer.attn_hc, out);
            if let MetalAttnBranchWeights::Qsa(ref qsa) = layer.attn {
                push_metal_linear_bufs(&qsa.q_proj, out);
                push_metal_linear_bufs(&qsa.k_proj, out);
                push_metal_linear_bufs(&qsa.v_proj, out);
                push_metal_linear_bufs(&qsa.o_proj, out);
                out.push(&qsa.q_norm_p1);
                out.push(&qsa.k_norm_p1);
                push_metal_linear_bufs(&qsa.index_qk_proj, out);
                out.push(&qsa.idx_q_norm_p1);
                out.push(&qsa.idx_k_norm_p1);
            }
            push_gr_mixer_bufs(&layer.mlp_hc, out);
            push_metal_linear_bufs(&layer.moe.router_gate, out);
            out.push(&layer.moe.shared_gate_w);
            push_metal_gated_pair_bufs(&layer.moe.shared_gate_up, out);
            push_metal_linear_bufs(&layer.moe.shared_down, out);
            push_metal_experts_bufs(&layer.moe.experts, out);
        }
        if let Some(ref hm) = self.head_mixer {
            push_gr_mixer_bufs(hm, out);
        }
    }
}

pub struct MetalQwen4MtpState {
    pub r: MetalBuffer,
    pub eh_buf: MetalBuffer,
    pub eh_out: MetalBuffer,
    pub qsa_kv_k: MetalBuffer,
    pub qsa_kv_v: MetalBuffer,
    pub qsa_kv_scale_k: MetalBuffer,
    pub qsa_kv_scale_v: MetalBuffer,
    pub qsa_raw_ik: MetalBuffer,
    pub qsa_pooled_k: MetalBuffer,
    pub kv_pos: usize,
    pub total_bytes: usize,
}

impl MetalQwen4MtpState {
    pub fn allocate(
        ctx: &MetalContext,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
    ) -> Result<Self, RuntimeError> {
        let h = dims.hidden_size;
        let sh = dims.hc_count * h;
        let max_seq = opts.max_seq_len.max(16);
        let max_blocks = (max_seq / 4).max(1);
        let kv_elem_bytes = if opts.kv_cache.is_int8() { 1 } else { 2 };

        let r = ctx.alloc_zeroed(sh * 2)?;
        let eh_buf = ctx.alloc_zeroed(2 * h * 2)?;
        let eh_out = ctx.alloc_zeroed(h * 2)?;
        let qsa_kv_k = ctx.alloc_zeroed(max_seq * dims.num_kv_heads * dims.head_dim * kv_elem_bytes)?;
        let qsa_kv_v = ctx.alloc_zeroed(max_seq * dims.num_kv_heads * dims.head_dim * kv_elem_bytes)?;
        let qsa_kv_scale_k = ctx.alloc_zeroed(max_seq * dims.num_kv_heads * 4)?;
        let qsa_kv_scale_v = ctx.alloc_zeroed(max_seq * dims.num_kv_heads * 4)?;
        let qsa_raw_ik = ctx.alloc_zeroed(max_seq * dims.idx_head_dim * 2)?;
        let qsa_pooled_k = ctx.alloc_zeroed(max_blocks * dims.idx_head_dim * 2)?;
        let total_bytes = r.bytes
            + eh_buf.bytes
            + eh_out.bytes
            + qsa_kv_k.bytes
            + qsa_kv_v.bytes
            + qsa_kv_scale_k.bytes
            + qsa_kv_scale_v.bytes
            + qsa_raw_ik.bytes
            + qsa_pooled_k.bytes;
        Ok(Self {
            r,
            eh_buf,
            eh_out,
            qsa_kv_k,
            qsa_kv_v,
            qsa_kv_scale_k,
            qsa_kv_scale_v,
            qsa_raw_ik,
            qsa_pooled_k,
            kv_pos: 0,
            total_bytes,
        })
    }

    pub fn reset(&mut self) {
        self.kv_pos = 0;
        self.r.zero_fill();
    }

    pub fn reconfigure_kv_cache(
        &mut self,
        ctx: &MetalContext,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
    ) -> Result<(), RuntimeError> {
        let max_seq = opts.max_seq_len.max(16);
        let kv_elem_bytes = if opts.kv_cache.is_int8() { 1 } else { 2 };
        let kv_bytes = max_seq * dims.num_kv_heads * dims.head_dim * kv_elem_bytes;
        self.qsa_kv_k = ctx.alloc_zeroed(kv_bytes)?;
        self.qsa_kv_v = ctx.alloc_zeroed(kv_bytes)?;
        self.total_bytes = self.r.bytes
            + self.eh_buf.bytes
            + self.eh_out.bytes
            + self.qsa_kv_k.bytes
            + self.qsa_kv_v.bytes
            + self.qsa_kv_scale_k.bytes
            + self.qsa_kv_scale_v.bytes
            + self.qsa_raw_ik.bytes
            + self.qsa_pooled_k.bytes;
        self.reset();
        Ok(())
    }

    pub fn push_residency_bufs<'a>(&'a self, out: &mut Vec<&'a MetalBuffer>) {
        out.extend_from_slice(&[
            &self.r,
            &self.eh_buf,
            &self.eh_out,
            &self.qsa_kv_k,
            &self.qsa_kv_v,
            &self.qsa_kv_scale_k,
            &self.qsa_kv_scale_v,
            &self.qsa_raw_ik,
            &self.qsa_pooled_k,
        ]);
    }
}

pub struct Qwen4MetalWeights {
    pub embed_tokens: MetalBuffer,
    pub lm_head: MetalLinear,
    pub final_mixer: MetalGrMixerWeights,
    pub layers: Vec<Qwen4MetalLayerWeights>,
    pub nextn: Option<MetalQwen4NextnWeights>,
    pub qsa_rope_inv_freq: MetalBuffer,
    pub gdn_tiled_heads: bool,
    pub total_bytes: usize,
}

impl Qwen4MetalWeights {
    pub fn active_bytes_per_token(&self, dims: &Qwen4Dims, opts: &Qwen4Options) -> u64 {
        let mut bytes: u64 = (dims.hidden_size * 2) as u64 + self.lm_head.byte_len() as u64;
        for l in &self.layers {
            bytes += (l.attn_hc.down_w.byte_len() + l.attn_hc.up_perm.byte_len()) as u64;
            bytes += (l.mlp_hc.down_w.byte_len() + l.mlp_hc.up_perm.byte_len()) as u64;
            match &l.attn {
                MetalAttnBranchWeights::Gdn(g) => {
                    bytes += (g.in_proj_qkv.byte_len()
                        + g.in_proj_z.byte_len()
                        + g.in_proj_a.byte_len()
                        + g.in_proj_b.byte_len()
                        + g.out_proj.byte_len()) as u64;
                    let s_bytes = dims.gdn_v_heads * dims.gdn_head_dim * dims.gdn_head_dim * 4;
                    bytes += (s_bytes * 2) as u64;
                }
                MetalAttnBranchWeights::Qsa(q) => {
                    bytes += (q.q_proj.byte_len()
                        + q.k_proj.byte_len()
                        + q.v_proj.byte_len()
                        + q.o_proj.byte_len()
                        + q.index_qk_proj.byte_len()) as u64;
                }
            }
            bytes += (l.moe.router_gate.byte_len()
                + l.moe.shared_gate_up.byte_len()
                + l.moe.shared_down.byte_len()) as u64;
            let expert_gu_bytes = match &l.moe.experts {
                MetalExperts::Bf16 { .. } => dims.top_k * 2 * dims.moe_inter * dims.hidden_size * 2,
                MetalExperts::Fp8 { .. } => dims.top_k * 2 * dims.moe_inter * (dims.hidden_size + 4),
                MetalExperts::Nvfp4 { .. } => {
                    dims.top_k * 2 * dims.moe_inter * (dims.hidden_size / 2 + dims.hidden_size / 16)
                }
                MetalExperts::Exl3 {
                    gate_k_bits,
                    up_k_bits,
                    ..
                } => {
                    dims.top_k
                        * dims.moe_inter
                        * dims.hidden_size
                        * ((*gate_k_bits + *up_k_bits) as usize)
                        / 8
                }
                MetalExperts::Gguf { gate_up_fmt, .. } => {
                    dims.top_k * 2 * dims.moe_inter * gate_up_fmt.row_bytes(dims.hidden_size)
                }
            };
            let expert_dn_bytes = match &l.moe.experts {
                MetalExperts::Bf16 { .. } => dims.top_k * dims.hidden_size * dims.moe_inter * 2,
                MetalExperts::Fp8 { .. } => dims.top_k * dims.hidden_size * (dims.moe_inter + 4),
                MetalExperts::Nvfp4 { .. } => {
                    dims.top_k * dims.hidden_size * (dims.moe_inter / 2 + dims.moe_inter / 16)
                }
                MetalExperts::Exl3 { down_k_bits, .. } => {
                    dims.top_k * dims.hidden_size * dims.moe_inter * (*down_k_bits as usize) / 8
                }
                MetalExperts::Gguf { down_fmt, .. } => {
                    dims.top_k * dims.hidden_size * down_fmt.row_bytes(dims.moe_inter)
                }
            };
            bytes += (expert_gu_bytes + expert_dn_bytes) as u64;
            let _ = opts;
        }
        bytes += (self.final_mixer.down_w.byte_len() + self.final_mixer.up_perm.byte_len()) as u64;
        bytes
    }
}

fn resolve_qwen4_gguf_path(path: &Path) -> Result<Option<PathBuf>, RuntimeError> {
    if path.is_file() {
        let is_gguf = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        if is_gguf {
            return Ok(Some(path.to_path_buf()));
        }
        return Ok(None);
    }
    if path.is_dir() && !path.join("config.json").is_file() {
        let mut ggufs = Vec::new();
        for entry in std::fs::read_dir(path)? {
            let p = entry?.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            {
                let name = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(str::to_ascii_lowercase)
                    .unwrap_or_default();
                if !name.contains("dflash") {
                    ggufs.push(p);
                }
            }
        }
        ggufs.sort();
        if let Some(first) = ggufs.into_iter().next() {
            return Ok(Some(first));
        }
    }
    Ok(None)
}

fn load_f32_with_offset(
    source: &dyn TensorSource,
    names: &[String],
    add_offset: f32,
) -> Result<Vec<f32>, RuntimeError> {
    let mut vals = load_f32_candidates(source, names)?;
    if add_offset != 0.0 {
        for v in &mut vals {
            *v += add_offset;
        }
    }
    Ok(vals)
}

#[allow(clippy::too_many_arguments)]
fn load_metal_gr_mixer_candidates(
    source: &dyn TensorSource,
    norm_names: &[String],
    down_inject_names: &[String],
    down_names: &[String],
    inject_names: &[String],
    up_names: &[String],
    ctx: &MetalContext,
    dims: &Qwen4Dims,
    has_inject: bool,
    gr_quant: DenseQuantMode,
    hc_norm_add_one: f32,
) -> Result<MetalGrMixerWeights, RuntimeError> {
    let hc_norm_vec = load_f32_with_offset(source, norm_names, 0.0)?;
    let h = dims.hidden_size;
    let s_cnt = dims.hc_count;
    let lr = dims.hc_lowrank;

    let (down_vec, inj_vec_opt) = if let Some((_, merged)) =
        try_load_matrix_candidates(source, down_inject_names)?
    {
        if merged.rows() < lr {
            return Err(RuntimeError::InvalidArgument(format!(
                "merged gr down_inject rows {} < hc_lowrank {lr}",
                merged.rows()
            )));
        }
        let dw = merged.slice_rows(0, lr)?.to_bf16();
        let ij = if has_inject && merged.rows() >= lr + s_cnt {
            Some(merged.slice_rows(lr, s_cnt)?.to_bf16())
        } else if has_inject {
            Some(load_matrix_candidates(source, inject_names)?.1.to_bf16())
        } else {
            None
        };
        (dw, ij)
    } else {
        let (_, dw_mat) = load_matrix_candidates(source, down_names)?;
        let ij = if has_inject {
            Some(load_matrix_candidates(source, inject_names)?.1.to_bf16())
        } else {
            None
        };
        (dw_mat.to_bf16(), ij)
    };

    let up_raw = load_matrix_candidates(source, up_names)?.1.to_bf16();
    let mut up_perm_vec = vec![0u16; up_raw.len()];
    for d in 0..h {
        for s in 0..s_cnt {
            let src_row = s * h + d;
            let dst_row = d * s_cnt + s;
            up_perm_vec[dst_row * lr..(dst_row + 1) * lr]
                .copy_from_slice(&up_raw[src_row * lr..(src_row + 1) * lr]);
        }
    }

    let inj_w = inj_vec_opt.map(|v| ctx.upload_pod(&v)).transpose()?;
    let (down_w, up_perm) = match gr_quant {
        DenseQuantMode::Bf16 => (
            MetalGrMatrix::Bf16(ctx.upload_pod(&down_vec)?),
            MetalGrMatrix::Bf16(ctx.upload_pod(&up_perm_vec)?),
        ),
        DenseQuantMode::Fp8 => {
            let (dw_u8, ds) = quantize_bf16_to_fp8_host(&down_vec, lr, s_cnt * h);
            let (uw_u8, us) = quantize_bf16_to_fp8_host(&up_perm_vec, h * s_cnt, lr);
            (
                MetalGrMatrix::Fp8 {
                    w: ctx.upload_bytes(&dw_u8)?,
                    scales: ctx.upload_pod(&ds)?,
                },
                MetalGrMatrix::Fp8 {
                    w: ctx.upload_bytes(&uw_u8)?,
                    scales: ctx.upload_pod(&us)?,
                },
            )
        }
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            return Err(RuntimeError::InvalidArgument(
                "gr_quant supports only bf16 or fp8".into(),
            ));
        }
    };

    Ok(MetalGrMixerWeights {
        hc_norm: ctx.upload_pod(&hc_norm_vec)?,
        down_w,
        up_perm,
        inj_w,
        hc_norm_add_one,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_metal_qwen4_linear_candidates(
    source: &dyn TensorSource,
    names: &[String],
    rows: usize,
    cols: usize,
    ctx: &MetalContext,
    kernels: &MetalKernels,
    mode: DenseQuantMode,
    allow_native_exl3: bool,
    preserve_native_gguf: bool,
) -> Result<MetalLinear, RuntimeError> {
    let (_, mat) = load_matrix_candidates(source, names)?;
    if mat.rows() != rows || mat.cols() != cols {
        return Err(QuantError::InvalidShape(format!(
            "{}: expected {}x{}, got {}x{}",
            names.join(" | "),
            rows,
            cols,
            mat.rows(),
            mat.cols()
        ))
        .into());
    }
    upload_metal_linear_with_gguf(
        ctx,
        kernels,
        mat,
        mode,
        allow_native_exl3,
        preserve_native_gguf,
    )
}

fn load_qwen4_routed_experts(
    archive: &dyn TensorSource,
    lp: &str,
    l: usize,
    dims: &Qwen4Dims,
    ctx: &MetalContext,
    mode: DenseQuantMode,
) -> Result<MetalExperts, RuntimeError> {
    if let Some(exl3_exp) = try_upload_metal_experts_raw_exl3(
        ctx,
        archive,
        l,
        dims.num_experts,
        dims.hidden_size,
        dims.moe_inter,
    )? {
        return Ok(exl3_exp);
    }
    if let Some(gguf_exp) = try_upload_metal_experts_raw_gguf(
        ctx,
        archive,
        l,
        dims.num_experts,
        dims.hidden_size,
        dims.moe_inter,
    )? {
        return Ok(gguf_exp);
    }
    let probe_scale = format!("{lp}.mlp.experts.0.gate_proj.weight_scale");
    if archive.tensor_meta(&probe_scale).is_none() {
        let triples = load_expert_triples(archive, l, dims.num_experts, dims.hidden_size, dims.moe_inter)?;
        return upload_metal_experts(ctx, triples, dims.hidden_size, dims.moe_inter, mode);
    }

    let gu_w_expert = dims.moe_inter * 2 * (dims.hidden_size / 2);
    let gu_s_expert = dims.moe_inter * 2 * (dims.hidden_size / 16);
    let dn_w_expert = dims.hidden_size * (dims.moe_inter / 2);
    let dn_s_expert = dims.hidden_size * (dims.moe_inter / 16);
    let half_gu_w = gu_w_expert / 2;
    let half_gu_s = gu_s_expert / 2;

    let mut stg_gu_w = vec![0u8; dims.num_experts * gu_w_expert];
    let mut stg_gu_s = vec![0u8; dims.num_experts * gu_s_expert];
    let mut stg_dn_w = vec![0u8; dims.num_experts * dn_w_expert];
    let mut stg_dn_s = vec![0u8; dims.num_experts * dn_s_expert];
    let mut stg_gs2 = vec![0.0f32; dims.num_experts];
    let mut stg_us2 = vec![0.0f32; dims.num_experts];
    let mut stg_ds2 = vec![0.0f32; dims.num_experts];

    for e in 0..dims.num_experts {
        let ep = format!("{lp}.mlp.experts.{e}");
        let gw = archive.read_tensor_cow(&format!("{ep}.gate_proj.weight"))?;
        let gs = archive.read_tensor_cow(&format!("{ep}.gate_proj.weight_scale"))?;
        let uw = archive.read_tensor_cow(&format!("{ep}.up_proj.weight"))?;
        let us = archive.read_tensor_cow(&format!("{ep}.up_proj.weight_scale"))?;
        let dw = archive.read_tensor_cow(&format!("{ep}.down_proj.weight"))?;
        let ds = archive.read_tensor_cow(&format!("{ep}.down_proj.weight_scale"))?;
        if gw.len() != half_gu_w || uw.len() != half_gu_w || dw.len() != dn_w_expert {
            return Err(QuantError::InvalidShape(format!("{ep} packed size mismatch")).into());
        }
        if gs.len() != half_gu_s || us.len() != half_gu_s || ds.len() != dn_s_expert {
            return Err(QuantError::InvalidShape(format!("{ep} scale size mismatch")).into());
        }
        let gw_off = e * gu_w_expert;
        stg_gu_w[gw_off..gw_off + half_gu_w].copy_from_slice(&gw);
        stg_gu_w[gw_off + half_gu_w..gw_off + gu_w_expert].copy_from_slice(&uw);

        let gs_off = e * gu_s_expert;
        stg_gu_s[gs_off..gs_off + half_gu_s].copy_from_slice(&gs);
        stg_gu_s[gs_off + half_gu_s..gs_off + gu_s_expert].copy_from_slice(&us);

        let dw_off = e * dn_w_expert;
        stg_dn_w[dw_off..dw_off + dn_w_expert].copy_from_slice(&dw);
        let ds_off = e * dn_s_expert;
        stg_dn_s[ds_off..ds_off + dn_s_expert].copy_from_slice(&ds);

        stg_gs2[e] = read_f32_scalar(archive, &format!("{ep}.gate_proj.weight_scale_2"))?;
        stg_us2[e] = read_f32_scalar(archive, &format!("{ep}.up_proj.weight_scale_2"))?;
        stg_ds2[e] = read_f32_scalar(archive, &format!("{ep}.down_proj.weight_scale_2"))?;
    }

    Ok(MetalExperts::Nvfp4 {
        gate_up_packed: ctx.upload_bytes(&stg_gu_w)?,
        gate_up_scales: ctx.upload_bytes(&stg_gu_s)?,
        gate_scale2: ctx.upload_pod(&stg_gs2)?,
        up_scale2: ctx.upload_pod(&stg_us2)?,
        down_packed: ctx.upload_bytes(&stg_dn_w)?,
        down_scales: ctx.upload_bytes(&stg_dn_s)?,
        down_scale2: ctx.upload_pod(&stg_ds2)?,
    })
}

fn open_external_ple_from_gguf(
    gguf_path: &Path,
    archive: &GgufArchive,
    dims: &Qwen4Dims,
    use_int4: bool,
) -> Result<Option<MetalExternalPleStore>, RuntimeError> {
    let mut reader = match ExternalPleReader::open_gguf(gguf_path, PleIoMode::Auto) {
        Ok(r) => r,
        Err(QuantError::MissingTensor(_)) => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let has_tensor_override = archive
        .tensor_meta("blk.1.ple_embedding.ngram_heads_vocab_sizes")
        .is_some()
        || archive
            .tensor_meta("blk.1.ple_embedding.ngram_heads_offsets")
            .is_some()
        || archive
            .tensor_meta("blk.1.ple_embedding.layer_multipliers")
            .is_some();
    if reader.params().is_none() || has_tensor_override {
        let num_rows = reader.num_rows();
        let per_head = (num_rows as usize / PLE_NGRAM_HEADS).max(1) as i64;
        let mut head_sizes = [per_head; PLE_NGRAM_HEADS];
        let mut head_offsets = [0i64; PLE_NGRAM_HEADS];
        for (h, off) in head_offsets.iter_mut().enumerate() {
            *off = (h as i64) * per_head;
        }
        if let Some(meta) = archive.tensor_meta("blk.1.ple_embedding.ngram_heads_vocab_sizes") {
            let raw = archive.read_tensor_cow(&meta.name)?;
            if raw.len() == PLE_NGRAM_HEADS * 8 {
                for (h, sz) in head_sizes.iter_mut().enumerate() {
                    *sz = i64::from_le_bytes(raw[h * 8..(h + 1) * 8].try_into().expect("8 bytes"));
                }
            }
        }
        if let Some(meta) = archive.tensor_meta("blk.1.ple_embedding.ngram_heads_offsets") {
            let raw = archive.read_tensor_cow(&meta.name)?;
            if raw.len() == PLE_NGRAM_HEADS * 8 {
                for (h, off) in head_offsets.iter_mut().enumerate() {
                    *off = i64::from_le_bytes(raw[h * 8..(h + 1) * 8].try_into().expect("8 bytes"));
                }
            }
        }
        let mut multipliers = [1i64, 131_071, 524_287];
        if let Some(meta) = archive.tensor_meta("blk.1.ple_embedding.layer_multipliers") {
            let raw = archive.read_tensor_cow(&meta.name)?;
            if raw.len() == 24 {
                for (i, m) in multipliers.iter_mut().enumerate() {
                    *m = i64::from_le_bytes(raw[i * 8..(i + 1) * 8].try_into().expect("8 bytes"));
                }
            }
        }
        let ple_eos = archive
            .kv_metadata()
            .get("qwen4exp.ple.eos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(dims.eos_token_id) as i32;
        let shard_rows = (num_rows / 128).max(1);
        reader.set_params(PleParams {
            multipliers,
            head_sizes,
            head_offsets,
            weight_scale: 1.0,
            shard_rows,
            total_rows: num_rows,
            eos: ple_eos,
        });
    }
    Ok(Some(MetalExternalPleStore {
        reader,
        weight_scale: 1.0,
        use_int4,
    }))
}

#[allow(clippy::too_many_arguments)]
fn load_qwen4_qsa_branch_weights(
    source: &dyn TensorSource,
    blk: &str,
    sa: &str,
    dims: &Qwen4Dims,
    ctx: &MetalContext,
    kernels: &MetalKernels,
    mode: DenseQuantMode,
    norm_offset: f32,
    preserve_native_gguf: bool,
) -> Result<MetalQsaLayerWeights, RuntimeError> {
    let idx_qk = if let Some((_, combined)) = try_load_matrix_candidates(
        source,
        &[
            format!("{blk}.attn_indexer_qk.weight"),
            format!("{sa}.indexer.index_qk_proj.weight"),
        ],
    )? {
        upload_metal_linear_with_gguf(ctx, kernels, combined, mode, true, preserve_native_gguf)?
    } else {
        let (_, iq) = load_matrix_candidates(
            source,
            &[
                format!("{blk}.indexer.q_proj.weight"),
                format!("{blk}.attn_indexer_q.weight"),
                format!("{sa}.indexer.q_proj.weight"),
            ],
        )?;
        let (_, ik) = load_matrix_candidates(
            source,
            &[
                format!("{blk}.indexer.k_proj.weight"),
                format!("{blk}.attn_indexer_k.weight"),
                format!("{sa}.indexer.k_proj.weight"),
            ],
        )?;
        let mut joined = iq.to_bf16();
        joined.extend_from_slice(&ik.to_bf16());
        let rows = iq.rows() + ik.rows();
        upload_bf16_linear(ctx, &joined, rows, dims.hidden_size, mode)?
    };
    Ok(MetalQsaLayerWeights {
        q_proj: load_metal_qwen4_linear_candidates(
            source,
            &[
                format!("{blk}.attn_q.weight"),
                format!("{sa}.q_proj.weight"),
            ],
            dims.num_heads * dims.head_dim * 2,
            dims.hidden_size,
            ctx,
            kernels,
            mode,
            true,
            preserve_native_gguf,
        )?,
        k_proj: load_metal_qwen4_linear_candidates(
            source,
            &[
                format!("{blk}.attn_k.weight"),
                format!("{sa}.k_proj.weight"),
            ],
            dims.num_kv_heads * dims.head_dim,
            dims.hidden_size,
            ctx,
            kernels,
            mode,
            true,
            preserve_native_gguf,
        )?,
        v_proj: load_metal_qwen4_linear_candidates(
            source,
            &[
                format!("{blk}.attn_v.weight"),
                format!("{sa}.v_proj.weight"),
            ],
            dims.num_kv_heads * dims.head_dim,
            dims.hidden_size,
            ctx,
            kernels,
            mode,
            true,
            preserve_native_gguf,
        )?,
        o_proj: load_metal_qwen4_linear_candidates(
            source,
            &[
                format!("{blk}.attn_output.weight"),
                format!("{sa}.o_proj.weight"),
            ],
            dims.hidden_size,
            dims.num_heads * dims.head_dim,
            ctx,
            kernels,
            mode,
            true,
            preserve_native_gguf,
        )?,
        q_norm_p1: ctx.upload_pod(&load_f32_with_offset(
            source,
            &[
                format!("{blk}.attn_q_norm.weight"),
                format!("{sa}.q_norm.weight"),
            ],
            norm_offset,
        )?)?,
        k_norm_p1: ctx.upload_pod(&load_f32_with_offset(
            source,
            &[
                format!("{blk}.attn_k_norm.weight"),
                format!("{sa}.k_norm.weight"),
            ],
            norm_offset,
        )?)?,
        index_qk_proj: idx_qk,
        idx_q_norm_p1: ctx.upload_pod(&load_f32_with_offset(
            source,
            &[
                format!("{blk}.indexer.q_norm.weight"),
                format!("{blk}.attn_indexer_q_norm.weight"),
                format!("{sa}.indexer.q_layernorm.weight"),
            ],
            norm_offset,
        )?)?,
        idx_k_norm_p1: ctx.upload_pod(&load_f32_with_offset(
            source,
            &[
                format!("{blk}.indexer.k_norm.weight"),
                format!("{blk}.attn_indexer_k_norm.weight"),
                format!("{sa}.indexer.k_layernorm.weight"),
            ],
            norm_offset,
        )?)?,
    })
}

fn load_qwen4_prefixed_fused_experts(
    source: &dyn TensorSource,
    lp: &str,
    dims: &Qwen4Dims,
    ctx: &MetalContext,
    mode: DenseQuantMode,
) -> Result<Option<MetalExperts>, RuntimeError> {
    let Some((gu_meta, gu_all)) = try_load_matrix_candidates(
        source,
        &[
            format!("{lp}.mlp.experts.gate_up_proj"),
            format!("{lp}.mlp.experts.gate_up_proj.weight"),
        ],
    )?
    else {
        return Ok(None);
    };
    let (dn_meta, dn_all) = load_matrix_candidates(
        source,
        &[
            format!("{lp}.mlp.experts.down_proj"),
            format!("{lp}.mlp.experts.down_proj.weight"),
        ],
    )?;
    let ne = dims.num_experts;
    let hidden = dims.hidden_size;
    let inter = dims.moe_inter;
    let gu_bf16 = gu_all.into_bf16();
    let dn_bf16 = dn_all.into_bf16();
    let gu_exp_elems = 2 * inter * hidden;
    let half_elems = inter * hidden;
    let dn_exp_elems = hidden * inter;
    if gu_bf16.len() != ne * gu_exp_elems || dn_bf16.len() != ne * dn_exp_elems {
        return Err(QuantError::InvalidShape(format!(
            "{lp} fused 3D MoE shape mismatch: gu={:?}, dn={:?}",
            gu_meta.shape, dn_meta.shape
        ))
        .into());
    }
    let gu_transposed = gu_meta.shape.len() == 3
        && gu_meta.shape[1] as usize == hidden
        && gu_meta.shape[2] as usize == 2 * inter
        && hidden != 2 * inter;
    let dn_transposed = dn_meta.shape.len() == 3
        && dn_meta.shape[1] as usize == inter
        && dn_meta.shape[2] as usize == hidden
        && hidden != inter;

    let mut triples = Vec::with_capacity(ne);
    for e in 0..ne {
        let raw_gu = &gu_bf16[e * gu_exp_elems..(e + 1) * gu_exp_elems];
        let gu_rc = if gu_transposed {
            let mut t = vec![0u16; gu_exp_elems];
            for r in 0..hidden {
                for c in 0..(2 * inter) {
                    t[c * hidden + r] = raw_gu[r * (2 * inter) + c];
                }
            }
            t
        } else {
            raw_gu.to_vec()
        };
        let g_vec = gu_rc[..half_elems].to_vec();
        let u_vec = gu_rc[half_elems..].to_vec();
        let raw_dn = &dn_bf16[e * dn_exp_elems..(e + 1) * dn_exp_elems];
        let d_vec = if dn_transposed {
            let mut t = vec![0u16; dn_exp_elems];
            for r in 0..inter {
                for c in 0..hidden {
                    t[c * inter + r] = raw_dn[r * hidden + c];
                }
            }
            t
        } else {
            raw_dn.to_vec()
        };
        triples.push((g_vec, u_vec, d_vec));
    }
    upload_metal_experts(ctx, triples, hidden, inter, mode).map(Some)
}

#[allow(clippy::too_many_arguments)]
fn load_qwen4_moe_weights(
    source: &dyn TensorSource,
    blk: &str,
    lp: &str,
    layer_idx: usize,
    dims: &Qwen4Dims,
    ctx: &MetalContext,
    kernels: &MetalKernels,
    dense_quant: DenseQuantMode,
    preserve_native_gguf: bool,
) -> Result<MetalQwen4MoeWeights, RuntimeError> {
    let router_gate = load_metal_qwen4_linear_candidates(
        source,
        &[
            format!("{blk}.ffn_gate_inp.weight"),
            format!("{lp}.mlp.gate.weight"),
        ],
        dims.num_experts,
        dims.hidden_size,
        ctx,
        kernels,
        DenseQuantMode::Fp8,
        false,
        false,
    )?;
    let shared_gate_v = load_matrix_candidates(
        source,
        &[
            format!("{blk}.ffn_gate_inp_shexp.weight"),
            format!("{lp}.mlp.shared_expert_gate.weight"),
        ],
    )?
    .1
    .to_bf16();
    let shared_gate_w = ctx.upload_pod(&shared_gate_v)?;
    let (_, se_gate_mat) = load_matrix_candidates(
        source,
        &[
            format!("{blk}.ffn_gate_shexp.weight"),
            format!("{lp}.mlp.shared_expert.gate_proj.weight"),
        ],
    )?;
    let (_, se_up_mat) = load_matrix_candidates(
        source,
        &[
            format!("{blk}.ffn_up_shexp.weight"),
            format!("{lp}.mlp.shared_expert.up_proj.weight"),
        ],
    )?;
    let shared_gate_up = upload_metal_gated_pair_with_gguf(
        ctx,
        kernels,
        se_gate_mat,
        se_up_mat,
        dense_quant,
        preserve_native_gguf,
    )?;
    let shared_down = load_metal_qwen4_linear_candidates(
        source,
        &[
            format!("{blk}.ffn_down_shexp.weight"),
            format!("{lp}.mlp.shared_expert.down_proj.weight"),
        ],
        dims.hidden_size,
        dims.shared_inter,
        ctx,
        kernels,
        dense_quant,
        true,
        preserve_native_gguf,
    )?;
    let experts = if let Some(fused) =
        load_qwen4_prefixed_fused_experts(source, lp, dims, ctx, dense_quant)?
    {
        fused
    } else {
        load_qwen4_routed_experts(source, lp, layer_idx, dims, ctx, dense_quant)?
    };
    Ok(MetalQwen4MoeWeights {
        router_gate,
        shared_gate_w,
        shared_gate_up,
        shared_down,
        experts,
    })
}

#[allow(clippy::too_many_arguments)]
fn try_load_nextn_mtp_weights(
    source: &dyn TensorSource,
    layer_idx: usize,
    dims: &Qwen4Dims,
    ctx: &MetalContext,
    kernels: &MetalKernels,
    opts: &Qwen4Options,
    is_gguf: bool,
) -> Result<Option<MetalQwen4NextnWeights>, RuntimeError> {
    let prefix = format!("blk.{layer_idx}.nextn");
    let norm_offset = if is_gguf { 0.0 } else { 1.0 };
    let mode = opts.dense_quant;
    let Some(mut enorm_v) = try_load_f32_candidates(
        source,
        &[
            format!("{prefix}.enorm.weight"),
            format!("{prefix}.norm.weight"),
            format!("{prefix}.attn_norm.weight"),
            "mtp.pre_fc_norm_embedding.weight".into(),
            "mtp.layers.0.enorm.weight".into(),
        ],
    )?
    else {
        return Ok(None);
    };
    if norm_offset != 0.0 {
        for x in &mut enorm_v {
            *x += norm_offset;
        }
    }
    let enorm = ctx.upload_pod(&enorm_v)?;

    let hnorm = try_load_f32_candidates(
        source,
        &[
            format!("{prefix}.hnorm.weight"),
            "mtp.pre_fc_norm_hidden.weight".into(),
            "mtp.layers.0.hnorm.weight".into(),
        ],
    )?
    .map(|mut v| {
        if norm_offset != 0.0 {
            for x in &mut v {
                *x += norm_offset;
            }
        }
        // Broadcast single-stream hnorm to [hc_count, h_dim] so `qwen4_mtp_norm_collapse_bf16` handles both uniformly.
        if v.len() == dims.hidden_size && dims.hc_count > 1 {
            let single = v.clone();
            v.clear();
            for _ in 0..dims.hc_count {
                v.extend_from_slice(&single);
            }
        }
        ctx.upload_pod(&v)
    })
    .transpose()?;

    let eh_proj = if let Some((_, m)) = try_load_matrix_candidates(
        source,
        &[
            format!("{prefix}.eh_proj.weight"),
            format!("{prefix}.fc.weight"),
            "mtp.layers.0.eh_proj.weight".into(),
        ],
    )? {
        Some(upload_metal_linear_with_gguf(ctx, kernels, m, mode, true, is_gguf)?)
    } else if let (Some((_, fc_emb)), Some((_, fc_hid))) = (
        try_load_matrix_candidates(source, &["mtp.fc_embedding.weight".into()])?,
        try_load_matrix_candidates(source, &["mtp.fc_hidden.weight".into()])?,
    ) {
        let h = dims.hidden_size;
        let emb_bf = fc_emb.to_bf16();
        let hid_bf = fc_hid.to_bf16();
        let mut joined = Vec::with_capacity(h * 2 * h);
        for row in 0..h {
            joined.extend_from_slice(&emb_bf[row * h..(row + 1) * h]);
            joined.extend_from_slice(&hid_bf[row * h..(row + 1) * h]);
        }
        Some(upload_bf16_linear(ctx, &joined, h, 2 * h, opts.draft_quant)?)
    } else {
        None
    };

    let shared_head_norm = try_load_f32_candidates(
        source,
        &[
            format!("{prefix}.shared_head_norm.weight"),
            format!("{prefix}.output_norm.weight"),
        ],
    )?
    .map(|mut v| {
        if norm_offset != 0.0 {
            for x in &mut v {
                *x += norm_offset;
            }
        }
        ctx.upload_pod(&v)
    })
    .transpose()?;

    let has_full_qsa_layer = source
        .tensor_meta(&format!("blk.{layer_idx}.hc_attn_norm.weight"))
        .is_some()
        || source
            .tensor_meta("mtp.layers.0.attn_hyper_connection.hc_norm.weight")
            .is_some();

    let (qsa_layer, head_mixer) = if has_full_qsa_layer {
        let blk = format!("blk.{layer_idx}");
        let lp = "mtp.layers.0";
        let sa = format!("{lp}.self_attn");
        let hc_norm_add_one = if is_gguf { 0.0 } else { 1.0 };
        let attn_hc = load_metal_gr_mixer_candidates(
            source,
            &[
                format!("{blk}.hc_attn_norm.weight"),
                format!("{lp}.attn_hyper_connection.hc_norm.weight"),
            ],
            &[format!("{blk}.hc_attn_down_inject.weight")],
            &[
                format!("{blk}.hc_attn_down.weight"),
                format!("{lp}.attn_hyper_connection.input_mix_weight_down.weight"),
            ],
            &[
                format!("{blk}.hc_attn_inject.weight"),
                format!("{lp}.attn_hyper_connection.block_inject_weight.weight"),
            ],
            &[
                format!("{blk}.hc_attn_up.weight"),
                format!("{lp}.attn_hyper_connection.input_mix_weight_up.weight"),
            ],
            ctx,
            dims,
            true,
            opts.gr_quant,
            hc_norm_add_one,
        )?;
        let mlp_hc = load_metal_gr_mixer_candidates(
            source,
            &[
                format!("{blk}.hc_ffn_norm.weight"),
                format!("{lp}.mlp_hyper_connection.hc_norm.weight"),
            ],
            &[format!("{blk}.hc_ffn_down_inject.weight")],
            &[
                format!("{blk}.hc_ffn_down.weight"),
                format!("{lp}.mlp_hyper_connection.input_mix_weight_down.weight"),
            ],
            &[
                format!("{blk}.hc_ffn_inject.weight"),
                format!("{lp}.mlp_hyper_connection.block_inject_weight.weight"),
            ],
            &[
                format!("{blk}.hc_ffn_up.weight"),
                format!("{lp}.mlp_hyper_connection.input_mix_weight_up.weight"),
            ],
            ctx,
            dims,
            true,
            opts.gr_quant,
            hc_norm_add_one,
        )?;
        let qsa = load_qwen4_qsa_branch_weights(
            source,
            &blk,
            &sa,
            dims,
            ctx,
            kernels,
            mode,
            norm_offset,
            is_gguf,
        )?;
        let moe = load_qwen4_moe_weights(
            source,
            &blk,
            lp,
            layer_idx,
            dims,
            ctx,
            kernels,
            mode,
            is_gguf,
        )?;
        let head_mixer = if source
            .tensor_meta(&format!("{prefix}.hc_head_norm.weight"))
            .is_some()
            || source
                .tensor_meta("mtp.hyper_connection_mixer.hc_norm.weight")
                .is_some()
        {
            Some(load_metal_gr_mixer_candidates(
                source,
                &[
                    format!("{prefix}.hc_head_norm.weight"),
                    "mtp.hyper_connection_mixer.hc_norm.weight".into(),
                ],
                &[],
                &[
                    format!("{prefix}.hc_head_down.weight"),
                    "mtp.hyper_connection_mixer.input_mix_weight_down.weight".into(),
                ],
                &[],
                &[
                    format!("{prefix}.hc_head_up.weight"),
                    "mtp.hyper_connection_mixer.input_mix_weight_up.weight".into(),
                ],
                ctx,
                dims,
                false,
                opts.gr_quant,
                hc_norm_add_one,
            )?)
        } else {
            None
        };
        (
            Some(Box::new(Qwen4MetalLayerWeights {
                attn_hc,
                attn: MetalAttnBranchWeights::Qsa(qsa),
                mlp_hc,
                moe,
                ple: None,
            })),
            head_mixer,
        )
    } else {
        (None, None)
    };

    let (attn_q, attn_k, attn_v, attn_o, ffn_gate_up, ffn_down) = if qsa_layer.is_none() {
        let aq = try_load_matrix_candidates(source, &[format!("{prefix}.attn_q.weight")])?
            .map(|(_, m)| upload_metal_linear_with_gguf(ctx, kernels, m, mode, true, is_gguf))
            .transpose()?;
        let ak = try_load_matrix_candidates(source, &[format!("{prefix}.attn_k.weight")])?
            .map(|(_, m)| upload_metal_linear_with_gguf(ctx, kernels, m, mode, true, is_gguf))
            .transpose()?;
        let av = try_load_matrix_candidates(source, &[format!("{prefix}.attn_v.weight")])?
            .map(|(_, m)| upload_metal_linear_with_gguf(ctx, kernels, m, mode, true, is_gguf))
            .transpose()?;
        let ao = try_load_matrix_candidates(source, &[format!("{prefix}.attn_output.weight")])?
            .map(|(_, m)| upload_metal_linear_with_gguf(ctx, kernels, m, mode, true, is_gguf))
            .transpose()?;
        let gu = if let (Some((_, g)), Some((_, u))) = (
            try_load_matrix_candidates(source, &[format!("{prefix}.ffn_gate.weight")])?,
            try_load_matrix_candidates(source, &[format!("{prefix}.ffn_up.weight")])?,
        ) {
            Some(upload_metal_gated_pair_with_gguf(
                ctx, kernels, g, u, mode, is_gguf,
            )?)
        } else {
            None
        };
        let dn = try_load_matrix_candidates(source, &[format!("{prefix}.ffn_down.weight")])?
            .map(|(_, m)| upload_metal_linear_with_gguf(ctx, kernels, m, mode, true, is_gguf))
            .transpose()?;
        (aq, ak, av, ao, gu, dn)
    } else {
        (None, None, None, None, None, None)
    };

    Ok(Some(MetalQwen4NextnWeights {
        enorm,
        hnorm,
        eh_proj,
        shared_head_norm,
        attn_q,
        attn_k,
        attn_v,
        attn_o,
        ffn_gate_up,
        ffn_down,
        qsa_layer,
        head_mixer,
    }))
}

pub fn is_dflash_gguf_path(path: &Path) -> bool {
    if !path.is_file()
        || !path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return false;
    }
    GgufArchive::open(path).is_ok_and(|ar| {
        ar.kv_metadata()
            .get("general.architecture")
            .and_then(danlu_ir::model::GgufMetaValue::as_str)
            == Some("dflash")
    })
}

fn load_qwen4_metal_weights(
    dir: &Path,
    ctx: &MetalContext,
    kernels: &MetalKernels,
    dims: &Qwen4Dims,
    opts: &Qwen4Options,
) -> Result<(Qwen4MetalWeights, Option<HostPleStore>), RuntimeError> {
    let archive = SafetensorsArchive::open(dir)?;
    let (weights, ple_store, _ext) =
        load_qwen4_metal_weights_from_source(&archive, None, dir, ctx, kernels, dims, opts)?;
    Ok((weights, ple_store))
}

#[allow(clippy::too_many_arguments)]
pub fn load_qwen4_metal_weights_from_source(
    source: &dyn TensorSource,
    gguf_archive_and_path: Option<(&GgufArchive, &Path)>,
    safetensors_dir: &Path,
    ctx: &MetalContext,
    kernels: &MetalKernels,
    dims: &Qwen4Dims,
    opts: &Qwen4Options,
) -> Result<
    (
        Qwen4MetalWeights,
        Option<HostPleStore>,
        Option<MetalExternalPleStore>,
    ),
    RuntimeError,
> {
    let is_gguf = gguf_archive_and_path.is_some();
    let preserve_native_gguf = is_gguf;
    let norm_offset = if is_gguf { 0.0 } else { 1.0 };
    let hc_norm_add_one = if is_gguf { 0.0 } else { 1.0 };

    let (_, embed_mat) = load_matrix_candidates(
        source,
        &[
            "token_embd.weight".into(),
            "model.language_model.embed_tokens.weight".into(),
            "model.embed_tokens.weight".into(),
        ],
    )?;
    let embed_bf16 = embed_mat.to_bf16();
    let embed_tokens = ctx.upload_pod(&embed_bf16)?;

    let lm_mode = match opts.lm_head_quant {
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => DenseQuantMode::Nvfp4NoHad,
        other => other,
    };
    let lm_head = match try_load_matrix_candidates(
        source,
        &["output.weight".into(), "lm_head.weight".into()],
    )? {
        Some((_, lm_mat)) => upload_metal_linear_with_gguf(
            ctx,
            kernels,
            lm_mat,
            lm_mode,
            false,
            preserve_native_gguf,
        )?,
        None => upload_bf16_linear(ctx, &embed_bf16, dims.vocab_size, dims.hidden_size, lm_mode)?,
    };
    drop(embed_bf16);

    let final_mixer = load_metal_gr_mixer_candidates(
        source,
        &[
            "output_hc_norm.weight".into(),
            "model.language_model.hyper_connection_mixer.hc_norm.weight".into(),
        ],
        &[],
        &[
            "output_hc_down.weight".into(),
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight".into(),
        ],
        &[],
        &[
            "output_hc_up.weight".into(),
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight".into(),
        ],
        ctx,
        dims,
        false,
        opts.gr_quant,
        hc_norm_add_one,
    )?;

    let mut layers = Vec::with_capacity(dims.num_layers);
    let mut has_ple = false;
    for l in 0..dims.num_layers {
        let lp = format!("model.language_model.layers.{l}");
        let blk = format!("blk.{l}");
        let attn_hc = load_metal_gr_mixer_candidates(
            source,
            &[
                format!("{blk}.hc_attn_norm.weight"),
                format!("{lp}.attn_hyper_connection.hc_norm.weight"),
            ],
            &[format!("{blk}.hc_attn_down_inject.weight")],
            &[
                format!("{blk}.hc_attn_down.weight"),
                format!("{lp}.attn_hyper_connection.input_mix_weight_down.weight"),
            ],
            &[
                format!("{blk}.hc_attn_inject.weight"),
                format!("{lp}.attn_hyper_connection.block_inject_weight.weight"),
            ],
            &[
                format!("{blk}.hc_attn_up.weight"),
                format!("{lp}.attn_hyper_connection.input_mix_weight_up.weight"),
            ],
            ctx,
            dims,
            true,
            opts.gr_quant,
            hc_norm_add_one,
        )?;
        let mlp_hc = load_metal_gr_mixer_candidates(
            source,
            &[
                format!("{blk}.hc_ffn_norm.weight"),
                format!("{lp}.mlp_hyper_connection.hc_norm.weight"),
            ],
            &[format!("{blk}.hc_ffn_down_inject.weight")],
            &[
                format!("{blk}.hc_ffn_down.weight"),
                format!("{lp}.mlp_hyper_connection.input_mix_weight_down.weight"),
            ],
            &[
                format!("{blk}.hc_ffn_inject.weight"),
                format!("{lp}.mlp_hyper_connection.block_inject_weight.weight"),
            ],
            &[
                format!("{blk}.hc_ffn_up.weight"),
                format!("{lp}.mlp_hyper_connection.input_mix_weight_up.weight"),
            ],
            ctx,
            dims,
            true,
            opts.gr_quant,
            hc_norm_add_one,
        )?;

        let attn = if dims.is_qsa[l] {
            let sa = format!("{lp}.self_attn");
            MetalAttnBranchWeights::Qsa(load_qwen4_qsa_branch_weights(
                source,
                &blk,
                &sa,
                dims,
                ctx,
                kernels,
                opts.dense_quant,
                norm_offset,
                preserve_native_gguf,
            )?)
        } else {
            let la = format!("{lp}.linear_attn");
            let gate_quant = DenseQuantMode::Fp8;
            let (in_proj_qkv_mat, in_proj_z_mat) = if let Some((_, merged)) =
                try_load_matrix_candidates(source, &[format!("{blk}.attn_qkv_gate.weight")])?
            {
                let v_dim = dims.gdn_v_heads * dims.gdn_head_dim;
                (
                    merged.slice_rows(0, dims.gdn_d_tot)?,
                    merged.slice_rows(dims.gdn_d_tot, v_dim)?,
                )
            } else {
                let (_, qkv) = load_matrix_candidates(
                    source,
                    &[
                        format!("{blk}.attn_qkv.weight"),
                        format!("{blk}.ssm_in.weight"),
                        format!("{la}.in_proj_qkv.weight"),
                    ],
                )?;
                let (_, z) = load_matrix_candidates(
                    source,
                    &[
                        format!("{blk}.attn_gate.weight"),
                        format!("{la}.in_proj_z.weight"),
                    ],
                )?;
                (qkv, z)
            };

            let (in_proj_b_mat, in_proj_a_mat) = if let Some((_, ba_merged)) =
                try_load_matrix_candidates(
                    source,
                    &[
                        format!("{blk}.ssm_beta_alpha.weight"),
                        format!("{blk}.ssm_ba.weight"),
                    ],
                )? {
                (
                    ba_merged.slice_rows(0, dims.gdn_v_heads)?,
                    ba_merged.slice_rows(dims.gdn_v_heads, dims.gdn_v_heads)?,
                )
            } else {
                let (_, b_m) = load_matrix_candidates(
                    source,
                    &[
                        format!("{blk}.ssm_beta.weight"),
                        format!("{la}.in_proj_b.weight"),
                    ],
                )?;
                let (_, a_m) = load_matrix_candidates(
                    source,
                    &[
                        format!("{blk}.ssm_alpha.weight"),
                        format!("{la}.in_proj_a.weight"),
                    ],
                )?;
                (b_m, a_m)
            };

            MetalAttnBranchWeights::Gdn(MetalGdnLayerWeights {
                in_proj_qkv: upload_metal_linear_with_gguf(
                    ctx,
                    kernels,
                    in_proj_qkv_mat,
                    opts.dense_quant,
                    true,
                    preserve_native_gguf,
                )?,
                in_proj_z: upload_metal_linear_with_gguf(
                    ctx,
                    kernels,
                    in_proj_z_mat,
                    opts.dense_quant,
                    true,
                    preserve_native_gguf,
                )?,
                in_proj_a: upload_metal_linear_with_gguf(
                    ctx,
                    kernels,
                    in_proj_a_mat,
                    gate_quant,
                    false,
                    false,
                )?,
                in_proj_b: upload_metal_linear_with_gguf(
                    ctx,
                    kernels,
                    in_proj_b_mat,
                    gate_quant,
                    false,
                    false,
                )?,
                conv_w: ctx.upload_pod(&load_f32_candidates(
                    source,
                    &[
                        format!("{blk}.ssm_conv1d.weight"),
                        format!("{la}.conv1d.weight"),
                    ],
                )?)?,
                dt_bias: ctx.upload_pod(&load_f32_candidates(
                    source,
                    &[
                        format!("{blk}.ssm_dt.bias"),
                        format!("{blk}.ssm_dt_bias"),
                        format!("{la}.dt_bias"),
                    ],
                )?)?,
                a_log: {
                    let (a_meta, a_mat) = load_matrix_candidates(
                        source,
                        &[
                            format!("{blk}.ssm_a"),
                            format!("{blk}.ssm_a.weight"),
                            format!("{la}.A_log"),
                            format!("{la}.a_log"),
                        ],
                    )?;
                    let mut a_log_vec = a_mat.to_f32();
                    if (a_meta.ggml_type.is_some() || a_meta.name.ends_with("ssm_a"))
                        && a_log_vec.iter().all(|&v| v < 0.0)
                    {
                        for v in &mut a_log_vec {
                            *v = (-*v).max(1e-30).ln();
                        }
                    }
                    ctx.upload_pod(&a_log_vec)?
                },
                norm_w: ctx.upload_pod(&load_f32_candidates(
                    source,
                    &[
                        format!("{blk}.ssm_norm.weight"),
                        format!("{la}.norm.weight"),
                    ],
                )?)?,
                out_proj: load_metal_qwen4_linear_candidates(
                    source,
                    &[
                        format!("{blk}.ssm_out.weight"),
                        format!("{la}.out_proj.weight"),
                    ],
                    dims.hidden_size,
                    dims.gdn_v_heads * dims.gdn_head_dim,
                    ctx,
                    kernels,
                    opts.dense_quant,
                    true,
                    preserve_native_gguf,
                )?,
            })
        };

        let moe = load_qwen4_moe_weights(
            source,
            &blk,
            &lp,
            l,
            dims,
            ctx,
            kernels,
            opts.dense_quant,
            preserve_native_gguf,
        )?;

        let ple_prefix = format!("{lp}.ple");
        let ple = if source
            .tensor_meta(&format!("{blk}.ple_conv1d.weight"))
            .is_some()
            || source
                .tensor_meta(&format!("{ple_prefix}.conv1d.weight"))
                .is_some()
        {
            has_ple = true;
            Some(MetalPleWeights {
                key_proj: load_metal_qwen4_linear_candidates(
                    source,
                    &[
                        format!("{blk}.ple_key.weight"),
                        format!("{blk}.ple_key_proj.weight"),
                        format!("{ple_prefix}.key_proj.weight"),
                    ],
                    dims.hc_count * dims.hidden_size,
                    dims.hidden_size,
                    ctx,
                    kernels,
                    opts.dense_quant,
                    true,
                    preserve_native_gguf,
                )?,
                value_proj: load_metal_qwen4_linear_candidates(
                    source,
                    &[
                        format!("{blk}.ple_value.weight"),
                        format!("{blk}.ple_value_proj.weight"),
                        format!("{ple_prefix}.value_proj.weight"),
                    ],
                    dims.hidden_size,
                    dims.hidden_size,
                    ctx,
                    kernels,
                    opts.dense_quant,
                    true,
                    preserve_native_gguf,
                )?,
                conv_w: ctx.upload_pod(&load_f32_candidates(
                    source,
                    &[
                        format!("{blk}.ple_conv1d.weight"),
                        format!("{ple_prefix}.conv1d.weight"),
                    ],
                )?)?,
                norm_key_p1: ctx.upload_pod(&load_f32_with_offset(
                    source,
                    &[
                        format!("{blk}.ple_norm_key.weight"),
                        format!("{ple_prefix}.norm_key.weight"),
                    ],
                    norm_offset,
                )?)?,
                norm_query_p1: ctx.upload_pod(&load_f32_with_offset(
                    source,
                    &[
                        format!("{blk}.ple_norm_query.weight"),
                        format!("{ple_prefix}.norm_query.weight"),
                    ],
                    norm_offset,
                )?)?,
                norm_conv_p1: ctx.upload_pod(&load_f32_with_offset(
                    source,
                    &[
                        format!("{blk}.ple_norm_conv.weight"),
                        format!("{ple_prefix}.norm_conv.weight"),
                    ],
                    norm_offset,
                )?)?,
            })
        } else {
            None
        };

        layers.push(Qwen4MetalLayerWeights {
            attn_hc,
            attn,
            mlp_hc,
            moe,
            ple,
        });
    }

    let mut nextn = try_load_nextn_mtp_weights(
        source,
        dims.num_layers,
        dims,
        ctx,
        kernels,
        opts,
        is_gguf,
    )?;
    if nextn.is_none()
        && let Some(ref comp_path) = opts.companion_mtp_path
        && comp_path.is_file()
        && !is_dflash_gguf_path(comp_path)
    {
        let comp_gguf = GgufArchive::open(comp_path)?;
        nextn = try_load_nextn_mtp_weights(
            &comp_gguf,
            0,
            dims,
            ctx,
            kernels,
            opts,
            true,
        )?;
        if nextn.is_none() {
            nextn = try_load_nextn_mtp_weights(
                &comp_gguf,
                dims.num_layers,
                dims,
                ctx,
                kernels,
                opts,
                true,
            )?;
        }
    }

    let (ple_store, external_ple_store) = if let Some((gguf_ar, gguf_path)) = gguf_archive_and_path
    {
        if has_ple {
            let use_int4 = matches!(
                std::env::var("DANLU_PLE_INT4").ok()
                    .as_deref()
                    .map(str::trim),
                Some("1" | "true" | "TRUE" | "yes" | "YES")
            );
            let ext = open_external_ple_from_gguf(gguf_path, gguf_ar, dims, use_int4)?;
            (None, ext)
        } else {
            (None, None)
        }
    } else if has_ple {
        let st_ar = SafetensorsArchive::open(safetensors_dir)?;
        (
            Some(HostPleStore::open(
                safetensors_dir,
                &st_ar,
                dims.eos_token_id as i32,
            )?),
            None,
        )
    } else {
        (None, None)
    };

    let half_rot = dims.rotary_dim / 2;
    let inv_freq: Vec<f32> = (0..half_rot)
        .map(|i| 1.0f32 / dims.rope_theta.powf((2 * i) as f32 / (dims.rotary_dim as f32)))
        .collect();
    let qsa_rope_inv_freq = ctx.upload_pod(&inv_freq)?;

    let mut total_bytes = embed_tokens.bytes
        + lm_head.byte_len()
        + final_mixer.byte_len()
        + qsa_rope_inv_freq.bytes
        + nextn.as_ref().map_or(0, MetalQwen4NextnWeights::byte_len);
    for l in &layers {
        total_bytes += l.byte_len();
    }

    Ok((
        Qwen4MetalWeights {
            embed_tokens,
            lm_head,
            final_mixer,
            layers,
            nextn,
            qsa_rope_inv_freq,
            gdn_tiled_heads: is_gguf,
            total_bytes,
        },
        ple_store,
        external_ple_store,
    ))
}

pub struct Qwen4MetalState {
    pub tok_dev: MetalBuffer,
    pub dummy: MetalBuffer,
    pub r: MetalBuffer,
    pub xn: MetalBuffer,
    pub gr_r: MetalBuffer,
    pub gr_inj: MetalBuffer,
    pub x: MetalBuffer,
    pub final_h: MetalBuffer,
    pub qkv: MetalBuffer,
    pub z: MetalBuffer,
    pub g_a: MetalBuffer,
    pub g_b: MetalBuffer,
    pub gdn_decay: MetalBuffer,
    pub gdn_beta: MetalBuffer,
    pub gdn_y: MetalBuffer,
    pub q_gate: MetalBuffer,
    pub k_in: MetalBuffer,
    pub v_in: MetalBuffer,
    pub iqk: MetalBuffer,
    pub q_rot: MetalBuffer,
    pub gate_buf: MetalBuffer,
    pub iq_rot: MetalBuffer,
    pub qsa_scores: MetalBuffer,
    pub qsa_sel_blocks: MetalBuffer,
    pub qsa_sel_counts: MetalBuffer,
    pub qsa_splitk_o: MetalBuffer,
    pub qsa_splitk_m: MetalBuffer,
    pub qsa_splitk_l: MetalBuffer,
    pub qsa_y: MetalBuffer,
    pub branch_out: MetalBuffer,
    pub router_logits: MetalBuffer,
    pub topk_ids: MetalBuffer,
    pub topk_weights: MetalBuffer,
    pub shared_scale: MetalBuffer,
    pub shared_h: MetalBuffer,
    pub shared_y: MetalBuffer,
    pub moe_h: MetalBuffer,
    pub y_accum: MetalBuffer,
    pub moe_grp_expert_ids: MetalBuffer,
    pub moe_grp_pair_offsets: MetalBuffer,
    pub moe_grp_pair_slots: MetalBuffer,
    pub exl3_x_rot: MetalBuffer,
    pub exl3_x_rot_b: MetalBuffer,
    pub exl3_part_a: MetalBuffer,
    pub exl3_part_b: MetalBuffer,
    pub exl3_moe_x_rot: MetalBuffer,
    pub exl3_moe_raw: MetalBuffer,
    pub ple_conv_state: MetalBuffer,
    pub ple_fp8_dev: MetalBuffer,
    pub ple_bf16_dev: MetalBuffer,
    pub ple_k_dev: MetalBuffer,
    pub ple_v_dev: MetalBuffer,
    pub ple_u_dev: MetalBuffer,
    pub ple_c_dev: MetalBuffer,
    pub gdn_conv_states: Vec<MetalBuffer>,
    pub gdn_states: Vec<MetalBuffer>,
    pub gdn_tree_ring_qkv: Vec<MetalBuffer>,
    pub gdn_tree_ring_qkv_raw: Vec<MetalBuffer>,
    pub gdn_tree_ring_decay: Vec<MetalBuffer>,
    pub gdn_tree_ring_beta: Vec<MetalBuffer>,
    pub ple_tree_c_ring: MetalBuffer,
    pub qsa_kv_k: Vec<MetalBuffer>,
    pub qsa_kv_v: Vec<MetalBuffer>,
    pub qsa_kv_scale_k: Vec<MetalBuffer>,
    pub qsa_kv_scale_v: Vec<MetalBuffer>,
    pub qsa_raw_ik: Vec<MetalBuffer>,
    pub qsa_pooled_k: Vec<MetalBuffer>,
    pub lm_topk_part_scores: MetalBuffer,
    pub lm_topk_part_ids: MetalBuffer,
    pub lm_topk_out_scores: MetalBuffer,
    pub lm_topk_out_ids: MetalBuffer,
    pub lm_logits_dev: MetalBuffer,
    pub dflash_taps_dev: MetalBuffer,
    pub ple_history: NgramHistory,
    pub ple_row_ids_host: Vec<u64>,
    pub ple_fp8_host: Vec<u8>,
    pub ple_tok_i32_host: Vec<i32>,
    pub ple_f32_host: Vec<f32>,
    pub ple_int4_host: Vec<u8>,
    pub ple_packed_host: Vec<u8>,
    pub dflash_taps_host: Vec<u16>,
    pub max_blocks: usize,
    pub idx_budget_blocks: usize,
    pub total_bytes: usize,
}

impl Qwen4MetalState {
    pub fn allocate(
        ctx: &MetalContext,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
    ) -> Result<Self, RuntimeError> {
        let t = QWEN4_METAL_T_CHUNK;
        let h = dims.hidden_size;
        let sh = dims.hc_count * h;
        let max_seq = opts.max_seq_len.max(16);
        let max_blocks = (max_seq / 4).max(1);
        let idx_budget_blocks = (dims.idx_budget / dims.idx_compress_ratio.max(1)).max(1);

        let tok_dev = ctx.alloc_zeroed(t * 4)?;
        let dummy = ctx.alloc_zeroed(64)?;
        let r = ctx.alloc_zeroed(t * sh * 2)?;
        let xn = ctx.alloc_zeroed(t * sh * 2)?;
        let gr_r = ctx.alloc_zeroed(t * dims.hc_lowrank * 2)?;
        let gr_inj = ctx.alloc_zeroed(t * dims.hc_count * 4)?;
        let x = ctx.alloc_zeroed(t * h * 2)?;
        let final_h = ctx.alloc_zeroed(t * h * 2)?;

        let qkv = ctx.alloc_zeroed(t * dims.gdn_d_tot * 2)?;
        let z = ctx.alloc_zeroed(t * dims.gdn_v_heads * dims.gdn_head_dim * 2)?;
        let g_a = ctx.alloc_zeroed(t * dims.gdn_v_heads * 2)?;
        let g_b = ctx.alloc_zeroed(t * dims.gdn_v_heads * 2)?;
        let gdn_decay = ctx.alloc_zeroed(t * dims.gdn_v_heads * 4)?;
        let gdn_beta = ctx.alloc_zeroed(t * dims.gdn_v_heads * 4)?;
        let gdn_y = ctx.alloc_zeroed(t * dims.gdn_v_heads * dims.gdn_head_dim * 2)?;

        let q_gate = ctx.alloc_zeroed(t * dims.num_heads * dims.head_dim * 4)?;
        let k_in = ctx.alloc_zeroed(t * dims.num_kv_heads * dims.head_dim * 2)?;
        let v_in = ctx.alloc_zeroed(t * dims.num_kv_heads * dims.head_dim * 2)?;
        let iqk =
            ctx.alloc_zeroed(t * (dims.idx_q_heads + dims.idx_kv_heads) * dims.idx_head_dim * 2)?;
        let q_rot = ctx.alloc_zeroed(t * dims.num_heads * dims.head_dim * 2)?;
        let gate_buf = ctx.alloc_zeroed(t * dims.num_heads * dims.head_dim * 2)?;
        let iq_rot = ctx.alloc_zeroed(t * dims.idx_q_heads * dims.idx_head_dim * 2)?;
        let qsa_scores = ctx.alloc_zeroed(t * max_blocks * 4)?;
        let qsa_sel_blocks = ctx.alloc_zeroed(t * idx_budget_blocks * 4)?;
        let qsa_sel_counts = ctx.alloc_zeroed(t * 4)?;
        let qsa_splitk_o =
            ctx.alloc_zeroed(t * dims.num_heads * QWEN4_METAL_QSA_SPLITS * dims.head_dim * 4)?;
        let qsa_splitk_m = ctx.alloc_zeroed(t * dims.num_heads * QWEN4_METAL_QSA_SPLITS * 4)?;
        let qsa_splitk_l = ctx.alloc_zeroed(t * dims.num_heads * QWEN4_METAL_QSA_SPLITS * 4)?;
        let qsa_y = ctx.alloc_zeroed(t * dims.num_heads * dims.head_dim * 2)?;
        let branch_out = ctx.alloc_zeroed(t * h * 2)?;

        let router_logits = ctx.alloc_zeroed(t * dims.num_experts * 4)?;
        let topk_ids = ctx.alloc_zeroed(t * dims.top_k * 4)?;
        let topk_weights = ctx.alloc_zeroed(t * dims.top_k * 4)?;
        let shared_scale = ctx.alloc_zeroed(t * 4)?;
        let shared_h = ctx.alloc_zeroed(t * dims.shared_inter * 2)?;
        let shared_y = ctx.alloc_zeroed(t * h * 2)?;
        let moe_h = ctx.alloc_zeroed(t * dims.top_k * dims.moe_inter * 2)?;
        let y_accum = ctx.alloc_zeroed(t * dims.top_k * h * 4)?;
        let moe_grp_expert_ids = ctx.alloc_zeroed(dims.num_experts.max(1) * 4)?;
        let moe_grp_pair_offsets = ctx.alloc_zeroed((dims.num_experts + 1).max(2) * 4)?;
        let moe_grp_pair_slots = ctx.alloc_zeroed((t * dims.top_k).max(1) * 4)?;
        let max_exl3_cols = (dims.gdn_v_heads * dims.gdn_head_dim)
            .max(dims.num_heads * dims.head_dim)
            .max(dims.shared_inter)
            .max(h)
            .max(128);
        let max_exl3_rows = (dims.num_heads * dims.head_dim * 2)
            .max(dims.gdn_d_tot)
            .max(dims.moe_inter)
            .max(dims.shared_inter)
            .max(dims.hc_count * h)
            .max(h)
            .max(128);
        let exl3_x_rot = ctx.alloc_zeroed(t * max_exl3_cols * 4)?;
        let exl3_x_rot_b = ctx.alloc_zeroed(t * max_exl3_cols * 4)?;
        let exl3_part_a = ctx.alloc_zeroed(8.max(t) * max_exl3_rows * 4)?;
        let exl3_part_b = ctx.alloc_zeroed(8.max(t) * dims.shared_inter.max(128) * 4)?;
        let exl3_moe_x_rot = ctx.alloc_zeroed(t * dims.top_k * 2 * h.max(dims.moe_inter) * 4)?;
        let exl3_moe_raw = ctx.alloc_zeroed(t * dims.top_k * 2 * dims.moe_inter * 4)?;

        let ple_conv_state = ctx.alloc_zeroed(9 * sh * 2)?;
        let ple_fp8_dev = ctx.alloc_zeroed(t * h)?;
        let ple_bf16_dev = ctx.alloc_zeroed(t * h * 2)?;
        let ple_k_dev = ctx.alloc_zeroed(t * sh * 2)?;
        let ple_v_dev = ctx.alloc_zeroed(t * h * 2)?;
        let ple_u_dev = ctx.alloc_zeroed(t * sh * 2)?;
        let ple_c_dev = ctx.alloc_zeroed(t * sh * 2)?;
        let ple_tree_c_ring = ctx.alloc_zeroed(t * sh * 2)?;

        let mut gdn_conv_states = Vec::with_capacity(dims.gdn_layer_count);
        let mut gdn_states = Vec::with_capacity(dims.gdn_layer_count);
        let mut gdn_tree_ring_qkv = Vec::with_capacity(dims.gdn_layer_count);
        let mut gdn_tree_ring_qkv_raw = Vec::with_capacity(dims.gdn_layer_count);
        let mut gdn_tree_ring_decay = Vec::with_capacity(dims.gdn_layer_count);
        let mut gdn_tree_ring_beta = Vec::with_capacity(dims.gdn_layer_count);
        for _ in 0..dims.gdn_layer_count {
            gdn_conv_states.push(ctx.alloc_zeroed(3 * dims.gdn_d_tot * 2)?);
            gdn_states.push(ctx.alloc_zeroed(
                dims.gdn_v_heads * dims.gdn_head_dim * dims.gdn_head_dim * 4,
            )?);
            gdn_tree_ring_qkv.push(ctx.alloc_zeroed(t * dims.gdn_d_tot * 2)?);
            gdn_tree_ring_qkv_raw.push(ctx.alloc_zeroed(t * dims.gdn_d_tot * 2)?);
            gdn_tree_ring_decay.push(ctx.alloc_zeroed(t * dims.gdn_v_heads * 4)?);
            gdn_tree_ring_beta.push(ctx.alloc_zeroed(t * dims.gdn_v_heads * 4)?);
        }

        let kv_elem_bytes = if opts.kv_cache.is_int8() { 1 } else { 2 };
        let mut qsa_kv_k = Vec::with_capacity(dims.qsa_layer_count);
        let mut qsa_kv_v = Vec::with_capacity(dims.qsa_layer_count);
        let mut qsa_kv_scale_k = Vec::with_capacity(dims.qsa_layer_count);
        let mut qsa_kv_scale_v = Vec::with_capacity(dims.qsa_layer_count);
        let mut qsa_raw_ik = Vec::with_capacity(dims.qsa_layer_count);
        let mut qsa_pooled_k = Vec::with_capacity(dims.qsa_layer_count);
        for _ in 0..dims.qsa_layer_count {
            qsa_kv_k.push(ctx.alloc_zeroed(
                max_seq * dims.num_kv_heads * dims.head_dim * kv_elem_bytes,
            )?);
            qsa_kv_v.push(ctx.alloc_zeroed(
                max_seq * dims.num_kv_heads * dims.head_dim * kv_elem_bytes,
            )?);
            qsa_kv_scale_k.push(ctx.alloc_zeroed(max_seq * dims.num_kv_heads * 4)?);
            qsa_kv_scale_v.push(ctx.alloc_zeroed(max_seq * dims.num_kv_heads * 4)?);
            qsa_raw_ik.push(ctx.alloc_zeroed(max_seq * dims.idx_head_dim * 2)?);
            qsa_pooled_k.push(ctx.alloc_zeroed(max_blocks * dims.idx_head_dim * 2)?);
        }

        let lm_topk_part_scores = ctx.alloc_zeroed(t * METAL_TOPK_PARTS_CAP * 16 * 4)?;
        let lm_topk_part_ids = ctx.alloc_zeroed(t * METAL_TOPK_PARTS_CAP * 16 * 4)?;
        let lm_topk_out_scores = ctx.alloc_zeroed(t * METAL_TOPK_CANDIDATES * 4)?;
        let lm_topk_out_ids = ctx.alloc_zeroed(t * METAL_TOPK_CANDIDATES * 4)?;
        let lm_logits_dev = ctx.alloc_zeroed(t * dims.vocab_size * 4)?;
        let dflash_taps_dev = ctx.alloc_zeroed(t * QWEN4_MAX_DFLASH_TAPS * h * 2)?;

        let mut st = Self {
            tok_dev,
            dummy,
            r,
            xn,
            gr_r,
            gr_inj,
            x,
            final_h,
            qkv,
            z,
            g_a,
            g_b,
            gdn_decay,
            gdn_beta,
            gdn_y,
            q_gate,
            k_in,
            v_in,
            iqk,
            q_rot,
            gate_buf,
            iq_rot,
            qsa_scores,
            qsa_sel_blocks,
            qsa_sel_counts,
            qsa_splitk_o,
            qsa_splitk_m,
            qsa_splitk_l,
            qsa_y,
            branch_out,
            router_logits,
            topk_ids,
            topk_weights,
            shared_scale,
            shared_h,
            shared_y,
            moe_h,
            y_accum,
            moe_grp_expert_ids,
            moe_grp_pair_offsets,
            moe_grp_pair_slots,
            exl3_x_rot,
            exl3_x_rot_b,
            exl3_part_a,
            exl3_part_b,
            exl3_moe_x_rot,
            exl3_moe_raw,
            ple_conv_state,
            ple_fp8_dev,
            ple_bf16_dev,
            ple_k_dev,
            ple_v_dev,
            ple_u_dev,
            ple_c_dev,
            gdn_conv_states,
            gdn_states,
            gdn_tree_ring_qkv,
            gdn_tree_ring_qkv_raw,
            gdn_tree_ring_decay,
            gdn_tree_ring_beta,
            ple_tree_c_ring,
            qsa_kv_k,
            qsa_kv_v,
            qsa_kv_scale_k,
            qsa_kv_scale_v,
            qsa_raw_ik,
            qsa_pooled_k,
            lm_topk_part_scores,
            lm_topk_part_ids,
            lm_topk_out_scores,
            lm_topk_out_ids,
            lm_logits_dev,
            dflash_taps_dev,
            ple_history: NgramHistory::new(dims.eos_token_id as i32),
            ple_row_ids_host: vec![0u64; t * PLE_NGRAM_HEADS],
            ple_fp8_host: vec![0u8; t * PLE_TOKEN_BYTES],
            ple_tok_i32_host: vec![0i32; t],
            ple_f32_host: vec![0.0f32; t * PLE_NGRAM_HEADS * PLE_ROW_BYTES],
            ple_int4_host: vec![0u8; t * PLE_NGRAM_HEADS * PLE_INT4_ROW_BYTES],
            ple_packed_host: vec![0u8; t * h],
            dflash_taps_host: vec![0u16; t * QWEN4_MAX_DFLASH_TAPS * h],
            max_blocks,
            idx_budget_blocks,
            total_bytes: 0,
        };
        st.total_bytes = st.compute_total_bytes();
        Ok(st)
    }

    fn compute_total_bytes(&self) -> usize {
        let mut sum = self.tok_dev.bytes
            + self.dummy.bytes
            + self.r.bytes
            + self.xn.bytes
            + self.gr_r.bytes
            + self.gr_inj.bytes
            + self.x.bytes
            + self.final_h.bytes
            + self.qkv.bytes
            + self.z.bytes
            + self.g_a.bytes
            + self.g_b.bytes
            + self.gdn_decay.bytes
            + self.gdn_beta.bytes
            + self.gdn_y.bytes
            + self.q_gate.bytes
            + self.k_in.bytes
            + self.v_in.bytes
            + self.iqk.bytes
            + self.q_rot.bytes
            + self.gate_buf.bytes
            + self.iq_rot.bytes
            + self.qsa_scores.bytes
            + self.qsa_sel_blocks.bytes
            + self.qsa_sel_counts.bytes
            + self.qsa_splitk_o.bytes
            + self.qsa_splitk_m.bytes
            + self.qsa_splitk_l.bytes
            + self.qsa_y.bytes
            + self.branch_out.bytes
            + self.router_logits.bytes
            + self.topk_ids.bytes
            + self.topk_weights.bytes
            + self.shared_scale.bytes
            + self.shared_h.bytes
            + self.shared_y.bytes
            + self.moe_h.bytes
            + self.y_accum.bytes
            + self.moe_grp_expert_ids.bytes
            + self.moe_grp_pair_offsets.bytes
            + self.moe_grp_pair_slots.bytes
            + self.exl3_x_rot.bytes
            + self.exl3_x_rot_b.bytes
            + self.exl3_part_a.bytes
            + self.exl3_part_b.bytes
            + self.exl3_moe_x_rot.bytes
            + self.exl3_moe_raw.bytes
            + self.ple_conv_state.bytes
            + self.ple_fp8_dev.bytes
            + self.ple_bf16_dev.bytes
            + self.ple_k_dev.bytes
            + self.ple_v_dev.bytes
            + self.ple_u_dev.bytes
            + self.ple_c_dev.bytes
            + self.ple_tree_c_ring.bytes
            + self.lm_topk_part_scores.bytes
            + self.lm_topk_part_ids.bytes
            + self.lm_topk_out_scores.bytes
            + self.lm_topk_out_ids.bytes
            + self.lm_logits_dev.bytes
            + self.dflash_taps_dev.bytes;
        for b in self
            .gdn_conv_states
            .iter()
            .chain(self.gdn_states.iter())
            .chain(self.gdn_tree_ring_qkv.iter())
            .chain(self.gdn_tree_ring_qkv_raw.iter())
            .chain(self.gdn_tree_ring_decay.iter())
            .chain(self.gdn_tree_ring_beta.iter())
            .chain(self.qsa_kv_k.iter())
            .chain(self.qsa_kv_v.iter())
            .chain(self.qsa_kv_scale_k.iter())
            .chain(self.qsa_kv_scale_v.iter())
            .chain(self.qsa_raw_ik.iter())
            .chain(self.qsa_pooled_k.iter())
        {
            sum += b.bytes;
        }
        sum
    }

    fn exl3_refs(&self) -> Exl3ScratchRefs<'_> {
        Exl3ScratchRefs {
            x_rot: &self.exl3_x_rot,
            x_rot_b: &self.exl3_x_rot_b,
            part_a: &self.exl3_part_a,
            part_b: &self.exl3_part_b,
        }
    }

    pub fn reset(&mut self, dims: &Qwen4Dims) -> Result<(), RuntimeError> {
        self.ple_history = NgramHistory::new(dims.eos_token_id as i32);
        self.ple_conv_state.zero_fill();
        self.y_accum.zero_fill();
        for b in self.gdn_conv_states.iter().chain(self.gdn_states.iter()) {
            b.zero_fill();
        }
        Ok(())
    }

    pub fn reconfigure_kv_cache(
        &mut self,
        ctx: &MetalContext,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
    ) -> Result<(), RuntimeError> {
        let max_seq = opts.max_seq_len.max(16);
        let kv_elem_bytes = if opts.kv_cache.is_int8() { 1 } else { 2 };
        let kv_bytes = max_seq * dims.num_kv_heads * dims.head_dim * kv_elem_bytes;
        self.qsa_kv_k.clear();
        self.qsa_kv_v.clear();
        for _ in 0..dims.qsa_layer_count {
            self.qsa_kv_k.push(ctx.alloc_zeroed(kv_bytes)?);
            self.qsa_kv_v.push(ctx.alloc_zeroed(kv_bytes)?);
        }
        self.total_bytes = self.compute_total_bytes();
        Ok(())
    }

    pub fn alloc_spec_snapshot(
        &self,
        ctx: &MetalContext,
    ) -> Result<Qwen4MetalSpecSnapshot, RuntimeError> {
        let ple_conv_state = ctx.alloc_zeroed(self.ple_conv_state.bytes)?;
        let mut gdn_conv_states = Vec::with_capacity(self.gdn_conv_states.len());
        for b in &self.gdn_conv_states {
            gdn_conv_states.push(ctx.alloc_zeroed(b.bytes)?);
        }
        let mut gdn_states = Vec::with_capacity(self.gdn_states.len());
        for b in &self.gdn_states {
            gdn_states.push(ctx.alloc_zeroed(b.bytes)?);
        }
        let mut qsa_pooled_k = Vec::with_capacity(self.qsa_pooled_k.len());
        for b in &self.qsa_pooled_k {
            qsa_pooled_k.push(ctx.alloc_zeroed(b.bytes)?);
        }
        Ok(Qwen4MetalSpecSnapshot {
            seq_pos: 0,
            ple_history: self.ple_history,
            ple_conv_state,
            gdn_conv_states,
            gdn_states,
            qsa_pooled_k,
        })
    }

    pub fn snapshot_into(
        &self,
        seq_pos: usize,
        dst: &mut Qwen4MetalSpecSnapshot,
    ) -> Result<(), RuntimeError> {
        dst.seq_pos = seq_pos;
        dst.ple_history = self.ple_history;
        dst.ple_conv_state.copy_from(&self.ple_conv_state)?;
        copy_buffer_slices(&dst.gdn_conv_states, &self.gdn_conv_states, "gdn_conv_states")?;
        copy_buffer_slices(&dst.gdn_states, &self.gdn_states, "gdn_states")?;
        copy_buffer_slices(&dst.qsa_pooled_k, &self.qsa_pooled_k, "qsa_pooled_k")?;
        Ok(())
    }

    pub fn restore_from(&mut self, src: &Qwen4MetalSpecSnapshot) -> Result<usize, RuntimeError> {
        self.ple_history = src.ple_history;
        self.ple_conv_state.copy_from(&src.ple_conv_state)?;
        copy_buffer_slices(&self.gdn_conv_states, &src.gdn_conv_states, "gdn_conv_states")?;
        copy_buffer_slices(&self.gdn_states, &src.gdn_states, "gdn_states")?;
        copy_buffer_slices(&self.qsa_pooled_k, &src.qsa_pooled_k, "qsa_pooled_k")?;
        Ok(src.seq_pos)
    }
}

pub struct Qwen4MetalSpecSnapshot {
    pub seq_pos: usize,
    pub ple_history: NgramHistory,
    pub ple_conv_state: MetalBuffer,
    pub gdn_conv_states: Vec<MetalBuffer>,
    pub gdn_states: Vec<MetalBuffer>,
    pub qsa_pooled_k: Vec<MetalBuffer>,
}

fn copy_buffer_slices(
    dst: &[MetalBuffer],
    src: &[MetalBuffer],
    label: &str,
) -> Result<(), RuntimeError> {
    if dst.len() != src.len() {
        return Err(RuntimeError::StateError(format!(
            "Qwen4MetalSpecSnapshot {label} count mismatch: dst={} != src={}",
            dst.len(),
            src.len()
        )));
    }
    for (d, s) in dst.iter().zip(src.iter()) {
        d.copy_from(s)?;
    }
    Ok(())
}

fn push_gr_mixer_bufs<'a>(hc: &'a MetalGrMixerWeights, out: &mut Vec<&'a MetalBuffer>) {
    out.push(&hc.hc_norm);
    for mat in [&hc.down_w, &hc.up_perm] {
        match mat {
            MetalGrMatrix::Bf16(b) => out.push(b),
            MetalGrMatrix::Fp8 { w, scales } => {
                out.push(w);
                out.push(scales);
            }
        }
    }
    if let Some(ref inj) = hc.inj_w {
        out.push(inj);
    }
}

fn collect_qwen4_residency_bufs<'a>(
    weights: &'a Qwen4MetalWeights,
    state: &'a Qwen4MetalState,
    dflash: Option<&'a MetalDFlash2Module>,
    mtp_state: Option<&'a MetalQwen4MtpState>,
) -> Vec<&'a MetalBuffer> {
    let mut bufs = Vec::new();
    bufs.push(&weights.embed_tokens);
    push_metal_linear_bufs(&weights.lm_head, &mut bufs);
    push_gr_mixer_bufs(&weights.final_mixer, &mut bufs);
    bufs.push(&weights.qsa_rope_inv_freq);
    if let Some(nextn) = &weights.nextn {
        nextn.push_residency_bufs(&mut bufs);
    }
    if let Some(ms) = mtp_state {
        ms.push_residency_bufs(&mut bufs);
    }
    if let Some(df) = dflash {
        df.push_residency_bufs(&mut bufs);
    }

    for layer in &weights.layers {
        push_gr_mixer_bufs(&layer.attn_hc, &mut bufs);
        match &layer.attn {
            MetalAttnBranchWeights::Gdn(gdn) => {
                push_metal_linear_bufs(&gdn.in_proj_qkv, &mut bufs);
                push_metal_linear_bufs(&gdn.in_proj_z, &mut bufs);
                push_metal_linear_bufs(&gdn.in_proj_a, &mut bufs);
                push_metal_linear_bufs(&gdn.in_proj_b, &mut bufs);
                bufs.push(&gdn.conv_w);
                bufs.push(&gdn.dt_bias);
                bufs.push(&gdn.a_log);
                bufs.push(&gdn.norm_w);
                push_metal_linear_bufs(&gdn.out_proj, &mut bufs);
            }
            MetalAttnBranchWeights::Qsa(qsa) => {
                push_metal_linear_bufs(&qsa.q_proj, &mut bufs);
                push_metal_linear_bufs(&qsa.k_proj, &mut bufs);
                push_metal_linear_bufs(&qsa.v_proj, &mut bufs);
                push_metal_linear_bufs(&qsa.o_proj, &mut bufs);
                bufs.push(&qsa.q_norm_p1);
                bufs.push(&qsa.k_norm_p1);
                push_metal_linear_bufs(&qsa.index_qk_proj, &mut bufs);
                bufs.push(&qsa.idx_q_norm_p1);
                bufs.push(&qsa.idx_k_norm_p1);
            }
        }
        push_gr_mixer_bufs(&layer.mlp_hc, &mut bufs);
        push_metal_linear_bufs(&layer.moe.router_gate, &mut bufs);
        bufs.push(&layer.moe.shared_gate_w);
        push_metal_gated_pair_bufs(&layer.moe.shared_gate_up, &mut bufs);
        push_metal_linear_bufs(&layer.moe.shared_down, &mut bufs);
        push_metal_experts_bufs(&layer.moe.experts, &mut bufs);
        if let Some(ref ple) = layer.ple {
            push_metal_linear_bufs(&ple.key_proj, &mut bufs);
            push_metal_linear_bufs(&ple.value_proj, &mut bufs);
            bufs.push(&ple.conv_w);
            bufs.push(&ple.norm_key_p1);
            bufs.push(&ple.norm_query_p1);
            bufs.push(&ple.norm_conv_p1);
        }
    }

    bufs.extend_from_slice(&[
        &state.tok_dev,
        &state.dummy,
        &state.r,
        &state.xn,
        &state.gr_r,
        &state.gr_inj,
        &state.x,
        &state.final_h,
        &state.qkv,
        &state.z,
        &state.g_a,
        &state.g_b,
        &state.gdn_decay,
        &state.gdn_beta,
        &state.gdn_y,
        &state.q_gate,
        &state.k_in,
        &state.v_in,
        &state.iqk,
        &state.q_rot,
        &state.gate_buf,
        &state.iq_rot,
        &state.qsa_scores,
        &state.qsa_sel_blocks,
        &state.qsa_sel_counts,
        &state.qsa_splitk_o,
        &state.qsa_splitk_m,
        &state.qsa_splitk_l,
        &state.qsa_y,
        &state.branch_out,
        &state.router_logits,
        &state.topk_ids,
        &state.topk_weights,
        &state.shared_scale,
        &state.shared_h,
        &state.shared_y,
        &state.moe_h,
        &state.y_accum,
        &state.exl3_x_rot,
        &state.exl3_x_rot_b,
        &state.exl3_part_a,
        &state.exl3_part_b,
        &state.exl3_moe_x_rot,
        &state.exl3_moe_raw,
        &state.ple_conv_state,
        &state.ple_fp8_dev,
        &state.ple_bf16_dev,
        &state.ple_k_dev,
        &state.ple_v_dev,
        &state.ple_u_dev,
        &state.ple_c_dev,
        &state.ple_tree_c_ring,
        &state.lm_topk_part_scores,
        &state.lm_topk_part_ids,
        &state.lm_topk_out_scores,
        &state.lm_topk_out_ids,
        &state.lm_logits_dev,
        &state.dflash_taps_dev,
    ]);
    for b in state
        .gdn_conv_states
        .iter()
        .chain(state.gdn_states.iter())
        .chain(state.gdn_tree_ring_qkv.iter())
        .chain(state.gdn_tree_ring_qkv_raw.iter())
        .chain(state.gdn_tree_ring_decay.iter())
        .chain(state.gdn_tree_ring_beta.iter())
        .chain(state.qsa_kv_k.iter())
        .chain(state.qsa_kv_v.iter())
        .chain(state.qsa_kv_scale_k.iter())
        .chain(state.qsa_kv_scale_v.iter())
        .chain(state.qsa_raw_ik.iter())
        .chain(state.qsa_pooled_k.iter())
    {
        bufs.push(b);
    }
    bufs
}

pub struct Qwen4MetalEngine {
    // Drop residency guard before weights, state buffers, and MetalContext.
    _residency_guard: Option<MetalResidencyGuard>,
    pub ctx: Arc<MetalContext>,
    pub kernels: Qwen4MetalKernels,
    pub config: ModelConfig,
    pub dims: Qwen4Dims,
    pub opts: Qwen4Options,
    pub weights: Qwen4MetalWeights,
    pub state: Qwen4MetalState,
    pub mtp_state: Option<MetalQwen4MtpState>,
    pub ple_store: Option<HostPleStore>,
    pub external_ple_store: Option<MetalExternalPleStore>,
    pub dflash: Option<MetalDFlash2Module>,
    pub adaptive_draft: AdaptiveDraftPolicy,
    pub voi_arbiter: BayesianVoiArbiter,
    pub tokenizer: Tokenizer,
    pub spec_enabled: bool,
    pub spec_snapshot: Option<Qwen4MetalSpecSnapshot>,
    pub seq_pos: usize,
    pub last_row: usize,
}

impl Qwen4MetalEngine {
    pub fn open(model_dir: impl AsRef<Path>, opts: Qwen4Options) -> Result<Self, RuntimeError> {
        let path = model_dir.as_ref();
        let ordinal = opts.device_ordinal.max(0) as usize;
        let ctx = MetalContext::open(ordinal)?;
        let kernels = Qwen4MetalKernels::compile_and_load(&ctx)?;

        let (config, dims, tokenizer, weights, ple_store, external_ple_store) =
            if let Some(gguf_path) = resolve_qwen4_gguf_path(path)? {
                let gguf = GgufArchive::open(&gguf_path)?;
                let config = ModelConfig::from_gguf_kv(gguf.kv_metadata())?;
                let dims = Qwen4Dims::from_model_config(&config)?;
                let fallback_dir = if path.is_dir() {
                    path
                } else {
                    gguf_path.parent().unwrap_or_else(|| Path::new("."))
                };
                let tokenizer = match Tokenizer::from_gguf(&gguf) {
                    Ok(tok) => tok,
                    Err(e) => Tokenizer::open_model_dir(fallback_dir)?
                        .ok_or(e)?,
                };
                let (weights, ple_store, ext_ple) = load_qwen4_metal_weights_from_source(
                    &gguf,
                    Some((&gguf, &gguf_path)),
                    fallback_dir,
                    &ctx,
                    &kernels.unified,
                    &dims,
                    &opts,
                )?;
                (config, dims, tokenizer, weights, ple_store, ext_ple)
            } else {
                let cfg_path = path.join("config.json");
                let cfg_raw = std::fs::read_to_string(&cfg_path)?;
                let config = ModelConfig::from_hf_config_json(&cfg_raw)?;
                let dims = Qwen4Dims::from_model_config(&config)?;
                let tokenizer = Tokenizer::open_model_dir(path)?
                    .ok_or_else(|| RuntimeError::InvalidArgument("missing tokenizer in model dir".into()))?;
                let (weights, ple_store) =
                    load_qwen4_metal_weights(path, &ctx, &kernels.unified, &dims, &opts)?;
                (config, dims, tokenizer, weights, ple_store, None)
            };

        let companion_dflash = opts
            .companion_mtp_path
            .as_deref()
            .filter(|p| is_dflash_gguf_path(p));
        let explicit_dflash = opts.dflash_dir.as_deref().or(companion_dflash);
        let preserve_dflash_gguf = matches!(
            resolve_metal_dflash_paths(path, explicit_dflash)?,
            Some(MetalDFlashSourcePaths::Gguf(_))
        );
        let dflash = load_metal_dflash2_if_present(
            path,
            explicit_dflash,
            &ctx,
            &kernels.unified,
            &config,
            opts.draft_quant,
            preserve_dflash_gguf,
        )?;
        let mut state = Qwen4MetalState::allocate(&ctx, &dims, &opts)?;
        if let Some(ple_eos) = external_ple_store
            .as_ref()
            .and_then(|ext| ext.reader.params())
            .map(|p| p.eos)
        {
            state.ple_history = NgramHistory::new(ple_eos);
        }
        let mtp_state = if weights
            .nextn
            .as_ref()
            .is_some_and(MetalQwen4NextnWeights::has_full_layer)
        {
            Some(MetalQwen4MtpState::allocate(&ctx, &dims, &opts)?)
        } else {
            None
        };
        let spec_enabled = opts.spec_enabled
            && !matches!(
                std::env::var("DANLU_METAL_SPEC").ok()
                    .as_deref()
                    .map(str::trim),
                Some("0" | "false" | "FALSE" | "off" | "OFF")
            );
        let residency_bufs = collect_qwen4_residency_bufs(
            &weights,
            &state,
            dflash.as_ref(),
            mtp_state.as_ref(),
        );
        let residency_guard = MetalResidencyGuard::acquire(&ctx, &residency_bufs)?;

        Ok(Self {
            _residency_guard: residency_guard,
            ctx,
            kernels,
            config,
            dims,
            opts,
            weights,
            state,
            mtp_state,
            ple_store,
            external_ple_store,
            dflash,
            adaptive_draft: AdaptiveDraftPolicy::new(AdaptiveDraftConfig::default()),
            voi_arbiter: BayesianVoiArbiter::default(),
            tokenizer,
            spec_enabled,
            spec_snapshot: None,
            seq_pos: 0,
            last_row: 0,
        })
    }

    pub fn set_spec_enabled(&mut self, enabled: bool) {
        self.spec_enabled = enabled;
    }

    pub fn ceiling_report(&self) -> BayesianCeilingReport {
        self.voi_arbiter.ceiling_report()
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn dims(&self) -> &Qwen4Dims {
        &self.dims
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn device_name(&self) -> &str {
        &self.ctx.info.name
    }

    pub fn quant_mode(&self) -> &'static str {
        match self.opts.dense_quant {
            DenseQuantMode::Bf16 => "bf16",
            DenseQuantMode::Fp8 => "fp8",
            DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => "nvfp4",
        }
    }

    pub fn active_bytes_per_token(&self) -> u64 {
        self.weights.active_bytes_per_token(&self.dims, &self.opts)
    }

    pub fn vram_used_bytes(&self) -> usize {
        self.weights.total_bytes
            + self.state.total_bytes
            + self.mtp_state.as_ref().map_or(0, |m| m.total_bytes)
    }

    pub fn vram_total_bytes(&self) -> usize {
        (self.ctx.info.recommended_max_working_set_bytes as usize).max(self.vram_used_bytes())
    }

    pub fn reset(&mut self) -> Result<(), RuntimeError> {
        self.seq_pos = 0;
        self.last_row = 0;
        if let Some(df) = &mut self.dflash {
            df.reset();
        }
        if let Some(ms) = &mut self.mtp_state {
            ms.reset();
        }
        self.state.reset(&self.dims)?;
        if let Some(ple_eos) = self
            .external_ple_store
            .as_ref()
            .and_then(|ext| ext.reader.params())
            .map(|p| p.eos)
        {
            self.state.ple_history = NgramHistory::new(ple_eos);
        }
        Ok(())
    }

    pub fn reconfigure_kv_cache(&mut self, mode: KvCacheMode) -> Result<(), RuntimeError> {
        if self.opts.kv_cache != mode {
            self.opts.kv_cache = mode;
            // Drop old residency pin before reallocating KV buffers.
            self._residency_guard = None;
            self.state
                .reconfigure_kv_cache(&self.ctx, &self.dims, &self.opts)?;
            if let Some(ref mut ms) = self.mtp_state {
                ms.reconfigure_kv_cache(&self.ctx, &self.dims, &self.opts)?;
            }
            let residency_bufs = collect_qwen4_residency_bufs(
                &self.weights,
                &self.state,
                self.dflash.as_ref(),
                self.mtp_state.as_ref(),
            );
            self._residency_guard = MetalResidencyGuard::acquire(&self.ctx, &residency_bufs)?;
        }
        self.reset()
    }

    fn write_ple_fp8_to_dev(
        state: &mut Qwen4MetalState,
        h: usize,
        t_count: usize,
    ) -> Result<(), RuntimeError> {
        if h == PLE_TOKEN_BYTES {
            state
                .ple_fp8_dev
                .write_bytes(0, &state.ple_fp8_host[..t_count * PLE_TOKEN_BYTES])?;
        } else {
            let copy_len = h.min(PLE_TOKEN_BYTES);
            let packed = &mut state.ple_packed_host[..t_count * h];
            packed.fill(0);
            for t in 0..t_count {
                let src = &state.ple_fp8_host[t * PLE_TOKEN_BYTES..t * PLE_TOKEN_BYTES + copy_len];
                packed[t * h..t * h + copy_len].copy_from_slice(src);
            }
            state.ple_fp8_dev.write_bytes(0, packed)?;
        }
        Ok(())
    }

    fn gather_ple_for_tokens(&mut self, tokens: &[u32], advance: bool) -> Result<f32, RuntimeError> {
        let t_count = tokens.len();
        let h = self.dims.hidden_size;
        for (dst, &id) in self.state.ple_tok_i32_host[..t_count].iter_mut().zip(tokens.iter()) {
            *dst = id as i32;
        }
        if let Some(ref store) = self.ple_store {
            let next_hist = store.gather_tokens(
                &self.state.ple_tok_i32_host[..t_count],
                self.state.ple_history,
                &mut self.state.ple_row_ids_host[..t_count * PLE_NGRAM_HEADS],
                &mut self.state.ple_fp8_host[..t_count * PLE_TOKEN_BYTES],
            )?;
            if advance {
                self.state.ple_history = next_hist;
            }
            let scale = store.params().weight_scale;
            Self::write_ple_fp8_to_dev(&mut self.state, h, t_count)?;
            return Ok(scale);
        }
        if let Some(ref ext) = self.external_ple_store {
            let total_rows = t_count * PLE_NGRAM_HEADS;
            if ext.use_int4 {
                let int4_len = total_rows * PLE_INT4_ROW_BYTES;
                let next_hist = ext.reader.gather_tokens_int4(
                    &self.state.ple_tok_i32_host[..t_count],
                    self.state.ple_history,
                    &mut self.state.ple_row_ids_host[..total_rows],
                    &mut self.state.ple_int4_host[..int4_len],
                )?;
                if advance {
                    self.state.ple_history = next_hist;
                }
                let mut f32_row = [0.0f32; PLE_ROW_BYTES];
                for r in 0..total_rows {
                    let chunk = &self.state.ple_int4_host
                        [r * PLE_INT4_ROW_BYTES..(r + 1) * PLE_INT4_ROW_BYTES];
                    let mut scales = [0u16; 4];
                    for (idx, s) in scales.iter_mut().enumerate() {
                        *s = u16::from_le_bytes([chunk[idx * 2], chunk[idx * 2 + 1]]);
                    }
                    let mut qs = [0u8; PLE_ROW_BYTES / 2];
                    qs.copy_from_slice(&chunk[8..]);
                    decode_ple_row_int4(&PleInt4Row { scales, qs }, &mut f32_row);
                    let dst = &mut self.state.ple_fp8_host[r * PLE_ROW_BYTES..(r + 1) * PLE_ROW_BYTES];
                    for (d, &v) in dst.iter_mut().zip(f32_row.iter()) {
                        *d = f32_to_e4m3fn(v);
                    }
                }
            } else {
                let f32_len = total_rows * PLE_ROW_BYTES;
                let next_hist = ext.reader.gather_tokens_f32(
                    &self.state.ple_tok_i32_host[..t_count],
                    self.state.ple_history,
                    &mut self.state.ple_row_ids_host[..total_rows],
                    &mut self.state.ple_f32_host[..f32_len],
                )?;
                if advance {
                    self.state.ple_history = next_hist;
                }
                for (d, &v) in self.state.ple_fp8_host[..f32_len]
                    .iter_mut()
                    .zip(self.state.ple_f32_host[..f32_len].iter())
                {
                    *d = f32_to_e4m3fn(v);
                }
            }
            let scale = ext.weight_scale;
            Self::write_ple_fp8_to_dev(&mut self.state, h, t_count)?;
            return Ok(scale);
        }
        Ok(1.0)
    }

    fn gather_ple_for_tree(
        &mut self,
        tokens: &[u32],
        parent_idx: &[i8],
    ) -> Result<(f32, [NgramHistory; QWEN4_METAL_T_CHUNK]), RuntimeError> {
        let t_count = tokens.len();
        let h = self.dims.hidden_size;
        let mut hist_after = [self.state.ple_history; QWEN4_METAL_T_CHUNK];
        if t_count == 0 {
            return Ok((1.0, hist_after));
        }
        for (dst, &id) in self.state.ple_tok_i32_host[..t_count].iter_mut().zip(tokens.iter()) {
            *dst = id as i32;
        }
        let mut row_ids_1 = [0u64; PLE_NGRAM_HEADS];
        if let Some(ref store) = self.ple_store {
            for t in 0..t_count {
                let p = parent_idx[t];
                let base_h = if p < 0 {
                    self.state.ple_history
                } else {
                    hist_after[p as usize]
                };
                let dst = &mut self.state.ple_fp8_host
                    [t * PLE_TOKEN_BYTES..(t + 1) * PLE_TOKEN_BYTES];
                hist_after[t] = store.gather_tokens(
                    &self.state.ple_tok_i32_host[t..t + 1],
                    base_h,
                    &mut row_ids_1,
                    dst,
                )?;
            }
            let scale = store.params().weight_scale;
            Self::write_ple_fp8_to_dev(&mut self.state, h, t_count)?;
            return Ok((scale, hist_after));
        }
        if let Some(ref ext) = self.external_ple_store {
            let mut f32_row = [0.0f32; PLE_ROW_BYTES];
            for t in 0..t_count {
                let p = parent_idx[t];
                let base_h = if p < 0 {
                    self.state.ple_history
                } else {
                    hist_after[p as usize]
                };
                if ext.use_int4 {
                    let int4_len = PLE_NGRAM_HEADS * PLE_INT4_ROW_BYTES;
                    hist_after[t] = ext.reader.gather_tokens_int4(
                        &self.state.ple_tok_i32_host[t..t + 1],
                        base_h,
                        &mut row_ids_1,
                        &mut self.state.ple_int4_host[..int4_len],
                    )?;
                    for r in 0..PLE_NGRAM_HEADS {
                        let chunk = &self.state.ple_int4_host
                            [r * PLE_INT4_ROW_BYTES..(r + 1) * PLE_INT4_ROW_BYTES];
                        let mut scales = [0u16; 4];
                        for (idx, s) in scales.iter_mut().enumerate() {
                            *s = u16::from_le_bytes([chunk[idx * 2], chunk[idx * 2 + 1]]);
                        }
                        let mut qs = [0u8; PLE_ROW_BYTES / 2];
                        qs.copy_from_slice(&chunk[8..]);
                        decode_ple_row_int4(&PleInt4Row { scales, qs }, &mut f32_row);
                        let dst = &mut self.state.ple_fp8_host
                            [t * PLE_TOKEN_BYTES + r * PLE_ROW_BYTES
                                ..t * PLE_TOKEN_BYTES + (r + 1) * PLE_ROW_BYTES];
                        for (d, &v) in dst.iter_mut().zip(f32_row.iter()) {
                            *d = f32_to_e4m3fn(v);
                        }
                    }
                } else {
                    let f32_len = PLE_NGRAM_HEADS * PLE_ROW_BYTES;
                    hist_after[t] = ext.reader.gather_tokens_f32(
                        &self.state.ple_tok_i32_host[t..t + 1],
                        base_h,
                        &mut row_ids_1,
                        &mut self.state.ple_f32_host[..f32_len],
                    )?;
                    let dst = &mut self.state.ple_fp8_host
                        [t * PLE_TOKEN_BYTES..(t + 1) * PLE_TOKEN_BYTES];
                    for (d, &v) in dst
                        .iter_mut()
                        .zip(self.state.ple_f32_host[..f32_len].iter())
                    {
                        *d = f32_to_e4m3fn(v);
                    }
                }
            }
            let scale = ext.weight_scale;
            Self::write_ple_fp8_to_dev(&mut self.state, h, t_count)?;
            return Ok((scale, hist_after));
        }
        Ok((1.0, hist_after))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gr_mix(
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &Qwen4MetalKernels,
        hc: &MetalGrMixerWeights,
        state: &Qwen4MetalState,
        dims: &Qwen4Dims,
        t_count: usize,
        with_inject: bool,
        out_x: &MetalBuffer,
    ) {
        Self::encode_gr_mix_r(
            enc,
            kernels,
            hc,
            &state.r,
            state,
            dims,
            t_count,
            with_inject,
            out_x,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gr_mix_r(
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &Qwen4MetalKernels,
        hc: &MetalGrMixerWeights,
        r_buf: &MetalBuffer,
        state: &Qwen4MetalState,
        dims: &Qwen4Dims,
        t_count: usize,
        with_inject: bool,
        out_x: &MetalBuffer,
    ) {
        let t_u = t_count as u32;
        let h_u = dims.hidden_size as u32;
        let s_u = dims.hc_count as u32;
        let sh_u = (dims.hc_count * dims.hidden_size) as u32;
        let lr_u = dims.hc_lowrank as u32;

        let w_stride = if hc.hc_norm.bytes >= dims.hc_count * dims.hidden_size * 4 {
            h_u
        } else {
            0
        };
        let norm_p = MslQwen4GrNormParams {
            t_count: t_u,
            h_dim: h_u,
            s_streams: s_u,
            w_stride,
            eps: dims.rms_norm_eps,
            add_one: hc.hc_norm_add_one,
        };
        enc.set_pipeline(&kernels.gr_norm_grouped);
        enc.set_buffer(0, r_buf, 0);
        enc.set_buffer(1, &hc.hc_norm, 0);
        enc.set_buffer(2, &state.xn, 0);
        enc.set_bytes(3, &norm_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count * dims.hc_count), tg_1d(256));
        enc.memory_barrier_buffers();

        let down_rows = dims.hc_lowrank + if with_inject { dims.hc_count } else { 0 };
        let sh_vec = (dims.hc_count * dims.hidden_size).is_multiple_of(4);
        let h_vec = dims.hidden_size.is_multiple_of(4) && dims.hc_lowrank.is_multiple_of(4);
        let use_multi = (2..=16).contains(&t_count);
        let down_p = MslQwen4GrDownParams {
            t_count: t_u,
            sh_dim: sh_u,
            lowrank: lr_u,
            s_streams: s_u,
            with_inject: u32::from(with_inject),
            _pad0: 0,
        };
        let inj_buf = hc.inj_w.as_ref().unwrap_or(&state.dummy);
        let down_grid = if use_multi {
            MtlSize::grid_1d(down_rows.div_ceil(2))
        } else if t_count == 1 {
            MtlSize::grid_2d(down_rows.div_ceil(2), 1)
        } else if sh_vec {
            MtlSize::grid_2d(down_rows.div_ceil(8), t_count)
        } else {
            MtlSize::grid_2d(down_rows, t_count)
        };
        match &hc.down_w {
            MetalGrMatrix::Bf16(dw) => {
                enc.set_pipeline(if use_multi {
                    &kernels.gr_down_silu_inject_bf16_multi
                } else if t_count == 1 {
                    &kernels.gr_down_silu_inject_bf16_t1
                } else if sh_vec {
                    &kernels.gr_down_silu_inject_bf16_vec
                } else {
                    &kernels.gr_down_silu_inject_bf16
                });
                enc.set_buffer(0, &state.xn, 0);
                enc.set_buffer(1, dw, 0);
                enc.set_buffer(2, inj_buf, 0);
                enc.set_buffer(3, &state.gr_r, 0);
                enc.set_buffer(4, &state.gr_inj, 0);
                enc.set_bytes(5, &down_p);
                enc.dispatch_threadgroups(down_grid, tg_1d(256));
            }
            MetalGrMatrix::Fp8 { w, scales } => {
                enc.set_pipeline(if use_multi {
                    &kernels.gr_down_silu_inject_fp8_multi
                } else if t_count == 1 {
                    &kernels.gr_down_silu_inject_fp8_t1
                } else if sh_vec {
                    &kernels.gr_down_silu_inject_fp8_vec
                } else {
                    &kernels.gr_down_silu_inject_fp8
                });
                enc.set_buffer(0, &state.xn, 0);
                enc.set_buffer(1, w, 0);
                enc.set_buffer(2, scales, 0);
                enc.set_buffer(3, inj_buf, 0);
                enc.set_buffer(4, &state.gr_r, 0);
                enc.set_buffer(5, &state.gr_inj, 0);
                enc.set_bytes(6, &down_p);
                enc.dispatch_threadgroups(down_grid, tg_1d(256));
            }
        }
        enc.memory_barrier_buffers();

        let up_p = MslQwen4GrUpParams {
            t_count: t_u,
            h_dim: h_u,
            lowrank: lr_u,
            s_streams: s_u,
        };
        let up_grid = if use_multi {
            MtlSize::grid_1d(dims.hidden_size.div_ceil(8))
        } else {
            MtlSize::grid_2d(dims.hidden_size.div_ceil(8), t_count)
        };
        match &hc.up_perm {
            MetalGrMatrix::Bf16(up) => {
                enc.set_pipeline(if use_multi {
                    &kernels.gr_up_mix_reduce_bf16_multi
                } else if h_vec {
                    &kernels.gr_up_mix_reduce_bf16_vec
                } else {
                    &kernels.gr_up_mix_reduce_bf16
                });
                enc.set_buffer(0, &state.xn, 0);
                enc.set_buffer(1, &state.gr_r, 0);
                enc.set_buffer(2, up, 0);
                enc.set_buffer(3, out_x, 0);
                enc.set_bytes(4, &up_p);
                enc.dispatch_threadgroups(up_grid, tg_1d(256));
            }
            MetalGrMatrix::Fp8 { w, scales } => {
                enc.set_pipeline(if use_multi {
                    &kernels.gr_up_mix_reduce_fp8_multi
                } else if h_vec {
                    &kernels.gr_up_mix_reduce_fp8_vec
                } else {
                    &kernels.gr_up_mix_reduce_fp8
                });
                enc.set_buffer(0, &state.xn, 0);
                enc.set_buffer(1, &state.gr_r, 0);
                enc.set_buffer(2, w, 0);
                enc.set_buffer(3, scales, 0);
                enc.set_buffer(4, out_x, 0);
                enc.set_bytes(5, &up_p);
                enc.dispatch_threadgroups(up_grid, tg_1d(256));
            }
        }
        enc.memory_barrier_buffers();
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_ple_block(
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &Qwen4MetalKernels,
        ple: &MetalPleWeights,
        state: &Qwen4MetalState,
        weight_scale: f32,
        t_count: usize,
        dims: &Qwen4Dims,
        write_state: bool,
    ) {
        let total_elems = t_count * dims.hidden_size;
        let dq_p = MslQwen4PleDequantParams {
            total_elems: total_elems as u32,
            weight_scale,
        };
        enc.set_pipeline(&kernels.ple_dequant_fp8);
        enc.set_buffer(0, &state.ple_fp8_dev, 0);
        enc.set_buffer(1, &state.ple_bf16_dev, 0);
        enc.set_bytes(2, &dq_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(total_elems.div_ceil(256)), tg_1d(256));
        enc.memory_barrier_buffers();

        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &ple.key_proj,
            &state.ple_bf16_dev,
            0,
            &state.ple_k_dev,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &ple.value_proj,
            &state.ple_bf16_dev,
            0,
            &state.ple_v_dev,
            &state.dummy,
            t_count,
            0,
        );

        let gate_p = MslQwen4PleGateParams {
            t_count: t_count as u32,
            h_dim: dims.hidden_size as u32,
            s_streams: dims.hc_count as u32,
            eps: dims.rms_norm_eps,
        };
        enc.set_pipeline(&kernels.ple_gate_gv_conv_norm);
        enc.set_buffer(0, &state.r, 0);
        enc.set_buffer(1, &state.ple_k_dev, 0);
        enc.set_buffer(2, &state.ple_v_dev, 0);
        enc.set_buffer(3, &ple.norm_key_p1, 0);
        enc.set_buffer(4, &ple.norm_query_p1, 0);
        enc.set_buffer(5, &ple.norm_conv_p1, 0);
        enc.set_buffer(6, &state.ple_u_dev, 0);
        enc.set_buffer(7, &state.ple_c_dev, 0);
        enc.set_bytes(8, &gate_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count * dims.hc_count), tg_1d(256));
        enc.memory_barrier_buffers();

        let sh_dim = dims.hc_count * dims.hidden_size;
        let conv_p = MslQwen4PleConvParams {
            t_count: t_count as u32,
            sh_dim: sh_dim as u32,
            write_state: u32::from(write_state),
            _pad0: 0,
        };
        enc.set_pipeline(&kernels.ple_dilated_conv_inject);
        enc.set_buffer(0, &state.r, 0);
        enc.set_buffer(1, &state.ple_u_dev, 0);
        enc.set_buffer(2, &state.ple_c_dev, 0);
        enc.set_buffer(3, &ple.conv_w, 0);
        enc.set_buffer(4, &state.ple_conv_state, 0);
        enc.set_bytes(5, &conv_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(sh_dim.div_ceil(256)), tg_1d(256));
        enc.memory_barrier_buffers();
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gdn_branch(
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &Qwen4MetalKernels,
        gdn: &MetalGdnLayerWeights,
        state: &Qwen4MetalState,
        g_idx: usize,
        dims: &Qwen4Dims,
        t_count: usize,
        write_in_place: bool,
        tiled_heads: bool,
    ) {
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &gdn.in_proj_qkv,
            &state.x,
            0,
            &state.qkv,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &gdn.in_proj_z,
            &state.x,
            0,
            &state.z,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &gdn.in_proj_a,
            &state.x,
            0,
            &state.g_a,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &gdn.in_proj_b,
            &state.x,
            0,
            &state.g_b,
            &state.dummy,
            t_count,
            0,
        );
        enc.memory_barrier_buffers();

        if dims.gdn_head_dim <= 256 {
            let fe_p = MslQwen4GdnFrontendParams {
                t_count: t_count as u32,
                qk_heads: dims.gdn_qk_heads as u32,
                v_heads: dims.gdn_v_heads as u32,
                head_dim: dims.gdn_head_dim as u32,
                write_in_place: u32::from(write_in_place),
                _pad0: 0,
            };
            enc.set_pipeline(&kernels.gdn_fused_frontend_bf16);
            enc.set_buffer(0, &state.qkv, 0);
            enc.set_buffer(1, &gdn.conv_w, 0);
            enc.set_buffer(2, &state.gdn_conv_states[g_idx], 0);
            enc.set_buffer(3, &state.g_a, 0);
            enc.set_buffer(4, &state.g_b, 0);
            enc.set_buffer(5, &gdn.dt_bias, 0);
            enc.set_buffer(6, &gdn.a_log, 0);
            enc.set_buffer(7, &state.gdn_decay, 0);
            enc.set_buffer(8, &state.gdn_beta, 0);
            enc.set_bytes(9, &fe_p);
            enc.dispatch_threadgroups(
                MtlSize::grid_1d(2 * dims.gdn_qk_heads + dims.gdn_v_heads),
                tg_1d(256),
            );
            enc.memory_barrier_buffers();

            let rec_p = MslQwen4GdnRecParams {
                t_count: t_count as u32,
                qk_heads: dims.gdn_qk_heads as u32,
                v_heads: dims.gdn_v_heads as u32,
                head_dim: dims.gdn_head_dim as u32,
                write_in_place: u32::from(write_in_place),
                tiled_heads: u32::from(tiled_heads),
            };
            if dims.gdn_head_dim <= 128 && dims.gdn_head_dim.is_multiple_of(4) {
                enc.set_pipeline(&kernels.gdn_recurrent_fp32_prenorm_vec4);
                enc.set_buffer(0, &state.qkv, 0);
                enc.set_buffer(1, &state.gdn_decay, 0);
                enc.set_buffer(2, &state.gdn_beta, 0);
                enc.set_buffer(3, &state.gdn_states[g_idx], 0);
                enc.set_buffer(4, &state.gdn_y, 0);
                enc.set_bytes(5, &rec_p);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(dims.gdn_v_heads, dims.gdn_head_dim.div_ceil(4)),
                    MtlSize::new(32, 4, 1),
                );
            } else {
                enc.set_pipeline(&kernels.gdn_recurrent_fp32_prenorm);
                enc.set_buffer(0, &state.qkv, 0);
                enc.set_buffer(1, &state.gdn_decay, 0);
                enc.set_buffer(2, &state.gdn_beta, 0);
                enc.set_buffer(3, &state.gdn_states[g_idx], 0);
                enc.set_buffer(4, &state.gdn_y, 0);
                enc.set_bytes(5, &rec_p);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(dims.gdn_v_heads, dims.gdn_head_dim),
                    tg_1d(32),
                );
            }
        } else {
            let conv_p = MslQwen4GdnConvParams {
                t_count: t_count as u32,
                d_tot: dims.gdn_d_tot as u32,
                write_in_place: u32::from(write_in_place),
                _pad0: 0,
            };
            enc.set_pipeline(&kernels.gdn_conv4_silu);
            enc.set_buffer(0, &state.qkv, 0);
            enc.set_buffer(1, &gdn.conv_w, 0);
            enc.set_buffer(2, &state.gdn_conv_states[g_idx], 0);
            enc.set_bytes(3, &conv_p);
            enc.dispatch_threadgroups(
                MtlSize::grid_1d(dims.gdn_d_tot.div_ceil(256)),
                tg_1d(256),
            );
            enc.memory_barrier_buffers();

            let rec_p = MslQwen4GdnRecParams {
                t_count: t_count as u32,
                qk_heads: dims.gdn_qk_heads as u32,
                v_heads: dims.gdn_v_heads as u32,
                head_dim: dims.gdn_head_dim as u32,
                write_in_place: u32::from(write_in_place),
                tiled_heads: u32::from(tiled_heads),
            };
            enc.set_pipeline(&kernels.gdn_recurrent_fp32);
            enc.set_buffer(0, &state.qkv, 0);
            enc.set_buffer(1, &state.g_a, 0);
            enc.set_buffer(2, &state.g_b, 0);
            enc.set_buffer(3, &gdn.dt_bias, 0);
            enc.set_buffer(4, &gdn.a_log, 0);
            enc.set_buffer(5, &state.gdn_states[g_idx], 0);
            enc.set_buffer(6, &state.gdn_y, 0);
            enc.set_bytes(7, &rec_p);
            enc.dispatch_threadgroups(
                MtlSize::grid_2d(dims.gdn_v_heads, dims.gdn_head_dim),
                tg_1d(32),
            );
        }

        let norm_p = MslQwen4GdnOutNormParams {
            t_count: t_count as u32,
            v_heads: dims.gdn_v_heads as u32,
            head_dim: dims.gdn_head_dim as u32,
            eps: dims.rms_norm_eps,
        };
        enc.memory_barrier_buffers();
        enc.set_pipeline(&kernels.gdn_out_norm_sigmoid);
        enc.set_buffer(0, &state.gdn_y, 0);
        enc.set_buffer(1, &state.z, 0);
        enc.set_buffer(2, &gdn.norm_w, 0);
        enc.set_buffer(3, &state.gdn_y, 0);
        enc.set_bytes(4, &norm_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count * dims.gdn_v_heads), tg_1d(256));
        enc.memory_barrier_buffers();

        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &gdn.out_proj,
            &state.gdn_y,
            0,
            &state.branch_out,
            &state.dummy,
            t_count,
            0,
        );

        let inj_p = MslQwen4GrInjectParams {
            t_count: t_count as u32,
            h_dim: dims.hidden_size as u32,
            s_streams: dims.hc_count as u32,
            top_k: 0,
        };
        enc.set_pipeline(&kernels.gr_residual_inject);
        enc.set_buffer(0, &state.r, 0);
        enc.set_buffer(1, &state.branch_out, 0);
        enc.set_buffer(2, &state.gr_inj, 0);
        enc.set_bytes(3, &inj_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d(dims.hidden_size.div_ceil(256), t_count),
            tg_1d(256),
        );
        enc.memory_barrier_buffers();
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_qsa_branch(
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &Qwen4MetalKernels,
        qsa: &MetalQsaLayerWeights,
        weights: &Qwen4MetalWeights,
        state: &Qwen4MetalState,
        q_idx: usize,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
        t_count: usize,
        start_pos: u32,
    ) {
        Self::encode_qsa_branch_with_kv(
            enc,
            kernels,
            qsa,
            weights,
            &state.r,
            &state.qsa_kv_k[q_idx],
            &state.qsa_kv_v[q_idx],
            &state.qsa_kv_scale_k[q_idx],
            &state.qsa_kv_scale_v[q_idx],
            &state.qsa_raw_ik[q_idx],
            &state.qsa_pooled_k[q_idx],
            state,
            dims,
            opts,
            t_count,
            start_pos,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_qsa_branch_with_kv(
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &Qwen4MetalKernels,
        qsa: &MetalQsaLayerWeights,
        weights: &Qwen4MetalWeights,
        r_buf: &MetalBuffer,
        kv_k: &MetalBuffer,
        kv_v: &MetalBuffer,
        kv_scale_k: &MetalBuffer,
        kv_scale_v: &MetalBuffer,
        raw_ik: &MetalBuffer,
        pooled_k: &MetalBuffer,
        state: &Qwen4MetalState,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
        t_count: usize,
        start_pos: u32,
    ) {
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &qsa.q_proj,
            &state.x,
            0,
            &state.q_gate,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &qsa.k_proj,
            &state.x,
            0,
            &state.k_in,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &qsa.v_proj,
            &state.x,
            0,
            &state.v_in,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &qsa.index_qk_proj,
            &state.x,
            0,
            &state.iqk,
            &state.dummy,
            t_count,
            0,
        );

        let kv_is_int8 = u32::from(opts.kv_cache.is_int8());
        enc.memory_barrier_buffers();
        let prep_p = MslQwen4QsaPrepParams {
            t_count: t_count as u32,
            start_pos,
            n_q: dims.num_heads as u32,
            n_kv: dims.num_kv_heads as u32,
            n_idx: dims.idx_q_heads as u32,
            head_dim: dims.head_dim as u32,
            idx_head_dim: dims.idx_head_dim as u32,
            rotary_dim: dims.rotary_dim as u32,
            kv_is_int8,
            eps: dims.rms_norm_eps,
        };
        let qk_gx = dims.num_heads + 2 * dims.num_kv_heads + dims.idx_q_heads + 1;
        enc.set_pipeline(&kernels.qsa_qk_norm_rope_kv_append);
        enc.set_buffer(0, &state.q_gate, 0);
        enc.set_buffer(1, &state.k_in, 0);
        enc.set_buffer(2, &state.v_in, 0);
        enc.set_buffer(3, &state.iqk, 0);
        enc.set_buffer(4, &qsa.q_norm_p1, 0);
        enc.set_buffer(5, &qsa.k_norm_p1, 0);
        enc.set_buffer(6, &qsa.idx_q_norm_p1, 0);
        enc.set_buffer(7, &weights.qsa_rope_inv_freq, 0);
        enc.set_buffer(8, &state.q_rot, 0);
        enc.set_buffer(9, &state.gate_buf, 0);
        enc.set_buffer(10, kv_k, 0);
        enc.set_buffer(11, kv_v, 0);
        enc.set_buffer(12, kv_scale_k, 0);
        enc.set_buffer(13, kv_scale_v, 0);
        enc.set_buffer(14, &state.iq_rot, 0);
        enc.set_buffer(15, raw_ik, 0);
        enc.set_bytes(16, &prep_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(qk_gx, t_count), tg_1d(256));
        enc.memory_barrier_buffers();

        let max_end_blocks = (((start_pos as usize) + t_count) / 4).max(1);
        let idx_gx = max_end_blocks.div_ceil(4);
        let idx_p = MslQwen4QsaIdxParams {
            t_count: t_count as u32,
            start_pos,
            n_idx: dims.idx_q_heads as u32,
            idx_head_dim: dims.idx_head_dim as u32,
            rotary_dim: dims.rotary_dim as u32,
            max_blocks: state.max_blocks as u32,
            budget_blocks: state.idx_budget_blocks as u32,
            eps: dims.rms_norm_eps,
        };
        enc.set_pipeline(&kernels.qsa_indexer_update_and_score);
        enc.set_buffer(0, raw_ik, 0);
        enc.set_buffer(1, &qsa.idx_k_norm_p1, 0);
        enc.set_buffer(2, &weights.qsa_rope_inv_freq, 0);
        enc.set_buffer(3, pooled_k, 0);
        enc.set_buffer(4, &state.iq_rot, 0);
        enc.set_buffer(5, &state.qsa_scores, 0);
        enc.set_bytes(6, &idx_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(idx_gx, t_count), tg_1d(128));
        enc.memory_barrier_buffers();

        let top_p = MslQwen4QsaTopkParams {
            t_count: t_count as u32,
            start_pos,
            max_blocks: state.max_blocks as u32,
            budget_blocks: state.idx_budget_blocks as u32,
        };
        enc.set_pipeline(&kernels.qsa_indexer_top512);
        enc.set_buffer(0, &state.qsa_scores, 0);
        enc.set_buffer(1, &state.qsa_sel_blocks, 0);
        enc.set_buffer(2, &state.qsa_sel_counts, 0);
        enc.set_bytes(3, &top_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
        enc.memory_barrier_buffers();

        let attn_p = MslQwen4QsaAttnParams {
            t_count: t_count as u32,
            start_pos,
            n_q: dims.num_heads as u32,
            n_kv: dims.num_kv_heads as u32,
            head_dim: dims.head_dim as u32,
            num_splits: QWEN4_METAL_QSA_SPLITS as u32,
            kv_is_int8,
            budget_blocks: state.idx_budget_blocks as u32,
            attn_scale: 1.0f32 / (dims.head_dim as f32).sqrt(),
            _pad0: 0,
        };
        enc.set_pipeline(&kernels.qsa_attention_splitk);
        enc.set_buffer(0, &state.q_rot, 0);
        enc.set_buffer(1, kv_k, 0);
        enc.set_buffer(2, kv_v, 0);
        enc.set_buffer(3, kv_scale_k, 0);
        enc.set_buffer(4, kv_scale_v, 0);
        enc.set_buffer(5, &state.qsa_sel_blocks, 0);
        enc.set_buffer(6, &state.qsa_sel_counts, 0);
        enc.set_buffer(7, &state.qsa_splitk_o, 0);
        enc.set_buffer(8, &state.qsa_splitk_m, 0);
        enc.set_buffer(9, &state.qsa_splitk_l, 0);
        enc.set_bytes(10, &attn_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_3d(QWEN4_METAL_QSA_SPLITS, dims.num_heads, t_count),
            tg_1d(256),
        );
        enc.memory_barrier_buffers();

        let merge_p = MslQwen4QsaMergeParams {
            t_count: t_count as u32,
            n_q: dims.num_heads as u32,
            head_dim: dims.head_dim as u32,
            num_splits: QWEN4_METAL_QSA_SPLITS as u32,
        };
        enc.set_pipeline(&kernels.qsa_attention_merge_sigmoid);
        enc.set_buffer(0, &state.qsa_splitk_o, 0);
        enc.set_buffer(1, &state.qsa_splitk_m, 0);
        enc.set_buffer(2, &state.qsa_splitk_l, 0);
        enc.set_buffer(3, &state.gate_buf, 0);
        enc.set_buffer(4, &state.qsa_y, 0);
        enc.set_bytes(5, &merge_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(dims.num_heads, t_count), tg_1d(256));
        enc.memory_barrier_buffers();

        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &qsa.o_proj,
            &state.qsa_y,
            0,
            &state.branch_out,
            &state.dummy,
            t_count,
            0,
        );

        let inj_p = MslQwen4GrInjectParams {
            t_count: t_count as u32,
            h_dim: dims.hidden_size as u32,
            s_streams: dims.hc_count as u32,
            top_k: 0,
        };
        enc.set_pipeline(&kernels.gr_residual_inject);
        enc.set_buffer(0, r_buf, 0);
        enc.set_buffer(1, &state.branch_out, 0);
        enc.set_buffer(2, &state.gr_inj, 0);
        enc.set_bytes(3, &inj_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d(dims.hidden_size.div_ceil(256), t_count),
            tg_1d(256),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_ple_tree_block(
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &Qwen4MetalKernels,
        ple: &MetalPleWeights,
        state: &Qwen4MetalState,
        weight_scale: f32,
        parent_idx: [i32; 16],
        t_count: usize,
        dims: &Qwen4Dims,
    ) {
        let total_elems = t_count * dims.hidden_size;
        let dq_p = MslQwen4PleDequantParams {
            total_elems: total_elems as u32,
            weight_scale,
        };
        enc.set_pipeline(&kernels.ple_dequant_fp8);
        enc.set_buffer(0, &state.ple_fp8_dev, 0);
        enc.set_buffer(1, &state.ple_bf16_dev, 0);
        enc.set_bytes(2, &dq_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(total_elems.div_ceil(256)), tg_1d(256));
        enc.memory_barrier_buffers();

        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &ple.key_proj,
            &state.ple_bf16_dev,
            0,
            &state.ple_k_dev,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &ple.value_proj,
            &state.ple_bf16_dev,
            0,
            &state.ple_v_dev,
            &state.dummy,
            t_count,
            0,
        );

        let gate_p = MslQwen4PleGateParams {
            t_count: t_count as u32,
            h_dim: dims.hidden_size as u32,
            s_streams: dims.hc_count as u32,
            eps: dims.rms_norm_eps,
        };
        enc.set_pipeline(&kernels.ple_gate_gv_conv_norm);
        enc.set_buffer(0, &state.r, 0);
        enc.set_buffer(1, &state.ple_k_dev, 0);
        enc.set_buffer(2, &state.ple_v_dev, 0);
        enc.set_buffer(3, &ple.norm_key_p1, 0);
        enc.set_buffer(4, &ple.norm_query_p1, 0);
        enc.set_buffer(5, &ple.norm_conv_p1, 0);
        enc.set_buffer(6, &state.ple_u_dev, 0);
        enc.set_buffer(7, &state.ple_c_dev, 0);
        enc.set_bytes(8, &gate_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count * dims.hc_count), tg_1d(256));
        enc.memory_barrier_buffers();

        let sh_dim = dims.hc_count * dims.hidden_size;
        let tree_p = MslQwen4TreePleConvParams {
            parent_idx,
            commit_nodes: [0u32; 16],
            t_count: t_count as u32,
            sh_dim: sh_dim as u32,
            commit_len: 0,
            _pad0: 0,
        };
        enc.set_pipeline(&kernels.ple_tree_dilated_conv_inject);
        enc.set_buffer(0, &state.r, 0);
        enc.set_buffer(1, &state.ple_u_dev, 0);
        enc.set_buffer(2, &state.ple_c_dev, 0);
        enc.set_buffer(3, &ple.conv_w, 0);
        enc.set_buffer(4, &state.ple_conv_state, 0);
        enc.set_buffer(5, &state.ple_tree_c_ring, 0);
        enc.set_bytes(6, &tree_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(sh_dim.div_ceil(256)), tg_1d(256));
        enc.memory_barrier_buffers();
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gdn_tree_branch(
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &Qwen4MetalKernels,
        gdn: &MetalGdnLayerWeights,
        state: &Qwen4MetalState,
        g_idx: usize,
        dims: &Qwen4Dims,
        parent_idx: [i32; 16],
        t_count: usize,
        tiled_heads: bool,
    ) {
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &gdn.in_proj_qkv,
            &state.x,
            0,
            &state.qkv,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &gdn.in_proj_z,
            &state.x,
            0,
            &state.z,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &gdn.in_proj_a,
            &state.x,
            0,
            &state.g_a,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &gdn.in_proj_b,
            &state.x,
            0,
            &state.g_b,
            &state.dummy,
            t_count,
            0,
        );

        let tree_p = MslQwen4TreeGdnParams {
            parent_idx,
            commit_nodes: [0u32; 16],
            t_count: t_count as u32,
            d_tot: dims.gdn_d_tot as u32,
            qk_heads: dims.gdn_qk_heads as u32,
            v_heads: dims.gdn_v_heads as u32,
            head_dim: dims.gdn_head_dim as u32,
            commit_len: 0,
            tiled_heads: u32::from(tiled_heads),
            ring_cap: QWEN4_METAL_T_CHUNK as u32,
            ring_head: 0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_pipeline(&kernels.gdn_tree_conv_verify_bf16);
        enc.set_buffer(0, &state.qkv, 0);
        enc.set_buffer(1, &gdn.conv_w, 0);
        enc.set_buffer(2, &state.gdn_conv_states[g_idx], 0);
        enc.set_buffer(3, &state.gdn_tree_ring_qkv_raw[g_idx], 0);
        enc.set_bytes(4, &tree_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_1d(dims.gdn_d_tot.div_ceil(256)),
            tg_1d(256),
        );
        enc.memory_barrier_buffers();

        enc.set_pipeline(&kernels.gdn_tree_verify_fp32);
        enc.set_buffer(0, &state.qkv, 0);
        enc.set_buffer(1, &state.g_a, 0);
        enc.set_buffer(2, &state.g_b, 0);
        enc.set_buffer(3, &gdn.dt_bias, 0);
        enc.set_buffer(4, &gdn.a_log, 0);
        enc.set_buffer(5, &state.gdn_states[g_idx], 0);
        enc.set_buffer(6, &state.gdn_y, 0);
        enc.set_buffer(7, &state.gdn_tree_ring_qkv[g_idx], 0);
        enc.set_buffer(8, &state.gdn_tree_ring_decay[g_idx], 0);
        enc.set_buffer(9, &state.gdn_tree_ring_beta[g_idx], 0);
        enc.set_bytes(10, &tree_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d(dims.gdn_v_heads, dims.gdn_head_dim.div_ceil(4)),
            MtlSize::new(32, 4, 1),
        );

        let norm_p = MslQwen4GdnOutNormParams {
            t_count: t_count as u32,
            v_heads: dims.gdn_v_heads as u32,
            head_dim: dims.gdn_head_dim as u32,
            eps: dims.rms_norm_eps,
        };
        enc.memory_barrier_buffers();
        enc.set_pipeline(&kernels.gdn_out_norm_sigmoid);
        enc.set_buffer(0, &state.gdn_y, 0);
        enc.set_buffer(1, &state.z, 0);
        enc.set_buffer(2, &gdn.norm_w, 0);
        enc.set_buffer(3, &state.gdn_y, 0);
        enc.set_bytes(4, &norm_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count * dims.gdn_v_heads), tg_1d(256));
        enc.memory_barrier_buffers();

        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &gdn.out_proj,
            &state.gdn_y,
            0,
            &state.branch_out,
            &state.dummy,
            t_count,
            0,
        );

        let inj_p = MslQwen4GrInjectParams {
            t_count: t_count as u32,
            h_dim: dims.hidden_size as u32,
            s_streams: dims.hc_count as u32,
            top_k: 0,
        };
        enc.set_pipeline(&kernels.gr_residual_inject);
        enc.set_buffer(0, &state.r, 0);
        enc.set_buffer(1, &state.branch_out, 0);
        enc.set_buffer(2, &state.gr_inj, 0);
        enc.set_bytes(3, &inj_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d(dims.hidden_size.div_ceil(256), t_count),
            tg_1d(256),
        );
        enc.memory_barrier_buffers();
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_qsa_tree_branch(
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &Qwen4MetalKernels,
        qsa: &MetalQsaLayerWeights,
        weights: &Qwen4MetalWeights,
        state: &Qwen4MetalState,
        q_idx: usize,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
        tree_depth: [u32; 16],
        tree_mask: [u32; 16],
        t_count: usize,
        start_pos: u32,
    ) {
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &qsa.q_proj,
            &state.x,
            0,
            &state.q_gate,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &qsa.k_proj,
            &state.x,
            0,
            &state.k_in,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &qsa.v_proj,
            &state.x,
            0,
            &state.v_in,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &qsa.index_qk_proj,
            &state.x,
            0,
            &state.iqk,
            &state.dummy,
            t_count,
            0,
        );

        let kv_is_int8 = u32::from(opts.kv_cache.is_int8());
        enc.memory_barrier_buffers();
        let prep_p = MslQwen4TreeQsaPrepParams {
            tree_depth,
            t_count: t_count as u32,
            start_pos,
            n_q: dims.num_heads as u32,
            n_kv: dims.num_kv_heads as u32,
            n_idx: dims.idx_q_heads as u32,
            head_dim: dims.head_dim as u32,
            idx_head_dim: dims.idx_head_dim as u32,
            rotary_dim: dims.rotary_dim as u32,
            kv_is_int8,
            eps: dims.rms_norm_eps,
            _pad0: 0,
            _pad1: 0,
        };
        let qk_gx = dims.num_heads + 2 * dims.num_kv_heads + dims.idx_q_heads + 1;
        enc.set_pipeline(&kernels.qsa_tree_qk_norm_rope_kv_append);
        enc.set_buffer(0, &state.q_gate, 0);
        enc.set_buffer(1, &state.k_in, 0);
        enc.set_buffer(2, &state.v_in, 0);
        enc.set_buffer(3, &state.iqk, 0);
        enc.set_buffer(4, &qsa.q_norm_p1, 0);
        enc.set_buffer(5, &qsa.k_norm_p1, 0);
        enc.set_buffer(6, &qsa.idx_q_norm_p1, 0);
        enc.set_buffer(7, &weights.qsa_rope_inv_freq, 0);
        enc.set_buffer(8, &state.q_rot, 0);
        enc.set_buffer(9, &state.gate_buf, 0);
        enc.set_buffer(10, &state.qsa_kv_k[q_idx], 0);
        enc.set_buffer(11, &state.qsa_kv_v[q_idx], 0);
        enc.set_buffer(12, &state.qsa_kv_scale_k[q_idx], 0);
        enc.set_buffer(13, &state.qsa_kv_scale_v[q_idx], 0);
        enc.set_buffer(14, &state.iq_rot, 0);
        enc.set_buffer(15, &state.qsa_raw_ik[q_idx], 0);
        enc.set_bytes(16, &prep_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(qk_gx, t_count), tg_1d(256));
        enc.memory_barrier_buffers();

        let prefix_blocks = ((start_pos as usize) >> 2).max(1);
        let idx_gx = prefix_blocks.div_ceil(4);
        let idx_p = MslQwen4QsaIdxParams {
            t_count: t_count as u32,
            start_pos,
            n_idx: dims.idx_q_heads as u32,
            idx_head_dim: dims.idx_head_dim as u32,
            rotary_dim: dims.rotary_dim as u32,
            max_blocks: state.max_blocks as u32,
            budget_blocks: state.idx_budget_blocks as u32,
            eps: dims.rms_norm_eps,
        };
        enc.set_pipeline(&kernels.qsa_tree_indexer_score);
        enc.set_buffer(0, &state.qsa_pooled_k[q_idx], 0);
        enc.set_buffer(1, &state.iq_rot, 0);
        enc.set_buffer(2, &state.qsa_scores, 0);
        enc.set_bytes(3, &idx_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(idx_gx, t_count), tg_1d(128));
        enc.memory_barrier_buffers();

        let top_p = MslQwen4QsaTopkParams {
            t_count: t_count as u32,
            start_pos,
            max_blocks: state.max_blocks as u32,
            budget_blocks: state.idx_budget_blocks as u32,
        };
        enc.set_pipeline(&kernels.qsa_tree_indexer_top512);
        enc.set_buffer(0, &state.qsa_scores, 0);
        enc.set_buffer(1, &state.qsa_sel_blocks, 0);
        enc.set_buffer(2, &state.qsa_sel_counts, 0);
        enc.set_bytes(3, &top_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
        enc.memory_barrier_buffers();

        let attn_p = MslQwen4TreeQsaAttnParams {
            tree_mask,
            t_count: t_count as u32,
            start_pos,
            n_q: dims.num_heads as u32,
            n_kv: dims.num_kv_heads as u32,
            head_dim: dims.head_dim as u32,
            num_splits: QWEN4_METAL_QSA_SPLITS as u32,
            kv_is_int8,
            budget_blocks: state.idx_budget_blocks as u32,
            attn_scale: 1.0f32 / (dims.head_dim as f32).sqrt(),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_pipeline(&kernels.qsa_attention_tree_splitk);
        enc.set_buffer(0, &state.q_rot, 0);
        enc.set_buffer(1, &state.qsa_kv_k[q_idx], 0);
        enc.set_buffer(2, &state.qsa_kv_v[q_idx], 0);
        enc.set_buffer(3, &state.qsa_kv_scale_k[q_idx], 0);
        enc.set_buffer(4, &state.qsa_kv_scale_v[q_idx], 0);
        enc.set_buffer(5, &state.qsa_sel_blocks, 0);
        enc.set_buffer(6, &state.qsa_sel_counts, 0);
        enc.set_buffer(7, &state.qsa_splitk_o, 0);
        enc.set_buffer(8, &state.qsa_splitk_m, 0);
        enc.set_buffer(9, &state.qsa_splitk_l, 0);
        enc.set_bytes(10, &attn_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_3d(QWEN4_METAL_QSA_SPLITS, dims.num_heads, t_count),
            tg_1d(256),
        );
        enc.memory_barrier_buffers();

        let merge_p = MslQwen4QsaMergeParams {
            t_count: t_count as u32,
            n_q: dims.num_heads as u32,
            head_dim: dims.head_dim as u32,
            num_splits: QWEN4_METAL_QSA_SPLITS as u32,
        };
        enc.set_pipeline(&kernels.qsa_attention_merge_sigmoid);
        enc.set_buffer(0, &state.qsa_splitk_o, 0);
        enc.set_buffer(1, &state.qsa_splitk_m, 0);
        enc.set_buffer(2, &state.qsa_splitk_l, 0);
        enc.set_buffer(3, &state.gate_buf, 0);
        enc.set_buffer(4, &state.qsa_y, 0);
        enc.set_bytes(5, &merge_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(dims.num_heads, t_count), tg_1d(256));
        enc.memory_barrier_buffers();

        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &qsa.o_proj,
            &state.qsa_y,
            0,
            &state.branch_out,
            &state.dummy,
            t_count,
            0,
        );

        let inj_p = MslQwen4GrInjectParams {
            t_count: t_count as u32,
            h_dim: dims.hidden_size as u32,
            s_streams: dims.hc_count as u32,
            top_k: 0,
        };
        enc.set_pipeline(&kernels.gr_residual_inject);
        enc.set_buffer(0, &state.r, 0);
        enc.set_buffer(1, &state.branch_out, 0);
        enc.set_buffer(2, &state.gr_inj, 0);
        enc.set_bytes(3, &inj_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d(dims.hidden_size.div_ceil(256), t_count),
            tg_1d(256),
        );
        enc.memory_barrier_buffers();
    }

    fn gguf_moe_pipelines(
        unified: &MetalKernels,
        up_fmt: MetalGgufExpertFormat,
        down_fmt: MetalGgufExpertFormat,
        grouped: bool,
    ) -> (&MetalPipeline, &MetalPipeline) {
        let up = match (up_fmt, grouped) {
            (MetalGgufExpertFormat::Q4K, true) => &unified.moe_up_act_q4k_grouped,
            (MetalGgufExpertFormat::Q5K, true) => &unified.moe_up_act_q5k_grouped,
            (MetalGgufExpertFormat::Q6K, true) => &unified.moe_up_act_q6k_grouped,
            (MetalGgufExpertFormat::Q8_0, true) => &unified.moe_up_act_q8_0_grouped,
            (MetalGgufExpertFormat::Iq4Xs, true) => &unified.moe_up_act_iq4xs_grouped,
            (MetalGgufExpertFormat::Iq4Nl, true) => &unified.moe_up_act_iq4nl_grouped,
            (MetalGgufExpertFormat::Q4K, false) => &unified.moe_up_act_q4k,
            (MetalGgufExpertFormat::Q5K, false) => &unified.moe_up_act_q5k,
            (MetalGgufExpertFormat::Q6K, false) => &unified.moe_up_act_q6k,
            (MetalGgufExpertFormat::Q8_0, false) => &unified.moe_up_act_q8_0,
            (MetalGgufExpertFormat::Iq4Xs, false) => &unified.moe_up_act_iq4xs,
            (MetalGgufExpertFormat::Iq4Nl, false) => &unified.moe_up_act_iq4nl,
        };
        let down = match (down_fmt, grouped) {
            (MetalGgufExpertFormat::Q4K, true) => &unified.moe_down_combine_q4k_grouped,
            (MetalGgufExpertFormat::Q5K, true) => &unified.moe_down_combine_q5k_grouped,
            (MetalGgufExpertFormat::Q6K, true) => &unified.moe_down_combine_q6k_grouped,
            (MetalGgufExpertFormat::Q8_0, true) => &unified.moe_down_combine_q8_0_grouped,
            (MetalGgufExpertFormat::Iq4Xs, true) => &unified.moe_down_combine_iq4xs_grouped,
            (MetalGgufExpertFormat::Iq4Nl, true) => &unified.moe_down_combine_iq4nl_grouped,
            (MetalGgufExpertFormat::Q4K, false) => &unified.moe_down_combine_q4k,
            (MetalGgufExpertFormat::Q5K, false) => &unified.moe_down_combine_q5k,
            (MetalGgufExpertFormat::Q6K, false) => &unified.moe_down_combine_q6k,
            (MetalGgufExpertFormat::Q8_0, false) => &unified.moe_down_combine_q8_0,
            (MetalGgufExpertFormat::Iq4Xs, false) => &unified.moe_down_combine_iq4xs,
            (MetalGgufExpertFormat::Iq4Nl, false) => &unified.moe_down_combine_iq4nl,
        };
        (up, down)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_moe_branch(
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &Qwen4MetalKernels,
        moe: &MetalQwen4MoeWeights,
        state: &Qwen4MetalState,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
        t_count: usize,
    ) {
        Self::encode_moe_branch_r(enc, kernels, moe, &state.r, state, dims, opts, t_count);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_moe_branch_r(
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &Qwen4MetalKernels,
        moe: &MetalQwen4MoeWeights,
        r_buf: &MetalBuffer,
        state: &Qwen4MetalState,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
        t_count: usize,
    ) {
        let t_u = t_count as u32;
        let h_u = dims.hidden_size as u32;
        let ne_u = dims.num_experts as u32;
        let tk_u = dims.top_k as u32;
        let inter_u = dims.moe_inter as u32;

        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &moe.router_gate,
            &state.x,
            0,
            &state.dummy,
            &state.router_logits,
            t_count,
            1,
        );
        enc.memory_barrier_buffers();

        let route_p = MslMoeRouteParams {
            t_count: t_u,
            num_experts: ne_u,
            top_k: tk_u,
            h_dim: h_u,
            norm_topk_prob: u32::from(opts.norm_topk_prob),
            has_shared_gate: 1,
        };
        enc.set_pipeline(&kernels.unified.moe_route_and_shared_gate);
        enc.set_buffer(0, &state.router_logits, 0);
        enc.set_buffer(1, &state.x, 0);
        enc.set_buffer(2, &moe.shared_gate_w, 0);
        enc.set_buffer(3, &state.topk_ids, 0);
        enc.set_buffer(4, &state.topk_weights, 0);
        enc.set_buffer(5, &state.shared_scale, 0);
        enc.set_bytes(6, &route_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
        enc.memory_barrier_buffers();

        encode_gated_pair(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &moe.shared_gate_up,
            &state.x,
            &state.shared_h,
            t_count,
            2,
        );
        enc.memory_barrier_buffers();
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            state.exl3_refs(),
            &moe.shared_down,
            &state.shared_h,
            0,
            &state.shared_y,
            &state.dummy,
            t_count,
            0,
        );

        let ffn_p = MslMoeFfnParams {
            t_count: t_u,
            top_k: tk_u,
            h_dim: h_u,
            inter_dim: inter_u,
            act_kind: 0,
            _pad0: 0,
        };
        let tk_total = t_count * dims.top_k;
        let up_grid = MtlSize::grid_2d(dims.moe_inter.div_ceil(8), tk_total);
        let dn_grid = MtlSize::grid_2d(dims.hidden_size.div_ceil(8), tk_total);

        match &moe.experts {
            MetalExperts::Bf16 { gate_up_w, down_w } => {
                enc.set_pipeline(&kernels.unified.moe_up_act_bf16);
                enc.set_buffer(0, &state.x, 0);
                enc.set_buffer(1, &state.topk_ids, 0);
                enc.set_buffer(2, gate_up_w, 0);
                enc.set_buffer(3, &state.moe_h, 0);
                enc.set_bytes(4, &ffn_p);
                enc.dispatch_threadgroups(up_grid, tg_1d(256));
                enc.memory_barrier_buffers();

                enc.set_pipeline(&kernels.unified.moe_down_combine_bf16);
                enc.set_buffer(0, &state.moe_h, 0);
                enc.set_buffer(1, &state.topk_ids, 0);
                enc.set_buffer(2, &state.topk_weights, 0);
                enc.set_buffer(3, down_w, 0);
                enc.set_buffer(4, &state.y_accum, 0);
                enc.set_bytes(5, &ffn_p);
                enc.dispatch_threadgroups(dn_grid, tg_1d(256));
            }
            MetalExperts::Fp8 {
                gate_up_w,
                gate_up_scales,
                down_w,
                down_scales,
            } => {
                enc.set_pipeline(&kernels.unified.moe_up_act_fp8);
                enc.set_buffer(0, &state.x, 0);
                enc.set_buffer(1, &state.topk_ids, 0);
                enc.set_buffer(2, gate_up_w, 0);
                enc.set_buffer(3, gate_up_scales, 0);
                enc.set_buffer(4, &state.moe_h, 0);
                enc.set_bytes(5, &ffn_p);
                enc.dispatch_threadgroups(up_grid, tg_1d(256));
                enc.memory_barrier_buffers();

                enc.set_pipeline(&kernels.unified.moe_down_combine_fp8);
                enc.set_buffer(0, &state.moe_h, 0);
                enc.set_buffer(1, &state.topk_ids, 0);
                enc.set_buffer(2, &state.topk_weights, 0);
                enc.set_buffer(3, down_w, 0);
                enc.set_buffer(4, down_scales, 0);
                enc.set_buffer(5, &state.y_accum, 0);
                enc.set_bytes(6, &ffn_p);
                enc.dispatch_threadgroups(dn_grid, tg_1d(256));
            }
            MetalExperts::Nvfp4 {
                gate_up_packed,
                gate_up_scales,
                gate_scale2,
                up_scale2,
                down_packed,
                down_scales,
                down_scale2,
            } => {
                if t_count > 1 && dims.num_experts <= 512 {
                    let max_buckets = tk_total.min(dims.num_experts).max(1);
                    let grp_p = MslGgufGroupedMoeParams {
                        num_active_experts: max_buckets as u32,
                        t_count: t_u,
                        top_k: tk_u,
                        h_dim: h_u,
                        inter_dim: inter_u,
                        act_kind: 0,
                    };
                    enc.set_pipeline(&kernels.unified.moe_group_active_experts);
                    enc.set_buffer(0, &state.topk_ids, 0);
                    enc.set_buffer(1, &state.moe_grp_expert_ids, 0);
                    enc.set_buffer(2, &state.moe_grp_pair_offsets, 0);
                    enc.set_buffer(3, &state.moe_grp_pair_slots, 0);
                    enc.set_bytes(4, &route_p);
                    enc.dispatch_threadgroups(MtlSize::grid_1d(1), tg_1d(256));
                    enc.memory_barrier_buffers();

                    enc.set_pipeline(&kernels.moe_up_act_nvfp4_grouped);
                    enc.set_buffer(0, &state.x, 0);
                    enc.set_buffer(1, &state.moe_grp_expert_ids, 0);
                    enc.set_buffer(2, &state.moe_grp_pair_offsets, 0);
                    enc.set_buffer(3, &state.moe_grp_pair_slots, 0);
                    enc.set_buffer(4, gate_up_packed, 0);
                    enc.set_buffer(5, gate_up_scales, 0);
                    enc.set_buffer(6, gate_scale2, 0);
                    enc.set_buffer(7, up_scale2, 0);
                    enc.set_buffer(8, &state.moe_h, 0);
                    enc.set_bytes(9, &grp_p);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d(dims.moe_inter.div_ceil(8), max_buckets),
                        tg_1d(256),
                    );
                    enc.memory_barrier_buffers();

                    enc.set_pipeline(&kernels.moe_down_combine_nvfp4_grouped);
                    enc.set_buffer(0, &state.moe_h, 0);
                    enc.set_buffer(1, &state.moe_grp_expert_ids, 0);
                    enc.set_buffer(2, &state.moe_grp_pair_offsets, 0);
                    enc.set_buffer(3, &state.moe_grp_pair_slots, 0);
                    enc.set_buffer(4, &state.topk_weights, 0);
                    enc.set_buffer(5, down_packed, 0);
                    enc.set_buffer(6, down_scales, 0);
                    enc.set_buffer(7, down_scale2, 0);
                    enc.set_buffer(8, &state.y_accum, 0);
                    enc.set_bytes(9, &grp_p);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d(dims.hidden_size.div_ceil(16), max_buckets),
                        tg_1d(256),
                    );
                } else {
                    let up_nr16_grid = MtlSize::grid_2d(dims.moe_inter.div_ceil(16), tk_total);
                    let dn_nr16_grid = MtlSize::grid_2d(dims.hidden_size.div_ceil(16), tk_total);
                    enc.set_pipeline(&kernels.unified.moe_up_act_nvfp4_nr16);
                    enc.set_buffer(0, &state.x, 0);
                    enc.set_buffer(1, &state.topk_ids, 0);
                    enc.set_buffer(2, gate_up_packed, 0);
                    enc.set_buffer(3, gate_up_scales, 0);
                    enc.set_buffer(4, gate_scale2, 0);
                    enc.set_buffer(5, up_scale2, 0);
                    enc.set_buffer(6, &state.moe_h, 0);
                    enc.set_bytes(7, &ffn_p);
                    enc.dispatch_threadgroups(up_nr16_grid, tg_1d(256));
                    enc.memory_barrier_buffers();

                    enc.set_pipeline(&kernels.unified.moe_down_combine_nvfp4_nr16);
                    enc.set_buffer(0, &state.moe_h, 0);
                    enc.set_buffer(1, &state.topk_ids, 0);
                    enc.set_buffer(2, &state.topk_weights, 0);
                    enc.set_buffer(3, down_packed, 0);
                    enc.set_buffer(4, down_scales, 0);
                    enc.set_buffer(5, down_scale2, 0);
                    enc.set_buffer(6, &state.y_accum, 0);
                    enc.set_bytes(7, &ffn_p);
                    enc.dispatch_threadgroups(dn_nr16_grid, tg_1d(256));
                }
            }
            MetalExperts::Exl3 {
                gate_trellis,
                gate_suh,
                gate_svh,
                up_trellis,
                up_suh,
                up_svh,
                down_trellis,
                down_suh,
                down_svh,
                gate_k_bits,
                gate_cb_id,
                up_k_bits,
                up_cb_id,
                down_k_bits,
                down_cb_id,
            } => {
                encode_exl3_moe_experts(
                    enc,
                    &kernels.unified,
                    &state.x,
                    &state.topk_ids,
                    &state.topk_weights,
                    &state.exl3_moe_x_rot,
                    &state.exl3_moe_raw,
                    &state.y_accum,
                    gate_trellis,
                    gate_suh,
                    gate_svh,
                    up_trellis,
                    up_suh,
                    up_svh,
                    down_trellis,
                    down_suh,
                    down_svh,
                    *gate_k_bits,
                    *gate_cb_id,
                    *up_k_bits,
                    *up_cb_id,
                    *down_k_bits,
                    *down_cb_id,
                    t_count,
                    tk_u,
                    h_u,
                    inter_u,
                    0,
                );
            }
            MetalExperts::Gguf {
                gate_up_w,
                gate_up_fmt,
                down_w,
                down_fmt,
            } => {
                let use_grouped = t_count > 1 && dims.num_experts <= 512;
                let (up_pso, dn_pso) = Self::gguf_moe_pipelines(
                    &kernels.unified,
                    *gate_up_fmt,
                    *down_fmt,
                    use_grouped,
                );
                if use_grouped {
                    let max_buckets = tk_total.min(dims.num_experts).max(1);
                    let grp_p = MslGgufGroupedMoeParams {
                        num_active_experts: max_buckets as u32,
                        t_count: t_u,
                        top_k: tk_u,
                        h_dim: h_u,
                        inter_dim: inter_u,
                        act_kind: 0,
                    };
                    enc.set_pipeline(&kernels.unified.moe_group_active_experts);
                    enc.set_buffer(0, &state.topk_ids, 0);
                    enc.set_buffer(1, &state.moe_grp_expert_ids, 0);
                    enc.set_buffer(2, &state.moe_grp_pair_offsets, 0);
                    enc.set_buffer(3, &state.moe_grp_pair_slots, 0);
                    enc.set_bytes(4, &route_p);
                    enc.dispatch_threadgroups(MtlSize::grid_1d(1), tg_1d(256));
                    enc.memory_barrier_buffers();

                    enc.set_pipeline(up_pso);
                    enc.set_buffer(0, &state.x, 0);
                    enc.set_buffer(1, &state.moe_grp_expert_ids, 0);
                    enc.set_buffer(2, &state.moe_grp_pair_offsets, 0);
                    enc.set_buffer(3, &state.moe_grp_pair_slots, 0);
                    enc.set_buffer(4, gate_up_w, 0);
                    enc.set_buffer(5, &state.moe_h, 0);
                    enc.set_bytes(6, &grp_p);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d(dims.moe_inter.div_ceil(8), max_buckets),
                        tg_1d(256),
                    );
                    enc.memory_barrier_buffers();

                    enc.set_pipeline(dn_pso);
                    enc.set_buffer(0, &state.moe_h, 0);
                    enc.set_buffer(1, &state.moe_grp_expert_ids, 0);
                    enc.set_buffer(2, &state.moe_grp_pair_offsets, 0);
                    enc.set_buffer(3, &state.moe_grp_pair_slots, 0);
                    enc.set_buffer(4, &state.topk_weights, 0);
                    enc.set_buffer(5, down_w, 0);
                    enc.set_buffer(6, &state.y_accum, 0);
                    enc.set_bytes(7, &grp_p);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d(dims.hidden_size.div_ceil(16), max_buckets),
                        tg_1d(256),
                    );
                } else {
                    enc.set_pipeline(up_pso);
                    enc.set_buffer(0, &state.x, 0);
                    enc.set_buffer(1, &state.topk_ids, 0);
                    enc.set_buffer(2, gate_up_w, 0);
                    enc.set_buffer(3, &state.moe_h, 0);
                    enc.set_bytes(4, &ffn_p);
                    enc.dispatch_threadgroups(up_grid, tg_1d(256));
                    enc.memory_barrier_buffers();

                    enc.set_pipeline(dn_pso);
                    enc.set_buffer(0, &state.moe_h, 0);
                    enc.set_buffer(1, &state.topk_ids, 0);
                    enc.set_buffer(2, &state.topk_weights, 0);
                    enc.set_buffer(3, down_w, 0);
                    enc.set_buffer(4, &state.y_accum, 0);
                    enc.set_bytes(5, &ffn_p);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d(dims.hidden_size.div_ceil(16), tk_total),
                        tg_1d(256),
                    );
                }
            }
        }

        let fin_p = MslQwen4GrInjectParams {
            t_count: t_u,
            h_dim: h_u,
            s_streams: dims.hc_count as u32,
            top_k: tk_u,
        };
        enc.memory_barrier_buffers();
        enc.set_pipeline(&kernels.moe_shared_gr_finalize);
        enc.set_buffer(0, r_buf, 0);
        enc.set_buffer(1, &state.y_accum, 0);
        enc.set_buffer(2, &state.shared_y, 0);
        enc.set_buffer(3, &state.shared_scale, 0);
        enc.set_buffer(4, &state.gr_inj, 0);
        enc.set_bytes(5, &fin_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d(dims.hidden_size.div_ceil(256), t_count),
            tg_1d(256),
        );
        enc.memory_barrier_buffers();
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_hidden_forward_chunk_ops(
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &Qwen4MetalKernels,
        weights: &Qwen4MetalWeights,
        state: &Qwen4MetalState,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
        t_count: usize,
        start_pos: u32,
        ple_scale: f32,
        tap_targets: &[usize],
    ) {
        let emb_p = MslQwen4EmbedParams {
            t_count: t_count as u32,
            h_dim: dims.hidden_size as u32,
            s_streams: dims.hc_count as u32,
            vocab_size: dims.vocab_size as u32,
        };
        let emb_grid = MtlSize::grid_2d(dims.hidden_size.div_ceil(256), t_count);
        let n_taps = tap_targets.len().min(QWEN4_MAX_DFLASH_TAPS);
        let tap_grid = MtlSize::grid_2d(dims.hidden_size.div_ceil(256), t_count);

        enc.set_pipeline(&kernels.embed_gather_4stream);
        enc.set_buffer(0, &state.tok_dev, 0);
        enc.set_buffer(1, &weights.embed_tokens, 0);
        enc.set_buffer(2, &state.r, 0);
        enc.set_bytes(3, &emb_p);
        enc.dispatch_threadgroups(emb_grid, tg_1d(256));
        enc.memory_barrier_buffers();

        for l in 0..dims.num_layers {
            let lw = &weights.layers[l];
            if !opts.ple_post_mlp
                && let Some(ref ple) = lw.ple
            {
                Self::encode_ple_block(
                    enc,
                    kernels,
                    ple,
                    state,
                    ple_scale,
                    t_count,
                    dims,
                    true,
                );
            }

            Self::encode_gr_mix(
                enc,
                kernels,
                &lw.attn_hc,
                state,
                dims,
                t_count,
                true,
                &state.x,
            );

            if n_taps > 0
                && let Some(tap_idx) = tap_targets[..n_taps].iter().position(|&id| id == l)
            {
                let tap_p = MslQwen4TapScatterParams {
                    t_count: t_count as u32,
                    h_dim: dims.hidden_size as u32,
                    n_taps: n_taps as u32,
                    tap_idx: tap_idx as u32,
                };
                enc.set_pipeline(&kernels.tap_scatter_bf16);
                enc.set_buffer(0, &state.x, 0);
                enc.set_buffer(1, &state.dflash_taps_dev, 0);
                enc.set_bytes(2, &tap_p);
                enc.dispatch_threadgroups(tap_grid, tg_1d(256));
            }

            match &lw.attn {
                MetalAttnBranchWeights::Gdn(gdn) => {
                    let g_idx = dims.gdn_index_of_layer[l].expect("gdn index");
                    Self::encode_gdn_branch(
                        enc,
                        kernels,
                        gdn,
                        state,
                        g_idx,
                        dims,
                        t_count,
                        true,
                        weights.gdn_tiled_heads,
                    );
                }
                MetalAttnBranchWeights::Qsa(qsa) => {
                    let q_idx = dims.qsa_index_of_layer[l].expect("qsa index");
                    Self::encode_qsa_branch(
                        enc,
                        kernels,
                        qsa,
                        weights,
                        state,
                        q_idx,
                        dims,
                        opts,
                        t_count,
                        start_pos,
                    );
                }
            }

            Self::encode_gr_mix(
                enc,
                kernels,
                &lw.mlp_hc,
                state,
                dims,
                t_count,
                true,
                &state.x,
            );

            Self::encode_moe_branch(enc, kernels, &lw.moe, state, dims, opts, t_count);

            if opts.ple_post_mlp
                && let Some(ref ple) = lw.ple
            {
                Self::encode_ple_block(
                    enc,
                    kernels,
                    ple,
                    state,
                    ple_scale,
                    t_count,
                    dims,
                    true,
                );
            }
        }

        Self::encode_gr_mix(
            enc,
            kernels,
            &weights.final_mixer,
            state,
            dims,
            t_count,
            false,
            &state.final_h,
        );
    }

    fn run_hidden_forward_chunk(
        &mut self,
        tokens: &[u32],
        mut prof: Option<&mut Qwen4Profile>,
    ) -> Result<usize, RuntimeError> {
        let _qos = MetalEncodeQosGuard::enter_user_interactive();
        let t_count = tokens.len();
        if t_count == 0 || t_count > QWEN4_METAL_T_CHUNK {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid Qwen4 Metal chunk len {t_count}"
            )));
        }
        if self.seq_pos + t_count > self.opts.max_seq_len {
            return Err(RuntimeError::StateError(format!(
                "sequence length {} exceeds max_seq_len {}",
                self.seq_pos + t_count,
                self.opts.max_seq_len
            )));
        }

        let start_pos = self.seq_pos as u32;
        let ple_scale = self.gather_ple_for_tokens(tokens, true)?;
        self.state.tok_dev.write_pod(0, tokens)?;

        let tap_targets: Vec<usize> = self
            .dflash
            .as_ref()
            .map(|d| d.target_layer_ids().to_vec())
            .unwrap_or_default();
        let n_taps = tap_targets.len();
        let emb_p = MslQwen4EmbedParams {
            t_count: t_count as u32,
            h_dim: self.dims.hidden_size as u32,
            s_streams: self.dims.hc_count as u32,
            vocab_size: self.dims.vocab_size as u32,
        };
        let emb_grid = MtlSize::grid_2d(self.dims.hidden_size.div_ceil(256), t_count);

        if let Some(ref mut p) = prof {
            let mut taps_bf16 = if n_taps > 0 {
                vec![0u16; t_count * n_taps * self.dims.hidden_size]
            } else {
                Vec::new()
            };
            let t0 = Instant::now();
            let mut cmd = self.ctx.command_buffer_unretained()?;
            {
                let mut enc = cmd.compute_encoder()?;
                enc.set_pipeline(&self.kernels.embed_gather_4stream);
                enc.set_buffer(0, &self.state.tok_dev, 0);
                enc.set_buffer(1, &self.weights.embed_tokens, 0);
                enc.set_buffer(2, &self.state.r, 0);
                enc.set_bytes(3, &emb_p);
                enc.dispatch_threadgroups(emb_grid, tg_1d(256));
                enc.end();
            }
            cmd.commit_and_wait()?;
            p.embed_ple_ms += t0.elapsed().as_secs_f64() * 1000.0;

            for l in 0..self.dims.num_layers {
                let lw = &self.weights.layers[l];
                if !self.opts.ple_post_mlp
                    && let Some(ref ple) = lw.ple
                {
                    let t_s = Instant::now();
                    let mut cmd = self.ctx.command_buffer_unretained()?;
                    {
                        let mut enc = cmd.compute_encoder()?;
                        Self::encode_ple_block(
                            &mut enc,
                            &self.kernels,
                            ple,
                            &self.state,
                            ple_scale,
                            t_count,
                            &self.dims,
                            true,
                        );
                        enc.end();
                    }
                    cmd.commit_and_wait()?;
                    p.embed_ple_ms += t_s.elapsed().as_secs_f64() * 1000.0;
                }

                let t_gr = Instant::now();
                let mut cmd = self.ctx.command_buffer_unretained()?;
                {
                    let mut enc = cmd.compute_encoder()?;
                    Self::encode_gr_mix(
                        &mut enc,
                        &self.kernels,
                        &lw.attn_hc,
                        &self.state,
                        &self.dims,
                        t_count,
                        true,
                        &self.state.x,
                    );
                    enc.end();
                }
                cmd.commit_and_wait()?;
                p.gr_mix_ms += t_gr.elapsed().as_secs_f64() * 1000.0;
                if let Some(tap_idx) = tap_targets.iter().position(|&id| id == l) {
                    let h = self.dims.hidden_size;
                    let mut tap_chunk = vec![0u16; t_count * h];
                    self.state.x.read_pod(0, &mut tap_chunk)?;
                    for t_i in 0..t_count {
                        let dst_off = (t_i * n_taps + tap_idx) * h;
                        taps_bf16[dst_off..dst_off + h]
                            .copy_from_slice(&tap_chunk[t_i * h..(t_i + 1) * h]);
                    }
                }

                let t_br = Instant::now();
                let mut cmd = self.ctx.command_buffer_unretained()?;
                {
                    let mut enc = cmd.compute_encoder()?;
                    match &lw.attn {
                        MetalAttnBranchWeights::Gdn(gdn) => {
                            let g_idx = self.dims.gdn_index_of_layer[l].expect("gdn index");
                            Self::encode_gdn_branch(
                                &mut enc,
                                &self.kernels,
                                gdn,
                                &self.state,
                                g_idx,
                                &self.dims,
                                t_count,
                                true,
                                self.weights.gdn_tiled_heads,
                            );
                        }
                        MetalAttnBranchWeights::Qsa(qsa) => {
                            let q_idx = self.dims.qsa_index_of_layer[l].expect("qsa index");
                            Self::encode_qsa_branch(
                                &mut enc,
                                &self.kernels,
                                qsa,
                                &self.weights,
                                &self.state,
                                q_idx,
                                &self.dims,
                                &self.opts,
                                t_count,
                                start_pos,
                            );
                        }
                    }
                    enc.end();
                }
                cmd.commit_and_wait()?;
                if self.dims.is_qsa[l] {
                    p.qsa_ms += t_br.elapsed().as_secs_f64() * 1000.0;
                } else {
                    p.gdn_ms += t_br.elapsed().as_secs_f64() * 1000.0;
                }

                let t_gr2 = Instant::now();
                let mut cmd = self.ctx.command_buffer_unretained()?;
                {
                    let mut enc = cmd.compute_encoder()?;
                    Self::encode_gr_mix(
                        &mut enc,
                        &self.kernels,
                        &lw.mlp_hc,
                        &self.state,
                        &self.dims,
                        t_count,
                        true,
                        &self.state.x,
                    );
                    enc.end();
                }
                cmd.commit_and_wait()?;
                p.gr_mix_ms += t_gr2.elapsed().as_secs_f64() * 1000.0;

                let t_moe = Instant::now();
                let mut cmd = self.ctx.command_buffer_unretained()?;
                {
                    let mut enc = cmd.compute_encoder()?;
                    Self::encode_moe_branch(
                        &mut enc,
                        &self.kernels,
                        &lw.moe,
                        &self.state,
                        &self.dims,
                        &self.opts,
                        t_count,
                    );
                    enc.end();
                }
                cmd.commit_and_wait()?;
                p.moe_ms += t_moe.elapsed().as_secs_f64() * 1000.0;

                if self.opts.ple_post_mlp
                    && let Some(ref ple) = lw.ple
                {
                    let t_s = Instant::now();
                    let mut cmd = self.ctx.command_buffer_unretained()?;
                    {
                        let mut enc = cmd.compute_encoder()?;
                        Self::encode_ple_block(
                            &mut enc,
                            &self.kernels,
                            ple,
                            &self.state,
                            ple_scale,
                            t_count,
                            &self.dims,
                            true,
                        );
                        enc.end();
                    }
                    cmd.commit_and_wait()?;
                    p.embed_ple_ms += t_s.elapsed().as_secs_f64() * 1000.0;
                }
            }

            let t_fin = Instant::now();
            let mut cmd = self.ctx.command_buffer_unretained()?;
            {
                let mut enc = cmd.compute_encoder()?;
                Self::encode_gr_mix(
                    &mut enc,
                    &self.kernels,
                    &self.weights.final_mixer,
                    &self.state,
                    &self.dims,
                    t_count,
                    false,
                    &self.state.final_h,
                );
                enc.end();
            }
            cmd.commit_and_wait()?;
            p.gr_mix_ms += t_fin.elapsed().as_secs_f64() * 1000.0;

            if n_taps > 0
                && let Some(ref mut df) = self.dflash
            {
                df.ingest_context_taps(&self.ctx, &self.kernels.unified, &taps_bf16, t_count)?;
            }
        } else {
            let mut cmd = self.ctx.command_buffer_unretained()?;
            {
                let mut enc = cmd.compute_encoder()?;
                Self::encode_hidden_forward_chunk_ops(
                    &mut enc,
                    &self.kernels,
                    &self.weights,
                    &self.state,
                    &self.dims,
                    &self.opts,
                    t_count,
                    start_pos,
                    ple_scale,
                    &tap_targets,
                );
                enc.end();
            }
            cmd.commit_and_wait()?;

            if n_taps > 0 {
                let taps_len = t_count * n_taps * self.dims.hidden_size;
                self.state
                    .dflash_taps_dev
                    .read_pod(0, &mut self.state.dflash_taps_host[..taps_len])?;
                if let Some(ref mut df) = self.dflash {
                    df.ingest_context_taps(
                        &self.ctx,
                        &self.kernels.unified,
                        &self.state.dflash_taps_host[..taps_len],
                        t_count,
                    )?;
                }
            }
        }

        self.seq_pos += t_count;
        self.last_row = t_count.saturating_sub(1);
        Ok(self.last_row)
    }

    fn run_t1_decode_topk(&mut self, token: u32) -> Result<u32, RuntimeError> {
        let _qos = MetalEncodeQosGuard::enter_user_interactive();
        if self.seq_pos + 1 > self.opts.max_seq_len {
            return Err(RuntimeError::StateError(format!(
                "sequence length {} exceeds max_seq_len {}",
                self.seq_pos + 1,
                self.opts.max_seq_len
            )));
        }

        let start_pos = self.seq_pos as u32;
        let ple_scale = self.gather_ple_for_tokens(&[token], true)?;
        self.state.tok_dev.write_pod(0, &[token])?;

        let mut tap_buf = [0usize; QWEN4_MAX_DFLASH_TAPS];
        let n_taps = if let Some(ref df) = self.dflash {
            let ids = df.target_layer_ids();
            let n = ids.len().min(QWEN4_MAX_DFLASH_TAPS);
            tap_buf[..n].copy_from_slice(&ids[..n]);
            n
        } else {
            0
        };

        let hidden = self.dims.hidden_size;
        let vocab = self.dims.vocab_size;
        let n_parts = vocab.div_ceil(8).clamp(1, METAL_TOPK_PARTS_CAP);
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);

        let mut cmd = self.ctx.command_buffer_unretained()?;
        {
            let mut enc = cmd.compute_encoder()?;
            Self::encode_hidden_forward_chunk_ops(
                &mut enc,
                &self.kernels,
                &self.weights,
                &self.state,
                &self.dims,
                &self.opts,
                1,
                start_pos,
                ple_scale,
                &tap_buf[..n_taps],
            );
            encode_lm_head_topk(
                &mut enc,
                &self.kernels.unified,
                &self.weights.lm_head,
                &self.state.final_h,
                0,
                &self.state.lm_topk_part_scores,
                &self.state.lm_topk_part_ids,
                &self.state.lm_topk_out_scores,
                &self.state.lm_topk_out_ids,
                1,
                vocab,
                hidden,
                n_parts,
                1,
                softcap,
            )?;
            enc.end();
        }
        cmd.commit_and_wait()?;

        if n_taps > 0 {
            let taps_len = n_taps * hidden;
            self.state
                .dflash_taps_dev
                .read_pod(0, &mut self.state.dflash_taps_host[..taps_len])?;
            if let Some(ref mut df) = self.dflash {
                df.ingest_context_taps(
                    &self.ctx,
                    &self.kernels.unified,
                    &self.state.dflash_taps_host[..taps_len],
                    1,
                )?;
            }
        }

        let mut top_id = [0u32; 1];
        self.state.lm_topk_out_ids.read_pod(0, &mut top_id)?;
        self.seq_pos += 1;
        self.last_row = 0;
        Ok(top_id[0])
    }

    pub fn supports_gpu_tree_verify(&self) -> bool {
        self.dims.gdn_head_dim <= 128 && self.dims.gdn_head_dim.is_multiple_of(4)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_hidden_tree_verify_ops(
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &Qwen4MetalKernels,
        weights: &Qwen4MetalWeights,
        state: &Qwen4MetalState,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
        plan: &SpecTreePlan,
        start_pos: u32,
        ple_scale: f32,
        tap_targets: &[usize],
    ) {
        let t_count = plan.node_count;
        let mut parent_i32 = [-1i32; 16];
        let mut tree_depth = [0u32; 16];
        let mut tree_mask = [0u32; 16];
        for i in 0..t_count {
            parent_i32[i] = plan.parent_idx[i] as i32;
            tree_depth[i] = plan.depth[i] as u32;
            tree_mask[i] = plan.tree_mask[i] as u32;
        }
        let emb_p = MslQwen4EmbedParams {
            t_count: t_count as u32,
            h_dim: dims.hidden_size as u32,
            s_streams: dims.hc_count as u32,
            vocab_size: dims.vocab_size as u32,
        };
        let emb_grid = MtlSize::grid_2d(dims.hidden_size.div_ceil(256), t_count);
        let n_taps = tap_targets.len().min(QWEN4_MAX_DFLASH_TAPS);
        let tap_grid = MtlSize::grid_2d(dims.hidden_size.div_ceil(256), t_count);

        enc.set_pipeline(&kernels.embed_gather_4stream);
        enc.set_buffer(0, &state.tok_dev, 0);
        enc.set_buffer(1, &weights.embed_tokens, 0);
        enc.set_buffer(2, &state.r, 0);
        enc.set_bytes(3, &emb_p);
        enc.dispatch_threadgroups(emb_grid, tg_1d(256));
        enc.memory_barrier_buffers();

        for l in 0..dims.num_layers {
            let lw = &weights.layers[l];
            if !opts.ple_post_mlp
                && let Some(ref ple) = lw.ple
            {
                Self::encode_ple_tree_block(
                    enc,
                    kernels,
                    ple,
                    state,
                    ple_scale,
                    parent_i32,
                    t_count,
                    dims,
                );
            }

            Self::encode_gr_mix(
                enc,
                kernels,
                &lw.attn_hc,
                state,
                dims,
                t_count,
                true,
                &state.x,
            );

            if n_taps > 0
                && let Some(tap_idx) = tap_targets[..n_taps].iter().position(|&id| id == l)
            {
                let tap_p = MslQwen4TapScatterParams {
                    t_count: t_count as u32,
                    h_dim: dims.hidden_size as u32,
                    n_taps: n_taps as u32,
                    tap_idx: tap_idx as u32,
                };
                enc.set_pipeline(&kernels.tap_scatter_bf16);
                enc.set_buffer(0, &state.x, 0);
                enc.set_buffer(1, &state.dflash_taps_dev, 0);
                enc.set_bytes(2, &tap_p);
                enc.dispatch_threadgroups(tap_grid, tg_1d(256));
            }

            match &lw.attn {
                MetalAttnBranchWeights::Gdn(gdn) => {
                    let g_idx = dims.gdn_index_of_layer[l].expect("gdn index");
                    Self::encode_gdn_tree_branch(
                        enc,
                        kernels,
                        gdn,
                        state,
                        g_idx,
                        dims,
                        parent_i32,
                        t_count,
                        weights.gdn_tiled_heads,
                    );
                }
                MetalAttnBranchWeights::Qsa(qsa) => {
                    let q_idx = dims.qsa_index_of_layer[l].expect("qsa index");
                    Self::encode_qsa_tree_branch(
                        enc,
                        kernels,
                        qsa,
                        weights,
                        state,
                        q_idx,
                        dims,
                        opts,
                        tree_depth,
                        tree_mask,
                        t_count,
                        start_pos,
                    );
                }
            }

            Self::encode_gr_mix(
                enc,
                kernels,
                &lw.mlp_hc,
                state,
                dims,
                t_count,
                true,
                &state.x,
            );

            Self::encode_moe_branch(enc, kernels, &lw.moe, state, dims, opts, t_count);

            if opts.ple_post_mlp
                && let Some(ref ple) = lw.ple
            {
                Self::encode_ple_tree_block(
                    enc,
                    kernels,
                    ple,
                    state,
                    ple_scale,
                    parent_i32,
                    t_count,
                    dims,
                );
            }
        }

        Self::encode_gr_mix(
            enc,
            kernels,
            &weights.final_mixer,
            state,
            dims,
            t_count,
            false,
            &state.final_h,
        );
    }

    fn run_tree_verify_internal(
        &mut self,
        plan: &SpecTreePlan,
        full_logits: bool,
    ) -> Result<Qwen4TreeVerifyOutput, RuntimeError> {
        let _qos = MetalEncodeQosGuard::enter_user_interactive();
        let t_count = plan.node_count;
        if t_count == 0 || t_count > QWEN4_METAL_T_CHUNK {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid Qwen4 Metal tree len {t_count}"
            )));
        }
        if !self.supports_gpu_tree_verify() {
            return Err(RuntimeError::StateError(format!(
                "GPU tree verify requires gdn_head_dim <= 128 and % 4 == 0, got {}",
                self.dims.gdn_head_dim
            )));
        }
        if self.seq_pos + t_count > self.opts.max_seq_len {
            return Err(RuntimeError::StateError(format!(
                "sequence length {} exceeds max_seq_len {}",
                self.seq_pos + t_count,
                self.opts.max_seq_len
            )));
        }

        let mut tokens = [0u32; QWEN4_METAL_T_CHUNK];
        for (dst, node) in tokens.iter_mut().zip(plan.nodes.iter()).take(t_count) {
            *dst = node.token_id;
        }
        let start_pos = self.seq_pos as u32;
        let (ple_scale, hist_after) =
            self.gather_ple_for_tree(&tokens[..t_count], &plan.parent_idx[..t_count])?;
        self.state.tok_dev.write_pod(0, &tokens[..t_count])?;

        let mut tap_buf = [0usize; QWEN4_MAX_DFLASH_TAPS];
        let n_taps = if let Some(ref df) = self.dflash {
            let ids = df.target_layer_ids();
            let n = ids.len().min(QWEN4_MAX_DFLASH_TAPS);
            tap_buf[..n].copy_from_slice(&ids[..n]);
            n
        } else {
            0
        };

        let hidden = self.dims.hidden_size;
        let vocab = self.dims.vocab_size;
        let n_parts = vocab.div_ceil(8).clamp(1, METAL_TOPK_PARTS_CAP);
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);

        let mut cmd = self.ctx.command_buffer_unretained()?;
        {
            let mut enc = cmd.compute_encoder()?;
            Self::encode_hidden_tree_verify_ops(
                &mut enc,
                &self.kernels,
                &self.weights,
                &self.state,
                &self.dims,
                &self.opts,
                plan,
                start_pos,
                ple_scale,
                &tap_buf[..n_taps],
            );
            if full_logits {
                encode_lm_head_logits(
                    &mut enc,
                    &self.kernels.unified,
                    &self.state.dummy,
                    &self.state.exl3_x_rot,
                    &self.weights.lm_head,
                    &self.state.final_h,
                    0,
                    &self.state.lm_logits_dev,
                    t_count,
                    vocab,
                    hidden,
                    softcap,
                );
            } else {
                encode_lm_head_topk(
                    &mut enc,
                    &self.kernels.unified,
                    &self.weights.lm_head,
                    &self.state.final_h,
                    0,
                    &self.state.lm_topk_part_scores,
                    &self.state.lm_topk_part_ids,
                    &self.state.lm_topk_out_scores,
                    &self.state.lm_topk_out_ids,
                    t_count,
                    vocab,
                    hidden,
                    n_parts,
                    1,
                    softcap,
                )?;
            }
            enc.end();
        }
        cmd.commit_and_wait()?;

        if n_taps > 0 {
            let taps_len = t_count * n_taps * hidden;
            self.state
                .dflash_taps_dev
                .read_pod(0, &mut self.state.dflash_taps_host[..taps_len])?;
        }

        if full_logits {
            let mut logits = vec![0.0f32; t_count * vocab];
            self.state.lm_logits_dev.read_pod(0, &mut logits)?;
            Ok((logits, Vec::new(), hist_after))
        } else {
            let mut ids = vec![0u32; t_count];
            self.state.lm_topk_out_ids.read_pod(0, &mut ids)?;
            Ok((Vec::new(), ids, hist_after))
        }
    }

    pub fn commit_tree_branch(
        &mut self,
        commit_nodes: &[usize],
        hist_after: &[NgramHistory; QWEN4_METAL_T_CHUNK],
    ) -> Result<(), RuntimeError> {
        let _qos = MetalEncodeQosGuard::enter_user_interactive();
        let c_len = commit_nodes.len();
        if c_len == 0 || c_len > QWEN4_METAL_T_CHUNK {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid commit_nodes len {c_len}"
            )));
        }
        let mut commit_u32 = [0u32; 16];
        for (s, &node) in commit_nodes.iter().enumerate() {
            if node < s || node >= QWEN4_METAL_T_CHUNK {
                return Err(RuntimeError::InvalidArgument(format!(
                    "commit_nodes[{s}]={node} must satisfy s <= node < {QWEN4_METAL_T_CHUNK}"
                )));
            }
            commit_u32[s] = node as u32;
        }

        let start_pos = self.seq_pos as u32;
        let has_ple = self.weights.layers.iter().any(|l| l.ple.is_some());
        let sh_dim = self.dims.hc_count * self.dims.hidden_size;
        let kv_is_int8 = u32::from(self.opts.kv_cache.is_int8());
        let prev_blocks = self.seq_pos >> 2;
        let end_blocks = (self.seq_pos + c_len) >> 2;
        let need_pool_update = end_blocks > prev_blocks;

        let mut cmd = self.ctx.command_buffer_unretained()?;
        {
            let mut enc = cmd.compute_encoder()?;
            let gdn_p = MslQwen4TreeGdnParams {
                parent_idx: [-1i32; 16],
                commit_nodes: commit_u32,
                t_count: c_len as u32,
                d_tot: self.dims.gdn_d_tot as u32,
                qk_heads: self.dims.gdn_qk_heads as u32,
                v_heads: self.dims.gdn_v_heads as u32,
                head_dim: self.dims.gdn_head_dim as u32,
                commit_len: c_len as u32,
                tiled_heads: u32::from(self.weights.gdn_tiled_heads),
                ring_cap: QWEN4_METAL_T_CHUNK as u32,
                ring_head: 0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            for g_idx in 0..self.dims.gdn_layer_count {
                enc.set_pipeline(&self.kernels.gdn_tree_commit_fp32);
                enc.set_buffer(0, &self.state.gdn_tree_ring_qkv[g_idx], 0);
                enc.set_buffer(1, &self.state.gdn_tree_ring_decay[g_idx], 0);
                enc.set_buffer(2, &self.state.gdn_tree_ring_beta[g_idx], 0);
                enc.set_buffer(3, &self.state.gdn_states[g_idx], 0);
                enc.set_bytes(4, &gdn_p);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(self.dims.gdn_v_heads, self.dims.gdn_head_dim.div_ceil(4)),
                    MtlSize::new(32, 4, 1),
                );

                enc.set_pipeline(&self.kernels.gdn_tree_conv_commit_bf16);
                enc.set_buffer(0, &self.state.gdn_tree_ring_qkv_raw[g_idx], 0);
                enc.set_buffer(1, &self.state.gdn_conv_states[g_idx], 0);
                enc.set_bytes(2, &gdn_p);
                enc.dispatch_threadgroups(
                    MtlSize::grid_1d(self.dims.gdn_d_tot.div_ceil(256)),
                    tg_1d(256),
                );
            }

            if has_ple {
                let ple_p = MslQwen4TreePleConvParams {
                    parent_idx: [-1i32; 16],
                    commit_nodes: commit_u32,
                    t_count: c_len as u32,
                    sh_dim: sh_dim as u32,
                    commit_len: c_len as u32,
                    _pad0: 0,
                };
                enc.set_pipeline(&self.kernels.ple_tree_conv_commit);
                enc.set_buffer(0, &self.state.ple_tree_c_ring, 0);
                enc.set_buffer(1, &self.state.ple_conv_state, 0);
                enc.set_bytes(2, &ple_p);
                enc.dispatch_threadgroups(MtlSize::grid_1d(sh_dim.div_ceil(256)), tg_1d(256));
            }

            let compact_p = MslQwen4TreeQsaCompactParams {
                commit_nodes: commit_u32,
                start_pos,
                commit_len: c_len as u32,
                n_kv: self.dims.num_kv_heads as u32,
                head_dim: self.dims.head_dim as u32,
                idx_head_dim: self.dims.idx_head_dim as u32,
                kv_is_int8,
                _pad0: 0,
                _pad1: 0,
            };
            let idx_p = MslQwen4QsaIdxParams {
                t_count: c_len as u32,
                start_pos,
                n_idx: self.dims.idx_q_heads as u32,
                idx_head_dim: self.dims.idx_head_dim as u32,
                rotary_dim: self.dims.rotary_dim as u32,
                max_blocks: self.state.max_blocks as u32,
                budget_blocks: self.state.idx_budget_blocks as u32,
                eps: self.dims.rms_norm_eps,
            };
            let idx_gx = end_blocks.max(1).div_ceil(4);
            for q_idx in 0..self.dims.qsa_layer_count {
                enc.set_pipeline(&self.kernels.qsa_kv_tree_compact);
                enc.set_buffer(0, &self.state.qsa_kv_k[q_idx], 0);
                enc.set_buffer(1, &self.state.qsa_kv_v[q_idx], 0);
                enc.set_buffer(2, &self.state.qsa_kv_scale_k[q_idx], 0);
                enc.set_buffer(3, &self.state.qsa_kv_scale_v[q_idx], 0);
                enc.set_buffer(4, &self.state.qsa_raw_ik[q_idx], 0);
                enc.set_bytes(5, &compact_p);
                enc.dispatch_threadgroups(MtlSize::grid_1d(1), tg_1d(256));
            }
            enc.memory_barrier_buffers();
            if need_pool_update {
                for l in 0..self.dims.num_layers {
                    if let MetalAttnBranchWeights::Qsa(ref qsa) = self.weights.layers[l].attn {
                        let q_idx = self.dims.qsa_index_of_layer[l].expect("qsa index");
                        enc.set_pipeline(&self.kernels.qsa_indexer_update_and_score);
                        enc.set_buffer(0, &self.state.qsa_raw_ik[q_idx], 0);
                        enc.set_buffer(1, &qsa.idx_k_norm_p1, 0);
                        enc.set_buffer(2, &self.weights.qsa_rope_inv_freq, 0);
                        enc.set_buffer(3, &self.state.qsa_pooled_k[q_idx], 0);
                        enc.set_buffer(4, &self.state.iq_rot, 0);
                        enc.set_buffer(5, &self.state.qsa_scores, 0);
                        enc.set_bytes(6, &idx_p);
                        enc.dispatch_threadgroups(MtlSize::grid_2d(idx_gx, c_len), tg_1d(128));
                    }
                }
            }
            enc.end();
        }
        cmd.commit_and_wait()?;

        self.state.ple_history = hist_after[commit_nodes[c_len - 1]];
        if let Some(ref mut df) = self.dflash {
            let n_taps = df.target_layer_ids().len().min(QWEN4_MAX_DFLASH_TAPS);
            if n_taps > 0 {
                let stride = n_taps * self.dims.hidden_size;
                for (s, &node) in commit_nodes.iter().enumerate() {
                    if node != s {
                        let src_off = node * stride;
                        let dst_off = s * stride;
                        self.state
                            .dflash_taps_host
                            .copy_within(src_off..src_off + stride, dst_off);
                    }
                }
                df.ingest_context_taps(
                    &self.ctx,
                    &self.kernels.unified,
                    &self.state.dflash_taps_host[..c_len * stride],
                    c_len,
                )?;
            }
        }
        self.seq_pos += c_len;
        self.last_row = commit_nodes[c_len - 1];
        Ok(())
    }

    pub fn has_full_mtp_drafter(&self) -> bool {
        self.mtp_state.is_some()
            && self
                .weights
                .nextn
                .as_ref()
                .is_some_and(MetalQwen4NextnWeights::has_full_layer)
    }

    pub fn mtp_kv_len(&self) -> usize {
        self.mtp_state.as_ref().map_or(0, |m| m.kv_pos)
    }

    pub fn truncate_mtp_kv(&mut self, kv_len: usize) {
        if let Some(ref mut ms) = self.mtp_state {
            ms.kv_pos = kv_len.min(self.opts.max_seq_len);
        }
    }

    pub fn draft_nextn_tokens(
        &mut self,
        root_tok: u32,
        max_draft: usize,
    ) -> Result<Vec<(u32, f32)>, RuntimeError> {
        let _qos = MetalEncodeQosGuard::enter_user_interactive();
        let Some(ref nextn) = self.weights.nextn else {
            return Ok(Vec::new());
        };
        let Some(ref qsa_layer) = nextn.qsa_layer else {
            return Ok(Vec::new());
        };
        let Some(ref hnorm) = nextn.hnorm else {
            return Ok(Vec::new());
        };
        let Some(ref eh_proj) = nextn.eh_proj else {
            return Ok(Vec::new());
        };
        let Some(ref mut ms) = self.mtp_state else {
            return Ok(Vec::new());
        };
        let MetalAttnBranchWeights::Qsa(ref qsa) = qsa_layer.attn else {
            return Ok(Vec::new());
        };
        if max_draft == 0 {
            return Ok(Vec::new());
        }
        let max_steps = max_draft.min(self.opts.max_seq_len.saturating_sub(ms.kv_pos));
        if max_steps == 0 {
            return Ok(Vec::new());
        }

        let hidden = self.dims.hidden_size;
        let sh = self.dims.hc_count * hidden;
        let vocab = self.dims.vocab_size;
        let k_top = 8usize.clamp(1, METAL_TOPK_CANDIDATES).min(vocab);
        let n_parts = vocab.div_ceil(8).clamp(1, METAL_TOPK_PARTS_CAP);
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);
        let head_mixer = nextn
            .head_mixer
            .as_ref()
            .unwrap_or(&self.weights.final_mixer);

        let mut out = Vec::with_capacity(max_steps);
        let mut cur_tok = root_tok;
        let mut scores_host = [0.0f32; 8];
        let mut ids_host = [0u32; 8];
        let prep_p = MslQwen4MtpPrepParams {
            t_count: 1,
            h_dim: hidden as u32,
            s_streams: self.dims.hc_count as u32,
            eps: self.dims.rms_norm_eps,
            add_one: 0.0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let bcast_p = MslQwen4EmbedParams {
            t_count: 1,
            h_dim: hidden as u32,
            s_streams: self.dims.hc_count as u32,
            vocab_size: 1,
        };

        for step in 0..max_steps {
            self.state.tok_dev.write_pod(0, &[cur_tok])?;
            let (r_src, r_off) = if step == 0 {
                (&self.state.r, self.last_row * sh * 2)
            } else {
                (&ms.r, 0)
            };
            let mtp_pos = ms.kv_pos as u32;
            let mut cmd = self.ctx.command_buffer_unretained()?;
            {
                let mut enc = cmd.compute_encoder()?;
                enc.set_pipeline(&self.kernels.mtp_norm_collapse_bf16);
                enc.set_buffer(0, &self.state.tok_dev, 0);
                enc.set_buffer(1, &self.weights.embed_tokens, 0);
                enc.set_buffer(2, r_src, r_off);
                enc.set_buffer(3, &nextn.enorm, 0);
                enc.set_buffer(4, hnorm, 0);
                enc.set_buffer(5, &ms.eh_buf, 0);
                enc.set_bytes(6, &prep_p);
                enc.dispatch_threadgroups(MtlSize::grid_1d(1), tg_1d(256));

                encode_linear(
                    &mut enc,
                    &self.kernels.unified,
                    &self.state.dummy,
                    self.state.exl3_refs(),
                    eh_proj,
                    &ms.eh_buf,
                    0,
                    &ms.eh_out,
                    &self.state.dummy,
                    1,
                    0,
                );

                enc.set_pipeline(&self.kernels.embed_gather_4stream);
                enc.set_buffer(0, &self.state.dummy, 0);
                enc.set_buffer(1, &ms.eh_out, 0);
                enc.set_buffer(2, &ms.r, 0);
                enc.set_bytes(3, &bcast_p);
                enc.dispatch_threadgroups(MtlSize::grid_2d(hidden.div_ceil(256), 1), tg_1d(256));

                Self::encode_gr_mix_r(
                    &mut enc,
                    &self.kernels,
                    &qsa_layer.attn_hc,
                    &ms.r,
                    &self.state,
                    &self.dims,
                    1,
                    true,
                    &self.state.x,
                );
                Self::encode_qsa_branch_with_kv(
                    &mut enc,
                    &self.kernels,
                    qsa,
                    &self.weights,
                    &ms.r,
                    &ms.qsa_kv_k,
                    &ms.qsa_kv_v,
                    &ms.qsa_kv_scale_k,
                    &ms.qsa_kv_scale_v,
                    &ms.qsa_raw_ik,
                    &ms.qsa_pooled_k,
                    &self.state,
                    &self.dims,
                    &self.opts,
                    1,
                    mtp_pos,
                );
                Self::encode_gr_mix_r(
                    &mut enc,
                    &self.kernels,
                    &qsa_layer.mlp_hc,
                    &ms.r,
                    &self.state,
                    &self.dims,
                    1,
                    true,
                    &self.state.x,
                );
                Self::encode_moe_branch_r(
                    &mut enc,
                    &self.kernels,
                    &qsa_layer.moe,
                    &ms.r,
                    &self.state,
                    &self.dims,
                    &self.opts,
                    1,
                );
                Self::encode_gr_mix_r(
                    &mut enc,
                    &self.kernels,
                    head_mixer,
                    &ms.r,
                    &self.state,
                    &self.dims,
                    1,
                    false,
                    &self.state.final_h,
                );
                encode_lm_head_topk(
                    &mut enc,
                    &self.kernels.unified,
                    &self.weights.lm_head,
                    &self.state.final_h,
                    0,
                    &self.state.lm_topk_part_scores,
                    &self.state.lm_topk_part_ids,
                    &self.state.lm_topk_out_scores,
                    &self.state.lm_topk_out_ids,
                    1,
                    vocab,
                    hidden,
                    n_parts,
                    k_top,
                    softcap,
                )?;
                enc.end();
            }
            cmd.commit_and_wait()?;

            self.state
                .lm_topk_out_scores
                .read_pod(0, &mut scores_host[..k_top])?;
            self.state
                .lm_topk_out_ids
                .read_pod(0, &mut ids_host[..k_top])?;
            let max_s = scores_host[0];
            let denom: f32 = scores_host[..k_top]
                .iter()
                .map(|&s| (s - max_s).exp())
                .sum::<f32>()
                .max(1e-6);
            let conf = (1.0f32 / denom).clamp(0.05, 0.99);
            let next_tok = ids_host[0];
            out.push((next_tok, conf));
            ms.kv_pos += 1;
            cur_tok = next_tok;
        }
        Ok(out)
    }

    pub fn verify_and_commit_tree_greedy(
        &mut self,
        plan: &SpecTreePlan,
    ) -> Result<SpecTreeVerifyOutcome, RuntimeError> {
        let (_logits, top_ids, hist_after) = self.run_tree_verify_internal(plan, false)?;
        let mut committed_tokens = Vec::with_capacity(plan.node_count);
        let mut accepted_node_path = Vec::with_capacity(plan.node_count);
        accepted_node_path.push(0);
        let mut cur_node = 0usize;
        loop {
            let target_tok = top_ids[cur_node];
            let parent_i8 = cur_node as i8;
            let matched_child = (cur_node + 1..plan.node_count)
                .find(|&c| plan.parent_idx[c] == parent_i8 && plan.nodes[c].token_id == target_tok);
            committed_tokens.push(target_tok);
            if let Some(child_idx) = matched_child {
                accepted_node_path.push(child_idx);
                cur_node = child_idx;
            } else {
                break;
            }
        }
        self.commit_tree_branch(&accepted_node_path, &hist_after)?;
        let accepted_draft_count = committed_tokens.len().saturating_sub(1);
        Ok(SpecTreeVerifyOutcome {
            committed_tokens,
            accepted_node_path,
            accepted_draft_count,
        })
    }

    pub fn verify_tree_and_commit_with_sampling(
        &mut self,
        plan: &SpecTreePlan,
        temperature: f32,
        seed: u64,
        scratch: &mut danlu_sched::spec::DraftScratch,
    ) -> Result<SpecTreeVerifyOutcome, RuntimeError> {
        let (logits, _ids, hist_after) = self.run_tree_verify_internal(plan, true)?;
        let vocab = self.dims.vocab_size;
        let mut probs = Vec::with_capacity(logits.len());
        SpeculativeVerifier::softmax_rows(&logits, vocab, temperature, &mut probs)
            .map_err(|e| RuntimeError::StateError(e.to_string()))?;
        let outcome = SpeculativeVerifier::verify_tree_leviathan_deterministic(
            plan,
            &probs,
            vocab,
            seed,
            scratch,
        )
        .map_err(|e| RuntimeError::StateError(e.to_string()))?;
        self.commit_tree_branch(&outcome.accepted_node_path, &hist_after)?;
        Ok(outcome)
    }

    fn run_prefill_chunks(
        &mut self,
        tokens: &[u32],
        mut prof: Option<&mut Qwen4Profile>,
    ) -> Result<usize, RuntimeError> {
        if tokens.is_empty() {
            return Err(RuntimeError::InvalidArgument(
                "prefill requires at least one token".into(),
            ));
        }
        self.reset()?;
        let mut last_row = 0usize;
        for chunk in tokens.chunks(QWEN4_METAL_T_CHUNK) {
            last_row = self.run_hidden_forward_chunk(chunk, prof.as_deref_mut())?;
        }
        Ok(last_row)
    }

    fn compute_logits_rows(
        &mut self,
        t_count: usize,
        start_row: usize,
        prof: Option<&mut Qwen4Profile>,
    ) -> Result<Vec<f32>, RuntimeError> {
        let hidden = self.dims.hidden_size;
        let vocab = self.dims.vocab_size;
        let h_off = start_row * hidden * 2;
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);

        let t0 = Instant::now();
        let mut cmd = self.ctx.command_buffer_unretained()?;
        {
            let mut enc = cmd.compute_encoder()?;
            encode_lm_head_logits(
                &mut enc,
                &self.kernels.unified,
                &self.state.dummy,
                &self.state.exl3_x_rot,
                &self.weights.lm_head,
                &self.state.final_h,
                h_off,
                &self.state.lm_logits_dev,
                t_count,
                vocab,
                hidden,
                softcap,
            );
            enc.end();
        }
        cmd.commit_and_wait()?;
        if let Some(p) = prof {
            p.lm_head_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }

        let mut logits = vec![0.0f32; t_count * vocab];
        self.state.lm_logits_dev.read_pod(0, &mut logits)?;
        Ok(logits)
    }

    fn compute_topk_rows(
        &mut self,
        t_count: usize,
        start_row: usize,
        k_top: usize,
        prof: Option<&mut Qwen4Profile>,
    ) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        let hidden = self.dims.hidden_size;
        let vocab = self.dims.vocab_size;
        let k_top = k_top.clamp(1, METAL_TOPK_CANDIDATES).min(vocab);
        let n_parts = vocab.div_ceil(8).clamp(1, METAL_TOPK_PARTS_CAP);
        let h_off = start_row * hidden * 2;
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);

        let t0 = Instant::now();
        let mut cmd = self.ctx.command_buffer_unretained()?;
        {
            let mut enc = cmd.compute_encoder()?;
            encode_lm_head_topk(
                &mut enc,
                &self.kernels.unified,
                &self.weights.lm_head,
                &self.state.final_h,
                h_off,
                &self.state.lm_topk_part_scores,
                &self.state.lm_topk_part_ids,
                &self.state.lm_topk_out_scores,
                &self.state.lm_topk_out_ids,
                t_count,
                vocab,
                hidden,
                n_parts,
                k_top,
                softcap,
            )?;
            enc.end();
        }
        cmd.commit_and_wait()?;
        if let Some(p) = prof {
            p.lm_head_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }

        let mut scores = vec![0.0f32; t_count * k_top];
        let mut ids = vec![0u32; t_count * k_top];
        self.state.lm_topk_out_scores.read_pod(0, &mut scores)?;
        self.state.lm_topk_out_ids.read_pod(0, &mut ids)?;
        Ok((scores, ids))
    }

    pub fn prefill(&mut self, prompt_ids: &[u32]) -> Result<u32, RuntimeError> {
        let last_row = self.run_prefill_chunks(prompt_ids, None)?;
        let (_scores, ids) = self.compute_topk_rows(1, last_row, 1, None)?;
        Ok(ids[0])
    }

    pub fn prefill_with_logits(&mut self, prompt_ids: &[u32]) -> Result<(u32, Vec<f32>), RuntimeError> {
        let last_row = self.run_prefill_chunks(prompt_ids, None)?;
        let logits = self.compute_logits_rows(1, last_row, None)?;
        let next_tok = argmax_f32(&logits);
        Ok((next_tok, logits))
    }

    pub fn decode_step_greedy(&mut self, token: u32) -> Result<u32, RuntimeError> {
        self.run_t1_decode_topk(token)
    }

    pub fn decode_step_with_logits(&mut self, token: u32) -> Result<(u32, Vec<f32>), RuntimeError> {
        let last_row = self.run_hidden_forward_chunk(&[token], None)?;
        let logits = self.compute_logits_rows(1, last_row, None)?;
        let next_tok = argmax_f32(&logits);
        Ok((next_tok, logits))
    }

    pub fn decode_step_into(
        &mut self,
        token: u32,
        out_logits: &mut [f32],
    ) -> Result<u32, RuntimeError> {
        let vocab = self.dims.vocab_size;
        if out_logits.len() < vocab {
            return Err(RuntimeError::InvalidArgument(format!(
                "out_logits len {} < vocab_size {vocab}",
                out_logits.len()
            )));
        }
        let (next_tok, logits) = self.decode_step_with_logits(token)?;
        out_logits[..vocab].copy_from_slice(&logits);
        Ok(next_tok)
    }

    pub fn verify_tokens_with_logits(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, RuntimeError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let vocab = self.dims.vocab_size;
        let mut out = Vec::with_capacity(tokens.len());
        for chunk in tokens.chunks(QWEN4_METAL_T_CHUNK) {
            self.run_hidden_forward_chunk(chunk, None)?;
            let logits = self.compute_logits_rows(chunk.len(), 0, None)?;
            for t in 0..chunk.len() {
                out.push(logits[t * vocab..(t + 1) * vocab].to_vec());
            }
        }
        Ok(out)
    }

    pub fn verify_tokens_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>, RuntimeError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(tokens.len());
        for chunk in tokens.chunks(QWEN4_METAL_T_CHUNK) {
            let vt0 = Instant::now();
            self.run_hidden_forward_chunk(chunk, None)?;
            let (_scores, ids) = self.compute_topk_rows(chunk.len(), 0, 1, None)?;
            let elapsed_ms = vt0.elapsed().as_secs_f64() * 1000.0;
            self.voi_arbiter
                .observe_tree_verify_cost(chunk.len(), elapsed_ms, None, None);
            out.extend_from_slice(&ids);
        }
        Ok(out)
    }

    pub fn generate_greedy_mode(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        use_full_logits: bool,
    ) -> Result<(Vec<u32>, Qwen4RunStats), RuntimeError> {
        let t0 = Instant::now();
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut prof = self.opts.profile.then(Qwen4Profile::default);
        let mut ttft_ms: Option<f64> = None;
        let mut decode_start: Option<Instant> = None;

        if max_new_tokens > 0 {
            let mut last_row = self.run_prefill_chunks(prompt_ids, prof.as_mut())?;
            for step in 0..max_new_tokens {
                let tok = if step > 0 && !use_full_logits && prof.is_none() {
                    if self.seq_pos + 1 > self.opts.max_seq_len {
                        break;
                    }
                    let prev = *generated.last().expect("step > 0 implies generated");
                    self.run_t1_decode_topk(prev)?
                } else {
                    if step > 0 {
                        if self.seq_pos + 1 > self.opts.max_seq_len {
                            break;
                        }
                        let prev = *generated.last().expect("step > 0 implies generated");
                        last_row = self.run_hidden_forward_chunk(&[prev], prof.as_mut())?;
                    }
                    if use_full_logits {
                        let logits = self.compute_logits_rows(1, last_row, prof.as_mut())?;
                        argmax_f32(&logits)
                    } else {
                        let (_scores, ids) =
                            self.compute_topk_rows(1, last_row, 1, prof.as_mut())?;
                        ids[0]
                    }
                };
                if let Some(ref mut p) = prof {
                    p.steps += 1;
                }
                if ttft_ms.is_none() {
                    ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                    decode_start = Some(Instant::now());
                }
                generated.push(tok);
                if stop_on_eos && self.config.eos_token_ids.contains(&tok) {
                    break;
                }
            }
        }

        let ttft_ms = ttft_ms.unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1000.0);
        let decode_ms = decode_start
            .map(|start| start.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let stats = self.build_run_stats(prompt_ids.len(), generated.len(), ttft_ms, decode_ms, prof);
        Ok((generated, stats))
    }

    pub fn generate_greedy(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
    ) -> Result<(Vec<u32>, Qwen4RunStats), RuntimeError> {
        self.generate_greedy_mode(prompt_ids, max_new_tokens, stop_on_eos, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream<F>(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        sampling: &SamplingParams,
        automaton: Option<&mut JsonSchemaAutomaton>,
        cancel: Option<&AtomicBool>,
        on_token: F,
    ) -> Result<(Vec<u32>, Qwen4RunStats), RuntimeError>
    where
        F: FnMut(u32) -> bool,
    {
        let (toks, stats, _) = self.generate_stream_with_guard(
            prompt_ids,
            max_new_tokens,
            stop_on_eos,
            sampling,
            automaton,
            false,
            None,
            None,
            cancel,
            on_token,
        )?;
        Ok((toks, stats))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream_with_guard<F>(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        sampling: &SamplingParams,
        mut automaton: Option<&mut JsonSchemaAutomaton>,
        defer_schema_until_answer: bool,
        mut guard: Option<&mut LoopGuard>,
        guard_tokenizer: Option<&Tokenizer>,
        cancel: Option<&AtomicBool>,
        mut on_token: F,
    ) -> Result<(Vec<u32>, Qwen4RunStats, bool), RuntimeError>
    where
        F: FnMut(u32) -> bool,
    {
        let t0 = Instant::now();
        let vocab = self.dims.vocab_size;
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut prof = self.opts.profile.then(Qwen4Profile::default);
        let mut bitmask = automaton.as_ref().map(|_| TokenBitmask::new(vocab));
        let mut rng = SplitMix64(sampling.seed);
        let track_history = sampling.has_token_penalties() || sampling.has_dry() || guard.is_some();
        let mut history = if track_history {
            let mut v = Vec::with_capacity(prompt_ids.len() + max_new_tokens);
            v.extend_from_slice(prompt_ids);
            v
        } else {
            Vec::new()
        };
        let mut utf8_tail = [0u8; 8];
        let mut utf8_len = 0usize;
        let mut piece_scratch = [0u8; 64];
        let mut repetition_stopped = false;
        let mut ttft_ms: Option<f64> = None;
        let mut decode_start: Option<Instant> = None;
        let mut suffix_drafter = SuffixDrafter::new(prompt_ids, 6);
        let mut prev_dflash_confs: Vec<f32> = Vec::new();
        let mut has_prev_dflash_confs = false;
        let mut has_plain_t1_cost = false;
        let mut draft_scratch = DraftScratch::default();
        self.voi_arbiter.reset_ceiling_tracker();

        if max_new_tokens > 0 {
            let mut last_row = self.run_prefill_chunks(prompt_ids, prof.as_mut())?;

            while generated.len() < max_new_tokens {
                let step = generated.len();
                if let Some(c) = cancel
                    && c.load(Ordering::Relaxed)
                {
                    break;
                }
                if step > 0 && self.seq_pos + 1 > self.opts.max_seq_len {
                    break;
                }

                let guard_action = guard.as_deref().map(LoopGuard::next_action);
                if guard_action == Some(GuardAction::StopRepetition) {
                    repetition_stopped = true;
                    break;
                }

                let schema_active = automaton.is_some()
                    && (!defer_schema_until_answer
                        || !guard.as_deref().is_some_and(LoopGuard::in_thinking));

                let logit_bias = match guard_action {
                    Some(GuardAction::BiasToken { token, bias }) => Some((token, bias)),
                    _ => None,
                };
                let needs_full = sampling.needs_full_logits(&history, logit_bias);
                let is_greedy = !sampling.temperature.is_finite()
                    || sampling.temperature <= 0.0
                    || sampling.top_k == 1;
                let can_stochastic_leviathan = !is_greedy
                    && !sampling.has_token_penalties()
                    && !sampling.has_dry()
                    && sampling.top_k == 0
                    && (sampling.top_p >= 1.0 || sampling.top_p <= 0.0);

                if step > 0
                    && self.spec_enabled
                    && self.opts.spec_mode != SpecMode::Off
                    && (is_greedy || can_stochastic_leviathan)
                    && !needs_full
                    && !schema_active
                    && prof.is_none()
                    && self.supports_gpu_tree_verify()
                    && matches!(guard_action, None | Some(GuardAction::Continue))
                {
                    let remaining = max_new_tokens - generated.len();
                    let avail_seq = self.opts.max_seq_len.saturating_sub(self.seq_pos);
                    let avail_nodes = remaining.min(avail_seq).min(MAX_SPEC_TREE_NODES);
                    if avail_nodes >= 2 {
                        let ptok = *generated.last().ok_or_else(|| {
                            RuntimeError::StateError("missing previous token".into())
                        })?;
                        let mut candidates: Vec<SpecTreeCandidate> = Vec::with_capacity(3);
                        let mut used_dflash = false;
                        let mut used_mtp = false;
                        let mut saved_df_kv = 0usize;
                        let mut saved_mtp_kv = 0usize;
                        let mut df_draft_ms = 0.0f64;
                        let mut mtp_draft_ms = 0.0f64;

                        let probe_gpu_drafter =
                            |arbiter: &BayesianVoiArbiter, src: SpecDrafterSource, max_k: usize| -> bool {
                                if step <= 2 || step.is_multiple_of(32) {
                                    return true;
                                }
                                let dummy_toks = [0u32; 4];
                                if let Ok(cand) = SpecTreeCandidate::from_linear(
                                    ptok,
                                    src,
                                    &dummy_toks[..max_k.clamp(1, 4)],
                                    None,
                                ) {
                                    !arbiter.choose_optimal_plan(ptok, &[cand]).bypassed
                                } else {
                                    false
                                }
                            };

                        if let Some(ref mut df) = self.dflash {
                            let max_r = (avail_nodes - 1)
                                .min(df.block_size().saturating_sub(1));
                            if max_r >= 1
                                && probe_gpu_drafter(&self.voi_arbiter, SpecDrafterSource::DFlash2, max_r)
                            {
                                let want_r = if has_prev_dflash_confs && has_plain_t1_cost {
                                    self.adaptive_draft
                                        .select_draft_width(&prev_dflash_confs, max_r)
                                        .clamp(1, max_r)
                                } else {
                                    max_r
                                };
                                saved_df_kv = df.kv_len();
                                let dt0 = Instant::now();
                                let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);
                                let out = df.draft_block(
                                    &self.ctx,
                                    &self.kernels.unified,
                                    &self.weights.embed_tokens,
                                    &self.weights.lm_head,
                                    softcap,
                                    ptok,
                                    want_r,
                                )?;
                                df_draft_ms = dt0.elapsed().as_secs_f64() * 1000.0;
                                prev_dflash_confs = out.confidences;
                                has_prev_dflash_confs = !prev_dflash_confs.is_empty();
                                used_dflash = true;
                                if !out.tokens.is_empty()
                                    && let Ok(mut plan) = SpecTreePlan::from_linear(
                                        ptok,
                                        SpecDrafterSource::DFlash2,
                                        &out.tokens,
                                    )
                                {
                                    for (i, &c) in prev_dflash_confs.iter().enumerate() {
                                        if i + 1 < plan.node_count {
                                            plan.nodes[i + 1].cond_accept_prior = c.clamp(0.01, 0.99);
                                        }
                                    }
                                    let mut cand = SpecTreeCandidate::from_tree(plan);
                                    cand.draft_cost_ms_override = Some(df_draft_ms);
                                    candidates.push(cand);
                                }
                            }
                        } else if self.has_full_mtp_drafter() {
                            let max_m = (avail_nodes - 1).min(3);
                            if max_m >= 1
                                && probe_gpu_drafter(&self.voi_arbiter, SpecDrafterSource::Mtp, max_m)
                            {
                                saved_mtp_kv = self.mtp_kv_len();
                                let mt0 = Instant::now();
                                let mtp_pairs = self.draft_nextn_tokens(ptok, max_m)?;
                                mtp_draft_ms = mt0.elapsed().as_secs_f64() * 1000.0;
                                used_mtp = true;
                                if !mtp_pairs.is_empty() {
                                    let m_toks: Vec<u32> =
                                        mtp_pairs.iter().map(|&(t, _)| t).collect();
                                    if let Ok(mut plan) = SpecTreePlan::from_linear(
                                        ptok,
                                        SpecDrafterSource::Mtp,
                                        &m_toks,
                                    ) {
                                        for (i, &(_, c)) in mtp_pairs.iter().enumerate() {
                                            if i + 1 < plan.node_count {
                                                plan.nodes[i + 1].cond_accept_prior =
                                                    c.clamp(0.05, 0.99);
                                            }
                                        }
                                        let mut cand = SpecTreeCandidate::from_tree(plan);
                                        cand.draft_cost_ms_override = Some(mtp_draft_ms);
                                        candidates.push(cand);
                                    }
                                }
                            }
                        }

                        let suf_plan = suffix_drafter.propose_tree(avail_nodes);
                        if suf_plan.node_count >= 2 {
                            let mut cand = SpecTreeCandidate::from_tree(suf_plan);
                            cand.draft_cost_ms_override = Some(0.01);
                            candidates.push(cand);
                        }

                        if !candidates.is_empty() {
                            let chosen = self.voi_arbiter.choose_optimal_plan(ptok, &candidates);
                            if !chosen.bypassed && chosen.node_count >= 2 {
                                if used_dflash
                                    && let Some(ref mut df) = self.dflash
                                {
                                    df.truncate_kv(saved_df_kv);
                                }
                                if used_mtp && chosen.primary_source != SpecDrafterSource::Mtp {
                                    self.truncate_mtp_kv(saved_mtp_kv);
                                }
                                let verify_t0 = Instant::now();
                                let outcome = if is_greedy {
                                    self.verify_and_commit_tree_greedy(&chosen)?
                                } else {
                                    let seed = rng.next_u64();
                                    self.verify_tree_and_commit_with_sampling(
                                        &chosen,
                                        sampling.temperature,
                                        seed,
                                        &mut draft_scratch,
                                    )?
                                };
                                let verify_ms = verify_t0.elapsed().as_secs_f64() * 1000.0;
                                if used_mtp && chosen.primary_source == SpecDrafterSource::Mtp {
                                    self.truncate_mtp_kv(
                                        saved_mtp_kv + outcome.accepted_draft_count,
                                    );
                                }
                                let d_ms_opt = match chosen.primary_source {
                                    SpecDrafterSource::DFlash2 if used_dflash => Some(df_draft_ms),
                                    SpecDrafterSource::Mtp if used_mtp => Some(mtp_draft_ms),
                                    _ => Some(0.01),
                                };
                                self.voi_arbiter.observe_tree_round(
                                    &chosen,
                                    &outcome.accepted_node_path,
                                    verify_ms,
                                    d_ms_opt,
                                    None,
                                );
                                suffix_drafter.record_tree_outcome(
                                    chosen.node_count.saturating_sub(1),
                                    outcome.accepted_draft_count,
                                );
                                if chosen.primary_source == SpecDrafterSource::DFlash2
                                    && used_dflash
                                {
                                    self.adaptive_draft.observe_round(
                                        &prev_dflash_confs,
                                        outcome.accepted_draft_count,
                                        df_draft_ms + verify_ms,
                                    );
                                }

                                let mut stopped = false;
                                for &t_tok in &outcome.committed_tokens {
                                    let is_eos_stop = stop_on_eos
                                        && (self.config.eos_token_ids.contains(&t_tok)
                                            || self.tokenizer.eos_id() == Some(t_tok)
                                            || guard_tokenizer
                                                .is_some_and(|t| t.eos_id() == Some(t_tok)));
                                    generated.push(t_tok);
                                    suffix_drafter.push(t_tok);
                                    if track_history {
                                        history.push(t_tok);
                                    }
                                    let cont = on_token(t_tok);
                                    let mut guard_stop = false;
                                    if let Some(g) = guard.as_deref_mut() {
                                        let tok_ref = guard_tokenizer.unwrap_or(&self.tokenizer);
                                        let piece = decode_guard_piece(
                                            t_tok,
                                            Some(tok_ref),
                                            &mut utf8_tail,
                                            &mut utf8_len,
                                            &mut piece_scratch,
                                        );
                                        if g.observe_token(t_tok, piece, false)
                                            == GuardAction::StopRepetition
                                        {
                                            repetition_stopped = true;
                                            guard_stop = true;
                                        }
                                    }
                                    if !cont
                                        || is_eos_stop
                                        || guard_stop
                                        || generated.len() >= max_new_tokens
                                    {
                                        stopped = true;
                                        break;
                                    }
                                }
                                if stopped {
                                    break;
                                }
                                continue;
                            }
                            if used_dflash
                                && let Some(ref mut df) = self.dflash
                            {
                                df.truncate_kv(saved_df_kv);
                            }
                            if used_mtp {
                                self.truncate_mtp_kv(saved_mtp_kv);
                            }
                        }
                    }
                }

                let plain_step_t0 = (step > 0).then(Instant::now);
                let mut fused_greedy_tok: Option<u32> = None;
                if step > 0 {
                    let prev_tok = *generated
                        .last()
                        .ok_or_else(|| RuntimeError::StateError("missing previous token".into()))?;
                    if !schema_active
                        && matches!(guard_action, None | Some(GuardAction::Continue))
                        && is_greedy
                        && !needs_full
                        && prof.is_none()
                    {
                        fused_greedy_tok = Some(self.run_t1_decode_topk(prev_tok)?);
                    } else {
                        last_row = self.run_hidden_forward_chunk(&[prev_tok], prof.as_mut())?;
                    }
                }

                let picked = if let Some(tok) = fused_greedy_tok {
                    Some((tok, false))
                } else if schema_active
                    && let Some(aut) = automaton.as_deref_mut()
                    && let Some(bm_ref) = bitmask.as_mut()
                {
                    match aut
                        .compute_mask_into(bm_ref)
                        .map_err(|e| RuntimeError::StateError(e.to_string()))?
                    {
                        MaskResult::ForcedTokens(forced) => {
                            let tok = *forced.first().ok_or_else(|| {
                                RuntimeError::StateError("forced schema mask empty".into())
                            })?;
                            let accepted = aut
                                .try_accept_token(tok)
                                .map_err(|e| RuntimeError::StateError(e.to_string()))?;
                            if !accepted {
                                return Err(RuntimeError::StateError(format!(
                                    "automaton rejected forced token {tok}"
                                )));
                            }
                            Some((tok, true))
                        }
                        MaskResult::AllAllowed => {
                            let logits = self.compute_logits_rows(1, last_row, prof.as_mut())?;
                            let logit_bias = match guard_action {
                                Some(GuardAction::BiasToken { token, bias }) => Some((token, bias)),
                                _ => None,
                            };
                            let tok = sample_logits_with_bias(
                                &logits,
                                None,
                                None,
                                &history,
                                sampling,
                                logit_bias,
                                &mut rng,
                            );
                            if let Some(t) = tok {
                                let accepted = aut
                                    .try_accept_token(t)
                                    .map_err(|e| RuntimeError::StateError(e.to_string()))?;
                                if !accepted {
                                    return Err(RuntimeError::StateError(format!(
                                        "automaton rejected token {t}"
                                    )));
                                }
                            }
                            tok.map(|t| (t, false))
                        }
                        MaskResult::Bitmask(_) => {
                            let logits = self.compute_logits_rows(1, last_row, prof.as_mut())?;
                            let logit_bias = match guard_action {
                                Some(GuardAction::BiasToken { token, bias }) => Some((token, bias)),
                                _ => None,
                            };
                            let tok = sample_logits_with_bias(
                                &logits,
                                Some(bm_ref),
                                None,
                                &history,
                                sampling,
                                logit_bias,
                                &mut rng,
                            );
                            if let Some(t) = tok {
                                let accepted = aut
                                    .try_accept_token(t)
                                    .map_err(|e| RuntimeError::StateError(e.to_string()))?;
                                if !accepted {
                                    return Err(RuntimeError::StateError(format!(
                                        "automaton rejected masked token {t}"
                                    )));
                                }
                            }
                            tok.map(|t| (t, false))
                        }
                        MaskResult::Terminated => None,
                    }
                } else {
                    match guard_action {
                        Some(GuardAction::ForceToken(tok)) => Some((tok, false)),
                        _ => {
                            let logit_bias = match guard_action {
                                Some(GuardAction::BiasToken { token, bias }) => Some((token, bias)),
                                _ => None,
                            };
                            let needs_full = sampling.needs_full_logits(&history, logit_bias);
                            let is_greedy = !sampling.temperature.is_finite()
                                || sampling.temperature <= 0.0
                                || sampling.top_k == 1;
                            if is_greedy && !needs_full {
                                let (_scores, ids) =
                                    self.compute_topk_rows(1, last_row, 1, prof.as_mut())?;
                                Some((ids[0], false))
                            } else if is_greedy {
                                let (_scores, ids) =
                                    self.compute_topk_rows(1, last_row, 1, prof.as_mut())?;
                                if sampling.greedy_argmax_unaffected(ids[0], &history, logit_bias) {
                                    Some((ids[0], false))
                                } else {
                                    let logits =
                                        self.compute_logits_rows(1, last_row, prof.as_mut())?;
                                    sample_logits_with_bias(
                                        &logits,
                                        None,
                                        None,
                                        &history,
                                        sampling,
                                        logit_bias,
                                        &mut rng,
                                    )
                                    .map(|t| (t, false))
                                }
                            } else if !needs_full
                                && sampling.top_k > 1
                                && sampling.top_k <= METAL_TOPK_CANDIDATES
                            {
                                let (scores, ids) = self.compute_topk_rows(
                                    1,
                                    last_row,
                                    sampling.top_k,
                                    prof.as_mut(),
                                )?;
                                let tok = sample_topk_candidates(&scores, &ids, sampling, &mut rng);
                                Some((tok, false))
                            } else if sampling.top_k > 1 && sampling.top_k <= METAL_TOPK_CANDIDATES {
                                let (scores, ids) = self.compute_topk_rows(
                                    1,
                                    last_row,
                                    sampling.top_k,
                                    prof.as_mut(),
                                )?;
                                match sample_topk_candidates_with_adjustments(
                                    &scores,
                                    &ids,
                                    vocab,
                                    &history,
                                    sampling,
                                    logit_bias,
                                    &mut rng,
                                ) {
                                    TopKAdjustedOutcome::Picked(t) => Some((t, false)),
                                    TopKAdjustedOutcome::NeedFullLogits => {
                                        let logits =
                                            self.compute_logits_rows(1, last_row, prof.as_mut())?;
                                        sample_logits_with_bias(
                                            &logits,
                                            None,
                                            None,
                                            &history,
                                            sampling,
                                            logit_bias,
                                            &mut rng,
                                        )
                                        .map(|t| (t, false))
                                    }
                                }
                            } else {
                                let logits =
                                    self.compute_logits_rows(1, last_row, prof.as_mut())?;
                                sample_logits_with_bias(
                                    &logits,
                                    None,
                                    None,
                                    &history,
                                    sampling,
                                    logit_bias,
                                    &mut rng,
                                )
                                .map(|t| (t, false))
                            }
                        }
                    }
                };

                if let Some(pt0) = plain_step_t0 {
                    let plain_ms = pt0.elapsed().as_secs_f64() * 1000.0;
                    self.adaptive_draft.observe_plain_step(plain_ms);
                    if let Some(&ptok) = generated.last() {
                        let plain_plan = SpecTreePlan::plain_decode(ptok);
                        self.voi_arbiter
                            .observe_tree_round(&plain_plan, &[0], plain_ms, None, None);
                    }
                    has_plain_t1_cost = true;
                }
                if let Some(ref mut p) = prof {
                    p.steps += 1;
                }
                if ttft_ms.is_none() {
                    ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                    decode_start = Some(Instant::now());
                }

                let Some((tok, is_forced_schema)) = picked else {
                    if guard_action == Some(GuardAction::StopRepetition) {
                        repetition_stopped = true;
                    }
                    break;
                };

                let is_eos_stop = stop_on_eos
                    && (self.config.eos_token_ids.contains(&tok)
                        || self.tokenizer.eos_id() == Some(tok)
                        || guard_tokenizer.is_some_and(|t| t.eos_id() == Some(tok)));
                generated.push(tok);
                suffix_drafter.push(tok);
                if track_history {
                    history.push(tok);
                }
                let cont = on_token(tok);
                if !cont || is_eos_stop {
                    break;
                }

                if let Some(g) = guard.as_deref_mut() {
                    let tok_ref = guard_tokenizer.unwrap_or(&self.tokenizer);
                    let piece = decode_guard_piece(
                        tok,
                        Some(tok_ref),
                        &mut utf8_tail,
                        &mut utf8_len,
                        &mut piece_scratch,
                    );
                    if g.observe_token(tok, piece, is_forced_schema) == GuardAction::StopRepetition {
                        repetition_stopped = true;
                        break;
                    }
                }
                if schema_active
                    && let Some(aut_ref) = automaton.as_deref()
                    && aut_ref.is_accepting()
                    && matches!(
                        aut_ref
                            .accepted_bytes()
                            .iter()
                            .rev()
                            .find(|b| !b.is_ascii_whitespace()),
                        Some(b'}' | b']')
                    )
                {
                    break;
                }
            }
        }

        let ttft_ms = ttft_ms.unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1000.0);
        let decode_ms = decode_start
            .map(|start| start.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let stats = self.build_run_stats(prompt_ids.len(), generated.len(), ttft_ms, decode_ms, prof);
        Ok((generated, stats, repetition_stopped))
    }

    fn build_run_stats(
        &self,
        prompt_tokens: usize,
        generated_tokens: usize,
        ttft_ms: f64,
        decode_ms: f64,
        profile: Option<Qwen4Profile>,
    ) -> Qwen4RunStats {
        let gen_decode_cnt = generated_tokens.saturating_sub(1);
        let decode_tps = if gen_decode_cnt > 0 && decode_ms > 0.0 {
            (gen_decode_cnt as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let active_bytes = self.active_bytes_per_token();
        let effective_bw = if decode_tps > 0.0 {
            (active_bytes as f64) * decode_tps / 1e9
        } else {
            0.0
        };
        let vram_used = self.vram_used_bytes();
        let vram_total = self.vram_total_bytes();
        let ceil = self.voi_arbiter.ceiling_report();
        let (mean_accept_len, decode_rounds) = if ceil.rounds > 0 {
            (ceil.mean_accepted_per_round.max(1.0), ceil.rounds)
        } else {
            (1.0, generated_tokens)
        };
        Qwen4RunStats {
            prompt_tokens,
            generated_tokens,
            ttft_ms,
            decode_ms,
            decode_tps,
            active_bytes_per_token: active_bytes,
            effective_bw_gb_s: effective_bw,
            vram_used_bytes: vram_used,
            vram_total_bytes: vram_total,
            device_name: self.ctx.info.name.clone(),
            sm_count: 0,
            measured_d2d_gb_s: 0.0,
            theoretical_bw_gb_s: 0.0,
            mean_accept_len,
            decode_rounds,
            true_round_ms: if decode_rounds > 0 {
                decode_ms / (decode_rounds as f64)
            } else {
                0.0
            },
            profile,
        }
    }
}

fn argmax_f32(vals: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v.is_finite() && v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendPreference;
    use crate::engine::LoadedModel;
    use crate::metal::quantize_bf16_to_nvfp4_host;
    use danlu_ir::vram::{HardwareProbe, SyntheticHardwareProbe};
    use danlu_sched::voi::SpecTreeNode;
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0); // ignore: best-effort test cleanup
        }
    }

    struct StTensor<'a> {
        dtype: &'a str,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    struct StBuilder<'a> {
        tensors: BTreeMap<String, StTensor<'a>>,
        seed: u64,
    }

    impl<'a> StBuilder<'a> {
        fn new(seed: u64) -> Self {
            Self {
                tensors: BTreeMap::new(),
                seed,
            }
        }

        fn push_bf16(&mut self, name: String, shape: Vec<usize>, scale: f32) -> Vec<u16> {
            self.seed += 1;
            let n: usize = shape.iter().product();
            let (u16s, bytes) = bf16_bytes(n, self.seed, scale);
            self.tensors.insert(
                name,
                StTensor {
                    dtype: "BF16",
                    shape,
                    bytes,
                },
            );
            u16s
        }

        fn push_f32_const(&mut self, name: String, shape: Vec<usize>, val: f32) {
            let n: usize = shape.iter().product();
            self.tensors.insert(
                name,
                StTensor {
                    dtype: "F32",
                    shape,
                    bytes: f32_bytes(vec![val; n]),
                },
            );
        }

        fn push_gr(&mut self, prefix: &str, with_inj: bool, hc: usize, h: usize, lr: usize) {
            let sh = hc * h;
            self.push_f32_const(format!("{prefix}.hc_norm.weight"), vec![sh], 0.5);
            self.push_bf16(
                format!("{prefix}.input_mix_weight_down.weight"),
                vec![lr, sh],
                0.12,
            );
            self.push_bf16(
                format!("{prefix}.input_mix_weight_up.weight"),
                vec![sh, lr],
                0.12,
            );
            if with_inj {
                self.push_bf16(
                    format!("{prefix}.block_inject_weight.weight"),
                    vec![hc, sh],
                    0.12,
                );
            }
        }

        fn push_raw(&mut self, name: String, dtype: &'a str, shape: Vec<usize>, bytes: Vec<u8>) {
            self.tensors.insert(name, StTensor { dtype, shape, bytes });
        }
    }

    fn bf16_bytes(count: usize, seed: u64, scale: f32) -> (Vec<u16>, Vec<u8>) {
        let mut s = seed.wrapping_add(1);
        let mut u16s = Vec::with_capacity(count);
        let mut out = Vec::with_capacity(count * 2);
        for _ in 0..count {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((s >> 40) as u32) & 0xffff;
            let u = ((bits as f32) / 65535.0 - 0.5) * 2.0 * scale;
            let b = ((u.to_bits() + 0x7fff + ((u.to_bits() >> 16) & 1)) >> 16) as u16;
            u16s.push(b);
            out.extend_from_slice(&b.to_le_bytes());
        }
        (u16s, out)
    }

    fn f32_bytes(vals: Vec<f32>) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn write_safetensors(path: &Path, tensors: BTreeMap<String, StTensor<'_>>) {
        let mut offset = 0usize;
        let mut header_parts = Vec::with_capacity(tensors.len());
        let mut total_data = 0usize;
        for (name, t) in &tensors {
            let start = offset;
            let end = start + t.bytes.len();
            offset = end;
            total_data += t.bytes.len();
            header_parts.push(format!(
                "{}: {{\"dtype\": \"{}\", \"shape\": {:?}, \"data_offsets\": [{}, {}]}}",
                serde_json::to_string(name).unwrap(),
                t.dtype,
                t.shape,
                start,
                end
            ));
        }
        let mut header = format!("{{{}}}", header_parts.join(", "));
        while !header.len().is_multiple_of(8) {
            header.push(' ');
        }
        let header_len = header.len() as u64;
        let mut file_bytes = Vec::with_capacity(8 + header.len() + total_data);
        file_bytes.extend_from_slice(&header_len.to_le_bytes());
        file_bytes.extend_from_slice(header.as_bytes());
        for (_, t) in tensors {
            file_bytes.extend_from_slice(&t.bytes);
        }
        std::fs::write(path, file_bytes).unwrap();
    }

    fn build_mini_qwen4_dir(tag: &str) -> TempDirGuard {
        build_mini_qwen4_dir_with_mtp(tag, false)
    }

    fn build_mini_qwen4_dir_with_mtp(tag: &str, with_hf_mtp: bool) -> TempDirGuard {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "danlu_metal_qwen4_{tag}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = std::fs::remove_dir_all(&dir); // ignore: clean pre-existing path if any
        std::fs::create_dir_all(&dir).unwrap();

        let h = 128usize;
        let hc = 4usize;
        let lr = 32usize;
        let n_q = 4usize;
        let n_kv = 2usize;
        let hd = 64usize;
        let n_idx_q = 2usize;
        let n_idx_kv = 1usize;
        let idx_hd = 64usize;
        let gdn_qk = 2usize;
        let gdn_v = 4usize;
        let gdn_hd = 64usize;
        let gdn_d_tot = (2 * gdn_qk + gdn_v) * gdn_hd;
        let n_exp = 8usize;
        let moe_inter = 64usize;
        let shared_inter = 64usize;
        let vocab = 256usize;

        let cfg = format!(
            r#"{{
  "architectures": ["Qwen4MoeForConditionalGeneration"],
  "model_type": "qwen4_moe",
  "text_config": {{
    "model_type": "qwen4_moe_text",
    "vocab_size": {vocab},
    "hidden_size": {h},
    "num_hidden_layers": 2,
    "num_attention_heads": {n_q},
    "num_key_value_heads": {n_kv},
    "head_dim": {hd},
    "partial_rotary_factor": 0.5,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 4096,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "layer_types": ["linear_attention", "full_attention"],
    "hc_count": {hc},
    "hc_lowrank": {lr},
    "indexer_n_heads": {n_idx_q},
    "indexer_kv_heads": {n_idx_kv},
    "indexer_head_dim": {idx_hd},
    "indexer_compress_ratio": 4,
    "indexer_budget": 16,
    "linear_num_key_heads": {gdn_qk},
    "linear_num_value_heads": {gdn_v},
    "linear_key_head_dim": {gdn_hd},
    "linear_value_head_dim": {gdn_hd},
    "linear_conv_kernel_dim": 4,
    "num_experts": {n_exp},
    "num_experts_per_tok": 2,
    "moe_intermediate_size": {moe_inter},
    "shared_expert_intermediate_size": {shared_inter},
    "rope_parameters": {{"rope_theta": 1000000.0, "partial_rotary_factor": 0.5, "rope_type": "default"}}
  }},
  "tie_word_embeddings": false
}}"#
        );
        std::fs::write(dir.join("config.json"), cfg).unwrap();

        let mut vocab_map = serde_json::Map::new();
        vocab_map.insert("<unk>".into(), serde_json::json!(0));
        vocab_map.insert("<bos>".into(), serde_json::json!(1));
        vocab_map.insert("<eos>".into(), serde_json::json!(2));
        for tid in 3..vocab {
            let key = if tid < 29 {
                char::from(b'a' + (tid - 3) as u8).to_string()
            } else {
                format!("w_{tid}")
            };
            vocab_map.insert(key, serde_json::json!(tid));
        }
        let tok_json = serde_json::json!({
            "version": "1.0",
            "model": {
                "type": "BPE",
                "vocab": vocab_map,
                "merges": []
            },
            "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true},
                {"id": 1, "content": "<bos>", "special": true},
                {"id": 2, "content": "<eos>", "special": true}
            ]
        });
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_string_pretty(&tok_json).unwrap(),
        )
        .unwrap();

        let mut st = StBuilder::new(100);
        st.push_bf16("model.language_model.embed_tokens.weight".into(), vec![vocab, h], 0.2);
        st.push_bf16("lm_head.weight".into(), vec![vocab, h], 0.15);
        st.push_gr("model.language_model.hyper_connection_mixer", false, hc, h, lr);

        for l in 0..2 {
            let lp = format!("model.language_model.layers.{l}");
            st.push_gr(&format!("{lp}.attn_hyper_connection"), true, hc, h, lr);
            st.push_gr(&format!("{lp}.mlp_hyper_connection"), true, hc, h, lr);

            if l == 0 {
                let la = format!("{lp}.linear_attn");
                st.push_bf16(format!("{la}.in_proj_qkv.weight"), vec![gdn_d_tot, h], 0.1);
                st.push_bf16(format!("{la}.in_proj_z.weight"), vec![gdn_v * gdn_hd, h], 0.1);
                st.push_bf16(format!("{la}.in_proj_a.weight"), vec![gdn_v, h], 0.1);
                st.push_bf16(format!("{la}.in_proj_b.weight"), vec![gdn_v, h], 0.1);
                st.push_f32_const(format!("{la}.conv1d.weight"), vec![gdn_d_tot, 1, 4], 0.1);
                st.push_f32_const(format!("{la}.dt_bias"), vec![gdn_v], 0.05);
                st.push_f32_const(format!("{la}.A_log"), vec![gdn_v], -1.0);
                st.push_f32_const(format!("{la}.norm.weight"), vec![gdn_hd], 1.0);
                st.push_bf16(format!("{la}.out_proj.weight"), vec![h, gdn_v * gdn_hd], 0.1);
            } else {
                let sa = format!("{lp}.self_attn");
                st.push_bf16(format!("{sa}.q_proj.weight"), vec![n_q * hd * 2, h], 0.1);
                st.push_bf16(format!("{sa}.k_proj.weight"), vec![n_kv * hd, h], 0.1);
                st.push_bf16(format!("{sa}.v_proj.weight"), vec![n_kv * hd, h], 0.1);
                st.push_bf16(format!("{sa}.o_proj.weight"), vec![h, n_q * hd], 0.1);
                st.push_f32_const(format!("{sa}.q_norm.weight"), vec![hd], 0.0);
                st.push_f32_const(format!("{sa}.k_norm.weight"), vec![hd], 0.0);
                st.push_bf16(
                    format!("{sa}.indexer.index_qk_proj.weight"),
                    vec![(n_idx_q + n_idx_kv) * idx_hd, h],
                    0.1,
                );
                st.push_f32_const(format!("{sa}.indexer.q_layernorm.weight"), vec![idx_hd], 0.0);
                st.push_f32_const(format!("{sa}.indexer.k_layernorm.weight"), vec![idx_hd], 0.0);
            }

            st.push_bf16(format!("{lp}.mlp.gate.weight"), vec![n_exp, h], 0.15);
            st.push_bf16(format!("{lp}.mlp.shared_expert_gate.weight"), vec![1, h], 0.15);
            st.push_bf16(
                format!("{lp}.mlp.shared_expert.gate_proj.weight"),
                vec![shared_inter, h],
                0.1,
            );
            st.push_bf16(
                format!("{lp}.mlp.shared_expert.up_proj.weight"),
                vec![shared_inter, h],
                0.1,
            );
            st.push_bf16(
                format!("{lp}.mlp.shared_expert.down_proj.weight"),
                vec![h, shared_inter],
                0.1,
            );

            for e in 0..n_exp {
                let ep = format!("{lp}.mlp.experts.{e}");
                for (proj, rows, cols, s_off) in [
                    ("gate_proj", moe_inter, h, 1u64),
                    ("up_proj", moe_inter, h, 2u64),
                    ("down_proj", h, moe_inter, 3u64),
                ] {
                    let (raw, _) = bf16_bytes(rows * cols, 500 + e as u64 * 10 + s_off, 0.12);
                    let (packed, scales, scale2) =
                        quantize_bf16_to_nvfp4_host(&raw, rows, cols, false);
                    st.push_raw(
                        format!("{ep}.{proj}.weight"),
                        "U8",
                        vec![rows, cols / 2],
                        packed,
                    );
                    st.push_raw(
                        format!("{ep}.{proj}.weight_scale"),
                        "U8",
                        vec![rows, cols / 16],
                        scales,
                    );
                    st.push_raw(
                        format!("{ep}.{proj}.weight_scale_2"),
                        "F32",
                        vec![1],
                        scale2.to_le_bytes().to_vec(),
                    );
                }
            }
        }

        if with_hf_mtp {
            st.push_f32_const("mtp.pre_fc_norm_embedding.weight".into(), vec![h], -0.2);
            st.push_f32_const("mtp.pre_fc_norm_hidden.weight".into(), vec![hc * h], -0.1);
            st.push_bf16("mtp.fc_embedding.weight".into(), vec![h, h], 0.08);
            st.push_bf16("mtp.fc_hidden.weight".into(), vec![h, h], 0.08);
            st.push_gr("mtp.hyper_connection_mixer", false, hc, h, lr);
            st.push_gr("mtp.layers.0.attn_hyper_connection", true, hc, h, lr);
            st.push_gr("mtp.layers.0.mlp_hyper_connection", true, hc, h, lr);
            st.push_bf16("mtp.layers.0.self_attn.q_proj.weight".into(), vec![n_q * hd * 2, h], 0.1);
            st.push_bf16("mtp.layers.0.self_attn.k_proj.weight".into(), vec![n_kv * hd, h], 0.1);
            st.push_bf16("mtp.layers.0.self_attn.v_proj.weight".into(), vec![n_kv * hd, h], 0.1);
            st.push_bf16("mtp.layers.0.self_attn.o_proj.weight".into(), vec![h, n_q * hd], 0.1);
            st.push_f32_const("mtp.layers.0.self_attn.q_norm.weight".into(), vec![hd], 0.0);
            st.push_f32_const("mtp.layers.0.self_attn.k_norm.weight".into(), vec![hd], 0.0);
            st.push_bf16(
                "mtp.layers.0.self_attn.indexer.index_qk_proj.weight".into(),
                vec![(n_idx_q + n_idx_kv) * idx_hd, h],
                0.1,
            );
            st.push_f32_const("mtp.layers.0.self_attn.indexer.q_layernorm.weight".into(), vec![idx_hd], 0.0);
            st.push_f32_const("mtp.layers.0.self_attn.indexer.k_layernorm.weight".into(), vec![idx_hd], 0.0);
            st.push_bf16("mtp.layers.0.mlp.gate.weight".into(), vec![n_exp, h], 0.15);
            st.push_bf16("mtp.layers.0.mlp.shared_expert_gate.weight".into(), vec![1, h], 0.15);
            st.push_bf16(
                "mtp.layers.0.mlp.shared_expert.gate_proj.weight".into(),
                vec![shared_inter, h],
                0.1,
            );
            st.push_bf16(
                "mtp.layers.0.mlp.shared_expert.up_proj.weight".into(),
                vec![shared_inter, h],
                0.1,
            );
            st.push_bf16(
                "mtp.layers.0.mlp.shared_expert.down_proj.weight".into(),
                vec![h, shared_inter],
                0.1,
            );
            st.push_bf16(
                "mtp.layers.0.mlp.experts.gate_up_proj".into(),
                vec![n_exp, 2 * moe_inter, h],
                0.1,
            );
            st.push_bf16(
                "mtp.layers.0.mlp.experts.down_proj".into(),
                vec![n_exp, h, moe_inter],
                0.1,
            );
        }

        write_safetensors(&dir.join("model.safetensors"), st.tensors);
        TempDirGuard(dir)
    }

    #[test]
    fn qwen4_metal_engine_end_to_end_nvfp4_sparse_qsa_and_parity() {
        if danlu_quant::probe_metal_device(0).is_none() {
            return;
        }
        let model_dir = build_mini_qwen4_dir("e2e");
        let hw = SyntheticHardwareProbe::with_single_card(16, 32, (0, 0))
            .probe()
            .unwrap();

        let loaded = LoadedModel::open_path_with_backend(&model_dir.0, &hw, BackendPreference::Metal)
            .expect("LoadedModel should route mini qwen4_moe to Qwen4Metal");
        assert!(loaded.is_qwen4());
        assert!(loaded.is_metal());
        drop(loaded);

        let opts = Qwen4Options {
            device_ordinal: 0,
            max_seq_len: 256,
            dense_quant: DenseQuantMode::Nvfp4,
            draft_quant: DenseQuantMode::Bf16,
            gr_quant: DenseQuantMode::Fp8,
            lm_head_quant: DenseQuantMode::Bf16,
            kv_cache: KvCacheMode::Bf16,
            profile: true,
            ..Qwen4Options::default()
        };
        let mut engine = Qwen4MetalEngine::open(&model_dir.0, opts).expect("Qwen4MetalEngine::open");
        assert!(engine.vram_used_bytes() > 0);

        // 24 tokens exceeds indexer_budget=16 (4 blocks vs 6 closed blocks -> exercises sparse QSA).
        let prompt_ids: Vec<u32> = (0..24).map(|i| 3 + ((i * 7) % 26) as u32).collect();
        let (toks_full, stats_full) = engine
            .generate_greedy_mode(&prompt_ids, 12, false, true)
            .expect("FullLogits-KvBf16");
        assert_eq!(toks_full.len(), 12);
        assert!(stats_full.profile.is_some());
        assert!(stats_full.decode_tps > 0.0);

        let (toks_topk, _) = engine
            .generate_greedy_mode(&prompt_ids, 12, false, false)
            .expect("FastTopK-KvBf16");
        assert_eq!(
            toks_topk, toks_full,
            "FastTopK must match FullLogits greedy output on Qwen4MetalEngine"
        );

        let mut streamed = Vec::new();
        let (toks_stream, _) = engine
            .generate_stream(
                &prompt_ids,
                12,
                false,
                &SamplingParams::default(),
                None,
                None,
                |t| {
                    streamed.push(t);
                    true
                },
            )
            .expect("generate_stream greedy");
        assert_eq!(streamed, toks_full);
        assert_eq!(toks_stream, toks_full);

        engine
            .reconfigure_kv_cache(KvCacheMode::Int8)
            .expect("reconfigure_kv_cache Int8");
        let (toks_i8_a, stats_i8) = engine
            .generate_greedy_mode(&prompt_ids, 12, false, false)
            .expect("FastTopK-KvInt8 pass A");
        let (toks_i8_b, _) = engine
            .generate_greedy_mode(&prompt_ids, 12, false, false)
            .expect("FastTopK-KvInt8 pass B");
        assert_eq!(
            toks_i8_a, toks_i8_b,
            "FastTopK-KvInt8 must be deterministically repeatable"
        );
        assert!(stats_i8.profile.is_some());
        assert!(stats_i8.vram_used_bytes > 0);
    }

    #[test]
    fn qwen4_metal_suffix_spec_matches_plain_greedy_exact_tokens() {
        if danlu_quant::probe_metal_device(0).is_none() {
            return;
        }
        let model_dir = build_mini_qwen4_dir("suffix_spec");
        let opts = Qwen4Options {
            device_ordinal: 0,
            max_seq_len: 128,
            dense_quant: DenseQuantMode::Nvfp4,
            draft_quant: DenseQuantMode::Bf16,
            gr_quant: DenseQuantMode::Fp8,
            lm_head_quant: DenseQuantMode::Bf16,
            kv_cache: KvCacheMode::Bf16,
            profile: false,
            ..Qwen4Options::default()
        };
        let mut engine = Qwen4MetalEngine::open(&model_dir.0, opts).expect("Qwen4MetalEngine::open");

        let prompt = [3u32, 4, 5, 6, 3, 4, 5, 6, 3, 4, 5, 6];
        let greedy = SamplingParams::default();

        engine.reset().unwrap();
        engine.set_spec_enabled(false);
        let (plain_toks, _) = engine
            .generate_stream(&prompt, 20, false, &greedy, None, None, |_| true)
            .expect("generate_stream plain greedy");

        engine.reset().unwrap();
        engine.set_spec_enabled(true);
        let (spec_toks, _) = engine
            .generate_stream(&prompt, 20, false, &greedy, None, None, |_| true)
            .expect("generate_stream suffix spec");

        assert_eq!(plain_toks.len(), 20);
        assert_eq!(spec_toks, plain_toks);

        // Explicitly verify batched verify + spec snapshot/restore rollback parity.
        let verify_batch = [3u32, 7, 8, 9, 10, 11];
        engine.reset().unwrap();
        let mut snap = engine.state.alloc_spec_snapshot(&engine.ctx).unwrap();
        engine.state.snapshot_into(engine.seq_pos, &mut snap).unwrap();
        let batched = engine.verify_tokens_greedy(&verify_batch).unwrap();
        engine.seq_pos = engine.state.restore_from(&snap).unwrap();

        let mut step_by_step = Vec::with_capacity(verify_batch.len());
        for &tok in &verify_batch {
            step_by_step.push(engine.decode_step_greedy(tok).unwrap());
        }
        assert_eq!(batched, step_by_step);
    }

    enum TestGgufKv<'a> {
        U32(&'a str, u32),
        F32(&'a str, f32),
        Bool(&'a str, bool),
        Str(&'a str, &'a str),
        U32Array(&'a str, &'a [u32]),
        StrArray(&'a str, &'a [String]),
    }

    fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn write_test_gguf_file(
        path: &Path,
        kvs: &[TestGgufKv<'_>],
        tensors: &[(&str, u32, &[u64], &[u8])],
    ) {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

        for kv in kvs {
            match kv {
                TestGgufKv::U32(k, v) => {
                    write_gguf_str(&mut buf, k);
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                TestGgufKv::F32(k, v) => {
                    write_gguf_str(&mut buf, k);
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                TestGgufKv::Bool(k, v) => {
                    write_gguf_str(&mut buf, k);
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.push(u8::from(*v));
                }
                TestGgufKv::Str(k, v) => {
                    write_gguf_str(&mut buf, k);
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    write_gguf_str(&mut buf, v);
                }
                TestGgufKv::U32Array(k, vals) => {
                    write_gguf_str(&mut buf, k);
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
                    for v in *vals {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
                TestGgufKv::StrArray(k, vals) => {
                    write_gguf_str(&mut buf, k);
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
                    for v in *vals {
                        write_gguf_str(&mut buf, v);
                    }
                }
            }
        }

        let mut offset = 0usize;
        for &(name, ggml_type, ne, raw) in tensors {
            write_gguf_str(&mut buf, name);
            buf.extend_from_slice(&(ne.len() as u32).to_le_bytes());
            for &d in ne {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&ggml_type.to_le_bytes());
            buf.extend_from_slice(&(offset as u64).to_le_bytes());
            let padded = (raw.len() + 31) & !31;
            offset += padded;
        }
        let header_pad = ((buf.len() + 31) & !31) - buf.len();
        buf.resize(buf.len() + header_pad, 0);
        for &(_, _, _, raw) in tensors {
            buf.extend_from_slice(raw);
            let pad = ((raw.len() + 31) & !31) - raw.len();
            buf.resize(buf.len() + pad, 0);
        }
        std::fs::write(path, &buf).expect("write synthetic gguf");
    }

    #[test]
    fn qwen4exp_metal_gguf_ple_int4_nextn_and_dflash_parity() {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir_path = std::env::temp_dir().join(format!(
            "danlu_metal_qwen4_qwen4exp_gguf_{}_{}",
            std::process::id(),
            id
        ));
        let _ = std::fs::remove_dir_all(&dir_path); // ignore: clean pre-existing test directory
        std::fs::create_dir_all(&dir_path).unwrap();
        let dir = TempDirGuard(dir_path);
        let gguf_path = dir.0.join("qwen4exp_mini.gguf");

        let vocab = 64usize;
        let h = 128usize;
        let hc = 4usize;
        let lr = 1usize;
        let n_q = 4usize;
        let n_kv = 2usize;
        let hd = 64usize;
        let n_idx_q = 2usize;
        let n_idx_kv = 1usize;
        let idx_hd = 64usize;
        let gdn_qk = 2usize;
        let gdn_v = 4usize;
        let gdn_hd = 32usize;
        let gdn_d_tot = (2 * gdn_qk + gdn_v) * gdn_hd;
        let n_exp = 4usize;
        let moe_inter = 128usize;
        let shared_inter = 128usize;

        let tok_strings: Vec<String> = (0..vocab)
            .map(|tid| match tid {
                0 => "<unk>".into(),
                1 => "<bos>".into(),
                2 => "<eos>".into(),
                _ => format!("w_{tid}"),
            })
            .collect();

        let mk_bf16 = |elems: usize, seed: u64, scale: f32| -> Vec<u8> {
            let (vals, _) = bf16_bytes(elems, seed, scale);
            vals.iter().flat_map(|b| b.to_le_bytes()).collect()
        };
        let mk_f32 = |elems: usize, val: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(elems * 4);
            for _ in 0..elems {
                out.extend_from_slice(&val.to_le_bytes());
            }
            out
        };

        let mut owned: Vec<(String, u32, Vec<u64>, Vec<u8>)> = Vec::new();
        let mut push_t = |name: String, dt: u32, dims: Vec<u64>, data: Vec<u8>| {
            owned.push((name, dt, dims, data));
        };

        // GGUF type 30 = BF16, type 0 = F32, type 1 = F16.
        push_t("token_embd.weight".into(), 30, vec![h as u64, vocab as u64], mk_bf16(vocab * h, 11, 0.2));
        push_t("output.weight".into(), 30, vec![h as u64, vocab as u64], mk_bf16(vocab * h, 12, 0.15));
        push_t("output_hc_norm.weight".into(), 0, vec![(hc * h) as u64], mk_f32(hc * h, 1.0));
        push_t("output_hc_down.weight".into(), 30, vec![(hc * h) as u64, lr as u64], mk_bf16(lr * hc * h, 13, 0.1));
        push_t("output_hc_up.weight".into(), 30, vec![lr as u64, (hc * h) as u64], mk_bf16(hc * h * lr, 14, 0.1));

        for l in 0..2 {
            let blk = format!("blk.{l}");
            push_t(format!("{blk}.hc_attn_norm.weight"), 0, vec![(hc * h) as u64], mk_f32(hc * h, 1.0));
            push_t(
                format!("{blk}.hc_attn_down_inject.weight"),
                30,
                vec![(hc * h) as u64, (lr + hc) as u64],
                mk_bf16((lr + hc) * hc * h, 20 + l as u64, 0.1),
            );
            push_t(
                format!("{blk}.hc_attn_up.weight"),
                30,
                vec![lr as u64, (hc * h) as u64],
                mk_bf16(hc * h * lr, 30 + l as u64, 0.1),
            );
            push_t(format!("{blk}.hc_ffn_norm.weight"), 0, vec![(hc * h) as u64], mk_f32(hc * h, 1.0));
            push_t(
                format!("{blk}.hc_ffn_down_inject.weight"),
                30,
                vec![(hc * h) as u64, (lr + hc) as u64],
                mk_bf16((lr + hc) * hc * h, 40 + l as u64, 0.1),
            );
            push_t(
                format!("{blk}.hc_ffn_up.weight"),
                30,
                vec![lr as u64, (hc * h) as u64],
                mk_bf16(hc * h * lr, 50 + l as u64, 0.1),
            );

            if l == 0 {
                push_t(
                    format!("{blk}.attn_qkv_gate.weight"),
                    30,
                    vec![h as u64, (gdn_d_tot + gdn_v * gdn_hd) as u64],
                    mk_bf16((gdn_d_tot + gdn_v * gdn_hd) * h, 60, 0.1),
                );
                push_t(
                    format!("{blk}.ssm_beta_alpha.weight"),
                    30,
                    vec![h as u64, (2 * gdn_v) as u64],
                    mk_bf16(2 * gdn_v * h, 61, 0.1),
                );
                push_t(format!("{blk}.ssm_conv1d.weight"), 0, vec![4, gdn_d_tot as u64], mk_f32(4 * gdn_d_tot, 0.1));
                push_t(format!("{blk}.ssm_dt.bias"), 0, vec![gdn_v as u64], mk_f32(gdn_v, 0.05));
                push_t(format!("{blk}.ssm_a"), 0, vec![gdn_v as u64], mk_f32(gdn_v, -1.0));
                push_t(format!("{blk}.ssm_norm.weight"), 0, vec![gdn_hd as u64], mk_f32(gdn_hd, 1.0));
                push_t(format!("{blk}.ssm_out.weight"), 30, vec![(gdn_v * gdn_hd) as u64, h as u64], mk_bf16(h * gdn_v * gdn_hd, 62, 0.1));
            } else {
                push_t(format!("{blk}.attn_q.weight"), 30, vec![h as u64, (n_q * hd * 2) as u64], mk_bf16(n_q * hd * 2 * h, 70, 0.1));
                push_t(format!("{blk}.attn_k.weight"), 30, vec![h as u64, (n_kv * hd) as u64], mk_bf16(n_kv * hd * h, 71, 0.1));
                push_t(format!("{blk}.attn_v.weight"), 30, vec![h as u64, (n_kv * hd) as u64], mk_bf16(n_kv * hd * h, 72, 0.1));
                push_t(format!("{blk}.attn_output.weight"), 30, vec![(n_q * hd) as u64, h as u64], mk_bf16(h * n_q * hd, 73, 0.1));
                push_t(format!("{blk}.attn_q_norm.weight"), 0, vec![hd as u64], mk_f32(hd, 1.0));
                push_t(format!("{blk}.attn_k_norm.weight"), 0, vec![hd as u64], mk_f32(hd, 1.0));
                push_t(format!("{blk}.attn_indexer_qk.weight"), 30, vec![h as u64, ((n_idx_q + n_idx_kv) * idx_hd) as u64], mk_bf16((n_idx_q + n_idx_kv) * idx_hd * h, 74, 0.1));
                push_t(format!("{blk}.attn_indexer_q_norm.weight"), 0, vec![idx_hd as u64], mk_f32(idx_hd, 1.0));
                push_t(format!("{blk}.attn_indexer_k_norm.weight"), 0, vec![idx_hd as u64], mk_f32(idx_hd, 1.0));

                // PLE weights on layer 1 + external PLE table
                push_t(format!("{blk}.ple_key_proj.weight"), 30, vec![h as u64, (hc * h) as u64], mk_bf16(hc * h * h, 75, 0.1));
                push_t(format!("{blk}.ple_value_proj.weight"), 30, vec![h as u64, h as u64], mk_bf16(h * h, 76, 0.1));
                push_t(format!("{blk}.ple_conv1d.weight"), 0, vec![4, (hc * h) as u64], mk_f32(hc * h * 4, 0.05));
                push_t(format!("{blk}.ple_norm_key.weight"), 0, vec![(hc * h) as u64], mk_f32(hc * h, 1.0));
                push_t(format!("{blk}.ple_norm_query.weight"), 0, vec![(hc * h) as u64], mk_f32(hc * h, 1.0));
                push_t(format!("{blk}.ple_norm_conv.weight"), 0, vec![(hc * h) as u64], mk_f32(hc * h, 1.0));
            }

            push_t(format!("{blk}.ffn_gate_inp.weight"), 30, vec![h as u64, n_exp as u64], mk_bf16(n_exp * h, 80 + l as u64, 0.15));
            push_t(format!("{blk}.ffn_gate_inp_shexp.weight"), 30, vec![h as u64, 1], mk_bf16(h, 85 + l as u64, 0.15));
            push_t(format!("{blk}.ffn_gate_shexp.weight"), 30, vec![h as u64, shared_inter as u64], mk_bf16(shared_inter * h, 86 + l as u64, 0.1));
            push_t(format!("{blk}.ffn_up_shexp.weight"), 30, vec![h as u64, shared_inter as u64], mk_bf16(shared_inter * h, 87 + l as u64, 0.1));
            push_t(format!("{blk}.ffn_down_shexp.weight"), 30, vec![shared_inter as u64, h as u64], mk_bf16(h * shared_inter, 88 + l as u64, 0.1));

            push_t(format!("{blk}.ffn_gate_exps.weight"), 30, vec![h as u64, moe_inter as u64, n_exp as u64], mk_bf16(n_exp * moe_inter * h, 90 + l as u64, 0.08));
            push_t(format!("{blk}.ffn_up_exps.weight"), 30, vec![h as u64, moe_inter as u64, n_exp as u64], mk_bf16(n_exp * moe_inter * h, 95 + l as u64, 0.08));
            push_t(format!("{blk}.ffn_down_exps.weight"), 30, vec![moe_inter as u64, h as u64, n_exp as u64], mk_bf16(n_exp * h * moe_inter, 99 + l as u64, 0.08));
        }

        // Packed external PLE rows (32 rows x 128 F32 cols)
        let ple_rows = 32usize;
        let mut ple_raw = Vec::with_capacity(ple_rows * PLE_ROW_BYTES * 4);
        for r in 0..ple_rows {
            for c in 0..PLE_ROW_BYTES {
                let v = ((r * 5 + c) as f32 - 32.0) * 0.02;
                ple_raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        push_t("per_layer_token_embd.weight".into(), 0, vec![PLE_ROW_BYTES as u64, ple_rows as u64], ple_raw);

        // NextN MTP layer at blk.2.nextn.*
        push_t("blk.2.nextn.enorm.weight".into(), 0, vec![h as u64], mk_f32(h, 1.0));
        push_t("blk.2.nextn.hnorm.weight".into(), 0, vec![h as u64], mk_f32(h, 1.0));
        push_t("blk.2.nextn.eh_proj.weight".into(), 30, vec![(2 * h) as u64, h as u64], mk_bf16(h * 2 * h, 120, 0.1));
        push_t("blk.2.nextn.shared_head_norm.weight".into(), 0, vec![h as u64], mk_f32(h, 1.0));

        let ple_layer_flags = vec![1u32];
        let kvs = vec![
            TestGgufKv::Str("general.architecture", "qwen4exp"),
            TestGgufKv::U32("qwen4exp.block_count", 2),
            TestGgufKv::U32("qwen4exp.embedding_length", h as u32),
            TestGgufKv::U32("qwen4exp.vocab_size", vocab as u32),
            TestGgufKv::U32("qwen4exp.attention.head_count", n_q as u32),
            TestGgufKv::U32("qwen4exp.attention.head_count_kv", n_kv as u32),
            TestGgufKv::U32("qwen4exp.attention.key_length", hd as u32),
            TestGgufKv::U32("qwen4exp.full_attention_interval", 2),
            TestGgufKv::U32("qwen4exp.expert_count", n_exp as u32),
            TestGgufKv::U32("qwen4exp.expert_used_count", 2),
            TestGgufKv::U32("qwen4exp.expert_feed_forward_length", moe_inter as u32),
            TestGgufKv::U32("qwen4exp.expert_shared_feed_forward_length", shared_inter as u32),
            TestGgufKv::U32("qwen4exp.hyper_connection.count", hc as u32),
            TestGgufKv::U32("qwen4exp.hyper_connection.low_rank", lr as u32),
            TestGgufKv::U32("qwen4exp.attention.indexer.head_count", n_idx_q as u32),
            TestGgufKv::U32("qwen4exp.attention.indexer.head_count_kv", n_idx_kv as u32),
            TestGgufKv::U32("qwen4exp.attention.indexer.head_dim", idx_hd as u32),
            TestGgufKv::U32("qwen4exp.attention.indexer.compress_ratios", 4),
            TestGgufKv::U32("qwen4exp.attention.indexer.top_k", 16),
            TestGgufKv::F32("qwen4exp.attention.indexer.partial_rotary_factor", 0.5),
            TestGgufKv::U32("qwen4exp.ssm.conv_kernel", 4),
            TestGgufKv::U32("qwen4exp.ssm.state_size", gdn_hd as u32),
            TestGgufKv::U32("qwen4exp.ssm.group_count", gdn_qk as u32),
            TestGgufKv::U32("qwen4exp.ssm.time_step_rank", gdn_v as u32),
            TestGgufKv::U32("qwen4exp.ssm.inner_size", (gdn_v * gdn_hd) as u32),
            TestGgufKv::U32("qwen4exp.nextn_predict_layers", 1),
            TestGgufKv::U32Array("qwen4exp.ple.layers", &ple_layer_flags),
            TestGgufKv::Bool("qwen4exp.norm_topk_prob", true),
            TestGgufKv::U32("tokenizer.ggml.bos_token_id", 1),
            TestGgufKv::U32("tokenizer.ggml.eos_token_id", 2),
            TestGgufKv::StrArray("tokenizer.ggml.tokens", &tok_strings),
        ];

        let tensor_refs: Vec<(&str, u32, &[u64], &[u8])> = owned
            .iter()
            .map(|(n, dt, dims, bytes)| (n.as_str(), *dt, dims.as_slice(), bytes.as_slice()))
            .collect();
        write_test_gguf_file(&gguf_path, &kvs, &tensor_refs);

        let gguf = GgufArchive::open(&gguf_path).expect("open qwen4exp gguf");
        let ir = ModelConfig::from_gguf_kv(gguf.kv_metadata()).expect("parse qwen4exp IR");
        let dims = Qwen4Dims::from_model_config(&ir).expect("Qwen4Dims from qwen4exp");
        assert!(dims.is_qsa[1] && !dims.is_qsa[0]);

        let ext_int4 = super::open_external_ple_from_gguf(&gguf_path, &gguf, &dims, true)
            .expect("open external ple")
            .expect("per_layer_token_embd present");
        let ext_f32 = super::open_external_ple_from_gguf(&gguf_path, &gguf, &dims, false)
            .expect("open external ple f32")
            .expect("per_layer_token_embd present");
        let mut rids = vec![0u64; PLE_NGRAM_HEADS];
        let mut out_f32 = vec![0.0f32; PLE_NGRAM_HEADS * PLE_ROW_BYTES];
        let mut out_i4 = vec![0u8; PLE_NGRAM_HEADS * PLE_INT4_ROW_BYTES];
        ext_f32.reader.gather_tokens_f32(&[5], NgramHistory::new(2), &mut rids, &mut out_f32).unwrap();
        ext_int4.reader.gather_tokens_int4(&[5], NgramHistory::new(2), &mut rids, &mut out_i4).unwrap();
        let mut rec = [0.0f32; PLE_ROW_BYTES];
        let chunk = &out_i4[0..PLE_INT4_ROW_BYTES];
        let mut scales = [0u16; 4];
        for (i, s) in scales.iter_mut().enumerate() {
            *s = u16::from_le_bytes([chunk[i * 2], chunk[i * 2 + 1]]);
        }
        let mut qs = [0u8; PLE_ROW_BYTES / 2];
        qs.copy_from_slice(&chunk[8..]);
        decode_ple_row_int4(&PleInt4Row { scales, qs }, &mut rec);
        for (&orig, &dec) in out_f32[..PLE_ROW_BYTES].iter().zip(rec.iter()) {
            assert!((orig - dec).abs() < 0.25, "PLE int4 parity: {orig} vs {dec}");
        }

        if danlu_quant::probe_metal_device(0).is_none() {
            return;
        }
        let opts = Qwen4Options {
            device_ordinal: 0,
            max_seq_len: 128,
            dense_quant: DenseQuantMode::Bf16,
            draft_quant: DenseQuantMode::Bf16,
            gr_quant: DenseQuantMode::Bf16,
            lm_head_quant: DenseQuantMode::Bf16,
            kv_cache: KvCacheMode::Bf16,
            profile: false,
            ..Qwen4Options::default()
        };
        let mut engine = Qwen4MetalEngine::open(&gguf_path, opts).expect("Qwen4MetalEngine::open GGUF");
        assert!(engine.external_ple_store.is_some());
        assert!(engine.weights.nextn.is_some());

        let prompt = [3u32, 4, 5, 6, 3, 4, 5, 6];
        let greedy = SamplingParams::default();
        engine.reset().unwrap();
        engine.set_spec_enabled(false);
        let (plain_toks, _) = engine
            .generate_stream(&prompt, 8, false, &greedy, None, None, |_| true)
            .expect("plain decode on qwen4exp gguf");
        engine.reset().unwrap();
        engine.set_spec_enabled(true);
        let (spec_toks, _) = engine
            .generate_stream(&prompt, 8, false, &greedy, None, None, |_| true)
            .expect("spec decode on qwen4exp gguf");
        assert_eq!(plain_toks.len(), 8);
        assert_eq!(spec_toks, plain_toks);
    }

    #[test]
    fn qwen4_metal_tree_verify_commit_matches_sequential_greedy() {
        if danlu_quant::probe_metal_device(0).is_none() {
            return;
        }
        let model_dir = build_mini_qwen4_dir("tree_verify_commit");
        let opts = Qwen4Options {
            device_ordinal: 0,
            max_seq_len: 128,
            dense_quant: DenseQuantMode::Nvfp4,
            draft_quant: DenseQuantMode::Bf16,
            gr_quant: DenseQuantMode::Fp8,
            lm_head_quant: DenseQuantMode::Bf16,
            kv_cache: KvCacheMode::Bf16,
            profile: false,
            ..Qwen4Options::default()
        };
        let mut seq_engine =
            Qwen4MetalEngine::open(&model_dir.0, opts.clone()).expect("open seq engine");
        let mut tree_engine = Qwen4MetalEngine::open(&model_dir.0, opts).expect("open tree engine");

        let prompt = [3u32, 4, 5, 6, 7, 8, 9, 10];
        let p_seq = seq_engine.prefill(&prompt).expect("seq prefill");
        let p_tree = tree_engine.prefill(&prompt).expect("tree prefill");
        assert_eq!(p_seq, p_tree);

        // Build ground-truth sequential path starting from `p_seq`: d1, d2, tail...
        let t_d1 = p_seq;
        let t_d2 = seq_engine.decode_step_greedy(t_d1).expect("seq d1");
        let t_bonus = seq_engine.decode_step_greedy(t_d2).expect("seq d2");
        let wrong_child = (t_d2 + 1) % 32;
        let wrong_grand = (t_bonus + 1) % 32;

        // Branching tree:
        // 0: t_d1 (parent -1)
        // 1: wrong_child (parent 0)
        // 2: t_d2 (parent 0)         <- matches!
        // 3: wrong_grand (parent 2)  <- misses against t_bonus!
        // 4: 11 (parent 1)           <- sibling branch under wrong child
        let nodes = [
            SpecTreeNode::new(t_d1, -1, SpecDrafterSource::Suffix),
            SpecTreeNode::new(wrong_child, 0, SpecDrafterSource::Suffix),
            SpecTreeNode::new(t_d2, 0, SpecDrafterSource::Suffix),
            SpecTreeNode::new(wrong_grand, 2, SpecDrafterSource::Suffix),
            SpecTreeNode::new(11, 1, SpecDrafterSource::Suffix),
        ];
        let plan = SpecTreePlan::from_nodes(&nodes).expect("valid tree plan");
        let outcome = tree_engine
            .verify_and_commit_tree_greedy(&plan)
            .expect("verify_and_commit_tree_greedy");

        assert_eq!(outcome.accepted_node_path, vec![0, 2]);
        assert_eq!(outcome.committed_tokens, vec![t_d2, t_bonus]);
        assert_eq!(tree_engine.seq_pos, seq_engine.seq_pos);

        // Continuing plain decode from committed state must match seq_engine bitwise-identically!
        let mut next_prev = t_bonus;
        for step in 0..5 {
            let s_tok = seq_engine.decode_step_greedy(next_prev).expect("seq step");
            let t_tok = tree_engine.decode_step_greedy(next_prev).expect("tree step");
            assert_eq!(t_tok, s_tok, "post-commit step {step} diverged");
            next_prev = s_tok;
        }
    }

    #[test]
    fn qwen4_metal_hf_mtp_layer_loads_and_drafts_cleanly() {
        if danlu_quant::probe_metal_device(0).is_none() {
            return;
        }
        let dir = build_mini_qwen4_dir_with_mtp("hf_mtp", true);
        let opts = Qwen4Options {
            device_ordinal: 0,
            max_seq_len: 64,
            dense_quant: DenseQuantMode::Nvfp4,
            draft_quant: DenseQuantMode::Bf16,
            gr_quant: DenseQuantMode::Fp8,
            lm_head_quant: DenseQuantMode::Bf16,
            kv_cache: KvCacheMode::Bf16,
            profile: false,
            ..Qwen4Options::default()
        };
        let mut engine = Qwen4MetalEngine::open(&dir.0, opts).expect("open hf mtp engine");
        assert!(engine.has_full_mtp_drafter());
        let first = engine.prefill(&[3, 4, 5, 6]).expect("prefill");
        let drafted = engine.draft_nextn_tokens(first, 3).expect("draft_nextn_tokens");
        assert_eq!(drafted.len(), 3);
        let vocab = engine.dims.vocab_size;
        for &(tok, conf) in &drafted {
            assert!((tok as usize) < vocab);
            assert!(conf.is_finite() && conf > 0.0 && conf <= 1.0);
        }
    }

    #[test]
    fn qwen4_metal_grouped_gguf_moe_and_companion_dflash_parity() {
        if danlu_quant::probe_metal_device(0).is_none() {
            return;
        }
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir_path = std::env::temp_dir().join(format!(
            "danlu_metal_qwen4_grouped_gguf_{}_{}",
            std::process::id(),
            id
        ));
        let _ = std::fs::remove_dir_all(&dir_path); // ignore: clean pre-existing test directory
        std::fs::create_dir_all(dir_path.join("MTP")).unwrap();
        let dir = TempDirGuard(dir_path);
        let gguf_path = dir.0.join("qwen4_q8moe.gguf");
        let dflash_gguf = dir.0.join("MTP").join("dflash-Qwen4-Test-Q8_0.gguf");

        let vocab = 64usize;
        let h = 128usize;
        let hc = 4usize;
        let lr = 1usize;
        let n_q = 4usize;
        let n_kv = 2usize;
        let hd = 64usize;
        let n_idx_q = 2usize;
        let n_idx_kv = 1usize;
        let idx_hd = 64usize;
        let gdn_qk = 2usize;
        let gdn_v = 4usize;
        let gdn_hd = 32usize;
        let gdn_d_tot = (2 * gdn_qk + gdn_v) * gdn_hd;
        let n_exp = 6usize;
        let moe_inter = 128usize;
        let shared_inter = 128usize;

        let tok_strings: Vec<String> = (0..vocab)
            .map(|tid| match tid {
                0 => "<unk>".into(),
                1 => "<bos>".into(),
                2 => "<eos>".into(),
                _ => format!("w_{tid}"),
            })
            .collect();

        let mk_bf16 = |elems: usize, seed: u64, scale: f32| -> Vec<u8> {
            let (vals, _) = bf16_bytes(elems, seed, scale);
            let mut out = Vec::with_capacity(vals.len() * 2);
            for v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };
        let mk_f32 = |elems: usize, val: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(elems * 4);
            for _ in 0..elems {
                out.extend_from_slice(&val.to_le_bytes());
            }
            out
        };
        let mk_q8_0 = |rows: usize, cols: usize, seed: u64| -> Vec<u8> {
            assert_eq!(cols % 32, 0);
            let nb = rows * (cols / 32);
            let mut out = Vec::with_capacity(nb * 34);
            let d_bits = half::f16::from_f32(0.025).to_le_bytes();
            for b in 0..nb {
                out.extend_from_slice(&d_bits);
                for k in 0..32usize {
                    let q = (((b * 13 + k * 7 + seed as usize) % 15) as i8) - 7;
                    out.push(q as u8);
                }
            }
            out
        };

        let mut owned: Vec<(String, u32, Vec<u64>, Vec<u8>)> = Vec::new();
        let mut push_t = |name: String, dt: u32, ne: Vec<u64>, bytes: Vec<u8>| {
            owned.push((name, dt, ne, bytes));
        };
        push_t("token_embd.weight".into(), 30, vec![h as u64, vocab as u64], mk_bf16(vocab * h, 3, 0.2));
        push_t("output.weight".into(), 30, vec![h as u64, vocab as u64], mk_bf16(vocab * h, 4, 0.2));
        push_t("output_hc_norm.weight".into(), 0, vec![(hc * h) as u64], mk_f32(hc * h, 1.0));
        push_t("output_hc_down.weight".into(), 30, vec![(hc * h) as u64, lr as u64], mk_bf16(lr * hc * h, 13, 0.1));
        push_t("output_hc_up.weight".into(), 30, vec![lr as u64, (hc * h) as u64], mk_bf16(hc * h * lr, 14, 0.1));
        for l in 0..2usize {
            let blk = format!("blk.{l}");
            push_t(format!("{blk}.hc_attn_norm.weight"), 0, vec![(hc * h) as u64], mk_f32(hc * h, 1.0));
            push_t(
                format!("{blk}.hc_attn_down_inject.weight"),
                30,
                vec![(hc * h) as u64, (lr + hc) as u64],
                mk_bf16((lr + hc) * hc * h, 10 + l as u64, 0.08),
            );
            push_t(
                format!("{blk}.hc_attn_up.weight"),
                30,
                vec![lr as u64, (hc * h) as u64],
                mk_bf16(hc * h * lr, 20 + l as u64, 0.08),
            );
            push_t(format!("{blk}.hc_ffn_norm.weight"), 0, vec![(hc * h) as u64], mk_f32(hc * h, 1.0));
            push_t(
                format!("{blk}.hc_ffn_down_inject.weight"),
                30,
                vec![(hc * h) as u64, (lr + hc) as u64],
                mk_bf16((lr + hc) * hc * h, 30 + l as u64, 0.08),
            );
            push_t(
                format!("{blk}.hc_ffn_up.weight"),
                30,
                vec![lr as u64, (hc * h) as u64],
                mk_bf16(hc * h * lr, 40 + l as u64, 0.08),
            );
            if l == 0 {
                push_t(
                    format!("{blk}.attn_qkv_gate.weight"),
                    30,
                    vec![h as u64, (gdn_d_tot + gdn_v * gdn_hd) as u64],
                    mk_bf16((gdn_d_tot + gdn_v * gdn_hd) * h, 50, 0.08),
                );
                push_t(
                    format!("{blk}.ssm_beta_alpha.weight"),
                    30,
                    vec![h as u64, (2 * gdn_v) as u64],
                    mk_bf16(2 * gdn_v * h, 51, 0.08),
                );
                push_t(format!("{blk}.ssm_conv1d.weight"), 0, vec![4, gdn_d_tot as u64], mk_f32(4 * gdn_d_tot, 0.1));
                push_t(format!("{blk}.ssm_dt.bias"), 0, vec![gdn_v as u64], mk_f32(gdn_v, 0.05));
                push_t(format!("{blk}.ssm_a"), 0, vec![gdn_v as u64], mk_f32(gdn_v, -1.0));
                push_t(format!("{blk}.ssm_norm.weight"), 0, vec![gdn_hd as u64], mk_f32(gdn_hd, 1.0));
                push_t(format!("{blk}.ssm_out.weight"), 30, vec![(gdn_v * gdn_hd) as u64, h as u64], mk_bf16(h * gdn_v * gdn_hd, 52, 0.08));
            } else {
                push_t(format!("{blk}.attn_q.weight"), 30, vec![h as u64, (n_q * hd * 2) as u64], mk_bf16(n_q * hd * 2 * h, 60, 0.08));
                push_t(format!("{blk}.attn_k.weight"), 30, vec![h as u64, (n_kv * hd) as u64], mk_bf16(n_kv * hd * h, 61, 0.08));
                push_t(format!("{blk}.attn_v.weight"), 30, vec![h as u64, (n_kv * hd) as u64], mk_bf16(n_kv * hd * h, 62, 0.08));
                push_t(format!("{blk}.attn_output.weight"), 30, vec![(n_q * hd) as u64, h as u64], mk_bf16(h * n_q * hd, 63, 0.08));
                push_t(format!("{blk}.attn_q_norm.weight"), 0, vec![hd as u64], mk_f32(hd, 1.0));
                push_t(format!("{blk}.attn_k_norm.weight"), 0, vec![hd as u64], mk_f32(hd, 1.0));
                push_t(format!("{blk}.attn_indexer_qk.weight"), 30, vec![h as u64, ((n_idx_q + n_idx_kv) * idx_hd) as u64], mk_bf16((n_idx_q + n_idx_kv) * idx_hd * h, 64, 0.08));
                push_t(format!("{blk}.attn_indexer_q_norm.weight"), 0, vec![idx_hd as u64], mk_f32(idx_hd, 1.0));
                push_t(format!("{blk}.attn_indexer_k_norm.weight"), 0, vec![idx_hd as u64], mk_f32(idx_hd, 1.0));
            }
            push_t(format!("{blk}.ffn_gate_inp.weight"), 30, vec![h as u64, n_exp as u64], mk_bf16(n_exp * h, 69 + l as u64, 0.15));
            push_t(format!("{blk}.ffn_gate_inp_shexp.weight"), 30, vec![h as u64, 1], mk_bf16(h, 70 + l as u64, 0.1));
            push_t(format!("{blk}.ffn_gate_shexp.weight"), 30, vec![h as u64, shared_inter as u64], mk_bf16(shared_inter * h, 71 + l as u64, 0.08));
            push_t(format!("{blk}.ffn_up_shexp.weight"), 30, vec![h as u64, shared_inter as u64], mk_bf16(shared_inter * h, 72 + l as u64, 0.08));
            push_t(format!("{blk}.ffn_down_shexp.weight"), 30, vec![shared_inter as u64, h as u64], mk_bf16(h * shared_inter, 73 + l as u64, 0.08));

            // Native Q8_0 (ggml_type = 8) routed MoE experts exercising both T=1 and grouped T>1 paths.
            push_t(format!("{blk}.ffn_gate_exps.weight"), 8, vec![h as u64, moe_inter as u64, n_exp as u64], mk_q8_0(n_exp * moe_inter, h, 80 + l as u64));
            push_t(format!("{blk}.ffn_up_exps.weight"), 8, vec![h as u64, moe_inter as u64, n_exp as u64], mk_q8_0(n_exp * moe_inter, h, 85 + l as u64));
            push_t(format!("{blk}.ffn_down_exps.weight"), 8, vec![moe_inter as u64, h as u64, n_exp as u64], mk_q8_0(n_exp * h, moe_inter, 90 + l as u64));
        }

        let kvs = vec![
            TestGgufKv::Str("general.architecture", "qwen4exp"),
            TestGgufKv::U32("qwen4exp.block_count", 2),
            TestGgufKv::U32("qwen4exp.embedding_length", h as u32),
            TestGgufKv::U32("qwen4exp.vocab_size", vocab as u32),
            TestGgufKv::U32("qwen4exp.attention.head_count", n_q as u32),
            TestGgufKv::U32("qwen4exp.attention.head_count_kv", n_kv as u32),
            TestGgufKv::U32("qwen4exp.attention.key_length", hd as u32),
            TestGgufKv::U32("qwen4exp.full_attention_interval", 2),
            TestGgufKv::U32("qwen4exp.expert_count", n_exp as u32),
            TestGgufKv::U32("qwen4exp.expert_used_count", 2),
            TestGgufKv::U32("qwen4exp.expert_feed_forward_length", moe_inter as u32),
            TestGgufKv::U32("qwen4exp.expert_shared_feed_forward_length", shared_inter as u32),
            TestGgufKv::U32("qwen4exp.hyper_connection.count", hc as u32),
            TestGgufKv::U32("qwen4exp.hyper_connection.low_rank", lr as u32),
            TestGgufKv::U32("qwen4exp.attention.indexer.head_count", n_idx_q as u32),
            TestGgufKv::U32("qwen4exp.attention.indexer.head_count_kv", n_idx_kv as u32),
            TestGgufKv::U32("qwen4exp.attention.indexer.head_dim", idx_hd as u32),
            TestGgufKv::U32("qwen4exp.attention.indexer.compress_ratios", 4),
            TestGgufKv::U32("qwen4exp.attention.indexer.top_k", 16),
            TestGgufKv::F32("qwen4exp.attention.indexer.partial_rotary_factor", 0.5),
            TestGgufKv::U32("qwen4exp.ssm.conv_kernel", 4),
            TestGgufKv::U32("qwen4exp.ssm.state_size", gdn_hd as u32),
            TestGgufKv::U32("qwen4exp.ssm.group_count", gdn_qk as u32),
            TestGgufKv::U32("qwen4exp.ssm.time_step_rank", gdn_v as u32),
            TestGgufKv::U32("qwen4exp.ssm.inner_size", (gdn_v * gdn_hd) as u32),
            TestGgufKv::Bool("qwen4exp.norm_topk_prob", true),
            TestGgufKv::U32("tokenizer.ggml.bos_token_id", 1),
            TestGgufKv::U32("tokenizer.ggml.eos_token_id", 2),
            TestGgufKv::StrArray("tokenizer.ggml.tokens", &tok_strings),
        ];
        let tensor_refs: Vec<(&str, u32, &[u64], &[u8])> = owned
            .iter()
            .map(|(n, dt, ne, b)| (n.as_str(), *dt, ne.as_slice(), b.as_slice()))
            .collect();
        write_test_gguf_file(&gguf_path, &kvs, &tensor_refs);

        // Synthetic companion DFlash Q8_0 GGUF using Unsloth tensor aliases.
        let df_owned: Vec<(String, u32, Vec<u64>, Vec<u8>)> = vec![
            ("fc.weight".into(), 8, vec![(2 * h) as u64, h as u64], mk_q8_0(h, 2 * h, 1)),
            ("enc.output_norm.weight".into(), 0, vec![h as u64], mk_f32(h, 1.0)),
            ("output_norm.weight".into(), 0, vec![h as u64], mk_f32(h, 1.0)),
            ("blk.0.attn_norm.weight".into(), 0, vec![h as u64], mk_f32(h, 1.0)),
            ("blk.0.ffn_norm.weight".into(), 0, vec![h as u64], mk_f32(h, 1.0)),
            ("blk.0.attn_q.weight".into(), 8, vec![h as u64, h as u64], mk_q8_0(h, h, 2)),
            ("blk.0.attn_k.weight".into(), 8, vec![h as u64, 64], mk_q8_0(64, h, 3)),
            ("blk.0.attn_v.weight".into(), 8, vec![h as u64, 64], mk_q8_0(64, h, 4)),
            ("blk.0.attn_output.weight".into(), 8, vec![h as u64, h as u64], mk_q8_0(h, h, 5)),
            ("blk.0.attn_q_norm.weight".into(), 0, vec![32], mk_f32(32, 1.0)),
            ("blk.0.attn_k_norm.weight".into(), 0, vec![32], mk_f32(32, 1.0)),
            ("blk.0.ffn_gate.weight".into(), 8, vec![h as u64, h as u64], mk_q8_0(h, h, 6)),
            ("blk.0.ffn_up.weight".into(), 8, vec![h as u64, h as u64], mk_q8_0(h, h, 7)),
            ("blk.0.ffn_down.weight".into(), 8, vec![h as u64, h as u64], mk_q8_0(h, h, 8)),
        ];
        let df_layers = [0u32, 1u32];
        let df_kvs = vec![
            TestGgufKv::Str("general.architecture", "dflash"),
            TestGgufKv::U32("dflash.block_count", 1),
            TestGgufKv::U32("dflash.embedding_length", h as u32),
            TestGgufKv::U32("dflash.feed_forward_length", h as u32),
            TestGgufKv::U32("dflash.attention.head_count", 4),
            TestGgufKv::U32("dflash.attention.head_count_kv", 2),
            TestGgufKv::U32("dflash.attention.key_length", 32),
            TestGgufKv::U32("dflash.attention.sliding_window", 64),
            TestGgufKv::U32Array("dflash.target_layers", &df_layers),
            TestGgufKv::U32("dflash.block_size", 4),
            TestGgufKv::U32("tokenizer.ggml.mask_token_id", 63),
            TestGgufKv::Bool("dflash.attention.causal", true),
        ];
        let df_refs: Vec<(&str, u32, &[u64], &[u8])> = df_owned
            .iter()
            .map(|(n, dt, ne, b)| (n.as_str(), *dt, ne.as_slice(), b.as_slice()))
            .collect();
        write_test_gguf_file(&dflash_gguf, &df_kvs, &df_refs);

        let opts = Qwen4Options {
            device_ordinal: 0,
            max_seq_len: 128,
            dense_quant: DenseQuantMode::Bf16,
            draft_quant: DenseQuantMode::Fp8,
            gr_quant: DenseQuantMode::Bf16,
            lm_head_quant: DenseQuantMode::Bf16,
            kv_cache: KvCacheMode::Bf16,
            companion_mtp_path: Some(dflash_gguf),
            profile: false,
            ..Qwen4Options::default()
        };
        let mut seq_engine = Qwen4MetalEngine::open(&gguf_path, opts.clone()).expect("open seq");
        let mut grp_engine = Qwen4MetalEngine::open(&gguf_path, opts).expect("open grp");
        assert!(seq_engine.dflash.is_some());
        assert_eq!(seq_engine.dflash.as_ref().unwrap().mask_token_id(), 63);

        let t0 = seq_engine.prefill(&[3]).expect("seq prefill");
        assert!((t0 as usize) < vocab);
        let t1 = seq_engine.decode_step_greedy(t0).expect("seq d1");
        let t2 = seq_engine.decode_step_greedy(t1).expect("seq d2");
        let t3 = seq_engine.decode_step_greedy(t2).expect("seq d3");

        let t0_g = grp_engine.prefill(&[3]).expect("grp prefill");
        assert_eq!(t0_g, t0);
        let nodes = [
            SpecTreeNode::new(t0, -1, SpecDrafterSource::DFlash2),
            SpecTreeNode::new(t1, 0, SpecDrafterSource::DFlash2),
            SpecTreeNode::new(t2, 1, SpecDrafterSource::DFlash2),
        ];
        let plan = SpecTreePlan::from_nodes(&nodes).expect("chain plan");
        let outcome = grp_engine
            .verify_and_commit_tree_greedy(&plan)
            .expect("verify grouped q8_0 moe");
        assert_eq!(outcome.accepted_node_path, vec![0, 1, 2]);
        assert_eq!(outcome.committed_tokens, vec![t1, t2, t3]);

        let next_seq = seq_engine.decode_step_greedy(t3).expect("post seq");
        let next_grp = grp_engine.decode_step_greedy(t3).expect("post grp");
        assert_eq!(next_grp, next_seq);
    }

    #[test]
    fn qwen4_round3_hyperconn_multi_and_nvfp4_grouped_parity() {
        let Ok(ctx) = MetalContext::open(0) else {
            return;
        };
        let kernels = Qwen4MetalKernels::compile_and_load(&ctx).expect("compile qwen4 kernels");

        // Verify HyperConn T=1 high-occupancy and T=6 weight-shared kernels (BF16 and FP8).
        let t_cnt = 6usize;
        let h_dim = 128usize;
        let s_streams = 4usize;
        let sh_dim = s_streams * h_dim;
        let lowrank = 64usize;
        let with_inject = 1u32;
        let tot_rows = lowrank + s_streams;

        let xn_bf16: Vec<u16> = (0..(t_cnt * sh_dim))
            .map(|i| half::bf16::from_f32(((i % 19) as f32 - 9.0) * 0.1).to_bits())
            .collect();
        let dw_bf16: Vec<u16> = (0..(lowrank * sh_dim))
            .map(|i| half::bf16::from_f32(((i % 13) as f32 - 6.0) * 0.08).to_bits())
            .collect();
        let inj_bf16: Vec<u16> = (0..(s_streams * sh_dim))
            .map(|i| half::bf16::from_f32(((i % 11) as f32 - 5.0) * 0.07).to_bits())
            .collect();
        let up_bf16: Vec<u16> = (0..(h_dim * s_streams * lowrank))
            .map(|i| half::bf16::from_f32(((i % 17) as f32 - 8.0) * 0.06).to_bits())
            .collect();

        let (dw_fp8, ds_fp8) = quantize_bf16_to_fp8_host(&dw_bf16, lowrank, sh_dim);
        let (up_fp8, us_fp8) = quantize_bf16_to_fp8_host(&up_bf16, h_dim * s_streams, lowrank);

        let xn_buf = ctx.upload_pod(&xn_bf16).unwrap();
        let dw_bf_buf = ctx.upload_pod(&dw_bf16).unwrap();
        let inj_buf = ctx.upload_pod(&inj_bf16).unwrap();
        let up_bf_buf = ctx.upload_pod(&up_bf16).unwrap();
        let dw_fp8_buf = ctx.upload_pod(&dw_fp8).unwrap();
        let ds_fp8_buf = ctx.upload_pod(&ds_fp8).unwrap();
        let up_fp8_buf = ctx.upload_pod(&up_fp8).unwrap();
        let us_fp8_buf = ctx.upload_pod(&us_fp8).unwrap();

        let r_ref_buf = ctx.alloc_zeroed(t_cnt * lowrank * 2).unwrap();
        let inj_ref_buf = ctx.alloc_zeroed(t_cnt * s_streams * 4).unwrap();
        let x_ref_buf = ctx.alloc_zeroed(t_cnt * h_dim * 2).unwrap();
        let r_multi_buf = ctx.alloc_zeroed(t_cnt * lowrank * 2).unwrap();
        let inj_multi_buf = ctx.alloc_zeroed(t_cnt * s_streams * 4).unwrap();
        let x_multi_buf = ctx.alloc_zeroed(t_cnt * h_dim * 2).unwrap();
        let r_t1_buf = ctx.alloc_zeroed(lowrank * 2).unwrap();
        let inj_t1_buf = ctx.alloc_zeroed(s_streams * 4).unwrap();

        for is_fp8 in [false, true] {
            let down_p_multi = MslQwen4GrDownParams {
                t_count: t_cnt as u32,
                sh_dim: sh_dim as u32,
                lowrank: lowrank as u32,
                s_streams: s_streams as u32,
                with_inject,
                _pad0: 0,
            };
            let up_p = MslQwen4GrUpParams {
                t_count: t_cnt as u32,
                h_dim: h_dim as u32,
                lowrank: lowrank as u32,
                s_streams: s_streams as u32,
            };
            let down_p_t1 = MslQwen4GrDownParams {
                t_count: 1,
                sh_dim: sh_dim as u32,
                lowrank: lowrank as u32,
                s_streams: s_streams as u32,
                with_inject,
                _pad0: 0,
            };

            let mut cmd = ctx.command_buffer_unretained().unwrap();
            let mut enc = cmd.compute_encoder().unwrap();
            if is_fp8 {
                enc.set_pipeline(&kernels.gr_down_silu_inject_fp8_vec);
                enc.set_buffer(0, &xn_buf, 0);
                enc.set_buffer(1, &dw_fp8_buf, 0);
                enc.set_buffer(2, &ds_fp8_buf, 0);
                enc.set_buffer(3, &inj_buf, 0);
                enc.set_buffer(4, &r_ref_buf, 0);
                enc.set_buffer(5, &inj_ref_buf, 0);
                enc.set_bytes(6, &down_p_multi);
                enc.dispatch_threadgroups(MtlSize::grid_2d(tot_rows.div_ceil(8), t_cnt), tg_1d(256));

                enc.set_pipeline(&kernels.gr_down_silu_inject_fp8_multi);
                enc.set_buffer(0, &xn_buf, 0);
                enc.set_buffer(1, &dw_fp8_buf, 0);
                enc.set_buffer(2, &ds_fp8_buf, 0);
                enc.set_buffer(3, &inj_buf, 0);
                enc.set_buffer(4, &r_multi_buf, 0);
                enc.set_buffer(5, &inj_multi_buf, 0);
                enc.set_bytes(6, &down_p_multi);
                enc.dispatch_threadgroups(MtlSize::grid_1d(tot_rows.div_ceil(2)), tg_1d(256));

                enc.set_pipeline(&kernels.gr_down_silu_inject_fp8_t1);
                enc.set_buffer(0, &xn_buf, 0);
                enc.set_buffer(1, &dw_fp8_buf, 0);
                enc.set_buffer(2, &ds_fp8_buf, 0);
                enc.set_buffer(3, &inj_buf, 0);
                enc.set_buffer(4, &r_t1_buf, 0);
                enc.set_buffer(5, &inj_t1_buf, 0);
                enc.set_bytes(6, &down_p_t1);
                enc.dispatch_threadgroups(MtlSize::grid_2d(tot_rows.div_ceil(2), 1), tg_1d(256));
                enc.memory_barrier_buffers();

                enc.set_pipeline(&kernels.gr_up_mix_reduce_fp8_vec);
                enc.set_buffer(0, &xn_buf, 0);
                enc.set_buffer(1, &r_ref_buf, 0);
                enc.set_buffer(2, &up_fp8_buf, 0);
                enc.set_buffer(3, &us_fp8_buf, 0);
                enc.set_buffer(4, &x_ref_buf, 0);
                enc.set_bytes(5, &up_p);
                enc.dispatch_threadgroups(MtlSize::grid_2d(h_dim.div_ceil(8), t_cnt), tg_1d(256));

                enc.set_pipeline(&kernels.gr_up_mix_reduce_fp8_multi);
                enc.set_buffer(0, &xn_buf, 0);
                enc.set_buffer(1, &r_multi_buf, 0);
                enc.set_buffer(2, &up_fp8_buf, 0);
                enc.set_buffer(3, &us_fp8_buf, 0);
                enc.set_buffer(4, &x_multi_buf, 0);
                enc.set_bytes(5, &up_p);
                enc.dispatch_threadgroups(MtlSize::grid_1d(h_dim.div_ceil(8)), tg_1d(256));
            } else {
                enc.set_pipeline(&kernels.gr_down_silu_inject_bf16_vec);
                enc.set_buffer(0, &xn_buf, 0);
                enc.set_buffer(1, &dw_bf_buf, 0);
                enc.set_buffer(2, &inj_buf, 0);
                enc.set_buffer(3, &r_ref_buf, 0);
                enc.set_buffer(4, &inj_ref_buf, 0);
                enc.set_bytes(5, &down_p_multi);
                enc.dispatch_threadgroups(MtlSize::grid_2d(tot_rows.div_ceil(8), t_cnt), tg_1d(256));

                enc.set_pipeline(&kernels.gr_down_silu_inject_bf16_multi);
                enc.set_buffer(0, &xn_buf, 0);
                enc.set_buffer(1, &dw_bf_buf, 0);
                enc.set_buffer(2, &inj_buf, 0);
                enc.set_buffer(3, &r_multi_buf, 0);
                enc.set_buffer(4, &inj_multi_buf, 0);
                enc.set_bytes(5, &down_p_multi);
                enc.dispatch_threadgroups(MtlSize::grid_1d(tot_rows.div_ceil(2)), tg_1d(256));

                enc.set_pipeline(&kernels.gr_down_silu_inject_bf16_t1);
                enc.set_buffer(0, &xn_buf, 0);
                enc.set_buffer(1, &dw_bf_buf, 0);
                enc.set_buffer(2, &inj_buf, 0);
                enc.set_buffer(3, &r_t1_buf, 0);
                enc.set_buffer(4, &inj_t1_buf, 0);
                enc.set_bytes(5, &down_p_t1);
                enc.dispatch_threadgroups(MtlSize::grid_2d(tot_rows.div_ceil(2), 1), tg_1d(256));
                enc.memory_barrier_buffers();

                enc.set_pipeline(&kernels.gr_up_mix_reduce_bf16_vec);
                enc.set_buffer(0, &xn_buf, 0);
                enc.set_buffer(1, &r_ref_buf, 0);
                enc.set_buffer(2, &up_bf_buf, 0);
                enc.set_buffer(3, &x_ref_buf, 0);
                enc.set_bytes(4, &up_p);
                enc.dispatch_threadgroups(MtlSize::grid_2d(h_dim.div_ceil(8), t_cnt), tg_1d(256));

                enc.set_pipeline(&kernels.gr_up_mix_reduce_bf16_multi);
                enc.set_buffer(0, &xn_buf, 0);
                enc.set_buffer(1, &r_multi_buf, 0);
                enc.set_buffer(2, &up_bf_buf, 0);
                enc.set_buffer(3, &x_multi_buf, 0);
                enc.set_bytes(4, &up_p);
                enc.dispatch_threadgroups(MtlSize::grid_1d(h_dim.div_ceil(8)), tg_1d(256));
            }
            enc.end();
            cmd.commit_and_wait().unwrap();

            let mut r_ref = vec![0u16; t_cnt * lowrank];
            let mut r_mul = vec![0u16; t_cnt * lowrank];
            let mut r_t1 = vec![0u16; lowrank];
            let mut inj_ref = vec![0.0f32; t_cnt * s_streams];
            let mut inj_mul = vec![0.0f32; t_cnt * s_streams];
            let mut inj_t1 = vec![0.0f32; s_streams];
            let mut x_ref = vec![0u16; t_cnt * h_dim];
            let mut x_mul = vec![0u16; t_cnt * h_dim];
            r_ref_buf.read_pod(0, &mut r_ref).unwrap();
            r_multi_buf.read_pod(0, &mut r_mul).unwrap();
            r_t1_buf.read_pod(0, &mut r_t1).unwrap();
            inj_ref_buf.read_pod(0, &mut inj_ref).unwrap();
            inj_multi_buf.read_pod(0, &mut inj_mul).unwrap();
            inj_t1_buf.read_pod(0, &mut inj_t1).unwrap();
            x_ref_buf.read_pod(0, &mut x_ref).unwrap();
            x_multi_buf.read_pod(0, &mut x_mul).unwrap();

            for i in 0..r_ref.len() {
                let d = (half::bf16::from_bits(r_ref[i]).to_f32()
                    - half::bf16::from_bits(r_mul[i]).to_f32())
                .abs();
                assert!(d < 1e-3, "gr_down multi mismatch idx {i} (fp8={is_fp8}): {d}");
            }
            for i in 0..lowrank {
                let d = (half::bf16::from_bits(r_ref[i]).to_f32()
                    - half::bf16::from_bits(r_t1[i]).to_f32())
                .abs();
                assert!(d < 1e-3, "gr_down t1 mismatch idx {i} (fp8={is_fp8}): {d}");
            }
            for i in 0..inj_ref.len() {
                assert!((inj_ref[i] - inj_mul[i]).abs() < 1e-4);
            }
            for i in 0..s_streams {
                assert!((inj_ref[i] - inj_t1[i]).abs() < 1e-4);
            }
            for i in 0..x_ref.len() {
                let d = (half::bf16::from_bits(x_ref[i]).to_f32()
                    - half::bf16::from_bits(x_mul[i]).to_f32())
                .abs();
                assert!(d < 1e-3, "gr_up multi mismatch idx {i} (fp8={is_fp8}): {d}");
            }
        }

        // Verify grouped NVFP4 MoE (T=6, overlapping active experts) against ungrouped baseline + T=1 nr16.
        let num_exp = 4usize;
        let top_k = 2usize;
        let tk_total = t_cnt * top_k;
        let h_moe = 64usize;
        let inter_moe = 48usize;
        let x_moe: Vec<u16> = (0..(t_cnt * h_moe))
            .map(|i| half::bf16::from_f32(((i % 15) as f32 - 7.0) * 0.12).to_bits())
            .collect();
        let topk_ids: Vec<u32> = vec![0, 2, 2, 1, 0, 3, 1, 2, 0, 1, 3, 0];
        let topk_weights: Vec<f32> = (0..tk_total).map(|i| 0.35 + (i % 3) as f32 * 0.2).collect();

        let half_h = h_moe / 2;
        let blk_h = h_moe / 16;
        let half_i = inter_moe / 2;
        let blk_i = inter_moe / 16;
        let mut gu_packed = vec![0u8; num_exp * 2 * inter_moe * half_h];
        let mut gu_scales = vec![0u8; num_exp * 2 * inter_moe * blk_h];
        let mut g_sc2 = vec![0.0f32; num_exp];
        let mut u_sc2 = vec![0.0f32; num_exp];
        let mut dn_packed = vec![0u8; num_exp * h_moe * half_i];
        let mut dn_scales = vec![0u8; num_exp * h_moe * blk_i];
        let mut d_sc2 = vec![0.0f32; num_exp];
        for e in 0..num_exp {
            let gu_raw: Vec<u16> = (0..(2 * inter_moe * h_moe))
                .map(|i| half::bf16::from_f32((((e * 17 + i) % 13) as f32 - 6.0) * 0.1).to_bits())
                .collect();
            let (g_p, g_s, gs2) = quantize_bf16_to_nvfp4_host(
                &gu_raw[0..inter_moe * h_moe],
                inter_moe,
                h_moe,
                false,
            );
            let (u_p, u_s, us2) = quantize_bf16_to_nvfp4_host(
                &gu_raw[inter_moe * h_moe..],
                inter_moe,
                h_moe,
                false,
            );
            let p_off = e * 2 * inter_moe * half_h;
            let s_off = e * 2 * inter_moe * blk_h;
            gu_packed[p_off..p_off + inter_moe * half_h].copy_from_slice(&g_p);
            gu_packed[p_off + inter_moe * half_h..p_off + 2 * inter_moe * half_h]
                .copy_from_slice(&u_p);
            gu_scales[s_off..s_off + inter_moe * blk_h].copy_from_slice(&g_s);
            gu_scales[s_off + inter_moe * blk_h..s_off + 2 * inter_moe * blk_h]
                .copy_from_slice(&u_s);
            g_sc2[e] = gs2;
            u_sc2[e] = us2;

            let dn_raw: Vec<u16> = (0..(h_moe * inter_moe))
                .map(|i| half::bf16::from_f32((((e * 23 + i) % 11) as f32 - 5.0) * 0.1).to_bits())
                .collect();
            let (dp, ds, ds2) = quantize_bf16_to_nvfp4_host(&dn_raw, h_moe, inter_moe, false);
            dn_packed[e * h_moe * half_i..(e + 1) * h_moe * half_i].copy_from_slice(&dp);
            dn_scales[e * h_moe * blk_i..(e + 1) * h_moe * blk_i].copy_from_slice(&ds);
            d_sc2[e] = ds2;
        }

        let x_moe_buf = ctx.upload_pod(&x_moe).unwrap();
        let ids_buf = ctx.upload_pod(&topk_ids).unwrap();
        let wts_buf = ctx.upload_pod(&topk_weights).unwrap();
        let gu_p_buf = ctx.upload_pod(&gu_packed).unwrap();
        let gu_s_buf = ctx.upload_pod(&gu_scales).unwrap();
        let g2_buf = ctx.upload_pod(&g_sc2).unwrap();
        let u2_buf = ctx.upload_pod(&u_sc2).unwrap();
        let dn_p_buf = ctx.upload_pod(&dn_packed).unwrap();
        let dn_s_buf = ctx.upload_pod(&dn_scales).unwrap();
        let d2_buf = ctx.upload_pod(&d_sc2).unwrap();

        let grp_eids = ctx.alloc_zeroed(num_exp * 4).unwrap();
        let grp_offs = ctx.alloc_zeroed((num_exp + 1) * 4).unwrap();
        let grp_slots = ctx.alloc_zeroed(tk_total * 4).unwrap();
        let moe_h_ref = ctx.alloc_zeroed(tk_total * inter_moe * 2).unwrap();
        let moe_h_grp = ctx.alloc_zeroed(tk_total * inter_moe * 2).unwrap();
        let y_ref_buf = ctx.alloc_zeroed(tk_total * h_moe * 4).unwrap();
        let y_grp_buf = ctx.alloc_zeroed(tk_total * h_moe * 4).unwrap();
        let moe_h_nr16 = ctx.alloc_zeroed(top_k * inter_moe * 2).unwrap();
        let y_nr16_buf = ctx.alloc_zeroed(top_k * h_moe * 4).unwrap();

        let ffn_p = MslMoeFfnParams {
            t_count: t_cnt as u32,
            top_k: top_k as u32,
            h_dim: h_moe as u32,
            inter_dim: inter_moe as u32,
            act_kind: 0,
            _pad0: 0,
        };
        let route_p = MslMoeRouteParams {
            t_count: t_cnt as u32,
            num_experts: num_exp as u32,
            top_k: top_k as u32,
            h_dim: h_moe as u32,
            norm_topk_prob: 1,
            has_shared_gate: 0,
        };
        let grp_p = MslGgufGroupedMoeParams {
            num_active_experts: num_exp as u32,
            t_count: t_cnt as u32,
            top_k: top_k as u32,
            h_dim: h_moe as u32,
            inter_dim: inter_moe as u32,
            act_kind: 0,
        };
        let ffn_t1_p = MslMoeFfnParams {
            t_count: 1,
            top_k: top_k as u32,
            h_dim: h_moe as u32,
            inter_dim: inter_moe as u32,
            act_kind: 0,
            _pad0: 0,
        };

        let mut cmd = ctx.command_buffer_unretained().unwrap();
        let mut enc = cmd.compute_encoder().unwrap();
        enc.set_pipeline(&kernels.unified.moe_up_act_nvfp4);
        enc.set_buffer(0, &x_moe_buf, 0);
        enc.set_buffer(1, &ids_buf, 0);
        enc.set_buffer(2, &gu_p_buf, 0);
        enc.set_buffer(3, &gu_s_buf, 0);
        enc.set_buffer(4, &g2_buf, 0);
        enc.set_buffer(5, &u2_buf, 0);
        enc.set_buffer(6, &moe_h_ref, 0);
        enc.set_bytes(7, &ffn_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(inter_moe.div_ceil(8), tk_total), tg_1d(256));
        enc.memory_barrier_buffers();

        enc.set_pipeline(&kernels.unified.moe_down_combine_nvfp4);
        enc.set_buffer(0, &moe_h_ref, 0);
        enc.set_buffer(1, &ids_buf, 0);
        enc.set_buffer(2, &wts_buf, 0);
        enc.set_buffer(3, &dn_p_buf, 0);
        enc.set_buffer(4, &dn_s_buf, 0);
        enc.set_buffer(5, &d2_buf, 0);
        enc.set_buffer(6, &y_ref_buf, 0);
        enc.set_bytes(7, &ffn_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(h_moe.div_ceil(8), tk_total), tg_1d(256));

        enc.set_pipeline(&kernels.unified.moe_group_active_experts);
        enc.set_buffer(0, &ids_buf, 0);
        enc.set_buffer(1, &grp_eids, 0);
        enc.set_buffer(2, &grp_offs, 0);
        enc.set_buffer(3, &grp_slots, 0);
        enc.set_bytes(4, &route_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(1), tg_1d(256));
        enc.memory_barrier_buffers();

        enc.set_pipeline(&kernels.moe_up_act_nvfp4_grouped);
        enc.set_buffer(0, &x_moe_buf, 0);
        enc.set_buffer(1, &grp_eids, 0);
        enc.set_buffer(2, &grp_offs, 0);
        enc.set_buffer(3, &grp_slots, 0);
        enc.set_buffer(4, &gu_p_buf, 0);
        enc.set_buffer(5, &gu_s_buf, 0);
        enc.set_buffer(6, &g2_buf, 0);
        enc.set_buffer(7, &u2_buf, 0);
        enc.set_buffer(8, &moe_h_grp, 0);
        enc.set_bytes(9, &grp_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(inter_moe.div_ceil(8), num_exp), tg_1d(256));
        enc.memory_barrier_buffers();

        enc.set_pipeline(&kernels.moe_down_combine_nvfp4_grouped);
        enc.set_buffer(0, &moe_h_grp, 0);
        enc.set_buffer(1, &grp_eids, 0);
        enc.set_buffer(2, &grp_offs, 0);
        enc.set_buffer(3, &grp_slots, 0);
        enc.set_buffer(4, &wts_buf, 0);
        enc.set_buffer(5, &dn_p_buf, 0);
        enc.set_buffer(6, &dn_s_buf, 0);
        enc.set_buffer(7, &d2_buf, 0);
        enc.set_buffer(8, &y_grp_buf, 0);
        enc.set_bytes(9, &grp_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(h_moe.div_ceil(16), num_exp), tg_1d(256));

        enc.set_pipeline(&kernels.unified.moe_up_act_nvfp4_nr16);
        enc.set_buffer(0, &x_moe_buf, 0);
        enc.set_buffer(1, &ids_buf, 0);
        enc.set_buffer(2, &gu_p_buf, 0);
        enc.set_buffer(3, &gu_s_buf, 0);
        enc.set_buffer(4, &g2_buf, 0);
        enc.set_buffer(5, &u2_buf, 0);
        enc.set_buffer(6, &moe_h_nr16, 0);
        enc.set_bytes(7, &ffn_t1_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(inter_moe.div_ceil(16), top_k), tg_1d(256));
        enc.memory_barrier_buffers();

        enc.set_pipeline(&kernels.unified.moe_down_combine_nvfp4_nr16);
        enc.set_buffer(0, &moe_h_nr16, 0);
        enc.set_buffer(1, &ids_buf, 0);
        enc.set_buffer(2, &wts_buf, 0);
        enc.set_buffer(3, &dn_p_buf, 0);
        enc.set_buffer(4, &dn_s_buf, 0);
        enc.set_buffer(5, &d2_buf, 0);
        enc.set_buffer(6, &y_nr16_buf, 0);
        enc.set_bytes(7, &ffn_t1_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(h_moe.div_ceil(16), top_k), tg_1d(256));
        enc.end();
        cmd.commit_and_wait().unwrap();

        let mut y_ref = vec![0.0f32; tk_total * h_moe];
        let mut y_grp = vec![0.0f32; tk_total * h_moe];
        let mut y_nr16 = vec![0.0f32; top_k * h_moe];
        y_ref_buf.read_pod(0, &mut y_ref).unwrap();
        y_grp_buf.read_pod(0, &mut y_grp).unwrap();
        y_nr16_buf.read_pod(0, &mut y_nr16).unwrap();

        for i in 0..y_ref.len() {
            let d = (y_ref[i] - y_grp[i]).abs();
            assert!(d < 1e-4, "nvfp4 grouped mismatch idx {i}: {d}");
        }
        for i in 0..y_nr16.len() {
            let d = (y_ref[i] - y_nr16[i]).abs();
            assert!(d < 1e-4, "nvfp4 nr16 mismatch idx {i}: {d}");
        }
    }
}

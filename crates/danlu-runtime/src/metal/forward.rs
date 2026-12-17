use crate::engine::RuntimeError;
use crate::loop_guard::{GuardAction, LoopGuard};
use crate::metal::dflash2::{
    MetalDFlash2Module, MetalDFlashSourcePaths, load_metal_dflash2_if_present,
    resolve_metal_dflash_paths,
};
use crate::metal::qwen4::is_dflash_gguf_path;
use crate::metal::weights::MetalLayerWeights;
use crate::metal::{
    MetalExperts, MetalFfnWeights, MetalGatedPair, MetalGgufExpertFormat, MetalKernels,
    MetalLinear, MetalMoeWeights, MetalMtpEagleHead, MetalTokenMixerWeights, MetalUnifiedWeights,
    load_metal_unified_weights, resolve_auto_quant_metal,
};
use crate::qwen4::{DenseQuantMode, Qwen4Profile, Qwen4RunStats};
use crate::sampling::{
    SamplingParams, TopKAdjustedOutcome, sample_logits, sample_logits_with_bias,
    sample_topk_candidates, sample_topk_candidates_with_adjustments,
};
use crate::suffix_spec::SuffixDrafter;
use crate::unified::forward::decode_guard_piece;
use crate::unified::kv_cache::{CachePriority, SlotPageTable, UNIFIED_KV_PAGE_TOKENS};
use crate::unified::{
    UnifiedKvCacheMode, UnifiedOptions, estimate_kv_cache_bytes_for_mode,
};
use danlu_ir::model::{ActivationKind, LayerKind, ModelConfig};
use danlu_quant::msl::{
    MslAttnParams, MslEmbedParams, MslExl3GatedParams, MslExl3LinearParams, MslExl3MoeParams,
    MslGgufGroupedMoeParams, MslLinearParams, MslLmHeadParams, MslMlaAppendParams, MslMlaParams,
    MslMlaPrefillParams, MslMoeFfnParams, MslMoeReduceParams, MslMoeRouteParams, MslNormParams,
    MslQkNormRopeParams, MslQkNormRopeTqParams, MslQuestParams, MslQuestSelectParams,
    MslQwen4GdnConvParams, MslQwen4GdnFrontendParams, MslQwen4GdnOutNormParams, MslQwen4GdnRecParams,
    MslQwen4GdnRingCommitParams, MslQwen4GdnRingVerifyParams, MslSdpa2PassParams, MslSoftcapParams,
    MslSpecVerifyParams, MslSplitKReduceParams, MslTqAttnParams, MslTreeAttnParams,
    build_msl_qwen4_module,
};
use danlu_quant::{
    MetalBuffer, MetalComputeEncoder, MetalContext, MetalEncodeQosGuard, MetalLibrary,
    MetalPipeline, MetalResidencyGuard, MtlSize, QuantError, TQ_SINK_TOKENS, TQ_WINDOW_TOKENS,
    TensorSource, Tokenizer,
};
use danlu_sched::spec::{AdaptiveDraftConfig, AdaptiveDraftPolicy, SplitMix64};
use danlu_sched::voi::{
    BayesianCeilingReport, BayesianVoiArbiter, MAX_SPEC_TREE_NODES, SpecDrafterSource,
    SpecTreeCandidate, SpecTreePlan,
};
use danlu_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, MaskResult, TokenBitmask};
use half::bf16;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub const METAL_T_CHUNK: usize = 64;
pub const METAL_LOGITS_CHUNK: usize = 8;
pub const METAL_TOPK_CANDIDATES: usize = 128;
pub const METAL_TOPK_PARTS_CAP: usize = 512;
pub const METAL_REPLAY_SSM_CAP: usize = 16;
pub const METAL_SDPA_MAX_SPLITS: usize = 64;
pub const METAL_QUEST_MAX_PAGES: usize = 4096;
pub const METAL_QUEST_MAX_TOPK: usize = 256;

pub struct MetalPagedKvLayer {
    pub k_pool: MetalBuffer,
    pub v_pool: MetalBuffer,
    pub k_scales: Option<MetalBuffer>,
    pub v_scales: Option<MetalBuffer>,
    pub ov_k: Option<MetalBuffer>,
    pub ov_v: Option<MetalBuffer>,
    pub ov_tags: Option<MetalBuffer>,
    pub ov_slot_tag_bytes: usize,
    pub swa_k_ring: Option<MetalBuffer>,
    pub swa_v_ring: Option<MetalBuffer>,
    pub swa_ring_cap: usize,
    pub swa_slot_bytes: usize,
    pub mla_latent: Option<MetalBuffer>,
    pub mla_seq_cap: usize,
    pub mla_slot_bytes: usize,
    pub quest_k_min: Option<MetalBuffer>,
    pub quest_k_max: Option<MetalBuffer>,
    pub quest_slot_bytes: usize,
}

pub struct MetalPagedKvPool {
    pub layers: Vec<MetalPagedKvLayer>,
    pub kv_mode: UnifiedKvCacheMode,
    pub page_table_all: MetalBuffer,
    pub max_slots: usize,
    pub slot_pt_stride_u32: usize,
    pub max_pages_per_slot: usize,
    pub total_bytes: usize,
}

impl MetalPagedKvPool {
    pub fn allocate(
        ctx: &MetalContext,
        cfg: &ModelConfig,
        total_pages: usize,
        max_slots: usize,
        max_pages_per_slot: usize,
        kv_mode: UnifiedKvCacheMode,
    ) -> Result<Self, QuantError> {
        let effective_mode = kv_mode.resolve_for_config(cfg);
        let mut layers = Vec::with_capacity(cfg.kv_layer_count());
        let mut total_bytes = 0usize;
        let ov_tokens = TQ_SINK_TOKENS + TQ_WINDOW_TOKENS;
        let max_seq_cap = max_pages_per_slot * UNIFIED_KV_PAGE_TOKENS;

        for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
            if matches!(kind, LayerKind::GatedDeltaNet { .. }) {
                continue;
            }
            if cfg.is_kv_shared_layer(l) {
                let k_pool = ctx.alloc_zeroed(16)?;
                let v_pool = ctx.alloc_zeroed(16)?;
                total_bytes += 32;
                layers.push(MetalPagedKvLayer {
                    k_pool,
                    v_pool,
                    k_scales: None,
                    v_scales: None,
                    ov_k: None,
                    ov_v: None,
                    ov_tags: None,
                    ov_slot_tag_bytes: 0,
                    swa_k_ring: None,
                    swa_v_ring: None,
                    swa_ring_cap: 0,
                    swa_slot_bytes: 0,
                    mla_latent: None,
                    mla_seq_cap: 0,
                    mla_slot_bytes: 0,
                    quest_k_min: None,
                    quest_k_max: None,
                    quest_slot_bytes: 0,
                });
                continue;
            }
            if let Some(ref mla_cfg) = cfg.mla {
                let k_pool = ctx.alloc_zeroed(16)?;
                let v_pool = ctx.alloc_zeroed(16)?;
                let stride = (mla_cfg.kv_lora_rank + mla_cfg.qk_rope_head_dim) as usize;
                let mla_slot_bytes = max_seq_cap * stride * 2;
                let mla_latent = ctx.alloc_zeroed(max_slots * mla_slot_bytes)?;
                total_bytes += 32 + mla_latent.bytes;
                layers.push(MetalPagedKvLayer {
                    k_pool,
                    v_pool,
                    k_scales: None,
                    v_scales: None,
                    ov_k: None,
                    ov_v: None,
                    ov_tags: None,
                    ov_slot_tag_bytes: 0,
                    swa_k_ring: None,
                    swa_v_ring: None,
                    swa_ring_cap: 0,
                    swa_slot_bytes: 0,
                    mla_latent: Some(mla_latent),
                    mla_seq_cap: max_seq_cap,
                    mla_slot_bytes,
                    quest_k_min: None,
                    quest_k_max: None,
                    quest_slot_bytes: 0,
                });
                continue;
            }
            let spec = cfg.layer_attn_spec(l);
            let per_page_vecs = (spec.num_kv_heads as usize) * UNIFIED_KV_PAGE_TOKENS;
            let total_vecs = total_pages * per_page_vecs;
            if let Some(bits) = effective_mode.tq_bits() {
                let words = (spec.head_dim as usize / 32) * (bits as usize);
                let pool_bytes = total_vecs * words * 4;
                let scale_bytes = total_vecs * 2;
                let ov_kv_bytes =
                    max_slots * ov_tokens * (spec.num_kv_heads as usize) * (spec.head_dim as usize) * 2;
                let ov_slot_tag_bytes = ov_tokens * (spec.num_kv_heads as usize) * 2 * 4;
                let ov_tag_bytes = max_slots * ov_slot_tag_bytes;

                let k_pool = ctx.alloc_zeroed(pool_bytes)?;
                let v_pool = ctx.alloc_zeroed(pool_bytes)?;
                let k_scales = ctx.alloc_zeroed(scale_bytes)?;
                let v_scales = ctx.alloc_zeroed(scale_bytes)?;
                let ov_k = ctx.alloc_zeroed(ov_kv_bytes)?;
                let ov_v = ctx.alloc_zeroed(ov_kv_bytes)?;
                let ov_tags = ctx.alloc(ov_tag_bytes)?;
                ov_tags.fill_bytes(0, ov_tag_bytes, 0xFF)?;

                total_bytes += pool_bytes * 2 + scale_bytes * 2 + ov_kv_bytes * 2 + ov_tag_bytes;
                layers.push(MetalPagedKvLayer {
                    k_pool,
                    v_pool,
                    k_scales: Some(k_scales),
                    v_scales: Some(v_scales),
                    ov_k: Some(ov_k),
                    ov_v: Some(ov_v),
                    ov_tags: Some(ov_tags),
                    ov_slot_tag_bytes,
                    swa_k_ring: None,
                    swa_v_ring: None,
                    swa_ring_cap: 0,
                    swa_slot_bytes: 0,
                    mla_latent: None,
                    mla_seq_cap: 0,
                    mla_slot_bytes: 0,
                    quest_k_min: None,
                    quest_k_max: None,
                    quest_slot_bytes: 0,
                });
            } else if let Some(win) = spec.sliding_window
                && win > 0
                && !matches!(
                    std::env::var("DANLU_METAL_SWA_RING").ok()
                        .as_deref()
                        .map(str::trim),
                    Some("0" | "false" | "FALSE" | "off" | "OFF")
                )
            {
                let swa_ring_cap = (win as usize) + METAL_REPLAY_SSM_CAP;
                let swa_slot_bytes =
                    swa_ring_cap * (spec.num_kv_heads as usize) * (spec.head_dim as usize) * 2;
                let swa_k_ring = ctx.alloc_zeroed(max_slots * swa_slot_bytes)?;
                let swa_v_ring = ctx.alloc_zeroed(max_slots * swa_slot_bytes)?;
                let k_pool = ctx.alloc_zeroed(16)?;
                let v_pool = ctx.alloc_zeroed(16)?;
                total_bytes += swa_k_ring.bytes + swa_v_ring.bytes + 32;
                layers.push(MetalPagedKvLayer {
                    k_pool,
                    v_pool,
                    k_scales: None,
                    v_scales: None,
                    ov_k: None,
                    ov_v: None,
                    ov_tags: None,
                    ov_slot_tag_bytes: 0,
                    swa_k_ring: Some(swa_k_ring),
                    swa_v_ring: Some(swa_v_ring),
                    swa_ring_cap,
                    swa_slot_bytes,
                    mla_latent: None,
                    mla_seq_cap: 0,
                    mla_slot_bytes: 0,
                    quest_k_min: None,
                    quest_k_max: None,
                    quest_slot_bytes: 0,
                });
            } else {
                let pool_bytes = total_vecs * (spec.head_dim as usize) * 2;
                let k_pool = ctx.alloc_zeroed(pool_bytes)?;
                let v_pool = ctx.alloc_zeroed(pool_bytes)?;
                total_bytes += pool_bytes * 2;
                let (quest_k_min, quest_k_max, quest_slot_bytes) = if cfg.layer_kinds.len() >= 2 {
                    let q_slot_bytes = max_pages_per_slot
                        * (spec.num_kv_heads as usize)
                        * (spec.head_dim as usize)
                        * 2;
                    let qk_min = ctx.alloc_zeroed(max_slots * q_slot_bytes)?;
                    let qk_max = ctx.alloc_zeroed(max_slots * q_slot_bytes)?;
                    total_bytes += qk_min.bytes + qk_max.bytes;
                    (Some(qk_min), Some(qk_max), q_slot_bytes)
                } else {
                    (None, None, 0)
                };
                layers.push(MetalPagedKvLayer {
                    k_pool,
                    v_pool,
                    k_scales: None,
                    v_scales: None,
                    ov_k: None,
                    ov_v: None,
                    ov_tags: None,
                    ov_slot_tag_bytes: 0,
                    swa_k_ring: None,
                    swa_v_ring: None,
                    swa_ring_cap: 0,
                    swa_slot_bytes: 0,
                    mla_latent: None,
                    mla_seq_cap: 0,
                    mla_slot_bytes: 0,
                    quest_k_min,
                    quest_k_max,
                    quest_slot_bytes,
                });
            }
        }

        let slot_pt_stride_u32 = max_pages_per_slot.next_multiple_of(64);
        let pt_total_bytes = max_slots * slot_pt_stride_u32 * 4;
        let page_table_all = ctx.alloc_zeroed(pt_total_bytes)?;
        total_bytes += page_table_all.bytes;

        Ok(Self {
            layers,
            kv_mode: effective_mode,
            page_table_all,
            max_slots,
            slot_pt_stride_u32,
            max_pages_per_slot,
            total_bytes,
        })
    }

    pub fn slot_pt_offset_bytes(&self, slot: usize) -> usize {
        slot * self.slot_pt_stride_u32 * 4
    }

    pub fn invalidate_slot_overlay(&self, slot: usize) -> Result<(), QuantError> {
        for lay in &self.layers {
            if let Some(ref tags) = lay.ov_tags {
                let off = slot * lay.ov_slot_tag_bytes;
                tags.fill_bytes(off, lay.ov_slot_tag_bytes, 0xFF)?;
            }
        }
        Ok(())
    }

    pub fn sync_slot_page_table(&self, slot: usize, pages: &[u32]) -> Result<(), QuantError> {
        if slot >= self.max_slots {
            return Err(QuantError::OutOfBounds(format!(
                "slot {slot} out of page table range {}",
                self.max_slots
            )));
        }
        if pages.len() > self.slot_pt_stride_u32 {
            return Err(QuantError::OutOfBounds(format!(
                "pages len {} exceeds slot stride {}",
                pages.len(),
                self.slot_pt_stride_u32
            )));
        }
        if pages.is_empty() {
            return Ok(());
        }
        self.page_table_all
            .write_pod(self.slot_pt_offset_bytes(slot), pages)
    }
}

pub struct MetalGdnKernels {
    _lib: Arc<MetalLibrary>,
    pub conv4_silu: MetalPipeline,
    pub conv_verify_bf16: MetalPipeline,
    pub fused_frontend_bf16: MetalPipeline,
    pub recurrent_fp32: MetalPipeline,
    pub recurrent_fp32_prenorm: MetalPipeline,
    pub recurrent_fp32_prenorm_vec4: MetalPipeline,
    pub tree_wy_verify_fp32: MetalPipeline,
    pub ring_commit_fp32: MetalPipeline,
    pub conv_ring_commit_bf16: MetalPipeline,
    pub out_norm_silu: MetalPipeline,
}

impl MetalGdnKernels {
    pub fn compile_and_load(ctx: &Arc<MetalContext>) -> Result<Self, QuantError> {
        let src = build_msl_qwen4_module();
        let archive = crate::metal::open_module_binary_archive(ctx, "msl_gdn", &src);
        let lib = ctx.compile_library(&src)?;
        let a = archive.as_deref();
        let out = Self {
            conv4_silu: lib.pipeline_cached("qwen4_gdn_conv4_silu", a)?,
            conv_verify_bf16: lib.pipeline_cached("qwen4_gdn_conv_verify_bf16", a)?,
            fused_frontend_bf16: lib.pipeline_cached("qwen4_gdn_fused_frontend_bf16", a)?,
            recurrent_fp32: lib.pipeline_cached("qwen4_gdn_recurrent_fp32", a)?,
            recurrent_fp32_prenorm: lib.pipeline_cached("qwen4_gdn_recurrent_fp32_prenorm", a)?,
            recurrent_fp32_prenorm_vec4: lib
                .pipeline_cached("qwen4_gdn_recurrent_fp32_prenorm_vec4", a)?,
            tree_wy_verify_fp32: lib.pipeline_cached("qwen4_gdn_tree_wy_verify_fp32", a)?,
            ring_commit_fp32: lib.pipeline_cached("qwen4_gdn_ring_commit_fp32", a)?,
            conv_ring_commit_bf16: lib.pipeline_cached("qwen4_gdn_conv_ring_commit_bf16", a)?,
            out_norm_silu: lib.pipeline_cached("qwen4_gdn_out_norm_silu", a)?,
            _lib: lib,
        };
        if let Some(arch) = archive.as_ref()
            && arch.cache_misses() > 0
            && let Err(err) = arch.flush()
        {
            eprintln!("danlu: warning: failed to persist Metal GDN pipeline cache: {err}");
        }
        Ok(out)
    }
}

pub struct MetalGdnLayerState {
    pub conv_state: MetalBuffer,
    pub s_state: MetalBuffer,
    pub ring_qkv: MetalBuffer,
    pub ring_qkv_raw: MetalBuffer,
    pub ring_decay: MetalBuffer,
    pub ring_beta: MetalBuffer,
}

pub struct MetalGdnSlotState {
    pub layers: Vec<MetalGdnLayerState>,
}

pub struct MetalGdnSlotSnapshot {
    pub layers: Vec<MetalGdnLayerState>,
}

fn copy_gdn_layer_states(
    dst: &[MetalGdnLayerState],
    src: &[MetalGdnLayerState],
) -> Result<(), RuntimeError> {
    if dst.len() != src.len() {
        return Err(RuntimeError::StateError(format!(
            "GDN snapshot layer count mismatch: dst={} != src={}",
            dst.len(),
            src.len()
        )));
    }
    for (dst_l, src_l) in dst.iter().zip(src.iter()) {
        dst_l.conv_state.copy_from(&src_l.conv_state)?;
        dst_l.s_state.copy_from(&src_l.s_state)?;
    }
    Ok(())
}

pub struct MetalGdnStatePool {
    pub slots: Vec<MetalGdnSlotState>,
    pub total_bytes: usize,
}

impl MetalGdnStatePool {
    pub fn estimate_total_bytes(cfg: &ModelConfig, max_slots: usize) -> usize {
        let mut per_slot = 0usize;
        for &kind in &cfg.layer_kinds {
            if let LayerKind::GatedDeltaNet {
                qk_heads,
                value_heads,
                state_dim,
                conv_width,
            } = kind
            {
                let conv_channels = ((2 * qk_heads + value_heads) * state_dim) as usize;
                let conv_elems = (conv_width as usize) * conv_channels;
                let s_elems = (value_heads as usize) * (state_dim as usize) * (state_dim as usize);
                let ring_bytes = METAL_REPLAY_SSM_CAP * conv_channels * 2 * 2
                    + METAL_REPLAY_SSM_CAP * (value_heads as usize) * 4 * 2;
                per_slot += conv_elems * 2 + s_elems * 4 + ring_bytes;
            }
        }
        per_slot * max_slots
    }

    pub fn allocate(
        ctx: &MetalContext,
        cfg: &ModelConfig,
        max_slots: usize,
    ) -> Result<Self, QuantError> {
        if cfg.gdn_layer_count() == 0 {
            return Ok(Self {
                slots: Vec::new(),
                total_bytes: 0,
            });
        }
        let mut slots = Vec::with_capacity(max_slots);
        let mut total_bytes = 0usize;
        for _ in 0..max_slots {
            let mut layers = Vec::with_capacity(cfg.gdn_layer_count());
            for &kind in &cfg.layer_kinds {
                if let LayerKind::GatedDeltaNet {
                    qk_heads,
                    value_heads,
                    state_dim,
                    conv_width,
                } = kind
                {
                    let conv_channels = ((2 * qk_heads + value_heads) * state_dim) as usize;
                    let conv_bytes = (conv_width as usize) * conv_channels * 2;
                    let s_bytes =
                        (value_heads as usize) * (state_dim as usize) * (state_dim as usize) * 4;
                    let ring_qkv_bytes = METAL_REPLAY_SSM_CAP * conv_channels * 2;
                    let ring_db_bytes = METAL_REPLAY_SSM_CAP * (value_heads as usize) * 4;
                    let conv_state = ctx.alloc_zeroed(conv_bytes)?;
                    let s_state = ctx.alloc_zeroed(s_bytes)?;
                    let ring_qkv = ctx.alloc_zeroed(ring_qkv_bytes)?;
                    let ring_qkv_raw = ctx.alloc_zeroed(ring_qkv_bytes)?;
                    let ring_decay = ctx.alloc_zeroed(ring_db_bytes)?;
                    let ring_beta = ctx.alloc_zeroed(ring_db_bytes)?;
                    total_bytes += conv_state.bytes
                        + s_state.bytes
                        + ring_qkv.bytes
                        + ring_qkv_raw.bytes
                        + ring_decay.bytes
                        + ring_beta.bytes;
                    layers.push(MetalGdnLayerState {
                        conv_state,
                        s_state,
                        ring_qkv,
                        ring_qkv_raw,
                        ring_decay,
                        ring_beta,
                    });
                }
            }
            slots.push(MetalGdnSlotState { layers });
        }
        Ok(Self { slots, total_bytes })
    }

    pub fn reset_slot(&self, slot: usize) -> Result<(), RuntimeError> {
        if self.slots.is_empty() {
            return Ok(());
        }
        let slot_st = self.slots.get(slot).ok_or_else(|| {
            RuntimeError::InvalidPlan(format!(
                "GDN state slot {slot} >= {}",
                self.slots.len()
            ))
        })?;
        for layer in &slot_st.layers {
            layer.conv_state.zero_fill();
            layer.s_state.zero_fill();
        }
        Ok(())
    }

    pub fn alloc_slot_snapshot(
        &self,
        ctx: &MetalContext,
        slot: usize,
    ) -> Result<MetalGdnSlotSnapshot, RuntimeError> {
        if self.slots.is_empty() {
            return Ok(MetalGdnSlotSnapshot { layers: Vec::new() });
        }
        let slot_st = self.slots.get(slot).ok_or_else(|| {
            RuntimeError::InvalidPlan(format!(
                "GDN state slot {slot} >= {}",
                self.slots.len()
            ))
        })?;
        let mut layers = Vec::with_capacity(slot_st.layers.len());
        for layer in &slot_st.layers {
            let conv_state = ctx.alloc_zeroed(layer.conv_state.bytes)?;
            let s_state = ctx.alloc_zeroed(layer.s_state.bytes)?;
            let ring_qkv = ctx.alloc_zeroed(16)?;
            let ring_qkv_raw = ctx.alloc_zeroed(16)?;
            let ring_decay = ctx.alloc_zeroed(16)?;
            let ring_beta = ctx.alloc_zeroed(16)?;
            layers.push(MetalGdnLayerState {
                conv_state,
                s_state,
                ring_qkv,
                ring_qkv_raw,
                ring_decay,
                ring_beta,
            });
        }
        Ok(MetalGdnSlotSnapshot { layers })
    }

    pub fn snapshot_slot(
        &self,
        slot: usize,
        dst: &MetalGdnSlotSnapshot,
    ) -> Result<(), RuntimeError> {
        if self.slots.is_empty() {
            return Ok(());
        }
        let slot_st = self.slots.get(slot).ok_or_else(|| {
            RuntimeError::InvalidPlan(format!(
                "GDN state slot {slot} >= {}",
                self.slots.len()
            ))
        })?;
        copy_gdn_layer_states(&dst.layers, &slot_st.layers)
    }

    pub fn restore_slot(
        &self,
        slot: usize,
        src: &MetalGdnSlotSnapshot,
    ) -> Result<(), RuntimeError> {
        if self.slots.is_empty() {
            return Ok(());
        }
        let slot_st = self.slots.get(slot).ok_or_else(|| {
            RuntimeError::InvalidPlan(format!(
                "GDN state slot {slot} >= {}",
                self.slots.len()
            ))
        })?;
        copy_gdn_layer_states(&slot_st.layers, &src.layers)
    }
}

pub struct MetalScratch {
    pub dummy: MetalBuffer,
    pub tok_dev: MetalBuffer,
    pub batch_slots_dev: MetalBuffer,
    pub batch_pos_dev: MetalBuffer,
    pub x_res: MetalBuffer,
    pub x_norm: MetalBuffer,
    pub x_had: MetalBuffer,
    pub q_buf: MetalBuffer,
    pub q_gate_buf: MetalBuffer,
    pub k_buf: MetalBuffer,
    pub v_buf: MetalBuffer,
    pub attn_out: MetalBuffer,
    pub attn_splitk_o: MetalBuffer,
    pub attn_splitk_m: MetalBuffer,
    pub attn_splitk_l: MetalBuffer,
    pub mla_q_absorbed: MetalBuffer,
    pub mla_q_rope: MetalBuffer,
    pub mla_out_latent: MetalBuffer,
    pub quest_page_scores: MetalBuffer,
    pub quest_selected_pages: MetalBuffer,
    pub gdn_qkv: MetalBuffer,
    pub gdn_z: MetalBuffer,
    pub gdn_a: MetalBuffer,
    pub gdn_b: MetalBuffer,
    pub gdn_decay: MetalBuffer,
    pub gdn_beta: MetalBuffer,
    pub gdn_y: MetalBuffer,
    pub branch_out: MetalBuffer,
    pub parallel_h: MetalBuffer,
    pub router_in: MetalBuffer,
    pub ffn_h: MetalBuffer,
    pub router_logits: MetalBuffer,
    pub topk_ids: MetalBuffer,
    pub topk_weights: MetalBuffer,
    pub shared_scale: MetalBuffer,
    pub moe_h: MetalBuffer,
    pub shared_y: MetalBuffer,
    pub y_accum: MetalBuffer,
    pub moe_group_expert_ids: MetalBuffer,
    pub moe_group_offsets: MetalBuffer,
    pub moe_group_slots: MetalBuffer,
    pub exl3_x_rot: MetalBuffer,
    pub exl3_x_rot_b: MetalBuffer,
    pub exl3_x_rot_c: MetalBuffer,
    pub exl3_part_a: MetalBuffer,
    pub exl3_part_b: MetalBuffer,
    pub exl3_down_blk_sum: MetalBuffer,
    pub exl3_pair_sum: MetalBuffer,
    pub exl3_moe_x_rot: MetalBuffer,
    pub exl3_moe_raw: MetalBuffer,
    pub lm_topk_part_scores: MetalBuffer,
    pub lm_topk_part_ids: MetalBuffer,
    pub lm_topk_out_scores: MetalBuffer,
    pub lm_topk_out_ids: MetalBuffer,
    pub lm_logits_dev: MetalBuffer,
    pub spec_draft_toks_dev: MetalBuffer,
    pub spec_draft_probs_dev: MetalBuffer,
    pub spec_u_accept_dev: MetalBuffer,
    pub spec_u_sample_dev: MetalBuffer,
    pub spec_out_accepted_dev: MetalBuffer,
    pub spec_out_tokens_dev: MetalBuffer,
    pub total_bytes: usize,
}

impl MetalScratch {
    pub fn allocate(
        ctx: &MetalContext,
        cfg: &ModelConfig,
        max_ffn_cols: usize,
    ) -> Result<Self, QuantError> {
        let _ = max_ffn_cols;
        let t = METAL_T_CHUNK;
        let hidden = cfg.hidden_size as usize;
        let mut max_q_dim = 1usize;
        let mut max_kv_dim = 1usize;
        let mut max_num_heads = 1usize;
        let mut max_head_dim = 1usize;
        let mut max_gdn_conv_ch = 0usize;
        let mut max_gdn_v_dim = 0usize;
        let mut max_gdn_v_heads = 0usize;
        for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
            if let LayerKind::GatedDeltaNet {
                qk_heads,
                value_heads,
                state_dim,
                ..
            } = kind
            {
                let conv_ch = ((2 * qk_heads + value_heads) * state_dim) as usize;
                let v_dim = (value_heads * state_dim) as usize;
                max_gdn_conv_ch = max_gdn_conv_ch.max(conv_ch);
                max_gdn_v_dim = max_gdn_v_dim.max(v_dim);
                max_gdn_v_heads = max_gdn_v_heads.max(value_heads as usize);
            } else {
                let spec = cfg.layer_attn_spec(l);
                let qd = if let Some(ref mla_cfg) = cfg.mla {
                    (spec.num_heads * (mla_cfg.qk_nope_head_dim + mla_cfg.qk_rope_head_dim))
                        .max(spec.num_heads * mla_cfg.v_head_dim) as usize
                } else {
                    (spec.num_heads * spec.head_dim) as usize
                };
                max_q_dim = max_q_dim.max(qd);
                max_kv_dim = max_kv_dim.max(
                    if let Some(ref mla_cfg) = cfg.mla {
                        (mla_cfg.kv_lora_rank + mla_cfg.qk_rope_head_dim) as usize
                    } else {
                        (spec.num_kv_heads * spec.head_dim) as usize
                    },
                );
                max_num_heads = max_num_heads.max(spec.num_heads as usize);
                max_head_dim = max_head_dim.max(spec.head_dim as usize);
            }
        }
        let max_inter = cfg
            .moe
            .as_ref()
            .map_or(cfg.intermediate_size as usize, |m| {
                (cfg.intermediate_size as usize)
                    .max(m.moe_intermediate_size as usize)
                    .max(m.shared_expert_intermediate_size.unwrap_or(0) as usize)
            })
            .max(1);
        let max_experts = cfg.moe.as_ref().map_or(1usize, |m| m.num_experts as usize);
        let max_topk = cfg
            .moe
            .as_ref()
            .map_or(1usize, |m| m.num_experts_per_tok as usize);
        let moe_inter = cfg
            .moe
            .as_ref()
            .map_or(1usize, |m| (m.moe_intermediate_size as usize).max(1));
        let vocab = cfg.vocab_size as usize;

        let max_had_cols = hidden
            .max(max_q_dim)
            .max(max_inter)
            .max(max_gdn_v_dim)
            .max(16);

        let dummy = ctx.alloc_zeroed(16)?;
        let tok_dev = ctx.alloc_zeroed(t * 4)?;
        let batch_slots_dev = ctx.alloc_zeroed(t * 4)?;
        let batch_pos_dev = ctx.alloc_zeroed(t * 4)?;
        let x_res = ctx.alloc_zeroed(t * hidden * 2)?;
        let x_norm = ctx.alloc_zeroed(t * hidden * 2)?;
        let x_had = ctx.alloc_zeroed(max_had_cols * 2)?;
        let q_gate_elems = max_q_dim.max(
            cfg.mla
                .as_ref()
                .and_then(|m| m.q_lora_rank)
                .unwrap_or(0) as usize,
        );
        let v_elems = if cfg.mla.is_some() {
            max_kv_dim.max(max_q_dim)
        } else {
            max_kv_dim
        };
        let q_buf = ctx.alloc_zeroed(t * max_q_dim * 2)?;
        let q_gate_buf = ctx.alloc_zeroed(t * q_gate_elems * 2)?;
        let k_buf = ctx.alloc_zeroed(t * max_kv_dim * 2)?;
        let v_buf = ctx.alloc_zeroed(t * v_elems * 2)?;
        let attn_out = ctx.alloc_zeroed(t * max_q_dim * 2)?;
        let splitk_dim = max_head_dim.max(
            cfg.mla
                .as_ref()
                .map_or(0usize, |m| m.kv_lora_rank as usize),
        );
        let attn_splitk_o = ctx.alloc_zeroed(max_num_heads * METAL_SDPA_MAX_SPLITS * splitk_dim * 4)?;
        let attn_splitk_m = ctx.alloc_zeroed(max_num_heads * METAL_SDPA_MAX_SPLITS * 4)?;
        let attn_splitk_l = ctx.alloc_zeroed(max_num_heads * METAL_SDPA_MAX_SPLITS * 4)?;
        let (mla_q_absorbed, mla_q_rope, mla_out_latent) = if let Some(ref mla_cfg) = cfg.mla {
            let nh = max_num_heads;
            let abs_elems = (nh * (mla_cfg.kv_lora_rank as usize))
                .max(mla_cfg.q_lora_rank.unwrap_or(0) as usize);
            (
                ctx.alloc_zeroed(t * abs_elems * 2)?,
                ctx.alloc_zeroed(t * nh * (mla_cfg.qk_rope_head_dim as usize) * 2)?,
                ctx.alloc_zeroed(t * nh * (mla_cfg.kv_lora_rank as usize) * 4)?,
            )
        } else {
            (ctx.alloc_zeroed(16)?, ctx.alloc_zeroed(16)?, ctx.alloc_zeroed(16)?)
        };
        let (quest_page_scores, quest_selected_pages) =
            if cfg.mla.is_none() && cfg.layer_kinds.len() >= 2 {
                (
                    ctx.alloc_zeroed(max_num_heads * METAL_QUEST_MAX_PAGES * 4)?,
                    ctx.alloc_zeroed(max_num_heads * METAL_QUEST_MAX_TOPK * 4)?,
                )
            } else {
                (ctx.alloc_zeroed(16)?, ctx.alloc_zeroed(16)?)
            };
        let gdn_qkv = ctx.alloc_zeroed(if max_gdn_conv_ch > 0 {
            t * max_gdn_conv_ch * 2
        } else {
            16
        })?;
        let gdn_z = ctx.alloc_zeroed(if max_gdn_v_dim > 0 {
            t * max_gdn_v_dim * 2
        } else {
            16
        })?;
        let gdn_a = ctx.alloc_zeroed(if max_gdn_v_heads > 0 {
            t * max_gdn_v_heads * 2
        } else {
            16
        })?;
        let gdn_b = ctx.alloc_zeroed(if max_gdn_v_heads > 0 {
            t * max_gdn_v_heads * 2
        } else {
            16
        })?;
        let gdn_decay = ctx.alloc_zeroed(if max_gdn_v_heads > 0 {
            t * max_gdn_v_heads * 4
        } else {
            16
        })?;
        let gdn_beta = ctx.alloc_zeroed(if max_gdn_v_heads > 0 {
            t * max_gdn_v_heads * 4
        } else {
            16
        })?;
        let gdn_y = ctx.alloc_zeroed(if max_gdn_v_dim > 0 {
            t * max_gdn_v_dim * 2
        } else {
            16
        })?;
        let branch_out = ctx.alloc_zeroed(t * hidden * 2)?;
        let parallel_h = ctx.alloc_zeroed(if cfg.parallel_dense_and_moe {
            t * hidden * 2
        } else {
            16
        })?;
        let router_in = ctx.alloc_zeroed(if cfg.parallel_dense_and_moe {
            t * hidden * 2
        } else {
            16
        })?;
        let ffn_h = ctx.alloc_zeroed(t * max_inter * 2)?;
        let router_logits = ctx.alloc_zeroed(t * max_experts * 4)?;
        let topk_ids = ctx.alloc_zeroed(t * max_topk * 4)?;
        let topk_weights = ctx.alloc_zeroed(t * max_topk * 4)?;
        let shared_scale = ctx.alloc_zeroed(t * 4)?;
        let moe_h = ctx.alloc_zeroed(t * max_topk * moe_inter * 2)?;
        let shared_y = ctx.alloc_zeroed(t * hidden * 2)?;
        let y_accum = ctx.alloc_zeroed(t * max_topk * hidden * 4)?;
        let max_exl3_cols = hidden
            .max(max_inter)
            .max(max_q_dim)
            .max(max_gdn_v_dim)
            .max(128);
        let max_exl3_rows = hidden
            .max(max_q_dim)
            .max(max_kv_dim)
            .max(max_inter)
            .max(max_gdn_conv_ch)
            .max(128);
        let has_moe = cfg.moe.is_some();
        let moe_group_slots_cap = if has_moe { t * max_topk } else { 4 };
        let moe_group_expert_ids = ctx.alloc_zeroed(moe_group_slots_cap * 4)?;
        let moe_group_offsets = ctx.alloc_zeroed((moe_group_slots_cap + 1) * 4)?;
        let moe_group_slots = ctx.alloc_zeroed(moe_group_slots_cap * 4)?;
        let exl3_x_rot = ctx.alloc_zeroed(t * max_exl3_cols * 4)?;
        let exl3_x_rot_b = ctx.alloc_zeroed(t * max_exl3_cols * 4)?;
        let exl3_x_rot_c = ctx.alloc_zeroed(t * max_exl3_cols * 4)?;
        let exl3_part_a = ctx.alloc_zeroed(8.max(t) * max_exl3_rows * 4)?;
        let exl3_part_b = ctx.alloc_zeroed(8.max(t) * max_inter.max(128) * 4)?;
        let exl3_down_blk_sum = ctx.alloc_zeroed(t.max(16) * max_exl3_cols.div_ceil(128).max(16) * 4)?;
        let exl3_pair_sum = ctx.alloc_zeroed(t.max(16) * 2 * 4)?;
        let exl3_moe_x_rot = ctx.alloc_zeroed(if has_moe {
            t * max_topk * 2 * hidden.max(moe_inter) * 4
        } else {
            16
        })?;
        let exl3_moe_raw = ctx.alloc_zeroed(if has_moe {
            t * max_topk * 2 * moe_inter * 4
        } else {
            16
        })?;
        let topk_cap = METAL_LOGITS_CHUNK.max(METAL_REPLAY_SSM_CAP);
        let lm_topk_part_scores = ctx.alloc_zeroed(topk_cap * METAL_TOPK_PARTS_CAP * 16 * 4)?;
        let lm_topk_part_ids = ctx.alloc_zeroed(topk_cap * METAL_TOPK_PARTS_CAP * 16 * 4)?;
        let lm_topk_out_scores = ctx.alloc_zeroed(topk_cap * METAL_TOPK_CANDIDATES * 4)?;
        let lm_topk_out_ids = ctx.alloc_zeroed(topk_cap * METAL_TOPK_CANDIDATES * 4)?;
        let lm_logits_dev =
            ctx.alloc_zeroed(METAL_LOGITS_CHUNK.max(MAX_SPEC_TREE_NODES) * vocab * 4)?;
        let spec_draft_toks_dev = ctx.alloc_zeroed(MAX_SPEC_TREE_NODES * 4)?;
        let spec_draft_probs_dev = ctx.alloc_zeroed(MAX_SPEC_TREE_NODES * 4)?;
        let spec_u_accept_dev = ctx.alloc_zeroed(MAX_SPEC_TREE_NODES * 4)?;
        let spec_u_sample_dev = ctx.alloc_zeroed(MAX_SPEC_TREE_NODES * 4)?;
        let spec_out_accepted_dev = ctx.alloc_zeroed(MAX_SPEC_TREE_NODES * 4)?;
        let spec_out_tokens_dev = ctx.alloc_zeroed(MAX_SPEC_TREE_NODES * 4)?;

        let total_bytes = dummy.bytes
            + tok_dev.bytes
            + batch_slots_dev.bytes
            + batch_pos_dev.bytes
            + x_res.bytes
            + x_norm.bytes
            + x_had.bytes
            + q_buf.bytes
            + q_gate_buf.bytes
            + k_buf.bytes
            + v_buf.bytes
            + attn_out.bytes
            + attn_splitk_o.bytes
            + attn_splitk_m.bytes
            + attn_splitk_l.bytes
            + mla_q_absorbed.bytes
            + mla_q_rope.bytes
            + mla_out_latent.bytes
            + quest_page_scores.bytes
            + quest_selected_pages.bytes
            + gdn_qkv.bytes
            + gdn_z.bytes
            + gdn_a.bytes
            + gdn_b.bytes
            + gdn_decay.bytes
            + gdn_beta.bytes
            + gdn_y.bytes
            + branch_out.bytes
            + parallel_h.bytes
            + router_in.bytes
            + ffn_h.bytes
            + router_logits.bytes
            + topk_ids.bytes
            + topk_weights.bytes
            + shared_scale.bytes
            + moe_h.bytes
            + shared_y.bytes
            + y_accum.bytes
            + moe_group_expert_ids.bytes
            + moe_group_offsets.bytes
            + moe_group_slots.bytes
            + exl3_x_rot.bytes
            + exl3_x_rot_b.bytes
            + exl3_x_rot_c.bytes
            + exl3_part_a.bytes
            + exl3_part_b.bytes
            + exl3_down_blk_sum.bytes
            + exl3_moe_x_rot.bytes
            + exl3_moe_raw.bytes
            + lm_topk_part_scores.bytes
            + lm_topk_part_ids.bytes
            + lm_topk_out_scores.bytes
            + lm_topk_out_ids.bytes
            + lm_logits_dev.bytes
            + spec_draft_toks_dev.bytes
            + spec_draft_probs_dev.bytes
            + spec_u_accept_dev.bytes
            + spec_u_sample_dev.bytes
            + spec_out_accepted_dev.bytes
            + spec_out_tokens_dev.bytes;

        Ok(Self {
            dummy,
            tok_dev,
            batch_slots_dev,
            batch_pos_dev,
            x_res,
            x_norm,
            x_had,
            q_buf,
            q_gate_buf,
            k_buf,
            v_buf,
            attn_out,
            attn_splitk_o,
            attn_splitk_m,
            attn_splitk_l,
            mla_q_absorbed,
            mla_q_rope,
            mla_out_latent,
            quest_page_scores,
            quest_selected_pages,
            gdn_qkv,
            gdn_z,
            gdn_a,
            gdn_b,
            gdn_decay,
            gdn_beta,
            gdn_y,
            branch_out,
            parallel_h,
            router_in,
            ffn_h,
            router_logits,
            topk_ids,
            topk_weights,
            shared_scale,
            moe_h,
            shared_y,
            y_accum,
            moe_group_expert_ids,
            moe_group_offsets,
            moe_group_slots,
            exl3_x_rot,
            exl3_x_rot_b,
            exl3_x_rot_c,
            exl3_part_a,
            exl3_part_b,
            exl3_down_blk_sum,
            exl3_pair_sum,
            exl3_moe_x_rot,
            exl3_moe_raw,
            lm_topk_part_scores,
            lm_topk_part_ids,
            lm_topk_out_scores,
            lm_topk_out_ids,
            lm_logits_dev,
            spec_draft_toks_dev,
            spec_draft_probs_dev,
            spec_u_accept_dev,
            spec_u_sample_dev,
            spec_out_accepted_dev,
            spec_out_tokens_dev,
            total_bytes,
        })
    }
}

impl MetalScratch {
    pub(crate) fn exl3_refs(&self) -> Exl3ScratchRefs<'_> {
        Exl3ScratchRefs {
            x_rot: &self.exl3_x_rot,
            x_rot_b: &self.exl3_x_rot_b,
            part_a: &self.exl3_part_a,
            part_b: &self.exl3_part_b,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Exl3ScratchRefs<'a> {
    pub x_rot: &'a MetalBuffer,
    pub x_rot_b: &'a MetalBuffer,
    pub part_a: &'a MetalBuffer,
    #[allow(dead_code)] // Constructed by external callers (qwen4, dflash2); coalesced gated path skips split-K staging.
    pub part_b: &'a MetalBuffer,
}

fn exl3_t1_ksplits(rows: u32, cols: u32, part_bytes: usize, cb_id: u32) -> u32 {
    let n_tiles = rows / 16;
    let k_tiles = cols / 16;
    let max_by_buf = (part_bytes / ((rows as usize) * 4).max(1)).max(1) as u32;
    let n_pairs = n_tiles.div_ceil(2);
    if (n_pairs < 152 && k_tiles >= 8) || (k_tiles >= 32 && n_tiles < 1536) {
        let target = if cols <= 8192 {
            if cb_id == 2 && (cols > 5120 || n_tiles >= 640) && n_tiles <= 768 {
                4
            } else {
                (768u32 / n_tiles.max(1)).clamp(2, 4)
            }
        } else if cb_id == 2 {
            8
        } else {
            (640u32 / n_pairs.max(1)).clamp(2, 8)
        };
        target.min(k_tiles / 4).min(max_by_buf).max(1)
    } else {
        1
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_exl3_t1_stage1(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    x_rot_h16: &MetalBuffer,
    trellis_tn: &MetalBuffer,
    svh: &MetalBuffer,
    out_bf16: &MetalBuffer,
    dst_raw: &MetalBuffer,
    res_bf16: &MetalBuffer,
    rows: u32,
    cols: u32,
    k_bits: u32,
    cb_id: u32,
    epilogue: u32,
    k_splits: u32,
) -> bool {
    let n_tiles = rows / 16;
    let n_pairs = n_tiles.div_ceil(2);
    let gemv_params = MslExl3LinearParams {
        t_count: 1,
        rows,
        cols,
        k_bits,
        cb_id,
        epilogue,
        k_splits,
        _pad0: 0,
    };
    let prefer_nox_1nt = k_splits > 1
        && cb_id == 2
        && cols.is_multiple_of(128)
        && cols > 5120;
    if prefer_nox_1nt && let Some(nox_pso) = kernels.exl3_v12_1nt_128_nox_pipeline(k_bits, cb_id)
    {
        enc.set_pipeline(nox_pso);
        enc.set_buffer(0, x_rot_h16, 0);
        enc.set_buffer(1, trellis_tn, 0);
        enc.set_buffer(2, dst_raw, 0);
        enc.set_bytes(3, &gemv_params);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d(n_tiles as usize, k_splits as usize),
            tg_1d(128),
        );
        return true;
    }

    let use_u4_1nt = k_splits <= 1 || cols <= 8192 || (cb_id != 2 && k_splits >= 4);
    let (pso, grid, tg) = if use_u4_1nt
        && let Some(u4_pso) = kernels.exl3_v12_u4_1nt_pipeline(k_bits, cb_id)
    {
        let g = if k_splits > 1 {
            MtlSize::grid_2d(n_tiles as usize, k_splits as usize)
        } else {
            MtlSize::grid_1d((rows / 128) as usize)
        };
        (u4_pso, g, tg_1d(256))
    } else {
        let g = if k_splits > 1 {
            MtlSize::grid_2d(n_pairs as usize, k_splits as usize)
        } else {
            MtlSize::grid_1d((rows / 128) as usize)
        };
        (
            kernels.exl3_v12_coal_h16_pipeline(k_bits, cb_id),
            g,
            tg_1d(128),
        )
    };
    enc.set_pipeline(pso);
    enc.set_buffer(0, x_rot_h16, 0);
    enc.set_buffer(1, trellis_tn, 0);
    enc.set_buffer(2, svh, 0);
    enc.set_buffer(3, out_bf16, 0);
    enc.set_buffer(4, dst_raw, 0);
    enc.set_buffer(5, res_bf16, 0);
    enc.set_bytes(6, &gemv_params);
    enc.dispatch_threadgroups(grid, tg);
    false
}

#[allow(clippy::too_many_arguments)]
fn encode_exl3_finish_wht128_svh(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    part_out: &MetalBuffer,
    svh: &MetalBuffer,
    x_rot_h16: &MetalBuffer,
    down_blk_sum: Option<&MetalBuffer>,
    out_bf16: &MetalBuffer,
    out_f32: &MetalBuffer,
    res_bf16: &MetalBuffer,
    rows: u32,
    cols: u32,
    k_bits: u32,
    cb_id: u32,
    epilogue: u32,
    k_splits: u32,
    used_nox: bool,
) {
    let use_blk_sum = used_nox && down_blk_sum.is_some();
    let finish_params = MslExl3LinearParams {
        t_count: 1,
        rows,
        cols,
        k_bits,
        cb_id,
        epilogue,
        k_splits,
        _pad0: u32::from(use_blk_sum),
    };
    if used_nox {
        enc.set_pipeline(&kernels.exl3().exl3_finish_wht128_svh_xsum);
    } else {
        enc.set_pipeline(&kernels.exl3().exl3_finish_wht128_svh);
    }
    enc.set_buffer(0, part_out, 0);
    enc.set_buffer(1, svh, 0);
    enc.set_buffer(2, out_bf16, 0);
    enc.set_buffer(3, out_f32, 0);
    enc.set_bytes(4, &finish_params);
    enc.set_buffer(5, res_bf16, 0);
    if used_nox {
        let x_src = down_blk_sum.unwrap_or(x_rot_h16);
        enc.set_buffer(6, x_src, 0);
    }
    enc.dispatch_threadgroups(MtlSize::grid_2d((rows / 128) as usize, 1), tg_1d(32));
}

#[allow(clippy::too_many_arguments)]
fn encode_exl3_matvec_coal_from_rot(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    trellis_tn: &MetalBuffer,
    svh: &MetalBuffer,
    x_rot_h16: &MetalBuffer,
    part_out: &MetalBuffer,
    out_bf16: &MetalBuffer,
    out_f32: &MetalBuffer,
    res_bf16: &MetalBuffer,
    t_count: usize,
    rows: u32,
    cols: u32,
    k_bits: u32,
    cb_id: u32,
    epilogue: u32,
    concurrent: bool,
) {
    encode_exl3_matvec_coal_from_rot_opts(
        enc, kernels, trellis_tn, svh, x_rot_h16, None, part_out, out_bf16, out_f32, res_bf16,
        t_count, rows, cols, k_bits, cb_id, epilogue, concurrent,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_exl3_matvec_coal_from_rot_opts(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    trellis_tn: &MetalBuffer,
    svh: &MetalBuffer,
    x_rot_h16: &MetalBuffer,
    down_blk_sum: Option<&MetalBuffer>,
    part_out: &MetalBuffer,
    out_bf16: &MetalBuffer,
    out_f32: &MetalBuffer,
    res_bf16: &MetalBuffer,
    t_count: usize,
    rows: u32,
    cols: u32,
    k_bits: u32,
    cb_id: u32,
    epilogue: u32,
    concurrent: bool,
) {
    let t_u = t_count as u32;
    let n_tiles = rows / 16;
    let k_tiles = cols / 16;
    if t_count == 1 {
        let k_splits = exl3_t1_ksplits(rows, cols, part_out.bytes, cb_id);
        let dst_raw = if k_splits > 1 { part_out } else { out_f32 };
        let used_nox = dispatch_exl3_t1_stage1(
            enc,
            kernels,
            x_rot_h16,
            trellis_tn,
            svh,
            out_bf16,
            dst_raw,
            res_bf16,
            rows,
            cols,
            k_bits,
            cb_id,
            epilogue,
            k_splits,
        );
        if k_splits > 1 {
            if concurrent {
                enc.memory_barrier_buffers();
            }
            encode_exl3_finish_wht128_svh(
                enc,
                kernels,
                part_out,
                svh,
                x_rot_h16,
                down_blk_sum,
                out_bf16,
                out_f32,
                res_bf16,
                rows,
                cols,
                k_bits,
                cb_id,
                epilogue,
                k_splits,
                used_nox,
            );
        }
        return;
    }

    if (2..=16).contains(&t_count)
        && cb_id == 2
        && rows.is_multiple_of(128)
        && cols.is_multiple_of(128)
        && (t_count <= 8
            && kernels.exl3_v12_gemm_nox_pipeline(t_count, k_bits, cb_id).is_some()
            || t_count > 8
                && kernels.exl3_v12_gemm_1nt_nox_t16_pipeline(k_bits, cb_id).is_some())
    {
        let max_by_buf = (part_out.bytes / (t_count * (rows as usize) * 4).max(1)).max(1) as u32;
        let use_1nt = t_count > 8;
        let n_groups = if use_1nt { n_tiles } else { n_tiles.div_ceil(2) };
        let ks = if (n_groups < 320 && k_tiles >= 8) || (k_tiles >= 32 && n_tiles < 1024) {
            (640u32 / n_groups.max(1))
                .clamp(2, 4)
                .min(k_tiles / 4)
                .min(max_by_buf)
                .max(1)
        } else {
            1
        };
        let mt_params = MslExl3LinearParams {
            t_count: t_u,
            rows,
            cols,
            k_bits,
            cb_id,
            epilogue: 0,
            k_splits: ks,
            _pad0: 0,
        };
        let stage1_pso = if use_1nt {
            kernels
                .exl3_v12_gemm_1nt_nox_t16_pipeline(k_bits, cb_id)
                .expect("checked above")
        } else {
            kernels
                .exl3_v12_gemm_nox_pipeline(t_count, k_bits, cb_id)
                .expect("checked above")
        };
        enc.set_pipeline(stage1_pso);
        enc.set_buffer(0, x_rot_h16, 0);
        enc.set_buffer(1, trellis_tn, 0);
        enc.set_buffer(2, part_out, 0);
        enc.set_bytes(3, &mt_params);
        enc.dispatch_threadgroups(MtlSize::grid_3d(n_groups as usize, 1, ks as usize), tg_1d(128));
        if concurrent {
            enc.memory_barrier_buffers();
        }
        let use_blk_sum = down_blk_sum.is_some();
        let finish_params = MslExl3LinearParams {
            t_count: t_u,
            rows,
            cols,
            k_bits,
            cb_id,
            epilogue,
            k_splits: ks,
            _pad0: u32::from(use_blk_sum),
        };
        enc.set_pipeline(&kernels.exl3().exl3_finish_wht128_svh_xsum);
        enc.set_buffer(0, part_out, 0);
        enc.set_buffer(1, svh, 0);
        enc.set_buffer(2, out_bf16, 0);
        enc.set_buffer(3, out_f32, 0);
        enc.set_bytes(4, &finish_params);
        enc.set_buffer(5, res_bf16, 0);
        enc.set_buffer(6, down_blk_sum.unwrap_or(x_rot_h16), 0);
        enc.dispatch_threadgroups(MtlSize::grid_2d((rows / 128) as usize, t_count), tg_1d(32));
        return;
    }

    if (2..=8).contains(&t_count) && rows.is_multiple_of(16) && cols.is_multiple_of(16) {
        let max_by_buf = (part_out.bytes / (t_count * (rows as usize) * 4).max(1)).max(1) as u32;
        let n_pairs = n_tiles.div_ceil(2);
        let ks = if (n_pairs < 320 && k_tiles >= 8) || (k_tiles >= 32 && n_tiles < 1024) {
            (640u32 / n_pairs.max(1))
                .clamp(2, 4)
                .min(k_tiles / 4)
                .min(max_by_buf)
                .max(1)
        } else {
            1
        };
        let mt_params = MslExl3LinearParams {
            t_count: t_u,
            rows,
            cols,
            k_bits,
            cb_id,
            epilogue: 0,
            k_splits: ks,
            _pad0: 0,
        };
        enc.set_pipeline(kernels.exl3_v12_gemm_h16_pipeline(t_count, k_bits, cb_id));
        enc.set_buffer(0, x_rot_h16, 0);
        enc.set_buffer(1, trellis_tn, 0);
        enc.set_buffer(2, part_out, 0);
        enc.set_bytes(3, &mt_params);
        enc.dispatch_threadgroups(MtlSize::grid_3d(n_pairs as usize, 1, ks as usize), tg_1d(128));
        if concurrent {
            enc.memory_barrier_buffers();
        }
        let finish_params = MslExl3LinearParams {
            t_count: t_u,
            rows,
            cols,
            k_bits,
            cb_id,
            epilogue,
            k_splits: ks,
            _pad0: 0,
        };
        enc.set_pipeline(&kernels.exl3().exl3_finish_wht128_svh);
        enc.set_buffer(0, part_out, 0);
        enc.set_buffer(1, svh, 0);
        enc.set_buffer(2, out_bf16, 0);
        enc.set_buffer(3, out_f32, 0);
        enc.set_bytes(4, &finish_params);
        enc.set_buffer(5, res_bf16, 0);
        enc.dispatch_threadgroups(MtlSize::grid_2d((rows / 128) as usize, t_count), tg_1d(32));
        return;
    }

    if kernels.supports_simdgroup_matrix && rows.is_multiple_of(16) && cols.is_multiple_of(16) {
        if t_count <= 16 {
            let max_by_buf = (part_out.bytes / (t_count * (rows as usize) * 4).max(1)).max(1) as u32;
            let ks = if n_tiles < 152 && k_tiles >= 8 {
                (152u32 / n_tiles.max(1))
                    .clamp(1, 4)
                    .min(k_tiles / 4)
                    .min(max_by_buf)
                    .max(1)
            } else {
                1
            };
            let mma_params = MslExl3LinearParams {
                t_count: t_u,
                rows,
                cols,
                k_bits,
                cb_id,
                epilogue: 0,
                k_splits: ks,
                _pad0: 0,
            };
            enc.set_pipeline(&kernels.exl3().exl3_mma_few_coal_h16);
            enc.set_buffer(0, x_rot_h16, 0);
            enc.set_buffer(1, trellis_tn, 0);
            enc.set_buffer(2, part_out, 0);
            enc.set_bytes(3, &mma_params);
            enc.dispatch_threadgroups(MtlSize::grid_3d(n_tiles as usize, 1, ks as usize), tg_1d(128));
            if concurrent {
                enc.memory_barrier_buffers();
            }
            let finish_params = MslExl3LinearParams {
                t_count: t_u,
                rows,
                cols,
                k_bits,
                cb_id,
                epilogue,
                k_splits: ks,
                _pad0: 0,
            };
            enc.set_pipeline(&kernels.exl3().exl3_finish_wht128_svh);
            enc.set_buffer(0, part_out, 0);
            enc.set_buffer(1, svh, 0);
            enc.set_buffer(2, out_bf16, 0);
            enc.set_buffer(3, out_f32, 0);
            enc.set_bytes(4, &finish_params);
            enc.set_buffer(5, res_bf16, 0);
            enc.dispatch_threadgroups(MtlSize::grid_2d((rows / 128) as usize, t_count), tg_1d(32));
        } else {
            let mut t0 = 0usize;
            while t0 < t_count {
                let tc = (t_count - t0).min(16);
                let mma_params = MslExl3LinearParams {
                    t_count: tc as u32,
                    rows,
                    cols,
                    k_bits,
                    cb_id,
                    epilogue: 0,
                    k_splits: 1,
                    _pad0: 0,
                };
                enc.set_pipeline(&kernels.exl3().exl3_mma_few_coal_h16);
                enc.set_buffer(0, x_rot_h16, t0 * (cols as usize) * 2);
                enc.set_buffer(1, trellis_tn, 0);
                enc.set_buffer(2, part_out, t0 * (rows as usize) * 4);
                enc.set_bytes(3, &mma_params);
                enc.dispatch_threadgroups(MtlSize::grid_3d(n_tiles as usize, 1, 1), tg_1d(128));
                t0 += tc;
            }
            if concurrent {
                enc.memory_barrier_buffers();
            }
            let finish_params = MslExl3LinearParams {
                t_count: t_u,
                rows,
                cols,
                k_bits,
                cb_id,
                epilogue,
                k_splits: 1,
                _pad0: 0,
            };
            enc.set_pipeline(&kernels.exl3().exl3_finish_wht128_svh);
            enc.set_buffer(0, part_out, 0);
            enc.set_buffer(1, svh, 0);
            enc.set_buffer(2, out_bf16, 0);
            enc.set_buffer(3, out_f32, 0);
            enc.set_bytes(4, &finish_params);
            enc.set_buffer(5, res_bf16, 0);
            enc.dispatch_threadgroups(MtlSize::grid_2d((rows / 128) as usize, t_count), tg_1d(32));
        }
        return;
    }

    for ti in 0..t_count {
        let gemv_params = MslExl3LinearParams {
            t_count: 1,
            rows,
            cols,
            k_bits,
            cb_id,
            epilogue,
            k_splits: 1,
            _pad0: 0,
        };
        enc.set_pipeline(kernels.exl3_v12_coal_h16_pipeline(k_bits, cb_id));
        enc.set_buffer(0, x_rot_h16, ti * (cols as usize) * 2);
        enc.set_buffer(1, trellis_tn, 0);
        enc.set_buffer(2, svh, 0);
        enc.set_buffer(3, out_bf16, ti * (rows as usize) * 2);
        enc.set_buffer(4, out_f32, ti * (rows as usize) * 4);
        enc.set_buffer(5, res_bf16, ti * (rows as usize) * 2);
        enc.set_bytes(6, &gemv_params);
        enc.dispatch_threadgroups(MtlSize::grid_1d((rows / 128) as usize), tg_1d(128));
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_exl3_matvec_pair_from_rot(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    dummy: &MetalBuffer,
    a_trellis: &MetalBuffer,
    a_svh: &MetalBuffer,
    a_x_rot: &MetalBuffer,
    a_part: &MetalBuffer,
    a_out: &MetalBuffer,
    a_rows: u32,
    a_cols: u32,
    a_kb: u32,
    a_cb: u32,
    b_trellis: &MetalBuffer,
    b_svh: &MetalBuffer,
    b_x_rot: &MetalBuffer,
    b_part: &MetalBuffer,
    b_out: &MetalBuffer,
    b_rows: u32,
    b_cols: u32,
    b_kb: u32,
    b_cb: u32,
    t_count: usize,
    concurrent: bool,
) {
    if t_count != 1 || !concurrent {
        encode_exl3_matvec_coal_from_rot(
            enc, kernels, a_trellis, a_svh, a_x_rot, a_part, a_out, dummy, dummy, t_count,
            a_rows, a_cols, a_kb, a_cb, 0, concurrent,
        );
        encode_exl3_matvec_coal_from_rot(
            enc, kernels, b_trellis, b_svh, b_x_rot, b_part, b_out, dummy, dummy, t_count,
            b_rows, b_cols, b_kb, b_cb, 0, concurrent,
        );
        return;
    }

    let mut stage1 = |trellis: &MetalBuffer,
                      svh: &MetalBuffer,
                      x_rot: &MetalBuffer,
                      part: &MetalBuffer,
                      out: &MetalBuffer,
                      rows: u32,
                      cols: u32,
                      kb: u32,
                      cb: u32|
     -> (u32, bool) {
        let ks = exl3_t1_ksplits(rows, cols, part.bytes, cb);
        let used_nox = dispatch_exl3_t1_stage1(
            enc,
            kernels,
            x_rot,
            trellis,
            svh,
            out,
            if ks > 1 { part } else { dummy },
            dummy,
            rows,
            cols,
            kb,
            cb,
            0,
            ks,
        );
        (ks, used_nox)
    };

    let (ks_a, nox_a) = stage1(a_trellis, a_svh, a_x_rot, a_part, a_out, a_rows, a_cols, a_kb, a_cb);
    let (ks_b, nox_b) = stage1(b_trellis, b_svh, b_x_rot, b_part, b_out, b_rows, b_cols, b_kb, b_cb);
    if ks_a > 1 || ks_b > 1 {
        enc.memory_barrier_buffers();
        if ks_a > 1 {
            encode_exl3_finish_wht128_svh(
                enc, kernels, a_part, a_svh, a_x_rot, None, a_out, dummy, dummy,
                a_rows, a_cols, a_kb, a_cb, 0, ks_a, nox_a,
            );
        }
        if ks_b > 1 {
            encode_exl3_finish_wht128_svh(
                enc, kernels, b_part, b_svh, b_x_rot, None, b_out, dummy, dummy,
                b_rows, b_cols, b_kb, b_cb, 0, ks_b, nox_b,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_encode_exl3_linear_pair(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    exl3_scratch: Exl3ScratchRefs<'_>,
    dummy: &MetalBuffer,
    x: &MetalBuffer,
    mat_a: &MetalLinear,
    out_a: &MetalBuffer,
    mat_b: &MetalLinear,
    out_b: &MetalBuffer,
    t_count: usize,
    concurrent: bool,
) -> bool {
    try_encode_exl3_linear_pair_opts(
        enc,
        kernels,
        exl3_scratch,
        dummy,
        x,
        mat_a,
        out_a,
        mat_b,
        out_b,
        t_count,
        concurrent,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn try_encode_exl3_linear_pair_opts(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    exl3_scratch: Exl3ScratchRefs<'_>,
    dummy: &MetalBuffer,
    x: &MetalBuffer,
    mat_a: &MetalLinear,
    out_a: &MetalBuffer,
    mat_b: &MetalLinear,
    out_b: &MetalBuffer,
    t_count: usize,
    concurrent: bool,
    prepped_rot: bool,
) -> bool {
    let (
        MetalLinear::Exl3 {
            trellis: a_tr,
            suh: a_suh,
            svh: a_svh,
            rows: a_rows,
            cols: a_cols,
            k_bits: a_kb,
            cb_id: a_cb,
        },
        MetalLinear::Exl3 {
            trellis: b_tr,
            suh: b_suh,
            svh: b_svh,
            rows: b_rows,
            cols: b_cols,
            k_bits: b_kb,
            cb_id: b_cb,
        },
    ) = (mat_a, mat_b)
    else {
        return false;
    };
    if *a_cols != *b_cols {
        return false;
    }
    if !prepped_rot {
        let prep_p = MslExl3LinearParams {
            t_count: t_count as u32,
            rows: *a_rows,
            cols: *a_cols,
            k_bits: *a_kb,
            cb_id: *a_cb,
            epilogue: 0,
            k_splits: 1,
            _pad0: 0,
        };
        enc.set_pipeline(&kernels.exl3().exl3_prep_wht128_pair_h16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, a_suh, 0);
        enc.set_buffer(2, b_suh, 0);
        enc.set_buffer(3, exl3_scratch.x_rot, 0);
        enc.set_buffer(4, exl3_scratch.x_rot_b, 0);
        enc.set_bytes(5, &prep_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d(((*a_cols / 128) as usize).div_ceil(4), t_count),
            tg_1d(128),
        );
        enc.memory_barrier_buffers();
    }
    encode_exl3_matvec_pair_from_rot(
        enc,
        kernels,
        dummy,
        a_tr,
        a_svh,
        exl3_scratch.x_rot,
        exl3_scratch.part_a,
        out_a,
        *a_rows,
        *a_cols,
        *a_kb,
        *a_cb,
        b_tr,
        b_svh,
        exl3_scratch.x_rot_b,
        exl3_scratch.part_b,
        out_b,
        *b_rows,
        *b_cols,
        *b_kb,
        *b_cb,
        t_count,
        concurrent,
    );
    true
}

#[allow(clippy::too_many_arguments)]
fn encode_exl3_raw_gemm_or_v12(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    x_bf16: &MetalBuffer,
    x_offset: usize,
    suh: &MetalBuffer,
    trellis_tn: &MetalBuffer,
    svh: &MetalBuffer,
    x_rot: &MetalBuffer,
    part_out: &MetalBuffer,
    out_bf16: &MetalBuffer,
    out_f32: &MetalBuffer,
    res_bf16: &MetalBuffer,
    t_count: usize,
    rows: u32,
    cols: u32,
    k_bits: u32,
    cb_id: u32,
    epilogue: u32,
    concurrent: bool,
) {
    let t_u = t_count as u32;
    let c_blks = (cols / 128) as usize;
    let prep_params = MslExl3LinearParams {
        t_count: t_u,
        rows,
        cols,
        k_bits,
        cb_id,
        epilogue: 0,
        k_splits: 1,
        _pad0: 0,
    };
    enc.set_pipeline(&kernels.exl3().exl3_prep_wht128_h16);
    enc.set_buffer(0, x_bf16, x_offset);
    enc.set_buffer(1, suh, 0);
    enc.set_buffer(2, x_rot, 0);
    enc.set_bytes(3, &prep_params);
    enc.dispatch_threadgroups(MtlSize::grid_2d(c_blks.div_ceil(4), t_count), tg_1d(128));
    enc.memory_barrier_buffers();

    encode_exl3_matvec_coal_from_rot(
        enc,
        kernels,
        trellis_tn,
        svh,
        x_rot,
        part_out,
        out_bf16,
        out_f32,
        res_bf16,
        t_count,
        rows,
        cols,
        k_bits,
        cb_id,
        epilogue,
        concurrent,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_exl3_moe_experts(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    x_bf16: &MetalBuffer,
    topk_ids: &MetalBuffer,
    topk_weights: &MetalBuffer,
    moe_x_rot: &MetalBuffer,
    moe_raw: &MetalBuffer,
    y_accum_f32: &MetalBuffer,
    gate_trellis: &MetalBuffer,
    gate_suh: &MetalBuffer,
    gate_svh: &MetalBuffer,
    up_trellis: &MetalBuffer,
    up_suh: &MetalBuffer,
    up_svh: &MetalBuffer,
    down_trellis: &MetalBuffer,
    down_suh: &MetalBuffer,
    down_svh: &MetalBuffer,
    gate_k_bits: u32,
    gate_cb_id: u32,
    up_k_bits: u32,
    up_cb_id: u32,
    down_k_bits: u32,
    down_cb_id: u32,
    t_count: usize,
    top_k: u32,
    hidden: u32,
    inter: u32,
    act_kind: u32,
) {
    encode_exl3_moe_experts_opts(
        enc,
        kernels,
        x_bf16,
        topk_ids,
        topk_weights,
        moe_x_rot,
        moe_raw,
        y_accum_f32,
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
        t_count,
        top_k,
        hidden,
        inter,
        act_kind,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_exl3_moe_experts_opts(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    x_bf16: &MetalBuffer,
    topk_ids: &MetalBuffer,
    topk_weights: &MetalBuffer,
    moe_x_rot: &MetalBuffer,
    moe_raw: &MetalBuffer,
    y_accum_f32: &MetalBuffer,
    gate_trellis: &MetalBuffer,
    gate_suh: &MetalBuffer,
    gate_svh: &MetalBuffer,
    up_trellis: &MetalBuffer,
    up_suh: &MetalBuffer,
    up_svh: &MetalBuffer,
    down_trellis: &MetalBuffer,
    down_suh: &MetalBuffer,
    down_svh: &MetalBuffer,
    gate_k_bits: u32,
    gate_cb_id: u32,
    up_k_bits: u32,
    up_cb_id: u32,
    down_k_bits: u32,
    down_cb_id: u32,
    t_count: usize,
    top_k: u32,
    hidden: u32,
    inter: u32,
    act_kind: u32,
    concurrent: bool,
) {
    let t_u = t_count as u32;
    let tk_total = t_count * (top_k as usize);
    let up_p = MslExl3MoeParams {
        t_count: t_u,
        top_k,
        h_dim: hidden,
        inter_dim: inter,
        act_kind,
        gate_k_bits,
        gate_cb_id,
        up_k_bits,
        up_cb_id,
        _pad0: 0,
    };
    enc.set_pipeline(&kernels.exl3().exl3_moe_prep_wht128);
    enc.set_buffer(0, x_bf16, 0);
    enc.set_buffer(1, topk_ids, 0);
    enc.set_buffer(2, gate_suh, 0);
    enc.set_buffer(3, up_suh, 0);
    enc.set_buffer(4, moe_x_rot, 0);
    enc.set_bytes(5, &up_p);
    enc.dispatch_threadgroups(
        MtlSize::grid_2d(((hidden / 128) as usize).div_ceil(4), tk_total * 2),
        tg_1d(128),
    );
    if concurrent {
        enc.memory_barrier_buffers();
    }

    enc.set_pipeline(&kernels.exl3().moe_up_exl3_a2);
    enc.set_buffer(0, moe_x_rot, 0);
    enc.set_buffer(1, topk_ids, 0);
    enc.set_buffer(2, gate_trellis, 0);
    enc.set_buffer(3, up_trellis, 0);
    enc.set_buffer(4, moe_raw, 0);
    enc.set_bytes(5, &up_p);
    enc.dispatch_threadgroups(
        MtlSize::grid_2d(2 * ((inter / 16) as usize), tk_total),
        tg_1d(128),
    );
    if concurrent {
        enc.memory_barrier_buffers();
    }

    let dn_p = MslExl3MoeParams {
        t_count: t_u,
        top_k,
        h_dim: hidden,
        inter_dim: inter,
        act_kind,
        gate_k_bits: down_k_bits,
        gate_cb_id: down_cb_id,
        up_k_bits: 0,
        up_cb_id: 0,
        _pad0: 0,
    };
    if inter <= 2048 {
        enc.set_pipeline(&kernels.exl3().moe_down_combine_exl3_b2);
        enc.set_buffer(0, moe_raw, 0);
        enc.set_buffer(1, topk_ids, 0);
        enc.set_buffer(2, topk_weights, 0);
        enc.set_buffer(3, gate_svh, 0);
        enc.set_buffer(4, up_svh, 0);
        enc.set_buffer(5, down_trellis, 0);
        enc.set_buffer(6, down_suh, 0);
        enc.set_buffer(7, down_svh, 0);
        enc.set_buffer(8, y_accum_f32, 0);
        enc.set_bytes(9, &dn_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d((hidden / 128) as usize, tk_total),
            tg_1d(128),
        );
    } else {
        enc.set_pipeline(&kernels.exl3().exl3_moe_glu_prep_down);
        enc.set_buffer(0, moe_raw, 0);
        enc.set_buffer(1, topk_ids, 0);
        enc.set_buffer(2, gate_svh, 0);
        enc.set_buffer(3, up_svh, 0);
        enc.set_buffer(4, down_suh, 0);
        enc.set_buffer(5, moe_x_rot, 0);
        enc.set_bytes(6, &dn_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d(((inter / 128) as usize).div_ceil(4), tk_total),
            tg_1d(128),
        );
        if concurrent {
            enc.memory_barrier_buffers();
        }

        enc.set_pipeline(&kernels.exl3().moe_down_combine_exl3_wide);
        enc.set_buffer(0, moe_x_rot, 0);
        enc.set_buffer(1, topk_ids, 0);
        enc.set_buffer(2, topk_weights, 0);
        enc.set_buffer(3, down_trellis, 0);
        enc.set_buffer(4, down_svh, 0);
        enc.set_buffer(5, y_accum_f32, 0);
        enc.set_bytes(6, &dn_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d((hidden / 128) as usize, tk_total),
            tg_1d(128),
        );
    }
}

#[inline]
pub(crate) fn tg_1d(width: usize) -> MtlSize {
    MtlSize::new(width, 1, 1)
}

#[inline]
fn linear_uses_hadamard(mat: &MetalLinear) -> bool {
    matches!(mat, MetalLinear::Nvfp4 { use_hadamard: 1, .. })
}

#[inline]
fn gated_pair_uses_hadamard(pair: &MetalGatedPair) -> bool {
    matches!(pair, MetalGatedPair::Nvfp4 { use_hadamard: 1, .. })
}

fn encode_hadamard16_bf16(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    x_in: &MetalBuffer,
    x_out: &MetalBuffer,
    elem_count: usize,
) {
    let p = MslSoftcapParams {
        n: elem_count as u32,
        softcap: 0.0,
    };
    enc.set_pipeline(&kernels.hadamard16_bf16);
    enc.set_buffer(0, x_in, 0);
    enc.set_buffer(1, x_out, 0);
    enc.set_bytes(2, &p);
    let n_blks = elem_count.div_ceil(16);
    enc.dispatch_threadgroups(MtlSize::grid_1d(n_blks.div_ceil(256)), tg_1d(256));
}

#[inline]
fn compute_splitk_factor(
    allow_splitk: bool,
    epilogue: u32,
    t_count: usize,
    rows: u32,
    cols: u32,
    bn: usize,
    part_a_bytes: usize,
) -> usize {
    if !allow_splitk
        || epilogue != 0
        || !(2..16).contains(&t_count)
        || cols < 2048
        || (rows as usize).div_ceil(bn) > 64
    {
        return 1;
    }
    let row_bytes = (rows as usize).saturating_mul(t_count).saturating_mul(4);
    if row_bytes == 0 || row_bytes > part_a_bytes {
        return 1;
    }
    let max_ks = part_a_bytes / row_bytes;
    let target = (cols as usize / 1024).clamp(1, 4);
    let ks = target.min(max_ks);
    if ks >= 2 && (cols as usize) / ks >= 512 {
        ks
    } else {
        1
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_q8_0_multi_op(
    enc: &mut MetalComputeEncoder<'_>,
    multi_pso: &MetalPipeline,
    splitk_reduce_pso: &MetalPipeline,
    splitk_part_a: &MetalBuffer,
    allow_splitk: bool,
    concurrent: bool,
    x: &MetalBuffer,
    x_offset: usize,
    w: &MetalBuffer,
    w_up: Option<&MetalBuffer>,
    out_bf16: &MetalBuffer,
    out_f32: &MetalBuffer,
    t_count: usize,
    rows: u32,
    cols: u32,
    epilogue: u32,
) {
    let ks = if t_count < 16 {
        compute_splitk_factor(
            allow_splitk,
            epilogue,
            t_count,
            rows,
            cols,
            32,
            splitk_part_a.bytes,
        )
    } else {
        1
    };
    let params = MslLinearParams {
        t_count: t_count as u32,
        rows,
        cols,
        epilogue,
        use_hadamard: u32::from(w_up.is_some()),
        _pad0: ks as u32,
    };
    let dst_f32 = if ks > 1 { splitk_part_a } else { out_f32 };
    enc.set_pipeline(multi_pso);
    enc.set_buffer(0, x, x_offset);
    enc.set_buffer(1, w, 0);
    enc.set_buffer(2, out_bf16, 0);
    enc.set_buffer(3, dst_f32, 0);
    enc.set_bytes(4, &params);
    enc.set_buffer(5, w_up.unwrap_or(w), 0);
    enc.dispatch_threadgroups(
        MtlSize::new((rows as usize).div_ceil(32), t_count.div_ceil(16), ks),
        tg_1d(128),
    );
    if ks > 1 {
        if concurrent {
            enc.memory_barrier_buffers();
        }
        let red_p = MslSplitKReduceParams {
            t_count: t_count as u32,
            rows,
            k_splits: ks as u32,
            epilogue,
        };
        enc.set_pipeline(splitk_reduce_pso);
        enc.set_buffer(0, splitk_part_a, 0);
        enc.set_buffer(1, out_bf16, 0);
        enc.set_buffer(2, out_f32, 0);
        enc.set_bytes(3, &red_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d((rows as usize).div_ceil(256), t_count),
            tg_1d(256),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_gguf_native_op(
    enc: &mut MetalComputeEncoder<'_>,
    gemv_pso: &MetalPipeline,
    linear_pso: &MetalPipeline,
    mma_pso: &MetalPipeline,
    mma_few_pso: Option<&MetalPipeline>,
    splitk_reduce_pso: &MetalPipeline,
    splitk_part_a: &MetalBuffer,
    use_mma_few: bool,
    use_mma: bool,
    allow_splitk: bool,
    gemv_rows_per_tg: usize,
    x: &MetalBuffer,
    x_offset: usize,
    w: &MetalBuffer,
    w_up: Option<&MetalBuffer>,
    out_bf16: &MetalBuffer,
    out_f32: &MetalBuffer,
    t_count: usize,
    rows: u32,
    cols: u32,
    epilogue: u32,
) {
    let split_flag = u32::from(w_up.is_some());
    let w_up_buf = w_up.unwrap_or(w);
    if t_count == 1 {
        let params = MslLinearParams {
            t_count: 1,
            rows,
            cols,
            epilogue,
            use_hadamard: split_flag,
            _pad0: 0,
        };
        let rpt = if epilogue >= 2 {
            (gemv_rows_per_tg / 2).max(1)
        } else {
            gemv_rows_per_tg.max(1)
        };
        enc.set_pipeline(gemv_pso);
        enc.set_buffer(0, x, x_offset);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, out_bf16, 0);
        enc.set_buffer(3, out_f32, 0);
        enc.set_bytes(4, &params);
        enc.set_buffer(5, w_up_buf, 0);
        enc.dispatch_threadgroups(MtlSize::grid_1d((rows as usize).div_ceil(rpt)), tg_1d(128));
        return;
    }
    if t_count < 16
        && use_mma_few
        && let Some(few_pso) = mma_few_pso
    {
        let ks = compute_splitk_factor(
            allow_splitk,
            epilogue,
            t_count,
            rows,
            cols,
            32,
            splitk_part_a.bytes,
        );
        let params = MslLinearParams {
            t_count: t_count as u32,
            rows,
            cols,
            epilogue,
            use_hadamard: split_flag,
            _pad0: ks as u32,
        };
        let dst_f32 = if ks > 1 { splitk_part_a } else { out_f32 };
        enc.set_pipeline(few_pso);
        enc.set_buffer(0, x, x_offset);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, out_bf16, 0);
        enc.set_buffer(3, dst_f32, 0);
        enc.set_bytes(4, &params);
        enc.set_buffer(5, w_up_buf, 0);
        enc.dispatch_threadgroups(MtlSize::new((rows as usize).div_ceil(32), 1, ks), tg_1d(128));
        if ks > 1 {
            enc.memory_barrier_buffers();
            let red_p = MslSplitKReduceParams {
                t_count: t_count as u32,
                rows,
                k_splits: ks as u32,
                epilogue,
            };
            enc.set_pipeline(splitk_reduce_pso);
            enc.set_buffer(0, splitk_part_a, 0);
            enc.set_buffer(1, out_bf16, 0);
            enc.set_buffer(2, out_f32, 0);
            enc.set_bytes(3, &red_p);
            enc.dispatch_threadgroups(
                MtlSize::grid_2d((rows as usize).div_ceil(256), t_count),
                tg_1d(256),
            );
        }
        return;
    }
    let params = MslLinearParams {
        t_count: t_count as u32,
        rows,
        cols,
        epilogue,
        use_hadamard: split_flag,
        _pad0: 0,
    };
    let (pso, dispatch_grid) = if use_mma {
        (
            mma_pso,
            MtlSize::grid_2d((rows as usize).div_ceil(32), t_count.div_ceil(32)),
        )
    } else {
        (
            linear_pso,
            MtlSize::grid_2d((rows as usize).div_ceil(4), t_count.div_ceil(8)),
        )
    };
    enc.set_pipeline(pso);
    enc.set_buffer(0, x, x_offset);
    enc.set_buffer(1, w, 0);
    enc.set_buffer(2, out_bf16, 0);
    enc.set_buffer(3, out_f32, 0);
    enc.set_bytes(4, &params);
    enc.set_buffer(5, w_up_buf, 0);
    enc.dispatch_threadgroups(dispatch_grid, tg_1d(128));
}

#[allow(clippy::too_many_arguments)]
fn encode_mlx_affine_op(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    splitk_part_a: &MetalBuffer,
    allow_splitk: bool,
    x: &MetalBuffer,
    x_offset: usize,
    w: &MetalBuffer,
    scales: &MetalBuffer,
    biases: &MetalBuffer,
    up: Option<(&MetalBuffer, &MetalBuffer, &MetalBuffer)>,
    out_bf16: &MetalBuffer,
    out_f32: &MetalBuffer,
    t_count: usize,
    rows: u32,
    cols: u32,
    bits: u32,
    group_size: u32,
    epilogue: u32,
) {
    let gguf_k = kernels.gguf();
    let (w_up, scales_up, biases_up) = up.unwrap_or((w, scales, biases));
    let packed_meta = bits | (group_size << 8);
    if t_count == 1 {
        let params = MslLinearParams {
            t_count: 1,
            rows,
            cols,
            epilogue,
            use_hadamard: packed_meta,
            _pad0: 1,
        };
        let rpt = if epilogue >= 2 { 8 } else { 16 };
        enc.set_pipeline(&gguf_k.gemv_mlx_affine_vec);
        enc.set_buffer(0, x, x_offset);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, scales, 0);
        enc.set_buffer(3, biases, 0);
        enc.set_buffer(4, w_up, 0);
        enc.set_buffer(5, scales_up, 0);
        enc.set_buffer(6, biases_up, 0);
        enc.set_buffer(7, out_bf16, 0);
        enc.set_buffer(8, out_f32, 0);
        enc.set_bytes(9, &params);
        enc.dispatch_threadgroups(MtlSize::grid_1d((rows as usize).div_ceil(rpt)), tg_1d(128));
        return;
    }
    if (2..16).contains(&t_count) && kernels.supports_simdgroup_matrix && cols.is_multiple_of(64) {
        let ks = compute_splitk_factor(
            allow_splitk,
            epilogue,
            t_count,
            rows,
            cols,
            64,
            splitk_part_a.bytes,
        );
        let params = MslLinearParams {
            t_count: t_count as u32,
            rows,
            cols,
            epilogue,
            use_hadamard: packed_meta,
            _pad0: ks as u32,
        };
        let dst_f32 = if ks > 1 { splitk_part_a } else { out_f32 };
        enc.set_pipeline(&gguf_k.gemm_mma_few_mlx_affine);
        enc.set_buffer(0, x, x_offset);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, scales, 0);
        enc.set_buffer(3, biases, 0);
        enc.set_buffer(4, w_up, 0);
        enc.set_buffer(5, scales_up, 0);
        enc.set_buffer(6, biases_up, 0);
        enc.set_buffer(7, out_bf16, 0);
        enc.set_buffer(8, dst_f32, 0);
        enc.set_bytes(9, &params);
        enc.dispatch_threadgroups(MtlSize::new((rows as usize).div_ceil(32), 1, ks), tg_1d(128));
        if ks > 1 {
            enc.memory_barrier_buffers();
            let red_p = MslSplitKReduceParams {
                t_count: t_count as u32,
                rows,
                k_splits: ks as u32,
                epilogue,
            };
            enc.set_pipeline(&kernels.splitk_reduce_bf16);
            enc.set_buffer(0, splitk_part_a, 0);
            enc.set_buffer(1, out_bf16, 0);
            enc.set_buffer(2, out_f32, 0);
            enc.set_bytes(3, &red_p);
            enc.dispatch_threadgroups(
                MtlSize::grid_2d((rows as usize).div_ceil(256), t_count),
                tg_1d(256),
            );
        }
        return;
    }
    let params = MslLinearParams {
        t_count: t_count as u32,
        rows,
        cols,
        epilogue,
        use_hadamard: packed_meta,
        _pad0: 1,
    };
    let (pso, dispatch_grid) =
        if t_count >= 16 && kernels.supports_simdgroup_matrix && cols.is_multiple_of(64) {
            (
                &gguf_k.gemm_mma_mlx_affine,
                MtlSize::grid_2d((rows as usize).div_ceil(32), t_count.div_ceil(32)),
            )
        } else {
            (
                &gguf_k.linear_mlx_affine_bf16,
                MtlSize::grid_2d((rows as usize).div_ceil(4), t_count.div_ceil(16)),
            )
        };
    enc.set_pipeline(pso);
    enc.set_buffer(0, x, x_offset);
    enc.set_buffer(1, w, 0);
    enc.set_buffer(2, scales, 0);
    enc.set_buffer(3, biases, 0);
    enc.set_buffer(4, w_up, 0);
    enc.set_buffer(5, scales_up, 0);
    enc.set_buffer(6, biases_up, 0);
    enc.set_buffer(7, out_bf16, 0);
    enc.set_buffer(8, out_f32, 0);
    enc.set_bytes(9, &params);
    enc.dispatch_threadgroups(dispatch_grid, tg_1d(128));
}

#[allow(clippy::too_many_arguments)]
fn encode_linear_prehad(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    dummy: &MetalBuffer,
    exl3_scratch: Exl3ScratchRefs<'_>,
    mat: &MetalLinear,
    x: &MetalBuffer,
    x_had: Option<&MetalBuffer>,
    x_offset: usize,
    out_bf16: &MetalBuffer,
    out_f32: &MetalBuffer,
    t_count: usize,
    epilogue: u32,
) {
    encode_linear_prehad_opts(
        enc,
        kernels,
        dummy,
        exl3_scratch,
        mat,
        x,
        x_had,
        x_offset,
        out_bf16,
        out_f32,
        t_count,
        epilogue,
        false,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_linear_prehad_opts(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    dummy: &MetalBuffer,
    exl3_scratch: Exl3ScratchRefs<'_>,
    mat: &MetalLinear,
    x: &MetalBuffer,
    x_had: Option<&MetalBuffer>,
    x_offset: usize,
    out_bf16: &MetalBuffer,
    out_f32: &MetalBuffer,
    t_count: usize,
    epilogue: u32,
    allow_splitk: bool,
    concurrent: bool,
) {
    encode_linear_prehad_res_opts(
        enc,
        kernels,
        dummy,
        exl3_scratch,
        mat,
        x,
        x_had,
        x_offset,
        out_bf16,
        out_f32,
        dummy,
        t_count,
        epilogue,
        allow_splitk,
        concurrent,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_linear_prehad_res_opts(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    dummy: &MetalBuffer,
    exl3_scratch: Exl3ScratchRefs<'_>,
    mat: &MetalLinear,
    x: &MetalBuffer,
    x_had: Option<&MetalBuffer>,
    x_offset: usize,
    out_bf16: &MetalBuffer,
    out_f32: &MetalBuffer,
    res_bf16: &MetalBuffer,
    t_count: usize,
    epilogue: u32,
    allow_splitk: bool,
    concurrent: bool,
) {
    let rows = mat.rows();
    let cols = mat.cols();
    let t_u = t_count as u32;
    let grid = if t_count == 1 {
        MtlSize::grid_1d((rows as usize).div_ceil(8))
    } else {
        MtlSize::grid_2d((rows as usize).div_ceil(8), t_count.div_ceil(8))
    };

    match mat {
        MetalLinear::Bf16 { w, .. } => {
            if t_count >= 32
                && epilogue == 0
                && let Some(nax_pso) = &kernels.gemm_nax_bf16
            {
                let params = MslLinearParams {
                    t_count: t_u,
                    rows,
                    cols,
                    epilogue,
                    use_hadamard: 0,
                    _pad0: 0,
                };
                enc.set_pipeline(nax_pso);
                enc.set_buffer(0, x, x_offset);
                enc.set_buffer(1, w, 0);
                enc.set_buffer(2, out_bf16, 0);
                enc.set_bytes(3, &params);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d((rows as usize).div_ceil(64), t_count.div_ceil(32)),
                    tg_1d(128),
                );
            } else if (3..16).contains(&t_count)
                && kernels.supports_simdgroup_matrix
                && epilogue != 1
            {
                let ks = compute_splitk_factor(
                    allow_splitk,
                    epilogue,
                    t_count,
                    rows,
                    cols,
                    64,
                    exl3_scratch.part_a.bytes,
                );
                let params = MslLinearParams {
                    t_count: t_u,
                    rows,
                    cols,
                    epilogue,
                    use_hadamard: 0,
                    _pad0: ks as u32,
                };
                let dst_f32 = if ks > 1 { exl3_scratch.part_a } else { out_f32 };
                enc.set_pipeline(&kernels.gemm_mma_few_bf16);
                enc.set_buffer(0, x, x_offset);
                enc.set_buffer(1, w, 0);
                enc.set_buffer(2, out_bf16, 0);
                enc.set_buffer(3, dst_f32, 0);
                enc.set_bytes(4, &params);
                enc.dispatch_threadgroups(
                    MtlSize::new((rows as usize).div_ceil(64), 1, ks),
                    tg_1d(128),
                );
                if ks > 1 {
                    if concurrent {
                        enc.memory_barrier_buffers();
                    }
                    let red_p = MslSplitKReduceParams {
                        t_count: t_u,
                        rows,
                        k_splits: ks as u32,
                        epilogue,
                    };
                    enc.set_pipeline(&kernels.splitk_reduce_bf16);
                    enc.set_buffer(0, exl3_scratch.part_a, 0);
                    enc.set_buffer(1, out_bf16, 0);
                    enc.set_buffer(2, out_f32, 0);
                    enc.set_bytes(3, &red_p);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d((rows as usize).div_ceil(256), t_count),
                        tg_1d(256),
                    );
                }
            } else {
                let (pso, dispatch_grid, tg) = if t_count == 1 {
                    (&kernels.gemv_bf16, grid, tg_1d(256))
                } else if t_count >= 16 && kernels.supports_simdgroup_matrix && epilogue != 1 {
                    (
                        &kernels.gemm_mma_bf16,
                        MtlSize::grid_2d((rows as usize).div_ceil(32), t_count.div_ceil(32)),
                        tg_1d(128),
                    )
                } else {
                    (&kernels.linear_bf16, grid, tg_1d(256))
                };
                let params = MslLinearParams {
                    t_count: t_u,
                    rows,
                    cols,
                    epilogue,
                    use_hadamard: 0,
                    _pad0: 0,
                };
                enc.set_pipeline(pso);
                enc.set_buffer(0, x, x_offset);
                enc.set_buffer(1, w, 0);
                enc.set_buffer(2, out_bf16, 0);
                enc.set_buffer(3, out_f32, 0);
                enc.set_bytes(4, &params);
                enc.dispatch_threadgroups(dispatch_grid, tg);
            }
        }
        MetalLinear::Fp8 { w, scales, .. } => {
            if (2..16).contains(&t_count) && kernels.supports_simdgroup_matrix {
                let ks = compute_splitk_factor(
                    allow_splitk,
                    epilogue,
                    t_count,
                    rows,
                    cols,
                    64,
                    exl3_scratch.part_a.bytes,
                );
                let params = MslLinearParams {
                    t_count: t_u,
                    rows,
                    cols,
                    epilogue,
                    use_hadamard: 0,
                    _pad0: ks as u32,
                };
                let dst_f32 = if ks > 1 { exl3_scratch.part_a } else { out_f32 };
                enc.set_pipeline(&kernels.gemm_mma_few_fp8);
                enc.set_buffer(0, x, x_offset);
                enc.set_buffer(1, w, 0);
                enc.set_buffer(2, scales, 0);
                enc.set_buffer(3, out_bf16, 0);
                enc.set_buffer(4, dst_f32, 0);
                enc.set_bytes(5, &params);
                enc.dispatch_threadgroups(
                    MtlSize::new((rows as usize).div_ceil(64), 1, ks),
                    tg_1d(128),
                );
                if ks > 1 {
                    if concurrent {
                        enc.memory_barrier_buffers();
                    }
                    let red_p = MslSplitKReduceParams {
                        t_count: t_u,
                        rows,
                        k_splits: ks as u32,
                        epilogue,
                    };
                    enc.set_pipeline(&kernels.splitk_reduce_bf16);
                    enc.set_buffer(0, exl3_scratch.part_a, 0);
                    enc.set_buffer(1, out_bf16, 0);
                    enc.set_buffer(2, out_f32, 0);
                    enc.set_bytes(3, &red_p);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d((rows as usize).div_ceil(256), t_count),
                        tg_1d(256),
                    );
                }
            } else {
                let (pso, dispatch_grid, tg) = if t_count == 1 {
                    (&kernels.gemv_fp8, grid, tg_1d(256))
                } else if t_count >= 16 && kernels.supports_simdgroup_matrix && epilogue != 1 {
                    (
                        &kernels.gemm_mma_fp8,
                        MtlSize::grid_2d((rows as usize).div_ceil(32), t_count.div_ceil(32)),
                        tg_1d(128),
                    )
                } else {
                    (&kernels.linear_fp8, grid, tg_1d(256))
                };
                let params = MslLinearParams {
                    t_count: t_u,
                    rows,
                    cols,
                    epilogue,
                    use_hadamard: 0,
                    _pad0: 0,
                };
                enc.set_pipeline(pso);
                enc.set_buffer(0, x, x_offset);
                enc.set_buffer(1, w, 0);
                enc.set_buffer(2, scales, 0);
                enc.set_buffer(3, out_bf16, 0);
                enc.set_buffer(4, out_f32, 0);
                enc.set_bytes(5, &params);
                enc.dispatch_threadgroups(dispatch_grid, tg);
            }
        }
        MetalLinear::Nvfp4 {
            packed,
            scales,
            scale2,
            use_hadamard,
            ..
        } => {
            let use_prehad = t_count == 1 && *use_hadamard != 0 && x_offset == 0 && x_had.is_some();
            let (in_buf, had_flag) = if use_prehad {
                (x_had.unwrap(), 0u32)
            } else {
                (x, *use_hadamard)
            };
            if (2..16).contains(&t_count)
                && kernels.supports_simdgroup_matrix
                && cols.is_multiple_of(64)
            {
                let ks = compute_splitk_factor(
                    allow_splitk,
                    epilogue,
                    t_count,
                    rows,
                    cols,
                    32,
                    exl3_scratch.part_a.bytes,
                );
                let params = MslLinearParams {
                    t_count: t_u,
                    rows,
                    cols,
                    epilogue,
                    use_hadamard: had_flag,
                    _pad0: ks as u32,
                };
                let dst_f32 = if ks > 1 { exl3_scratch.part_a } else { out_f32 };
                enc.set_pipeline(&kernels.gemm_mma_few_nvfp4);
                enc.set_buffer(0, in_buf, x_offset);
                enc.set_buffer(1, packed, 0);
                enc.set_buffer(2, scales, 0);
                enc.set_buffer(3, scale2, 0);
                enc.set_buffer(4, out_bf16, 0);
                enc.set_buffer(5, dst_f32, 0);
                enc.set_bytes(6, &params);
                enc.dispatch_threadgroups(
                    MtlSize::grid_3d((rows as usize).div_ceil(32), 1, ks),
                    tg_1d(128),
                );
                if ks > 1 {
                    if concurrent {
                        enc.memory_barrier_buffers();
                    }
                    let red_p = MslSplitKReduceParams {
                        t_count: t_u,
                        rows,
                        k_splits: ks as u32,
                        epilogue,
                    };
                    enc.set_pipeline(&kernels.splitk_reduce_bf16);
                    enc.set_buffer(0, exl3_scratch.part_a, 0);
                    enc.set_buffer(1, out_bf16, 0);
                    enc.set_buffer(2, out_f32, 0);
                    enc.set_bytes(3, &red_p);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d((rows as usize).div_ceil(256), t_count),
                        tg_1d(256),
                    );
                }
            } else {
                let (pso, dispatch_grid, tg) = if t_count == 1 {
                    let rpt = if epilogue >= 2 { 8 } else { 16 };
                    (
                        &kernels.gemv_nvfp4_vec,
                        MtlSize::grid_1d((rows as usize).div_ceil(rpt)),
                        tg_1d(128),
                    )
                } else if t_count >= 16 && kernels.supports_simdgroup_matrix && epilogue != 1 {
                    (
                        &kernels.gemm_mma_nvfp4,
                        MtlSize::grid_2d((rows as usize).div_ceil(32), t_count.div_ceil(32)),
                        tg_1d(128),
                    )
                } else {
                    (&kernels.linear_nvfp4, grid, tg_1d(256))
                };
                let params = MslLinearParams {
                    t_count: t_u,
                    rows,
                    cols,
                    epilogue,
                    use_hadamard: had_flag,
                    _pad0: 0,
                };
                enc.set_pipeline(pso);
                enc.set_buffer(0, in_buf, x_offset);
                enc.set_buffer(1, packed, 0);
                enc.set_buffer(2, scales, 0);
                enc.set_buffer(3, scale2, 0);
                enc.set_buffer(4, out_bf16, 0);
                enc.set_buffer(5, out_f32, 0);
                enc.set_bytes(6, &params);
                enc.dispatch_threadgroups(dispatch_grid, tg);
            }
        }
        MetalLinear::Exl3 {
            trellis,
            suh,
            svh,
            k_bits,
            cb_id,
            ..
        } => {
            encode_exl3_raw_gemm_or_v12(
                enc,
                kernels,
                x,
                x_offset,
                suh,
                trellis,
                svh,
                exl3_scratch.x_rot,
                exl3_scratch.part_a,
                out_bf16,
                out_f32,
                res_bf16,
                t_count,
                rows,
                cols,
                *k_bits,
                *cb_id,
                epilogue,
                concurrent,
            );
        }
        MetalLinear::Q4K { w, .. } => {
            let gg = kernels.gguf();
            encode_gguf_native_op(
                enc,
                &gg.gemv_q4k_vec,
                &gg.linear_q4k_bf16,
                &gg.gemm_mma_q4k,
                Some(&gg.gemm_mma_few_q4k),
                &kernels.splitk_reduce_bf16,
                exl3_scratch.part_a,
                t_count >= 2 && kernels.supports_simdgroup_matrix && cols.is_multiple_of(256),
                t_count >= 16 && kernels.supports_simdgroup_matrix,
                allow_splitk,
                16,
                x,
                x_offset,
                w,
                None,
                out_bf16,
                out_f32,
                t_count,
                rows,
                cols,
                epilogue,
            );
        }
        MetalLinear::Iq4Nl { w, .. } => {
            let gg = kernels.gguf();
            encode_gguf_native_op(
                enc,
                &gg.gemv_iq4nl_vec,
                &gg.linear_iq4nl_bf16,
                &gg.gemm_mma_iq4nl,
                Some(&gg.gemm_mma_few_iq4nl),
                &kernels.splitk_reduce_bf16,
                exl3_scratch.part_a,
                t_count >= 2 && kernels.supports_simdgroup_matrix && cols.is_multiple_of(64),
                t_count >= 16 && kernels.supports_simdgroup_matrix,
                allow_splitk,
                8,
                x,
                x_offset,
                w,
                None,
                out_bf16,
                out_f32,
                t_count,
                rows,
                cols,
                epilogue,
            );
        }
        MetalLinear::Iq4Xs { w, .. } => {
            let gg = kernels.gguf();
            encode_gguf_native_op(
                enc,
                &gg.gemv_iq4xs_vec,
                &gg.linear_iq4xs_bf16,
                &gg.gemm_mma_iq4xs,
                Some(&gg.gemm_mma_few_iq4xs),
                &kernels.splitk_reduce_bf16,
                exl3_scratch.part_a,
                t_count >= 2 && kernels.supports_simdgroup_matrix && cols.is_multiple_of(256),
                t_count >= 16 && kernels.supports_simdgroup_matrix,
                allow_splitk,
                8,
                x,
                x_offset,
                w,
                None,
                out_bf16,
                out_f32,
                t_count,
                rows,
                cols,
                epilogue,
            );
        }
        MetalLinear::Q5K { w, .. } => {
            let gg = kernels.gguf();
            encode_gguf_native_op(
                enc,
                &gg.gemv_q5k_vec,
                &gg.linear_q5k_bf16,
                &gg.gemm_mma_q5k,
                Some(&gg.gemm_mma_few_q5k),
                &kernels.splitk_reduce_bf16,
                exl3_scratch.part_a,
                t_count >= 2 && kernels.supports_simdgroup_matrix && cols.is_multiple_of(256),
                t_count >= 16
                    && kernels.supports_simdgroup_matrix
                    && cols.is_multiple_of(256)
                    && rows.is_multiple_of(32),
                allow_splitk,
                16,
                x,
                x_offset,
                w,
                None,
                out_bf16,
                out_f32,
                t_count,
                rows,
                cols,
                epilogue,
            );
        }
        MetalLinear::MlxAffine {
            w,
            scales,
            biases,
            bits,
            group_size,
            ..
        } => {
            encode_mlx_affine_op(
                enc,
                kernels,
                exl3_scratch.part_a,
                allow_splitk,
                x,
                x_offset,
                w,
                scales,
                biases,
                None,
                out_bf16,
                out_f32,
                t_count,
                rows,
                cols,
                *bits,
                *group_size,
                epilogue,
            );
        }
        MetalLinear::Q6K { w, .. } => {
            let gg = kernels.gguf();
            encode_gguf_native_op(
                enc,
                &gg.gemv_q6k_vec,
                &gg.linear_q6k_bf16,
                &gg.gemm_mma_q6k,
                Some(&gg.gemm_mma_few_q6k),
                &kernels.splitk_reduce_bf16,
                exl3_scratch.part_a,
                t_count >= 2 && kernels.supports_simdgroup_matrix && cols.is_multiple_of(256),
                t_count >= 16
                    && kernels.supports_simdgroup_matrix
                    && cols.is_multiple_of(256)
                    && rows.is_multiple_of(32),
                allow_splitk,
                16,
                x,
                x_offset,
                w,
                None,
                out_bf16,
                out_f32,
                t_count,
                rows,
                cols,
                epilogue,
            );
        }
        MetalLinear::Q8_0 { w, .. } => {
            let gg = kernels.gguf();
            let use_mma = t_count >= 16
                && kernels.supports_simdgroup_matrix
                && cols.is_multiple_of(64)
                && rows.is_multiple_of(32);
            if t_count >= 2 && (t_count < 16 || !use_mma) && cols.is_multiple_of(32) {
                encode_q8_0_multi_op(
                    enc,
                    &gg.gemv_q8_0_multi,
                    &kernels.splitk_reduce_bf16,
                    exl3_scratch.part_a,
                    allow_splitk,
                    concurrent,
                    x,
                    x_offset,
                    w,
                    None,
                    out_bf16,
                    out_f32,
                    t_count,
                    rows,
                    cols,
                    epilogue,
                );
            } else {
                encode_gguf_native_op(
                    enc,
                    &gg.gemv_q8_0_vec,
                    &gg.linear_q8_0_bf16,
                    &gg.gemm_mma_q8_0,
                    Some(&gg.gemm_mma_few_q8_0),
                    &kernels.splitk_reduce_bf16,
                    exl3_scratch.part_a,
                    false,
                    use_mma,
                    allow_splitk,
                    16,
                    x,
                    x_offset,
                    w,
                    None,
                    out_bf16,
                    out_f32,
                    t_count,
                    rows,
                    cols,
                    epilogue,
                );
            }
        }
    }
    let _ = dummy;
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_linear(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    dummy: &MetalBuffer,
    exl3_scratch: Exl3ScratchRefs<'_>,
    mat: &MetalLinear,
    x: &MetalBuffer,
    x_offset: usize,
    out_bf16: &MetalBuffer,
    out_f32: &MetalBuffer,
    t_count: usize,
    epilogue: u32,
) {
    encode_linear_prehad(
        enc,
        kernels,
        dummy,
        exl3_scratch,
        mat,
        x,
        None,
        x_offset,
        out_bf16,
        out_f32,
        t_count,
        epilogue,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gated_pair_prehad(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    dummy: &MetalBuffer,
    exl3_scratch: Exl3ScratchRefs<'_>,
    pair: &MetalGatedPair,
    x: &MetalBuffer,
    x_had: Option<&MetalBuffer>,
    out_bf16: &MetalBuffer,
    t_count: usize,
    epilogue: u32,
) {
    let _wrote_blk_sum = encode_gated_pair_prehad_opts(
        enc,
        kernels,
        dummy,
        exl3_scratch,
        pair,
        x,
        x_had,
        out_bf16,
        t_count,
        epilogue,
        None,
        None,
        None,
        true,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_gated_pair_prehad_opts(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    dummy: &MetalBuffer,
    exl3_scratch: Exl3ScratchRefs<'_>,
    pair: &MetalGatedPair,
    x: &MetalBuffer,
    x_had: Option<&MetalBuffer>,
    out_bf16: &MetalBuffer,
    t_count: usize,
    epilogue: u32,
    down_suh_rot: Option<(&MetalBuffer, &MetalBuffer)>,
    down_blk_sum: Option<&MetalBuffer>,
    pair_sum: Option<&MetalBuffer>,
    concurrent: bool,
    prepped_rot: bool,
) -> bool {
    let t_u = t_count as u32;
    let (inter, cols) = match pair {
        MetalGatedPair::Bf16 { inter, cols, .. }
        | MetalGatedPair::Fp8 { inter, cols, .. }
        | MetalGatedPair::Nvfp4 { inter, cols, .. }
        | MetalGatedPair::Exl3 { inter, cols, .. }
        | MetalGatedPair::Q4K { inter, cols, .. }
        | MetalGatedPair::Iq4Nl { inter, cols, .. }
        | MetalGatedPair::Iq4Xs { inter, cols, .. }
        | MetalGatedPair::Q5K { inter, cols, .. }
        | MetalGatedPair::Q6K { inter, cols, .. }
        | MetalGatedPair::Q8_0 { inter, cols, .. }
        | MetalGatedPair::MlxAffine { inter, cols, .. } => (*inter, *cols),
    };
    let grid = if t_count == 1 {
        MtlSize::grid_1d((inter as usize).div_ceil(8))
    } else {
        MtlSize::grid_2d((inter as usize).div_ceil(8), t_count.div_ceil(8))
    };

    match pair {
        MetalGatedPair::Bf16 { w, .. } => {
            if (3..16).contains(&t_count) && kernels.supports_simdgroup_matrix {
                let params = MslLinearParams {
                    t_count: t_u,
                    rows: inter,
                    cols,
                    epilogue,
                    use_hadamard: 0,
                    _pad0: 1,
                };
                enc.set_pipeline(&kernels.gemm_mma_few_bf16);
                enc.set_buffer(0, x, 0);
                enc.set_buffer(1, w, 0);
                enc.set_buffer(2, out_bf16, 0);
                enc.set_buffer(3, dummy, 0);
                enc.set_bytes(4, &params);
                enc.dispatch_threadgroups(
                    MtlSize::new((inter as usize).div_ceil(64), 1, 1),
                    tg_1d(128),
                );
            } else {
                let (pso, dispatch_grid, tg) = if t_count == 1 {
                    (&kernels.gemv_bf16, grid, tg_1d(256))
                } else if t_count >= 16 && kernels.supports_simdgroup_matrix && epilogue != 1 {
                    (
                        &kernels.gemm_mma_bf16,
                        MtlSize::grid_2d((inter as usize).div_ceil(32), t_count.div_ceil(32)),
                        tg_1d(128),
                    )
                } else {
                    (&kernels.linear_bf16, grid, tg_1d(256))
                };
                let params = MslLinearParams {
                    t_count: t_u,
                    rows: inter,
                    cols,
                    epilogue,
                    use_hadamard: 0,
                    _pad0: 0,
                };
                enc.set_pipeline(pso);
                enc.set_buffer(0, x, 0);
                enc.set_buffer(1, w, 0);
                enc.set_buffer(2, out_bf16, 0);
                enc.set_buffer(3, dummy, 0);
                enc.set_bytes(4, &params);
                enc.dispatch_threadgroups(dispatch_grid, tg);
            }
        }
        MetalGatedPair::Fp8 { w, scales, .. } => {
            if (2..16).contains(&t_count) && kernels.supports_simdgroup_matrix {
                let params = MslLinearParams {
                    t_count: t_u,
                    rows: inter,
                    cols,
                    epilogue,
                    use_hadamard: 0,
                    _pad0: 1,
                };
                enc.set_pipeline(&kernels.gemm_mma_few_fp8);
                enc.set_buffer(0, x, 0);
                enc.set_buffer(1, w, 0);
                enc.set_buffer(2, scales, 0);
                enc.set_buffer(3, out_bf16, 0);
                enc.set_buffer(4, dummy, 0);
                enc.set_bytes(5, &params);
                enc.dispatch_threadgroups(
                    MtlSize::new((inter as usize).div_ceil(64), 1, 1),
                    tg_1d(128),
                );
            } else {
                let (pso, dispatch_grid, tg) = if t_count == 1 {
                    (&kernels.gemv_fp8, grid, tg_1d(256))
                } else if t_count >= 16 && kernels.supports_simdgroup_matrix && epilogue != 1 {
                    (
                        &kernels.gemm_mma_fp8,
                        MtlSize::grid_2d((inter as usize).div_ceil(32), t_count.div_ceil(32)),
                        tg_1d(128),
                    )
                } else {
                    (&kernels.linear_fp8, grid, tg_1d(256))
                };
                let params = MslLinearParams {
                    t_count: t_u,
                    rows: inter,
                    cols,
                    epilogue,
                    use_hadamard: 0,
                    _pad0: 0,
                };
                enc.set_pipeline(pso);
                enc.set_buffer(0, x, 0);
                enc.set_buffer(1, w, 0);
                enc.set_buffer(2, scales, 0);
                enc.set_buffer(3, out_bf16, 0);
                enc.set_buffer(4, dummy, 0);
                enc.set_bytes(5, &params);
                enc.dispatch_threadgroups(dispatch_grid, tg);
            }
        }
        MetalGatedPair::Nvfp4 {
            packed,
            scales,
            scale2,
            use_hadamard,
            ..
        } => {
            let use_prehad = t_count == 1 && *use_hadamard != 0 && x_had.is_some();
            let (in_buf, had_flag) = if use_prehad {
                (x_had.unwrap(), 0u32)
            } else {
                (x, *use_hadamard)
            };
            let (pso, dispatch_grid, tg) = if t_count == 1 {
                (
                    &kernels.gemv_nvfp4_vec,
                    MtlSize::grid_1d((inter as usize).div_ceil(8)),
                    tg_1d(128),
                )
            } else if t_count < 16
                && kernels.supports_simdgroup_matrix
                && cols.is_multiple_of(64)
            {
                (
                    &kernels.gemm_mma_few_nvfp4,
                    MtlSize::grid_3d((inter as usize).div_ceil(32), 1, 1),
                    tg_1d(128),
                )
            } else if t_count >= 16 && kernels.supports_simdgroup_matrix {
                (
                    &kernels.gemm_mma_nvfp4,
                    MtlSize::grid_2d((inter as usize).div_ceil(32), t_count.div_ceil(32)),
                    tg_1d(128),
                )
            } else {
                (&kernels.linear_nvfp4, grid, tg_1d(256))
            };
            let params = MslLinearParams {
                t_count: t_u,
                rows: inter,
                cols,
                epilogue,
                use_hadamard: had_flag,
                _pad0: 1,
            };
            enc.set_pipeline(pso);
            enc.set_buffer(0, in_buf, 0);
            enc.set_buffer(1, packed, 0);
            enc.set_buffer(2, scales, 0);
            enc.set_buffer(3, scale2, 0);
            enc.set_buffer(4, out_bf16, 0);
            enc.set_buffer(5, dummy, 0);
            enc.set_bytes(6, &params);
            enc.dispatch_threadgroups(dispatch_grid, tg);
        }
        MetalGatedPair::Exl3 {
            gate_trellis,
            gate_suh,
            gate_svh,
            up_trellis,
            up_suh,
            up_svh,
            gate_k_bits,
            gate_cb_id,
            up_k_bits,
            up_cb_id,
            interleaved_trellis,
            ..
        } => {
            let prep_params = MslExl3LinearParams {
                t_count: t_u,
                rows: inter,
                cols,
                k_bits: *gate_k_bits,
                cb_id: *gate_cb_id,
                epilogue: 0,
                k_splits: 1,
                _pad0: 0,
            };
            let t1_interleaved_pso = if *interleaved_trellis {
                kernels.exl3_gated_t1_interleaved_pipeline(*gate_k_bits, *gate_cb_id)
            } else {
                None
            };
            let use_interleaved_h16 = t1_interleaved_pso.is_some()
                && (t_count == 1 || kernels.supports_simdgroup_matrix);
            if use_interleaved_h16 {
                if !prepped_rot {
                    enc.set_pipeline(&kernels.exl3().exl3_prep_wht128_pair_h16);
                    enc.set_buffer(0, x, 0);
                    enc.set_buffer(1, gate_suh, 0);
                    enc.set_buffer(2, up_suh, 0);
                    enc.set_buffer(3, exl3_scratch.x_rot, 0);
                    enc.set_buffer(4, exl3_scratch.x_rot_b, 0);
                    enc.set_bytes(5, &prep_params);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d(((cols / 128) as usize).div_ceil(4), t_count),
                        tg_1d(128),
                    );
                    enc.memory_barrier_buffers();
                }

                let n_tiles = inter / 16;
                let k_tiles = cols / 16;
                let max_by_buf = (exl3_scratch.part_a.bytes.min(exl3_scratch.part_b.bytes)
                    / (t_count * (inter as usize) * 4).max(1))
                .max(1) as u32;

                if t_count == 1 {
                    let t1_pso = t1_interleaved_pso.expect("checked above");
                    let (ks, fuse_down_pad1) = if down_suh_rot.is_some() && n_tiles >= 272 {
                        if k_tiles >= 32 {
                            let target = if *gate_cb_id == 2 { 2u32 } else { 4u32 };
                            let k = target.min(k_tiles / 4).min(max_by_buf).max(1);
                            (k, u32::from(k <= 1))
                        } else {
                            (1u32, 1u32)
                        }
                    } else if down_suh_rot.is_some() {
                        let k = (272u32 / n_tiles.max(1))
                            .clamp(2, 8)
                            .min(k_tiles / 4)
                            .min(max_by_buf)
                            .max(1);
                        (k, u32::from(k <= 1))
                    } else if (n_tiles < 76 && k_tiles >= 8) || (k_tiles >= 32 && n_tiles < 2048) {
                        let k = (304u32 / n_tiles.max(1))
                            .clamp(2, 8)
                            .min(k_tiles / 4)
                            .min(max_by_buf)
                            .max(1);
                        (k, 0u32)
                    } else {
                        (1u32, 0u32)
                    };
                    let params = MslExl3GatedParams {
                        t_count: 1,
                        inter,
                        cols,
                        gate_k_bits: *gate_k_bits,
                        gate_cb_id: *gate_cb_id,
                        up_k_bits: *up_k_bits,
                        up_cb_id: *up_cb_id,
                        epilogue,
                        _pad0: ks,
                        _pad1: fuse_down_pad1,
                    };
                    let (down_suh_buf, t1_out_buf) = match (ks <= 1, down_suh_rot) {
                        (true, Some((d_suh, d_rot))) => (d_suh, d_rot),
                        _ => (dummy, out_bf16),
                    };
                    let use_pk_nox = ks > 1
                        && *gate_cb_id == 2
                        && *up_cb_id == 2
                        && cols.is_multiple_of(128)
                        && down_suh_rot.is_some();
                    let gated_pk_nox_pso = use_pk_nox
                        .then(|| kernels.exl3_gated_pk_nox_pipeline(*gate_k_bits, *gate_cb_id))
                        .flatten();
                    let use_gated_u4 = ks > 1 && *gate_cb_id != 2 && n_tiles < 272;
                    let gated_u4_pso = use_gated_u4
                        .then(|| kernels.exl3_gated_u4_1nt_pipeline(*gate_k_bits, *gate_cb_id))
                        .flatten();
                    if let (Some(pk_nox_pso), Some((d_suh, d_rot)), Some(blk_sum_buf)) =
                        (gated_pk_nox_pso, down_suh_rot, down_blk_sum)
                    {
                        enc.set_pipeline(pk_nox_pso);
                        enc.set_buffer(0, exl3_scratch.x_rot, 0);
                        enc.set_buffer(1, exl3_scratch.x_rot_b, 0);
                        enc.set_buffer(2, gate_trellis, 0);
                        enc.set_buffer(3, exl3_scratch.part_a, 0);
                        enc.set_buffer(4, exl3_scratch.part_b, 0);
                        enc.set_bytes(5, &params);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d(n_tiles as usize, ks as usize),
                            tg_1d(128),
                        );
                        enc.memory_barrier_buffers();
                        enc.set_pipeline(&kernels.exl3().exl3_finish_gated_silu_prep_down_xsum_h16);
                        enc.set_buffer(0, exl3_scratch.part_a, 0);
                        enc.set_buffer(1, exl3_scratch.part_b, 0);
                        enc.set_buffer(2, gate_svh, 0);
                        enc.set_buffer(3, up_svh, 0);
                        enc.set_buffer(4, d_suh, 0);
                        enc.set_buffer(5, d_rot, 0);
                        let fin_params = MslExl3GatedParams {
                            _pad1: u32::from(pair_sum.is_some()),
                            ..params
                        };
                        enc.set_bytes(6, &fin_params);
                        enc.set_buffer(7, pair_sum.unwrap_or(exl3_scratch.x_rot), 0);
                        enc.set_buffer(8, exl3_scratch.x_rot_b, 0);
                        enc.set_buffer(9, blk_sum_buf, 0);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d((inter / 128) as usize, 1),
                            tg_1d(32),
                        );
                        return true;
                    } else {
                        let active_t1_pso = gated_u4_pso.unwrap_or(t1_pso);
                        enc.set_pipeline(active_t1_pso);
                        enc.set_buffer(0, exl3_scratch.x_rot, 0);
                        enc.set_buffer(1, exl3_scratch.x_rot_b, 0);
                        enc.set_buffer(2, gate_trellis, 0);
                        enc.set_buffer(3, gate_svh, 0);
                        enc.set_buffer(4, up_svh, 0);
                        enc.set_buffer(5, down_suh_buf, 0);
                        enc.set_buffer(6, t1_out_buf, 0);
                        enc.set_buffer(7, exl3_scratch.part_a, 0);
                        enc.set_buffer(8, exl3_scratch.part_b, 0);
                        enc.set_bytes(9, &params);
                        if ks > 1 {
                            let stage1_tg = if gated_u4_pso.is_some() { 256 } else { 128 };
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d(n_tiles as usize, ks as usize),
                                tg_1d(stage1_tg),
                            );
                            enc.memory_barrier_buffers();
                            if let Some((d_suh, d_rot)) = down_suh_rot {
                                enc.set_pipeline(&kernels.exl3().exl3_finish_gated_silu_prep_down_h16);
                                enc.set_buffer(0, exl3_scratch.part_a, 0);
                                enc.set_buffer(1, exl3_scratch.part_b, 0);
                                enc.set_buffer(2, gate_svh, 0);
                                enc.set_buffer(3, up_svh, 0);
                                enc.set_buffer(4, d_suh, 0);
                                enc.set_buffer(5, d_rot, 0);
                                enc.set_bytes(6, &params);
                            } else {
                                enc.set_pipeline(&kernels.exl3().exl3_finish_gated_wht128_svh);
                                enc.set_buffer(0, exl3_scratch.part_a, 0);
                                enc.set_buffer(1, exl3_scratch.part_b, 0);
                                enc.set_buffer(2, gate_svh, 0);
                                enc.set_buffer(3, up_svh, 0);
                                enc.set_buffer(4, out_bf16, 0);
                                enc.set_bytes(5, &params);
                            }
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d((inter / 128) as usize, 1),
                                tg_1d(32),
                            );
                        } else {
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d((inter / 128) as usize, 1),
                                tg_1d(256),
                            );
                        }
                    }
                } else {
                    let use_mt_nox = (2..=16).contains(&t_count)
                        && *gate_cb_id == 2
                        && *up_cb_id == 2
                        && cols.is_multiple_of(128)
                        && down_suh_rot.is_some()
                        && kernels
                            .exl3_gated_pk_nox_mt_pipeline(t_count.min(8), *gate_k_bits, *gate_cb_id)
                            .is_some();
                    let ks = if use_mt_nox || (2..=8).contains(&t_count) {
                        if k_tiles >= 8 {
                            (2176u32 / n_tiles.max(1))
                                .clamp(2, 4)
                                .min(k_tiles / 4)
                                .min(max_by_buf)
                                .max(1)
                        } else {
                            1
                        }
                    } else if t_count <= 16 && n_tiles < 152 && k_tiles >= 8 {
                        (152u32 / n_tiles.max(1))
                            .clamp(1, 4)
                            .min(k_tiles / 4)
                            .min(max_by_buf)
                            .max(1)
                    } else {
                        1
                    };
                    if use_mt_nox
                        && let (Some((d_suh, d_rot)), Some(blk_sum_buf)) =
                            (down_suh_rot, down_blk_sum)
                    {
                        let pso = kernels
                            .exl3_gated_pk_nox_mt_pipeline(
                                t_count.min(8),
                                *gate_k_bits,
                                *gate_cb_id,
                            )
                            .expect("checked above");
                        let mut t0 = 0usize;
                        while t0 < t_count {
                            let tc = (t_count - t0).min(8);
                            let cp = MslExl3GatedParams {
                                t_count: tc as u32,
                                inter,
                                cols,
                                gate_k_bits: *gate_k_bits,
                                gate_cb_id: *gate_cb_id,
                                up_k_bits: *up_k_bits,
                                up_cb_id: *up_cb_id,
                                epilogue,
                                _pad0: ks,
                                _pad1: 0,
                            };
                            let part_off = t0 * (ks as usize) * (inter as usize) * 4;
                            enc.set_pipeline(pso);
                            enc.set_buffer(0, exl3_scratch.x_rot, t0 * (cols as usize) * 2);
                            enc.set_buffer(1, exl3_scratch.x_rot_b, t0 * (cols as usize) * 2);
                            enc.set_buffer(2, gate_trellis, 0);
                            enc.set_buffer(3, exl3_scratch.part_a, part_off);
                            enc.set_buffer(4, exl3_scratch.part_b, part_off);
                            enc.set_bytes(5, &cp);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_3d(n_tiles as usize, 1, ks as usize),
                                tg_1d(128),
                            );
                            t0 += tc;
                        }
                        if concurrent {
                            enc.memory_barrier_buffers();
                        }
                        let fin_params = MslExl3GatedParams {
                            t_count: t_u,
                            inter,
                            cols,
                            gate_k_bits: *gate_k_bits,
                            gate_cb_id: *gate_cb_id,
                            up_k_bits: *up_k_bits,
                            up_cb_id: *up_cb_id,
                            epilogue,
                            _pad0: ks,
                            _pad1: u32::from(pair_sum.is_some()),
                        };
                        enc.set_pipeline(&kernels.exl3().exl3_finish_gated_silu_prep_down_xsum_h16);
                        enc.set_buffer(0, exl3_scratch.part_a, 0);
                        enc.set_buffer(1, exl3_scratch.part_b, 0);
                        enc.set_buffer(2, gate_svh, 0);
                        enc.set_buffer(3, up_svh, 0);
                        enc.set_buffer(4, d_suh, 0);
                        enc.set_buffer(5, d_rot, 0);
                        enc.set_bytes(6, &fin_params);
                        enc.set_buffer(7, pair_sum.unwrap_or(exl3_scratch.x_rot), 0);
                        enc.set_buffer(8, exl3_scratch.x_rot_b, 0);
                        enc.set_buffer(9, blk_sum_buf, 0);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d((inter / 128) as usize, t_count),
                            tg_1d(32),
                        );
                        return true;
                    }
                    if (2..=8).contains(&t_count) {
                        let mt_params = MslExl3GatedParams {
                            t_count: t_u,
                            inter,
                            cols,
                            gate_k_bits: *gate_k_bits,
                            gate_cb_id: *gate_cb_id,
                            up_k_bits: *up_k_bits,
                            up_cb_id: *up_cb_id,
                            epilogue,
                            _pad0: ks,
                            _pad1: 0,
                        };
                        enc.set_pipeline(kernels.exl3_gated_interleaved_mt_reg_pipeline(
                            t_count,
                            *gate_k_bits,
                            *gate_cb_id,
                        ));
                        enc.set_buffer(0, exl3_scratch.x_rot, 0);
                        enc.set_buffer(1, exl3_scratch.x_rot_b, 0);
                        enc.set_buffer(2, gate_trellis, 0);
                        enc.set_buffer(3, exl3_scratch.part_a, 0);
                        enc.set_buffer(4, exl3_scratch.part_b, 0);
                        enc.set_bytes(5, &mt_params);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_3d(n_tiles as usize, 1, ks as usize),
                            tg_1d(128),
                        );
                    } else if t_count <= 16 {
                        let mt_params = MslExl3GatedParams {
                            t_count: t_u,
                            inter,
                            cols,
                            gate_k_bits: *gate_k_bits,
                            gate_cb_id: *gate_cb_id,
                            up_k_bits: *up_k_bits,
                            up_cb_id: *up_cb_id,
                            epilogue,
                            _pad0: ks,
                            _pad1: 0,
                        };
                        enc.set_pipeline(&kernels.exl3().exl3_gated_coal_interleaved_mt);
                        enc.set_buffer(0, exl3_scratch.x_rot, 0);
                        enc.set_buffer(1, exl3_scratch.x_rot_b, 0);
                        enc.set_buffer(2, gate_trellis, 0);
                        enc.set_buffer(3, exl3_scratch.part_a, 0);
                        enc.set_buffer(4, exl3_scratch.part_b, 0);
                        enc.set_bytes(5, &mt_params);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_3d(n_tiles as usize, 1, ks as usize),
                            tg_1d(128),
                        );
                    } else {
                        let mut t0 = 0usize;
                        while t0 < t_count {
                            let tc = (t_count - t0).min(16);
                            let mt_params = MslExl3GatedParams {
                                t_count: tc as u32,
                                inter,
                                cols,
                                gate_k_bits: *gate_k_bits,
                                gate_cb_id: *gate_cb_id,
                                up_k_bits: *up_k_bits,
                                up_cb_id: *up_cb_id,
                                epilogue,
                                _pad0: 1,
                                _pad1: 0,
                            };
                            enc.set_pipeline(&kernels.exl3().exl3_gated_coal_interleaved_mt);
                            enc.set_buffer(0, exl3_scratch.x_rot, t0 * (cols as usize) * 2);
                            enc.set_buffer(1, exl3_scratch.x_rot_b, t0 * (cols as usize) * 2);
                            enc.set_buffer(2, gate_trellis, 0);
                            enc.set_buffer(3, exl3_scratch.part_a, t0 * (inter as usize) * 4);
                            enc.set_buffer(4, exl3_scratch.part_b, t0 * (inter as usize) * 4);
                            enc.set_bytes(5, &mt_params);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_3d(n_tiles as usize, 1, 1),
                                tg_1d(128),
                            );
                            t0 += tc;
                        }
                    }
                    if concurrent {
                        enc.memory_barrier_buffers();
                    }
                    let fin_params = MslExl3GatedParams {
                        t_count: t_u,
                        inter,
                        cols,
                        gate_k_bits: *gate_k_bits,
                        gate_cb_id: *gate_cb_id,
                        up_k_bits: *up_k_bits,
                        up_cb_id: *up_cb_id,
                        epilogue,
                        _pad0: ks,
                        _pad1: 0,
                    };
                    if let Some((d_suh, d_rot)) = down_suh_rot {
                        enc.set_pipeline(&kernels.exl3().exl3_finish_gated_silu_prep_down_h16);
                        enc.set_buffer(0, exl3_scratch.part_a, 0);
                        enc.set_buffer(1, exl3_scratch.part_b, 0);
                        enc.set_buffer(2, gate_svh, 0);
                        enc.set_buffer(3, up_svh, 0);
                        enc.set_buffer(4, d_suh, 0);
                        enc.set_buffer(5, d_rot, 0);
                        enc.set_bytes(6, &fin_params);
                    } else {
                        enc.set_pipeline(&kernels.exl3().exl3_finish_gated_wht128_svh);
                        enc.set_buffer(0, exl3_scratch.part_a, 0);
                        enc.set_buffer(1, exl3_scratch.part_b, 0);
                        enc.set_buffer(2, gate_svh, 0);
                        enc.set_buffer(3, up_svh, 0);
                        enc.set_buffer(4, out_bf16, 0);
                        enc.set_bytes(5, &fin_params);
                    }
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d((inter / 128) as usize, t_count),
                        tg_1d(32),
                    );
                }
            } else {
                enc.set_pipeline(&kernels.exl3().exl3_prep_wht128_pair_bf16);
                enc.set_buffer(0, x, 0);
                enc.set_buffer(1, gate_suh, 0);
                enc.set_buffer(2, up_suh, 0);
                enc.set_buffer(3, exl3_scratch.x_rot, 0);
                enc.set_buffer(4, exl3_scratch.x_rot_b, 0);
                enc.set_bytes(5, &prep_params);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(((cols / 128) as usize).div_ceil(4), t_count),
                    tg_1d(128),
                );
                enc.memory_barrier_buffers();
                if t_count == 1 {
                    let n_tiles = inter / 16;
                    let k_tiles = cols / 16;
                    let max_by_buf = (exl3_scratch.part_a.bytes.min(exl3_scratch.part_b.bytes)
                        / ((inter as usize) * 4).max(1))
                    .max(1) as u32;
                    let ks = if (n_tiles < 76 && k_tiles >= 8) || (k_tiles >= 32 && n_tiles < 2048)
                    {
                        (960u32 / n_tiles.max(1))
                            .clamp(2, 8)
                            .min(k_tiles / 4)
                            .min(max_by_buf)
                            .max(1)
                    } else {
                        1
                    };
                    let params = MslExl3GatedParams {
                        t_count: 1,
                        inter,
                        cols,
                        gate_k_bits: *gate_k_bits,
                        gate_cb_id: *gate_cb_id,
                        up_k_bits: *up_k_bits,
                        up_cb_id: *up_cb_id,
                        epilogue,
                        _pad0: ks,
                        _pad1: 0,
                    };
                    enc.set_pipeline(kernels.exl3_gated_t1_pipeline(
                        *gate_k_bits,
                        *gate_cb_id,
                        *up_k_bits,
                        *up_cb_id,
                    ));
                    enc.set_buffer(0, exl3_scratch.x_rot, 0);
                    enc.set_buffer(1, exl3_scratch.x_rot_b, 0);
                    enc.set_buffer(2, gate_trellis, 0);
                    enc.set_buffer(3, up_trellis, 0);
                    enc.set_buffer(4, gate_svh, 0);
                    enc.set_buffer(5, up_svh, 0);
                    enc.set_buffer(6, out_bf16, 0);
                    enc.set_buffer(7, exl3_scratch.part_a, 0);
                    enc.set_buffer(8, exl3_scratch.part_b, 0);
                    enc.set_bytes(9, &params);
                    if ks > 1 {
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d(n_tiles as usize, ks as usize),
                            tg_1d(128),
                        );
                        enc.memory_barrier_buffers();
                        enc.set_pipeline(&kernels.exl3().exl3_finish_gated_wht128_svh);
                        enc.set_buffer(0, exl3_scratch.part_a, 0);
                        enc.set_buffer(1, exl3_scratch.part_b, 0);
                        enc.set_buffer(2, gate_svh, 0);
                        enc.set_buffer(3, up_svh, 0);
                        enc.set_buffer(4, out_bf16, 0);
                        enc.set_bytes(5, &params);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d((inter / 128) as usize, 1),
                            tg_1d(32),
                        );
                    } else {
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d((inter / 128) as usize, 1),
                            tg_1d(256),
                        );
                    }
                } else {
                    let params = MslExl3GatedParams {
                        t_count: t_u,
                        inter,
                        cols,
                        gate_k_bits: *gate_k_bits,
                        gate_cb_id: *gate_cb_id,
                        up_k_bits: *up_k_bits,
                        up_cb_id: *up_cb_id,
                        epilogue,
                        _pad0: 1,
                        _pad1: 0,
                    };
                    enc.set_pipeline(&kernels.exl3().exl3_gated_coal);
                    enc.set_buffer(0, exl3_scratch.x_rot, 0);
                    enc.set_buffer(1, exl3_scratch.x_rot_b, 0);
                    enc.set_buffer(2, gate_trellis, 0);
                    enc.set_buffer(3, up_trellis, 0);
                    enc.set_buffer(4, gate_svh, 0);
                    enc.set_buffer(5, up_svh, 0);
                    enc.set_buffer(6, out_bf16, 0);
                    enc.set_bytes(7, &params);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d((inter / 128) as usize, t_count.div_ceil(4)),
                        tg_1d(256),
                    );
                }
            }
        }
        MetalGatedPair::Q4K { w_gate, w_up, .. } => {
            let gg = kernels.gguf();
            encode_gguf_native_op(
                enc,
                &gg.gemv_q4k_vec,
                &gg.linear_q4k_bf16,
                &gg.gemm_mma_q4k,
                Some(&gg.gemm_mma_few_q4k),
                &kernels.splitk_reduce_bf16,
                exl3_scratch.part_a,
                t_count >= 2 && kernels.supports_simdgroup_matrix && cols.is_multiple_of(256),
                t_count >= 16 && kernels.supports_simdgroup_matrix,
                false,
                16,
                x,
                0,
                w_gate,
                Some(w_up),
                out_bf16,
                dummy,
                t_count,
                inter,
                cols,
                epilogue,
            );
        }
        MetalGatedPair::Iq4Nl { w_gate, w_up, .. } => {
            let gg = kernels.gguf();
            encode_gguf_native_op(
                enc,
                &gg.gemv_iq4nl_vec,
                &gg.linear_iq4nl_bf16,
                &gg.gemm_mma_iq4nl,
                Some(&gg.gemm_mma_few_iq4nl),
                &kernels.splitk_reduce_bf16,
                exl3_scratch.part_a,
                t_count >= 2 && kernels.supports_simdgroup_matrix && cols.is_multiple_of(64),
                t_count >= 16 && kernels.supports_simdgroup_matrix,
                false,
                8,
                x,
                0,
                w_gate,
                Some(w_up),
                out_bf16,
                dummy,
                t_count,
                inter,
                cols,
                epilogue,
            );
        }
        MetalGatedPair::Iq4Xs { w_gate, w_up, .. } => {
            let gg = kernels.gguf();
            encode_gguf_native_op(
                enc,
                &gg.gemv_iq4xs_vec,
                &gg.linear_iq4xs_bf16,
                &gg.gemm_mma_iq4xs,
                Some(&gg.gemm_mma_few_iq4xs),
                &kernels.splitk_reduce_bf16,
                exl3_scratch.part_a,
                t_count >= 2 && kernels.supports_simdgroup_matrix && cols.is_multiple_of(256),
                t_count >= 16 && kernels.supports_simdgroup_matrix,
                false,
                8,
                x,
                0,
                w_gate,
                Some(w_up),
                out_bf16,
                dummy,
                t_count,
                inter,
                cols,
                epilogue,
            );
        }
        MetalGatedPair::Q5K { w_gate, w_up, .. } => {
            let gg = kernels.gguf();
            encode_gguf_native_op(
                enc,
                &gg.gemv_q5k_vec,
                &gg.linear_q5k_bf16,
                &gg.gemm_mma_q5k,
                Some(&gg.gemm_mma_few_q5k),
                &kernels.splitk_reduce_bf16,
                exl3_scratch.part_a,
                t_count >= 2 && kernels.supports_simdgroup_matrix && cols.is_multiple_of(256),
                t_count >= 16
                    && kernels.supports_simdgroup_matrix
                    && cols.is_multiple_of(256)
                    && inter.is_multiple_of(32),
                false,
                16,
                x,
                0,
                w_gate,
                Some(w_up),
                out_bf16,
                dummy,
                t_count,
                inter,
                cols,
                epilogue,
            );
        }
        MetalGatedPair::MlxAffine {
            w_gate,
            scales_gate,
            biases_gate,
            w_up,
            scales_up,
            biases_up,
            bits,
            group_size,
            ..
        } => {
            encode_mlx_affine_op(
                enc,
                kernels,
                exl3_scratch.part_a,
                false,
                x,
                0,
                w_gate,
                scales_gate,
                biases_gate,
                Some((w_up, scales_up, biases_up)),
                out_bf16,
                dummy,
                t_count,
                inter,
                cols,
                *bits,
                *group_size,
                epilogue,
            );
        }
        MetalGatedPair::Q6K { w_gate, w_up, .. } => {
            let gg = kernels.gguf();
            encode_gguf_native_op(
                enc,
                &gg.gemv_q6k_vec,
                &gg.linear_q6k_bf16,
                &gg.gemm_mma_q6k,
                Some(&gg.gemm_mma_few_q6k),
                &kernels.splitk_reduce_bf16,
                exl3_scratch.part_a,
                t_count >= 2 && kernels.supports_simdgroup_matrix && cols.is_multiple_of(256),
                t_count >= 16
                    && kernels.supports_simdgroup_matrix
                    && cols.is_multiple_of(256)
                    && inter.is_multiple_of(32),
                false,
                16,
                x,
                0,
                w_gate,
                Some(w_up),
                out_bf16,
                dummy,
                t_count,
                inter,
                cols,
                epilogue,
            );
        }
        MetalGatedPair::Q8_0 { w_gate, w_up, .. } => {
            let gg = kernels.gguf();
            let use_mma = t_count >= 16
                && kernels.supports_simdgroup_matrix
                && cols.is_multiple_of(64)
                && inter.is_multiple_of(32);
            if t_count >= 2 && (t_count < 16 || !use_mma) && cols.is_multiple_of(32) {
                encode_q8_0_multi_op(
                    enc,
                    &gg.gemv_q8_0_multi,
                    &kernels.splitk_reduce_bf16,
                    exl3_scratch.part_a,
                    false,
                    false,
                    x,
                    0,
                    w_gate,
                    Some(w_up),
                    out_bf16,
                    dummy,
                    t_count,
                    inter,
                    cols,
                    epilogue,
                );
            } else {
                encode_gguf_native_op(
                    enc,
                    &gg.gemv_q8_0_vec,
                    &gg.linear_q8_0_bf16,
                    &gg.gemm_mma_q8_0,
                    Some(&gg.gemm_mma_few_q8_0),
                    &kernels.splitk_reduce_bf16,
                    exl3_scratch.part_a,
                    false,
                    use_mma,
                    false,
                    16,
                    x,
                    0,
                    w_gate,
                    Some(w_up),
                    out_bf16,
                    dummy,
                    t_count,
                    inter,
                    cols,
                    epilogue,
                );
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gated_pair(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    dummy: &MetalBuffer,
    exl3_scratch: Exl3ScratchRefs<'_>,
    pair: &MetalGatedPair,
    x: &MetalBuffer,
    out_bf16: &MetalBuffer,
    t_count: usize,
    epilogue: u32,
) {
    encode_gated_pair_prehad(
        enc,
        kernels,
        dummy,
        exl3_scratch,
        pair,
        x,
        None,
        out_bf16,
        t_count,
        epilogue,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_dense_ffn(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    scratch: &MetalScratch,
    gate_up: &MetalGatedPair,
    down: &MetalLinear,
    out_buf: &MetalBuffer,
    hidden: usize,
    t_count: usize,
    gated_epilogue: u32,
    concurrent: bool,
) {
    encode_dense_ffn_opts(
        enc,
        kernels,
        scratch,
        gate_up,
        down,
        out_buf,
        None,
        hidden,
        t_count,
        gated_epilogue,
        concurrent,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_dense_ffn_opts(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    scratch: &MetalScratch,
    gate_up: &MetalGatedPair,
    down: &MetalLinear,
    out_buf: &MetalBuffer,
    res_buf_opt: Option<&MetalBuffer>,
    hidden: usize,
    t_count: usize,
    gated_epilogue: u32,
    concurrent: bool,
    prepped_rot: bool,
) {
    if let (
        MetalGatedPair::Exl3 {
            inter,
            gate_k_bits,
            gate_cb_id,
            interleaved_trellis: true,
            ..
        },
        MetalLinear::Exl3 {
            trellis: down_tr,
            suh: down_suh,
            svh: down_svh,
            rows: down_rows,
            cols: down_cols,
            k_bits: down_kb,
            cb_id: down_cb,
        },
    ) = (gate_up, down)
        && kernels
            .exl3_gated_t1_interleaved_pipeline(*gate_k_bits, *gate_cb_id)
            .is_some()
        && *down_cols == *inter
        && (t_count == 1 || kernels.supports_simdgroup_matrix)
    {
        let blk_sum_opt = ((1..=16).contains(&t_count)
            && *gate_cb_id == 2
            && *down_cb == 2
            && (*inter / 16) >= 272
            && (*down_cols).is_multiple_of(128))
        .then_some(&scratch.exl3_down_blk_sum);
        let wrote_down_blk_sum = encode_gated_pair_prehad_opts(
            enc,
            kernels,
            &scratch.dummy,
            scratch.exl3_refs(),
            gate_up,
            &scratch.x_norm,
            None,
            &scratch.ffn_h,
            t_count,
            gated_epilogue,
            Some((down_suh, &scratch.exl3_x_rot_c)),
            blk_sum_opt,
            (prepped_rot && blk_sum_opt.is_some()).then_some(&scratch.exl3_pair_sum),
            concurrent,
            prepped_rot,
        );
        if concurrent {
            enc.memory_barrier_buffers();
        }
        let (down_ep, down_out, down_res) = match res_buf_opt {
            Some(res_buf) => (4u32, res_buf, res_buf),
            None => (0u32, out_buf, &scratch.dummy),
        };
        encode_exl3_matvec_coal_from_rot_opts(
            enc,
            kernels,
            down_tr,
            down_svh,
            &scratch.exl3_x_rot_c,
            wrote_down_blk_sum.then_some(&scratch.exl3_down_blk_sum),
            &scratch.exl3_part_a,
            down_out,
            &scratch.dummy,
            down_res,
            t_count,
            *down_rows,
            *down_cols,
            *down_kb,
            *down_cb,
            down_ep,
            concurrent,
        );
        return;
    }
    let gu_had = (t_count == 1 && gated_pair_uses_hadamard(gate_up)).then(|| {
        encode_hadamard16_bf16(enc, kernels, &scratch.x_norm, &scratch.x_had, hidden);
        if concurrent {
            enc.memory_barrier_buffers();
        }
        &scratch.x_had
    });
    encode_gated_pair_prehad(
        enc,
        kernels,
        &scratch.dummy,
        scratch.exl3_refs(),
        gate_up,
        &scratch.x_norm,
        gu_had,
        &scratch.ffn_h,
        t_count,
        gated_epilogue,
    );
    if concurrent {
        enc.memory_barrier_buffers();
    }
    let dn_had = (t_count == 1 && linear_uses_hadamard(down)).then(|| {
        encode_hadamard16_bf16(
            enc,
            kernels,
            &scratch.ffn_h,
            &scratch.x_had,
            down.cols() as usize,
        );
        if concurrent {
            enc.memory_barrier_buffers();
        }
        &scratch.x_had
    });
    let (down_ep, down_out, down_res) = match res_buf_opt {
        Some(res_buf) => (4u32, res_buf, res_buf),
        None => (0u32, out_buf, &scratch.dummy),
    };
    encode_linear_prehad_res_opts(
        enc,
        kernels,
        &scratch.dummy,
        scratch.exl3_refs(),
        down,
        &scratch.ffn_h,
        dn_had,
        0,
        down_out,
        &scratch.dummy,
        down_res,
        t_count,
        down_ep,
        true,
        concurrent,
    );
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PreppedLayerInput {
    None,
    AttnPair,
    AttnSingle,
}

fn use_split_cb(num_layers: usize) -> bool {
    num_layers >= 8 && std::env::var_os("DANLU_METAL_SPLIT_CB").is_some()
}

fn layer_can_fuse_attn_residual(lw: &MetalLayerWeights, hidden: usize) -> bool {
    if lw.post_attn_norm.is_some() || !hidden.is_multiple_of(128) {
        return false;
    }
    let out_mat = match &lw.mixer {
        MetalTokenMixerWeights::Attention { o_proj, .. } => o_proj,
        MetalTokenMixerWeights::Mla(mla) => &mla.o_proj,
        MetalTokenMixerWeights::Gdn(gdn) => &gdn.out_proj,
    };
    matches!(
        out_mat,
        MetalLinear::Exl3 { rows, cols, .. }
            if *rows as usize == hidden && cols.is_multiple_of(128)
    )
}

fn layer_can_fuse_ffn_residual(lw: &MetalLayerWeights, hidden: usize) -> bool {
    if lw.post_ffn_norm.is_some()
        || (lw.layer_scalar - 1.0).abs() >= 1e-6
        || !hidden.is_multiple_of(128)
    {
        return false;
    }
    matches!(
        &lw.ffn,
        MetalFfnWeights::Dense {
            down: MetalLinear::Exl3 { rows, cols, .. },
            ..
        } if *rows as usize == hidden && cols.is_multiple_of(128)
    )
}

fn layer_uses_interleaved_ffn_prep<'a>(
    lw: &'a MetalLayerWeights,
    kernels: &MetalKernels,
    hidden: usize,
    t_count: usize,
) -> Option<(&'a MetalBuffer, &'a MetalBuffer)> {
    if !hidden.is_multiple_of(128) {
        return None;
    }
    if let MetalFfnWeights::Dense {
        gate_up:
            MetalGatedPair::Exl3 {
                gate_suh,
                up_suh,
                inter,
                cols,
                gate_k_bits,
                gate_cb_id,
                interleaved_trellis: true,
                ..
            },
        down: MetalLinear::Exl3 { cols: down_cols, .. },
    } = &lw.ffn
        && *cols as usize == hidden
        && *down_cols == *inter
        && kernels
            .exl3_gated_t1_interleaved_pipeline(*gate_k_bits, *gate_cb_id)
            .is_some()
        && (t_count == 1 || kernels.supports_simdgroup_matrix)
    {
        Some((gate_suh, up_suh))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_moe_ffn(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    moe: &MetalMoeWeights,
    router_x: &MetalBuffer,
    scratch: &MetalScratch,
    hidden: usize,
    t_count: usize,
    act_kind: u32,
    concurrent: bool,
) {
    let t_u = t_count as u32;
    let h_u = hidden as u32;
    let ne_u = moe.num_experts;
    let tk_u = moe.top_k;
    let inter_u = moe.expert_inter;

    encode_linear_prehad_opts(
        enc,
        kernels,
        &scratch.dummy,
        scratch.exl3_refs(),
        &moe.router_w,
        router_x,
        None,
        0,
        &scratch.dummy,
        &scratch.router_logits,
        t_count,
        1,
        true,
        concurrent,
    );
    if concurrent {
        enc.memory_barrier_buffers();
    }

    let route_params = MslMoeRouteParams {
        t_count: t_u,
        num_experts: ne_u,
        top_k: tk_u,
        h_dim: h_u,
        norm_topk_prob: u32::from(moe.norm_topk_prob),
        has_shared_gate: u32::from(moe.shared_gate_w.is_some()),
    };
    if moe.sigmoid_router
        || moe.router_bias.is_some()
        || moe.expert_out_scale.is_some()
        || (moe.routed_scaling_factor - 1.0).abs() > 1e-6
    {
        let has_bias = u32::from(moe.router_bias.is_some());
        let use_sigmoid = u32::from(moe.sigmoid_router);
        let has_exp_scale = u32::from(moe.expert_out_scale.is_some());
        enc.set_pipeline(&kernels.moe_route_sigmoid_and_shared_gate);
        enc.set_buffer(0, &scratch.router_logits, 0);
        enc.set_buffer(1, router_x, 0);
        enc.set_buffer(
            2,
            moe.shared_gate_w.as_ref().unwrap_or(&scratch.dummy),
            0,
        );
        enc.set_buffer(3, moe.router_bias.as_ref().unwrap_or(&scratch.dummy), 0);
        enc.set_buffer(4, &scratch.topk_ids, 0);
        enc.set_buffer(5, &scratch.topk_weights, 0);
        enc.set_buffer(6, &scratch.shared_scale, 0);
        enc.set_bytes(7, &route_params);
        enc.set_bytes(8, &moe.routed_scaling_factor);
        enc.set_bytes(9, &has_bias);
        enc.set_bytes(10, &use_sigmoid);
        enc.set_buffer(
            11,
            moe.expert_out_scale.as_ref().unwrap_or(&scratch.dummy),
            0,
        );
        enc.set_bytes(12, &has_exp_scale);
    } else {
        enc.set_pipeline(&kernels.moe_route_and_shared_gate);
        enc.set_buffer(0, &scratch.router_logits, 0);
        enc.set_buffer(1, router_x, 0);
        enc.set_buffer(
            2,
            moe.shared_gate_w.as_ref().unwrap_or(&scratch.dummy),
            0,
        );
        enc.set_buffer(3, &scratch.topk_ids, 0);
        enc.set_buffer(4, &scratch.topk_weights, 0);
        enc.set_buffer(5, &scratch.shared_scale, 0);
        enc.set_bytes(6, &route_params);
    }
    enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
    if concurrent {
        enc.memory_barrier_buffers();
    }

    let ffn_params = MslMoeFfnParams {
        t_count: t_u,
        top_k: tk_u,
        h_dim: h_u,
        inter_dim: inter_u,
        act_kind,
        _pad0: 0,
    };
    let tk_total = t_count * (tk_u as usize);
    let up_grid = MtlSize::grid_2d((inter_u as usize).div_ceil(16), tk_total);
    let dn_grid = MtlSize::grid_2d((h_u as usize).div_ceil(16), tk_total);

    match &moe.experts {
        MetalExperts::Bf16 { gate_up_w, down_w } => {
            enc.set_pipeline(&kernels.moe_up_act_bf16_nr16);
            enc.set_buffer(0, &scratch.x_norm, 0);
            enc.set_buffer(1, &scratch.topk_ids, 0);
            enc.set_buffer(2, gate_up_w, 0);
            enc.set_buffer(3, &scratch.moe_h, 0);
            enc.set_bytes(4, &ffn_params);
            enc.dispatch_threadgroups(up_grid, tg_1d(256));
            if concurrent {
                enc.memory_barrier_buffers();
            }

            enc.set_pipeline(&kernels.moe_down_combine_bf16_nr16);
            enc.set_buffer(0, &scratch.moe_h, 0);
            enc.set_buffer(1, &scratch.topk_ids, 0);
            enc.set_buffer(2, &scratch.topk_weights, 0);
            enc.set_buffer(3, down_w, 0);
            enc.set_buffer(4, &scratch.y_accum, 0);
            enc.set_bytes(5, &ffn_params);
            enc.dispatch_threadgroups(dn_grid, tg_1d(256));
        }
        MetalExperts::Fp8 {
            gate_up_w,
            gate_up_scales,
            down_w,
            down_scales,
        } => {
            enc.set_pipeline(&kernels.moe_up_act_fp8_nr16);
            enc.set_buffer(0, &scratch.x_norm, 0);
            enc.set_buffer(1, &scratch.topk_ids, 0);
            enc.set_buffer(2, gate_up_w, 0);
            enc.set_buffer(3, gate_up_scales, 0);
            enc.set_buffer(4, &scratch.moe_h, 0);
            enc.set_bytes(5, &ffn_params);
            enc.dispatch_threadgroups(up_grid, tg_1d(256));
            if concurrent {
                enc.memory_barrier_buffers();
            }

            enc.set_pipeline(&kernels.moe_down_combine_fp8_nr16);
            enc.set_buffer(0, &scratch.moe_h, 0);
            enc.set_buffer(1, &scratch.topk_ids, 0);
            enc.set_buffer(2, &scratch.topk_weights, 0);
            enc.set_buffer(3, down_w, 0);
            enc.set_buffer(4, down_scales, 0);
            enc.set_buffer(5, &scratch.y_accum, 0);
            enc.set_bytes(6, &ffn_params);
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
            enc.set_pipeline(&kernels.moe_up_act_nvfp4_nr16);
            enc.set_buffer(0, &scratch.x_norm, 0);
            enc.set_buffer(1, &scratch.topk_ids, 0);
            enc.set_buffer(2, gate_up_packed, 0);
            enc.set_buffer(3, gate_up_scales, 0);
            enc.set_buffer(4, gate_scale2, 0);
            enc.set_buffer(5, up_scale2, 0);
            enc.set_buffer(6, &scratch.moe_h, 0);
            enc.set_bytes(7, &ffn_params);
            enc.dispatch_threadgroups(up_grid, tg_1d(256));
            if concurrent {
                enc.memory_barrier_buffers();
            }

            enc.set_pipeline(&kernels.moe_down_combine_nvfp4_nr16);
            enc.set_buffer(0, &scratch.moe_h, 0);
            enc.set_buffer(1, &scratch.topk_ids, 0);
            enc.set_buffer(2, &scratch.topk_weights, 0);
            enc.set_buffer(3, down_packed, 0);
            enc.set_buffer(4, down_scales, 0);
            enc.set_buffer(5, down_scale2, 0);
            enc.set_buffer(6, &scratch.y_accum, 0);
            enc.set_bytes(7, &ffn_params);
            enc.dispatch_threadgroups(dn_grid, tg_1d(256));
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
            encode_exl3_moe_experts_opts(
                enc,
                kernels,
                &scratch.x_norm,
                &scratch.topk_ids,
                &scratch.topk_weights,
                &scratch.exl3_moe_x_rot,
                &scratch.exl3_moe_raw,
                &scratch.y_accum,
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
                act_kind,
                concurrent,
            );
        }
        MetalExperts::Gguf {
            gate_up_w,
            gate_up_fmt,
            down_w,
            down_fmt,
        } => {
            if t_count > 1 && ne_u <= 512 {
                enc.set_pipeline(&kernels.moe_group_active_experts);
                enc.set_buffer(0, &scratch.topk_ids, 0);
                enc.set_buffer(1, &scratch.moe_group_expert_ids, 0);
                enc.set_buffer(2, &scratch.moe_group_offsets, 0);
                enc.set_buffer(3, &scratch.moe_group_slots, 0);
                enc.set_bytes(4, &route_params);
                enc.dispatch_threadgroups(MtlSize::grid_1d(1), tg_1d(256));
                if concurrent {
                    enc.memory_barrier_buffers();
                }

                let max_buckets = tk_total.min(ne_u as usize) as u32;
                let grp_params = MslGgufGroupedMoeParams {
                    num_active_experts: max_buckets,
                    t_count: t_u,
                    top_k: tk_u,
                    h_dim: h_u,
                    inter_dim: inter_u,
                    act_kind,
                };
                let up_grp_pso = match gate_up_fmt {
                    MetalGgufExpertFormat::Q4K => &kernels.gguf().moe_up_act_q4k_grouped,
                    MetalGgufExpertFormat::Q5K => &kernels.gguf().moe_up_act_q5k_grouped,
                    MetalGgufExpertFormat::Q6K => &kernels.gguf().moe_up_act_q6k_grouped,
                    MetalGgufExpertFormat::Q8_0 => &kernels.gguf().moe_up_act_q8_0_grouped,
                    MetalGgufExpertFormat::Iq4Xs => &kernels.gguf().moe_up_act_iq4xs_grouped,
                    MetalGgufExpertFormat::Iq4Nl => &kernels.gguf().moe_up_act_iq4nl_grouped,
                };
                let dn_grp_pso = match down_fmt {
                    MetalGgufExpertFormat::Q4K => &kernels.gguf().moe_down_combine_q4k_grouped,
                    MetalGgufExpertFormat::Q5K => &kernels.gguf().moe_down_combine_q5k_grouped,
                    MetalGgufExpertFormat::Q6K => &kernels.gguf().moe_down_combine_q6k_grouped,
                    MetalGgufExpertFormat::Q8_0 => &kernels.gguf().moe_down_combine_q8_0_grouped,
                    MetalGgufExpertFormat::Iq4Xs => &kernels.gguf().moe_down_combine_iq4xs_grouped,
                    MetalGgufExpertFormat::Iq4Nl => &kernels.gguf().moe_down_combine_iq4nl_grouped,
                };
                enc.set_pipeline(up_grp_pso);
                enc.set_buffer(0, &scratch.x_norm, 0);
                enc.set_buffer(1, &scratch.moe_group_expert_ids, 0);
                enc.set_buffer(2, &scratch.moe_group_offsets, 0);
                enc.set_buffer(3, &scratch.moe_group_slots, 0);
                enc.set_buffer(4, gate_up_w, 0);
                enc.set_buffer(5, &scratch.moe_h, 0);
                enc.set_bytes(6, &grp_params);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d((inter_u as usize).div_ceil(8), max_buckets as usize),
                    tg_1d(256),
                );
                if concurrent {
                    enc.memory_barrier_buffers();
                }

                enc.set_pipeline(dn_grp_pso);
                enc.set_buffer(0, &scratch.moe_h, 0);
                enc.set_buffer(1, &scratch.moe_group_expert_ids, 0);
                enc.set_buffer(2, &scratch.moe_group_offsets, 0);
                enc.set_buffer(3, &scratch.moe_group_slots, 0);
                enc.set_buffer(4, &scratch.topk_weights, 0);
                enc.set_buffer(5, down_w, 0);
                enc.set_buffer(6, &scratch.y_accum, 0);
                enc.set_bytes(7, &grp_params);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d((h_u as usize).div_ceil(16), max_buckets as usize),
                    tg_1d(256),
                );
            } else {
                let up_pso = match gate_up_fmt {
                    MetalGgufExpertFormat::Q4K => &kernels.gguf().moe_up_act_q4k,
                    MetalGgufExpertFormat::Q5K => &kernels.gguf().moe_up_act_q5k,
                    MetalGgufExpertFormat::Q6K => &kernels.gguf().moe_up_act_q6k,
                    MetalGgufExpertFormat::Q8_0 => &kernels.gguf().moe_up_act_q8_0,
                    MetalGgufExpertFormat::Iq4Xs => &kernels.gguf().moe_up_act_iq4xs,
                    MetalGgufExpertFormat::Iq4Nl => &kernels.gguf().moe_up_act_iq4nl,
                };
                let dn_pso = match down_fmt {
                    MetalGgufExpertFormat::Q4K => &kernels.gguf().moe_down_combine_q4k,
                    MetalGgufExpertFormat::Q5K => &kernels.gguf().moe_down_combine_q5k,
                    MetalGgufExpertFormat::Q6K => &kernels.gguf().moe_down_combine_q6k,
                    MetalGgufExpertFormat::Q8_0 => &kernels.gguf().moe_down_combine_q8_0,
                    MetalGgufExpertFormat::Iq4Xs => &kernels.gguf().moe_down_combine_iq4xs,
                    MetalGgufExpertFormat::Iq4Nl => &kernels.gguf().moe_down_combine_iq4nl,
                };
                let gguf_up_grid = MtlSize::grid_2d((inter_u as usize).div_ceil(8), tk_total);
                enc.set_pipeline(up_pso);
                enc.set_buffer(0, &scratch.x_norm, 0);
                enc.set_buffer(1, &scratch.topk_ids, 0);
                enc.set_buffer(2, gate_up_w, 0);
                enc.set_buffer(3, &scratch.moe_h, 0);
                enc.set_bytes(4, &ffn_params);
                enc.dispatch_threadgroups(gguf_up_grid, tg_1d(256));
                if concurrent {
                    enc.memory_barrier_buffers();
                }

                enc.set_pipeline(dn_pso);
                enc.set_buffer(0, &scratch.moe_h, 0);
                enc.set_buffer(1, &scratch.topk_ids, 0);
                enc.set_buffer(2, &scratch.topk_weights, 0);
                enc.set_buffer(3, down_w, 0);
                enc.set_buffer(4, &scratch.y_accum, 0);
                enc.set_bytes(5, &ffn_params);
                enc.dispatch_threadgroups(dn_grid, tg_1d(256));
            }
        }
    }
    if concurrent {
        enc.memory_barrier_buffers();
    }

    let has_shared = moe.shared_gate_up.is_some() && moe.shared_down.is_some();
    if let (Some(sh_gu), Some(sh_dn)) = (&moe.shared_gate_up, &moe.shared_down) {
        let epilogue = if act_kind == 0 { 2 } else { 3 };
        let sh_gu_had = (t_count == 1 && gated_pair_uses_hadamard(sh_gu)).then(|| {
            encode_hadamard16_bf16(enc, kernels, &scratch.x_norm, &scratch.x_had, hidden);
            if concurrent {
                enc.memory_barrier_buffers();
            }
            &scratch.x_had
        });
        encode_gated_pair_prehad(
            enc,
            kernels,
            &scratch.dummy,
            scratch.exl3_refs(),
            sh_gu,
            &scratch.x_norm,
            sh_gu_had,
            &scratch.ffn_h,
            t_count,
            epilogue,
        );
        if concurrent {
            enc.memory_barrier_buffers();
        }
        let sh_dn_had = (t_count == 1 && linear_uses_hadamard(sh_dn)).then(|| {
            let cols = sh_dn.cols() as usize;
            encode_hadamard16_bf16(enc, kernels, &scratch.ffn_h, &scratch.x_had, cols);
            if concurrent {
                enc.memory_barrier_buffers();
            }
            &scratch.x_had
        });
        encode_linear_prehad_opts(
            enc,
            kernels,
            &scratch.dummy,
            scratch.exl3_refs(),
            sh_dn,
            &scratch.ffn_h,
            sh_dn_had,
            0,
            &scratch.shared_y,
            &scratch.dummy,
            t_count,
            0,
            true,
            concurrent,
        );
        if concurrent {
            enc.memory_barrier_buffers();
        }
    }

    let red_params = MslMoeReduceParams {
        t_count: t_u,
        h_dim: h_u,
        top_k: tk_u,
        has_shared_y: u32::from(has_shared),
        has_shared_scale: u32::from(has_shared && moe.shared_gate_w.is_some()),
        _pad0: 0,
    };
    enc.set_pipeline(&kernels.moe_reduce_bf16);
    enc.set_buffer(0, &scratch.y_accum, 0);
    enc.set_buffer(1, &scratch.shared_y, 0);
    enc.set_buffer(2, &scratch.shared_scale, 0);
    enc.set_buffer(3, &scratch.branch_out, 0);
    enc.set_bytes(4, &red_params);
    enc.dispatch_threadgroups(MtlSize::grid_2d(hidden.div_ceil(256), t_count), tg_1d(256));
}

pub(crate) fn push_metal_linear_bufs<'a>(lin: &'a MetalLinear, out: &mut Vec<&'a MetalBuffer>) {
    match lin {
        MetalLinear::Bf16 { w, .. }
        | MetalLinear::Q4K { w, .. }
        | MetalLinear::Iq4Nl { w, .. }
        | MetalLinear::Iq4Xs { w, .. }
        | MetalLinear::Q5K { w, .. }
        | MetalLinear::Q6K { w, .. }
        | MetalLinear::Q8_0 { w, .. } => out.push(w),
        MetalLinear::Fp8 { w, scales, .. } => {
            out.push(w);
            out.push(scales);
        }
        MetalLinear::Nvfp4 {
            packed,
            scales,
            scale2,
            ..
        } => {
            out.push(packed);
            out.push(scales);
            out.push(scale2);
        }
        MetalLinear::Exl3 {
            trellis, suh, svh, ..
        } => {
            out.push(trellis);
            out.push(suh);
            out.push(svh);
        }
        MetalLinear::MlxAffine {
            w, scales, biases, ..
        } => {
            out.push(w);
            out.push(scales);
            out.push(biases);
        }
    }
}

pub(crate) fn push_metal_gated_pair_bufs<'a>(
    pair: &'a MetalGatedPair,
    out: &mut Vec<&'a MetalBuffer>,
) {
    match pair {
        MetalGatedPair::Bf16 { w, .. } => out.push(w),
        MetalGatedPair::Q4K { w_gate, w_up, .. }
        | MetalGatedPair::Iq4Nl { w_gate, w_up, .. }
        | MetalGatedPair::Iq4Xs { w_gate, w_up, .. }
        | MetalGatedPair::Q5K { w_gate, w_up, .. }
        | MetalGatedPair::Q6K { w_gate, w_up, .. }
        | MetalGatedPair::Q8_0 { w_gate, w_up, .. } => {
            out.push(w_gate);
            out.push(w_up);
        }
        MetalGatedPair::Fp8 { w, scales, .. } => {
            out.push(w);
            out.push(scales);
        }
        MetalGatedPair::MlxAffine {
            w_gate,
            scales_gate,
            biases_gate,
            w_up,
            scales_up,
            biases_up,
            ..
        } => {
            out.push(w_gate);
            out.push(scales_gate);
            out.push(biases_gate);
            out.push(w_up);
            out.push(scales_up);
            out.push(biases_up);
        }
        MetalGatedPair::Nvfp4 {
            packed,
            scales,
            scale2,
            ..
        } => {
            out.push(packed);
            out.push(scales);
            out.push(scale2);
        }
        MetalGatedPair::Exl3 {
            gate_trellis,
            gate_suh,
            gate_svh,
            up_trellis,
            up_suh,
            up_svh,
            ..
        } => {
            out.push(gate_trellis);
            out.push(gate_suh);
            out.push(gate_svh);
            out.push(up_trellis);
            out.push(up_suh);
            out.push(up_svh);
        }
    }
}

pub(crate) fn push_metal_experts_bufs<'a>(
    exp: &'a MetalExperts,
    out: &mut Vec<&'a MetalBuffer>,
) {
    match exp {
        MetalExperts::Bf16 { gate_up_w, down_w } => {
            out.push(gate_up_w);
            out.push(down_w);
        }
        MetalExperts::Fp8 {
            gate_up_w,
            gate_up_scales,
            down_w,
            down_scales,
        } => {
            out.push(gate_up_w);
            out.push(gate_up_scales);
            out.push(down_w);
            out.push(down_scales);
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
            out.push(gate_up_packed);
            out.push(gate_up_scales);
            out.push(gate_scale2);
            out.push(up_scale2);
            out.push(down_packed);
            out.push(down_scales);
            out.push(down_scale2);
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
            ..
        } => {
            out.push(gate_trellis);
            out.push(gate_suh);
            out.push(gate_svh);
            out.push(up_trellis);
            out.push(up_suh);
            out.push(up_svh);
            out.push(down_trellis);
            out.push(down_suh);
            out.push(down_svh);
        }
        MetalExperts::Gguf {
            gate_up_w, down_w, ..
        } => {
            out.push(gate_up_w);
            out.push(down_w);
        }
    }
}

fn push_metal_moe_bufs<'a>(moe: &'a MetalMoeWeights, bufs: &mut Vec<&'a MetalBuffer>) {
    push_metal_linear_bufs(&moe.router_w, bufs);
    if let Some(ref rb) = moe.router_bias {
        bufs.push(rb);
    }
    if let Some(ref rnw) = moe.router_norm_w {
        bufs.push(rnw);
    }
    if let Some(ref eos) = moe.expert_out_scale {
        bufs.push(eos);
    }
    push_metal_experts_bufs(&moe.experts, bufs);
    if let Some(ref gu) = moe.shared_gate_up {
        push_metal_gated_pair_bufs(gu, bufs);
    }
    if let Some(ref dn) = moe.shared_down {
        push_metal_linear_bufs(dn, bufs);
    }
    if let Some(ref sg) = moe.shared_gate_w {
        bufs.push(sg);
    }
}

pub(super) fn push_metal_ffn_bufs<'a>(ffn: &'a MetalFfnWeights, bufs: &mut Vec<&'a MetalBuffer>) {
    match ffn {
        MetalFfnWeights::Dense { gate_up, down } => {
            push_metal_gated_pair_bufs(gate_up, bufs);
            push_metal_linear_bufs(down, bufs);
        }
        MetalFfnWeights::Moe(moe) => {
            push_metal_moe_bufs(moe, bufs);
        }
        MetalFfnWeights::ParallelDenseAndMoe {
            gate_up,
            down,
            post_ffn_norm_1,
            pre_ffn_norm_2,
            moe,
            post_ffn_norm_2,
        } => {
            push_metal_gated_pair_bufs(gate_up, bufs);
            push_metal_linear_bufs(down, bufs);
            bufs.push(post_ffn_norm_1);
            bufs.push(pre_ffn_norm_2);
            push_metal_moe_bufs(moe, bufs);
            bufs.push(post_ffn_norm_2);
        }
    }
}

fn collect_unified_residency_bufs<'a>(
    weights: &'a MetalUnifiedWeights,
    mtp_head: Option<&'a MetalMtpEagleHead>,
    dflash: Option<&'a MetalDFlash2Module>,
    dflash_taps_dev: Option<&'a MetalBuffer>,
    kv_pool: &'a MetalPagedKvPool,
    gdn_pool: &'a MetalGdnStatePool,
    scratch: &'a MetalScratch,
) -> Vec<&'a MetalBuffer> {
    let mut bufs = Vec::new();
    bufs.push(&weights.embed_bf16);
    bufs.push(&weights.final_norm);
    push_metal_linear_bufs(&weights.lm_head, &mut bufs);
    for layer in &weights.layers {
        bufs.push(&layer.attn_norm);
        if let Some(ref b) = layer.post_attn_norm {
            bufs.push(b);
        }
        bufs.push(&layer.ffn_norm);
        if let Some(ref b) = layer.post_ffn_norm {
            bufs.push(b);
        }
        match &layer.mixer {
            MetalTokenMixerWeights::Attention {
                inv_freq_dev,
                q_proj,
                q_gate_proj,
                k_proj,
                v_proj,
                o_proj,
                q_bias,
                k_bias,
                v_bias,
                q_norm,
                k_norm,
                ..
            } => {
                bufs.push(inv_freq_dev);
                push_metal_linear_bufs(q_proj, &mut bufs);
                if let Some(qg) = q_gate_proj {
                    push_metal_linear_bufs(qg, &mut bufs);
                }
                push_metal_linear_bufs(k_proj, &mut bufs);
                if let Some(vp) = v_proj {
                    push_metal_linear_bufs(vp, &mut bufs);
                }
                push_metal_linear_bufs(o_proj, &mut bufs);
                for b in [q_bias, k_bias, v_bias, q_norm, k_norm].into_iter().flatten() {
                    bufs.push(b);
                }
            }
            MetalTokenMixerWeights::Gdn(gdn) => {
                push_metal_linear_bufs(&gdn.in_proj_qkv, &mut bufs);
                push_metal_linear_bufs(&gdn.in_proj_z, &mut bufs);
                push_metal_linear_bufs(&gdn.in_proj_a, &mut bufs);
                push_metal_linear_bufs(&gdn.in_proj_b, &mut bufs);
                bufs.push(&gdn.conv1d_w);
                bufs.push(&gdn.a_log);
                bufs.push(&gdn.dt_bias);
                bufs.push(&gdn.norm_w);
                push_metal_linear_bufs(&gdn.out_proj, &mut bufs);
            }
            MetalTokenMixerWeights::Mla(mla) => {
                bufs.push(&mla.inv_freq_dev);
                if let Some(ref qp) = mla.q_proj {
                    push_metal_linear_bufs(qp, &mut bufs);
                }
                if let Some(ref qa) = mla.q_a_proj {
                    push_metal_linear_bufs(qa, &mut bufs);
                }
                if let Some(ref qn) = mla.q_a_norm {
                    bufs.push(qn);
                }
                if let Some(ref qb) = mla.q_b_proj {
                    push_metal_linear_bufs(qb, &mut bufs);
                }
                push_metal_linear_bufs(&mla.kv_a_proj, &mut bufs);
                bufs.push(&mla.kv_a_norm);
                bufs.push(&mla.w_uk);
                bufs.push(&mla.w_uv);
                push_metal_linear_bufs(&mla.o_proj, &mut bufs);
            }
        }
        push_metal_ffn_bufs(&layer.ffn, &mut bufs);
    }
    if let Some(mtp) = mtp_head {
        mtp.push_residency_bufs(&mut bufs);
    }
    if let Some(df) = dflash {
        df.push_residency_bufs(&mut bufs);
    }
    if let Some(taps) = dflash_taps_dev {
        bufs.push(taps);
    }
    for lay in &kv_pool.layers {
        bufs.push(&lay.k_pool);
        bufs.push(&lay.v_pool);
        for b in [
            &lay.k_scales,
            &lay.v_scales,
            &lay.ov_k,
            &lay.ov_v,
            &lay.ov_tags,
            &lay.swa_k_ring,
            &lay.swa_v_ring,
            &lay.mla_latent,
            &lay.quest_k_min,
            &lay.quest_k_max,
        ]
        .into_iter()
        .flatten()
        {
            bufs.push(b);
        }
    }
    bufs.push(&kv_pool.page_table_all);
    for slot in &gdn_pool.slots {
        for lay in &slot.layers {
            bufs.push(&lay.conv_state);
            bufs.push(&lay.s_state);
            bufs.push(&lay.ring_qkv);
            bufs.push(&lay.ring_qkv_raw);
            bufs.push(&lay.ring_decay);
            bufs.push(&lay.ring_beta);
        }
    }
    bufs.extend_from_slice(&[
        &scratch.dummy,
        &scratch.tok_dev,
        &scratch.batch_slots_dev,
        &scratch.batch_pos_dev,
        &scratch.x_res,
        &scratch.x_norm,
        &scratch.x_had,
        &scratch.q_buf,
        &scratch.q_gate_buf,
        &scratch.k_buf,
        &scratch.v_buf,
        &scratch.attn_out,
        &scratch.attn_splitk_o,
        &scratch.attn_splitk_m,
        &scratch.attn_splitk_l,
        &scratch.mla_q_absorbed,
        &scratch.mla_q_rope,
        &scratch.mla_out_latent,
        &scratch.quest_page_scores,
        &scratch.quest_selected_pages,
        &scratch.gdn_qkv,
        &scratch.gdn_z,
        &scratch.gdn_a,
        &scratch.gdn_b,
        &scratch.gdn_decay,
        &scratch.gdn_beta,
        &scratch.gdn_y,
        &scratch.branch_out,
        &scratch.parallel_h,
        &scratch.router_in,
        &scratch.ffn_h,
        &scratch.router_logits,
        &scratch.topk_ids,
        &scratch.topk_weights,
        &scratch.shared_scale,
        &scratch.moe_h,
        &scratch.shared_y,
        &scratch.y_accum,
        &scratch.moe_group_expert_ids,
        &scratch.moe_group_offsets,
        &scratch.moe_group_slots,
        &scratch.exl3_x_rot,
        &scratch.exl3_x_rot_b,
        &scratch.exl3_x_rot_c,
        &scratch.exl3_part_a,
        &scratch.exl3_part_b,
        &scratch.exl3_moe_x_rot,
        &scratch.exl3_moe_raw,
        &scratch.lm_topk_part_scores,
        &scratch.lm_topk_part_ids,
        &scratch.lm_topk_out_scores,
        &scratch.lm_topk_out_ids,
        &scratch.lm_logits_dev,
        &scratch.spec_draft_toks_dev,
        &scratch.spec_draft_probs_dev,
        &scratch.spec_u_accept_dev,
        &scratch.spec_u_sample_dev,
        &scratch.spec_out_accepted_dev,
        &scratch.spec_out_tokens_dev,
    ]);
    bufs
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GdnCommitMode {
    InPlace,
    DelayedVerify { ring_head: u32 },
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MslTapScatterParams {
    t_count: u32,
    h_dim: u32,
    n_taps: u32,
    tap_idx: u32,
}

pub struct UnifiedMetalEngine {
    // Drop residency guard before weights, KV/GDN pools, scratch, and MetalContext.
    _residency_guard: Option<MetalResidencyGuard>,
    pub ctx: Arc<MetalContext>,
    pub kernels: MetalKernels,
    pub gdn_kernels: Option<MetalGdnKernels>,
    pub config: ModelConfig,
    pub opts: UnifiedOptions,
    pub quant_mode: DenseQuantMode,
    pub weights: MetalUnifiedWeights,
    pub mtp_head: Option<MetalMtpEagleHead>,
    pub mtp_is_companion: bool,
    pub dflash: Option<MetalDFlash2Module>,
    pub dflash_taps_dev: Option<MetalBuffer>,
    pub dflash_taps_host: Vec<u16>,
    pub adaptive_draft: AdaptiveDraftPolicy,
    pub spec_enabled: bool,
    pub quest_page_budget: usize,
    pub kv_pool: MetalPagedKvPool,
    pub gdn_pool: MetalGdnStatePool,
    pub gdn_spec_snapshot: Option<MetalGdnSlotSnapshot>,
    pub kv_mgr: SlotPageTable,
    pub scratch: MetalScratch,
    pub voi_arbiter: BayesianVoiArbiter,
    pub last_ceiling_report: Option<BayesianCeilingReport>,
}

impl UnifiedMetalEngine {
    pub fn open_from_source(
        source: &dyn TensorSource,
        cfg: ModelConfig,
        opts: UnifiedOptions,
    ) -> Result<Self, RuntimeError> {
        if cfg.is_qwen4_moe() {
            return Err(RuntimeError::InvalidArgument(
                "UnifiedMetalEngine supports transformer and dense+GDN architectures only (Qwen4 uses Qwen4MetalEngine)".into(),
            ));
        }

        let ordinal = opts.device_ordinal.max(0) as usize;
        let ctx = MetalContext::open(ordinal)?;
        let kernels = MetalKernels::compile_and_load(&ctx)?;
        let gdn_kernels = if cfg.gdn_layer_count() > 0 {
            Some(MetalGdnKernels::compile_and_load(&ctx)?)
        } else {
            None
        };
        let working_set = ctx.info.recommended_max_working_set_bytes;
        let quant_mode = resolve_auto_quant_metal(&cfg, &opts, working_set);

        let preserve_native_gguf = opts.quant != crate::unified::UnifiedQuantPref::Bf16;
        let weights = load_metal_unified_weights(
            source,
            &cfg,
            &ctx,
            &kernels,
            quant_mode,
            preserve_native_gguf,
        )?;
        let companion_path = opts.companion_mtp_path.clone().or_else(|| {
            std::env::var_os("DANLU_MTP_PATH")
                .filter(|s| !s.is_empty())
                .map(std::path::PathBuf::from)
        });
        let explicit_dflash = opts
            .dflash_dir
            .as_deref()
            .or_else(|| companion_path.as_deref().filter(|p| is_dflash_gguf_path(p)));
        let dflash = if let Some(df_path) = explicit_dflash {
            let preserve_dflash_gguf = matches!(
                resolve_metal_dflash_paths(df_path, Some(df_path))?,
                Some(MetalDFlashSourcePaths::Gguf(_))
            );
            load_metal_dflash2_if_present(
                df_path,
                Some(df_path),
                &ctx,
                &kernels,
                &cfg,
                quant_mode,
                preserve_dflash_gguf,
            )?
        } else {
            None
        };
        let dflash_taps_dev = if let Some(ref df) = dflash {
            let n_taps = df.target_layer_ids().len();
            let elems = METAL_T_CHUNK * n_taps * (cfg.hidden_size as usize);
            Some(ctx.alloc_zeroed(elems.max(1) * 2)?)
        } else {
            None
        };
        let dflash_taps_host = if let Some(ref df) = dflash {
            let n_taps = df.target_layer_ids().len();
            vec![0u16; METAL_T_CHUNK * n_taps * (cfg.hidden_size as usize)]
        } else {
            Vec::new()
        };
        let mut mtp_head = MetalMtpEagleHead::try_load(source, &cfg, &ctx, &kernels, quant_mode)?;
        let mut mtp_is_companion = false;
        if mtp_head.is_none()
            && dflash.is_none()
            && let Some(ref cpath) = companion_path
            && !is_dflash_gguf_path(cpath)
            && let Some(loaded) =
                MetalMtpEagleHead::try_load_gguf_path(cpath, &cfg, &ctx, &kernels, quant_mode)?
        {
            mtp_head = Some(loaded);
            mtp_is_companion = true;
        }
        let mtp_bytes = mtp_head.as_ref().map_or(0, |m| m.total_vram_bytes);
        let dflash_bytes = dflash.as_ref().map_or(0, |df| df.vram_bytes())
            + dflash_taps_dev.as_ref().map_or(0, |b| b.bytes);
        let spec_enabled = opts.spec_enabled
            && !matches!(
                std::env::var("DANLU_METAL_SPEC").ok()
                    .as_deref()
                    .map(str::trim),
                Some("0" | "false" | "FALSE" | "off" | "OFF")
            );
        let quest_page_budget = std::env::var("DANLU_METAL_QUEST_TOPK").ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let scratch = MetalScratch::allocate(&ctx, &cfg, weights.max_ffn_cols)?;

        let max_slots = opts.max_slots.max(1);
        let max_pages_per_slot = opts.max_seq_len.div_ceil(UNIFIED_KV_PAGE_TOKENS).max(1);
        let desired_pages = max_slots * max_pages_per_slot;

        let gdn_state_bytes = MetalGdnStatePool::estimate_total_bytes(&cfg, max_slots);
        let budget_bytes = opts.effective_memory_budget_bytes(working_set, 88);
        let headroom = if budget_bytes.is_some() {
            0usize
        } else {
            (working_set as usize / 8).max(256 << 20)
        };
        let cap_bytes = budget_bytes.unwrap_or(working_set) as usize;
        let avail_kv_budget = cap_bytes.saturating_sub(
            weights.total_bytes
                + mtp_bytes
                + dflash_bytes
                + scratch.total_bytes
                + gdn_state_bytes
                + headroom,
        );
        let resolved_kv_mode = opts.kv_cache.resolve_for_metal_budget(
            &cfg,
            desired_pages * UNIFIED_KV_PAGE_TOKENS,
            avail_kv_budget as u64,
        );

        let per_page_bytes = estimate_kv_cache_bytes_for_mode(
            &cfg,
            UNIFIED_KV_PAGE_TOKENS,
            max_slots,
            resolved_kv_mode,
        )
        .saturating_sub(estimate_kv_cache_bytes_for_mode(&cfg, 0, max_slots, resolved_kv_mode))
        .max(1) as usize;
        let min_kv_bytes = estimate_kv_cache_bytes_for_mode(
            &cfg,
            max_pages_per_slot * UNIFIED_KV_PAGE_TOKENS,
            max_slots,
            resolved_kv_mode,
        ) as usize;
        let min_required_bytes = weights.total_bytes
            + mtp_bytes
            + dflash_bytes
            + scratch.total_bytes
            + gdn_state_bytes
            + min_kv_bytes;
        if let Some(budget) = budget_bytes
            && (min_required_bytes as u64) > budget
        {
            return Err(RuntimeError::InvalidPlan(format!(
                "Metal memory budget exceeded: minimum footprint {:.2} GiB (weights {:.2} GiB + min KV {:.2} GiB for max_seq={}, kv={}) > budget {:.2} GiB; lower --max-seq, use compressed --kv-cache, or override --memory-budget-gib 0",
                (min_required_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                (weights.total_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                (min_kv_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                opts.max_seq_len,
                resolved_kv_mode.as_str(),
                (budget as f64) / (1024.0 * 1024.0 * 1024.0),
            )));
        }
        let overlay_fixed_bytes =
            estimate_kv_cache_bytes_for_mode(&cfg, 0, max_slots, resolved_kv_mode) as usize;
        let avail_for_pages = avail_kv_budget.saturating_sub(overlay_fixed_bytes);
        let max_by_mem = if cap_bytes > 0 {
            avail_for_pages / per_page_bytes
        } else {
            desired_pages
        };
        let total_pages = max_by_mem
            .min(desired_pages)
            .max(max_pages_per_slot.min(desired_pages))
            .max(1);

        let kv_pool = MetalPagedKvPool::allocate(
            &ctx,
            &cfg,
            total_pages,
            max_slots,
            max_pages_per_slot,
            resolved_kv_mode,
        )?;
        let gdn_pool = MetalGdnStatePool::allocate(&ctx, &cfg, max_slots)?;
        let kv_mgr = SlotPageTable::new(max_slots, total_pages, max_pages_per_slot)?;
        let residency_bufs = collect_unified_residency_bufs(
            &weights,
            mtp_head.as_ref(),
            dflash.as_ref(),
            dflash_taps_dev.as_ref(),
            &kv_pool,
            &gdn_pool,
            &scratch,
        );
        let residency_guard = MetalResidencyGuard::acquire(&ctx, &residency_bufs)?;

        Ok(Self {
            _residency_guard: residency_guard,
            ctx,
            kernels,
            gdn_kernels,
            config: cfg,
            opts,
            quant_mode,
            weights,
            mtp_head,
            mtp_is_companion,
            dflash,
            dflash_taps_dev,
            dflash_taps_host,
            adaptive_draft: AdaptiveDraftPolicy::new(AdaptiveDraftConfig::default()),
            spec_enabled,
            quest_page_budget,
            kv_pool,
            gdn_pool,
            gdn_spec_snapshot: None,
            kv_mgr,
            scratch,
            voi_arbiter: BayesianVoiArbiter::default(),
            last_ceiling_report: None,
        })
    }

    pub fn set_spec_enabled(&mut self, enabled: bool) {
        self.spec_enabled = enabled;
    }

    pub fn ceiling_report(&self) -> Option<BayesianCeilingReport> {
        self.last_ceiling_report
            .clone()
            .or_else(|| Some(self.voi_arbiter.ceiling_report()))
    }

    pub fn active_bytes_per_token(&self) -> u64 {
        let mut bytes = (self.weights.embed_bf16.bytes
            + self.weights.final_norm.bytes
            + self.weights.lm_head.byte_len()) as u64;
        for lw in &self.weights.layers {
            bytes += (lw.attn_norm.bytes
                + lw.post_attn_norm.as_ref().map_or(0, |b| b.bytes)
                + lw.ffn_norm.bytes
                + lw.post_ffn_norm.as_ref().map_or(0, |b| b.bytes)
                + lw.mixer.byte_len()) as u64;
            let ffn_active = match &lw.ffn {
                MetalFfnWeights::Dense { .. } => lw.ffn.byte_len() as u64,
                MetalFfnWeights::Moe(moe) => {
                    let ne = moe.num_experts.max(1) as u64;
                    let tk = moe.top_k.min(moe.num_experts) as u64;
                    let exp_bytes = (moe.experts.byte_len() as u64).saturating_mul(tk) / ne;
                    (moe.byte_len() - moe.experts.byte_len()) as u64 + exp_bytes
                }
                MetalFfnWeights::ParallelDenseAndMoe {
                    gate_up,
                    down,
                    post_ffn_norm_1,
                    pre_ffn_norm_2,
                    moe,
                    post_ffn_norm_2,
                } => {
                    let ne = moe.num_experts.max(1) as u64;
                    let tk = moe.top_k.min(moe.num_experts) as u64;
                    let exp_bytes = (moe.experts.byte_len() as u64).saturating_mul(tk) / ne;
                    (gate_up.byte_len()
                        + down.byte_len()
                        + post_ffn_norm_1.bytes
                        + pre_ffn_norm_2.bytes
                        + post_ffn_norm_2.bytes
                        + (moe.byte_len() - moe.experts.byte_len())) as u64
                        + exp_bytes
                }
            };
            bytes += ffn_active;
        }
        bytes
    }

    pub fn attach_companion_mtp_gguf(&mut self, path: &Path) -> Result<bool, RuntimeError> {
        let loaded = MetalMtpEagleHead::try_load_gguf_path(
            path,
            &self.config,
            &self.ctx,
            &self.kernels,
            self.quant_mode,
        )?;
        let Some(head) = loaded else {
            return Ok(false);
        };
        self._residency_guard = None;
        self.mtp_head = Some(head);
        self.mtp_is_companion = true;
        let residency_bufs = collect_unified_residency_bufs(
            &self.weights,
            self.mtp_head.as_ref(),
            self.dflash.as_ref(),
            self.dflash_taps_dev.as_ref(),
            &self.kv_pool,
            &self.gdn_pool,
            &self.scratch,
        );
        self._residency_guard = MetalResidencyGuard::acquire(&self.ctx, &residency_bufs)?;
        Ok(true)
    }

    #[inline]
    fn tree_verify_supported(&self) -> bool {
        self.kv_pool.kv_mode.tq_bits().is_none()
    }

    pub fn set_quest_page_budget(&mut self, budget: usize) {
        self.quest_page_budget = budget;
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn device_name(&self) -> &str {
        &self.ctx.info.name
    }

    pub fn quant_mode(&self) -> &'static str {
        match self.quant_mode {
            DenseQuantMode::Bf16 => "bf16",
            DenseQuantMode::Fp8 => "fp8",
            DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => "nvfp4",
        }
    }

    pub fn max_slots(&self) -> usize {
        self.kv_mgr.max_slots()
    }

    pub fn slot_seq_len(&self, slot: usize) -> Result<usize, RuntimeError> {
        self.kv_mgr.slot_seq_len(slot)
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<(), RuntimeError> {
        self.kv_mgr.reset_slot(slot)?;
        self.kv_pool.invalidate_slot_overlay(slot)?;
        self.gdn_pool.reset_slot(slot)?;
        if slot == 0
            && let Some(ref mut df) = self.dflash
        {
            df.reset();
        }
        Ok(())
    }

    pub fn rewind_slot(&mut self, slot: usize, new_len: usize) -> Result<(), RuntimeError> {
        self.kv_pool.invalidate_slot_overlay(slot)?;
        if slot == 0
            && let Some(ref mut df) = self.dflash
        {
            df.truncate_kv(new_len);
        }
        self.kv_mgr.rewind_slot(slot, new_len)
    }

    #[inline]
    fn dflash_tap_target(&self) -> Option<(&MetalPipeline, &MetalBuffer, &[usize])> {
        let df = self.dflash.as_ref()?;
        let buf = self.dflash_taps_dev.as_ref()?;
        let ids = df.target_layer_ids();
        if ids.is_empty() {
            return None;
        }
        Some((df.tap_scatter_pipeline(), buf, ids))
    }

    fn read_dflash_taps_to_host(&mut self, t_count: usize) -> Result<usize, RuntimeError> {
        if t_count == 0 {
            return Ok(0);
        }
        let Some(ref df) = self.dflash else {
            return Ok(0);
        };
        let Some(ref taps_dev) = self.dflash_taps_dev else {
            return Ok(0);
        };
        let n_taps = df.target_layer_ids().len();
        if n_taps == 0 {
            return Ok(0);
        }
        let stride = n_taps * (self.config.hidden_size as usize);
        let taps_len = t_count * stride;
        if taps_len > self.dflash_taps_host.len() {
            return Err(RuntimeError::StateError(format!(
                "dflash tap readback len {taps_len} exceeds buffer {}",
                self.dflash_taps_host.len()
            )));
        }
        taps_dev.read_pod(0, &mut self.dflash_taps_host[..taps_len])?;
        Ok(stride)
    }

    fn ingest_dflash_chunk_taps(&mut self, t_count: usize) -> Result<(), RuntimeError> {
        let stride = self.read_dflash_taps_to_host(t_count)?;
        if stride == 0 {
            return Ok(());
        }
        if let Some(ref mut df) = self.dflash {
            df.ingest_context_taps(
                &self.ctx,
                &self.kernels,
                &self.dflash_taps_host[..t_count * stride],
                t_count,
            )?;
        }
        Ok(())
    }

    fn ingest_dflash_selected_taps(&mut self, selected_nodes: &[usize]) -> Result<(), RuntimeError> {
        let c_len = selected_nodes.len();
        if c_len == 0 {
            return Ok(());
        }
        let Some(ref mut df) = self.dflash else {
            return Ok(());
        };
        let n_taps = df.target_layer_ids().len();
        if n_taps == 0 {
            return Ok(());
        }
        let stride = n_taps * (self.config.hidden_size as usize);
        for (dst_idx, &src_node) in selected_nodes.iter().enumerate() {
            if src_node != dst_idx {
                let src_off = src_node * stride;
                let dst_off = dst_idx * stride;
                self.dflash_taps_host
                    .copy_within(src_off..src_off + stride, dst_off);
            }
        }
        df.ingest_context_taps(
            &self.ctx,
            &self.kernels,
            &self.dflash_taps_host[..c_len * stride],
            c_len,
        )
    }

    pub fn verify_tokens_with_logits(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, RuntimeError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let vocab = self.config.vocab_size as usize;
        let mut out = Vec::with_capacity(tokens.len());
        for chunk in tokens.chunks(METAL_LOGITS_CHUNK) {
            let start_pos = self.kv_mgr.slot_seq_len(slot)?;
            let _last_row = self.run_hidden_forward_chunk(slot, chunk, start_pos)?;
            let all_logits = self.compute_logits_rows(chunk.len(), 0)?;
            for t in 0..chunk.len() {
                out.push(all_logits[t * vocab..(t + 1) * vocab].to_vec());
            }
        }
        Ok(out)
    }

    pub fn verify_tokens_greedy(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<Vec<u32>, RuntimeError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(tokens.len());
        for chunk in tokens.chunks(METAL_LOGITS_CHUNK) {
            let start_pos = self.kv_mgr.slot_seq_len(slot)?;
            let (_scores, ids) =
                self.run_verify_chunk_with_topk_mode(slot, chunk, start_pos, 1, GdnCommitMode::InPlace)?;
            out.extend_from_slice(&ids);
        }
        Ok(out)
    }

    fn verify_tree_gpu(
        &mut self,
        slot: usize,
        plan: &SpecTreePlan,
        is_greedy: bool,
        sampling: &SamplingParams,
        rng: &mut SplitMix64,
        use_replay_ssm: bool,
    ) -> Result<(Vec<u32>, Vec<usize>, f64), RuntimeError> {
        let _qos = MetalEncodeQosGuard::enter_user_interactive();
        let n_nodes = plan.node_count;
        if n_nodes == 0 || n_nodes > MAX_SPEC_TREE_NODES {
            return Err(RuntimeError::InvalidArgument(format!(
                "verify_tree_gpu node_count {n_nodes} out of range 1..={MAX_SPEC_TREE_NODES}"
            )));
        }
        let tokens = plan.tokens();
        let start_pos = self.kv_mgr.slot_seq_len(slot)?;
        self.prepare_chunk_inputs(slot, &tokens, start_pos)?;

        let hidden = self.config.hidden_size as usize;
        let vocab = self.config.vocab_size as usize;
        let n_parts = vocab.div_ceil(8).clamp(1, METAL_TOPK_PARTS_CAP);
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);
        let use_fused_greedy = is_greedy && self.lm_head_supports_fused_topk();
        let gdn_mode = if use_replay_ssm {
            GdnCommitMode::DelayedVerify { ring_head: 0 }
        } else {
            GdnCommitMode::InPlace
        };
        let tree_packed = pack_tree_mask_and_depth(plan);

        if !use_fused_greedy {
            let mut draft_toks = [u32::MAX; MAX_SPEC_TREE_NODES];
            let mut draft_probs = [1.0f32; MAX_SPEC_TREE_NODES];
            let mut u_accept = [0.0f32; MAX_SPEC_TREE_NODES];
            let mut u_sample = [0.0f32; MAX_SPEC_TREE_NODES];
            for i in 0..n_nodes {
                if !is_greedy && i + 1 < n_nodes {
                    draft_toks[i] = plan.nodes[i + 1].token_id;
                    draft_probs[i] = 1.0f32;
                } else {
                    draft_toks[i] = u32::MAX;
                    draft_probs[i] = 1.0f32;
                }
                u_accept[i] = rng.next_f64_unit() as f32;
                u_sample[i] = rng.next_f64_unit() as f32;
            }
            self.scratch
                .spec_draft_toks_dev
                .write_pod(0, &draft_toks[..n_nodes])?;
            self.scratch
                .spec_draft_probs_dev
                .write_pod(0, &draft_probs[..n_nodes])?;
            self.scratch
                .spec_u_accept_dev
                .write_pod(0, &u_accept[..n_nodes])?;
            self.scratch
                .spec_u_sample_dev
                .write_pod(0, &u_sample[..n_nodes])?;
        }

        let inv_temp = if is_greedy {
            0.0f32
        } else {
            1.0f32 / sampling.temperature.max(1e-6)
        };
        let verify_p = MslSpecVerifyParams {
            n_nodes: n_nodes as u32,
            vocab: vocab as u32,
            inv_temp,
            has_full_draft: 0,
        };

        let encode_head = |enc: &mut MetalComputeEncoder<'_>| -> Result<(), RuntimeError> {
            let head_prepped = self.final_norm_preps_lm_head_rot();
            if use_fused_greedy {
                encode_lm_head_topk_with_rot(
                    enc,
                    &self.kernels,
                    &self.weights.lm_head,
                    &self.scratch.x_norm,
                    Some(&self.scratch.exl3_x_rot),
                    head_prepped,
                    0,
                    &self.scratch.lm_topk_part_scores,
                    &self.scratch.lm_topk_part_ids,
                    &self.scratch.lm_topk_out_scores,
                    &self.scratch.lm_topk_out_ids,
                    n_nodes,
                    vocab,
                    hidden,
                    n_parts,
                    1,
                    softcap,
                )?;
            } else {
                encode_lm_head_logits_with_prepped(
                    enc,
                    &self.kernels,
                    &self.scratch.dummy,
                    &self.scratch.exl3_x_rot,
                    head_prepped,
                    &self.weights.lm_head,
                    &self.scratch.x_norm,
                    0,
                    &self.scratch.lm_logits_dev,
                    n_nodes,
                    vocab,
                    hidden,
                    softcap,
                );
                enc.memory_barrier_buffers();
                enc.set_pipeline(&self.kernels.spec_verify_reject_sample);
                enc.set_buffer(0, &self.scratch.lm_logits_dev, 0);
                enc.set_buffer(1, &self.scratch.dummy, 0);
                enc.set_buffer(2, &self.scratch.spec_draft_toks_dev, 0);
                enc.set_buffer(3, &self.scratch.spec_draft_probs_dev, 0);
                enc.set_buffer(4, &self.scratch.spec_u_accept_dev, 0);
                enc.set_buffer(5, &self.scratch.spec_u_sample_dev, 0);
                enc.set_buffer(6, &self.scratch.spec_out_accepted_dev, 0);
                enc.set_buffer(7, &self.scratch.spec_out_tokens_dev, 0);
                enc.set_bytes(8, &verify_p);
                enc.dispatch_threadgroups(MtlSize::grid_1d(n_nodes), tg_1d(256));
            }
            Ok(())
        };

        let verify_t0 = Instant::now();
        let num_layers = self.weights.layers.len();
        if use_split_cb(num_layers) {
            let split = num_layers / 2;
            let mut cmd1 = self.ctx.command_buffer_unretained()?;
            {
                let mut enc1 = cmd1.compute_encoder_concurrent()?;
                self.encode_hidden_forward_layer_range_with_tree(
                    &mut enc1,
                    slot,
                    n_nodes,
                    start_pos,
                    None,
                    0..split,
                    gdn_mode,
                    true,
                    Some(tree_packed),
                );
                enc1.end();
            }
            let pending = cmd1.commit_async()?;
            let mut cmd2 = self.ctx.command_buffer_unretained()?;
            {
                let mut enc2 = cmd2.compute_encoder_concurrent()?;
                self.encode_hidden_forward_layer_range_with_tree(
                    &mut enc2,
                    slot,
                    n_nodes,
                    start_pos,
                    None,
                    split..num_layers,
                    gdn_mode,
                    true,
                    Some(tree_packed),
                );
                enc2.end();
                let mut enc_head = cmd2.compute_encoder()?;
                encode_head(&mut enc_head)?;
                enc_head.end();
            }
            cmd2.commit_and_wait()?;
            pending.wait()?;
        } else {
            let mut cmd = self.ctx.command_buffer_unretained()?;
            {
                let mut enc = cmd.compute_encoder_concurrent()?;
                self.encode_hidden_forward_layer_range_with_tree(
                    &mut enc,
                    slot,
                    n_nodes,
                    start_pos,
                    None,
                    0..num_layers,
                    gdn_mode,
                    true,
                    Some(tree_packed),
                );
                enc.end();
                let mut enc_head = cmd.compute_encoder()?;
                encode_head(&mut enc_head)?;
                enc_head.end();
            }
            cmd.commit_and_wait()?;
        }
        let verify_ms = verify_t0.elapsed().as_secs_f64() * 1000.0;
        if slot == 0 {
            self.read_dflash_taps_to_host(n_nodes)?;
        }

        if use_fused_greedy {
            let mut targets = vec![0u32; n_nodes];
            self.scratch.lm_topk_out_ids.read_pod(0, &mut targets)?;
            let mut accepted_path = Vec::with_capacity(n_nodes);
            accepted_path.push(0);
            let mut committed = Vec::with_capacity(n_nodes);
            let mut cur = 0usize;
            loop {
                let t_tok = targets[cur];
                committed.push(t_tok);
                if let Some(child_idx) = plan
                    .children_of(cur)
                    .into_iter()
                    .find(|&c| plan.nodes[c].token_id == t_tok)
                {
                    accepted_path.push(child_idx);
                    cur = child_idx;
                } else {
                    break;
                }
            }
            return Ok((committed, accepted_path, verify_ms));
        }

        let mut out_accepted = vec![0u32; n_nodes];
        let mut out_tokens = vec![0u32; n_nodes];
        self.scratch
            .spec_out_accepted_dev
            .read_pod(0, &mut out_accepted)?;
        self.scratch
            .spec_out_tokens_dev
            .read_pod(0, &mut out_tokens)?;

        if is_greedy {
            let mut accepted_path = Vec::with_capacity(n_nodes);
            accepted_path.push(0);
            let mut committed = Vec::with_capacity(n_nodes);
            let mut cur = 0usize;
            loop {
                let t_tok = out_tokens[cur];
                committed.push(t_tok);
                if let Some(child_idx) = plan
                    .children_of(cur)
                    .into_iter()
                    .find(|&c| plan.nodes[c].token_id == t_tok)
                {
                    accepted_path.push(child_idx);
                    cur = child_idx;
                } else {
                    break;
                }
            }
            Ok((committed, accepted_path, verify_ms))
        } else {
            let mut accepted_path = Vec::with_capacity(n_nodes);
            accepted_path.push(0);
            let mut committed = Vec::with_capacity(n_nodes);
            for t in 0..n_nodes {
                committed.push(out_tokens[t]);
                if t + 1 < n_nodes && out_accepted[t] != 0 {
                    accepted_path.push(t + 1);
                } else {
                    break;
                }
            }
            Ok((committed, accepted_path, verify_ms))
        }
    }

    pub fn commit_gdn_ring_steps(
        &mut self,
        slot: usize,
        ring_head: u32,
        commit_steps: u32,
    ) -> Result<(), RuntimeError> {
        if commit_steps == 0 || self.gdn_pool.slots.is_empty() {
            return Ok(());
        }
        let Some(gdn_k) = self.gdn_kernels.as_ref() else {
            return Ok(());
        };
        let slot_st = self.gdn_pool.slots.get(slot).ok_or_else(|| {
            RuntimeError::InvalidPlan(format!(
                "GDN state slot {slot} >= {}",
                self.gdn_pool.slots.len()
            ))
        })?;
        let tiled_heads = u32::from(self.config.gdn_tiled_heads);
        let mut cmd = self.ctx.command_buffer_unretained()?;
        {
            let mut enc = cmd.compute_encoder_concurrent()?;
            for lw in &self.weights.layers {
                let MetalTokenMixerWeights::Gdn(ref gdn) = lw.mixer else {
                    continue;
                };
                let gdn_st = &slot_st.layers[gdn.gdn_layer_idx];
                let commit_p = MslQwen4GdnRingCommitParams {
                    commit_steps,
                    qk_heads: gdn.qk_heads,
                    v_heads: gdn.v_heads,
                    head_dim: gdn.head_dim,
                    d_tot: gdn.conv_channels,
                    ring_head,
                    ring_cap: METAL_REPLAY_SSM_CAP as u32,
                    tiled_heads,
                };
                enc.set_pipeline(&gdn_k.conv_ring_commit_bf16);
                enc.set_buffer(0, &gdn_st.ring_qkv_raw, 0);
                enc.set_buffer(1, &gdn_st.conv_state, 0);
                enc.set_bytes(2, &commit_p);
                enc.dispatch_threadgroups(
                    MtlSize::grid_1d((gdn.conv_channels as usize).div_ceil(256)),
                    tg_1d(256),
                );

                enc.set_pipeline(&gdn_k.ring_commit_fp32);
                enc.set_buffer(0, &gdn_st.ring_qkv, 0);
                enc.set_buffer(1, &gdn_st.ring_decay, 0);
                enc.set_buffer(2, &gdn_st.ring_beta, 0);
                enc.set_buffer(3, &gdn_st.s_state, 0);
                enc.set_bytes(4, &commit_p);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(gdn.v_heads as usize, gdn.head_dim as usize),
                    tg_1d(32),
                );
            }
            enc.memory_barrier_buffers();
            enc.end();
        }
        cmd.commit_and_wait()?;
        Ok(())
    }

    pub fn greedy_argmax_rows(&mut self, rows: usize) -> Result<Vec<u32>, RuntimeError> {
        if rows == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(rows);
        let mut start = 0usize;
        while start < rows {
            let count = (rows - start).min(METAL_LOGITS_CHUNK);
            let (_scores, ids) = self.compute_topk_rows(count, start, 1)?;
            out.extend_from_slice(&ids);
            start += count;
        }
        Ok(out)
    }

    pub fn prefill_with_logits(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<(u32, Vec<f32>), RuntimeError> {
        let last_row = self.run_prefill_sequence(slot, tokens)?;
        let logits = self.compute_logits_rows(1, last_row)?;
        let next_tok = sample_logits(
            &logits,
            None,
            None,
            tokens,
            &SamplingParams::default(),
            &mut SplitMix64(1),
        )
        .unwrap_or(0);
        Ok((next_tok, logits))
    }

    pub fn decode_step_into(
        &mut self,
        slot: usize,
        token: u32,
        out_logits: &mut [f32],
    ) -> Result<u32, RuntimeError> {
        let vocab = self.config.vocab_size as usize;
        if out_logits.len() < vocab {
            return Err(RuntimeError::InvalidArgument(format!(
                "out_logits len {} < vocab_size {vocab}",
                out_logits.len()
            )));
        }
        let logits = self.run_decode_step_with_logits(slot, token)?;
        out_logits[..vocab].copy_from_slice(&logits[..vocab]);
        let next_tok = sample_logits(
            &out_logits[..vocab],
            None,
            None,
            &[],
            &SamplingParams::default(),
            &mut SplitMix64(1),
        )
        .unwrap_or(0);
        Ok(next_tok)
    }

    pub fn decode_step_greedy(&mut self, slot: usize, token: u32) -> Result<u32, RuntimeError> {
        let (_scores, ids) = self.run_decode_step_with_topk(slot, token, 1)?;
        Ok(ids[0])
    }

    pub fn prefill_greedy(&mut self, slot: usize, tokens: &[u32]) -> Result<u32, RuntimeError> {
        let last_row = self.run_prefill_sequence(slot, tokens)?;
        let (_scores, ids) = self.compute_topk_rows(1, last_row, 1)?;
        Ok(ids[0])
    }

    pub fn hidden_states(&mut self, tokens: &[u32]) -> Result<Vec<f32>, RuntimeError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        self.reset_slot(0)?;
        let hidden = self.config.hidden_size as usize;
        let mut out = Vec::with_capacity(tokens.len() * hidden);
        let mut bf16_buf = vec![0u16; tokens.len().min(METAL_T_CHUNK) * hidden];
        let mut cursor = 0usize;
        for chunk in tokens.chunks(METAL_T_CHUNK) {
            let _last_row = self.run_hidden_forward_chunk(0, chunk, cursor)?;
            let elem_count = chunk.len() * hidden;
            self.scratch.x_norm.read_pod(0, &mut bf16_buf[..elem_count])?;
            out.extend(
                bf16_buf[..elem_count]
                    .iter()
                    .map(|&bits| bf16::from_bits(bits).to_f32()),
            );
            cursor += chunk.len();
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream<F>(
        &mut self,
        slot: usize,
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
        let (generated, stats, _) = self.generate_stream_with_guard(
            slot,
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
        Ok((generated, stats))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream_with_guard<F>(
        &mut self,
        slot: usize,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        sampling: &SamplingParams,
        mut automaton: Option<&mut JsonSchemaAutomaton>,
        defer_schema_until_answer: bool,
        mut guard: Option<&mut LoopGuard>,
        tokenizer: Option<&Tokenizer>,
        cancel: Option<&AtomicBool>,
        mut on_token: F,
    ) -> Result<(Vec<u32>, Qwen4RunStats, bool), RuntimeError>
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_ids.is_empty() {
            return Err(RuntimeError::InvalidArgument(
                "generate_stream requires non-empty prompt".into(),
            ));
        }

        let t0 = Instant::now();
        let vocab = self.config.vocab_size as usize;
        let track_history = sampling.has_token_penalties() || sampling.has_dry() || guard.is_some();
        let mut history = if track_history {
            prompt_ids.to_vec()
        } else {
            Vec::new()
        };
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut rng = SplitMix64(sampling.seed ^ (slot as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut bitmask = automaton.as_ref().map(|_| TokenBitmask::new(vocab));
        let mut utf8_tail = [0u8; 8];
        let mut utf8_len = 0usize;
        let mut piece_scratch = [0u8; 64];
        let mut repetition_stopped = false;
        let mut ttft_ms: Option<f64> = None;
        let mut decode_start: Option<Instant> = None;
        let mut suffix_drafter = SuffixDrafter::new(prompt_ids, 6);
        let has_gdn = self.config.gdn_layer_count() > 0;
        let spec_eligible = self.spec_enabled;
        let mut prev_dflash_confs: Vec<f32> = Vec::new();
        self.voi_arbiter.reset_ceiling_tracker();
        let mut total_decode_rounds = 0usize;
        let mut total_spec_emitted = 0usize;

        if max_new_tokens > 0 {
            let last_row = self.run_prefill_sequence(slot, prompt_ids)?;
            let mut last_hidden_row = last_row;

            while generated.len() < max_new_tokens {
                let step = generated.len();
                if let Some(c) = cancel
                    && c.load(Ordering::Relaxed)
                {
                    break;
                }

                let guard_action = guard.as_deref().map(|g| g.next_action());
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
                let is_pure_temp = !is_greedy && sampling_is_pure_temperature(sampling, logit_bias);

                // Bayesian VOI tree speculation across Suffix + MTP/CompanionDraft:
                // executes 1-pass tree attention verification and GPU rejection sampling
                // with zero full-vocab CPU copy for both temp=0 and temp>0.
                if step > 0
                    && spec_eligible
                    && (is_greedy || is_pure_temp)
                    && !needs_full
                    && !schema_active
                    && matches!(guard_action, None | Some(GuardAction::Continue))
                {
                    let ptok = *generated
                        .last()
                        .ok_or_else(|| RuntimeError::StateError("missing previous token".into()))?;
                    let pos_before = self.kv_mgr.slot_seq_len(slot)?;
                    let avail_seq = self.opts.max_seq_len.saturating_sub(pos_before + 1);
                    let remaining = max_new_tokens - generated.len();
                    let draft_cap = if has_gdn {
                        remaining
                            .saturating_sub(1)
                            .min(avail_seq)
                            .min(METAL_REPLAY_SSM_CAP - 1)
                    } else {
                        remaining.saturating_sub(1).min(avail_seq)
                    };
                    let max_nodes = (draft_cap + 1).min(MAX_SPEC_TREE_NODES);
                    let allow_branching = is_greedy && !has_gdn && self.tree_verify_supported();

                    let mut candidates: Vec<SpecTreeCandidate> = Vec::with_capacity(2);
                    let mut suffix_draft_ms = 0.0f64;
                    let mut dflash_draft_ms = 0.0f64;
                    let mut mtp_draft_ms = 0.0f64;
                    let mut has_suf_strong = false;

                    if max_nodes >= 2 {
                        let suf_t0 = Instant::now();
                        let mut suf_plan = suffix_drafter.propose_tree(max_nodes);
                        suffix_draft_ms = suf_t0.elapsed().as_secs_f64() * 1000.0;
                        if !allow_branching && suf_plan.node_count >= 2 {
                            suf_plan = extract_linear_chain_plan(&suf_plan);
                        }
                        if suf_plan.node_count >= 2 {
                            has_suf_strong = suf_plan.node_count >= 5;
                            let mut cand = SpecTreeCandidate::from_tree(suf_plan);
                            cand.draft_cost_ms_override = Some(suffix_draft_ms);
                            candidates.push(cand);
                        }
                    }

                    if !has_suf_strong
                        && slot == 0
                        && remaining >= 2
                        && draft_cap >= 1
                        && self.dflash.is_some()
                    {
                        let df_block_sub1 = self
                            .dflash
                            .as_ref()
                            .map_or(0, |df| df.block_size().saturating_sub(1));
                        let max_r = draft_cap.min(df_block_sub1);
                        let probe_k = max_r.min(7);
                        let probe_toks = [0u32; 7];
                        let should_run_df = max_r >= 1
                            && (step <= 2
                                || step.is_multiple_of(32)
                                || SpecTreeCandidate::from_linear(
                                    ptok,
                                    SpecDrafterSource::DFlash2,
                                    &probe_toks[..probe_k],
                                    None,
                                )
                                .is_ok_and(|probe_cand| {
                                    !self
                                        .voi_arbiter
                                        .choose_optimal_plan(ptok, &[probe_cand])
                                        .bypassed
                                }));
                        if should_run_df {
                            // DFlash2 predicts all block slots in a single parallel pass; keep the full block width
                            // so VOI prefix pruning can pick the exact optimal verification depth without starving future rounds.
                            let want_r = max_r;
                            let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);
                            if let Some(ref mut df) = self.dflash {
                                let saved_df_kv = df.kv_len();
                                let dt0 = Instant::now();
                                let out = df.draft_block(
                                    &self.ctx,
                                    &self.kernels,
                                    &self.weights.embed_bf16,
                                    &self.weights.lm_head,
                                    softcap,
                                    ptok,
                                    want_r,
                                )?;
                                dflash_draft_ms = dt0.elapsed().as_secs_f64() * 1000.0;
                                df.truncate_kv(saved_df_kv);
                                prev_dflash_confs = out.confidences;
                                if !out.tokens.is_empty()
                                    && let Ok(mut df_plan) = SpecTreePlan::from_linear(
                                        ptok,
                                        SpecDrafterSource::DFlash2,
                                        &out.tokens,
                                    )
                                {
                                    for (i, &c) in prev_dflash_confs.iter().enumerate() {
                                        if i + 1 < df_plan.node_count {
                                            df_plan.nodes[i + 1].cond_accept_prior =
                                                c.clamp(0.01, 0.99);
                                        }
                                    }
                                    let mut cand = SpecTreeCandidate::from_tree(df_plan);
                                    cand.draft_cost_ms_override = Some(dflash_draft_ms);
                                    candidates.push(cand);
                                }
                            }
                        }
                    }

                    if !(has_suf_strong || (slot == 0 && self.dflash.is_some()))
                        && let Some(ref mtp) = self.mtp_head
                        && remaining >= 2
                        && draft_cap >= 1
                        && (!has_gdn || avail_seq >= 2)
                    {
                        let mtp_src = if self.mtp_is_companion {
                            SpecDrafterSource::CompanionDraft
                        } else {
                            SpecDrafterSource::Mtp
                        };
                        let probe_k = draft_cap.clamp(1, 4);
                        let probe_toks = [0u32; 4];
                        let should_run_mtp = SpecTreeCandidate::from_linear(
                            ptok,
                            mtp_src,
                            &probe_toks[..probe_k],
                            None,
                        )
                        .is_ok_and(|probe_cand| {
                            !self
                                .voi_arbiter
                                .choose_optimal_plan(ptok, &[probe_cand])
                                .bypassed
                        });
                        if should_run_mtp {
                            let mtp_t0 = Instant::now();
                            let mtp_cap = if matches!(self.weights.lm_head, MetalLinear::Exl3 { .. })
                                || !self.lm_head_supports_fused_topk()
                            {
                                3
                            } else {
                                6
                            };
                            let mtp_pairs = mtp.draft_tokens_with_confs_in_ctx(
                                &self.ctx,
                                &self.kernels,
                                &self.weights,
                                Some(&self.kv_pool),
                                &self.scratch,
                                &self.config,
                                slot,
                                pos_before,
                                ptok,
                                last_hidden_row,
                                draft_cap.min(mtp_cap),
                            )?;
                            mtp_draft_ms = mtp_t0.elapsed().as_secs_f64() * 1000.0;
                            if !mtp_pairs.is_empty() {
                                let mtp_toks: Vec<u32> =
                                    mtp_pairs.iter().map(|&(t, _)| t).collect();
                                let mtp_confs: Vec<f32> =
                                    mtp_pairs.iter().map(|&(_, c)| c).collect();
                                let mut cand = SpecTreeCandidate::from_linear(
                                    ptok,
                                    mtp_src,
                                    &mtp_toks,
                                    Some(&mtp_confs),
                                )
                                .map_err(|e| RuntimeError::StateError(e.to_string()))?;
                                cand.draft_cost_ms_override = Some(mtp_draft_ms);
                                candidates.push(cand);
                            }
                        }
                    }

                    let mut plan = self.voi_arbiter.choose_optimal_plan(ptok, &candidates);
                    if !allow_branching && !plan.bypassed && plan.node_count >= 2 {
                        plan = extract_linear_chain_plan(&plan);
                    }

                    if !plan.bypassed && plan.node_count >= 2 {
                        let use_replay_ssm =
                            has_gdn && plan.node_count <= METAL_REPLAY_SSM_CAP;
                        if has_gdn && !use_replay_ssm {
                            if self.gdn_spec_snapshot.is_none() {
                                self.gdn_spec_snapshot =
                                    Some(self.gdn_pool.alloc_slot_snapshot(&self.ctx, slot)?);
                            }
                            let snap = self.gdn_spec_snapshot.as_ref().ok_or_else(|| {
                                RuntimeError::StateError("missing GDN snapshot".into())
                            })?;
                            self.gdn_pool.snapshot_slot(slot, snap)?;
                        }

                        let (committed_tokens, accepted_path, verify_ms) = self.verify_tree_gpu(
                            slot,
                            &plan,
                            is_greedy,
                            sampling,
                            &mut rng,
                            use_replay_ssm,
                        )?;

                        let mut stopped = false;
                        let mut emitted_here = 0usize;
                        for &t_tok in &committed_tokens {
                            let is_eos_stop = stop_on_eos
                                && (self.config.eos_token_ids.contains(&t_tok)
                                    || tokenizer.is_some_and(|t| t.eos_id() == Some(t_tok)));
                            generated.push(t_tok);
                            suffix_drafter.push(t_tok);
                            if track_history {
                                history.push(t_tok);
                            }
                            emitted_here += 1;
                            let cont = on_token(t_tok);
                            let mut guard_stop = false;
                            let mut guard_break = false;
                            if let Some(g) = guard.as_deref_mut() {
                                let piece = decode_guard_piece(
                                    t_tok,
                                    tokenizer,
                                    &mut utf8_tail,
                                    &mut utf8_len,
                                    &mut piece_scratch,
                                );
                                match g.observe_token(t_tok, piece, false) {
                                    GuardAction::StopRepetition => {
                                        repetition_stopped = true;
                                        guard_stop = true;
                                    }
                                    GuardAction::Continue => {}
                                    GuardAction::ForceToken(_)
                                    | GuardAction::BiasToken { .. } => {
                                        guard_break = true;
                                    }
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
                            if guard_break {
                                break;
                            }
                        }

                        let accepted_draft = accepted_path.len().saturating_sub(1);
                        let is_contiguous = accepted_path
                            .iter()
                            .enumerate()
                            .all(|(i, &idx)| i == idx);
                        let keep_nodes = accepted_path.len().min(emitted_here);
                        let mut did_recompute_accepted = false;
                        if !is_contiguous {
                            did_recompute_accepted = true;
                            let accepted_toks: Vec<u32> = accepted_path[..keep_nodes]
                                .iter()
                                .map(|&idx| plan.nodes[idx].token_id)
                                .collect();
                            if has_gdn && !use_replay_ssm {
                                let snap = self.gdn_spec_snapshot.as_ref().ok_or_else(|| {
                                    RuntimeError::StateError("missing GDN snapshot".into())
                                })?;
                                self.gdn_pool.restore_slot(slot, snap)?;
                            }
                            self.rewind_slot(slot, pos_before)?;
                            if !stopped && !accepted_toks.is_empty() {
                                last_hidden_row = self.run_hidden_forward_chunk(
                                    slot,
                                    &accepted_toks,
                                    pos_before,
                                )?;
                            } else {
                                last_hidden_row = 0;
                            }
                        } else if use_replay_ssm {
                            if keep_nodes < plan.node_count {
                                self.rewind_slot(slot, pos_before + keep_nodes)?;
                            }
                            if !stopped && keep_nodes > 0 {
                                self.commit_gdn_ring_steps(slot, 0, keep_nodes as u32)?;
                            }
                            last_hidden_row = keep_nodes.saturating_sub(1);
                        } else if has_gdn {
                            if keep_nodes == plan.node_count && !stopped {
                                last_hidden_row = keep_nodes.saturating_sub(1);
                            } else {
                                did_recompute_accepted = true;
                                let snap = self.gdn_spec_snapshot.as_ref().ok_or_else(|| {
                                    RuntimeError::StateError("missing GDN snapshot".into())
                                })?;
                                self.gdn_pool.restore_slot(slot, snap)?;
                                self.rewind_slot(slot, pos_before)?;
                                let accepted_toks: Vec<u32> = accepted_path[..keep_nodes]
                                    .iter()
                                    .map(|&idx| plan.nodes[idx].token_id)
                                    .collect();
                                if !stopped && !accepted_toks.is_empty() {
                                    last_hidden_row = self.run_hidden_forward_chunk(
                                        slot,
                                        &accepted_toks,
                                        pos_before,
                                    )?;
                                } else {
                                    last_hidden_row = keep_nodes.saturating_sub(1);
                                }
                            }
                        } else {
                            if keep_nodes < plan.node_count {
                                self.rewind_slot(slot, pos_before + keep_nodes)?;
                            }
                            last_hidden_row = keep_nodes.saturating_sub(1);
                        }
                        if !did_recompute_accepted && keep_nodes > 0 && slot == 0 {
                            self.ingest_dflash_selected_taps(&accepted_path[..keep_nodes])?;
                        }

                        let obs_draft_ms = match plan.primary_source {
                            SpecDrafterSource::Mtp | SpecDrafterSource::CompanionDraft => {
                                Some(mtp_draft_ms)
                            }
                            SpecDrafterSource::Suffix => Some(suffix_draft_ms),
                            SpecDrafterSource::DFlash2 => Some(dflash_draft_ms),
                        };
                        if plan.primary_source == SpecDrafterSource::DFlash2 {
                            self.adaptive_draft.observe_round(
                                &prev_dflash_confs,
                                accepted_draft,
                                dflash_draft_ms + verify_ms,
                            );
                        }
                        self.voi_arbiter.observe_tree_round(
                            &plan,
                            &accepted_path,
                            verify_ms,
                            obs_draft_ms,
                            Some(accepted_draft),
                        );
                        suffix_drafter.record_tree_outcome(plan.draft_count(), accepted_draft);
                        total_decode_rounds += 1;
                        total_spec_emitted += emitted_here;
                        if stopped {
                            break;
                        }
                        continue;
                    }
                }
                let step_t0 = Instant::now();

                let prev_tok = if step > 0 {
                    Some(
                        *generated
                            .last()
                            .ok_or_else(|| RuntimeError::StateError("missing previous token".into()))?,
                    )
                } else {
                    None
                };

                let picked = if schema_active
                    && let Some(aut) = automaton.as_deref_mut()
                    && let Some(bm_ref) = bitmask.as_mut()
                {
                    let row = if let Some(tok) = prev_tok {
                        let pos = self.kv_mgr.slot_seq_len(slot)?;
                        self.run_hidden_forward_chunk(slot, &[tok], pos)?
                    } else {
                        last_row
                    };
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
                            let logits = self.compute_logits_rows(1, row)?;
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
                            let logits = self.compute_logits_rows(1, row)?;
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
                        Some(GuardAction::ForceToken(tok)) => {
                            if let Some(ptok) = prev_tok {
                                let pos = self.kv_mgr.slot_seq_len(slot)?;
                                self.run_hidden_forward_chunk(slot, &[ptok], pos)?;
                            }
                            Some((tok, false))
                        }
                        _ => {
                            let fetch_topk = |engine: &mut Self, k_top: usize| -> Result<(Vec<f32>, Vec<u32>, usize), RuntimeError> {
                                if let Some(ptok) = prev_tok {
                                    let (scores, ids) = engine.run_decode_step_with_topk(slot, ptok, k_top)?;
                                    Ok((scores, ids, 0))
                                } else {
                                    let (scores, ids) = engine.compute_topk_rows(1, last_row, k_top)?;
                                    Ok((scores, ids, last_row))
                                }
                            };
                            let fetch_logits = |engine: &mut Self| -> Result<Vec<f32>, RuntimeError> {
                                if let Some(ptok) = prev_tok {
                                    engine.run_decode_step_with_logits(slot, ptok)
                                } else {
                                    engine.compute_logits_rows(1, last_row)
                                }
                            };

                            if is_greedy && !needs_full {
                                let (_scores, ids, _) = fetch_topk(self, 1)?;
                                Some((ids[0], false))
                            } else if is_greedy {
                                let (_scores, ids, row_idx) = fetch_topk(self, 1)?;
                                if sampling.greedy_argmax_unaffected(ids[0], &history, logit_bias) {
                                    Some((ids[0], false))
                                } else {
                                    let logits = self.compute_logits_rows(1, row_idx)?;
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
                                let (scores, ids, _) = fetch_topk(self, sampling.top_k)?;
                                let tok =
                                    sample_topk_candidates(&scores, &ids, sampling, &mut rng);
                                Some((tok, false))
                            } else if sampling.top_k > 1 && sampling.top_k <= METAL_TOPK_CANDIDATES {
                                let (scores, ids, row_idx) = fetch_topk(self, sampling.top_k)?;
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
                                        let logits = self.compute_logits_rows(1, row_idx)?;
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
                                let logits = fetch_logits(self)?;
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
                if let Some(ptok) = prev_tok {
                    last_hidden_row = 0;
                    let plain_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                    self.adaptive_draft.observe_plain_step(plain_ms);
                    self.voi_arbiter.observe_tree_round(
                        &SpecTreePlan::plain_decode(ptok),
                        &[0],
                        plain_ms,
                        None,
                        None,
                    );
                    total_decode_rounds += 1;
                    total_spec_emitted += 1;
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
                        || tokenizer.is_some_and(|t| t.eos_id() == Some(tok)));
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
                    let piece = decode_guard_piece(
                        tok,
                        tokenizer,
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
        let gen_decode_cnt = generated.len().saturating_sub(1);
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
        let vram_used = self.weights.total_bytes
            + self.mtp_head.as_ref().map_or(0, |m| m.total_vram_bytes)
            + self.dflash.as_ref().map_or(0, |df| df.vram_bytes())
            + self.dflash_taps_dev.as_ref().map_or(0, |b| b.bytes)
            + self.kv_pool.total_bytes
            + self.gdn_pool.total_bytes
            + self.scratch.total_bytes;
        let vram_total = (self.ctx.info.recommended_max_working_set_bytes as usize).max(vram_used);

        let report = self.voi_arbiter.ceiling_report();
        self.last_ceiling_report = Some(report);
        let decode_rounds = total_decode_rounds.max(if generated.len() > 1 { 1 } else { generated.len() });
        let mean_accept_len = if total_decode_rounds > 0 {
            (total_spec_emitted as f64) / (total_decode_rounds as f64)
        } else {
            1.0
        };
        let stats = Qwen4RunStats {
            prompt_tokens: prompt_ids.len(),
            generated_tokens: generated.len(),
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
            profile: None::<Qwen4Profile>,
        };

        Ok((generated, stats, repetition_stopped))
    }

    pub fn prefill_prepare_range(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<usize, RuntimeError> {
        self.prefill_prepare_range_with_policy(slot, tokens, CachePriority::Normal, None)
    }

    pub fn prefill_prepare_range_with_policy(
        &mut self,
        slot: usize,
        tokens: &[u32],
        priority: CachePriority,
        session_id: Option<&str>,
    ) -> Result<usize, RuntimeError> {
        let mut matched = self
            .kv_mgr
            .prepare_prefill_with_policy(slot, tokens, priority, session_id)?;
        self.kv_pool.invalidate_slot_overlay(slot)?;
        let pages = self.kv_mgr.slot_pages(slot)?;
        self.kv_pool.sync_slot_page_table(slot, pages)?;
        if self.config.gdn_layer_count() > 0 {
            self.gdn_pool.reset_slot(slot)?;
            if slot == 0
                && let Some(ref mut df) = self.dflash
            {
                df.reset();
            }
            return Ok(0);
        }
        if slot == 0
            && let Some(ref mut df) = self.dflash
        {
            if matched > df.kv_len() {
                df.reset();
                self.kv_mgr.rewind_slot(slot, 0)?;
                matched = 0;
            } else {
                df.truncate_kv(matched);
            }
        }
        Ok(matched)
    }

    pub fn commit_partial_prefill(
        &mut self,
        slot: usize,
        computed_tokens: &[u32],
        priority: CachePriority,
    ) -> Result<usize, RuntimeError> {
        if priority == CachePriority::Ephemeral || self.config.gdn_layer_count() > 0 {
            return Ok(0);
        }
        self.kv_mgr
            .commit_partial_prefix(slot, computed_tokens, priority)
    }

    pub fn prefill_slice_hidden(
        &mut self,
        slot: usize,
        full_prompt: &[u32],
        start_pos: usize,
        end_pos: usize,
    ) -> Result<usize, RuntimeError> {
        let mut last_row = 0usize;
        let mut cursor = start_pos;
        while cursor < end_pos {
            let chunk_end = (cursor + METAL_T_CHUNK).min(end_pos);
            last_row = self.run_hidden_forward_chunk(slot, &full_prompt[cursor..chunk_end], cursor)?;
            cursor = chunk_end;
        }
        Ok(last_row)
    }

    pub fn finish_prefill_greedy(&mut self, last_row: usize) -> Result<u32, RuntimeError> {
        if self.lm_head_supports_fused_topk() {
            let (_scores, ids) = self.compute_topk_rows(1, last_row, 1)?;
            Ok(ids[0])
        } else {
            let (tok, _logits) = self.finish_prefill_logits(last_row)?;
            Ok(tok)
        }
    }

    pub fn finish_prefill_topk(
        &mut self,
        last_row: usize,
        k_top: usize,
    ) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        let vocab = self.config.vocab_size as usize;
        let k = k_top.clamp(1, METAL_TOPK_CANDIDATES).min(vocab);
        if self.lm_head_supports_fused_topk() {
            self.compute_topk_rows(1, last_row, k)
        } else {
            let logits = self.compute_logits_rows(1, last_row)?;
            Ok(Self::extract_top_k_host(&logits, k))
        }
    }

    pub fn finish_prefill_logits(
        &mut self,
        last_row: usize,
    ) -> Result<(u32, Vec<f32>), RuntimeError> {
        let logits = self.compute_logits_rows(1, last_row)?;
        let next_tok = sample_logits(
            &logits,
            None,
            None,
            &[],
            &SamplingParams::default(),
            &mut SplitMix64(1),
        )
        .unwrap_or(0);
        Ok((next_tok, logits))
    }

    pub fn prefill_topk(
        &mut self,
        slot: usize,
        tokens: &[u32],
        k_top: usize,
    ) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        let last_row = self.run_prefill_sequence(slot, tokens)?;
        self.finish_prefill_topk(last_row, k_top)
    }

    pub fn decode_batch_greedy(&mut self, batch: &[(usize, u32)]) -> Result<Vec<u32>, RuntimeError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        if batch.len() == 1 {
            let (slot, tok) = batch[0];
            return Ok(vec![self.decode_step_greedy(slot, tok)?]);
        }

        let max_chunk = METAL_LOGITS_CHUNK;
        let vocab = self.config.vocab_size as usize;
        let hidden = self.config.hidden_size as usize;
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);
        let use_fused_topk = self.lm_head_supports_fused_topk();
        let n_parts = vocab.div_ceil(8).clamp(1, METAL_TOPK_PARTS_CAP);

        let mut results = Vec::with_capacity(batch.len());
        let mut toks_host = Vec::with_capacity(max_chunk);
        let mut slots_host = Vec::with_capacity(max_chunk);
        let mut pos_host = Vec::with_capacity(max_chunk);

        for chunk in batch.chunks(max_chunk) {
            let b = chunk.len();
            toks_host.clear();
            slots_host.clear();
            pos_host.clear();

            for &(slot, tok) in chunk {
                let pos = self.kv_mgr.slot_seq_len(slot)?;
                let grew = self.kv_mgr.advance_seq_len(slot, pos + 1)?;
                if grew || pos == 0 {
                    let pages = self.kv_mgr.slot_pages(slot)?;
                    self.kv_pool.sync_slot_page_table(slot, pages)?;
                }
                toks_host.push(tok);
                slots_host.push(slot as u32);
                pos_host.push(pos as u32);
            }

            self.scratch.tok_dev.write_pod(0, &toks_host)?;
            self.scratch.batch_slots_dev.write_pod(0, &slots_host)?;
            self.scratch.batch_pos_dev.write_pod(0, &pos_host)?;

            let _qos = MetalEncodeQosGuard::enter_user_interactive();
            let mut cmd = self.ctx.command_buffer_unretained()?;
            {
                let mut enc = cmd.compute_encoder_concurrent()?;
                let num_layers = self.weights.layers.len();
                self.encode_hidden_forward_layer_range(
                    &mut enc,
                    0,
                    b,
                    0,
                    Some((&slots_host, &pos_host)),
                    0..num_layers,
                    GdnCommitMode::InPlace,
                    true,
                );
                enc.end();
                let mut enc_head = cmd.compute_encoder()?;
                if use_fused_topk {
                    encode_lm_head_topk_with_rot(
                        &mut enc_head,
                        &self.kernels,
                        &self.weights.lm_head,
                        &self.scratch.x_norm,
                        Some(&self.scratch.exl3_x_rot),
                        false,
                        0,
                        &self.scratch.lm_topk_part_scores,
                        &self.scratch.lm_topk_part_ids,
                        &self.scratch.lm_topk_out_scores,
                        &self.scratch.lm_topk_out_ids,
                        b,
                        vocab,
                        hidden,
                        n_parts,
                        1,
                        softcap,
                    )?;
                } else {
                    encode_lm_head_logits(
                        &mut enc_head,
                        &self.kernels,
                        &self.scratch.dummy,
                        &self.scratch.exl3_x_rot,
                        &self.weights.lm_head,
                        &self.scratch.x_norm,
                        0,
                        &self.scratch.lm_logits_dev,
                        b,
                        vocab,
                        hidden,
                        softcap,
                    );
                }
                enc_head.end();
            }
            cmd.commit_and_wait()?;

            if use_fused_topk {
                let mut ids = vec![0u32; b];
                self.scratch.lm_topk_out_ids.read_pod(0, &mut ids)?;
                results.extend_from_slice(&ids);
            } else {
                let mut logits = vec![0.0f32; b * vocab];
                self.scratch.lm_logits_dev.read_pod(0, &mut logits)?;
                for row in 0..b {
                    let row_slice = &logits[row * vocab..(row + 1) * vocab];
                    let (_scores, ids) = Self::extract_top_k_host(row_slice, 1);
                    results.push(ids[0]);
                }
            }
        }
        Ok(results)
    }

#[allow(clippy::type_complexity)]
    pub fn decode_batch_topk(
        &mut self,
        batch: &[(usize, u32)],
        k_top: usize,
    ) -> Result<Vec<(Vec<f32>, Vec<u32>)>, RuntimeError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let vocab = self.config.vocab_size as usize;
        let k = k_top.clamp(1, METAL_TOPK_CANDIDATES).min(vocab);
        if batch.len() == 1 {
            let (slot, tok) = batch[0];
            return Ok(vec![self.run_decode_step_with_topk(slot, tok, k)?]);
        }

        let max_chunk = METAL_LOGITS_CHUNK;
        let hidden = self.config.hidden_size as usize;
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);
        let use_fused_topk = self.lm_head_supports_fused_topk();
        let n_parts = vocab.div_ceil(8).clamp(1, METAL_TOPK_PARTS_CAP);

        let mut results = Vec::with_capacity(batch.len());
        let mut toks_host = Vec::with_capacity(max_chunk);
        let mut slots_host = Vec::with_capacity(max_chunk);
        let mut pos_host = Vec::with_capacity(max_chunk);

        for chunk in batch.chunks(max_chunk) {
            let b = chunk.len();
            toks_host.clear();
            slots_host.clear();
            pos_host.clear();

            for &(slot, tok) in chunk {
                let pos = self.kv_mgr.slot_seq_len(slot)?;
                let grew = self.kv_mgr.advance_seq_len(slot, pos + 1)?;
                if grew || pos == 0 {
                    let pages = self.kv_mgr.slot_pages(slot)?;
                    self.kv_pool.sync_slot_page_table(slot, pages)?;
                }
                toks_host.push(tok);
                slots_host.push(slot as u32);
                pos_host.push(pos as u32);
            }

            self.scratch.tok_dev.write_pod(0, &toks_host)?;
            self.scratch.batch_slots_dev.write_pod(0, &slots_host)?;
            self.scratch.batch_pos_dev.write_pod(0, &pos_host)?;

            let _qos = MetalEncodeQosGuard::enter_user_interactive();
            let mut cmd = self.ctx.command_buffer_unretained()?;
            {
                let mut enc = cmd.compute_encoder_concurrent()?;
                let num_layers = self.weights.layers.len();
                self.encode_hidden_forward_layer_range(
                    &mut enc,
                    0,
                    b,
                    0,
                    Some((&slots_host, &pos_host)),
                    0..num_layers,
                    GdnCommitMode::InPlace,
                    true,
                );
                enc.end();
                let mut enc_head = cmd.compute_encoder()?;
                if use_fused_topk {
                    encode_lm_head_topk_with_rot(
                        &mut enc_head,
                        &self.kernels,
                        &self.weights.lm_head,
                        &self.scratch.x_norm,
                        Some(&self.scratch.exl3_x_rot),
                        false,
                        0,
                        &self.scratch.lm_topk_part_scores,
                        &self.scratch.lm_topk_part_ids,
                        &self.scratch.lm_topk_out_scores,
                        &self.scratch.lm_topk_out_ids,
                        b,
                        vocab,
                        hidden,
                        n_parts,
                        k,
                        softcap,
                    )?;
                } else {
                    encode_lm_head_logits(
                        &mut enc_head,
                        &self.kernels,
                        &self.scratch.dummy,
                        &self.scratch.exl3_x_rot,
                        &self.weights.lm_head,
                        &self.scratch.x_norm,
                        0,
                        &self.scratch.lm_logits_dev,
                        b,
                        vocab,
                        hidden,
                        softcap,
                    );
                }
                enc_head.end();
            }
            cmd.commit_and_wait()?;

            if use_fused_topk {
                let mut scores = vec![0.0f32; b * k];
                let mut ids = vec![0u32; b * k];
                self.scratch.lm_topk_out_scores.read_pod(0, &mut scores)?;
                self.scratch.lm_topk_out_ids.read_pod(0, &mut ids)?;
                for row in 0..b {
                    results.push((
                        scores[row * k..(row + 1) * k].to_vec(),
                        ids[row * k..(row + 1) * k].to_vec(),
                    ));
                }
            } else {
                let mut logits = vec![0.0f32; b * vocab];
                self.scratch.lm_logits_dev.read_pod(0, &mut logits)?;
                for row in 0..b {
                    let row_slice = &logits[row * vocab..(row + 1) * vocab];
                    results.push(Self::extract_top_k_host(row_slice, k));
                }
            }
        }
        Ok(results)
    }

    fn run_prefill_sequence(&mut self, slot: usize, tokens: &[u32]) -> Result<usize, RuntimeError> {
        let matched = self.prefill_prepare_range(slot, tokens)?;
        self.prefill_slice_hidden(slot, tokens, matched, tokens.len())
    }

    fn prepare_chunk_inputs(
        &mut self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(), RuntimeError> {
        let t_count = tokens.len();
        if t_count == 0 || t_count > METAL_T_CHUNK {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid forward chunk len {t_count}"
            )));
        }
        let grew = self.kv_mgr.advance_seq_len(slot, start_pos + t_count)?;
        if grew {
            let pages = self.kv_mgr.slot_pages(slot)?;
            self.kv_pool.sync_slot_page_table(slot, pages)?;
        }
        self.scratch.tok_dev.write_pod(0, tokens)?;
        Ok(())
    }

    fn run_hidden_forward_chunk(
        &mut self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<usize, RuntimeError> {
        let _qos = MetalEncodeQosGuard::enter_user_interactive();
        let t_count = tokens.len();
        self.prepare_chunk_inputs(slot, tokens, start_pos)?;
        let num_layers = self.weights.layers.len();
        if use_split_cb(num_layers) {
            let split = num_layers / 2;
            let mut cmd1 = self.ctx.command_buffer_unretained()?;
            {
                let mut enc1 = cmd1.compute_encoder_concurrent()?;
                self.encode_hidden_forward_layer_range(
                    &mut enc1,
                    slot,
                    t_count,
                    start_pos,
                    None,
                    0..split,
                    GdnCommitMode::InPlace,
                    true,
                );
                enc1.end();
            }
            let pending = cmd1.commit_async()?;
            let mut cmd2 = self.ctx.command_buffer_unretained()?;
            {
                let mut enc2 = cmd2.compute_encoder_concurrent()?;
                self.encode_hidden_forward_layer_range(
                    &mut enc2,
                    slot,
                    t_count,
                    start_pos,
                    None,
                    split..num_layers,
                    GdnCommitMode::InPlace,
                    true,
                );
                enc2.end();
            }
            cmd2.commit_and_wait()?;
            pending.wait()?;
        } else {
            let mut cmd = self.ctx.command_buffer_unretained()?;
            {
                let mut enc = cmd.compute_encoder_concurrent()?;
                self.encode_hidden_forward_layer_range(
                    &mut enc,
                    slot,
                    t_count,
                    start_pos,
                    None,
                    0..num_layers,
                    GdnCommitMode::InPlace,
                    true,
                );
                enc.end();
            }
            cmd.commit_and_wait()?;
        }
        if slot == 0 {
            self.ingest_dflash_chunk_taps(t_count)?;
        }
        Ok(t_count.saturating_sub(1))
    }

    fn run_verify_chunk_with_topk(
        &mut self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
        k_top: usize,
    ) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        self.run_verify_chunk_with_topk_mode(slot, tokens, start_pos, k_top, GdnCommitMode::InPlace)
    }

    fn run_verify_chunk_with_topk_mode(
        &mut self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
        k_top: usize,
        gdn_mode: GdnCommitMode,
    ) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        let _qos = MetalEncodeQosGuard::enter_user_interactive();
        let t_count = tokens.len();
        self.prepare_chunk_inputs(slot, tokens, start_pos)?;

        let hidden = self.config.hidden_size as usize;
        let vocab = self.config.vocab_size as usize;
        let k_top = k_top.clamp(1, METAL_TOPK_CANDIDATES).min(vocab);
        let n_parts = vocab.div_ceil(8).clamp(1, METAL_TOPK_PARTS_CAP);
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);
        let use_fused_topk = self.lm_head_supports_fused_topk();
        let num_layers = self.weights.layers.len();

        let encode_head = |enc: &mut MetalComputeEncoder<'_>| -> Result<(), RuntimeError> {
            let head_prepped = self.final_norm_preps_lm_head_rot();
            if use_fused_topk {
                encode_lm_head_topk_with_rot(
                    enc,
                    &self.kernels,
                    &self.weights.lm_head,
                    &self.scratch.x_norm,
                    Some(&self.scratch.exl3_x_rot),
                    head_prepped,
                    0,
                    &self.scratch.lm_topk_part_scores,
                    &self.scratch.lm_topk_part_ids,
                    &self.scratch.lm_topk_out_scores,
                    &self.scratch.lm_topk_out_ids,
                    t_count,
                    vocab,
                    hidden,
                    n_parts,
                    k_top,
                    softcap,
                )?;
            } else {
                encode_lm_head_logits_with_prepped(
                    enc,
                    &self.kernels,
                    &self.scratch.dummy,
                    &self.scratch.exl3_x_rot,
                    head_prepped,
                    &self.weights.lm_head,
                    &self.scratch.x_norm,
                    0,
                    &self.scratch.lm_logits_dev,
                    t_count,
                    vocab,
                    hidden,
                    softcap,
                );
            }
            enc.memory_barrier_buffers();
            Ok(())
        };

        if use_split_cb(num_layers) {
            let split = num_layers / 2;
            let mut cmd1 = self.ctx.command_buffer_unretained()?;
            {
                let mut enc1 = cmd1.compute_encoder_concurrent()?;
                self.encode_hidden_forward_layer_range(
                    &mut enc1,
                    slot,
                    t_count,
                    start_pos,
                    None,
                    0..split,
                    gdn_mode,
                    true,
                );
                enc1.end();
            }
            let pending = cmd1.commit_async()?;
            let mut cmd2 = self.ctx.command_buffer_unretained()?;
            {
                let mut enc2 = cmd2.compute_encoder_concurrent()?;
                self.encode_hidden_forward_layer_range(
                    &mut enc2,
                    slot,
                    t_count,
                    start_pos,
                    None,
                    split..num_layers,
                    gdn_mode,
                    true,
                );
                enc2.end();
                let mut enc_head = cmd2.compute_encoder()?;
                encode_head(&mut enc_head)?;
                enc_head.end();
            }
            cmd2.commit_and_wait()?;
            pending.wait()?;
        } else {
            let mut cmd = self.ctx.command_buffer_unretained()?;
            {
                let mut enc = cmd.compute_encoder_concurrent()?;
                self.encode_hidden_forward_layer_range(
                    &mut enc,
                    slot,
                    t_count,
                    start_pos,
                    None,
                    0..num_layers,
                    gdn_mode,
                    true,
                );
                enc.end();
                let mut enc_head = cmd.compute_encoder()?;
                encode_head(&mut enc_head)?;
                enc_head.end();
            }
            cmd.commit_and_wait()?;
        }

        if slot == 0 && matches!(gdn_mode, GdnCommitMode::InPlace) {
            self.ingest_dflash_chunk_taps(t_count)?;
        }

        if use_fused_topk {
            let mut scores = vec![0.0f32; t_count * k_top];
            let mut ids = vec![0u32; t_count * k_top];
            self.scratch.lm_topk_out_scores.read_pod(0, &mut scores)?;
            self.scratch.lm_topk_out_ids.read_pod(0, &mut ids)?;
            Ok((scores, ids))
        } else {
            let mut logits = vec![0.0f32; t_count * vocab];
            self.scratch.lm_logits_dev.read_pod(0, &mut logits)?;
            let mut scores = Vec::with_capacity(t_count * k_top);
            let mut ids = Vec::with_capacity(t_count * k_top);
            for row in 0..t_count {
                let (rs, ri) =
                    Self::extract_top_k_host(&logits[row * vocab..(row + 1) * vocab], k_top);
                scores.extend_from_slice(&rs);
                ids.extend_from_slice(&ri);
            }
            Ok((scores, ids))
        }
    }

    fn run_decode_step_with_topk(
        &mut self,
        slot: usize,
        token: u32,
        k_top: usize,
    ) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        let pos = self.kv_mgr.slot_seq_len(slot)?;
        self.run_verify_chunk_with_topk(slot, &[token], pos, k_top)
    }

    fn run_decode_step_with_logits(
        &mut self,
        slot: usize,
        token: u32,
    ) -> Result<Vec<f32>, RuntimeError> {
        let _qos = MetalEncodeQosGuard::enter_user_interactive();
        let pos = self.kv_mgr.slot_seq_len(slot)?;
        self.prepare_chunk_inputs(slot, &[token], pos)?;

        let hidden = self.config.hidden_size as usize;
        let vocab = self.config.vocab_size as usize;
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);
        let num_layers = self.weights.layers.len();
        let head_prepped = self.final_norm_preps_lm_head_rot();

        if use_split_cb(num_layers) {
            let split = num_layers / 2;
            let mut cmd1 = self.ctx.command_buffer_unretained()?;
            {
                let mut enc1 = cmd1.compute_encoder_concurrent()?;
                self.encode_hidden_forward_layer_range(
                    &mut enc1,
                    slot,
                    1,
                    pos,
                    None,
                    0..split,
                    GdnCommitMode::InPlace,
                    true,
                );
                enc1.end();
            }
            let pending = cmd1.commit_async()?;
            let mut cmd2 = self.ctx.command_buffer_unretained()?;
            {
                let mut enc2 = cmd2.compute_encoder_concurrent()?;
                self.encode_hidden_forward_layer_range(
                    &mut enc2,
                    slot,
                    1,
                    pos,
                    None,
                    split..num_layers,
                    GdnCommitMode::InPlace,
                    true,
                );
                enc2.end();
                let mut enc_head = cmd2.compute_encoder()?;
                encode_lm_head_logits_with_prepped(
                    &mut enc_head,
                    &self.kernels,
                    &self.scratch.dummy,
                    &self.scratch.exl3_x_rot,
                    head_prepped,
                    &self.weights.lm_head,
                    &self.scratch.x_norm,
                    0,
                    &self.scratch.lm_logits_dev,
                    1,
                    vocab,
                    hidden,
                    softcap,
                );
                enc_head.end();
            }
            cmd2.commit_and_wait()?;
            pending.wait()?;
        } else {
            let mut cmd = self.ctx.command_buffer_unretained()?;
            {
                let mut enc = cmd.compute_encoder_concurrent()?;
                self.encode_hidden_forward_layer_range(
                    &mut enc,
                    slot,
                    1,
                    pos,
                    None,
                    0..num_layers,
                    GdnCommitMode::InPlace,
                    true,
                );
                enc.end();
                let mut enc_head = cmd.compute_encoder()?;
                encode_lm_head_logits_with_prepped(
                    &mut enc_head,
                    &self.kernels,
                    &self.scratch.dummy,
                    &self.scratch.exl3_x_rot,
                    head_prepped,
                    &self.weights.lm_head,
                    &self.scratch.x_norm,
                    0,
                    &self.scratch.lm_logits_dev,
                    1,
                    vocab,
                    hidden,
                    softcap,
                );
                enc_head.end();
            }
            cmd.commit_and_wait()?;
        }

        if slot == 0 {
            self.ingest_dflash_chunk_taps(1)?;
        }

        let mut logits = vec![0.0f32; vocab];
        self.scratch.lm_logits_dev.read_pod(0, &mut logits)?;
        Ok(logits)
    }

    #[allow(dead_code)]
    fn encode_hidden_forward_chunk(
        &self,
        enc: &mut MetalComputeEncoder<'_>,
        slot: usize,
        t_count: usize,
        start_pos: usize,
        batch_slots: Option<&[u32]>,
    ) {
        let num_layers = self.weights.layers.len();
        let batch_info = batch_slots.map(|s| (s, s));
        self.encode_hidden_forward_layer_range(
            enc,
            slot,
            t_count,
            start_pos,
            batch_info,
            0..num_layers,
            GdnCommitMode::InPlace,
            false,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_hidden_forward_layer_range(
        &self,
        enc: &mut MetalComputeEncoder<'_>,
        slot: usize,
        t_count: usize,
        start_pos: usize,
        batch_info: Option<(&[u32], &[u32])>,
        layer_range: std::ops::Range<usize>,
        gdn_mode: GdnCommitMode,
        concurrent: bool,
    ) {
        self.encode_hidden_forward_layer_range_with_tree(
            enc,
            slot,
            t_count,
            start_pos,
            batch_info,
            layer_range,
            gdn_mode,
            concurrent,
            None,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_hidden_forward_layer_range_with_tree(
        &self,
        enc: &mut MetalComputeEncoder<'_>,
        slot: usize,
        t_count: usize,
        start_pos: usize,
        batch_info: Option<(&[u32], &[u32])>,
        layer_range: std::ops::Range<usize>,
        gdn_mode: GdnCommitMode,
        concurrent: bool,
        tree_packed: Option<([u32; 8], [u32; 4])>,
    ) {
        let batch_slots = batch_info.map(|(s, _)| s);
        let hidden = self.config.hidden_size as usize;
        let vocab = self.config.vocab_size;
        let eps = self.config.rms_norm_eps;
        let add_one = if self.config.rms_norm_add_one { 1.0 } else { 0.0 };
        let act_kind = match self.config.activation {
            ActivationKind::SiLu => 0u32,
            ActivationKind::GeLuTanh => 1u32,
            ActivationKind::GeLu => 2u32,
        };
        let gated_epilogue = if act_kind == 0 { 2u32 } else { 3u32 };
        let embed_scale = self.config.embed_scale.unwrap_or(1.0);
        let num_layers = self.weights.layers.len();
        let pt_all = &self.kv_pool.page_table_all;
        let pt_single_off = self.kv_pool.slot_pt_offset_bytes(slot);
        let pt_stride_u32 = self.kv_pool.slot_pt_stride_u32 as u32;

        let mut next_prepped = if layer_range.start == 0 {
            let embed_params = MslEmbedParams {
                t_count: t_count as u32,
                h_dim: hidden as u32,
                vocab_size: vocab,
                _pad0: 0,
                scale: embed_scale,
            };
            enc.set_pipeline(&self.kernels.embed_gather_scaled_bf16);
            enc.set_buffer(0, &self.scratch.tok_dev, 0);
            enc.set_buffer(1, &self.weights.embed_bf16, 0);
            enc.set_buffer(2, &self.scratch.x_res, 0);
            enc.set_bytes(3, &embed_params);
            enc.dispatch_threadgroups(
                MtlSize::grid_2d(hidden.div_ceil(256), t_count),
                tg_1d(256),
            );
            if concurrent {
                enc.memory_barrier_buffers();
            }

            if !self.weights.layers.is_empty() {
                let prep = self.encode_rmsnorm_for_layer_input(
                    enc,
                    &self.weights.layers[0].attn_norm,
                    0,
                    t_count,
                    eps,
                    add_one,
                );
                if concurrent {
                    enc.memory_barrier_buffers();
                }
                prep
            } else {
                PreppedLayerInput::None
            }
        } else {
            PreppedLayerInput::None
        };

        let tap_binding = if batch_info.is_none()
            && slot == 0
            && (tree_packed.is_some() || matches!(gdn_mode, GdnCommitMode::InPlace))
        {
            self.dflash_tap_target()
        } else {
            None
        };

        let layer_end = layer_range.end;
        for l in layer_range {
            if let Some((tap_pipe, tap_buf, tap_ids)) = tap_binding
                && let Some(tap_idx) = tap_ids.iter().position(|&id| id == l)
            {
                let tap_p = MslTapScatterParams {
                    t_count: t_count as u32,
                    h_dim: hidden as u32,
                    n_taps: tap_ids.len() as u32,
                    tap_idx: tap_idx as u32,
                };
                enc.set_pipeline(tap_pipe);
                enc.set_buffer(0, &self.scratch.x_res, 0);
                enc.set_buffer(1, tap_buf, 0);
                enc.set_bytes(2, &tap_p);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(hidden.div_ceil(256), t_count),
                    tg_1d(256),
                );
            }
            let lw = &self.weights.layers[l];
            let layer_prepped = next_prepped;
            let fuse_attn_res = layer_can_fuse_attn_residual(lw, hidden);
            let (attn_ep, attn_out_buf, attn_res_buf) = if fuse_attn_res {
                (4u32, &self.scratch.x_res, &self.scratch.x_res)
            } else {
                (0u32, &self.scratch.branch_out, &self.scratch.dummy)
            };

            match &lw.mixer {
                MetalTokenMixerWeights::Attention {
                    kv_layer_idx,
                    inv_freq_dev,
                    q_proj,
                    q_gate_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                } => {
                    let spec = self.config.layer_attn_spec(l);
                    let is_kv_shared = self.config.is_kv_shared_layer(l);
                    let need_qkv_had = t_count == 1
                        && (linear_uses_hadamard(q_proj)
                            || q_gate_proj.as_ref().is_some_and(linear_uses_hadamard)
                            || (!is_kv_shared
                                && (linear_uses_hadamard(k_proj)
                                    || v_proj.as_ref().is_some_and(linear_uses_hadamard))));
                    let x_norm_had = need_qkv_had.then(|| {
                        encode_hadamard16_bf16(
                            enc,
                            &self.kernels,
                            &self.scratch.x_norm,
                            &self.scratch.x_had,
                            hidden,
                        );
                        if concurrent {
                            enc.memory_barrier_buffers();
                        }
                        &self.scratch.x_had
                    });
                    let batched_qkv = if !is_kv_shared
                        && q_gate_proj.is_none()
                        && let (
                            MetalLinear::Exl3 {
                                trellis: q_tr,
                                suh: q_suh,
                                svh: q_svh,
                                rows: q_rows,
                                cols: q_cols,
                                k_bits: q_kb,
                                cb_id: q_cb,
                            },
                            MetalLinear::Exl3 {
                                trellis: k_tr,
                                suh: k_suh,
                                svh: k_svh,
                                rows: k_rows,
                                cols: k_cols,
                                k_bits: k_kb,
                                cb_id: k_cb,
                            },
                            Some(MetalLinear::Exl3 {
                                trellis: v_tr,
                                suh: v_suh,
                                svh: v_svh,
                                rows: v_rows,
                                cols: v_cols,
                                k_bits: v_kb,
                                cb_id: v_cb,
                            }),
                        ) = (q_proj, k_proj, v_proj.as_ref())
                        && *q_cols == *k_cols
                        && *q_cols == *v_cols
                    {
                        let prep_p = MslExl3LinearParams {
                            t_count: t_count as u32,
                            rows: *q_rows,
                            cols: *q_cols,
                            k_bits: *q_kb,
                            cb_id: *q_cb,
                            epilogue: 0,
                            k_splits: 1,
                            _pad0: 0,
                        };
                        enc.set_pipeline(&self.kernels.exl3().exl3_prep_wht128_triple_h16);
                        enc.set_buffer(0, &self.scratch.x_norm, 0);
                        enc.set_buffer(1, q_suh, 0);
                        enc.set_buffer(2, k_suh, 0);
                        enc.set_buffer(3, v_suh, 0);
                        enc.set_buffer(4, &self.scratch.exl3_x_rot, 0);
                        enc.set_buffer(5, &self.scratch.exl3_x_rot_b, 0);
                        enc.set_buffer(6, &self.scratch.exl3_x_rot_c, 0);
                        enc.set_bytes(7, &prep_p);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d(((*q_cols / 128) as usize).div_ceil(4), t_count),
                            tg_1d(128),
                        );
                        if concurrent {
                            enc.memory_barrier_buffers();
                        }

                        for (idx, (trellis, svh, x_rot_buf, out_buf, rows, kb, cb)) in [
                            (q_tr, q_svh, &self.scratch.exl3_x_rot, &self.scratch.q_buf, *q_rows, *q_kb, *q_cb),
                            (k_tr, k_svh, &self.scratch.exl3_x_rot_b, &self.scratch.k_buf, *k_rows, *k_kb, *k_cb),
                            (v_tr, v_svh, &self.scratch.exl3_x_rot_c, &self.scratch.v_buf, *v_rows, *v_kb, *v_cb),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            let part_buf = if idx == 1 {
                                &self.scratch.exl3_part_b
                            } else {
                                &self.scratch.exl3_part_a
                            };
                            if concurrent && idx == 2 {
                                enc.memory_barrier_buffers();
                            }
                            encode_exl3_matvec_coal_from_rot(
                                enc,
                                &self.kernels,
                                trellis,
                                svh,
                                x_rot_buf,
                                part_buf,
                                out_buf,
                                &self.scratch.dummy,
                                &self.scratch.dummy,
                                t_count,
                                rows,
                                *q_cols,
                                kb,
                                cb,
                                0,
                                concurrent,
                            );
                        }
                        if concurrent {
                            enc.memory_barrier_buffers();
                        }
                        true
                    } else {
                        false
                    };
                    if !batched_qkv {
                        let fan_non_exl3 = !matches!(q_proj, MetalLinear::Exl3 { .. })
                            && !q_gate_proj
                                .as_ref()
                                .is_some_and(|m| matches!(m, MetalLinear::Exl3 { .. }))
                            && (is_kv_shared
                                || (!matches!(k_proj, MetalLinear::Exl3 { .. })
                                    && !v_proj
                                        .as_ref()
                                        .is_some_and(|m| matches!(m, MetalLinear::Exl3 { .. }))));
                        let allow_sk = !concurrent || !fan_non_exl3;
                        let q_paired = if let Some(qg_proj) = q_gate_proj {
                            let paired = try_encode_exl3_linear_pair_opts(
                                enc,
                                &self.kernels,
                                self.scratch.exl3_refs(),
                                &self.scratch.dummy,
                                &self.scratch.x_norm,
                                q_proj,
                                &self.scratch.q_buf,
                                qg_proj,
                                &self.scratch.q_gate_buf,
                                t_count,
                                concurrent,
                                layer_prepped == PreppedLayerInput::AttnPair,
                            );
                            if paired && concurrent && !fan_non_exl3 {
                                enc.memory_barrier_buffers();
                            }
                            paired
                        } else if is_kv_shared
                            && layer_prepped == PreppedLayerInput::AttnSingle
                            && let MetalLinear::Exl3 {
                                trellis: q_tr,
                                svh: q_svh,
                                rows: q_rows,
                                cols: q_cols,
                                k_bits: q_kb,
                                cb_id: q_cb,
                                ..
                            } = q_proj
                        {
                            encode_exl3_matvec_coal_from_rot(
                                enc,
                                &self.kernels,
                                q_tr,
                                q_svh,
                                &self.scratch.exl3_x_rot,
                                &self.scratch.exl3_part_a,
                                &self.scratch.q_buf,
                                &self.scratch.dummy,
                                &self.scratch.dummy,
                                t_count,
                                *q_rows,
                                *q_cols,
                                *q_kb,
                                *q_cb,
                                0,
                                concurrent,
                            );
                            if concurrent && !fan_non_exl3 {
                                enc.memory_barrier_buffers();
                            }
                            true
                        } else {
                            false
                        };
                        if !q_paired {
                            encode_linear_prehad_opts(
                                enc,
                                &self.kernels,
                                &self.scratch.dummy,
                                self.scratch.exl3_refs(),
                                q_proj,
                                &self.scratch.x_norm,
                                x_norm_had,
                                0,
                                &self.scratch.q_buf,
                                &self.scratch.dummy,
                                t_count,
                                0,
                                allow_sk,
                                concurrent,
                            );
                            if concurrent && !fan_non_exl3 {
                                enc.memory_barrier_buffers();
                            }
                            if let Some(qg_proj) = q_gate_proj {
                                encode_linear_prehad_opts(
                                    enc,
                                    &self.kernels,
                                    &self.scratch.dummy,
                                    self.scratch.exl3_refs(),
                                    qg_proj,
                                    &self.scratch.x_norm,
                                    x_norm_had,
                                    0,
                                    &self.scratch.q_gate_buf,
                                    &self.scratch.dummy,
                                    t_count,
                                    0,
                                    allow_sk,
                                    concurrent,
                                );
                                if concurrent && !fan_non_exl3 {
                                    enc.memory_barrier_buffers();
                                }
                            }
                        }
                        if !is_kv_shared {
                            if let Some(vp) = v_proj
                                && try_encode_exl3_linear_pair(
                                    enc,
                                    &self.kernels,
                                    self.scratch.exl3_refs(),
                                    &self.scratch.dummy,
                                    &self.scratch.x_norm,
                                    k_proj,
                                    &self.scratch.k_buf,
                                    vp,
                                    &self.scratch.v_buf,
                                    t_count,
                                    concurrent,
                                )
                            {
                                if concurrent && !fan_non_exl3 {
                                    enc.memory_barrier_buffers();
                                }
                            } else {
                                encode_linear_prehad_opts(
                                    enc,
                                    &self.kernels,
                                    &self.scratch.dummy,
                                    self.scratch.exl3_refs(),
                                    k_proj,
                                    &self.scratch.x_norm,
                                    x_norm_had,
                                    0,
                                    &self.scratch.k_buf,
                                    &self.scratch.dummy,
                                    t_count,
                                    0,
                                    allow_sk,
                                    concurrent,
                                );
                                if concurrent && !fan_non_exl3 {
                                    enc.memory_barrier_buffers();
                                }
                                if let Some(vp) = v_proj {
                                    encode_linear_prehad_opts(
                                        enc,
                                        &self.kernels,
                                        &self.scratch.dummy,
                                        self.scratch.exl3_refs(),
                                        vp,
                                        &self.scratch.x_norm,
                                        x_norm_had,
                                        0,
                                        &self.scratch.v_buf,
                                        &self.scratch.dummy,
                                        t_count,
                                        0,
                                        allow_sk,
                                        concurrent,
                                    );
                                    if concurrent && !fan_non_exl3 {
                                        enc.memory_barrier_buffers();
                                    }
                                }
                            }
                        }
                        if concurrent && fan_non_exl3 {
                            enc.memory_barrier_buffers();
                        }
                    }

                    let flags = u32::from(self.config.rope_neox)
                        | (u32::from(self.config.has_v_norm) << 1)
                        | (u32::from(spec.k_eq_v) << 2)
                        | (u32::from(spec.proportional_rope) << 3);

                    let rotary_dim = (((spec.head_dim as f32) * spec.partial_rotary_factor)
                        .round() as u32)
                        .clamp(2, spec.head_dim)
                        & !1;
                    let kv_layer = &self.kv_pool.layers[*kv_layer_idx];
                    let total_qk_heads = (spec.num_heads + 2 * spec.num_kv_heads) as usize;
                    let qk_grid_heads = if is_kv_shared {
                        spec.num_heads as usize
                    } else {
                        total_qk_heads
                    };
                    if let Some(tq_bits) = self.kv_pool.kv_mode.tq_bits() {
                        let k_scales = kv_layer.k_scales.as_ref().expect("tq k_scales");
                        let v_scales = kv_layer.v_scales.as_ref().expect("tq v_scales");
                        let ov_k = kv_layer.ov_k.as_ref().expect("tq ov_k");
                        let ov_v = kv_layer.ov_v.as_ref().expect("tq ov_v");
                        let ov_tags = kv_layer.ov_tags.as_ref().expect("tq ov_tags");

                        let qk_params = MslQkNormRopeTqParams {
                            t_count: t_count as u32,
                            num_heads: spec.num_heads,
                            num_kv_heads: spec.num_kv_heads,
                            head_dim: spec.head_dim,
                            rotary_dim,
                            pos_start: if batch_slots.is_some() {
                                pt_stride_u32
                            } else {
                                start_pos as u32
                            },
                            flags,
                            has_q_bias: u32::from(q_bias.is_some()),
                            has_k_bias: u32::from(k_bias.is_some()),
                            has_v_bias: u32::from(v_bias.is_some()),
                            has_q_norm: u32::from(q_norm.is_some()),
                            has_k_norm: u32::from(k_norm.is_some()),
                            slot_id: slot as u32,
                            tq_bits,
                            eps,
                            add_one,
                        };
                        let qk_pso = if batch_slots.is_some() {
                            &self.kernels.qk_norm_rope_tq_kv_append_batch
                        } else {
                            &self.kernels.qk_norm_rope_tq_kv_append
                        };
                        let pt_off = if batch_slots.is_some() { 0 } else { pt_single_off };
                        enc.set_pipeline(qk_pso);
                        enc.set_buffer(0, &self.scratch.q_buf, 0);
                        enc.set_buffer(1, &self.scratch.k_buf, 0);
                        enc.set_buffer(2, &self.scratch.v_buf, 0);
                        enc.set_buffer(3, q_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                        enc.set_buffer(4, k_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                        enc.set_buffer(5, v_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                        enc.set_buffer(6, q_norm.as_ref().unwrap_or(&self.scratch.dummy), 0);
                        enc.set_buffer(7, k_norm.as_ref().unwrap_or(&self.scratch.dummy), 0);
                        enc.set_buffer(8, inv_freq_dev, 0);
                        enc.set_buffer(9, pt_all, pt_off);
                        enc.set_buffer(10, &kv_layer.k_pool, 0);
                        enc.set_buffer(11, &kv_layer.v_pool, 0);
                        enc.set_buffer(12, k_scales, 0);
                        enc.set_buffer(13, v_scales, 0);
                        enc.set_buffer(14, ov_k, 0);
                        enc.set_buffer(15, ov_v, 0);
                        enc.set_buffer(16, ov_tags, 0);
                        if batch_slots.is_some() {
                            enc.set_buffer(17, &self.scratch.batch_slots_dev, 0);
                            enc.set_buffer(18, &self.scratch.batch_pos_dev, 0);
                            enc.set_bytes(19, &qk_params);
                        } else {
                            enc.set_bytes(17, &qk_params);
                        }
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d(qk_grid_heads, t_count),
                            tg_1d(256),
                        );
                        if concurrent {
                            enc.memory_barrier_buffers();
                        }

                        let attn_params = MslTqAttnParams {
                            t_count: t_count as u32,
                            num_heads: spec.num_heads,
                            num_kv_heads: spec.num_kv_heads,
                            head_dim: spec.head_dim,
                            pos_start: if batch_slots.is_some() {
                                pt_stride_u32
                            } else {
                                start_pos as u32
                            },
                            sliding_window: spec.sliding_window.unwrap_or(0),
                            slot_id: slot as u32,
                            tq_bits,
                            scale: self.config.attn_scale(l),
                            softcap: self.config.attn_logit_softcapping.unwrap_or(0.0),
                        };
                        let attn_pso = if batch_slots.is_some() {
                            &self.kernels.paged_gqa_tq_decode_batch
                        } else if t_count == 1 {
                            &self.kernels.paged_gqa_tq_decode
                        } else {
                            &self.kernels.paged_gqa_tq_prefill
                        };
                        enc.set_pipeline(attn_pso);
                        enc.set_buffer(0, &self.scratch.q_buf, 0);
                        enc.set_buffer(1, &kv_layer.k_pool, 0);
                        enc.set_buffer(2, &kv_layer.v_pool, 0);
                        enc.set_buffer(3, k_scales, 0);
                        enc.set_buffer(4, v_scales, 0);
                        enc.set_buffer(5, pt_all, pt_off);
                        enc.set_buffer(6, ov_k, 0);
                        enc.set_buffer(7, ov_v, 0);
                        enc.set_buffer(8, ov_tags, 0);
                        enc.set_buffer(9, &self.scratch.attn_out, 0);
                        if batch_slots.is_some() {
                            enc.set_buffer(10, &self.scratch.batch_slots_dev, 0);
                            enc.set_buffer(11, &self.scratch.batch_pos_dev, 0);
                            enc.set_bytes(12, &attn_params);
                        } else {
                            enc.set_bytes(10, &attn_params);
                        }
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d(spec.num_heads as usize, t_count),
                            tg_1d(256),
                        );
                    } else if let (Some(k_ring), Some(v_ring)) =
                        (&kv_layer.swa_k_ring, &kv_layer.swa_v_ring)
                    {
                        let swa_win = spec.sliding_window.unwrap_or(kv_layer.swa_ring_cap as u32);
                        let ring_cap = kv_layer.swa_ring_cap as u32;
                        let scale = self.config.attn_scale(l);
                        let softcap = self.config.attn_logit_softcapping.unwrap_or(0.0);
                        if let Some((slots, positions)) = batch_info {
                            for (bi, (&s_u32, &pos_u32)) in
                                slots.iter().zip(positions.iter()).enumerate()
                            {
                                let slot_off = (s_u32 as usize) * kv_layer.swa_slot_bytes;
                                let q_off =
                                    bi * (spec.num_heads as usize) * (spec.head_dim as usize) * 2;
                                let kv_off = bi
                                    * (spec.num_kv_heads as usize)
                                    * (spec.head_dim as usize)
                                    * 2;
                                let qk_params = MslQkNormRopeTqParams {
                                    t_count: 1,
                                    num_heads: spec.num_heads,
                                    num_kv_heads: spec.num_kv_heads,
                                    head_dim: spec.head_dim,
                                    rotary_dim,
                                    pos_start: pos_u32,
                                    flags,
                                    has_q_bias: u32::from(q_bias.is_some()),
                                    has_k_bias: u32::from(k_bias.is_some()),
                                    has_v_bias: u32::from(v_bias.is_some()),
                                    has_q_norm: u32::from(q_norm.is_some()),
                                    has_k_norm: u32::from(k_norm.is_some()),
                                    slot_id: ring_cap,
                                    tq_bits: 0,
                                    eps,
                                    add_one,
                                };
                                enc.set_pipeline(&self.kernels.mla_quest().swa_qk_norm_rope_ring_write_bf16);
                                enc.set_buffer(0, &self.scratch.q_buf, q_off);
                                enc.set_buffer(1, &self.scratch.k_buf, kv_off);
                                enc.set_buffer(2, &self.scratch.v_buf, kv_off);
                                enc.set_buffer(3, q_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                                enc.set_buffer(4, k_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                                enc.set_buffer(5, v_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                                enc.set_buffer(6, q_norm.as_ref().unwrap_or(&self.scratch.dummy), 0);
                                enc.set_buffer(7, k_norm.as_ref().unwrap_or(&self.scratch.dummy), 0);
                                enc.set_buffer(8, inv_freq_dev, 0);
                                enc.set_buffer(9, k_ring, slot_off);
                                enc.set_buffer(10, v_ring, slot_off);
                                enc.set_bytes(11, &qk_params);
                                enc.dispatch_threadgroups(
                                    MtlSize::grid_2d(qk_grid_heads, 1),
                                    tg_1d(256),
                                );
                                if concurrent {
                                    enc.memory_barrier_buffers();
                                }

                                let swa_p = MslSdpa2PassParams {
                                    t_count: 1,
                                    num_heads: spec.num_heads,
                                    num_kv_heads: spec.num_kv_heads,
                                    head_dim: spec.head_dim,
                                    pos_start: pos_u32,
                                    sliding_window: swa_win,
                                    n_splits: ring_cap,
                                    _pad0: 0,
                                    scale,
                                    softcap,
                                };
                                enc.set_pipeline(&self.kernels.mla_quest().paged_gqa_swa_ring_decode);
                                enc.set_buffer(0, &self.scratch.q_buf, q_off);
                                enc.set_buffer(1, k_ring, slot_off);
                                enc.set_buffer(2, v_ring, slot_off);
                                enc.set_buffer(3, &self.scratch.attn_out, q_off);
                                enc.set_bytes(4, &swa_p);
                                enc.dispatch_threadgroups(
                                    MtlSize::grid_1d(spec.num_heads as usize),
                                    tg_1d(128),
                                );
                            }
                        } else if let Some((tree_mask_packed, tree_depth_packed)) = tree_packed {
                            let slot_off = slot * kv_layer.swa_slot_bytes;
                            let qk_params = MslQkNormRopeTqParams {
                                t_count: t_count as u32,
                                num_heads: spec.num_heads,
                                num_kv_heads: spec.num_kv_heads,
                                head_dim: spec.head_dim,
                                rotary_dim,
                                pos_start: start_pos as u32,
                                flags,
                                has_q_bias: u32::from(q_bias.is_some()),
                                has_k_bias: u32::from(k_bias.is_some()),
                                has_v_bias: u32::from(v_bias.is_some()),
                                has_q_norm: u32::from(q_norm.is_some()),
                                has_k_norm: u32::from(k_norm.is_some()),
                                slot_id: ring_cap,
                                tq_bits: 0,
                                eps,
                                add_one,
                            };
                            let tree_p = MslTreeAttnParams {
                                t_count: t_count as u32,
                                num_heads: spec.num_heads,
                                num_kv_heads: spec.num_kv_heads,
                                head_dim: spec.head_dim,
                                pos_start: start_pos as u32,
                                sliding_window: swa_win,
                                scale,
                                softcap,
                                tree_mask_packed,
                                tree_depth_packed,
                            };
                            enc.set_pipeline(&self.kernels.mla_quest().swa_qk_norm_rope_tree_write_bf16);
                            enc.set_buffer(0, &self.scratch.q_buf, 0);
                            enc.set_buffer(1, &self.scratch.k_buf, 0);
                            enc.set_buffer(2, &self.scratch.v_buf, 0);
                            enc.set_buffer(3, q_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                            enc.set_buffer(4, k_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                            enc.set_buffer(5, v_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                            enc.set_buffer(6, q_norm.as_ref().unwrap_or(&self.scratch.dummy), 0);
                            enc.set_buffer(7, k_norm.as_ref().unwrap_or(&self.scratch.dummy), 0);
                            enc.set_buffer(8, inv_freq_dev, 0);
                            enc.set_buffer(9, k_ring, slot_off);
                            enc.set_buffer(10, v_ring, slot_off);
                            enc.set_bytes(11, &qk_params);
                            enc.set_bytes(12, &tree_p);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d(qk_grid_heads, t_count),
                                tg_1d(256),
                            );
                            if concurrent {
                                enc.memory_barrier_buffers();
                            }

                            enc.set_pipeline(&self.kernels.mla_quest().paged_gqa_swa_ring_tree_verify);
                            enc.set_buffer(0, &self.scratch.q_buf, 0);
                            enc.set_buffer(1, k_ring, slot_off);
                            enc.set_buffer(2, v_ring, slot_off);
                            enc.set_buffer(3, &self.scratch.attn_out, 0);
                            enc.set_bytes(4, &tree_p);
                            enc.set_bytes(5, &ring_cap);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d(spec.num_heads as usize, t_count),
                                tg_1d(128),
                            );
                        } else {
                            let slot_off = slot * kv_layer.swa_slot_bytes;
                            let qk_params = MslQkNormRopeTqParams {
                                t_count: t_count as u32,
                                num_heads: spec.num_heads,
                                num_kv_heads: spec.num_kv_heads,
                                head_dim: spec.head_dim,
                                rotary_dim,
                                pos_start: start_pos as u32,
                                flags,
                                has_q_bias: u32::from(q_bias.is_some()),
                                has_k_bias: u32::from(k_bias.is_some()),
                                has_v_bias: u32::from(v_bias.is_some()),
                                has_q_norm: u32::from(q_norm.is_some()),
                                has_k_norm: u32::from(k_norm.is_some()),
                                slot_id: ring_cap,
                                tq_bits: 0,
                                eps,
                                add_one,
                            };
                            enc.set_pipeline(&self.kernels.mla_quest().swa_qk_norm_rope_ring_write_bf16);
                            enc.set_buffer(0, &self.scratch.q_buf, 0);
                            enc.set_buffer(1, &self.scratch.k_buf, 0);
                            enc.set_buffer(2, &self.scratch.v_buf, 0);
                            enc.set_buffer(3, q_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                            enc.set_buffer(4, k_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                            enc.set_buffer(5, v_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                            enc.set_buffer(6, q_norm.as_ref().unwrap_or(&self.scratch.dummy), 0);
                            enc.set_buffer(7, k_norm.as_ref().unwrap_or(&self.scratch.dummy), 0);
                            enc.set_buffer(8, inv_freq_dev, 0);
                            enc.set_buffer(9, k_ring, slot_off);
                            enc.set_buffer(10, v_ring, slot_off);
                            enc.set_bytes(11, &qk_params);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d(qk_grid_heads, t_count),
                                tg_1d(256),
                            );
                            if concurrent {
                                enc.memory_barrier_buffers();
                            }

                            let swa_p = MslSdpa2PassParams {
                                t_count: t_count as u32,
                                num_heads: spec.num_heads,
                                num_kv_heads: spec.num_kv_heads,
                                head_dim: spec.head_dim,
                                pos_start: start_pos as u32,
                                sliding_window: swa_win,
                                n_splits: ring_cap,
                                _pad0: 0,
                                scale,
                                softcap,
                            };
                            if t_count == 1 {
                                let eff_k_len = (start_pos + 1).min(swa_win as usize);
                                if eff_k_len >= 256 && spec.head_dim <= 512 {
                                    let n_splits = (eff_k_len / 64).clamp(4, METAL_SDPA_MAX_SPLITS);
                                    let swa_sk_p = MslSdpa2PassParams {
                                        t_count: 1,
                                        num_heads: spec.num_heads,
                                        num_kv_heads: spec.num_kv_heads,
                                        head_dim: spec.head_dim,
                                        pos_start: start_pos as u32,
                                        sliding_window: swa_win,
                                        n_splits: n_splits as u32,
                                        _pad0: 0,
                                        scale,
                                        softcap,
                                    };
                                    enc.set_pipeline(
                                        &self.kernels.mla_quest().paged_gqa_swa_ring_decode_splitk_stage1,
                                    );
                                    enc.set_buffer(0, &self.scratch.q_buf, 0);
                                    enc.set_buffer(1, k_ring, slot_off);
                                    enc.set_buffer(2, v_ring, slot_off);
                                    enc.set_buffer(3, &self.scratch.attn_splitk_o, 0);
                                    enc.set_buffer(4, &self.scratch.attn_splitk_m, 0);
                                    enc.set_buffer(5, &self.scratch.attn_splitk_l, 0);
                                    enc.set_bytes(6, &swa_sk_p);
                                    enc.set_bytes(7, &ring_cap);
                                    enc.dispatch_threadgroups(
                                        MtlSize::grid_2d(spec.num_heads as usize, n_splits),
                                        tg_1d(256),
                                    );
                                    if concurrent {
                                        enc.memory_barrier_buffers();
                                    }
                                    enc.set_pipeline(&self.kernels.sdpa_vector_2pass_reduce);
                                    enc.set_buffer(0, &self.scratch.attn_splitk_o, 0);
                                    enc.set_buffer(1, &self.scratch.attn_splitk_m, 0);
                                    enc.set_buffer(2, &self.scratch.attn_splitk_l, 0);
                                    enc.set_buffer(3, &self.scratch.attn_out, 0);
                                    enc.set_bytes(4, &swa_sk_p);
                                    enc.dispatch_threadgroups(
                                        MtlSize::grid_2d(spec.num_heads as usize, 1),
                                        tg_1d(256),
                                    );
                                } else {
                                    enc.set_pipeline(&self.kernels.mla_quest().paged_gqa_swa_ring_decode);
                                    enc.set_buffer(0, &self.scratch.q_buf, 0);
                                    enc.set_buffer(1, k_ring, slot_off);
                                    enc.set_buffer(2, v_ring, slot_off);
                                    enc.set_buffer(3, &self.scratch.attn_out, 0);
                                    enc.set_bytes(4, &swa_p);
                                    enc.dispatch_threadgroups(
                                        MtlSize::grid_1d(spec.num_heads as usize),
                                        tg_1d(128),
                                    );
                                }
                            } else {
                                enc.set_pipeline(&self.kernels.mla_quest().paged_gqa_swa_ring_prefill);
                                enc.set_buffer(0, &self.scratch.q_buf, 0);
                                enc.set_buffer(1, k_ring, slot_off);
                                enc.set_buffer(2, v_ring, slot_off);
                                enc.set_buffer(3, &self.scratch.attn_out, 0);
                                enc.set_bytes(4, &swa_p);
                                enc.dispatch_threadgroups(
                                    MtlSize::grid_2d(spec.num_heads as usize, t_count),
                                    tg_1d(128),
                                );
                            }
                        }
                    } else {
                        let seq_len_after = start_pos + t_count;
                        let num_pages_active = seq_len_after.div_ceil(UNIFIED_KV_PAGE_TOKENS);
                        let quest_enabled = batch_info.is_none()
                            && self.quest_page_budget > 0
                            && !is_kv_shared
                            && kv_layer.quest_k_min.is_some()
                            && kv_layer.quest_k_max.is_some();
                        let quest_slot_off = slot * kv_layer.quest_slot_bytes;
                        if quest_enabled {
                            let q_k_min = kv_layer.quest_k_min.as_ref().expect("quest_k_min");
                            let q_k_max = kv_layer.quest_k_max.as_ref().expect("quest_k_max");
                            let append_p = MslQuestParams {
                                num_heads: spec.num_heads,
                                num_kv_heads: spec.num_kv_heads,
                                head_dim: spec.head_dim,
                                num_pages: t_count as u32,
                                seq_len: start_pos as u32,
                                top_k_pages: 0,
                                page_tokens: UNIFIED_KV_PAGE_TOKENS as u32,
                                scale: 0.0,
                            };
                            enc.set_pipeline(&self.kernels.mla_quest().quest_append_unrotated_bounds_bf16);
                            enc.set_buffer(0, &self.scratch.k_buf, 0);
                            enc.set_buffer(1, q_k_min, quest_slot_off);
                            enc.set_buffer(2, q_k_max, quest_slot_off);
                            enc.set_bytes(3, &append_p);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d(
                                    (spec.head_dim as usize).div_ceil(64),
                                    spec.num_kv_heads as usize,
                                ),
                                tg_1d(64),
                            );
                        }
                        let use_quest_decode = quest_enabled
                            && t_count == 1
                            && num_pages_active > self.quest_page_budget
                            && num_pages_active <= METAL_QUEST_MAX_PAGES
                            && self.quest_page_budget <= METAL_QUEST_MAX_TOPK;
                        if use_quest_decode {
                            if concurrent {
                                enc.memory_barrier_buffers();
                            }
                            let q_k_min = kv_layer.quest_k_min.as_ref().expect("quest_k_min");
                            let q_k_max = kv_layer.quest_k_max.as_ref().expect("quest_k_max");
                            let score_p = MslQuestParams {
                                num_heads: spec.num_heads,
                                num_kv_heads: spec.num_kv_heads,
                                head_dim: spec.head_dim,
                                num_pages: num_pages_active as u32,
                                seq_len: seq_len_after as u32,
                                top_k_pages: self.quest_page_budget as u32,
                                page_tokens: UNIFIED_KV_PAGE_TOKENS as u32,
                                scale: self.config.attn_scale(l),
                            };
                            enc.set_pipeline(&self.kernels.mla_quest().quest_score_pages_bf16);
                            enc.set_buffer(0, &self.scratch.q_buf, 0);
                            enc.set_buffer(1, q_k_min, quest_slot_off);
                            enc.set_buffer(2, q_k_max, quest_slot_off);
                            enc.set_buffer(3, &self.scratch.quest_page_scores, 0);
                            enc.set_bytes(4, &score_p);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d(
                                    num_pages_active.div_ceil(4),
                                    spec.num_heads as usize,
                                ),
                                tg_1d(128),
                            );
                            if concurrent {
                                enc.memory_barrier_buffers();
                            }
                            let sel_p = MslQuestSelectParams {
                                num_heads: spec.num_heads,
                                num_kv_heads: spec.num_kv_heads,
                                num_pages: num_pages_active as u32,
                                top_k_pages: self.quest_page_budget as u32,
                                pin_sink_pages: 1,
                                pin_tail_pages: 2,
                                _pad0: 0,
                                _pad1: 0,
                            };
                            enc.set_pipeline(&self.kernels.mla_quest().quest_select_gqa_shared_pages);
                            enc.set_buffer(0, &self.scratch.quest_page_scores, 0);
                            enc.set_buffer(1, &self.scratch.quest_selected_pages, 0);
                            enc.set_bytes(2, &sel_p);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_1d(spec.num_kv_heads as usize),
                                tg_1d(256),
                            );
                            if concurrent {
                                enc.memory_barrier_buffers();
                            }
                        }

                        let qk_params = MslQkNormRopeParams {
                            t_count: t_count as u32,
                            num_heads: spec.num_heads,
                            num_kv_heads: spec.num_kv_heads,
                            head_dim: spec.head_dim,
                            rotary_dim,
                            pos_start: if batch_slots.is_some() {
                                pt_stride_u32
                            } else {
                                start_pos as u32
                            },
                            flags,
                            has_q_bias: u32::from(q_bias.is_some()),
                            has_k_bias: u32::from(k_bias.is_some()),
                            has_v_bias: u32::from(v_bias.is_some()),
                            has_q_norm: u32::from(q_norm.is_some()),
                            has_k_norm: u32::from(k_norm.is_some()),
                            eps,
                            add_one,
                        };
                        let attn_scale = self.config.attn_scale(l);
                        let softcap = self.config.attn_logit_softcapping.unwrap_or(0.0);
                        let sliding_window = spec.sliding_window.unwrap_or(0);
                        let pt_off = if batch_slots.is_some() { 0 } else { pt_single_off };

                        if let Some((tree_mask_packed, tree_depth_packed)) = tree_packed
                            && batch_slots.is_none()
                        {
                            let tree_p = MslTreeAttnParams {
                                t_count: t_count as u32,
                                num_heads: spec.num_heads,
                                num_kv_heads: spec.num_kv_heads,
                                head_dim: spec.head_dim,
                                pos_start: start_pos as u32,
                                sliding_window,
                                scale: attn_scale,
                                softcap,
                                tree_mask_packed,
                                tree_depth_packed,
                            };
                            enc.set_pipeline(&self.kernels.qk_norm_rope_tree_kv_append);
                            enc.set_buffer(0, &self.scratch.q_buf, 0);
                            enc.set_buffer(1, &self.scratch.k_buf, 0);
                            enc.set_buffer(2, &self.scratch.v_buf, 0);
                            enc.set_buffer(3, q_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                            enc.set_buffer(4, k_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                            enc.set_buffer(5, v_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                            enc.set_buffer(6, q_norm.as_ref().unwrap_or(&self.scratch.dummy), 0);
                            enc.set_buffer(7, k_norm.as_ref().unwrap_or(&self.scratch.dummy), 0);
                            enc.set_buffer(8, inv_freq_dev, 0);
                            enc.set_buffer(9, pt_all, pt_off);
                            enc.set_buffer(10, &kv_layer.k_pool, 0);
                            enc.set_buffer(11, &kv_layer.v_pool, 0);
                            enc.set_bytes(12, &qk_params);
                            enc.set_bytes(13, &tree_p);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d(qk_grid_heads, t_count),
                                tg_1d(256),
                            );
                            if concurrent {
                                enc.memory_barrier_buffers();
                            }

                            enc.set_pipeline(&self.kernels.paged_gqa_tree_verify);
                            enc.set_buffer(0, &self.scratch.q_buf, 0);
                            enc.set_buffer(1, &kv_layer.k_pool, 0);
                            enc.set_buffer(2, &kv_layer.v_pool, 0);
                            enc.set_buffer(3, pt_all, pt_off);
                            enc.set_buffer(4, &self.scratch.attn_out, 0);
                            enc.set_bytes(5, &tree_p);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d(spec.num_heads as usize, t_count),
                                tg_1d(256),
                            );
                        } else {
                        let qk_pso = if batch_slots.is_some() {
                            &self.kernels.qk_norm_rope_paged_kv_append_batch
                        } else {
                            &self.kernels.qk_norm_rope_paged_kv_append
                        };
                        enc.set_pipeline(qk_pso);
                        enc.set_buffer(0, &self.scratch.q_buf, 0);
                        enc.set_buffer(1, &self.scratch.k_buf, 0);
                        enc.set_buffer(2, &self.scratch.v_buf, 0);
                        enc.set_buffer(3, q_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                        enc.set_buffer(4, k_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                        enc.set_buffer(5, v_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                        enc.set_buffer(6, q_norm.as_ref().unwrap_or(&self.scratch.dummy), 0);
                        enc.set_buffer(7, k_norm.as_ref().unwrap_or(&self.scratch.dummy), 0);
                        enc.set_buffer(8, inv_freq_dev, 0);
                        enc.set_buffer(9, pt_all, pt_off);
                        enc.set_buffer(10, &kv_layer.k_pool, 0);
                        enc.set_buffer(11, &kv_layer.v_pool, 0);
                        if batch_slots.is_some() {
                            enc.set_buffer(12, &self.scratch.batch_slots_dev, 0);
                            enc.set_buffer(13, &self.scratch.batch_pos_dev, 0);
                            enc.set_bytes(14, &qk_params);
                        } else {
                            enc.set_bytes(12, &qk_params);
                        }
                        enc.dispatch_threadgroups(
                            MtlSize::grid_2d(qk_grid_heads, t_count),
                            tg_1d(256),
                        );
                        if concurrent {
                            enc.memory_barrier_buffers();
                        }

                        let eff_k_len = if sliding_window > 0 {
                            seq_len_after.min(sliding_window as usize)
                        } else {
                            seq_len_after
                        };
                        if use_quest_decode {
                            let q_p = MslQuestParams {
                                num_heads: spec.num_heads,
                                num_kv_heads: spec.num_kv_heads,
                                head_dim: spec.head_dim,
                                num_pages: num_pages_active as u32,
                                seq_len: seq_len_after as u32,
                                top_k_pages: self.quest_page_budget as u32,
                                page_tokens: UNIFIED_KV_PAGE_TOKENS as u32,
                                scale: attn_scale,
                            };
                            enc.set_pipeline(&self.kernels.mla_quest().paged_gqa_quest_decode_bf16);
                            enc.set_buffer(0, &self.scratch.q_buf, 0);
                            enc.set_buffer(1, &kv_layer.k_pool, 0);
                            enc.set_buffer(2, &kv_layer.v_pool, 0);
                            enc.set_buffer(3, pt_all, pt_off);
                            enc.set_buffer(4, &self.scratch.quest_selected_pages, 0);
                            enc.set_buffer(5, &self.scratch.attn_out, 0);
                            enc.set_bytes(6, &q_p);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_1d(spec.num_heads as usize),
                                tg_1d(128),
                            );
                        } else if batch_slots.is_none() && t_count == 1 && eff_k_len >= 256 {
                            let n_splits = (eff_k_len / 64).clamp(4, METAL_SDPA_MAX_SPLITS);
                            let sdpa_p = MslSdpa2PassParams {
                                t_count: 1,
                                num_heads: spec.num_heads,
                                num_kv_heads: spec.num_kv_heads,
                                head_dim: spec.head_dim,
                                pos_start: start_pos as u32,
                                sliding_window,
                                n_splits: n_splits as u32,
                                _pad0: 0,
                                scale: attn_scale,
                                softcap,
                            };
                            enc.set_pipeline(&self.kernels.sdpa_vector_2pass_stage1);
                            enc.set_buffer(0, &self.scratch.q_buf, 0);
                            enc.set_buffer(1, &kv_layer.k_pool, 0);
                            enc.set_buffer(2, &kv_layer.v_pool, 0);
                            enc.set_buffer(3, pt_all, pt_off);
                            enc.set_buffer(4, &self.scratch.attn_splitk_o, 0);
                            enc.set_buffer(5, &self.scratch.attn_splitk_m, 0);
                            enc.set_buffer(6, &self.scratch.attn_splitk_l, 0);
                            enc.set_bytes(7, &sdpa_p);
                            enc.dispatch_threadgroups(
                                MtlSize::new(spec.num_heads as usize, n_splits, 1),
                                tg_1d(256),
                            );
                            if concurrent {
                                enc.memory_barrier_buffers();
                            }
                            enc.set_pipeline(&self.kernels.sdpa_vector_2pass_reduce);
                            enc.set_buffer(0, &self.scratch.attn_splitk_o, 0);
                            enc.set_buffer(1, &self.scratch.attn_splitk_m, 0);
                            enc.set_buffer(2, &self.scratch.attn_splitk_l, 0);
                            enc.set_buffer(3, &self.scratch.attn_out, 0);
                            enc.set_bytes(4, &sdpa_p);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d(spec.num_heads as usize, 1),
                                tg_1d(256),
                            );
                        } else if batch_slots.is_none()
                            && t_count >= 16
                            && self.kernels.supports_simdgroup_matrix
                            && spec.head_dim <= 256
                        {
                            let attn_params = MslAttnParams {
                                t_count: t_count as u32,
                                num_heads: spec.num_heads,
                                num_kv_heads: spec.num_kv_heads,
                                head_dim: spec.head_dim,
                                pos_start: start_pos as u32,
                                sliding_window,
                                scale: attn_scale,
                                softcap,
                            };
                            let bq = if spec.head_dim > 128 { 16 } else { 32 };
                            enc.set_pipeline(&self.kernels.paged_gqa_steel_prefill_causal);
                            enc.set_buffer(0, &self.scratch.q_buf, 0);
                            enc.set_buffer(1, &kv_layer.k_pool, 0);
                            enc.set_buffer(2, &kv_layer.v_pool, 0);
                            enc.set_buffer(3, pt_all, pt_off);
                            enc.set_buffer(4, &self.scratch.attn_out, 0);
                            enc.set_bytes(5, &attn_params);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d(spec.num_heads as usize, t_count.div_ceil(bq)),
                                tg_1d(128),
                            );
                        } else {
                            let attn_params = MslAttnParams {
                                t_count: t_count as u32,
                                num_heads: spec.num_heads,
                                num_kv_heads: spec.num_kv_heads,
                                head_dim: spec.head_dim,
                                pos_start: if batch_slots.is_some() {
                                    pt_stride_u32
                                } else {
                                    start_pos as u32
                                },
                                sliding_window,
                                scale: attn_scale,
                                softcap,
                            };
                            let attn_pso = if batch_slots.is_some() {
                                &self.kernels.paged_gqa_flash_decode_batch
                            } else if t_count == 1 {
                                &self.kernels.paged_gqa_flash_decode
                            } else {
                                &self.kernels.paged_gqa_prefill_causal
                            };
                            enc.set_pipeline(attn_pso);
                            enc.set_buffer(0, &self.scratch.q_buf, 0);
                            enc.set_buffer(1, &kv_layer.k_pool, 0);
                            enc.set_buffer(2, &kv_layer.v_pool, 0);
                            enc.set_buffer(3, pt_all, pt_off);
                            enc.set_buffer(4, &self.scratch.attn_out, 0);
                            if batch_slots.is_some() {
                                enc.set_buffer(5, &self.scratch.batch_slots_dev, 0);
                                enc.set_buffer(6, &self.scratch.batch_pos_dev, 0);
                                enc.set_bytes(7, &attn_params);
                            } else {
                                enc.set_bytes(5, &attn_params);
                            }
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d(spec.num_heads as usize, t_count),
                                tg_1d(256),
                            );
                        }
                        }
                    }
                    if concurrent {
                        enc.memory_barrier_buffers();
                    }

                    if q_gate_proj.is_some() {
                        let q_elems = t_count * ((spec.num_heads * spec.head_dim) as usize);
                        let sg_params = MslSoftcapParams {
                            n: q_elems as u32,
                            softcap: 0.0,
                        };
                        enc.set_pipeline(&self.kernels.mul_sigmoid_inplace_bf16);
                        enc.set_buffer(0, &self.scratch.attn_out, 0);
                        enc.set_buffer(1, &self.scratch.q_gate_buf, 0);
                        enc.set_bytes(2, &sg_params);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_1d(q_elems.div_ceil(256)),
                            tg_1d(256),
                        );
                        if concurrent {
                            enc.memory_barrier_buffers();
                        }
                    }

                    let o_had = (t_count == 1 && linear_uses_hadamard(o_proj)).then(|| {
                        let cols = o_proj.cols() as usize;
                        encode_hadamard16_bf16(
                            enc,
                            &self.kernels,
                            &self.scratch.attn_out,
                            &self.scratch.x_had,
                            cols,
                        );
                        if concurrent {
                            enc.memory_barrier_buffers();
                        }
                        &self.scratch.x_had
                    });
                    encode_linear_prehad_res_opts(
                        enc,
                        &self.kernels,
                        &self.scratch.dummy,
                        self.scratch.exl3_refs(),
                        o_proj,
                        &self.scratch.attn_out,
                        o_had,
                        0,
                        attn_out_buf,
                        &self.scratch.dummy,
                        attn_res_buf,
                        t_count,
                        attn_ep,
                        true,
                        concurrent,
                    );
                }
                MetalTokenMixerWeights::Mla(mla) => {
                    let mla_cfg = self.config.mla.as_ref().expect("MLA config required");
                    let spec = self.config.layer_attn_spec(l);
                    let num_heads = spec.num_heads;
                    let d_nope = mla_cfg.qk_nope_head_dim;
                    let d_rope = mla_cfg.qk_rope_head_dim;
                    let d_kv_lora = mla_cfg.kv_lora_rank;
                    let d_v = mla_cfg.v_head_dim;
                    let rotary_dim = d_rope & !1;
                    let scale = self.config.mla_attn_scale(l);
                    let kv_layer = &self.kv_pool.layers[mla.kv_layer_idx];
                    let latent_kv = kv_layer.mla_latent.as_ref().expect("mla_latent");

                    if let (Some(qa), Some(qn), Some(qb)) =
                        (&mla.q_a_proj, &mla.q_a_norm, &mla.q_b_proj)
                    {
                        encode_linear_prehad_opts(
                            enc,
                            &self.kernels,
                            &self.scratch.dummy,
                            self.scratch.exl3_refs(),
                            qa,
                            &self.scratch.x_norm,
                            None,
                            0,
                            &self.scratch.q_gate_buf,
                            &self.scratch.dummy,
                            t_count,
                            0,
                            true,
                            concurrent,
                        );
                        if concurrent {
                            enc.memory_barrier_buffers();
                        }
                        let q_norm_p = MslNormParams {
                            t_count: t_count as u32,
                            h_dim: qa.rows(),
                            has_weight: 1,
                            has_next: 0,
                            has_next_weight: 0,
                            eps,
                            add_one,
                            layer_scalar: 1.0,
                        };
                        enc.set_pipeline(&self.kernels.rmsnorm_bf16);
                        enc.set_buffer(0, &self.scratch.q_gate_buf, 0);
                        enc.set_buffer(1, qn, 0);
                        enc.set_buffer(2, &self.scratch.mla_q_absorbed, 0);
                        enc.set_bytes(3, &q_norm_p);
                        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
                        if concurrent {
                            enc.memory_barrier_buffers();
                        }
                        encode_linear_prehad_opts(
                            enc,
                            &self.kernels,
                            &self.scratch.dummy,
                            self.scratch.exl3_refs(),
                            qb,
                            &self.scratch.mla_q_absorbed,
                            None,
                            0,
                            &self.scratch.q_buf,
                            &self.scratch.dummy,
                            t_count,
                            0,
                            true,
                            concurrent,
                        );
                    } else if let Some(ref qp) = mla.q_proj {
                        encode_linear_prehad_opts(
                            enc,
                            &self.kernels,
                            &self.scratch.dummy,
                            self.scratch.exl3_refs(),
                            qp,
                            &self.scratch.x_norm,
                            None,
                            0,
                            &self.scratch.q_buf,
                            &self.scratch.dummy,
                            t_count,
                            0,
                            true,
                            concurrent,
                        );
                    }
                    if concurrent {
                        enc.memory_barrier_buffers();
                    }
                    encode_linear_prehad_opts(
                        enc,
                        &self.kernels,
                        &self.scratch.dummy,
                        self.scratch.exl3_refs(),
                        &mla.kv_a_proj,
                        &self.scratch.x_norm,
                        None,
                        0,
                        &self.scratch.k_buf,
                        &self.scratch.dummy,
                        t_count,
                        0,
                        true,
                        concurrent,
                    );
                    if concurrent {
                        enc.memory_barrier_buffers();
                    }

                    let mut run_mla_slice = |t_n: usize,
                                             q_byte_off: usize,
                                             k_byte_off: usize,
                                             out_byte_off: usize,
                                             cur_slot: usize,
                                             cur_pos: usize| {
                        let latent_off = cur_slot * kv_layer.mla_slot_bytes;
                        let prefill_p = MslMlaPrefillParams {
                            t_count: t_n as u32,
                            num_heads,
                            start_pos: cur_pos as u32,
                            d_nope,
                            d_rope,
                            d_kv_lora,
                            d_v,
                            scale,
                        };
                        enc.set_pipeline(&self.kernels.mla_quest().mla_split_q_bf16);
                        enc.set_buffer(0, &self.scratch.q_buf, q_byte_off);
                        enc.set_buffer(1, &self.scratch.v_buf, 0);
                        enc.set_buffer(2, &self.scratch.mla_q_rope, 0);
                        enc.set_bytes(3, &prefill_p);
                        enc.dispatch_threadgroups(
                            MtlSize::new(
                                ((d_nope + d_rope) as usize).div_ceil(256),
                                num_heads as usize,
                                t_n,
                            ),
                            tg_1d(256),
                        );
                        if concurrent {
                            enc.memory_barrier_buffers();
                        }

                        let app_p = MslMlaAppendParams {
                            t_count: t_n as u32,
                            num_heads,
                            start_pos: cur_pos as u32,
                            d_nope,
                            d_rope,
                            d_kv_lora,
                            rotary_dim,
                            rope_neox: u32::from(self.config.rope_neox),
                            eps,
                            _pad0: 0,
                        };
                        let mla_tree_p = tree_packed.map(|(tree_mask_packed, tree_depth_packed)| {
                            MslTreeAttnParams {
                                t_count: t_n as u32,
                                num_heads,
                                num_kv_heads: 1,
                                head_dim: d_kv_lora + d_rope,
                                pos_start: cur_pos as u32,
                                sliding_window: 0,
                                scale,
                                softcap: 0.0,
                                tree_mask_packed,
                                tree_depth_packed,
                            }
                        });
                        if let Some(ref tp) = mla_tree_p {
                            enc.set_pipeline(&self.kernels.mla_quest().mla_kv_rope_tree_append_bf16);
                            enc.set_buffer(0, &self.scratch.k_buf, k_byte_off);
                            enc.set_buffer(1, &mla.kv_a_norm, 0);
                            enc.set_buffer(2, &mla.inv_freq_dev, 0);
                            enc.set_buffer(3, &self.scratch.mla_q_rope, 0);
                            enc.set_buffer(4, latent_kv, latent_off);
                            enc.set_bytes(5, &app_p);
                            enc.set_bytes(6, tp);
                            enc.dispatch_threadgroups(MtlSize::grid_1d(t_n), tg_1d(256));
                        } else {
                            enc.set_pipeline(&self.kernels.mla_quest().mla_kv_rope_append_bf16);
                            enc.set_buffer(0, &self.scratch.k_buf, k_byte_off);
                            enc.set_buffer(1, &mla.kv_a_norm, 0);
                            enc.set_buffer(2, &mla.inv_freq_dev, 0);
                            enc.set_buffer(3, &self.scratch.mla_q_rope, 0);
                            enc.set_buffer(4, latent_kv, latent_off);
                            enc.set_bytes(5, &app_p);
                            enc.dispatch_threadgroups(MtlSize::grid_1d(t_n), tg_1d(256));
                        }
                        if concurrent {
                            enc.memory_barrier_buffers();
                        }

                        if t_n == 1 && mla_tree_p.is_none() {
                            let mla_p = MslMlaParams {
                                num_heads,
                                seq_len: (cur_pos + 1) as u32,
                                d_nope,
                                d_rope,
                                d_kv_lora,
                                d_v,
                                scale,
                                _pad0: 0,
                            };
                            enc.set_pipeline(&self.kernels.mla_quest().mla_absorb_q_bf16);
                            enc.set_buffer(0, &self.scratch.v_buf, 0);
                            enc.set_buffer(1, &mla.w_uk, 0);
                            enc.set_buffer(2, &self.scratch.mla_q_absorbed, 0);
                            enc.set_bytes(3, &mla_p);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d(
                                    (d_kv_lora as usize).div_ceil(128),
                                    num_heads as usize,
                                ),
                                tg_1d(128),
                            );
                            if concurrent {
                                enc.memory_barrier_buffers();
                            }

                            if (cur_pos + 1) >= 64 && d_kv_lora <= 512 && d_rope <= 256 {
                                let n_splits = ((cur_pos + 1) / 48).clamp(2, METAL_SDPA_MAX_SPLITS);
                                let mla_sk_p = MslMlaParams {
                                    _pad0: n_splits as u32,
                                    ..mla_p
                                };
                                enc.set_pipeline(&self.kernels.mla_quest().mla_latent_decode_splitk_stage1);
                                enc.set_buffer(0, &self.scratch.mla_q_absorbed, 0);
                                enc.set_buffer(1, &self.scratch.mla_q_rope, 0);
                                enc.set_buffer(2, latent_kv, latent_off);
                                enc.set_buffer(3, &self.scratch.attn_splitk_o, 0);
                                enc.set_buffer(4, &self.scratch.attn_splitk_m, 0);
                                enc.set_buffer(5, &self.scratch.attn_splitk_l, 0);
                                enc.set_bytes(6, &mla_sk_p);
                                enc.dispatch_threadgroups(
                                    MtlSize::grid_2d(num_heads as usize, n_splits),
                                    tg_1d(256),
                                );
                                if concurrent {
                                    enc.memory_barrier_buffers();
                                }
                                enc.set_pipeline(&self.kernels.mla_quest().mla_latent_decode_splitk_reduce);
                                enc.set_buffer(0, &self.scratch.attn_splitk_o, 0);
                                enc.set_buffer(1, &self.scratch.attn_splitk_m, 0);
                                enc.set_buffer(2, &self.scratch.attn_splitk_l, 0);
                                enc.set_buffer(3, &self.scratch.mla_out_latent, 0);
                                enc.set_bytes(4, &mla_sk_p);
                                enc.dispatch_threadgroups(
                                    MtlSize::grid_1d(num_heads as usize),
                                    tg_1d(256),
                                );
                            } else {
                                enc.set_pipeline(&self.kernels.mla_quest().mla_latent_decode_bf16);
                                enc.set_buffer(0, &self.scratch.mla_q_absorbed, 0);
                                enc.set_buffer(1, &self.scratch.mla_q_rope, 0);
                                enc.set_buffer(2, latent_kv, latent_off);
                                enc.set_buffer(3, &self.scratch.mla_out_latent, 0);
                                enc.set_bytes(4, &mla_p);
                                enc.dispatch_threadgroups(
                                    MtlSize::grid_1d(num_heads as usize),
                                    tg_1d(128),
                                );
                            }
                            if concurrent {
                                enc.memory_barrier_buffers();
                            }

                            enc.set_pipeline(&self.kernels.mla_quest().mla_project_v_bf16);
                            enc.set_buffer(0, &self.scratch.mla_out_latent, 0);
                            enc.set_buffer(1, &mla.w_uv, 0);
                            enc.set_buffer(2, &self.scratch.attn_out, out_byte_off);
                            enc.set_bytes(3, &mla_p);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d(
                                    (d_v as usize).div_ceil(4),
                                    num_heads as usize,
                                ),
                                tg_1d(128),
                            );
                        } else {
                            enc.set_pipeline(&self.kernels.mla_quest().mla_absorb_q_batch_bf16);
                            enc.set_buffer(0, &self.scratch.v_buf, 0);
                            enc.set_buffer(1, &mla.w_uk, 0);
                            enc.set_buffer(2, &self.scratch.mla_q_absorbed, 0);
                            enc.set_bytes(3, &prefill_p);
                            enc.dispatch_threadgroups(
                                MtlSize::new(
                                    (d_kv_lora as usize).div_ceil(128),
                                    num_heads as usize,
                                    t_n,
                                ),
                                tg_1d(128),
                            );
                            if concurrent {
                                enc.memory_barrier_buffers();
                            }

                            if let Some(ref tp) = mla_tree_p {
                                enc.set_pipeline(&self.kernels.mla_quest().mla_latent_tree_verify_bf16);
                                enc.set_buffer(0, &self.scratch.mla_q_absorbed, 0);
                                enc.set_buffer(1, &self.scratch.mla_q_rope, 0);
                                enc.set_buffer(2, latent_kv, latent_off);
                                enc.set_buffer(3, &self.scratch.mla_out_latent, 0);
                                enc.set_bytes(4, &prefill_p);
                                enc.set_bytes(5, tp);
                                enc.dispatch_threadgroups(
                                    MtlSize::grid_2d(num_heads as usize, t_n),
                                    tg_1d(128),
                                );
                            } else {
                                enc.set_pipeline(&self.kernels.mla_quest().mla_latent_prefill_bf16);
                                enc.set_buffer(0, &self.scratch.mla_q_absorbed, 0);
                                enc.set_buffer(1, &self.scratch.mla_q_rope, 0);
                                enc.set_buffer(2, latent_kv, latent_off);
                                enc.set_buffer(3, &self.scratch.mla_out_latent, 0);
                                enc.set_bytes(4, &prefill_p);
                                enc.dispatch_threadgroups(
                                    MtlSize::grid_2d(num_heads as usize, t_n),
                                    tg_1d(128),
                                );
                            }
                            if concurrent {
                                enc.memory_barrier_buffers();
                            }

                            enc.set_pipeline(&self.kernels.mla_quest().mla_project_v_batch_bf16);
                            enc.set_buffer(0, &self.scratch.mla_out_latent, 0);
                            enc.set_buffer(1, &mla.w_uv, 0);
                            enc.set_buffer(2, &self.scratch.attn_out, out_byte_off);
                            enc.set_bytes(3, &prefill_p);
                            enc.dispatch_threadgroups(
                                MtlSize::new(
                                    (d_v as usize).div_ceil(4),
                                    num_heads as usize,
                                    t_n,
                                ),
                                tg_1d(128),
                            );
                        }
                        if concurrent {
                            enc.memory_barrier_buffers();
                        }
                    };

                    if let Some((slots, positions)) = batch_info {
                        let q_row_bytes = (num_heads as usize) * ((d_nope + d_rope) as usize) * 2;
                        let k_row_bytes = ((d_kv_lora + d_rope) as usize) * 2;
                        let o_row_bytes = (num_heads as usize) * (d_v as usize) * 2;
                        for (bi, (&s_u32, &pos_u32)) in
                            slots.iter().zip(positions.iter()).enumerate()
                        {
                            run_mla_slice(
                                1,
                                bi * q_row_bytes,
                                bi * k_row_bytes,
                                bi * o_row_bytes,
                                s_u32 as usize,
                                pos_u32 as usize,
                            );
                        }
                    } else {
                        run_mla_slice(t_count, 0, 0, 0, slot, start_pos);
                    }

                    encode_linear_prehad_res_opts(
                        enc,
                        &self.kernels,
                        &self.scratch.dummy,
                        self.scratch.exl3_refs(),
                        &mla.o_proj,
                        &self.scratch.attn_out,
                        None,
                        0,
                        attn_out_buf,
                        &self.scratch.dummy,
                        attn_res_buf,
                        t_count,
                        attn_ep,
                        true,
                        concurrent,
                    );
                }
                MetalTokenMixerWeights::Gdn(gdn) => {
                    let Some(gdn_k) = self.gdn_kernels.as_ref() else {
                        unreachable!("GDN kernels must be compiled when GDN layers are present");
                    };
                    let need_gdn_had = t_count == 1
                        && (linear_uses_hadamard(&gdn.in_proj_qkv)
                            || linear_uses_hadamard(&gdn.in_proj_z)
                            || linear_uses_hadamard(&gdn.in_proj_a)
                            || linear_uses_hadamard(&gdn.in_proj_b));
                    let x_norm_had = need_gdn_had.then(|| {
                        encode_hadamard16_bf16(
                            enc,
                            &self.kernels,
                            &self.scratch.x_norm,
                            &self.scratch.x_had,
                            hidden,
                        );
                        if concurrent {
                            enc.memory_barrier_buffers();
                        }
                        &self.scratch.x_had
                    });
                    if let (
                        MetalLinear::Exl3 {
                            trellis: qkv_tr,
                            suh: qkv_suh,
                            svh: qkv_svh,
                            rows: qkv_rows,
                            cols: qkv_cols,
                            k_bits: qkv_kb,
                            cb_id: qkv_cb,
                        },
                        MetalLinear::Exl3 {
                            trellis: z_tr,
                            suh: z_suh,
                            svh: z_svh,
                            rows: z_rows,
                            cols: z_cols,
                            k_bits: z_kb,
                            cb_id: z_cb,
                        },
                    ) = (&gdn.in_proj_qkv, &gdn.in_proj_z)
                        && *qkv_cols == *z_cols
                    {
                        let ab_non_exl3 = !matches!(gdn.in_proj_a, MetalLinear::Exl3 { .. })
                            && !matches!(gdn.in_proj_b, MetalLinear::Exl3 { .. });
                        if layer_prepped != PreppedLayerInput::AttnPair {
                            let prep_p = MslExl3LinearParams {
                                t_count: t_count as u32,
                                rows: *qkv_rows,
                                cols: *qkv_cols,
                                k_bits: *qkv_kb,
                                cb_id: *qkv_cb,
                                epilogue: 0,
                                k_splits: 1,
                                _pad0: 0,
                            };
                            enc.set_pipeline(&self.kernels.exl3().exl3_prep_wht128_pair_h16);
                            enc.set_buffer(0, &self.scratch.x_norm, 0);
                            enc.set_buffer(1, qkv_suh, 0);
                            enc.set_buffer(2, z_suh, 0);
                            enc.set_buffer(3, &self.scratch.exl3_x_rot, 0);
                            enc.set_buffer(4, &self.scratch.exl3_x_rot_b, 0);
                            enc.set_bytes(5, &prep_p);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d(
                                    ((*qkv_cols / 128) as usize).div_ceil(4),
                                    t_count,
                                ),
                                tg_1d(128),
                            );
                        }
                        if ab_non_exl3 {
                            encode_linear_prehad_opts(
                                enc,
                                &self.kernels,
                                &self.scratch.dummy,
                                self.scratch.exl3_refs(),
                                &gdn.in_proj_a,
                                &self.scratch.x_norm,
                                x_norm_had,
                                0,
                                &self.scratch.gdn_a,
                                &self.scratch.dummy,
                                t_count,
                                0,
                                false,
                                concurrent,
                            );
                            encode_linear_prehad_opts(
                                enc,
                                &self.kernels,
                                &self.scratch.dummy,
                                self.scratch.exl3_refs(),
                                &gdn.in_proj_b,
                                &self.scratch.x_norm,
                                x_norm_had,
                                0,
                                &self.scratch.gdn_b,
                                &self.scratch.dummy,
                                t_count,
                                0,
                                false,
                                concurrent,
                            );
                        }
                        if layer_prepped != PreppedLayerInput::AttnPair {
                            enc.memory_barrier_buffers();
                        }
                        encode_exl3_matvec_pair_from_rot(
                            enc,
                            &self.kernels,
                            &self.scratch.dummy,
                            qkv_tr,
                            qkv_svh,
                            &self.scratch.exl3_x_rot,
                            &self.scratch.exl3_part_a,
                            &self.scratch.gdn_qkv,
                            *qkv_rows,
                            *qkv_cols,
                            *qkv_kb,
                            *qkv_cb,
                            z_tr,
                            z_svh,
                            &self.scratch.exl3_x_rot_b,
                            &self.scratch.exl3_part_b,
                            &self.scratch.gdn_z,
                            *z_rows,
                            *z_cols,
                            *z_kb,
                            *z_cb,
                            t_count,
                            concurrent,
                        );
                        if !ab_non_exl3 {
                            if concurrent {
                                enc.memory_barrier_buffers();
                            }
                            if !try_encode_exl3_linear_pair(
                                enc,
                                &self.kernels,
                                self.scratch.exl3_refs(),
                                &self.scratch.dummy,
                                &self.scratch.x_norm,
                                &gdn.in_proj_a,
                                &self.scratch.gdn_a,
                                &gdn.in_proj_b,
                                &self.scratch.gdn_b,
                                t_count,
                                concurrent,
                            ) {
                                encode_linear_prehad_opts(
                                    enc,
                                    &self.kernels,
                                    &self.scratch.dummy,
                                    self.scratch.exl3_refs(),
                                    &gdn.in_proj_a,
                                    &self.scratch.x_norm,
                                    x_norm_had,
                                    0,
                                    &self.scratch.gdn_a,
                                    &self.scratch.dummy,
                                    t_count,
                                    0,
                                    true,
                                    concurrent,
                                );
                                if concurrent {
                                    enc.memory_barrier_buffers();
                                }
                                encode_linear_prehad_opts(
                                    enc,
                                    &self.kernels,
                                    &self.scratch.dummy,
                                    self.scratch.exl3_refs(),
                                    &gdn.in_proj_b,
                                    &self.scratch.x_norm,
                                    x_norm_had,
                                    0,
                                    &self.scratch.gdn_b,
                                    &self.scratch.dummy,
                                    t_count,
                                    0,
                                    true,
                                    concurrent,
                                );
                            }
                        }
                        if concurrent {
                            enc.memory_barrier_buffers();
                        }
                    } else {
                        let gdn_fan_non_exl3 = !matches!(gdn.in_proj_qkv, MetalLinear::Exl3 { .. })
                            && !matches!(gdn.in_proj_z, MetalLinear::Exl3 { .. })
                            && !matches!(gdn.in_proj_a, MetalLinear::Exl3 { .. })
                            && !matches!(gdn.in_proj_b, MetalLinear::Exl3 { .. });
                        let allow_gdn_sk = !concurrent || !gdn_fan_non_exl3;
                        encode_linear_prehad_opts(
                            enc,
                            &self.kernels,
                            &self.scratch.dummy,
                            self.scratch.exl3_refs(),
                            &gdn.in_proj_qkv,
                            &self.scratch.x_norm,
                            x_norm_had,
                            0,
                            &self.scratch.gdn_qkv,
                            &self.scratch.dummy,
                            t_count,
                            0,
                            allow_gdn_sk,
                            concurrent,
                        );
                        if concurrent && !gdn_fan_non_exl3 {
                            enc.memory_barrier_buffers();
                        }
                        encode_linear_prehad_opts(
                            enc,
                            &self.kernels,
                            &self.scratch.dummy,
                            self.scratch.exl3_refs(),
                            &gdn.in_proj_z,
                            &self.scratch.x_norm,
                            x_norm_had,
                            0,
                            &self.scratch.gdn_z,
                            &self.scratch.dummy,
                            t_count,
                            0,
                            allow_gdn_sk,
                            concurrent,
                        );
                        if concurrent && !gdn_fan_non_exl3 {
                            enc.memory_barrier_buffers();
                        }
                        encode_linear_prehad_opts(
                            enc,
                            &self.kernels,
                            &self.scratch.dummy,
                            self.scratch.exl3_refs(),
                            &gdn.in_proj_a,
                            &self.scratch.x_norm,
                            x_norm_had,
                            0,
                            &self.scratch.gdn_a,
                            &self.scratch.dummy,
                            t_count,
                            0,
                            allow_gdn_sk,
                            concurrent,
                        );
                        if concurrent && !gdn_fan_non_exl3 {
                            enc.memory_barrier_buffers();
                        }
                        encode_linear_prehad_opts(
                            enc,
                            &self.kernels,
                            &self.scratch.dummy,
                            self.scratch.exl3_refs(),
                            &gdn.in_proj_b,
                            &self.scratch.x_norm,
                            x_norm_had,
                            0,
                            &self.scratch.gdn_b,
                            &self.scratch.dummy,
                            t_count,
                            0,
                            allow_gdn_sk,
                            concurrent,
                        );
                        if concurrent {
                            enc.memory_barrier_buffers();
                        }
                    }

                    let run_gdn_state = |enc: &mut MetalComputeEncoder<'_>,
                                         gdn_slot: usize,
                                         step_t: usize,
                                         row_idx: usize| {
                        let gdn_st = &self.gdn_pool.slots[gdn_slot].layers[gdn.gdn_layer_idx];
                        let qkv_off = row_idx * (gdn.conv_channels as usize) * 2;
                        let ab_off = row_idx * (gdn.v_heads as usize) * 2;
                        let db_off = row_idx * (gdn.v_heads as usize) * 4;
                        let y_off = row_idx * (gdn.v_heads as usize) * (gdn.head_dim as usize) * 2;
                        if let GdnCommitMode::DelayedVerify { ring_head } = gdn_mode
                            && step_t <= METAL_REPLAY_SSM_CAP
                            && gdn.head_dim <= 128
                        {
                            let v_p = MslQwen4GdnRingVerifyParams {
                                t_count: step_t as u32,
                                qk_heads: gdn.qk_heads,
                                v_heads: gdn.v_heads,
                                head_dim: gdn.head_dim,
                                d_tot: gdn.conv_channels,
                                ring_head,
                                ring_cap: METAL_REPLAY_SSM_CAP as u32,
                                tiled_heads: u32::from(self.config.gdn_tiled_heads),
                            };
                            enc.set_pipeline(&gdn_k.conv_verify_bf16);
                            enc.set_buffer(0, &self.scratch.gdn_qkv, qkv_off);
                            enc.set_buffer(1, &gdn.conv1d_w, 0);
                            enc.set_buffer(2, &gdn_st.conv_state, 0);
                            enc.set_buffer(3, &gdn_st.ring_qkv_raw, 0);
                            enc.set_bytes(4, &v_p);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_1d((gdn.conv_channels as usize).div_ceil(256)),
                                tg_1d(256),
                            );
                            if concurrent {
                                enc.memory_barrier_buffers();
                            }

                            enc.set_pipeline(&gdn_k.tree_wy_verify_fp32);
                            enc.set_buffer(0, &self.scratch.gdn_qkv, qkv_off);
                            enc.set_buffer(1, &self.scratch.gdn_a, ab_off);
                            enc.set_buffer(2, &self.scratch.gdn_b, ab_off);
                            enc.set_buffer(3, &gdn.dt_bias, 0);
                            enc.set_buffer(4, &gdn.a_log, 0);
                            enc.set_buffer(5, &gdn_st.s_state, 0);
                            enc.set_buffer(6, &self.scratch.gdn_y, y_off);
                            enc.set_buffer(7, &gdn_st.ring_qkv, 0);
                            enc.set_buffer(8, &gdn_st.ring_decay, 0);
                            enc.set_buffer(9, &gdn_st.ring_beta, 0);
                            enc.set_bytes(10, &v_p);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d(
                                    gdn.v_heads as usize,
                                    (gdn.head_dim as usize).div_ceil(4),
                                ),
                                MtlSize::new(32, 4, 1),
                            );
                        } else if gdn.head_dim <= 256 {
                            let fe_p = MslQwen4GdnFrontendParams {
                                t_count: step_t as u32,
                                qk_heads: gdn.qk_heads,
                                v_heads: gdn.v_heads,
                                head_dim: gdn.head_dim,
                                write_in_place: 1,
                                _pad0: 0,
                            };
                            enc.set_pipeline(&gdn_k.fused_frontend_bf16);
                            enc.set_buffer(0, &self.scratch.gdn_qkv, qkv_off);
                            enc.set_buffer(1, &gdn.conv1d_w, 0);
                            enc.set_buffer(2, &gdn_st.conv_state, 0);
                            enc.set_buffer(3, &self.scratch.gdn_a, ab_off);
                            enc.set_buffer(4, &self.scratch.gdn_b, ab_off);
                            enc.set_buffer(5, &gdn.dt_bias, 0);
                            enc.set_buffer(6, &gdn.a_log, 0);
                            enc.set_buffer(7, &self.scratch.gdn_decay, db_off);
                            enc.set_buffer(8, &self.scratch.gdn_beta, db_off);
                            enc.set_bytes(9, &fe_p);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_1d((2 * gdn.qk_heads + gdn.v_heads) as usize),
                                tg_1d(256),
                            );
                            if concurrent {
                                enc.memory_barrier_buffers();
                            }

                            let rec_p = MslQwen4GdnRecParams {
                                t_count: step_t as u32,
                                qk_heads: gdn.qk_heads,
                                v_heads: gdn.v_heads,
                                head_dim: gdn.head_dim,
                                write_in_place: 1,
                                tiled_heads: u32::from(self.config.gdn_tiled_heads),
                            };
                            if gdn.head_dim <= 128 && gdn.head_dim.is_multiple_of(4) {
                                enc.set_pipeline(&gdn_k.recurrent_fp32_prenorm_vec4);
                                enc.set_buffer(0, &self.scratch.gdn_qkv, qkv_off);
                                enc.set_buffer(1, &self.scratch.gdn_decay, db_off);
                                enc.set_buffer(2, &self.scratch.gdn_beta, db_off);
                                enc.set_buffer(3, &gdn_st.s_state, 0);
                                enc.set_buffer(4, &self.scratch.gdn_y, y_off);
                                enc.set_bytes(5, &rec_p);
                                enc.dispatch_threadgroups(
                                    MtlSize::grid_2d(
                                        gdn.v_heads as usize,
                                        (gdn.head_dim as usize).div_ceil(4),
                                    ),
                                    MtlSize::new(32, 4, 1),
                                );
                            } else {
                                enc.set_pipeline(&gdn_k.recurrent_fp32_prenorm);
                                enc.set_buffer(0, &self.scratch.gdn_qkv, qkv_off);
                                enc.set_buffer(1, &self.scratch.gdn_decay, db_off);
                                enc.set_buffer(2, &self.scratch.gdn_beta, db_off);
                                enc.set_buffer(3, &gdn_st.s_state, 0);
                                enc.set_buffer(4, &self.scratch.gdn_y, y_off);
                                enc.set_bytes(5, &rec_p);
                                enc.dispatch_threadgroups(
                                    MtlSize::grid_2d(gdn.v_heads as usize, gdn.head_dim as usize),
                                    tg_1d(32),
                                );
                            }
                        } else {
                            let conv_p = MslQwen4GdnConvParams {
                                t_count: step_t as u32,
                                d_tot: gdn.conv_channels,
                                write_in_place: 1,
                                _pad0: 0,
                            };
                            enc.set_pipeline(&gdn_k.conv4_silu);
                            enc.set_buffer(0, &self.scratch.gdn_qkv, qkv_off);
                            enc.set_buffer(1, &gdn.conv1d_w, 0);
                            enc.set_buffer(2, &gdn_st.conv_state, 0);
                            enc.set_bytes(3, &conv_p);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_1d((gdn.conv_channels as usize).div_ceil(256)),
                                tg_1d(256),
                            );
                            if concurrent {
                                enc.memory_barrier_buffers();
                            }

                            let rec_p = MslQwen4GdnRecParams {
                                t_count: step_t as u32,
                                qk_heads: gdn.qk_heads,
                                v_heads: gdn.v_heads,
                                head_dim: gdn.head_dim,
                                write_in_place: 1,
                                tiled_heads: u32::from(self.config.gdn_tiled_heads),
                            };
                            enc.set_pipeline(&gdn_k.recurrent_fp32);
                            enc.set_buffer(0, &self.scratch.gdn_qkv, qkv_off);
                            enc.set_buffer(1, &self.scratch.gdn_a, ab_off);
                            enc.set_buffer(2, &self.scratch.gdn_b, ab_off);
                            enc.set_buffer(3, &gdn.dt_bias, 0);
                            enc.set_buffer(4, &gdn.a_log, 0);
                            enc.set_buffer(5, &gdn_st.s_state, 0);
                            enc.set_buffer(6, &self.scratch.gdn_y, y_off);
                            enc.set_bytes(7, &rec_p);
                            enc.dispatch_threadgroups(
                                MtlSize::grid_2d(gdn.v_heads as usize, gdn.head_dim as usize),
                                tg_1d(32),
                            );
                        }
                    };
                    if let Some(slots) = batch_slots {
                        for (bi, &s_u32) in slots.iter().enumerate() {
                            run_gdn_state(enc, s_u32 as usize, 1, bi);
                        }
                    } else {
                        run_gdn_state(enc, slot, t_count, 0);
                    }
                    if concurrent {
                        enc.memory_barrier_buffers();
                    }

                    let norm_p = MslQwen4GdnOutNormParams {
                        t_count: t_count as u32,
                        v_heads: gdn.v_heads,
                        head_dim: gdn.head_dim,
                        eps,
                    };
                    enc.set_pipeline(&gdn_k.out_norm_silu);
                    enc.set_buffer(0, &self.scratch.gdn_y, 0);
                    enc.set_buffer(1, &self.scratch.gdn_z, 0);
                    enc.set_buffer(2, &gdn.norm_w, 0);
                    enc.set_buffer(3, &self.scratch.gdn_y, 0);
                    enc.set_bytes(4, &norm_p);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_1d(t_count * (gdn.v_heads as usize)),
                        tg_1d(256),
                    );
                    if concurrent {
                        enc.memory_barrier_buffers();
                    }

                    let out_had = (t_count == 1 && linear_uses_hadamard(&gdn.out_proj)).then(|| {
                        let cols = gdn.out_proj.cols() as usize;
                        encode_hadamard16_bf16(
                            enc,
                            &self.kernels,
                            &self.scratch.gdn_y,
                            &self.scratch.x_had,
                            cols,
                        );
                        if concurrent {
                            enc.memory_barrier_buffers();
                        }
                        &self.scratch.x_had
                    });
                    encode_linear_prehad_res_opts(
                        enc,
                        &self.kernels,
                        &self.scratch.dummy,
                        self.scratch.exl3_refs(),
                        &gdn.out_proj,
                        &self.scratch.gdn_y,
                        out_had,
                        0,
                        attn_out_buf,
                        &self.scratch.dummy,
                        attn_res_buf,
                        t_count,
                        attn_ep,
                        true,
                        concurrent,
                    );
                }
            }
            if concurrent {
                enc.memory_barrier_buffers();
            }

            let ffn_pair_suhs =
                layer_uses_interleaved_ffn_prep(lw, &self.kernels, hidden, t_count);
            if fuse_attn_res {
                if let Some((gate_suh, up_suh)) = ffn_pair_suhs {
                    let norm_p = MslNormParams {
                        t_count: t_count as u32,
                        h_dim: hidden as u32,
                        has_weight: 1,
                        has_next: 0,
                        has_next_weight: 0,
                        eps,
                        add_one,
                        layer_scalar: 1.0,
                    };
                    enc.set_pipeline(&self.kernels.exl3().rmsnorm_exl3_prep_wht128_pair_xsum_h16);
                    enc.set_buffer(0, &self.scratch.x_res, 0);
                    enc.set_buffer(1, &lw.ffn_norm, 0);
                    enc.set_buffer(2, gate_suh, 0);
                    enc.set_buffer(3, up_suh, 0);
                    enc.set_buffer(4, &self.scratch.exl3_x_rot, 0);
                    enc.set_buffer(5, &self.scratch.exl3_x_rot_b, 0);
                    enc.set_buffer(6, &self.scratch.x_norm, 0);
                    enc.set_bytes(7, &norm_p);
                    enc.set_buffer(8, &self.scratch.exl3_pair_sum, 0);
                    enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
                } else {
                    let norm_p = MslNormParams {
                        t_count: t_count as u32,
                        h_dim: hidden as u32,
                        has_weight: 1,
                        has_next: 0,
                        has_next_weight: 0,
                        eps,
                        add_one,
                        layer_scalar: 1.0,
                    };
                    enc.set_pipeline(&self.kernels.rmsnorm_bf16);
                    enc.set_buffer(0, &self.scratch.x_res, 0);
                    enc.set_buffer(1, &lw.ffn_norm, 0);
                    enc.set_buffer(2, &self.scratch.x_norm, 0);
                    enc.set_bytes(3, &norm_p);
                    enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
                }
            } else if let Some(post_attn_w) = &lw.post_attn_norm {
                let pnorm = MslNormParams {
                    t_count: t_count as u32,
                    h_dim: hidden as u32,
                    has_weight: 1,
                    has_next: 1,
                    has_next_weight: 1,
                    eps,
                    add_one,
                    layer_scalar: 1.0,
                };
                enc.set_pipeline(&self.kernels.post_norm_residual_pre_norm_bf16);
                enc.set_buffer(0, &self.scratch.x_res, 0);
                enc.set_buffer(1, &self.scratch.branch_out, 0);
                enc.set_buffer(2, post_attn_w, 0);
                enc.set_buffer(3, &lw.ffn_norm, 0);
                enc.set_buffer(4, &self.scratch.x_norm, 0);
                enc.set_bytes(5, &pnorm);
                enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
            } else {
                let rnorm = MslNormParams {
                    t_count: t_count as u32,
                    h_dim: hidden as u32,
                    has_weight: 0,
                    has_next: 1,
                    has_next_weight: 1,
                    eps,
                    add_one,
                    layer_scalar: 1.0,
                };
                enc.set_pipeline(&self.kernels.residual_add_rmsnorm_bf16);
                enc.set_buffer(0, &self.scratch.x_res, 0);
                enc.set_buffer(1, &self.scratch.branch_out, 0);
                enc.set_buffer(2, &lw.ffn_norm, 0);
                enc.set_buffer(3, &self.scratch.x_norm, 0);
                enc.set_bytes(4, &rnorm);
                enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
            }
            if concurrent {
                enc.memory_barrier_buffers();
            }

            let fuse_ffn_res = layer_can_fuse_ffn_residual(lw, hidden);
            let ffn_prepped = fuse_attn_res && ffn_pair_suhs.is_some();
            let ffn_delta_buf = match &lw.ffn {
                MetalFfnWeights::Dense { gate_up, down } => {
                    encode_dense_ffn_opts(
                        enc,
                        &self.kernels,
                        &self.scratch,
                        gate_up,
                        down,
                        &self.scratch.branch_out,
                        fuse_ffn_res.then_some(&self.scratch.x_res),
                        hidden,
                        t_count,
                        gated_epilogue,
                        concurrent,
                        ffn_prepped,
                    );
                    &self.scratch.branch_out
                }
                MetalFfnWeights::Moe(moe) => {
                    encode_moe_ffn(
                        enc,
                        &self.kernels,
                        moe,
                        &self.scratch.x_norm,
                        &self.scratch,
                        hidden,
                        t_count,
                        act_kind,
                        concurrent,
                    );
                    &self.scratch.branch_out
                }
                MetalFfnWeights::ParallelDenseAndMoe {
                    gate_up,
                    down,
                    post_ffn_norm_1,
                    pre_ffn_norm_2,
                    moe,
                    post_ffn_norm_2,
                } => {
                    encode_dense_ffn(
                        enc,
                        &self.kernels,
                        &self.scratch,
                        gate_up,
                        down,
                        &self.scratch.branch_out,
                        hidden,
                        t_count,
                        gated_epilogue,
                        concurrent,
                    );
                    if concurrent {
                        enc.memory_barrier_buffers();
                    }
                    let norm1_p = MslNormParams {
                        t_count: t_count as u32,
                        h_dim: hidden as u32,
                        has_weight: 1,
                        has_next: 0,
                        has_next_weight: 0,
                        eps,
                        add_one,
                        layer_scalar: 1.0,
                    };
                    enc.set_pipeline(&self.kernels.rmsnorm_bf16);
                    enc.set_buffer(0, &self.scratch.branch_out, 0);
                    enc.set_buffer(1, post_ffn_norm_1, 0);
                    enc.set_buffer(2, &self.scratch.parallel_h, 0);
                    enc.set_bytes(3, &norm1_p);
                    enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));

                    enc.set_pipeline(&self.kernels.rmsnorm_bf16);
                    enc.set_buffer(0, &self.scratch.x_res, 0);
                    enc.set_buffer(1, pre_ffn_norm_2, 0);
                    enc.set_buffer(2, &self.scratch.x_norm, 0);
                    enc.set_bytes(3, &norm1_p);
                    enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));

                    let router_x = if let Some(rnw) = &moe.router_norm_w {
                        enc.set_pipeline(&self.kernels.rmsnorm_bf16);
                        enc.set_buffer(0, &self.scratch.x_res, 0);
                        enc.set_buffer(1, rnw, 0);
                        enc.set_buffer(2, &self.scratch.router_in, 0);
                        enc.set_bytes(3, &norm1_p);
                        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
                        &self.scratch.router_in
                    } else {
                        &self.scratch.x_res
                    };
                    if concurrent {
                        enc.memory_barrier_buffers();
                    }

                    encode_moe_ffn(
                        enc,
                        &self.kernels,
                        moe,
                        router_x,
                        &self.scratch,
                        hidden,
                        t_count,
                        act_kind,
                        concurrent,
                    );
                    if concurrent {
                        enc.memory_barrier_buffers();
                    }

                    let post2_p = MslNormParams {
                        t_count: t_count as u32,
                        h_dim: hidden as u32,
                        has_weight: 1,
                        has_next: 0,
                        has_next_weight: 0,
                        eps,
                        add_one,
                        layer_scalar: 1.0,
                    };
                    enc.set_pipeline(&self.kernels.post_norm_residual_pre_norm_bf16);
                    enc.set_buffer(0, &self.scratch.parallel_h, 0);
                    enc.set_buffer(1, &self.scratch.branch_out, 0);
                    enc.set_buffer(2, post_ffn_norm_2, 0);
                    enc.set_buffer(3, &self.scratch.dummy, 0);
                    enc.set_buffer(4, &self.scratch.dummy, 0);
                    enc.set_bytes(5, &post2_p);
                    enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
                    &self.scratch.parallel_h
                }
            };
            if concurrent {
                enc.memory_barrier_buffers();
            }

            let next_w = if l + 1 < num_layers {
                &self.weights.layers[l + 1].attn_norm
            } else {
                &self.weights.final_norm
            };
            next_prepped = if fuse_ffn_res {
                if l + 1 < layer_end && l + 1 < num_layers {
                    self.encode_rmsnorm_for_layer_input(
                        enc,
                        next_w,
                        l + 1,
                        t_count,
                        eps,
                        add_one,
                    )
                } else if l + 1 < num_layers {
                    let norm_p = MslNormParams {
                        t_count: t_count as u32,
                        h_dim: hidden as u32,
                        has_weight: 1,
                        has_next: 0,
                        has_next_weight: 0,
                        eps,
                        add_one,
                        layer_scalar: 1.0,
                    };
                    enc.set_pipeline(&self.kernels.rmsnorm_bf16);
                    enc.set_buffer(0, &self.scratch.x_res, 0);
                    enc.set_buffer(1, next_w, 0);
                    enc.set_buffer(2, &self.scratch.x_norm, 0);
                    enc.set_bytes(3, &norm_p);
                    enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
                    PreppedLayerInput::None
                } else {
                    self.encode_rmsnorm_for_final_head(enc, t_count, eps, add_one);
                    PreppedLayerInput::None
                }
            } else if let Some(post_ffn_w) = &lw.post_ffn_norm {
                let pnorm = MslNormParams {
                    t_count: t_count as u32,
                    h_dim: hidden as u32,
                    has_weight: 1,
                    has_next: 1,
                    has_next_weight: 1,
                    eps,
                    add_one,
                    layer_scalar: lw.layer_scalar,
                };
                enc.set_pipeline(&self.kernels.post_norm_residual_pre_norm_bf16);
                enc.set_buffer(0, &self.scratch.x_res, 0);
                enc.set_buffer(1, ffn_delta_buf, 0);
                enc.set_buffer(2, post_ffn_w, 0);
                enc.set_buffer(3, next_w, 0);
                enc.set_buffer(4, &self.scratch.x_norm, 0);
                enc.set_bytes(5, &pnorm);
                enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
                PreppedLayerInput::None
            } else {
                let rnorm = MslNormParams {
                    t_count: t_count as u32,
                    h_dim: hidden as u32,
                    has_weight: 0,
                    has_next: 1,
                    has_next_weight: 1,
                    eps,
                    add_one,
                    layer_scalar: lw.layer_scalar,
                };
                enc.set_pipeline(&self.kernels.residual_add_rmsnorm_bf16);
                enc.set_buffer(0, &self.scratch.x_res, 0);
                enc.set_buffer(1, ffn_delta_buf, 0);
                enc.set_buffer(2, next_w, 0);
                enc.set_buffer(3, &self.scratch.x_norm, 0);
                enc.set_bytes(4, &rnorm);
                enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
                PreppedLayerInput::None
            };
            if concurrent {
                enc.memory_barrier_buffers();
            }
        }
    }

    fn encode_rmsnorm_for_layer_input(
        &self,
        enc: &mut MetalComputeEncoder<'_>,
        norm_w: &MetalBuffer,
        layer_idx: usize,
        t_count: usize,
        eps: f32,
        add_one: f32,
    ) -> PreppedLayerInput {
        let hidden = self.config.hidden_size as usize;
        if hidden.is_multiple_of(128)
            && let Some(lw) = self.weights.layers.get(layer_idx)
        {
            match &lw.mixer {
                MetalTokenMixerWeights::Gdn(gdn) => {
                    if let (
                        MetalLinear::Exl3 {
                            suh: qkv_suh,
                            cols: qkv_cols,
                            ..
                        },
                        MetalLinear::Exl3 {
                            suh: z_suh,
                            cols: z_cols,
                            ..
                        },
                    ) = (&gdn.in_proj_qkv, &gdn.in_proj_z)
                        && *qkv_cols as usize == hidden
                        && *z_cols as usize == hidden
                    {
                        let norm_p = MslNormParams {
                            t_count: t_count as u32,
                            h_dim: hidden as u32,
                            has_weight: 1,
                            has_next: 1,
                            has_next_weight: 0,
                            eps,
                            add_one,
                            layer_scalar: 1.0,
                        };
                        enc.set_pipeline(&self.kernels.exl3().rmsnorm_exl3_prep_wht128_pair_h16);
                        enc.set_buffer(0, &self.scratch.x_res, 0);
                        enc.set_buffer(1, norm_w, 0);
                        enc.set_buffer(2, qkv_suh, 0);
                        enc.set_buffer(3, z_suh, 0);
                        enc.set_buffer(4, &self.scratch.exl3_x_rot, 0);
                        enc.set_buffer(5, &self.scratch.exl3_x_rot_b, 0);
                        enc.set_buffer(6, &self.scratch.x_norm, 0);
                        enc.set_bytes(7, &norm_p);
                        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
                        return PreppedLayerInput::AttnPair;
                    }
                }
                MetalTokenMixerWeights::Attention {
                    q_proj,
                    q_gate_proj,
                    ..
                } => {
                    let is_kv_shared = self.config.is_kv_shared_layer(layer_idx);
                    if let Some(qg_proj) = q_gate_proj
                        && let (
                            MetalLinear::Exl3 {
                                suh: q_suh,
                                cols: q_cols,
                                ..
                            },
                            MetalLinear::Exl3 {
                                suh: qg_suh,
                                cols: qg_cols,
                                ..
                            },
                        ) = (q_proj, qg_proj)
                        && *q_cols as usize == hidden
                        && *qg_cols as usize == hidden
                    {
                        let norm_p = MslNormParams {
                            t_count: t_count as u32,
                            h_dim: hidden as u32,
                            has_weight: 1,
                            has_next: u32::from(!is_kv_shared),
                            has_next_weight: 0,
                            eps,
                            add_one,
                            layer_scalar: 1.0,
                        };
                        enc.set_pipeline(&self.kernels.exl3().rmsnorm_exl3_prep_wht128_pair_h16);
                        enc.set_buffer(0, &self.scratch.x_res, 0);
                        enc.set_buffer(1, norm_w, 0);
                        enc.set_buffer(2, q_suh, 0);
                        enc.set_buffer(3, qg_suh, 0);
                        enc.set_buffer(4, &self.scratch.exl3_x_rot, 0);
                        enc.set_buffer(5, &self.scratch.exl3_x_rot_b, 0);
                        enc.set_buffer(6, &self.scratch.x_norm, 0);
                        enc.set_bytes(7, &norm_p);
                        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
                        return PreppedLayerInput::AttnPair;
                    } else if is_kv_shared
                        && q_gate_proj.is_none()
                        && let MetalLinear::Exl3 {
                            suh: q_suh,
                            cols: q_cols,
                            ..
                        } = q_proj
                        && *q_cols as usize == hidden
                    {
                        let norm_p = MslNormParams {
                            t_count: t_count as u32,
                            h_dim: hidden as u32,
                            has_weight: 1,
                            has_next: 0,
                            has_next_weight: 0,
                            eps,
                            add_one,
                            layer_scalar: 1.0,
                        };
                        enc.set_pipeline(&self.kernels.exl3().rmsnorm_exl3_prep_wht128_h16);
                        enc.set_buffer(0, &self.scratch.x_res, 0);
                        enc.set_buffer(1, norm_w, 0);
                        enc.set_buffer(2, q_suh, 0);
                        enc.set_buffer(3, &self.scratch.exl3_x_rot, 0);
                        enc.set_buffer(4, &self.scratch.x_norm, 0);
                        enc.set_bytes(5, &norm_p);
                        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
                        return PreppedLayerInput::AttnSingle;
                    }
                }
                MetalTokenMixerWeights::Mla(_) => {}
            }
        }
        let norm_p = MslNormParams {
            t_count: t_count as u32,
            h_dim: hidden as u32,
            has_weight: 1,
            has_next: 0,
            has_next_weight: 0,
            eps,
            add_one,
            layer_scalar: 1.0,
        };
        enc.set_pipeline(&self.kernels.rmsnorm_bf16);
        enc.set_buffer(0, &self.scratch.x_res, 0);
        enc.set_buffer(1, norm_w, 0);
        enc.set_buffer(2, &self.scratch.x_norm, 0);
        enc.set_bytes(3, &norm_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
        PreppedLayerInput::None
    }

    fn encode_rmsnorm_for_final_head(
        &self,
        enc: &mut MetalComputeEncoder<'_>,
        t_count: usize,
        eps: f32,
        add_one: f32,
    ) {
        let hidden = self.config.hidden_size as usize;
        if hidden.is_multiple_of(128)
            && let MetalLinear::Exl3 { suh, cols, .. } = &self.weights.lm_head
            && *cols as usize == hidden
        {
            let norm_p = MslNormParams {
                t_count: t_count as u32,
                h_dim: hidden as u32,
                has_weight: 1,
                has_next: 1,
                has_next_weight: 0,
                eps,
                add_one,
                layer_scalar: 1.0,
            };
            enc.set_pipeline(&self.kernels.exl3().rmsnorm_exl3_prep_wht128_h16);
            enc.set_buffer(0, &self.scratch.x_res, 0);
            enc.set_buffer(1, &self.weights.final_norm, 0);
            enc.set_buffer(2, suh, 0);
            enc.set_buffer(3, &self.scratch.exl3_x_rot, 0);
            enc.set_buffer(4, &self.scratch.x_norm, 0);
            enc.set_bytes(5, &norm_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
        } else {
            let norm_p = MslNormParams {
                t_count: t_count as u32,
                h_dim: hidden as u32,
                has_weight: 1,
                has_next: 0,
                has_next_weight: 0,
                eps,
                add_one,
                layer_scalar: 1.0,
            };
            enc.set_pipeline(&self.kernels.rmsnorm_bf16);
            enc.set_buffer(0, &self.scratch.x_res, 0);
            enc.set_buffer(1, &self.weights.final_norm, 0);
            enc.set_buffer(2, &self.scratch.x_norm, 0);
            enc.set_bytes(3, &norm_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
        }
    }

    fn final_norm_preps_lm_head_rot(&self) -> bool {
        let hidden = self.config.hidden_size as usize;
        self.weights.layers.last().is_some_and(|lw| {
            layer_can_fuse_ffn_residual(lw, hidden)
                && matches!(
                    self.weights.lm_head,
                    MetalLinear::Exl3 { cols, .. } if cols as usize == hidden
                )
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_lm_head_logits(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    dummy: &MetalBuffer,
    exl3_x_rot: &MetalBuffer,
    lm_head: &MetalLinear,
    h_buf: &MetalBuffer,
    h_off: usize,
    out_logits: &MetalBuffer,
    t_count: usize,
    vocab: usize,
    hidden: usize,
    softcap: f32,
) {
    encode_lm_head_logits_with_prepped(
        enc,
        kernels,
        dummy,
        exl3_x_rot,
        false,
        lm_head,
        h_buf,
        h_off,
        out_logits,
        t_count,
        vocab,
        hidden,
        softcap,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_lm_head_logits_with_prepped(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    dummy: &MetalBuffer,
    exl3_x_rot: &MetalBuffer,
    prepped_x_rot: bool,
    lm_head: &MetalLinear,
    h_buf: &MetalBuffer,
    h_off: usize,
    out_logits: &MetalBuffer,
    t_count: usize,
    vocab: usize,
    hidden: usize,
    softcap: f32,
) {
    let grid = MtlSize::grid_2d(vocab.div_ceil(8), t_count);
    match lm_head {
        MetalLinear::Bf16 { w, .. } => {
            let params = MslLmHeadParams {
                t_count: t_count as u32,
                vocab: vocab as u32,
                h_dim: hidden as u32,
                n_parts: 0,
                k_top: 0,
                use_hadamard: 0,
                softcap,
                tensor_scale: 1.0,
            };
            enc.set_pipeline(&kernels.lm_head_logits_bf16);
            enc.set_buffer(0, h_buf, h_off);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, out_logits, 0);
            enc.set_bytes(3, &params);
            enc.dispatch_threadgroups(grid, tg_1d(256));
        }
        MetalLinear::Fp8 { w, scales, .. } => {
            let params = MslLmHeadParams {
                t_count: t_count as u32,
                vocab: vocab as u32,
                h_dim: hidden as u32,
                n_parts: 0,
                k_top: 0,
                use_hadamard: 0,
                softcap,
                tensor_scale: 1.0,
            };
            enc.set_pipeline(&kernels.lm_head_logits_fp8);
            enc.set_buffer(0, h_buf, h_off);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, scales, 0);
            enc.set_buffer(3, out_logits, 0);
            enc.set_bytes(4, &params);
            enc.dispatch_threadgroups(grid, tg_1d(256));
        }
        MetalLinear::Nvfp4 {
            packed,
            scales,
            scale2_host,
            use_hadamard,
            ..
        } => {
            let params = MslLmHeadParams {
                t_count: t_count as u32,
                vocab: vocab as u32,
                h_dim: hidden as u32,
                n_parts: 0,
                k_top: 0,
                use_hadamard: *use_hadamard,
                softcap,
                tensor_scale: *scale2_host,
            };
            enc.set_pipeline(&kernels.lm_head_logits_nvfp4);
            enc.set_buffer(0, h_buf, h_off);
            enc.set_buffer(1, packed, 0);
            enc.set_buffer(2, scales, 0);
            enc.set_buffer(3, out_logits, 0);
            enc.set_bytes(4, &params);
            enc.dispatch_threadgroups(grid, tg_1d(256));
        }
        MetalLinear::Exl3 {
            trellis,
            suh,
            svh,
            rows,
            cols,
            k_bits,
            cb_id,
        } => {
            let prep_params = MslExl3LinearParams {
                t_count: t_count as u32,
                rows: *rows,
                cols: *cols,
                k_bits: *k_bits,
                cb_id: *cb_id,
                epilogue: 1,
                k_splits: 1,
                _pad0: 0,
            };
            if !prepped_x_rot {
                enc.set_pipeline(&kernels.exl3().exl3_prep_wht128_h16);
                enc.set_buffer(0, h_buf, h_off);
                enc.set_buffer(1, suh, 0);
                enc.set_buffer(2, exl3_x_rot, 0);
                enc.set_bytes(3, &prep_params);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(((*cols / 128) as usize).div_ceil(4), t_count),
                    tg_1d(128),
                );
            }

            if t_count == 1 && rows.is_multiple_of(128) {
                enc.set_pipeline(kernels.exl3_v12_coal_h16_pipeline(*k_bits, *cb_id));
                enc.set_buffer(0, exl3_x_rot, 0);
                enc.set_buffer(1, trellis, 0);
                enc.set_buffer(2, svh, 0);
                enc.set_buffer(3, dummy, 0);
                enc.set_buffer(4, out_logits, 0);
                enc.set_buffer(5, dummy, 0);
                enc.set_bytes(6, &prep_params);
                enc.dispatch_threadgroups(
                    MtlSize::grid_1d((*rows / 128) as usize),
                    tg_1d(128),
                );
            } else if (2..=8).contains(&t_count)
                && rows.is_multiple_of(128)
                && cols.is_multiple_of(16)
            {
                let n_pairs = ((*rows / 16) as usize).div_ceil(2);
                let mt_params = MslExl3LinearParams {
                    t_count: t_count as u32,
                    rows: *rows,
                    cols: *cols,
                    k_bits: *k_bits,
                    cb_id: *cb_id,
                    epilogue: 0,
                    k_splits: 1,
                    _pad0: 0,
                };
                enc.set_pipeline(kernels.exl3_v12_gemm_h16_pipeline(t_count, *k_bits, *cb_id));
                enc.set_buffer(0, exl3_x_rot, 0);
                enc.set_buffer(1, trellis, 0);
                enc.set_buffer(2, out_logits, 0);
                enc.set_bytes(3, &mt_params);
                enc.dispatch_threadgroups(MtlSize::grid_3d(n_pairs, 1, 1), tg_1d(128));
                enc.set_pipeline(&kernels.exl3().exl3_finish_wht128_svh);
                enc.set_buffer(0, out_logits, 0);
                enc.set_buffer(1, svh, 0);
                enc.set_buffer(2, dummy, 0);
                enc.set_buffer(3, out_logits, 0);
                enc.set_bytes(4, &prep_params);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d((*rows / 128) as usize, t_count),
                    tg_1d(32),
                );
            } else if kernels.supports_simdgroup_matrix
                && rows.is_multiple_of(16)
                && cols.is_multiple_of(16)
            {
                let n_tiles = (*rows / 16) as usize;
                let mut t0 = 0usize;
                while t0 < t_count {
                    let tc = (t_count - t0).min(16);
                    let mma_params = MslExl3LinearParams {
                        t_count: tc as u32,
                        rows: *rows,
                        cols: *cols,
                        k_bits: *k_bits,
                        cb_id: *cb_id,
                        epilogue: 0,
                        k_splits: 1,
                        _pad0: 0,
                    };
                    enc.set_pipeline(&kernels.exl3().exl3_mma_few_coal_h16);
                    enc.set_buffer(0, exl3_x_rot, t0 * (*cols as usize) * 2);
                    enc.set_buffer(1, trellis, 0);
                    enc.set_buffer(2, out_logits, t0 * (*rows as usize) * 4);
                    enc.set_bytes(3, &mma_params);
                    enc.dispatch_threadgroups(MtlSize::grid_3d(n_tiles, 1, 1), tg_1d(128));
                    t0 += tc;
                }
                enc.set_pipeline(&kernels.exl3().exl3_finish_wht128_svh);
                enc.set_buffer(0, out_logits, 0);
                enc.set_buffer(1, svh, 0);
                enc.set_buffer(2, dummy, 0);
                enc.set_buffer(3, out_logits, 0);
                enc.set_bytes(4, &prep_params);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d((*rows / 128) as usize, t_count),
                    tg_1d(32),
                );
            } else {
                for ti in 0..t_count {
                    let gemv_params = MslExl3LinearParams {
                        t_count: 1,
                        rows: *rows,
                        cols: *cols,
                        k_bits: *k_bits,
                        cb_id: *cb_id,
                        epilogue: 1,
                        k_splits: 1,
                        _pad0: 0,
                    };
                    enc.set_pipeline(kernels.exl3_v12_coal_h16_pipeline(*k_bits, *cb_id));
                    enc.set_buffer(0, exl3_x_rot, ti * (*cols as usize) * 2);
                    enc.set_buffer(1, trellis, 0);
                    enc.set_buffer(2, svh, 0);
                    enc.set_buffer(3, dummy, 0);
                    enc.set_buffer(4, out_logits, ti * (*rows as usize) * 4);
                    enc.set_buffer(5, dummy, 0);
                    enc.set_bytes(6, &gemv_params);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_1d((*rows / 128) as usize),
                        tg_1d(128),
                    );
                }
            }
            if softcap > 0.0 {
                let total = t_count * (*rows as usize);
                let sc_p = MslSoftcapParams {
                    n: total as u32,
                    softcap,
                };
                enc.set_pipeline(&kernels.logit_softcap_f32);
                enc.set_buffer(0, out_logits, 0);
                enc.set_bytes(1, &sc_p);
                enc.dispatch_threadgroups(MtlSize::grid_1d(total.div_ceil(256)), tg_1d(256));
            }
        }
        MetalLinear::Q4K { .. }
        | MetalLinear::Iq4Nl { .. }
        | MetalLinear::Iq4Xs { .. }
        | MetalLinear::Q5K { .. }
        | MetalLinear::Q6K { .. }
        | MetalLinear::Q8_0 { .. }
        | MetalLinear::MlxAffine { .. } => {
            encode_linear(
                enc,
                kernels,
                dummy,
                Exl3ScratchRefs {
                    x_rot: dummy,
                    x_rot_b: dummy,
                    part_a: dummy,
                    part_b: dummy,
                },
                lm_head,
                h_buf,
                h_off,
                dummy,
                out_logits,
                t_count,
                1,
            );
            if softcap > 0.0 {
                let total = t_count * (lm_head.rows() as usize);
                let sc_p = MslSoftcapParams {
                    n: total as u32,
                    softcap,
                };
                enc.set_pipeline(&kernels.logit_softcap_f32);
                enc.set_buffer(0, out_logits, 0);
                enc.set_bytes(1, &sc_p);
                enc.dispatch_threadgroups(MtlSize::grid_1d(total.div_ceil(256)), tg_1d(256));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_lm_head_topk_into_offset(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    lm_head: &MetalLinear,
    h_buf: &MetalBuffer,
    h_off: usize,
    part_scores: &MetalBuffer,
    part_ids: &MetalBuffer,
    out_scores: &MetalBuffer,
    out_ids: &MetalBuffer,
    out_offset: usize,
    t_count: usize,
    vocab: usize,
    hidden: usize,
    n_parts: usize,
    k_top: usize,
    softcap: f32,
) -> Result<(), RuntimeError> {
    encode_lm_head_topk_with_rot_into_offset(
        enc,
        kernels,
        lm_head,
        h_buf,
        None,
        false,
        h_off,
        part_scores,
        part_ids,
        out_scores,
        out_ids,
        out_offset,
        t_count,
        vocab,
        hidden,
        n_parts,
        k_top,
        softcap,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_lm_head_topk_with_rot_into_offset(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    lm_head: &MetalLinear,
    h_buf: &MetalBuffer,
    exl3_x_rot: Option<&MetalBuffer>,
    prepped_x_rot: bool,
    h_off: usize,
    part_scores: &MetalBuffer,
    part_ids: &MetalBuffer,
    out_scores: &MetalBuffer,
    out_ids: &MetalBuffer,
    out_offset: usize,
    t_count: usize,
    vocab: usize,
    hidden: usize,
    n_parts: usize,
    k_top: usize,
    softcap: f32,
) -> Result<(), RuntimeError> {
    if t_count == 0 {
        return Ok(());
    }
    let req_part_bytes = t_count
        .checked_mul(n_parts)
        .and_then(|v| v.checked_mul(16 * 4))
        .ok_or_else(|| RuntimeError::InvalidArgument("topk partition buffer size overflow".into()))?;
    if part_scores.bytes < req_part_bytes || part_ids.bytes < req_part_bytes {
        return Err(RuntimeError::InvalidArgument(format!(
            "topk partition scratch too small: need {req_part_bytes} B for t_count={t_count}, n_parts={n_parts}, got {}/{} B",
            part_scores.bytes, part_ids.bytes
        )));
    }
    let stage1_grid = MtlSize::grid_2d(n_parts, t_count.div_ceil(8));
    match lm_head {
        MetalLinear::Bf16 { w, .. } => {
            let params = MslLmHeadParams {
                t_count: t_count as u32,
                vocab: vocab as u32,
                h_dim: hidden as u32,
                n_parts: n_parts as u32,
                k_top: k_top as u32,
                use_hadamard: 0,
                softcap,
                tensor_scale: 1.0,
            };
            enc.set_pipeline(&kernels.lm_head_topk_stage1_bf16);
            enc.set_buffer(0, h_buf, h_off);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, part_scores, 0);
            enc.set_buffer(3, part_ids, 0);
            enc.set_bytes(4, &params);
            enc.dispatch_threadgroups(stage1_grid, tg_1d(256));
        }
        MetalLinear::Fp8 { w, scales, .. } => {
            let params = MslLmHeadParams {
                t_count: t_count as u32,
                vocab: vocab as u32,
                h_dim: hidden as u32,
                n_parts: n_parts as u32,
                k_top: k_top as u32,
                use_hadamard: 0,
                softcap,
                tensor_scale: 1.0,
            };
            enc.set_pipeline(&kernels.lm_head_topk_stage1_fp8);
            enc.set_buffer(0, h_buf, h_off);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, scales, 0);
            enc.set_buffer(3, part_scores, 0);
            enc.set_buffer(4, part_ids, 0);
            enc.set_bytes(5, &params);
            enc.dispatch_threadgroups(stage1_grid, tg_1d(256));
        }
        MetalLinear::Nvfp4 {
            packed,
            scales,
            scale2_host,
            use_hadamard,
            ..
        } => {
            let params = MslLmHeadParams {
                t_count: t_count as u32,
                vocab: vocab as u32,
                h_dim: hidden as u32,
                n_parts: n_parts as u32,
                k_top: k_top as u32,
                use_hadamard: *use_hadamard,
                softcap,
                tensor_scale: *scale2_host,
            };
            enc.set_pipeline(&kernels.lm_head_topk_stage1_nvfp4);
            enc.set_buffer(0, h_buf, h_off);
            enc.set_buffer(1, packed, 0);
            enc.set_buffer(2, scales, 0);
            enc.set_buffer(3, part_scores, 0);
            enc.set_buffer(4, part_ids, 0);
            enc.set_bytes(5, &params);
            enc.dispatch_threadgroups(stage1_grid, tg_1d(256));
        }
        MetalLinear::Exl3 {
            trellis,
            suh,
            svh,
            rows,
            cols,
            k_bits,
            cb_id,
        } => {
            let x_rot = exl3_x_rot.ok_or_else(|| {
                RuntimeError::InvalidArgument(
                    "fused Exl3 lm_head topk requires exl3_x_rot scratch buffer".into(),
                )
            })?;
            if !cols.is_multiple_of(128) || !rows.is_multiple_of(128) {
                return Err(RuntimeError::InvalidArgument(format!(
                    "fused Exl3 lm_head topk requires rows/cols divisible by 128, got {rows}x{cols}"
                )));
            }
            if *cb_id == 2 && !matches!(*k_bits, 2 | 3 | 4 | 5 | 6 | 8) {
                return Err(RuntimeError::InvalidArgument(format!(
                    "fused Exl3 lm_head topk cb_id=2 requires k_bits in 2..=6 or 8, got {k_bits}"
                )));
            }
            if !prepped_x_rot {
                let prep_params = MslExl3LinearParams {
                    t_count: t_count as u32,
                    rows: *rows,
                    cols: *cols,
                    k_bits: *k_bits,
                    cb_id: *cb_id,
                    epilogue: 0,
                    k_splits: 1,
                    _pad0: 0,
                };
                enc.set_pipeline(&kernels.exl3().exl3_prep_wht128_h16);
                enc.set_buffer(0, h_buf, h_off);
                enc.set_buffer(1, suh, 0);
                enc.set_buffer(2, x_rot, 0);
                enc.set_bytes(3, &prep_params);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(((*cols / 128) as usize).div_ceil(4), t_count),
                    tg_1d(128),
                );
            }
            let params = MslLmHeadParams {
                t_count: t_count as u32,
                vocab: vocab as u32,
                h_dim: hidden as u32,
                n_parts: n_parts as u32,
                k_top: k_top as u32,
                use_hadamard: (*k_bits << 4) | (*cb_id & 3),
                softcap,
                tensor_scale: 1.0,
            };
            let (stage1_pso, stage1_tg, stage1_grid) = if (2..=16).contains(&t_count)
                && k_top == 1
                && let Some(mt_pso) = kernels.exl3_lm_head_topk_stage1_mt_pipeline(*k_bits, *cb_id)
            {
                (mt_pso, 256, MtlSize::grid_2d(n_parts, 1))
            } else if let Some(tg256_pso) =
                kernels.exl3_lm_head_topk_stage1_tg256_pipeline(*k_bits, *cb_id)
            {
                (tg256_pso, 256, MtlSize::grid_2d(n_parts, t_count))
            } else {
                (
                    kernels.exl3_lm_head_topk_stage1_pipeline(*k_bits, *cb_id),
                    128,
                    MtlSize::grid_2d(n_parts, t_count),
                )
            };
            enc.set_pipeline(stage1_pso);
            enc.set_buffer(0, x_rot, 0);
            enc.set_buffer(1, trellis, 0);
            enc.set_buffer(2, svh, 0);
            enc.set_buffer(3, part_scores, 0);
            enc.set_buffer(4, part_ids, 0);
            enc.set_bytes(5, &params);
            enc.dispatch_threadgroups(stage1_grid, tg_1d(stage1_tg));
        }
        MetalLinear::Q4K { .. }
        | MetalLinear::Iq4Nl { .. }
        | MetalLinear::Iq4Xs { .. }
        | MetalLinear::Q5K { .. }
        | MetalLinear::Q6K { .. }
        | MetalLinear::Q8_0 { .. }
        | MetalLinear::MlxAffine { .. } => {
            return Err(RuntimeError::InvalidArgument(
                "fused topk stage1 expects materialized lm_head (BF16/FP8/NVFP4/Exl3), not raw GGUF"
                    .into(),
            ));
        }
    }

    let red_params = MslLmHeadParams {
        t_count: t_count as u32,
        vocab: vocab as u32,
        h_dim: hidden as u32,
        n_parts: n_parts as u32,
        k_top: k_top as u32,
        use_hadamard: 0,
        softcap,
        tensor_scale: 1.0,
    };
    enc.set_pipeline(&kernels.lm_head_topk_reduce);
    enc.set_buffer(0, part_scores, 0);
    enc.set_buffer(1, part_ids, 0);
    enc.set_buffer(2, out_scores, out_offset);
    enc.set_buffer(3, out_ids, out_offset);
    enc.set_bytes(4, &red_params);
    enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_lm_head_topk_with_rot(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    lm_head: &MetalLinear,
    h_buf: &MetalBuffer,
    exl3_x_rot: Option<&MetalBuffer>,
    prepped_x_rot: bool,
    h_off: usize,
    part_scores: &MetalBuffer,
    part_ids: &MetalBuffer,
    out_scores: &MetalBuffer,
    out_ids: &MetalBuffer,
    t_count: usize,
    vocab: usize,
    hidden: usize,
    n_parts: usize,
    k_top: usize,
    softcap: f32,
) -> Result<(), RuntimeError> {
    encode_lm_head_topk_with_rot_into_offset(
        enc,
        kernels,
        lm_head,
        h_buf,
        exl3_x_rot,
        prepped_x_rot,
        h_off,
        part_scores,
        part_ids,
        out_scores,
        out_ids,
        0,
        t_count,
        vocab,
        hidden,
        n_parts,
        k_top,
        softcap,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_lm_head_topk(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    lm_head: &MetalLinear,
    h_buf: &MetalBuffer,
    h_off: usize,
    part_scores: &MetalBuffer,
    part_ids: &MetalBuffer,
    out_scores: &MetalBuffer,
    out_ids: &MetalBuffer,
    t_count: usize,
    vocab: usize,
    hidden: usize,
    n_parts: usize,
    k_top: usize,
    softcap: f32,
) -> Result<(), RuntimeError> {
    encode_lm_head_topk_with_rot_into_offset(
        enc,
        kernels,
        lm_head,
        h_buf,
        None,
        false,
        h_off,
        part_scores,
        part_ids,
        out_scores,
        out_ids,
        0,
        t_count,
        vocab,
        hidden,
        n_parts,
        k_top,
        softcap,
    )
}

pub(crate) fn lm_head_linear_supports_fused_topk(lm_head: &MetalLinear) -> bool {
    match lm_head {
        MetalLinear::Bf16 { .. } | MetalLinear::Fp8 { .. } | MetalLinear::Nvfp4 { .. } => true,
        MetalLinear::Exl3 {
            rows,
            cols,
            k_bits,
            cb_id,
            ..
        } => {
            rows.is_multiple_of(128)
                && cols.is_multiple_of(128)
                && (*cb_id != 2 || matches!(*k_bits, 2 | 3 | 4 | 5 | 6 | 8))
        }
        MetalLinear::Q4K { .. }
        | MetalLinear::Iq4Nl { .. }
        | MetalLinear::Iq4Xs { .. }
        | MetalLinear::Q5K { .. }
        | MetalLinear::Q6K { .. }
        | MetalLinear::Q8_0 { .. }
        | MetalLinear::MlxAffine { .. } => false,
    }
}

impl UnifiedMetalEngine {
    fn lm_head_supports_fused_topk(&self) -> bool {
        lm_head_linear_supports_fused_topk(&self.weights.lm_head)
    }

    fn extract_top_k_host(logits: &[f32], k: usize) -> (Vec<f32>, Vec<u32>) {
        if logits.is_empty() || k == 0 {
            return (Vec::new(), Vec::new());
        }
        let take = k.min(logits.len());
        if take == 1 {
            let mut best_s = logits[0];
            let mut best_id = 0u32;
            for (i, &s) in logits.iter().enumerate().skip(1) {
                if s.total_cmp(&best_s) == std::cmp::Ordering::Greater {
                    best_s = s;
                    best_id = i as u32;
                }
            }
            return (vec![best_s], vec![best_id]);
        }
        let mut top: Vec<(f32, u32)> = Vec::with_capacity(take + 1);
        for (i, &s) in logits.iter().enumerate() {
            let id = i as u32;
            let should_insert = if top.len() < take {
                true
            } else if let Some(&(last_s, last_id)) = top.last() {
                matches!(
                    s.total_cmp(&last_s).then_with(|| last_id.cmp(&id)),
                    std::cmp::Ordering::Greater
                )
            } else {
                false
            };
            if should_insert {
                let pos = top
                    .binary_search_by(|a| a.0.total_cmp(&s).reverse().then_with(|| a.1.cmp(&id)))
                    .unwrap_or_else(|e| e);
                top.insert(pos, (s, id));
                if top.len() > take {
                    top.pop();
                }
            }
        }
        let scores = top.iter().map(|p| p.0).collect();
        let ids = top.iter().map(|p| p.1).collect();
        (scores, ids)
    }

    fn compute_logits_rows(&mut self, t_count: usize, start_row: usize) -> Result<Vec<f32>, RuntimeError> {
        let hidden = self.config.hidden_size as usize;
        let vocab = self.config.vocab_size as usize;
        let x_off = start_row * hidden * 2;
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);

        let mut cmd = self.ctx.command_buffer_unretained()?;
        {
            let mut enc = cmd.compute_encoder()?;
            encode_lm_head_logits(
                &mut enc,
                &self.kernels,
                &self.scratch.dummy,
                &self.scratch.exl3_x_rot,
                &self.weights.lm_head,
                &self.scratch.x_norm,
                x_off,
                &self.scratch.lm_logits_dev,
                t_count,
                vocab,
                hidden,
                softcap,
            );
            enc.end();
        }
        cmd.commit_and_wait()?;

        let mut logits = vec![0.0f32; t_count * vocab];
        self.scratch.lm_logits_dev.read_pod(0, &mut logits)?;
        Ok(logits)
    }

    fn compute_topk_rows(
        &mut self,
        t_count: usize,
        start_row: usize,
        k_top: usize,
    ) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        let hidden = self.config.hidden_size as usize;
        let vocab = self.config.vocab_size as usize;
        let k_top = k_top.clamp(1, METAL_TOPK_CANDIDATES).min(vocab);
        if !self.lm_head_supports_fused_topk() {
            let logits = self.compute_logits_rows(t_count, start_row)?;
            let mut scores = Vec::with_capacity(t_count * k_top);
            let mut ids = Vec::with_capacity(t_count * k_top);
            for t in 0..t_count {
                let (s, id) =
                    Self::extract_top_k_host(&logits[t * vocab..(t + 1) * vocab], k_top);
                scores.extend_from_slice(&s);
                ids.extend_from_slice(&id);
            }
            return Ok((scores, ids));
        }
        let n_parts = vocab.div_ceil(8).clamp(1, METAL_TOPK_PARTS_CAP);
        let x_off = start_row * hidden * 2;
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);

        let mut cmd = self.ctx.command_buffer_unretained()?;
        {
            let mut enc = cmd.compute_encoder()?;
            encode_lm_head_topk_with_rot(
                &mut enc,
                &self.kernels,
                &self.weights.lm_head,
                &self.scratch.x_norm,
                Some(&self.scratch.exl3_x_rot),
                false,
                x_off,
                &self.scratch.lm_topk_part_scores,
                &self.scratch.lm_topk_part_ids,
                &self.scratch.lm_topk_out_scores,
                &self.scratch.lm_topk_out_ids,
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

        let mut scores = vec![0.0f32; t_count * k_top];
        let mut ids = vec![0u32; t_count * k_top];
        self.scratch.lm_topk_out_scores.read_pod(0, &mut scores)?;
        self.scratch.lm_topk_out_ids.read_pod(0, &mut ids)?;
        Ok((scores, ids))
    }
}

fn sampling_is_pure_temperature(s: &SamplingParams, logit_bias: Option<(u32, f64)>) -> bool {
    if !s.temperature.is_finite() || s.temperature <= 0.0 || s.top_k != 0 {
        return false;
    }
    let top_p = if s.top_p.is_finite() {
        s.top_p as f64
    } else {
        1.0
    };
    let min_p_active = s.min_p.is_finite() && s.min_p > 0.0;
    let has_bias = logit_bias.is_some_and(|(_, b)| !b.is_finite() || b != 0.0);
    top_p >= 1.0
        && !min_p_active
        && !has_bias
        && !s.has_token_penalties()
        && !s.has_dry()
        && !s.has_xtc()
        && !s.has_adaptive_p()
}

fn pack_tree_mask_and_depth(plan: &SpecTreePlan) -> ([u32; 8], [u32; 4]) {
    let mut tree_mask_packed = [0u32; 8];
    let mut tree_depth_packed = [0u32; 4];
    let n = plan.node_count.min(MAX_SPEC_TREE_NODES);
    for idx in 0..n {
        let m = (plan.tree_mask[idx] as u32) & 0xFFFF;
        tree_mask_packed[idx >> 1] |= m << ((idx & 1) * 16);
        let d = (plan.depth[idx] as u32) & 0xFF;
        tree_depth_packed[idx >> 2] |= d << ((idx & 3) * 8);
    }
    (tree_mask_packed, tree_depth_packed)
}

fn extract_linear_chain_plan(plan: &SpecTreePlan) -> SpecTreePlan {
    if plan.node_count <= 1 {
        return SpecTreePlan::plain_decode(plan.nodes[0].token_id);
    }
    let mut chain = Vec::with_capacity(plan.node_count.min(MAX_SPEC_TREE_NODES));
    let mut cur = 0usize;
    loop {
        let mut node = plan.nodes[cur];
        node.parent_idx = if chain.is_empty() {
            -1
        } else {
            (chain.len() - 1) as i8
        };
        node.depth = chain.len() as u8;
        chain.push(node);
        let children = plan.children_of(cur);
        let Some(&next_idx) = children.iter().max_by(|&&a, &&b| {
            plan.nodes[a]
                .cond_accept_prior
                .total_cmp(&plan.nodes[b].cond_accept_prior)
                .then_with(|| b.cmp(&a))
        }) else {
            break;
        };
        cur = next_idx;
    }
    let mut out = SpecTreePlan::from_nodes(&chain)
        .unwrap_or_else(|_| SpecTreePlan::plain_decode(plan.nodes[0].token_id));
    out.primary_source = plan.primary_source;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BackendPreference;
    use crate::engine::LoadedModel;
    use crate::unified::UnifiedQuantPref;
    use danlu_ir::model::GgufMetaValue;
    use danlu_ir::vram::{HardwareProbe, SyntheticHardwareProbe};
    use danlu_quant::{GgmlType, GgufArchive, probe_metal_device, write_gguf_file};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn det_f32_vec(len: usize, seed: &mut u64, scale: f32, bias: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((*seed >> 33) as f32) / ((1u64 << 31) as f32) - 0.5;
            out.push(u * scale + bias);
        }
        out
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xd = x as f64;
            let yd = y as f64;
            dot += xd * yd;
            na += xd * xd;
            nb += yd * yd;
        }
        let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
        (dot / denom) as f32
    }

    #[test]
    fn qwen35_synthetic_gdn_and_gated_attention_cpu_vs_metal_parity() {
        if probe_metal_device(0).is_none() {
            return;
        }
        let hidden = 64u64;
        let inter = 128u64;
        let vocab = 256u64;
        let num_heads = 4u64;
        let num_kv_heads = 2u64;
        let head_dim = 32u64;
        let qk_heads = 2u64;
        let v_heads = 4u64;
        let state_dim = 16u64;
        let conv_ch = (2 * qk_heads + v_heads) * state_dim;
        let v_dim = v_heads * state_dim;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        let kv = vec![
            ("general.architecture", GgufMetaValue::String("qwen35".into())),
            ("qwen35.block_count", GgufMetaValue::U32(5)),
            ("qwen35.nextn_predict_layers", GgufMetaValue::U32(1)),
            ("qwen35.embedding_length", GgufMetaValue::U32(hidden as u32)),
            ("qwen35.feed_forward_length", GgufMetaValue::U32(inter as u32)),
            ("qwen35.attention.head_count", GgufMetaValue::U32(num_heads as u32)),
            ("qwen35.attention.head_count_kv", GgufMetaValue::U32(num_kv_heads as u32)),
            ("qwen35.attention.key_length", GgufMetaValue::U32(head_dim as u32)),
            ("qwen35.rope.dimension_count", GgufMetaValue::U32(8)),
            ("qwen35.rope.freq_base", GgufMetaValue::F32(10_000.0)),
            ("qwen35.attention.layer_norm_rms_epsilon", GgufMetaValue::F32(1e-6)),
            ("qwen35.full_attention_interval", GgufMetaValue::U32(4)),
            ("qwen35.ssm.conv_kernel", GgufMetaValue::U32(4)),
            ("qwen35.ssm.state_size", GgufMetaValue::U32(state_dim as u32)),
            ("qwen35.ssm.group_count", GgufMetaValue::U32(qk_heads as u32)),
            ("qwen35.ssm.time_step_rank", GgufMetaValue::U32(v_heads as u32)),
            ("qwen35.vocab_size", GgufMetaValue::U32(vocab as u32)),
        ];

        let mut seed = 0x5135_2026_u64;
        let mut raw_tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
        let push_f32 = |raw: &mut Vec<(String, Vec<u64>, Vec<u8>)>,
                        s: &mut u64,
                        name: String,
                        shape: Vec<u64>,
                        scale: f32,
                        bias: f32| {
            let count: usize = shape.iter().map(|&d| d as usize).product();
            let vals = det_f32_vec(count, s, scale, bias);
            let bytes = bytemuck::cast_slice(&vals).to_vec();
            raw.push((name, shape, bytes));
        };

        push_f32(
            &mut raw_tensors,
            &mut seed,
            "token_embd.weight".into(),
            vec![hidden, vocab],
            0.5,
            0.0,
        );
        push_f32(
            &mut raw_tensors,
            &mut seed,
            "output_norm.weight".into(),
            vec![hidden],
            0.1,
            1.0,
        );
        push_f32(
            &mut raw_tensors,
            &mut seed,
            "output.weight".into(),
            vec![hidden, vocab],
            0.25,
            0.0,
        );

        for l in 0..4usize {
            push_f32(
                &mut raw_tensors,
                &mut seed,
                format!("blk.{l}.attn_norm.weight"),
                vec![hidden],
                0.1,
                1.0,
            );
            push_f32(
                &mut raw_tensors,
                &mut seed,
                format!("blk.{l}.ffn_norm.weight"),
                vec![hidden],
                0.1,
                1.0,
            );
            if l < 3 {
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.attn_qkv.weight"),
                    vec![hidden, conv_ch],
                    0.2,
                    0.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.attn_gate.weight"),
                    vec![hidden, v_dim],
                    0.2,
                    0.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.ssm_alpha.weight"),
                    vec![hidden, v_heads],
                    0.15,
                    0.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.ssm_beta.weight"),
                    vec![hidden, v_heads],
                    0.15,
                    0.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.ssm_conv1d.weight"),
                    vec![4, conv_ch],
                    0.2,
                    0.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.ssm_dt.bias"),
                    vec![v_heads],
                    0.1,
                    0.05,
                );
                let neg_a = [-0.04f32, -0.09, -0.15, -0.25];
                raw_tensors.push((
                    format!("blk.{l}.ssm_a"),
                    vec![v_heads],
                    bytemuck::cast_slice(&neg_a).to_vec(),
                ));
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.ssm_norm.weight"),
                    vec![state_dim],
                    0.1,
                    1.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.ssm_out.weight"),
                    vec![v_dim, hidden],
                    0.2,
                    0.0,
                );
            } else {
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.attn_q.weight"),
                    vec![hidden, q_dim * 2],
                    0.2,
                    0.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.attn_k.weight"),
                    vec![hidden, kv_dim],
                    0.2,
                    0.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.attn_v.weight"),
                    vec![hidden, kv_dim],
                    0.2,
                    0.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.attn_output.weight"),
                    vec![q_dim, hidden],
                    0.2,
                    0.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.attn_q_norm.weight"),
                    vec![head_dim],
                    0.1,
                    1.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.attn_k_norm.weight"),
                    vec![head_dim],
                    0.1,
                    1.0,
                );
            }
            push_f32(
                &mut raw_tensors,
                &mut seed,
                format!("blk.{l}.ffn_gate.weight"),
                vec![hidden, inter],
                0.2,
                0.0,
            );
            push_f32(
                &mut raw_tensors,
                &mut seed,
                format!("blk.{l}.ffn_up.weight"),
                vec![hidden, inter],
                0.2,
                0.0,
            );
            push_f32(
                &mut raw_tensors,
                &mut seed,
                format!("blk.{l}.ffn_down.weight"),
                vec![inter, hidden],
                0.2,
                0.0,
            );
        }

        let entries: Vec<(&str, GgmlType, &[u64], &[u8])> = raw_tensors
            .iter()
            .map(|(n, s, b)| (n.as_str(), GgmlType::F32, s.as_slice(), b.as_slice()))
            .collect();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_path = std::env::temp_dir().join(format!(
            "danlu_qwen35_parity_{}_{}.gguf",
            std::process::id(),
            nanos
        ));
        write_gguf_file(&tmp_path, &kv, &entries).unwrap();
        let gguf = GgufArchive::open(&tmp_path).unwrap();
        std::fs::remove_file(&tmp_path).unwrap();

        let cfg = gguf.model_config().expect("qwen35 config").clone();
        assert_eq!(cfg.num_layers, 4);
        assert_eq!(cfg.gdn_layer_count(), 3);
        assert_eq!(cfg.kv_layer_count(), 1);

        let hw = SyntheticHardwareProbe::with_single_card(0, 8, (0, 0))
            .probe()
            .unwrap();
        let opts = UnifiedOptions {
            quant: UnifiedQuantPref::Bf16,
            max_slots: 1,
            max_seq_len: 128,
            ..UnifiedOptions::default()
        };

        let mut cpu_model = LoadedModel::load_from_source_with_options(
            &gguf,
            Some(cfg.clone()),
            None,
            &hw,
            BackendPreference::Cpu,
            opts.clone(),
        )
        .unwrap();
        let mut metal_eng = UnifiedMetalEngine::open_from_source(&gguf, cfg, opts).unwrap();

        let prompt = [3u32, 17, 42, 91, 128, 205];
        let cpu_step0 = cpu_model.prefill(0, &prompt).unwrap();
        let (mtl_t0, mtl_l0) = metal_eng.prefill_with_logits(0, &prompt).unwrap();
        assert_eq!(cpu_step0.next_token, mtl_t0, "prefill greedy token mismatch");
        let cos0 = cosine_sim(&cpu_step0.logits, &mtl_l0);
        assert!(cos0 >= 0.999, "prefill logits cosine {cos0} < 0.999");

        let mut prev_tok = cpu_step0.next_token;
        let mut mtl_logits = vec![0.0f32; vocab as usize];
        for step in 0..4 {
            let cpu_step = cpu_model.decode_step(0, prev_tok).unwrap();
            let mtl_tok = metal_eng.decode_step_into(0, prev_tok, &mut mtl_logits).unwrap();
            assert_eq!(
                cpu_step.next_token, mtl_tok,
                "decode step {step} greedy token mismatch"
            );
            let cos = cosine_sim(&cpu_step.logits, &mtl_logits);
            assert!(cos >= 0.999, "decode step {step} cosine {cos} < 0.999");
            prev_tok = cpu_step.next_token;
        }
    }

    #[test]
    fn mla_latent_pool_allocates_and_missing_tensors_fail_cleanly() {
        let mut cfg = ModelConfig::tiny_dense();
        cfg.mla = Some(danlu_ir::model::MlaConfig {
            kv_lora_rank: 64,
            q_lora_rank: Some(32),
            qk_nope_head_dim: 16,
            qk_rope_head_dim: 8,
            v_head_dim: 16,
        });
        if danlu_quant::metal_device_count() > 0 {
            let ctx = MetalContext::open(0).unwrap();
            let pool = MetalPagedKvPool::allocate(
                &ctx,
                &cfg,
                4,
                1,
                2,
                UnifiedKvCacheMode::Bf16,
            )
            .unwrap();
            assert!(!pool.layers.is_empty());
            assert!(pool.layers.iter().all(|lay| lay.mla_latent.is_some()));
        }
        let dir = std::env::temp_dir().join("danlu_mla_guard_unused.gguf");
        let bytes = crate::engine::build_synthetic_gguf_bytes(&ModelConfig::tiny_dense(), 1).unwrap();
        std::fs::write(&dir, bytes).unwrap();
        let gguf = GgufArchive::open(&dir).unwrap();
        let res = UnifiedMetalEngine::open_from_source(&gguf, cfg, UnifiedOptions::default());
        assert!(res.is_err(), "expected missing MLA tensors to return an error");
        drop(gguf);
        std::fs::remove_file(&dir).unwrap();
    }

    #[test]
    fn suffix_spec_matches_plain_greedy_exact_tokens() {
        if probe_metal_device(0).is_none() {
            return;
        }
        let cfg = ModelConfig::tiny_dense();
        let dir = std::env::temp_dir().join(format!(
            "danlu_metal_suffix_spec_{}",
            std::process::id()
        ));
        let gguf_path = dir.with_extension("gguf");
        crate::engine::write_synthetic_gguf(&gguf_path, &cfg, 707).unwrap();
        let gguf = GgufArchive::open(&gguf_path).unwrap();
        std::fs::remove_file(&gguf_path).unwrap();

        let opts = UnifiedOptions {
            quant: UnifiedQuantPref::Bf16,
            max_slots: 1,
            max_seq_len: 128,
            ..UnifiedOptions::default()
        };
        let mut eng_plain =
            UnifiedMetalEngine::open_from_source(&gguf, cfg.clone(), opts.clone()).unwrap();
        let mut eng_spec = UnifiedMetalEngine::open_from_source(&gguf, cfg, opts).unwrap();
        eng_plain.set_spec_enabled(false);
        eng_spec.set_spec_enabled(true);

        let prompt: Vec<u32> = [5u32, 19, 37, 83, 121]
            .iter()
            .copied()
            .cycle()
            .take(25)
            .collect();
        let greedy = SamplingParams::default();

        let (plain_toks, _) = eng_plain
            .generate_stream(0, &prompt, 32, false, &greedy, None, None, |_| true)
            .unwrap();
        let (spec_toks, _) = eng_spec
            .generate_stream(0, &prompt, 32, false, &greedy, None, None, |_| true)
            .unwrap();

        assert_eq!(plain_toks.len(), 32);
        assert_eq!(plain_toks, spec_toks);

        let verify_batch = [prompt[0], 11, 22, 33, 44, 55, 66];
        eng_plain.reset_slot(0).unwrap();
        let batched = eng_plain.verify_tokens_greedy(0, &verify_batch).unwrap();
        eng_spec.reset_slot(0).unwrap();
        let mut step_by_step = Vec::with_capacity(verify_batch.len());
        for &tok in &verify_batch {
            step_by_step.push(eng_spec.decode_step_greedy(0, tok).unwrap());
        }
        assert_eq!(batched, step_by_step);
    }

    #[test]
    fn suffix_spec_nvfp4_matches_plain_greedy_exact_tokens() {
        if probe_metal_device(0).is_none() {
            return;
        }
        let cfg = ModelConfig::tiny_dense();
        let dir = std::env::temp_dir().join(format!(
            "danlu_metal_nvfp4_suffix_{}",
            std::process::id()
        ));
        let gguf_path = dir.with_extension("gguf");
        crate::engine::write_synthetic_gguf(&gguf_path, &cfg, 808).unwrap();
        let gguf = GgufArchive::open(&gguf_path).unwrap();
        std::fs::remove_file(&gguf_path).unwrap();

        let opts = UnifiedOptions {
            quant: UnifiedQuantPref::Nvfp4,
            max_slots: 1,
            max_seq_len: 128,
            ..UnifiedOptions::default()
        };
        let mut eng_plain =
            UnifiedMetalEngine::open_from_source(&gguf, cfg.clone(), opts.clone()).unwrap();
        let mut eng_spec = UnifiedMetalEngine::open_from_source(&gguf, cfg, opts).unwrap();
        eng_plain.set_spec_enabled(false);
        eng_spec.set_spec_enabled(true);

        let prompt: Vec<u32> = [5u32, 19, 37, 83, 121]
            .iter()
            .copied()
            .cycle()
            .take(25)
            .collect();
        let greedy = SamplingParams::default();

        let (plain_toks, _) = eng_plain
            .generate_stream(0, &prompt, 32, false, &greedy, None, None, |_| true)
            .unwrap();
        let (spec_toks, _) = eng_spec
            .generate_stream(0, &prompt, 32, false, &greedy, None, None, |_| true)
            .unwrap();

        assert_eq!(plain_toks.len(), 32);
        assert_eq!(plain_toks, spec_toks);

        let verify_batch = [prompt[0], 11, 22, 33, 44, 55, 66];
        eng_plain.reset_slot(0).unwrap();
        let batched = eng_plain.verify_tokens_greedy(0, &verify_batch).unwrap();
        eng_spec.reset_slot(0).unwrap();
        let mut step_by_step = Vec::with_capacity(verify_batch.len());
        for &tok in &verify_batch {
            step_by_step.push(eng_spec.decode_step_greedy(0, tok).unwrap());
        }
        assert_eq!(batched, step_by_step);
    }

    #[test]
    fn metal_mtp_eagle_head_draft_and_verify_lossless_parity() {
        if probe_metal_device(0).is_none() {
            return;
        }
        let cfg = ModelConfig::tiny_dense();
        let dir = std::env::temp_dir().join(format!(
            "danlu_metal_mtp_head_{}",
            std::process::id()
        ));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).unwrap();
        }
        crate::engine::write_synthetic_safetensors_dir(&dir, &cfg, 909).unwrap();

        let st_path = dir.join("model.safetensors");
        let st = danlu_quant::SafetensorsArchive::open(&st_path).unwrap();
        let mut owned: Vec<(String, danlu_ir::model::DType, Vec<u64>, Vec<u8>)> = Vec::new();
        for name in st.tensor_names() {
            let meta = st.tensor_meta(name).unwrap();
            let raw = st.read_tensor_cow(name).unwrap().into_owned();
            owned.push((
                name.to_string(),
                meta.dtype.unwrap(),
                meta.shape.clone(),
                raw,
            ));
        }

        let hidden = cfg.hidden_size as usize;
        let inter = cfg.intermediate_size as usize;
        let q_dim = (cfg.num_heads * cfg.head_dim) as usize;
        let kv_dim = (cfg.num_kv_heads * cfg.head_dim) as usize;
        let mut seed = 4242u64;
        let mut add_f32 = |name: &str, shape: Vec<u64>, scale: f32, bias: f32| {
            let len: usize = shape.iter().map(|&d| d as usize).product();
            let vals = det_f32_vec(len, &mut seed, scale, bias);
            let mut bytes = Vec::with_capacity(len * 4);
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            owned.push((
                name.to_string(),
                danlu_ir::model::DType::F32,
                shape,
                bytes,
            ));
        };
        add_f32("mtp.layers.0.eh_proj.weight", vec![hidden as u64, (2 * hidden) as u64], 0.15, 0.0);
        add_f32("mtp.layers.0.self_attn.q_proj.weight", vec![q_dim as u64, hidden as u64], 0.15, 0.0);
        add_f32("mtp.layers.0.self_attn.k_proj.weight", vec![kv_dim as u64, hidden as u64], 0.15, 0.0);
        add_f32("mtp.layers.0.self_attn.v_proj.weight", vec![kv_dim as u64, hidden as u64], 0.15, 0.0);
        add_f32("mtp.layers.0.self_attn.o_proj.weight", vec![hidden as u64, q_dim as u64], 0.15, 0.0);
        add_f32("mtp.layers.0.mlp.gate_proj.weight", vec![inter as u64, hidden as u64], 0.15, 0.0);
        add_f32("mtp.layers.0.mlp.up_proj.weight", vec![inter as u64, hidden as u64], 0.15, 0.0);
        add_f32("mtp.layers.0.mlp.down_proj.weight", vec![hidden as u64, inter as u64], 0.15, 0.0);
        add_f32("mtp.layers.0.enorm.weight", vec![hidden as u64], 0.05, 1.0);
        add_f32("mtp.layers.0.hnorm.weight", vec![hidden as u64], 0.05, 1.0);
        add_f32("mtp.layers.0.input_layernorm.weight", vec![hidden as u64], 0.05, 1.0);
        add_f32("mtp.layers.0.post_attention_layernorm.weight", vec![hidden as u64], 0.05, 1.0);
        add_f32("mtp.layers.0.shared_head.norm.weight", vec![hidden as u64], 0.05, 1.0);

        let refs: Vec<(&str, danlu_ir::model::DType, &[u64], &[u8])> = owned
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice()))
            .collect();
        danlu_quant::write_safetensors_file(&st_path, &refs, None).unwrap();
        let st_with_mtp = danlu_quant::SafetensorsArchive::open(&st_path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();

        let opts = UnifiedOptions {
            quant: UnifiedQuantPref::Bf16,
            max_slots: 1,
            max_seq_len: 128,
            ..UnifiedOptions::default()
        };
        let mut eng_mtp =
            UnifiedMetalEngine::open_from_source(&st_with_mtp, cfg.clone(), opts.clone()).unwrap();
        assert!(eng_mtp.mtp_head.is_some(), "expected MetalMtpEagleHead to load");
        let mut eng_plain = UnifiedMetalEngine::open_from_source(&st_with_mtp, cfg, opts).unwrap();
        eng_plain.set_spec_enabled(false);
        eng_mtp.set_spec_enabled(true);

        let prompt = [2u32, 7, 13, 23, 41, 67, 89, 101];
        let greedy = SamplingParams::default();
        let (plain_toks, _) = eng_plain
            .generate_stream(0, &prompt, 20, false, &greedy, None, None, |_| true)
            .unwrap();
        let (mtp_toks, _) = eng_mtp
            .generate_stream(0, &prompt, 20, false, &greedy, None, None, |_| true)
            .unwrap();
        assert_eq!(plain_toks.len(), 20);
        assert_eq!(plain_toks, mtp_toks);
    }

    #[test]
    fn metal_continuous_batch_decode_and_chunked_prefill_parity() {
        if probe_metal_device(0).is_none() {
            return;
        }

        // Dense 4-slot parity across BF16 KV and TurboQuant TQ5 KV (including radix prefix match + interleaved slices).
        let mut dense_cfg = ModelConfig::tiny_dense();
        dense_cfg.head_dim = 64;
        let dense_dir = std::env::temp_dir().join(format!(
            "danlu_metal_batch_dense_{}",
            std::process::id()
        ));
        if dense_dir.exists() {
            std::fs::remove_dir_all(&dense_dir).unwrap();
        }
        crate::engine::write_synthetic_safetensors_dir(&dense_dir, &dense_cfg, 515).unwrap();
        let dense_st =
            danlu_quant::SafetensorsArchive::open(dense_dir.join("model.safetensors")).unwrap();
        std::fs::remove_dir_all(&dense_dir).unwrap();

        let shared_prefix: Vec<u32> = (0..72).map(|i| 3 + ((i * 7) % 120) as u32).collect();
        let mut p_slot0 = shared_prefix.clone();
        p_slot0.extend([11, 22, 33, 44, 55]);
        let mut p_slot1 = shared_prefix.clone();
        p_slot1.extend([99, 88, 77]);
        let p_slot2: Vec<u32> = (0..35).map(|i| 4 + ((i * 11) % 200) as u32).collect();
        let prompts = [&p_slot0[..], &p_slot1[..], &p_slot2[..]];

        for kv_mode in [UnifiedKvCacheMode::Bf16, UnifiedKvCacheMode::Tq5] {
            let opts = UnifiedOptions {
                quant: UnifiedQuantPref::Bf16,
                kv_cache: kv_mode,
                max_slots: 4,
                max_seq_len: 256,
                ..UnifiedOptions::default()
            };
            let mut eng_batch =
                UnifiedMetalEngine::open_from_source(&dense_st, dense_cfg.clone(), opts.clone()).unwrap();
            let mut eng_ref =
                UnifiedMetalEngine::open_from_source(&dense_st, dense_cfg.clone(), opts).unwrap();

            // Sequential reference on slot 0 for each prompt.
            let mut ref_seqs = Vec::with_capacity(prompts.len());
            for prompt in prompts {
                eng_ref.reset_slot(0).unwrap();
                let mut cur = eng_ref.prefill_greedy(0, prompt).unwrap();
                let mut seq = vec![cur];
                for _ in 0..6 {
                    cur = eng_ref.decode_step_greedy(0, cur).unwrap();
                    seq.push(cur);
                }
                ref_seqs.push(seq);
            }

            // Chunked prefill across slots 0, 1, 2 (interleaving slices between slots).
            let c0 = eng_batch.prefill_prepare_range(0, prompts[0]).unwrap();
            let c1 = eng_batch.prefill_prepare_range(1, prompts[1]).unwrap();
            let c2 = eng_batch.prefill_prepare_range(2, prompts[2]).unwrap();
            assert_eq!(c0, 0);
            assert!(c1 >= 64, "slot 1 should reuse 64-token radix page from slot 0 (matched {c1})");
            assert_eq!(c2, 0);

            let mid0 = (c0 + prompts[0].len()) / 2;
            let mid1 = (c1 + prompts[1].len()) / 2;
            let mid2 = (c2 + prompts[2].len()) / 2;
            let _r0 = eng_batch.prefill_slice_hidden(0, prompts[0], c0, mid0).unwrap();
            let _r2 = eng_batch.prefill_slice_hidden(2, prompts[2], c2, mid2).unwrap();
            let _r1 = eng_batch.prefill_slice_hidden(1, prompts[1], c1, mid1).unwrap();

            let row0 = eng_batch.prefill_slice_hidden(0, prompts[0], mid0, prompts[0].len()).unwrap();
            let t0_first = eng_batch.finish_prefill_greedy(row0).unwrap();
            let row1 = eng_batch.prefill_slice_hidden(1, prompts[1], mid1, prompts[1].len()).unwrap();
            let t1_first = eng_batch.finish_prefill_greedy(row1).unwrap();
            let row2 = eng_batch.prefill_slice_hidden(2, prompts[2], mid2, prompts[2].len()).unwrap();
            let (t2_first, logits2) = eng_batch.finish_prefill_logits(row2).unwrap();
            assert_eq!(logits2.len(), dense_cfg.vocab_size as usize);

            assert_eq!(t0_first, ref_seqs[0][0]);
            assert_eq!(t1_first, ref_seqs[1][0]);
            assert_eq!(t2_first, ref_seqs[2][0]);

            // Concurrent decode batch steps + top-K verification.
            let mut cursors = vec![(0usize, t0_first), (1usize, t1_first), (2usize, t2_first)];
            for step in 0..6 {
                let topk = eng_batch.decode_batch_topk(&cursors, 4).unwrap();
                assert_eq!(topk.len(), 3);
                for (si, (_scores, ids)) in topk.iter().enumerate() {
                    assert_eq!(ids[0], ref_seqs[si][step + 1], "kv={kv_mode:?} topk mismatch step={step} slot={si}");
                }
                for (si, item) in cursors.iter_mut().enumerate() {
                    item.1 = topk[si].1[0];
                }
            }

            // Re-test decode_batch_greedy separately from clean slot state.
            let g0 = eng_batch.prefill_greedy(0, prompts[0]).unwrap();
            let g2 = eng_batch.prefill_greedy(2, prompts[2]).unwrap();
            let g1 = eng_batch.prefill_greedy(1, prompts[1]).unwrap();
            assert_eq!([g0, g1, g2], [ref_seqs[0][0], ref_seqs[1][0], ref_seqs[2][0]]);
            let mut g_cur = vec![(2usize, g2), (0usize, g0), (1usize, g1)];
            let slot_order = [2usize, 0usize, 1usize];
            for step in 0..6 {
                let nexts = eng_batch.decode_batch_greedy(&g_cur).unwrap();
                for (bi, &nt) in nexts.iter().enumerate() {
                    let si = slot_order[bi];
                    assert_eq!(nt, ref_seqs[si][step + 1], "kv={kv_mode:?} greedy batch mismatch step={step} slot={si}");
                    g_cur[bi].1 = nt;
                }
            }
        }

        // Hybrid GDN 3-slot continuous batch parity against single-slot sequential execution.
        let hidden = 64u64;
        let inter = 128u64;
        let vocab = 256u64;
        let num_heads = 4u64;
        let num_kv_heads = 2u64;
        let head_dim = 32u64;
        let qk_heads = 2u64;
        let v_heads = 4u64;
        let state_dim = 16u64;
        let conv_ch = (2 * qk_heads + v_heads) * state_dim;
        let v_dim = v_heads * state_dim;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        let kv = vec![
            ("general.architecture", GgufMetaValue::String("qwen35".into())),
            ("qwen35.block_count", GgufMetaValue::U32(4)),
            ("qwen35.embedding_length", GgufMetaValue::U32(hidden as u32)),
            ("qwen35.feed_forward_length", GgufMetaValue::U32(inter as u32)),
            ("qwen35.attention.head_count", GgufMetaValue::U32(num_heads as u32)),
            ("qwen35.attention.head_count_kv", GgufMetaValue::U32(num_kv_heads as u32)),
            ("qwen35.attention.key_length", GgufMetaValue::U32(head_dim as u32)),
            ("qwen35.rope.dimension_count", GgufMetaValue::U32(8)),
            ("qwen35.rope.freq_base", GgufMetaValue::F32(10_000.0)),
            ("qwen35.attention.layer_norm_rms_epsilon", GgufMetaValue::F32(1e-6)),
            ("qwen35.full_attention_interval", GgufMetaValue::U32(4)),
            ("qwen35.ssm.conv_kernel", GgufMetaValue::U32(4)),
            ("qwen35.ssm.state_size", GgufMetaValue::U32(state_dim as u32)),
            ("qwen35.ssm.group_count", GgufMetaValue::U32(qk_heads as u32)),
            ("qwen35.ssm.time_step_rank", GgufMetaValue::U32(v_heads as u32)),
            ("qwen35.vocab_size", GgufMetaValue::U32(vocab as u32)),
        ];
        let mut seed = 0x5151_1234_ABCD_0001u64;
        let mut f32_tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        let mut push_t = |name: &str, ne0: u64, ne1: u64, scale: f32, bias: f32| {
            let shape = if ne1 == 1 { vec![ne0] } else { vec![ne0, ne1] };
            let vals = det_f32_vec((ne0 * ne1) as usize, &mut seed, scale, bias);
            f32_tensors.push((name.to_string(), shape, vals));
        };
        push_t("token_embd.weight", hidden, vocab, 0.25, 0.0);
        push_t("output_norm.weight", hidden, 1, 0.05, 1.0);
        push_t("output.weight", hidden, vocab, 0.2, 0.0);
        for l in 0..4 {
            push_t(&format!("blk.{l}.attn_norm.weight"), hidden, 1, 0.05, 1.0);
            push_t(&format!("blk.{l}.ffn_norm.weight"), hidden, 1, 0.05, 1.0);
            push_t(&format!("blk.{l}.ffn_gate.weight"), hidden, inter, 0.12, 0.0);
            push_t(&format!("blk.{l}.ffn_up.weight"), hidden, inter, 0.12, 0.0);
            push_t(&format!("blk.{l}.ffn_down.weight"), inter, hidden, 0.12, 0.0);
            if l == 3 {
                push_t(&format!("blk.{l}.attn_q.weight"), hidden, q_dim * 2, 0.12, 0.0);
                push_t(&format!("blk.{l}.attn_k.weight"), hidden, kv_dim, 0.12, 0.0);
                push_t(&format!("blk.{l}.attn_v.weight"), hidden, kv_dim, 0.12, 0.0);
                push_t(&format!("blk.{l}.attn_output.weight"), q_dim, hidden, 0.12, 0.0);
                push_t(&format!("blk.{l}.attn_q_norm.weight"), head_dim, 1, 0.05, 1.0);
                push_t(&format!("blk.{l}.attn_k_norm.weight"), head_dim, 1, 0.05, 1.0);
            } else {
                push_t(&format!("blk.{l}.attn_qkv.weight"), hidden, conv_ch, 0.12, 0.0);
                push_t(&format!("blk.{l}.attn_gate.weight"), hidden, v_dim, 0.12, 0.0);
                push_t(&format!("blk.{l}.ssm_alpha.weight"), hidden, v_heads, 0.12, 0.0);
                push_t(&format!("blk.{l}.ssm_beta.weight"), hidden, v_heads, 0.12, 0.0);
                push_t(&format!("blk.{l}.ssm_out.weight"), v_dim, hidden, 0.12, 0.0);
                push_t(&format!("blk.{l}.ssm_conv1d.weight"), 4, conv_ch, 0.15, 0.0);
                push_t(&format!("blk.{l}.ssm_dt.bias"), v_heads, 1, 0.1, 0.05);
                push_t(&format!("blk.{l}.ssm_a"), v_heads, 1, 0.05, -0.15);
                push_t(&format!("blk.{l}.ssm_norm.weight"), state_dim, 1, 0.05, 1.0);
            }
        }
        let gdn_dir = std::env::temp_dir().join(format!(
            "danlu_metal_batch_gdn_{}",
            std::process::id()
        ));
        if gdn_dir.exists() {
            std::fs::remove_dir_all(&gdn_dir).unwrap();
        }
        std::fs::create_dir_all(&gdn_dir).unwrap();
        let gdn_gguf = gdn_dir.join("model.gguf");
        let gg_refs: Vec<(&str, danlu_quant::GgmlType, &[u64], &[u8])> = f32_tensors
            .iter()
            .map(|(n, s, vals)| {
                let bytes = unsafe {
                    std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), vals.len() * 4)
                };
                (n.as_str(), danlu_quant::GgmlType::F32, s.as_slice(), bytes)
            })
            .collect();
        write_gguf_file(&gdn_gguf, &kv, &gg_refs).unwrap();
        let gg_arch = GgufArchive::open(&gdn_gguf).unwrap();
        let gdn_cfg = gg_arch.model_config().expect("qwen35 config").clone();
        let gdn_opts = UnifiedOptions {
            quant: UnifiedQuantPref::Bf16,
            kv_cache: UnifiedKvCacheMode::Bf16,
            max_slots: 4,
            max_seq_len: 128,
            ..UnifiedOptions::default()
        };
        let mut gdn_batch =
            UnifiedMetalEngine::open_from_source(&gg_arch, gdn_cfg.clone(), gdn_opts.clone()).unwrap();
        let mut gdn_ref = UnifiedMetalEngine::open_from_source(&gg_arch, gdn_cfg, gdn_opts).unwrap();
        std::fs::remove_dir_all(&gdn_dir).unwrap();

        let g_prompts: [&[u32]; 3] = [&[5, 9, 13, 21, 34], &[7, 14, 28], &[42, 17, 8, 91, 2, 11]];
        let mut g_ref_seqs = Vec::with_capacity(3);
        for p in g_prompts {
            gdn_ref.reset_slot(0).unwrap();
            let mut cur = gdn_ref.prefill_greedy(0, p).unwrap();
            let mut seq = vec![cur];
            for _ in 0..5 {
                cur = gdn_ref.decode_step_greedy(0, cur).unwrap();
                seq.push(cur);
            }
            g_ref_seqs.push(seq);
        }

        let r0 = gdn_batch.prefill_prepare_range(0, g_prompts[0]).unwrap();
        let r1 = gdn_batch.prefill_prepare_range(1, g_prompts[1]).unwrap();
        let r2 = gdn_batch.prefill_prepare_range(2, g_prompts[2]).unwrap();
        assert_eq!((r0, r1, r2), (0, 0, 0));
        let h0 = gdn_batch.prefill_slice_hidden(0, g_prompts[0], 0, g_prompts[0].len()).unwrap();
        let t0 = gdn_batch.finish_prefill_greedy(h0).unwrap();
        let h1 = gdn_batch.prefill_slice_hidden(1, g_prompts[1], 0, g_prompts[1].len()).unwrap();
        let t1 = gdn_batch.finish_prefill_greedy(h1).unwrap();
        let h2 = gdn_batch.prefill_slice_hidden(2, g_prompts[2], 0, g_prompts[2].len()).unwrap();
        let t2 = gdn_batch.finish_prefill_greedy(h2).unwrap();
        assert_eq!([t0, t1, t2], [g_ref_seqs[0][0], g_ref_seqs[1][0], g_ref_seqs[2][0]]);

        let mut cur_g = vec![(0usize, t0), (1usize, t1), (2usize, t2)];
        for step in 0..5 {
            let nexts = gdn_batch.decode_batch_greedy(&cur_g).unwrap();
            for (si, &nt) in nexts.iter().enumerate() {
                assert_eq!(nt, g_ref_seqs[si][step + 1], "gdn batch mismatch step={step} slot={si}");
                cur_g[si].1 = nt;
            }
        }
    }

    #[test]
    fn qwen35_gdn_suffix_spec_matches_plain_greedy_exact_tokens() {
        if probe_metal_device(0).is_none() {
            return;
        }
        let hidden = 64u64;
        let inter = 128u64;
        let vocab = 256u64;
        let num_heads = 4u64;
        let num_kv_heads = 2u64;
        let head_dim = 32u64;
        let qk_heads = 2u64;
        let v_heads = 4u64;
        let state_dim = 16u64;
        let conv_ch = (2 * qk_heads + v_heads) * state_dim;
        let v_dim = v_heads * state_dim;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        let kv = vec![
            ("general.architecture", GgufMetaValue::String("qwen35".into())),
            ("qwen35.block_count", GgufMetaValue::U32(4)),
            ("qwen35.embedding_length", GgufMetaValue::U32(hidden as u32)),
            ("qwen35.feed_forward_length", GgufMetaValue::U32(inter as u32)),
            ("qwen35.attention.head_count", GgufMetaValue::U32(num_heads as u32)),
            ("qwen35.attention.head_count_kv", GgufMetaValue::U32(num_kv_heads as u32)),
            ("qwen35.attention.key_length", GgufMetaValue::U32(head_dim as u32)),
            ("qwen35.rope.dimension_count", GgufMetaValue::U32(8)),
            ("qwen35.rope.freq_base", GgufMetaValue::F32(10_000.0)),
            ("qwen35.attention.layer_norm_rms_epsilon", GgufMetaValue::F32(1e-6)),
            ("qwen35.full_attention_interval", GgufMetaValue::U32(4)),
            ("qwen35.ssm.conv_kernel", GgufMetaValue::U32(4)),
            ("qwen35.ssm.state_size", GgufMetaValue::U32(state_dim as u32)),
            ("qwen35.ssm.group_count", GgufMetaValue::U32(qk_heads as u32)),
            ("qwen35.ssm.time_step_rank", GgufMetaValue::U32(v_heads as u32)),
            ("qwen35.vocab_size", GgufMetaValue::U32(vocab as u32)),
        ];
        let mut seed = 0x5135_59EC_ABCD_0003u64;
        let mut f32_tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        let mut push_t = |name: &str, ne0: u64, ne1: u64, scale: f32, bias: f32| {
            let shape = if ne1 == 1 { vec![ne0] } else { vec![ne0, ne1] };
            let vals = det_f32_vec((ne0 * ne1) as usize, &mut seed, scale, bias);
            f32_tensors.push((name.to_string(), shape, vals));
        };
        push_t("token_embd.weight", hidden, vocab, 0.25, 0.0);
        push_t("output_norm.weight", hidden, 1, 0.05, 1.0);
        push_t("output.weight", hidden, vocab, 0.2, 0.0);
        for l in 0..4 {
            push_t(&format!("blk.{l}.attn_norm.weight"), hidden, 1, 0.05, 1.0);
            push_t(&format!("blk.{l}.ffn_norm.weight"), hidden, 1, 0.05, 1.0);
            push_t(&format!("blk.{l}.ffn_gate.weight"), hidden, inter, 0.12, 0.0);
            push_t(&format!("blk.{l}.ffn_up.weight"), hidden, inter, 0.12, 0.0);
            push_t(&format!("blk.{l}.ffn_down.weight"), inter, hidden, 0.12, 0.0);
            if l == 3 {
                push_t(&format!("blk.{l}.attn_q.weight"), hidden, q_dim * 2, 0.12, 0.0);
                push_t(&format!("blk.{l}.attn_k.weight"), hidden, kv_dim, 0.12, 0.0);
                push_t(&format!("blk.{l}.attn_v.weight"), hidden, kv_dim, 0.12, 0.0);
                push_t(&format!("blk.{l}.attn_output.weight"), q_dim, hidden, 0.12, 0.0);
                push_t(&format!("blk.{l}.attn_q_norm.weight"), head_dim, 1, 0.05, 1.0);
                push_t(&format!("blk.{l}.attn_k_norm.weight"), head_dim, 1, 0.05, 1.0);
            } else {
                push_t(&format!("blk.{l}.attn_qkv.weight"), hidden, conv_ch, 0.12, 0.0);
                push_t(&format!("blk.{l}.attn_gate.weight"), hidden, v_dim, 0.12, 0.0);
                push_t(&format!("blk.{l}.ssm_alpha.weight"), hidden, v_heads, 0.12, 0.0);
                push_t(&format!("blk.{l}.ssm_beta.weight"), hidden, v_heads, 0.12, 0.0);
                push_t(&format!("blk.{l}.ssm_out.weight"), v_dim, hidden, 0.12, 0.0);
                push_t(&format!("blk.{l}.ssm_conv1d.weight"), 4, conv_ch, 0.15, 0.0);
                push_t(&format!("blk.{l}.ssm_dt.bias"), v_heads, 1, 0.1, 0.05);
                push_t(&format!("blk.{l}.ssm_a"), v_heads, 1, 0.05, -0.15);
                push_t(&format!("blk.{l}.ssm_norm.weight"), state_dim, 1, 0.05, 1.0);
            }
        }
        let gdn_dir = std::env::temp_dir().join(format!(
            "danlu_metal_gdn_spec_{}",
            std::process::id()
        ));
        if gdn_dir.exists() {
            std::fs::remove_dir_all(&gdn_dir).unwrap();
        }
        std::fs::create_dir_all(&gdn_dir).unwrap();
        let gdn_gguf = gdn_dir.join("model.gguf");
        let gg_refs: Vec<(&str, GgmlType, &[u64], &[u8])> = f32_tensors
            .iter()
            .map(|(n, s, vals)| {
                let bytes = unsafe {
                    std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), vals.len() * 4)
                };
                (n.as_str(), GgmlType::F32, s.as_slice(), bytes)
            })
            .collect();
        write_gguf_file(&gdn_gguf, &kv, &gg_refs).unwrap();
        let gg_arch = GgufArchive::open(&gdn_gguf).unwrap();
        let gdn_cfg = gg_arch.model_config().expect("qwen35 config").clone();
        let gdn_opts = UnifiedOptions {
            quant: UnifiedQuantPref::Bf16,
            kv_cache: UnifiedKvCacheMode::Bf16,
            max_slots: 1,
            max_seq_len: 128,
            ..UnifiedOptions::default()
        };
        let mut engine = UnifiedMetalEngine::open_from_source(&gg_arch, gdn_cfg, gdn_opts).unwrap();
        std::fs::remove_dir_all(&gdn_dir).unwrap();

        let prompt = [1u32, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
        let greedy = SamplingParams::default();

        engine.reset_slot(0).unwrap();
        engine.set_spec_enabled(false);
        let (plain_toks, _) = engine
            .generate_stream(0, &prompt, 20, false, &greedy, None, None, |_| true)
            .unwrap();

        engine.reset_slot(0).unwrap();
        engine.set_spec_enabled(true);
        let (spec_toks, _) = engine
            .generate_stream(0, &prompt, 20, false, &greedy, None, None, |_| true)
            .unwrap();

        assert_eq!(plain_toks.len(), 20);
        assert_eq!(spec_toks, plain_toks);

        // Explicitly verify batched GDN verify + snapshot/restore rollback parity.
        let verify_batch = [1u32, 11, 22, 33, 44, 55];
        engine.reset_slot(0).unwrap();
        let snap = engine.gdn_pool.alloc_slot_snapshot(&engine.ctx, 0).unwrap();
        engine.gdn_pool.snapshot_slot(0, &snap).unwrap();
        let batched = engine.verify_tokens_greedy(0, &verify_batch).unwrap();
        engine.gdn_pool.restore_slot(0, &snap).unwrap();
        engine.rewind_slot(0, 0).unwrap();

        let mut step_by_step = Vec::with_capacity(verify_batch.len());
        for &tok in &verify_batch {
            step_by_step.push(engine.decode_step_greedy(0, tok).unwrap());
        }
        assert_eq!(batched, step_by_step);
    }

    #[test]
    fn unified_gdn_dflash2_spec_matches_plain_greedy() {
        if probe_metal_device(0).is_none() {
            return;
        }
        let hidden = 64u64;
        let inter = 128u64;
        let vocab = 256u64;
        let num_heads = 4u64;
        let num_kv_heads = 2u64;
        let head_dim = 32u64;
        let qk_heads = 2u64;
        let v_heads = 4u64;
        let state_dim = 16u64;
        let conv_ch = (2 * qk_heads + v_heads) * state_dim;
        let v_dim = v_heads * state_dim;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        let kv = vec![
            ("general.architecture", GgufMetaValue::String("qwen35".into())),
            ("qwen35.block_count", GgufMetaValue::U32(4)),
            ("qwen35.embedding_length", GgufMetaValue::U32(hidden as u32)),
            ("qwen35.feed_forward_length", GgufMetaValue::U32(inter as u32)),
            ("qwen35.attention.head_count", GgufMetaValue::U32(num_heads as u32)),
            ("qwen35.attention.head_count_kv", GgufMetaValue::U32(num_kv_heads as u32)),
            ("qwen35.attention.key_length", GgufMetaValue::U32(head_dim as u32)),
            ("qwen35.rope.dimension_count", GgufMetaValue::U32(8)),
            ("qwen35.rope.freq_base", GgufMetaValue::F32(10_000.0)),
            ("qwen35.attention.layer_norm_rms_epsilon", GgufMetaValue::F32(1e-6)),
            ("qwen35.full_attention_interval", GgufMetaValue::U32(4)),
            ("qwen35.ssm.conv_kernel", GgufMetaValue::U32(4)),
            ("qwen35.ssm.state_size", GgufMetaValue::U32(state_dim as u32)),
            ("qwen35.ssm.group_count", GgufMetaValue::U32(qk_heads as u32)),
            ("qwen35.ssm.time_step_rank", GgufMetaValue::U32(v_heads as u32)),
            ("qwen35.vocab_size", GgufMetaValue::U32(vocab as u32)),
        ];
        let mut seed = 0x5135_DF1A_0001u64;
        let mut f32_tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        let mut push_t = |name: &str, ne0: u64, ne1: u64, scale: f32, bias: f32| {
            let shape = if ne1 == 1 { vec![ne0] } else { vec![ne0, ne1] };
            let vals = det_f32_vec((ne0 * ne1) as usize, &mut seed, scale, bias);
            f32_tensors.push((name.to_string(), shape, vals));
        };
        push_t("token_embd.weight", hidden, vocab, 0.25, 0.0);
        push_t("output_norm.weight", hidden, 1, 0.05, 1.0);
        push_t("output.weight", hidden, vocab, 0.5, 0.0);
        for l in 0..4 {
            push_t(&format!("blk.{l}.attn_norm.weight"), hidden, 1, 0.05, 1.0);
            push_t(&format!("blk.{l}.ffn_norm.weight"), hidden, 1, 0.05, 1.0);
            push_t(&format!("blk.{l}.ffn_gate.weight"), hidden, inter, 0.12, 0.0);
            push_t(&format!("blk.{l}.ffn_up.weight"), hidden, inter, 0.12, 0.0);
            push_t(&format!("blk.{l}.ffn_down.weight"), inter, hidden, 0.12, 0.0);
            if l == 3 {
                push_t(&format!("blk.{l}.attn_q.weight"), hidden, q_dim * 2, 0.12, 0.0);
                push_t(&format!("blk.{l}.attn_k.weight"), hidden, kv_dim, 0.12, 0.0);
                push_t(&format!("blk.{l}.attn_v.weight"), hidden, kv_dim, 0.12, 0.0);
                push_t(&format!("blk.{l}.attn_output.weight"), q_dim, hidden, 0.12, 0.0);
                push_t(&format!("blk.{l}.attn_q_norm.weight"), head_dim, 1, 0.05, 1.0);
                push_t(&format!("blk.{l}.attn_k_norm.weight"), head_dim, 1, 0.05, 1.0);
            } else {
                push_t(&format!("blk.{l}.attn_qkv.weight"), hidden, conv_ch, 0.12, 0.0);
                push_t(&format!("blk.{l}.attn_gate.weight"), hidden, v_dim, 0.12, 0.0);
                push_t(&format!("blk.{l}.ssm_alpha.weight"), hidden, v_heads, 0.12, 0.0);
                push_t(&format!("blk.{l}.ssm_beta.weight"), hidden, v_heads, 0.12, 0.0);
                push_t(&format!("blk.{l}.ssm_out.weight"), v_dim, hidden, 0.12, 0.0);
                push_t(&format!("blk.{l}.ssm_conv1d.weight"), 4, conv_ch, 0.15, 0.0);
                push_t(&format!("blk.{l}.ssm_dt.bias"), v_heads, 1, 0.1, 0.05);
                push_t(&format!("blk.{l}.ssm_a"), v_heads, 1, 0.05, -0.15);
                push_t(&format!("blk.{l}.ssm_norm.weight"), state_dim, 1, 0.05, 1.0);
            }
        }

        let df_hd = 16u64;
        let df_q_dim = num_heads * df_hd;
        let df_kv_dim = num_kv_heads * df_hd;
        let df_gs = 16u64;
        let df_groups = hidden / df_gs;
        let df_rank = 32u64;
        let df_layers_u32 = [1u32, 3u32];
        let df_kv = vec![
            ("general.architecture", GgufMetaValue::String("dflash".into())),
            ("dflash.block_count", GgufMetaValue::U32(1)),
            ("dflash.embedding_length", GgufMetaValue::U32(hidden as u32)),
            ("dflash.feed_forward_length", GgufMetaValue::U32(inter as u32)),
            ("dflash.attention.head_count", GgufMetaValue::U32(num_heads as u32)),
            ("dflash.attention.head_count_kv", GgufMetaValue::U32(num_kv_heads as u32)),
            ("dflash.attention.key_length", GgufMetaValue::U32(df_hd as u32)),
            ("dflash.attention.value_length", GgufMetaValue::U32(df_hd as u32)),
            ("dflash.rope.freq_base", GgufMetaValue::F32(10_000.0)),
            ("dflash.attention.layer_norm_rms_epsilon", GgufMetaValue::F32(1e-6)),
            ("dflash.attention.causal", GgufMetaValue::Bool(false)),
            ("dflash.attention.sliding_window", GgufMetaValue::U32(64)),
            ("dflash.block_size", GgufMetaValue::U32(4)),
            ("dflash.conv_group_size", GgufMetaValue::U32(df_gs as u32)),
            ("dflash.selector_rank", GgufMetaValue::U32(df_rank as u32)),
            ("dflash.selector_top_k", GgufMetaValue::U32(4)),
            ("dflash.target_layers", GgufMetaValue::U32Array(df_layers_u32.to_vec())),
            ("tokenizer.ggml.mask_token_id", GgufMetaValue::U32(63)),
        ];
        let mut df_tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        let mut push_df = |name: &str, shape: Vec<u64>, scale: f32, bias: f32| {
            let len: usize = shape.iter().map(|&d| d as usize).product();
            let vals = det_f32_vec(len, &mut seed, scale, bias);
            df_tensors.push((name.to_string(), shape, vals));
        };
        push_df("fc.weight", vec![hidden * 2, hidden], 0.1, 0.0);
        push_df("enc.output_norm.weight", vec![hidden], 0.05, 1.0);
        push_df("output_norm.weight", vec![hidden], 0.05, 1.0);
        push_df("selector_hidden.weight", vec![hidden, df_rank], 0.1, 0.0);
        push_df("selector_predecessor.weight", vec![df_rank, vocab], 0.1, 0.0);
        push_df("selector_successor.weight", vec![df_rank, vocab], 0.1, 0.0);
        push_df("blk.0.attn_norm.weight", vec![hidden], 0.05, 1.0);
        push_df("blk.0.ffn_norm.weight", vec![hidden], 0.05, 1.0);
        push_df("blk.0.attn_q.weight", vec![hidden, df_q_dim], 0.12, 0.0);
        push_df("blk.0.attn_k.weight", vec![hidden, df_kv_dim], 0.12, 0.0);
        push_df("blk.0.attn_v.weight", vec![hidden, df_kv_dim], 0.12, 0.0);
        push_df("blk.0.attn_output.weight", vec![df_q_dim, hidden], 0.12, 0.0);
        push_df("blk.0.attn_q_norm.weight", vec![df_hd], 0.05, 1.0);
        push_df("blk.0.attn_k_norm.weight", vec![df_hd], 0.05, 1.0);
        push_df("blk.0.attn_conv_base", vec![hidden, 2, 2], 0.05, 0.5);
        push_df("blk.0.attn_conv_proj.weight", vec![hidden, 4 * df_groups], 0.1, 0.0);
        push_df("blk.0.ffn_gate.weight", vec![hidden, inter], 0.12, 0.0);
        push_df("blk.0.ffn_up.weight", vec![hidden, inter], 0.12, 0.0);
        push_df("blk.0.ffn_down.weight", vec![inter, hidden], 0.12, 0.0);
        push_df("blk.0.ffn_conv_base", vec![hidden, 2, 2], 0.05, 0.5);
        push_df("blk.0.ffn_conv_proj.weight", vec![hidden, 4 * df_groups], 0.1, 0.0);

        let dir = std::env::temp_dir().join(format!(
            "danlu_metal_gdn_dflash2_{}",
            std::process::id()
        ));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).unwrap();
        }
        std::fs::create_dir_all(&dir).unwrap();
        let target_gguf = dir.join("model.gguf");
        let df_gguf = dir.join("dflash.gguf");
        let gg_refs: Vec<(&str, GgmlType, &[u64], &[u8])> = f32_tensors
            .iter()
            .map(|(n, s, vals)| {
                let bytes = unsafe {
                    std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), vals.len() * 4)
                };
                (n.as_str(), GgmlType::F32, s.as_slice(), bytes)
            })
            .collect();
        write_gguf_file(&target_gguf, &kv, &gg_refs).unwrap();
        let df_refs: Vec<(&str, GgmlType, &[u64], &[u8])> = df_tensors
            .iter()
            .map(|(n, s, vals)| {
                let bytes = unsafe {
                    std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), vals.len() * 4)
                };
                (n.as_str(), GgmlType::F32, s.as_slice(), bytes)
            })
            .collect();
        write_gguf_file(&df_gguf, &df_kv, &df_refs).unwrap();

        let gg_arch = GgufArchive::open(&target_gguf).unwrap();
        let gdn_cfg = gg_arch.model_config().expect("qwen35 config").clone();
        let gdn_opts = UnifiedOptions {
            quant: UnifiedQuantPref::Bf16,
            kv_cache: UnifiedKvCacheMode::Bf16,
            max_slots: 1,
            max_seq_len: 128,
            dflash_dir: Some(df_gguf),
            ..UnifiedOptions::default()
        };
        let mut engine = UnifiedMetalEngine::open_from_source(&gg_arch, gdn_cfg, gdn_opts).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(engine.dflash.is_some());

        let prompt = [2u32, 7, 13, 19, 23, 29];
        let greedy = SamplingParams::default();

        engine.reset_slot(0).unwrap();
        engine.set_spec_enabled(false);
        let (plain_toks, _) = engine
            .generate_stream(0, &prompt, 18, false, &greedy, None, None, |_| true)
            .unwrap();
        assert_eq!(
            engine.dflash.as_ref().unwrap().kv_len(),
            engine.slot_seq_len(0).unwrap()
        );

        engine.reset_slot(0).unwrap();
        engine.set_spec_enabled(true);
        let (spec_toks, _) = engine
            .generate_stream(0, &prompt, 18, false, &greedy, None, None, |_| true)
            .unwrap();
        assert_eq!(
            engine.dflash.as_ref().unwrap().kv_len(),
            engine.slot_seq_len(0).unwrap()
        );

        assert_eq!(plain_toks.len(), 18);
        assert_eq!(spec_toks, plain_toks);
    }

    #[test]
    fn moe_route_sigmoid_bias_scale_matches_cpu_oracle() {
        if probe_metal_device(0).is_none() {
            return;
        }
        let ctx = MetalContext::open(0).unwrap();
        let kernels = MetalKernels::compile_and_load(&ctx).unwrap();
        let t_count = 3usize;
        let ne = 16usize;
        let top_k = 4usize;
        let h_dim = 8usize;
        let scale_factor = 1.8f32;
        let mut seed = 0xD33B_516A_0001u64;
        let logits = det_f32_vec(t_count * ne, &mut seed, 4.0, 0.0);
        let bias = det_f32_vec(ne, &mut seed, 0.8, 9.0);
        let x_bf16 = vec![half::bf16::from_f32(0.0).to_bits(); t_count * h_dim];

        let mut exp_ids = Vec::with_capacity(t_count * top_k);
        let mut exp_weights = Vec::with_capacity(t_count * top_k);
        for t in 0..t_count {
            let row = &logits[t * ne..(t + 1) * ne];
            let probs: Vec<f32> = row.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
            let mut order: Vec<(usize, f32)> = probs
                .iter()
                .enumerate()
                .map(|(i, &p)| (i, p + bias[i]))
                .collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let picked = &order[..top_k];
            let sum_p: f32 = picked.iter().map(|&(i, _)| probs[i]).sum();
            let scale = scale_factor / sum_p.max(1e-20);
            for &(idx, _) in picked {
                exp_ids.push(idx as u32);
                exp_weights.push(probs[idx] * scale);
            }
        }

        let logits_dev = ctx.upload_pod(&logits).unwrap();
        let x_dev = ctx.upload_pod(&x_bf16).unwrap();
        let dummy = ctx.alloc_zeroed(16).unwrap();
        let bias_dev = ctx.upload_pod(&bias).unwrap();
        let out_ids_dev = ctx.alloc_zeroed(t_count * top_k * 4).unwrap();
        let out_weights_dev = ctx.alloc_zeroed(t_count * top_k * 4).unwrap();
        let out_shared_dev = ctx.alloc_zeroed(t_count * 4).unwrap();
        let params = MslMoeRouteParams {
            t_count: t_count as u32,
            num_experts: ne as u32,
            top_k: top_k as u32,
            h_dim: h_dim as u32,
            norm_topk_prob: 1,
            has_shared_gate: 0,
        };
        let has_bias = 1u32;
        let use_sigmoid = 1u32;

        let mut cmd = ctx.command_buffer().unwrap();
        {
            let mut enc = cmd.compute_encoder().unwrap();
            enc.set_pipeline(&kernels.moe_route_sigmoid_and_shared_gate);
            enc.set_buffer(0, &logits_dev, 0);
            enc.set_buffer(1, &x_dev, 0);
            enc.set_buffer(2, &dummy, 0);
            enc.set_buffer(3, &bias_dev, 0);
            enc.set_buffer(4, &out_ids_dev, 0);
            enc.set_buffer(5, &out_weights_dev, 0);
            enc.set_buffer(6, &out_shared_dev, 0);
            enc.set_bytes(7, &params);
            enc.set_bytes(8, &scale_factor);
            enc.set_bytes(9, &has_bias);
            enc.set_bytes(10, &use_sigmoid);
            enc.set_buffer(11, &dummy, 0);
            enc.set_bytes(12, &0u32);
            enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
            enc.end();
        }
        cmd.commit_and_wait().unwrap();

        let mut got_ids = vec![0u32; t_count * top_k];
        let mut got_weights = vec![0.0f32; t_count * top_k];
        out_ids_dev.read_pod(0, &mut got_ids).unwrap();
        out_weights_dev.read_pod(0, &mut got_weights).unwrap();
        assert_eq!(got_ids, exp_ids);
        for (i, (&got, &exp)) in got_weights.iter().zip(exp_weights.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-5,
                "weight[{i}] got={got} != exp={exp}"
            );
        }
    }

    #[test]
    fn deepseek2_leading_dense_mla_kb_transpose_and_sigmoid_moe_parity() {
        if probe_metal_device(0).is_none() {
            return;
        }
        let hidden = 64u64;
        let dense_inter = 128u64;
        let moe_inter = 48u64;
        let n_exp = 4u64;
        let top_k = 2u64;
        let n_heads = 2u64;
        let kv_lora = 64u64;
        let q_lora = 32u64;
        let d_nope = 32u64;
        let d_rope = 32u64;
        let d_v = 64u64;
        let vocab = 192u64;

        let kv = vec![
            ("general.architecture", GgufMetaValue::String("deepseek2".into())),
            ("deepseek2.embedding_length", GgufMetaValue::U32(hidden as u32)),
            ("deepseek2.feed_forward_length", GgufMetaValue::U32(dense_inter as u32)),
            ("deepseek2.block_count", GgufMetaValue::U32(2)),
            ("deepseek2.leading_dense_block_count", GgufMetaValue::U32(1)),
            ("deepseek2.attention.head_count", GgufMetaValue::U32(n_heads as u32)),
            ("deepseek2.attention.head_count_kv", GgufMetaValue::U32(1)),
            ("deepseek2.attention.key_length", GgufMetaValue::U32((kv_lora + d_rope) as u32)),
            ("deepseek2.attention.value_length", GgufMetaValue::U32(kv_lora as u32)),
            ("deepseek2.attention.q_lora_rank", GgufMetaValue::U32(q_lora as u32)),
            ("deepseek2.attention.kv_lora_rank", GgufMetaValue::U32(kv_lora as u32)),
            ("deepseek2.attention.key_length_mla", GgufMetaValue::U32((d_nope + d_rope) as u32)),
            ("deepseek2.attention.value_length_mla", GgufMetaValue::U32(d_v as u32)),
            ("deepseek2.rope.dimension_count", GgufMetaValue::U32(d_rope as u32)),
            ("deepseek2.rope.freq_base", GgufMetaValue::F32(1_000_000.0)),
            ("deepseek2.attention.layer_norm_rms_epsilon", GgufMetaValue::F32(1e-5)),
            ("deepseek2.expert_count", GgufMetaValue::U32(n_exp as u32)),
            ("deepseek2.expert_used_count", GgufMetaValue::U32(top_k as u32)),
            ("deepseek2.expert_feed_forward_length", GgufMetaValue::U32(moe_inter as u32)),
            ("deepseek2.expert_shared_count", GgufMetaValue::U32(1)),
            ("deepseek2.expert_gating_func", GgufMetaValue::U32(2)),
            ("deepseek2.expert_weights_scale", GgufMetaValue::F32(1.8)),
            ("deepseek2.expert_weights_norm", GgufMetaValue::Bool(true)),
            ("deepseek2.vocab_size", GgufMetaValue::U32(vocab as u32)),
        ];

        let mut raw_tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
        let mut seed = 0xD5_4700_0001u64;
        let push_f32 = |out: &mut Vec<(String, Vec<u64>, Vec<u8>)>,
                        seed: &mut u64,
                        name: String,
                        dims: Vec<u64>,
                        scale: f32,
                        bias: f32| {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let vals = det_f32_vec(n, seed, scale, bias);
            let mut bytes = Vec::with_capacity(n * 4);
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            out.push((name, dims, bytes));
        };

        push_f32(&mut raw_tensors, &mut seed, "token_embd.weight".into(), vec![hidden, vocab], 0.25, 0.0);
        push_f32(&mut raw_tensors, &mut seed, "output_norm.weight".into(), vec![hidden], 0.1, 1.0);
        push_f32(&mut raw_tensors, &mut seed, "output.weight".into(), vec![hidden, vocab], 0.25, 0.0);

        for l in 0..2 {
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_norm.weight"), vec![hidden], 0.1, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_norm.weight"), vec![hidden], 0.1, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_q_a.weight"), vec![hidden, q_lora], 0.2, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_q_a_norm.weight"), vec![q_lora], 0.1, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_q_b.weight"), vec![q_lora, n_heads * (d_nope + d_rope)], 0.2, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_kv_a_mqa.weight"), vec![hidden, kv_lora + d_rope], 0.2, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_kv_a_norm.weight"), vec![kv_lora], 0.1, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_k_b.weight"), vec![d_nope, kv_lora, n_heads], 0.2, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_v_b.weight"), vec![kv_lora, d_v, n_heads], 0.2, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_output.weight"), vec![n_heads * d_v, hidden], 0.2, 0.0);

            if l == 0 {
                push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_gate.weight"), vec![hidden, dense_inter], 0.2, 0.0);
                push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_up.weight"), vec![hidden, dense_inter], 0.2, 0.0);
                push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_down.weight"), vec![dense_inter, hidden], 0.2, 0.0);
            } else {
                push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_gate_inp.weight"), vec![hidden, n_exp], 0.3, 0.0);
                push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.exp_probs_b.bias"), vec![n_exp], 0.4, 9.0);
                push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_gate_exps.weight"), vec![hidden, moe_inter, n_exp], 0.2, 0.0);
                push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_up_exps.weight"), vec![hidden, moe_inter, n_exp], 0.2, 0.0);
                push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_down_exps.weight"), vec![moe_inter, hidden, n_exp], 0.2, 0.0);
                push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_gate_shexp.weight"), vec![hidden, moe_inter], 0.2, 0.0);
                push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_up_shexp.weight"), vec![hidden, moe_inter], 0.2, 0.0);
                push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_down_shexp.weight"), vec![moe_inter, hidden], 0.2, 0.0);
            }
        }

        let entries: Vec<(&str, GgmlType, &[u64], &[u8])> = raw_tensors
            .iter()
            .map(|(n, s, b)| (n.as_str(), GgmlType::F32, s.as_slice(), b.as_slice()))
            .collect();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_path = std::env::temp_dir().join(format!(
            "danlu_ds2_parity_{}_{}.gguf",
            std::process::id(),
            nanos
        ));
        write_gguf_file(&tmp_path, &kv, &entries).unwrap();
        let gguf = GgufArchive::open(&tmp_path).unwrap();
        std::fs::remove_file(&tmp_path).unwrap();

        let cfg = gguf.model_config().expect("deepseek2 config").clone();
        assert_eq!(cfg.leading_dense_layers, 1);
        assert!(cfg.moe_sigmoid_router);
        assert!((cfg.moe_routed_scaling_factor - 1.8).abs() < 1e-6);
        assert_eq!(cfg.mla.as_ref().unwrap().qk_nope_head_dim, 32);

        let opts = UnifiedOptions {
            quant: UnifiedQuantPref::Bf16,
            max_slots: 1,
            max_seq_len: 128,
            ..UnifiedOptions::default()
        };
        let mut engine = UnifiedMetalEngine::open_from_source(&gguf, cfg, opts).unwrap();
        assert!(matches!(engine.weights.layers[0].ffn, MetalFfnWeights::Dense { .. }));
        assert!(matches!(engine.weights.layers[1].ffn, MetalFfnWeights::Moe(_)));

        let verify_batch = [5u32, 19, 37, 83, 121];
        engine.reset_slot(0).unwrap();
        let batched = engine.verify_tokens_greedy(0, &verify_batch).unwrap();
        engine.reset_slot(0).unwrap();
        let mut step_by_step = Vec::with_capacity(verify_batch.len());
        for &tok in &verify_batch {
            step_by_step.push(engine.decode_step_greedy(0, tok).unwrap());
        }
        assert_eq!(batched, step_by_step);
    }

    #[test]
    fn gemma4_parallel_dense_moe_swa_global_parity() {
        if probe_metal_device(0).is_none() {
            return;
        }
        let hidden = 64u64;
        let dense_inter = 96u64;
        let moe_inter = 48u64;
        let n_exp = 4u64;
        let top_k = 2u64;
        let n_heads = 4u64;
        let swa_kv_heads = 2u64;
        let glob_kv_heads = 1u64;
        let swa_hd = 32u64;
        let glob_hd = 64u64;
        let vocab = 192u64;

        let kv = vec![
            ("general.architecture", GgufMetaValue::String("gemma4".into())),
            ("gemma4.embedding_length", GgufMetaValue::U32(hidden as u32)),
            ("gemma4.feed_forward_length", GgufMetaValue::U32(dense_inter as u32)),
            ("gemma4.block_count", GgufMetaValue::U32(2)),
            ("gemma4.attention.head_count", GgufMetaValue::U32(n_heads as u32)),
            ("gemma4.attention.head_count_kv", GgufMetaValue::U32Array(vec![swa_kv_heads as u32, glob_kv_heads as u32])),
            ("gemma4.attention.sliding_window_pattern", GgufMetaValue::BoolArray(vec![true, false])),
            ("gemma4.attention.sliding_window", GgufMetaValue::U32(64)),
            ("gemma4.attention.key_length", GgufMetaValue::U32(glob_hd as u32)),
            ("gemma4.attention.value_length", GgufMetaValue::U32(glob_hd as u32)),
            ("gemma4.attention.key_length_swa", GgufMetaValue::U32(swa_hd as u32)),
            ("gemma4.attention.value_length_swa", GgufMetaValue::U32(swa_hd as u32)),
            ("gemma4.rope.dimension_count", GgufMetaValue::U32(glob_hd as u32)),
            ("gemma4.rope.dimension_count_swa", GgufMetaValue::U32(swa_hd as u32)),
            ("gemma4.rope.freq_base", GgufMetaValue::F32(1_000_000.0)),
            ("gemma4.rope.freq_base_swa", GgufMetaValue::F32(10_000.0)),
            ("gemma4.attention.layer_norm_rms_epsilon", GgufMetaValue::F32(1e-6)),
            ("gemma4.expert_count", GgufMetaValue::U32(n_exp as u32)),
            ("gemma4.expert_used_count", GgufMetaValue::U32(top_k as u32)),
            ("gemma4.expert_feed_forward_length", GgufMetaValue::U32(moe_inter as u32)),
            ("gemma4.final_logit_softcapping", GgufMetaValue::F32(30.0)),
            ("gemma4.vocab_size", GgufMetaValue::U32(vocab as u32)),
        ];

        let mut raw_tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
        let mut seed = 0x6E44_A400_0001u64;
        let push_vals = |out: &mut Vec<(String, Vec<u64>, Vec<u8>)>,
                         name: String,
                         dims: Vec<u64>,
                         vals: Vec<f32>| {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            out.push((name, dims, bytes));
        };
        let push_f32 = |out: &mut Vec<(String, Vec<u64>, Vec<u8>)>,
                        seed: &mut u64,
                        name: String,
                        dims: Vec<u64>,
                        scale: f32,
                        bias: f32| {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            push_vals(out, name, dims, det_f32_vec(n, seed, scale, bias));
        };

        push_f32(&mut raw_tensors, &mut seed, "token_embd.weight".into(), vec![hidden, vocab], 0.25, 0.0);
        push_f32(&mut raw_tensors, &mut seed, "output_norm.weight".into(), vec![hidden], 0.1, 1.0);
        let rope_freqs: Vec<f32> = (0..(glob_hd / 2)).map(|i| if i < 8 { 1.0 } else { 1e30 }).collect();
        push_vals(&mut raw_tensors, "rope_freqs.weight".into(), vec![glob_hd / 2], rope_freqs);

        for l in 0..2 {
            let is_swa = l == 0;
            let hd = if is_swa { swa_hd } else { glob_hd };
            let kvh = if is_swa { swa_kv_heads } else { glob_kv_heads };
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_norm.weight"), vec![hidden], 0.1, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.post_attention_norm.weight"), vec![hidden], 0.1, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_q.weight"), vec![hidden, n_heads * hd], 0.2, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_k.weight"), vec![hidden, kvh * hd], 0.2, 0.0);
            if is_swa {
                push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_v.weight"), vec![hidden, kvh * hd], 0.2, 0.0);
            }
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_output.weight"), vec![n_heads * hd, hidden], 0.2, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_q_norm.weight"), vec![hd], 0.1, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_k_norm.weight"), vec![hd], 0.1, 1.0);

            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_norm.weight"), vec![hidden], 0.1, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_gate.weight"), vec![hidden, dense_inter], 0.2, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_up.weight"), vec![hidden, dense_inter], 0.2, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_down.weight"), vec![dense_inter, hidden], 0.2, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.post_ffw_norm_1.weight"), vec![hidden], 0.1, 1.0);

            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.pre_ffw_norm_2.weight"), vec![hidden], 0.1, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_gate_inp.weight"), vec![hidden, n_exp], 0.3, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_gate_inp.scale"), vec![hidden], 0.2, 8.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_gate_up_exps.weight"), vec![hidden, 2 * moe_inter, n_exp], 0.2, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_down_exps.weight"), vec![moe_inter, hidden, n_exp], 0.2, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_down_exps.scale"), vec![n_exp], 0.2, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.post_ffw_norm_2.weight"), vec![hidden], 0.1, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.post_ffw_norm.weight"), vec![hidden], 0.1, 1.0);
            push_vals(&mut raw_tensors, format!("blk.{l}.layer_output_scale.weight"), vec![1], vec![0.25]);
        }

        let entries: Vec<(&str, GgmlType, &[u64], &[u8])> = raw_tensors
            .iter()
            .map(|(n, s, b)| (n.as_str(), GgmlType::F32, s.as_slice(), b.as_slice()))
            .collect();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_path = std::env::temp_dir().join(format!(
            "danlu_gemma4_parity_{}_{}.gguf",
            std::process::id(),
            nanos
        ));
        write_gguf_file(&tmp_path, &kv, &entries).unwrap();
        let gguf = GgufArchive::open(&tmp_path).unwrap();
        std::fs::remove_file(&tmp_path).unwrap();

        let cfg = gguf.model_config().expect("gemma4 config").clone();
        assert!(cfg.parallel_dense_and_moe);
        assert!(cfg.tie_word_embeddings);
        assert_eq!(cfg.num_kv_heads, swa_kv_heads as u32);
        assert_eq!(cfg.num_global_kv_heads, Some(glob_kv_heads as u32));

        let opts = UnifiedOptions {
            quant: UnifiedQuantPref::Bf16,
            max_slots: 1,
            max_seq_len: 128,
            ..UnifiedOptions::default()
        };
        let mut engine = UnifiedMetalEngine::open_from_source(&gguf, cfg, opts).unwrap();
        assert!(matches!(
            engine.weights.layers[0].ffn,
            MetalFfnWeights::ParallelDenseAndMoe { .. }
        ));

        let verify_batch = [5u32, 19, 37, 83, 121];
        engine.reset_slot(0).unwrap();
        let batched = engine.verify_tokens_greedy(0, &verify_batch).unwrap();
        engine.reset_slot(0).unwrap();
        let mut step_by_step = Vec::with_capacity(verify_batch.len());
        for &tok in &verify_batch {
            step_by_step.push(engine.decode_step_greedy(0, tok).unwrap());
        }
        assert_eq!(batched, step_by_step);
    }

    #[test]
    fn metal_voi_tree_temp_sampling_and_ceiling_report_parity() {
        if probe_metal_device(0).is_none() {
            return;
        }
        let cfg = ModelConfig::tiny_dense();
        let gguf_path = std::env::temp_dir().join(format!(
            "danlu_metal_voi_temp_{}.gguf",
            std::process::id()
        ));
        crate::engine::write_synthetic_gguf(&gguf_path, &cfg, 808).unwrap();
        let gguf = GgufArchive::open(&gguf_path).unwrap();
        std::fs::remove_file(&gguf_path).unwrap();

        let opts = UnifiedOptions {
            quant: UnifiedQuantPref::Bf16,
            max_slots: 1,
            max_seq_len: 128,
            ..UnifiedOptions::default()
        };
        let mut engine = UnifiedMetalEngine::open_from_source(&gguf, cfg.clone(), opts).unwrap();
        assert!(engine.active_bytes_per_token() > 0);
        engine.set_spec_enabled(true);

        let prompt: Vec<u32> = [3u32, 11, 29, 47]
            .iter()
            .copied()
            .cycle()
            .take(16)
            .collect();
        let sampling = SamplingParams {
            temperature: 0.7,
            seed: 0x1234_5678,
            ..SamplingParams::default()
        };

        let (toks_a, _) = engine
            .generate_stream(0, &prompt, 16, false, &sampling, None, None, |_| true)
            .unwrap();
        let report_a = engine
            .ceiling_report()
            .expect("VOI spec round should produce BayesianCeilingReport");
        assert!(report_a.rounds > 0);
        assert!(report_a.live_tok_per_s > 0.0);

        engine.reset_slot(0).unwrap();
        let (toks_b, _) = engine
            .generate_stream(0, &prompt, 16, false, &sampling, None, None, |_| true)
            .unwrap();
        assert_eq!(toks_a.len(), 16);
        assert_eq!(toks_a, toks_b);
        for &tok in &toks_a {
            assert!(tok < cfg.vocab_size);
        }
    }

    #[test]
    fn metal_gguf_mixed_moe_q4k_iq4nl_verify_parity() {
        use danlu_quant::blocks::{BlockIq4Nl, BlockQ4K};

        if probe_metal_device(0).is_none() {
            return;
        }
        let hidden = 256u64;
        let moe_inter = 128u64;
        let n_exp = 4u64;
        let top_k = 2u64;
        let n_heads = 4u64;
        let kv_heads = 2u64;
        let hd = 64u64;
        let vocab = 128u64;

        let kv = vec![
            ("general.architecture", GgufMetaValue::String("qwen3moe".into())),
            ("qwen3moe.embedding_length", GgufMetaValue::U32(hidden as u32)),
            ("qwen3moe.feed_forward_length", GgufMetaValue::U32(moe_inter as u32)),
            ("qwen3moe.block_count", GgufMetaValue::U32(1)),
            ("qwen3moe.attention.head_count", GgufMetaValue::U32(n_heads as u32)),
            ("qwen3moe.attention.head_count_kv", GgufMetaValue::U32(kv_heads as u32)),
            ("qwen3moe.attention.key_length", GgufMetaValue::U32(hd as u32)),
            ("qwen3moe.attention.value_length", GgufMetaValue::U32(hd as u32)),
            ("qwen3moe.rope.dimension_count", GgufMetaValue::U32(hd as u32)),
            ("qwen3moe.rope.freq_base", GgufMetaValue::F32(1_000_000.0)),
            ("qwen3moe.attention.layer_norm_rms_epsilon", GgufMetaValue::F32(1e-6)),
            ("qwen3moe.expert_count", GgufMetaValue::U32(n_exp as u32)),
            ("qwen3moe.expert_used_count", GgufMetaValue::U32(top_k as u32)),
            ("qwen3moe.expert_feed_forward_length", GgufMetaValue::U32(moe_inter as u32)),
            ("qwen3moe.vocab_size", GgufMetaValue::U32(vocab as u32)),
        ];

        let mut raw_tensors: Vec<(String, GgmlType, Vec<u64>, Vec<u8>)> = Vec::new();
        let mut seed = 0x9988_7766_5544_3322u64;
        let mut q_seed = 0x5544_3322_1100_9988u64;
        let mut next_u8 = || -> u8 {
            q_seed = q_seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (q_seed >> 56) as u8
        };
        let push_f32 = |out: &mut Vec<(String, GgmlType, Vec<u64>, Vec<u8>)>,
                        seed: &mut u64,
                        name: String,
                        dims: Vec<u64>,
                        scale: f32,
                        bias: f32| {
            let len: usize = dims.iter().map(|&d| d as usize).product();
            let vals = det_f32_vec(len, seed, scale, bias);
            let mut bytes = Vec::with_capacity(len * 4);
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            out.push((name, GgmlType::F32, dims, bytes));
        };

        push_f32(&mut raw_tensors, &mut seed, "token_embd.weight".into(), vec![hidden, vocab], 0.3, 0.0);
        push_f32(&mut raw_tensors, &mut seed, "output_norm.weight".into(), vec![hidden], 0.1, 1.0);
        push_f32(&mut raw_tensors, &mut seed, "output.weight".into(), vec![hidden, vocab], 0.3, 0.0);
        push_f32(&mut raw_tensors, &mut seed, "blk.0.attn_norm.weight".into(), vec![hidden], 0.1, 1.0);
        push_f32(&mut raw_tensors, &mut seed, "blk.0.attn_q.weight".into(), vec![hidden, n_heads * hd], 0.2, 0.0);
        push_f32(&mut raw_tensors, &mut seed, "blk.0.attn_k.weight".into(), vec![hidden, kv_heads * hd], 0.2, 0.0);
        push_f32(&mut raw_tensors, &mut seed, "blk.0.attn_v.weight".into(), vec![hidden, kv_heads * hd], 0.2, 0.0);
        push_f32(&mut raw_tensors, &mut seed, "blk.0.attn_output.weight".into(), vec![n_heads * hd, hidden], 0.2, 0.0);
        push_f32(&mut raw_tensors, &mut seed, "blk.0.attn_q_norm.weight".into(), vec![hd], 0.1, 1.0);
        push_f32(&mut raw_tensors, &mut seed, "blk.0.attn_k_norm.weight".into(), vec![hd], 0.1, 1.0);
        push_f32(&mut raw_tensors, &mut seed, "blk.0.ffn_norm.weight".into(), vec![hidden], 0.1, 1.0);
        push_f32(&mut raw_tensors, &mut seed, "blk.0.ffn_gate_inp.weight".into(), vec![hidden, n_exp], 0.3, 0.0);

        let gu_rows = (n_exp * 2 * moe_inter) as usize;
        let gu_blks_per_row = (hidden as usize) / 256;
        let mut gu_q4k = vec![0u8; gu_rows * gu_blks_per_row * 144];
        for blk_i in 0..(gu_rows * gu_blks_per_row) {
            let mut scales = [0u8; 12];
            for s in &mut scales {
                *s = next_u8() & 0x3f;
            }
            let mut qs = [0u8; 128];
            for q in &mut qs {
                *q = next_u8();
            }
            let q4 = BlockQ4K {
                d: 0x2C00,
                dmin: 0x2800,
                scales,
                qs,
            };
            gu_q4k[blk_i * 144..(blk_i + 1) * 144].copy_from_slice(bytemuck::bytes_of(&q4));
        }
        raw_tensors.push((
            "blk.0.ffn_gate_up_exps.weight".into(),
            GgmlType::Q4_K,
            vec![hidden, 2 * moe_inter, n_exp],
            gu_q4k,
        ));

        let dn_rows = (n_exp * hidden) as usize;
        let dn_blks_per_row = (moe_inter as usize) / 32;
        let mut dn_iq4nl = vec![0u8; dn_rows * dn_blks_per_row * 18];
        for blk_i in 0..(dn_rows * dn_blks_per_row) {
            let mut qs = [0u8; 16];
            for q in &mut qs {
                *q = next_u8();
            }
            let iq = BlockIq4Nl { d: 0x2C00, qs };
            let off = blk_i * 18;
            dn_iq4nl[off..off + 2].copy_from_slice(&iq.d.to_le_bytes());
            dn_iq4nl[off + 2..off + 18].copy_from_slice(&iq.qs);
        }
        raw_tensors.push((
            "blk.0.ffn_down_exps.weight".into(),
            GgmlType::IQ4_NL,
            vec![moe_inter, hidden, n_exp],
            dn_iq4nl,
        ));

        let entries: Vec<(&str, GgmlType, &[u64], &[u8])> = raw_tensors
            .iter()
            .map(|(n, ty, s, b)| (n.as_str(), *ty, s.as_slice(), b.as_slice()))
            .collect();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_path = std::env::temp_dir().join(format!(
            "danlu_gguf_mixed_moe_{}_{}.gguf",
            std::process::id(),
            nanos
        ));
        write_gguf_file(&tmp_path, &kv, &entries).unwrap();
        let gguf = GgufArchive::open(&tmp_path).unwrap();
        std::fs::remove_file(&tmp_path).unwrap();

        let cfg = gguf.model_config().expect("qwen3moe config").clone();
        let opts = UnifiedOptions {
            quant: UnifiedQuantPref::Auto,
            max_slots: 1,
            max_seq_len: 128,
            ..UnifiedOptions::default()
        };
        let mut engine = UnifiedMetalEngine::open_from_source(&gguf, cfg, opts).unwrap();
        assert!(matches!(
            engine.weights.layers[0].ffn,
            MetalFfnWeights::Moe(ref moe)
                if matches!(
                    moe.experts,
                    MetalExperts::Gguf {
                        gate_up_fmt: MetalGgufExpertFormat::Q4K,
                        down_fmt: MetalGgufExpertFormat::Iq4Nl,
                        ..
                    }
                )
        ));

        let verify_batch = [5u32, 19, 37, 83];
        engine.reset_slot(0).unwrap();
        let batched = engine.verify_tokens_greedy(0, &verify_batch).unwrap();
        engine.reset_slot(0).unwrap();
        let mut step_by_step = Vec::with_capacity(verify_batch.len());
        for &tok in &verify_batch {
            step_by_step.push(engine.decode_step_greedy(0, tok).unwrap());
        }
        assert_eq!(batched, step_by_step);
    }

    #[test]
    fn gemma4_assistant_companion_mtp_loads_and_drafts_lossless_parity() {
        use danlu_quant::blocks::quantize_row_q8_0;

        if probe_metal_device(0).is_none() {
            return;
        }
        let hidden = 64u64;
        let dense_inter = 96u64;
        let moe_inter = 48u64;
        let n_exp = 4u64;
        let top_k = 2u64;
        let n_heads = 4u64;
        let swa_kv_heads = 2u64;
        let glob_kv_heads = 1u64;
        let swa_hd = 32u64;
        let glob_hd = 64u64;
        let vocab = 192u64;

        let kv = vec![
            ("general.architecture", GgufMetaValue::String("gemma4".into())),
            ("gemma4.embedding_length", GgufMetaValue::U32(hidden as u32)),
            ("gemma4.feed_forward_length", GgufMetaValue::U32(dense_inter as u32)),
            ("gemma4.block_count", GgufMetaValue::U32(2)),
            ("gemma4.attention.head_count", GgufMetaValue::U32(n_heads as u32)),
            (
                "gemma4.attention.head_count_kv",
                GgufMetaValue::U32Array(vec![swa_kv_heads as u32, glob_kv_heads as u32]),
            ),
            (
                "gemma4.attention.sliding_window_pattern",
                GgufMetaValue::BoolArray(vec![true, false]),
            ),
            ("gemma4.attention.sliding_window", GgufMetaValue::U32(64)),
            ("gemma4.attention.key_length", GgufMetaValue::U32(glob_hd as u32)),
            ("gemma4.attention.value_length", GgufMetaValue::U32(glob_hd as u32)),
            ("gemma4.attention.key_length_swa", GgufMetaValue::U32(swa_hd as u32)),
            ("gemma4.attention.value_length_swa", GgufMetaValue::U32(swa_hd as u32)),
            ("gemma4.rope.dimension_count", GgufMetaValue::U32(glob_hd as u32)),
            ("gemma4.rope.dimension_count_swa", GgufMetaValue::U32(swa_hd as u32)),
            ("gemma4.rope.freq_base", GgufMetaValue::F32(1_000_000.0)),
            ("gemma4.rope.freq_base_swa", GgufMetaValue::F32(10_000.0)),
            ("gemma4.attention.layer_norm_rms_epsilon", GgufMetaValue::F32(1e-6)),
            ("gemma4.expert_count", GgufMetaValue::U32(n_exp as u32)),
            ("gemma4.expert_used_count", GgufMetaValue::U32(top_k as u32)),
            ("gemma4.expert_feed_forward_length", GgufMetaValue::U32(moe_inter as u32)),
            ("gemma4.final_logit_softcapping", GgufMetaValue::F32(30.0)),
            ("gemma4.vocab_size", GgufMetaValue::U32(vocab as u32)),
        ];

        let mut raw_tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
        let mut seed = 0x7711_3344_5566_7788u64;
        let push_vals = |out: &mut Vec<(String, Vec<u64>, Vec<u8>)>,
                         name: String,
                         dims: Vec<u64>,
                         vals: Vec<f32>| {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            out.push((name, dims, bytes));
        };
        let push_f32 = |out: &mut Vec<(String, Vec<u64>, Vec<u8>)>,
                        seed: &mut u64,
                        name: String,
                        dims: Vec<u64>,
                        scale: f32,
                        bias: f32| {
            let len: usize = dims.iter().map(|&d| d as usize).product();
            push_vals(out, name, dims, det_f32_vec(len, seed, scale, bias));
        };

        push_f32(&mut raw_tensors, &mut seed, "token_embd.weight".into(), vec![hidden, vocab], 0.5, 0.0);
        push_f32(&mut raw_tensors, &mut seed, "output_norm.weight".into(), vec![hidden], 0.1, 1.0);
        for l in 0..2usize {
            let (kv_h, hd) = if l == 0 {
                (swa_kv_heads, swa_hd)
            } else {
                (glob_kv_heads, glob_hd)
            };
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_norm.weight"), vec![hidden], 0.1, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_q.weight"), vec![hidden, n_heads * hd], 0.25, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_k.weight"), vec![hidden, kv_h * hd], 0.25, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_v.weight"), vec![hidden, kv_h * hd], 0.25, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_q_norm.weight"), vec![hd], 0.1, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_k_norm.weight"), vec![hd], 0.1, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.attn_output.weight"), vec![n_heads * hd, hidden], 0.25, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.post_attention_norm.weight"), vec![hidden], 0.1, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_norm.weight"), vec![hidden], 0.1, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_gate.weight"), vec![hidden, dense_inter], 0.25, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_up.weight"), vec![hidden, dense_inter], 0.25, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_down.weight"), vec![dense_inter, hidden], 0.25, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.post_ffw_norm_1.weight"), vec![hidden], 0.1, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.pre_ffw_norm_2.weight"), vec![hidden], 0.1, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_gate_inp.weight"), vec![hidden, n_exp], 0.4, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_gate_inp.scale"), vec![hidden], 0.2, 8.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_gate_up_exps.weight"), vec![hidden, 2 * moe_inter, n_exp], 0.2, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_down_exps.weight"), vec![moe_inter, hidden, n_exp], 0.2, 0.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.ffn_down_exps.scale"), vec![n_exp], 0.2, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.post_ffw_norm_2.weight"), vec![hidden], 0.1, 1.0);
            push_f32(&mut raw_tensors, &mut seed, format!("blk.{l}.post_ffw_norm.weight"), vec![hidden], 0.1, 1.0);
            push_vals(&mut raw_tensors, format!("blk.{l}.layer_output_scale.weight"), vec![1], vec![0.25]);
        }

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tgt_path = std::env::temp_dir().join(format!(
            "danlu_g4_tgt_{}_{}.gguf",
            std::process::id(),
            nanos
        ));
        let entries: Vec<(&str, GgmlType, &[u64], &[u8])> = raw_tensors
            .iter()
            .map(|(n, s, b)| (n.as_str(), GgmlType::F32, s.as_slice(), b.as_slice()))
            .collect();
        write_gguf_file(&tgt_path, &kv, &entries).unwrap();
        let gguf = GgufArchive::open(&tgt_path).unwrap();
        std::fs::remove_file(&tgt_path).unwrap();

        let asst_h = 32u64;
        let asst_inter = 64u64;
        let asst_kv = vec![
            ("general.architecture", GgufMetaValue::String("gemma4-assistant".into())),
            ("gemma4-assistant.block_count", GgufMetaValue::U32(2)),
            ("gemma4-assistant.nextn_predict_layers", GgufMetaValue::U32(3)),
            ("gemma4-assistant.embedding_length", GgufMetaValue::U32(asst_h as u32)),
            ("gemma4-assistant.embedding_length_out", GgufMetaValue::U32(hidden as u32)),
            ("gemma4-assistant.feed_forward_length", GgufMetaValue::U32(asst_inter as u32)),
            ("gemma4-assistant.attention.head_count", GgufMetaValue::U32(n_heads as u32)),
            (
                "gemma4-assistant.attention.head_count_kv",
                GgufMetaValue::U32Array(vec![swa_kv_heads as u32, glob_kv_heads as u32]),
            ),
            (
                "gemma4-assistant.attention.sliding_window_pattern",
                GgufMetaValue::BoolArray(vec![true, false]),
            ),
            ("gemma4-assistant.attention.sliding_window", GgufMetaValue::U32(64)),
            ("gemma4-assistant.attention.shared_kv_layers", GgufMetaValue::U32(2)),
            ("gemma4-assistant.attention.key_length", GgufMetaValue::U32(glob_hd as u32)),
            ("gemma4-assistant.attention.value_length", GgufMetaValue::U32(glob_hd as u32)),
            ("gemma4-assistant.attention.key_length_swa", GgufMetaValue::U32(swa_hd as u32)),
            ("gemma4-assistant.attention.value_length_swa", GgufMetaValue::U32(swa_hd as u32)),
            ("gemma4-assistant.rope.freq_base", GgufMetaValue::F32(1_000_000.0)),
            ("gemma4-assistant.rope.freq_base_swa", GgufMetaValue::F32(10_000.0)),
            ("gemma4-assistant.attention.layer_norm_rms_epsilon", GgufMetaValue::F32(1e-6)),
        ];

        let mut asst_tensors: Vec<(String, GgmlType, Vec<u64>, Vec<u8>)> = Vec::new();
        let push_q8 = |out: &mut Vec<(String, GgmlType, Vec<u64>, Vec<u8>)>,
                       seed: &mut u64,
                       name: String,
                       dims: Vec<u64>,
                       scale: f32| {
            let cols = dims[0] as usize;
            let rows: usize = dims[1..].iter().map(|&d| d as usize).product();
            let vals = det_f32_vec(rows * cols, seed, scale, 0.0);
            let mut bytes = Vec::with_capacity(rows * (cols / 32) * 34);
            for r in 0..rows {
                let row_blks = quantize_row_q8_0(&vals[r * cols..(r + 1) * cols]).unwrap();
                for b in row_blks {
                    bytes.extend_from_slice(&b.d.to_le_bytes());
                    bytes.extend_from_slice(bytemuck::cast_slice(&b.qs));
                }
            }
            out.push((name, GgmlType::Q8_0, dims, bytes));
        };
        let push_asst_f32 = |out: &mut Vec<(String, GgmlType, Vec<u64>, Vec<u8>)>,
                             seed: &mut u64,
                             name: String,
                             dims: Vec<u64>,
                             scale: f32,
                             bias: f32| {
            let len: usize = dims.iter().map(|&d| d as usize).product();
            let vals = det_f32_vec(len, seed, scale, bias);
            let mut bytes = Vec::with_capacity(len * 4);
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            out.push((name, GgmlType::F32, dims, bytes));
        };

        push_q8(&mut asst_tensors, &mut seed, "token_embd.weight".into(), vec![asst_h, vocab], 0.3);
        push_q8(&mut asst_tensors, &mut seed, "nextn.pre_projection.weight".into(), vec![2 * hidden, asst_h], 0.25);
        push_q8(&mut asst_tensors, &mut seed, "nextn.post_projection.weight".into(), vec![asst_h, hidden], 0.25);
        push_asst_f32(&mut asst_tensors, &mut seed, "output_norm.weight".into(), vec![asst_h], 0.1, 1.0);
        let mut rf = vec![1.0f32; (glob_hd / 2) as usize];
        for v in rf.iter_mut().skip((glob_hd / 8) as usize) {
            *v = 1e30;
        }
        let mut rf_bytes = Vec::with_capacity(rf.len() * 4);
        for v in rf {
            rf_bytes.extend_from_slice(&v.to_le_bytes());
        }
        asst_tensors.push(("rope_freqs.weight".into(), GgmlType::F32, vec![glob_hd / 2], rf_bytes));

        for l in 0..2usize {
            let hd = if l == 0 { swa_hd } else { glob_hd };
            push_asst_f32(&mut asst_tensors, &mut seed, format!("blk.{l}.attn_norm.weight"), vec![asst_h], 0.1, 1.0);
            push_q8(&mut asst_tensors, &mut seed, format!("blk.{l}.attn_q.weight"), vec![asst_h, n_heads * hd], 0.2);
            push_asst_f32(&mut asst_tensors, &mut seed, format!("blk.{l}.attn_q_norm.weight"), vec![hd], 0.1, 1.0);
            push_q8(&mut asst_tensors, &mut seed, format!("blk.{l}.attn_output.weight"), vec![n_heads * hd, asst_h], 0.2);
            push_asst_f32(&mut asst_tensors, &mut seed, format!("blk.{l}.post_attention_norm.weight"), vec![asst_h], 0.1, 1.0);
            push_asst_f32(&mut asst_tensors, &mut seed, format!("blk.{l}.ffn_norm.weight"), vec![asst_h], 0.1, 1.0);
            push_q8(&mut asst_tensors, &mut seed, format!("blk.{l}.ffn_gate.weight"), vec![asst_h, asst_inter], 0.2);
            push_q8(&mut asst_tensors, &mut seed, format!("blk.{l}.ffn_up.weight"), vec![asst_h, asst_inter], 0.2);
            push_q8(&mut asst_tensors, &mut seed, format!("blk.{l}.ffn_down.weight"), vec![asst_inter, asst_h], 0.2);
            push_asst_f32(&mut asst_tensors, &mut seed, format!("blk.{l}.post_ffw_norm.weight"), vec![asst_h], 0.1, 1.0);
            push_asst_f32(&mut asst_tensors, &mut seed, format!("blk.{l}.layer_output_scale.weight"), vec![1], 0.0, 0.3);
        }

        let asst_path = std::env::temp_dir().join(format!(
            "danlu_g4_asst_{}_{}.gguf",
            std::process::id(),
            nanos
        ));
        let asst_entries: Vec<(&str, GgmlType, &[u64], &[u8])> = asst_tensors
            .iter()
            .map(|(n, ty, s, b)| (n.as_str(), *ty, s.as_slice(), b.as_slice()))
            .collect();
        write_gguf_file(&asst_path, &asst_kv, &asst_entries).unwrap();

        let cfg = gguf.model_config().expect("gemma4 config").clone();
        let opts = UnifiedOptions {
            quant: UnifiedQuantPref::Bf16,
            max_slots: 1,
            max_seq_len: 128,
            companion_mtp_path: Some(asst_path.clone()),
            ..UnifiedOptions::default()
        };
        let mut eng_spec = UnifiedMetalEngine::open_from_source(&gguf, cfg.clone(), opts.clone()).unwrap();
        std::fs::remove_file(&asst_path).unwrap();
        assert!(eng_spec.mtp_head.is_some());
        assert!(!eng_spec.mtp_head.as_ref().unwrap().uses_target_lm_head());

        let mut opts_plain = opts;
        opts_plain.companion_mtp_path = None;
        let mut eng_plain = UnifiedMetalEngine::open_from_source(&gguf, cfg, opts_plain).unwrap();
        eng_plain.set_spec_enabled(false);
        eng_spec.set_spec_enabled(true);

        let prompt = [3u32, 11, 29, 47, 71, 89];
        let greedy = SamplingParams::default();
        let (plain_toks, _) = eng_plain
            .generate_stream(0, &prompt, 12, false, &greedy, None, None, |_| true)
            .unwrap();
        let (spec_toks, _) = eng_spec
            .generate_stream(0, &prompt, 12, false, &greedy, None, None, |_| true)
            .unwrap();
        assert_eq!(plain_toks.len(), 12);
        assert_eq!(plain_toks, spec_toks);
    }

    #[test]
    fn round2_nvfp4_had_q8_multi_and_grouped_gguf_moe_parity() {
        if probe_metal_device(0).is_none() {
            return;
        }
        let ctx = MetalContext::open(0).unwrap();
        let kernels = MetalKernels::compile_and_load(&ctx).unwrap();
        let mut seed = 0x524F_554E_4432_0001u64;
        let f32_to_bf16_u16 = |x: f32| -> u16 {
            let bits = x.to_bits();
            let lsb = (bits >> 16) & 1;
            ((bits.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
        };
        let bf16_u16_to_f32 = |b: u16| -> f32 { f32::from_bits((b as u32) << 16) };
        let to_bf16 = |v: &[f32]| -> Vec<u16> {
            v.iter().map(|&x| f32_to_bf16_u16(x)).collect()
        };
        let to_f32 = |v: &[u16]| -> Vec<f32> {
            v.iter().map(|&b| bf16_u16_to_f32(b)).collect()
        };

        let mut cfg = ModelConfig::tiny_dense();
        cfg.hidden_size = 64;
        cfg.intermediate_size = 64;
        cfg.moe = Some(danlu_ir::model::MoeConfig {
            num_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 64,
            shared_expert_intermediate_size: None,
            norm_topk_prob: true,
        });
        let scratch = MetalScratch::allocate(&ctx, &cfg, 64).unwrap();
        let exl3 = scratch.exl3_refs();

        // 1. NVFP4 inline WHT-16 (`use_hadamard = 1`, `x_had = None`) at T=1 & T=5.
        let (rows_nv, cols_nv) = (64usize, 128usize);
        let x_nv_f = det_f32_vec(5 * cols_nv, &mut seed, 0.5, 0.0);
        let x_nv_b = to_bf16(&x_nv_f);
        let w_nv_b = to_bf16(&det_f32_vec(rows_nv * cols_nv, &mut seed, 0.4, 0.0));
        let w_nv_f = to_f32(&w_nv_b);
        let (nv_packed, nv_scales, nv_s2) =
            crate::metal::quantize_bf16_to_nvfp4_host(&w_nv_b, rows_nv, cols_nv, true);
        let nv_mat = MetalLinear::Nvfp4 {
            packed: ctx.upload_bytes(&nv_packed).unwrap(),
            scales: ctx.upload_bytes(&nv_scales).unwrap(),
            scale2: ctx.upload_pod(&[nv_s2]).unwrap(),
            scale2_host: nv_s2,
            rows: rows_nv as u32,
            cols: cols_nv as u32,
            use_hadamard: 1,
        };
        let x_nv_dev = ctx.upload_pod(&x_nv_b).unwrap();
        let out_nv_dev = ctx.alloc_zeroed(5 * rows_nv * 2).unwrap();
        for t in [1usize, 5usize] {
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                encode_linear_prehad_opts(
                    &mut enc,
                    &kernels,
                    &scratch.dummy,
                    exl3,
                    &nv_mat,
                    &x_nv_dev,
                    None,
                    0,
                    &out_nv_dev,
                    &scratch.dummy,
                    t,
                    0,
                    true,
                    false,
                );
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
            let mut got_b = vec![0u16; t * rows_nv];
            out_nv_dev.read_pod(0, &mut got_b).unwrap();
            let got_f = to_f32(&got_b);
            let mut ref_f = vec![0.0f32; t * rows_nv];
            for ti in 0..t {
                for r in 0..rows_nv {
                    let mut acc = 0.0f32;
                    for c in 0..cols_nv {
                        acc += bf16_u16_to_f32(x_nv_b[ti * cols_nv + c]) * w_nv_f[r * cols_nv + c];
                    }
                    ref_f[ti * rows_nv + r] = acc;
                }
            }
            let cos = cosine_sim(&got_f, &ref_f);
            assert!(cos > 0.97, "NVFP4 inline hadamard T={t} cos={cos}");
        }

        // 2. Q8_0 multi-token (`gemv_q8_0_multi`, cols=96 non-64-aligned, T=6) vs T=1 `gemv_q8_0_vec`.
        let (rows_q8, cols_q8, t_q8) = (64usize, 96usize, 6usize);
        let q8_w_f = det_f32_vec(rows_q8 * cols_q8, &mut seed, 0.4, 0.0);
        let mut q8_bytes = Vec::with_capacity(rows_q8 * (cols_q8 / 32) * 34);
        for r in 0..rows_q8 {
            let blks = danlu_quant::blocks::quantize_row_q8_0(&q8_w_f[r * cols_q8..(r + 1) * cols_q8]).unwrap();
            q8_bytes.extend_from_slice(bytemuck::cast_slice(&blks));
        }
        let q8_mat = MetalLinear::Q8_0 {
            w: ctx.upload_bytes(&q8_bytes).unwrap(),
            rows: rows_q8 as u32,
            cols: cols_q8 as u32,
        };
        let x_q8_b = to_bf16(&det_f32_vec(t_q8 * cols_q8, &mut seed, 0.5, 0.0));
        let x_q8_dev = ctx.upload_pod(&x_q8_b).unwrap();
        let out_q8_multi = ctx.alloc_zeroed(t_q8 * rows_q8 * 2).unwrap();
        let out_q8_t1 = ctx.alloc_zeroed(rows_q8 * 2).unwrap();
        {
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                encode_linear_prehad_opts(
                    &mut enc,
                    &kernels,
                    &scratch.dummy,
                    exl3,
                    &q8_mat,
                    &x_q8_dev,
                    None,
                    0,
                    &out_q8_multi,
                    &scratch.dummy,
                    t_q8,
                    0,
                    true,
                    false,
                );
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
        }
        let mut got_q8_b = vec![0u16; t_q8 * rows_q8];
        out_q8_multi.read_pod(0, &mut got_q8_b).unwrap();
        let got_q8_f = to_f32(&got_q8_b);
        for ti in 0..t_q8 {
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                encode_linear_prehad_opts(
                    &mut enc,
                    &kernels,
                    &scratch.dummy,
                    exl3,
                    &q8_mat,
                    &x_q8_dev,
                    None,
                    ti * cols_q8 * 2,
                    &out_q8_t1,
                    &scratch.dummy,
                    1,
                    0,
                    true,
                    false,
                );
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
            let mut ref_t1_b = vec![0u16; rows_q8];
            out_q8_t1.read_pod(0, &mut ref_t1_b).unwrap();
            let ref_t1_f = to_f32(&ref_t1_b);
            let cos = cosine_sim(&got_q8_f[ti * rows_q8..(ti + 1) * rows_q8], &ref_t1_f);
            assert!(cos > 0.9999, "gemv_q8_0_multi T={t_q8} tok={ti} cos={cos}");
        }

        // 3. Grouped multi-token GGUF Q8_0 MoE (T=6) vs T=1 per-token `encode_moe_ffn` parity.
        let (h_moe, inter_moe, n_exp, tk, t_moe) = (64usize, 64usize, 8usize, 2usize, 6usize);
        let router_f = det_f32_vec(n_exp * h_moe, &mut seed, 0.4, 0.0);
        let router_b = to_bf16(&router_f);
        let gu_f = det_f32_vec(n_exp * 2 * inter_moe * h_moe, &mut seed, 0.25, 0.0);
        let mut gu_q8 = Vec::with_capacity(n_exp * 2 * inter_moe * (h_moe / 32) * 34);
        for r in 0..(n_exp * 2 * inter_moe) {
            let blks = danlu_quant::blocks::quantize_row_q8_0(&gu_f[r * h_moe..(r + 1) * h_moe]).unwrap();
            gu_q8.extend_from_slice(bytemuck::cast_slice(&blks));
        }
        let dn_f = det_f32_vec(n_exp * h_moe * inter_moe, &mut seed, 0.25, 0.0);
        let mut dn_q8 = Vec::with_capacity(n_exp * h_moe * (inter_moe / 32) * 34);
        for r in 0..(n_exp * h_moe) {
            let blks = danlu_quant::blocks::quantize_row_q8_0(&dn_f[r * inter_moe..(r + 1) * inter_moe]).unwrap();
            dn_q8.extend_from_slice(bytemuck::cast_slice(&blks));
        }
        let moe = MetalMoeWeights {
            router_w: MetalLinear::Bf16 {
                w: ctx.upload_pod(&router_b).unwrap(),
                rows: n_exp as u32,
                cols: h_moe as u32,
            },
            router_bias: None,
            router_norm_w: None,
            expert_out_scale: None,
            routed_scaling_factor: 1.0,
            sigmoid_router: false,
            experts: MetalExperts::Gguf {
                gate_up_w: ctx.upload_bytes(&gu_q8).unwrap(),
                gate_up_fmt: MetalGgufExpertFormat::Q8_0,
                down_w: ctx.upload_bytes(&dn_q8).unwrap(),
                down_fmt: MetalGgufExpertFormat::Q8_0,
            },
            shared_gate_up: None,
            shared_down: None,
            shared_gate_w: None,
            num_experts: n_exp as u32,
            top_k: tk as u32,
            expert_inter: inter_moe as u32,
            norm_topk_prob: true,
        };
        let x_moe_b = to_bf16(&det_f32_vec(t_moe * h_moe, &mut seed, 0.5, 0.0));
        scratch.x_norm.write_pod(0, &x_moe_b).unwrap();
        {
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                encode_moe_ffn(&mut enc, &kernels, &moe, &scratch.x_norm, &scratch, h_moe, t_moe, 0, false);
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
        }
        let mut grp_b = vec![0u16; t_moe * h_moe];
        scratch.branch_out.read_pod(0, &mut grp_b).unwrap();
        let grp_f = to_f32(&grp_b);

        for ti in 0..t_moe {
            scratch.x_norm.write_pod(0, &x_moe_b[ti * h_moe..(ti + 1) * h_moe]).unwrap();
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                encode_moe_ffn(&mut enc, &kernels, &moe, &scratch.x_norm, &scratch, h_moe, 1, 0, false);
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
            let mut ref_b = vec![0u16; h_moe];
            scratch.branch_out.read_pod(0, &mut ref_b).unwrap();
            let ref_f = to_f32(&ref_b);
            let cos = cosine_sim(&grp_f[ti * h_moe..(ti + 1) * h_moe], &ref_f);
            assert!(cos > 0.9999, "grouped Q8_0 MoE T={t_moe} tok={ti} cos={cos}");
        }
    }

    #[test]
    fn exl3_raw_split_and_non256_tail_grouped_q8_0_moe_t8_parity() {
        use crate::metal::weights;
        use crate::unified::weights::DecodedMatrix;

        if probe_metal_device(0).is_none() {
            return;
        }
        let ctx = MetalContext::open(0).unwrap();
        let kernels = MetalKernels::compile_and_load(&ctx).unwrap();
        let f32_to_bf16_u16 = |x: f32| -> u16 {
            let bits = x.to_bits();
            let lsb = (bits >> 16) & 1;
            ((bits.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
        };
        let bf16_u16_to_f32 = |b: u16| -> f32 { f32::from_bits((b as u32) << 16) };
        let to_bf16 = |v: &[f32]| -> Vec<u16> {
            v.iter().map(|&x| f32_to_bf16_u16(x)).collect()
        };
        let to_f32 = |v: &[u16]| -> Vec<f32> {
            v.iter().map(|&b| bf16_u16_to_f32(b)).collect()
        };

        // 1. Native RawExl3 interleaved head-half split matches BF16 split_interleaved_head_halves.
        let (num_heads, head_dim, cols) = (2usize, 128usize, 256usize);
        let rows = num_heads * 2 * head_dim;
        let mut seed = 0x51a7_c0de_1234_u64;
        let k_tiles = cols / 16;
        let n_tiles = rows / 16;
        let k_bits = 4u32;
        let cb_id = 1u32;
        let mut trellis = vec![0u8; k_tiles * n_tiles * (k_bits as usize) * 8 * 4];
        for b in &mut trellis {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (seed >> 24) as u8;
        }
        let suh_b = to_bf16(&det_f32_vec(cols, &mut seed, 1.0, 0.0));
        let svh_b = to_bf16(&det_f32_vec(rows, &mut seed, 1.0, 0.0));
        let suh_bytes: Vec<u8> = bytemuck::cast_slice(&suh_b).to_vec();
        let svh_bytes: Vec<u8> = bytemuck::cast_slice(&svh_b).to_vec();
        let raw_mat = DecodedMatrix::RawExl3 {
            rows,
            cols,
            k_bits,
            cb_id,
            trellis: trellis.clone(),
            suh: suh_bytes.clone(),
            svh: svh_bytes.clone(),
        };
        let (q_raw, g_raw) = weights::try_split_raw_exl3_interleaved_head_halves(
            &raw_mat,
            num_heads,
            head_dim,
        )
        .unwrap()
        .expect("head_dim=128 EXL3 split");
        let full_bf16 = weights::dequant_exl3_to_bf16_metal(
            &ctx,
            &kernels,
            &trellis,
            &suh_bytes,
            &svh_bytes,
            rows,
            cols,
            k_bits,
            cb_id,
        )
        .unwrap();
        let (ref_q, ref_g) = DecodedMatrix::Bf16 {
            bf16: full_bf16,
            rows,
            cols,
        }
        .split_interleaved_head_halves(num_heads, head_dim)
        .unwrap();
        let q_bf16 = weights::materialize_matrix_bf16_if_exl3(&ctx, &kernels, q_raw)
            .unwrap()
            .to_bf16();
        let g_bf16 = weights::materialize_matrix_bf16_if_exl3(&ctx, &kernels, g_raw)
            .unwrap()
            .to_bf16();
        assert_eq!(q_bf16, ref_q.to_bf16());
        assert_eq!(g_bf16, ref_g.to_bf16());

        // 2. Grouped Q8_0 MoE with Gemma-4-style h=512, inter=448 (256-tile + 192-tail) at T=8 vs T=1.
        let (h_moe, inter_moe, n_exp, tk, t_moe) = (512usize, 448usize, 16usize, 4usize, 8usize);
        let router_f = det_f32_vec(n_exp * h_moe, &mut seed, 0.4, 0.0);
        let router_b = to_bf16(&router_f);
        let gu_f = det_f32_vec(n_exp * 2 * inter_moe * h_moe, &mut seed, 0.25, 0.0);
        let mut gu_q8 = Vec::with_capacity(n_exp * 2 * inter_moe * (h_moe / 32) * 34);
        for r in 0..(n_exp * 2 * inter_moe) {
            let blks =
                danlu_quant::blocks::quantize_row_q8_0(&gu_f[r * h_moe..(r + 1) * h_moe]).unwrap();
            gu_q8.extend_from_slice(bytemuck::cast_slice(&blks));
        }
        let dn_f = det_f32_vec(n_exp * h_moe * inter_moe, &mut seed, 0.25, 0.0);
        let mut dn_q8 = Vec::with_capacity(n_exp * h_moe * (inter_moe / 32) * 34);
        for r in 0..(n_exp * h_moe) {
            let blks =
                danlu_quant::blocks::quantize_row_q8_0(&dn_f[r * inter_moe..(r + 1) * inter_moe])
                    .unwrap();
            dn_q8.extend_from_slice(bytemuck::cast_slice(&blks));
        }
        let moe = MetalMoeWeights {
            router_w: MetalLinear::Bf16 {
                w: ctx.upload_pod(&router_b).unwrap(),
                rows: n_exp as u32,
                cols: h_moe as u32,
            },
            router_bias: None,
            router_norm_w: None,
            expert_out_scale: None,
            routed_scaling_factor: 1.0,
            sigmoid_router: false,
            experts: MetalExperts::Gguf {
                gate_up_w: ctx.upload_bytes(&gu_q8).unwrap(),
                gate_up_fmt: MetalGgufExpertFormat::Q8_0,
                down_w: ctx.upload_bytes(&dn_q8).unwrap(),
                down_fmt: MetalGgufExpertFormat::Q8_0,
            },
            shared_gate_up: None,
            shared_down: None,
            shared_gate_w: None,
            num_experts: n_exp as u32,
            top_k: tk as u32,
            expert_inter: inter_moe as u32,
            norm_topk_prob: true,
        };
        let mut cfg = ModelConfig::tiny_dense();
        cfg.hidden_size = h_moe as u32;
        cfg.intermediate_size = inter_moe as u32;
        cfg.moe = Some(danlu_ir::model::MoeConfig {
            num_experts: n_exp as u32,
            num_experts_per_tok: tk as u32,
            moe_intermediate_size: inter_moe as u32,
            shared_expert_intermediate_size: None,
            norm_topk_prob: true,
        });
        let scratch = MetalScratch::allocate(&ctx, &cfg, inter_moe).unwrap();
        let x_moe_b = to_bf16(&det_f32_vec(t_moe * h_moe, &mut seed, 0.5, 0.0));
        scratch.x_norm.write_pod(0, &x_moe_b).unwrap();
        {
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder_concurrent().unwrap();
                encode_moe_ffn(&mut enc, &kernels, &moe, &scratch.x_norm, &scratch, h_moe, t_moe, 0, true);
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
        }
        let mut grp_b = vec![0u16; t_moe * h_moe];
        scratch.branch_out.read_pod(0, &mut grp_b).unwrap();
        let grp_f = to_f32(&grp_b);

        for ti in 0..t_moe {
            scratch
                .x_norm
                .write_pod(0, &x_moe_b[ti * h_moe..(ti + 1) * h_moe])
                .unwrap();
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder_concurrent().unwrap();
                encode_moe_ffn(&mut enc, &kernels, &moe, &scratch.x_norm, &scratch, h_moe, 1, 0, true);
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
            let mut ref_b = vec![0u16; h_moe];
            scratch.branch_out.read_pod(0, &mut ref_b).unwrap();
            let ref_f = to_f32(&ref_b);
            let cos = cosine_sim(&grp_f[ti * h_moe..(ti + 1) * h_moe], &ref_f);
            assert!(cos > 0.9999, "non-256 tail Q8_0 MoE T={t_moe} tok={ti} cos={cos}");
        }
    }

    #[test]
    fn round3_router_fp32_and_q5k_q6k_exl3_lm_head_t8_parity() {
        if probe_metal_device(0).is_none() {
            return;
        }
        let ctx = MetalContext::open(0).unwrap();
        let kernels = MetalKernels::compile_and_load(&ctx).unwrap();
        let mut seed = 0x524F_554E_4433_0001u64;
        let f32_to_bf16_u16 = |x: f32| -> u16 {
            let bits = x.to_bits();
            let lsb = (bits >> 16) & 1;
            ((bits.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
        };
        let to_bf16 = |v: &[f32]| -> Vec<u16> {
            v.iter().map(|&x| f32_to_bf16_u16(x)).collect()
        };
        let to_f32 = |v: &[u16]| -> Vec<f32> {
            v.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect()
        };

        let mut cfg = ModelConfig::tiny_dense();
        cfg.hidden_size = 256;
        cfg.intermediate_size = 256;
        cfg.vocab_size = 256;
        let scratch = MetalScratch::allocate(&ctx, &cfg, 256).unwrap();
        let exl3 = scratch.exl3_refs();

        // 1. Bf16 epilogue=1 (router_w) at T=8 with magnitudes > FP16_MAX (65504) avoids half overflow.
        let (rows_r, cols_r, t_n) = (64usize, 256usize, 8usize);
        let w_r_b = to_bf16(&det_f32_vec(rows_r * cols_r, &mut seed, 400.0, 0.0));
        let x_r_b = to_bf16(&det_f32_vec(t_n * cols_r, &mut seed, 400.0, 0.0));
        let w_r_dev = ctx.upload_pod(&w_r_b).unwrap();
        let x_r_dev = ctx.upload_pod(&x_r_b).unwrap();
        let r_mat = MetalLinear::Bf16 {
            w: w_r_dev,
            rows: rows_r as u32,
            cols: cols_r as u32,
        };
        let out_t8_f32 = ctx.alloc_zeroed(t_n * rows_r * 4).unwrap();
        let out_t1_f32 = ctx.alloc_zeroed(rows_r * 4).unwrap();
        {
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                encode_linear_prehad_opts(
                    &mut enc,
                    &kernels,
                    &scratch.dummy,
                    exl3,
                    &r_mat,
                    &x_r_dev,
                    None,
                    0,
                    &scratch.dummy,
                    &out_t8_f32,
                    t_n,
                    1,
                    true,
                    false,
                );
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
        }
        let mut got_r_f32 = vec![0.0f32; t_n * rows_r];
        out_t8_f32.read_pod(0, &mut got_r_f32).unwrap();
        for &v in &got_r_f32 {
            assert!(v.is_finite(), "router_w FP32 output should stay finite");
        }
        for ti in 0..t_n {
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                encode_linear_prehad_opts(
                    &mut enc,
                    &kernels,
                    &scratch.dummy,
                    exl3,
                    &r_mat,
                    &x_r_dev,
                    None,
                    ti * cols_r * 2,
                    &scratch.dummy,
                    &out_t1_f32,
                    1,
                    1,
                    true,
                    false,
                );
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
            let mut ref_r_f32 = vec![0.0f32; rows_r];
            out_t1_f32.read_pod(0, &mut ref_r_f32).unwrap();
            let cos = cosine_sim(&got_r_f32[ti * rows_r..(ti + 1) * rows_r], &ref_r_f32);
            assert!(cos > 0.99999, "router_w epilogue=1 T={t_n} tok={ti} cos={cos}");
        }

        // 2. Q6_K and Q5_K T=8 FP32 linear parity vs T=1 gemv.
        let (rows_q, cols_q) = (64usize, 256usize);
        let num_blocks = rows_q * (cols_q / 256);
        let mut q6_blocks = Vec::with_capacity(num_blocks);
        let mut q5_blocks = Vec::with_capacity(num_blocks);
        for bi in 0..num_blocks {
            let mut ql = [0u8; 128];
            let mut qh6 = [0u8; 64];
            let mut sc6 = [0i8; 16];
            for (i, b) in ql.iter_mut().enumerate() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (seed >> 24) as u8;
                if i < 64 {
                    qh6[i] = (seed >> 16) as u8;
                }
                if i < 16 {
                    sc6[i] = ((seed >> 8) as i8).clamp(-32, 32);
                }
            }
            q6_blocks.push(danlu_quant::BlockQ6K {
                ql,
                qh: qh6,
                scales: sc6,
                d: if bi % 2 == 0 { 0x2800 } else { 0x2900 }, // 0.03125 / 0.0390625
            });
            let mut sc5 = [0u8; 12];
            let mut qh5 = [0u8; 32];
            let mut qs5 = [0u8; 128];
            for (i, b) in qs5.iter_mut().enumerate() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (seed >> 24) as u8;
                if i < 32 {
                    qh5[i] = (seed >> 16) as u8;
                }
                if i < 12 {
                    sc5[i] = ((seed >> 8) as u8) & 0x3f;
                }
            }
            q5_blocks.push(danlu_quant::BlockQ5K {
                d: 0x2800,
                dmin: 0x2400,
                scales: sc5,
                qh: qh5,
                qs: qs5,
            });
        }
        let q6_bytes = bytemuck::cast_slice(&q6_blocks);
        let q5_bytes = bytemuck::cast_slice(&q5_blocks);
        let x_q_b = to_bf16(&det_f32_vec(t_n * cols_q, &mut seed, 0.5, 0.0));
        let x_q_dev = ctx.upload_pod(&x_q_b).unwrap();
        let out_q_t8 = ctx.alloc_zeroed(t_n * rows_q * 2).unwrap();
        let out_q_t1 = ctx.alloc_zeroed(rows_q * 2).unwrap();
        for (name, mat) in [
            (
                "Q6K",
                MetalLinear::Q6K {
                    w: ctx.upload_bytes(q6_bytes).unwrap(),
                    rows: rows_q as u32,
                    cols: cols_q as u32,
                },
            ),
            (
                "Q5K",
                MetalLinear::Q5K {
                    w: ctx.upload_bytes(q5_bytes).unwrap(),
                    rows: rows_q as u32,
                    cols: cols_q as u32,
                },
            ),
        ] {
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                encode_linear_prehad_opts(
                    &mut enc,
                    &kernels,
                    &scratch.dummy,
                    exl3,
                    &mat,
                    &x_q_dev,
                    None,
                    0,
                    &out_q_t8,
                    &scratch.dummy,
                    t_n,
                    0,
                    true,
                    false,
                );
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
            let mut got_b = vec![0u16; t_n * rows_q];
            out_q_t8.read_pod(0, &mut got_b).unwrap();
            let got_f = to_f32(&got_b);
            for ti in 0..t_n {
                let mut cmd = ctx.command_buffer().unwrap();
                {
                    let mut enc = cmd.compute_encoder().unwrap();
                    encode_linear_prehad_opts(
                        &mut enc,
                        &kernels,
                        &scratch.dummy,
                        exl3,
                        &mat,
                        &x_q_dev,
                        None,
                        ti * cols_q * 2,
                        &out_q_t1,
                        &scratch.dummy,
                        1,
                        0,
                        true,
                        false,
                    );
                    enc.end();
                }
                cmd.commit_and_wait().unwrap();
                let mut ref_b = vec![0u16; rows_q];
                out_q_t1.read_pod(0, &mut ref_b).unwrap();
                let ref_f = to_f32(&ref_b);
                let cos = cosine_sim(&got_f[ti * rows_q..(ti + 1) * rows_q], &ref_f);
                assert!(cos > 0.99999, "{name} T={t_n} tok={ti} cos={cos}");
            }
        }

        // 3. EXL3 encode_lm_head_logits at T=8 (trellis_tn + exl3_mma_few_coal) vs T=1 (exl3_v12_coal).
        let (rows_ex, cols_ex, k_bits, cb_id) = (256usize, 256usize, 6u32, 1u32);
        let mut tr_tk = vec![0u8; (rows_ex / 16) * (cols_ex / 16) * (k_bits as usize) * 8 * 4];
        for b in &mut tr_tk {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (seed >> 24) as u8;
        }
        let tr_tn =
            crate::metal::weights::transpose_exl3_trellis_tk_to_tn(&tr_tk, rows_ex, cols_ex, k_bits).unwrap();
        let suh_b = to_bf16(&det_f32_vec(cols_ex, &mut seed, 1.0, 0.0));
        let svh_b = to_bf16(&det_f32_vec(rows_ex, &mut seed, 1.0, 0.0));
        let lm_exl3 = MetalLinear::Exl3 {
            trellis: ctx.upload_bytes(&tr_tn).unwrap(),
            suh: ctx.upload_pod(&suh_b).unwrap(),
            svh: ctx.upload_pod(&svh_b).unwrap(),
            rows: rows_ex as u32,
            cols: cols_ex as u32,
            k_bits,
            cb_id,
        };
        let x_ex_b = to_bf16(&det_f32_vec(t_n * cols_ex, &mut seed, 0.5, 0.0));
        let x_ex_dev = ctx.upload_pod(&x_ex_b).unwrap();
        let logits_t8 = ctx.alloc_zeroed(t_n * rows_ex * 4).unwrap();
        let logits_t1 = ctx.alloc_zeroed(rows_ex * 4).unwrap();
        {
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                encode_lm_head_logits(
                    &mut enc,
                    &kernels,
                    &scratch.dummy,
                    &scratch.exl3_x_rot,
                    &lm_exl3,
                    &x_ex_dev,
                    0,
                    &logits_t8,
                    t_n,
                    rows_ex,
                    cols_ex,
                    30.0,
                );
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
        }
        let mut got_ex = vec![0.0f32; t_n * rows_ex];
        logits_t8.read_pod(0, &mut got_ex).unwrap();
        for ti in 0..t_n {
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                encode_lm_head_logits(
                    &mut enc,
                    &kernels,
                    &scratch.dummy,
                    &scratch.exl3_x_rot,
                    &lm_exl3,
                    &x_ex_dev,
                    ti * cols_ex * 2,
                    &logits_t1,
                    1,
                    rows_ex,
                    cols_ex,
                    30.0,
                );
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
            let mut ref_ex = vec![0.0f32; rows_ex];
            logits_t1.read_pod(0, &mut ref_ex).unwrap();
            let cos = cosine_sim(&got_ex[ti * rows_ex..(ti + 1) * rows_ex], &ref_ex);
            assert!(cos > 0.9999, "EXL3 lm_head T={t_n} tok={ti} cos={cos}");
        }
    }

    #[test]
    fn round4_exl3_interleaved_fused_down_h16_t1_and_t8_parity() {
        let Some(_) = probe_metal_device(0) else {
            return;
        };
        let ctx = MetalContext::open(0).unwrap();
        let kernels = MetalKernels::compile_and_load(&ctx).unwrap();
        if !kernels.supports_simdgroup_matrix {
            return;
        }
        let mut cfg = ModelConfig::tiny_dense();
        cfg.hidden_size = 256;
        cfg.intermediate_size = 256;
        let scratch = MetalScratch::allocate(&ctx, &cfg, 256).unwrap();

        let to_bf16 = |v: &[f32]| -> Vec<u16> {
            v.iter()
                .map(|&x| {
                    let bits = x.to_bits();
                    let lsb = (bits >> 16) & 1;
                    ((bits.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
                })
                .collect()
        };
        let to_f32 = |v: &[u16]| -> Vec<f32> {
            v.iter()
                .map(|&b| f32::from_bits((b as u32) << 16))
                .collect()
        };

        let (hidden, inter, k_bits, cb_id) = (256usize, 256usize, 4u32, 2u32);
        let mut seed = 0x524F_554E_4434_u64;
        let mut rand_bytes = |len: usize| -> Vec<u8> {
            let mut out = vec![0u8; len];
            for b in &mut out {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (seed >> 24) as u8;
            }
            out
        };

        let tr_len = (inter / 16) * (hidden / 16) * (k_bits as usize) * 8 * 4;
        let g_tk = rand_bytes(tr_len);
        let u_tk = rand_bytes(tr_len);
        let d_tk = rand_bytes(tr_len);

        let g_tn = crate::metal::weights::transpose_exl3_trellis_tk_to_tn(&g_tk, inter, hidden, k_bits).unwrap();
        let u_tn = crate::metal::weights::transpose_exl3_trellis_tk_to_tn(&u_tk, inter, hidden, k_bits).unwrap();
        let gu_tn = crate::metal::weights::interleave_exl3_gate_up_trellis_tn(&g_tk, &u_tk, inter, hidden, k_bits).unwrap();
        let d_tn = crate::metal::weights::transpose_exl3_trellis_tk_to_tn(&d_tk, hidden, inter, k_bits).unwrap();

        let g_suh = to_bf16(&det_f32_vec(hidden, &mut seed, 1.0, 0.0));
        let g_svh = to_bf16(&det_f32_vec(inter, &mut seed, 1.0, 0.0));
        let u_suh = to_bf16(&det_f32_vec(hidden, &mut seed, 1.0, 0.0));
        let u_svh = to_bf16(&det_f32_vec(inter, &mut seed, 1.0, 0.0));
        let d_suh = to_bf16(&det_f32_vec(inter, &mut seed, 1.0, 0.0));
        let d_svh = to_bf16(&det_f32_vec(hidden, &mut seed, 1.0, 0.0));

        let gu_interleaved = MetalGatedPair::Exl3 {
            gate_trellis: ctx.upload_bytes(&gu_tn).unwrap(),
            gate_suh: ctx.upload_pod(&g_suh).unwrap(),
            gate_svh: ctx.upload_pod(&g_svh).unwrap(),
            up_trellis: ctx.alloc_zeroed(16).unwrap(),
            up_suh: ctx.upload_pod(&u_suh).unwrap(),
            up_svh: ctx.upload_pod(&u_svh).unwrap(),
            inter: inter as u32,
            cols: hidden as u32,
            gate_k_bits: k_bits,
            gate_cb_id: cb_id,
            up_k_bits: k_bits,
            up_cb_id: cb_id,
            interleaved_trellis: true,
        };
        let gu_split = MetalGatedPair::Exl3 {
            gate_trellis: ctx.upload_bytes(&g_tn).unwrap(),
            gate_suh: ctx.upload_pod(&g_suh).unwrap(),
            gate_svh: ctx.upload_pod(&g_svh).unwrap(),
            up_trellis: ctx.upload_bytes(&u_tn).unwrap(),
            up_suh: ctx.upload_pod(&u_suh).unwrap(),
            up_svh: ctx.upload_pod(&u_svh).unwrap(),
            inter: inter as u32,
            cols: hidden as u32,
            gate_k_bits: k_bits,
            gate_cb_id: cb_id,
            up_k_bits: k_bits,
            up_cb_id: cb_id,
            interleaved_trellis: false,
        };
        let down = MetalLinear::Exl3 {
            trellis: ctx.upload_bytes(&d_tn).unwrap(),
            suh: ctx.upload_pod(&d_suh).unwrap(),
            svh: ctx.upload_pod(&d_svh).unwrap(),
            rows: hidden as u32,
            cols: inter as u32,
            k_bits,
            cb_id,
        };

        for t_n in [4usize, 8] {
            let x_b = to_bf16(&det_f32_vec(t_n * hidden, &mut seed, 0.6, 0.0));
            scratch.x_norm.write_pod(0, &x_b).unwrap();
            let out_inter_tn = ctx.alloc_zeroed(t_n * hidden * 2).unwrap();
            let out_split_tn = ctx.alloc_zeroed(t_n * hidden * 2).unwrap();
            let out_inter_t1 = ctx.alloc_zeroed(hidden * 2).unwrap();

            {
                let mut cmd = ctx.command_buffer().unwrap();
                {
                    let mut enc = cmd.compute_encoder().unwrap();
                    encode_dense_ffn(
                        &mut enc,
                        &kernels,
                        &scratch,
                        &gu_interleaved,
                        &down,
                        &out_inter_tn,
                        hidden,
                        t_n,
                        0,
                        true,
                    );
                    enc.memory_barrier_buffers();
                    encode_dense_ffn(
                        &mut enc,
                        &kernels,
                        &scratch,
                        &gu_split,
                        &down,
                        &out_split_tn,
                        hidden,
                        t_n,
                        0,
                        true,
                    );
                    enc.end();
                }
                cmd.commit_and_wait().unwrap();
            }
            let mut inter_b = vec![0u16; t_n * hidden];
            let mut split_b = vec![0u16; t_n * hidden];
            out_inter_tn.read_pod(0, &mut inter_b).unwrap();
            out_split_tn.read_pod(0, &mut split_b).unwrap();
            let inter_f = to_f32(&inter_b);
            let split_f = to_f32(&split_b);
            for ti in 0..t_n {
                let cos = cosine_sim(
                    &inter_f[ti * hidden..(ti + 1) * hidden],
                    &split_f[ti * hidden..(ti + 1) * hidden],
                );
                assert!(
                    cos > 0.9999,
                    "EXL3 interleaved fused FFN T={t_n} vs split tok={ti} cos={cos}"
                );
            }

            {
                let mut cmd = ctx.command_buffer().unwrap();
                {
                    let mut enc = cmd.compute_encoder().unwrap();
                    encode_dense_ffn(
                        &mut enc,
                        &kernels,
                        &scratch,
                        &gu_interleaved,
                        &down,
                        &out_inter_t1,
                        hidden,
                        1,
                        0,
                        true,
                    );
                    enc.end();
                }
                cmd.commit_and_wait().unwrap();
            }
            let mut inter_t1_b = vec![0u16; hidden];
            out_inter_t1.read_pod(0, &mut inter_t1_b).unwrap();
            let inter_t1_f = to_f32(&inter_t1_b);
            let cos_t1 = cosine_sim(&inter_t1_f, &inter_f[..hidden]);
            assert!(
                cos_t1 > 0.9999,
                "EXL3 interleaved fused FFN T=1 vs T={t_n} cos={cos_t1}"
            );
        }
    }

    #[test]
    fn round5_exl3_epilogue4_rmsnorm_prep_and_lm_head_topk_parity() {
        let Some(_) = probe_metal_device(0) else {
            return;
        };
        let ctx = MetalContext::open(0).unwrap();
        let kernels = MetalKernels::compile_and_load(&ctx).unwrap();
        if !kernels.supports_simdgroup_matrix {
            return;
        }
        let mut cfg = ModelConfig::tiny_dense();
        cfg.hidden_size = 256;
        cfg.intermediate_size = 256;
        cfg.vocab_size = 512;
        let scratch = MetalScratch::allocate(&ctx, &cfg, 512).unwrap();

        let to_bf16 = |v: &[f32]| -> Vec<u16> {
            v.iter()
                .map(|&x| {
                    let bits = x.to_bits();
                    let lsb = (bits >> 16) & 1;
                    ((bits.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
                })
                .collect()
        };
        let to_f32 = |v: &[u16]| -> Vec<f32> {
            v.iter()
                .map(|&b| f32::from_bits((b as u32) << 16))
                .collect()
        };
        let to_f16 = |v: &[f32]| -> Vec<u16> {
            v.iter()
                .map(|&x| half::f16::from_f32(x).to_bits())
                .collect()
        };

        let (hidden, inter, vocab, k_bits) = (256usize, 256usize, 512usize, 4u32);
        let mut seed = 0x524F_554E_4435_u64;
        let rand_bytes = |len: usize, st: &mut u64| -> Vec<u8> {
            let mut out = vec![0u8; len];
            for b in &mut out {
                *st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (*st >> 24) as u8;
            }
            out
        };

        let tr_len = (inter / 16) * (hidden / 16) * (k_bits as usize) * 8 * 4;
        let g_tk = rand_bytes(tr_len, &mut seed);
        let u_tk = rand_bytes(tr_len, &mut seed);
        let d_tk = rand_bytes(tr_len, &mut seed);
        let gu_tn =
            crate::metal::weights::interleave_exl3_gate_up_trellis_tn(&g_tk, &u_tk, inter, hidden, k_bits)
                .unwrap();
        let d_tn =
            crate::metal::weights::transpose_exl3_trellis_tk_to_tn(&d_tk, hidden, inter, k_bits)
                .unwrap();

        let g_suh = to_f16(&det_f32_vec(hidden, &mut seed, 1.0, 0.0));
        let g_svh = to_f16(&det_f32_vec(inter, &mut seed, 1.0, 0.0));
        let u_suh = to_f16(&det_f32_vec(hidden, &mut seed, 1.0, 0.0));
        let u_svh = to_f16(&det_f32_vec(inter, &mut seed, 1.0, 0.0));
        let d_suh = to_f16(&det_f32_vec(inter, &mut seed, 1.0, 0.0));
        let d_svh = to_f16(&det_f32_vec(hidden, &mut seed, 1.0, 0.0));
        let g_suh_dev = ctx.upload_pod(&g_suh).unwrap();
        let u_suh_dev = ctx.upload_pod(&u_suh).unwrap();
        let norm_w = det_f32_vec(hidden, &mut seed, 0.25, 1.0);
        let norm_w_dev = ctx.upload_pod(&norm_w).unwrap();

        let gu_interleaved = MetalGatedPair::Exl3 {
            gate_trellis: ctx.upload_bytes(&gu_tn).unwrap(),
            gate_suh: g_suh_dev,
            gate_svh: ctx.upload_pod(&g_svh).unwrap(),
            up_trellis: ctx.alloc_zeroed(16).unwrap(),
            up_suh: u_suh_dev,
            up_svh: ctx.upload_pod(&u_svh).unwrap(),
            inter: inter as u32,
            cols: hidden as u32,
            gate_k_bits: k_bits,
            gate_cb_id: 2,
            up_k_bits: k_bits,
            up_cb_id: 2,
            interleaved_trellis: true,
        };
        let (g_suh_ref, u_suh_ref) = match &gu_interleaved {
            MetalGatedPair::Exl3 { gate_suh, up_suh, .. } => (gate_suh, up_suh),
            _ => unreachable!(),
        };
        let down = MetalLinear::Exl3 {
            trellis: ctx.upload_bytes(&d_tn).unwrap(),
            suh: ctx.upload_pod(&d_suh).unwrap(),
            svh: ctx.upload_pod(&d_svh).unwrap(),
            rows: hidden as u32,
            cols: inter as u32,
            k_bits,
            cb_id: 2,
        };

        for t_n in [1usize, 4] {
            let x_res_init = to_bf16(&det_f32_vec(t_n * hidden, &mut seed, 0.5, 0.0));
            let res_ref_dev = ctx.upload_pod(&x_res_init).unwrap();
            let res_fused_dev = ctx.upload_pod(&x_res_init).unwrap();
            let out_branch = ctx.alloc_zeroed(t_n * hidden * 2).unwrap();

            let norm_p = MslNormParams {
                t_count: t_n as u32,
                h_dim: hidden as u32,
                has_weight: 1,
                has_next: 0,
                has_next_weight: 0,
                eps: 1e-6,
                add_one: 0.0,
                layer_scalar: 1.0,
            };

            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder_concurrent().unwrap();
                enc.set_pipeline(&kernels.rmsnorm_bf16);
                enc.set_buffer(0, &res_ref_dev, 0);
                enc.set_buffer(1, &norm_w_dev, 0);
                enc.set_buffer(2, &scratch.x_norm, 0);
                enc.set_bytes(3, &norm_p);
                enc.dispatch_threadgroups(MtlSize::grid_1d(t_n), tg_1d(256));
                enc.memory_barrier_buffers();
                encode_dense_ffn_opts(
                    &mut enc,
                    &kernels,
                    &scratch,
                    &gu_interleaved,
                    &down,
                    &out_branch,
                    None,
                    hidden,
                    t_n,
                    2,
                    true,
                    false,
                );
                enc.memory_barrier_buffers();
                enc.set_pipeline(&kernels.residual_add_rmsnorm_bf16);
                enc.set_buffer(0, &res_ref_dev, 0);
                enc.set_buffer(1, &out_branch, 0);
                enc.set_buffer(2, &scratch.dummy, 0);
                enc.set_buffer(3, &scratch.dummy, 0);
                enc.set_bytes(
                    4,
                    &MslNormParams {
                        has_next: 0,
                        has_next_weight: 0,
                        ..norm_p
                    },
                );
                enc.dispatch_threadgroups(MtlSize::grid_1d(t_n), tg_1d(256));
                enc.memory_barrier_buffers();

                enc.set_pipeline(&kernels.exl3().rmsnorm_exl3_prep_wht128_pair_h16);
                enc.set_buffer(0, &res_fused_dev, 0);
                enc.set_buffer(1, &norm_w_dev, 0);
                enc.set_buffer(2, g_suh_ref, 0);
                enc.set_buffer(3, u_suh_ref, 0);
                enc.set_buffer(4, &scratch.exl3_x_rot, 0);
                enc.set_buffer(5, &scratch.exl3_x_rot_b, 0);
                enc.set_buffer(6, &scratch.x_norm, 0);
                enc.set_bytes(7, &norm_p);
                enc.dispatch_threadgroups(MtlSize::grid_1d(t_n), tg_1d(256));
                enc.memory_barrier_buffers();
                encode_dense_ffn_opts(
                    &mut enc,
                    &kernels,
                    &scratch,
                    &gu_interleaved,
                    &down,
                    &out_branch,
                    Some(&res_fused_dev),
                    hidden,
                    t_n,
                    2,
                    true,
                    true,
                );
                enc.end();
            }
            cmd.commit_and_wait().unwrap();

            let mut ref_b = vec![0u16; t_n * hidden];
            let mut fus_b = vec![0u16; t_n * hidden];
            res_ref_dev.read_pod(0, &mut ref_b).unwrap();
            res_fused_dev.read_pod(0, &mut fus_b).unwrap();
            let ref_f = to_f32(&ref_b);
            let fus_f = to_f32(&fus_b);
            for ti in 0..t_n {
                let cos = cosine_sim(
                    &ref_f[ti * hidden..(ti + 1) * hidden],
                    &fus_f[ti * hidden..(ti + 1) * hidden],
                );
                assert!(
                    cos > 0.9999,
                    "Round5 fused rmsnorm_prep + epilogue=4 T={t_n} tok={ti} cos={cos}"
                );
            }
        }

        let lm_tr_len = (vocab / 16) * (hidden / 16) * (k_bits as usize) * 8 * 4;
        let lm_tk = rand_bytes(lm_tr_len, &mut seed);
        let lm_tn =
            crate::metal::weights::transpose_exl3_trellis_tk_to_tn(&lm_tk, vocab, hidden, k_bits)
                .unwrap();
        let lm_suh = to_f16(&det_f32_vec(hidden, &mut seed, 1.0, 0.0));
        let lm_svh = to_f16(&det_f32_vec(vocab, &mut seed, 1.0, 0.0));

        for cb_id in [0u32, 2u32] {
            let lm_suh_dev = ctx.upload_pod(&lm_suh).unwrap();
            let lm_tr_dev = ctx.upload_bytes(&lm_tn).unwrap();
            let lm_svh_dev = ctx.upload_pod(&lm_svh).unwrap();
            let lm_exl3 = MetalLinear::Exl3 {
                trellis: lm_tr_dev,
                suh: lm_suh_dev,
                svh: lm_svh_dev,
                rows: vocab as u32,
                cols: hidden as u32,
                k_bits,
                cb_id,
            };
            let lm_suh_ref = match &lm_exl3 {
                MetalLinear::Exl3 { suh, .. } => suh,
                _ => unreachable!(),
            };
            assert!(lm_head_linear_supports_fused_topk(&lm_exl3));

            for (t_n, k_top) in [(1usize, 1usize), (3usize, 8usize)] {
                let x_res_b = to_bf16(&det_f32_vec(t_n * hidden, &mut seed, 0.6, 0.0));
                let x_res_dev = ctx.upload_pod(&x_res_b).unwrap();
                let x_norm_dev = ctx.alloc_zeroed(t_n * hidden * 2).unwrap();
                let logits_dev = ctx.alloc_zeroed(t_n * vocab * 4).unwrap();
                let n_parts = vocab.div_ceil(8).clamp(1, METAL_TOPK_PARTS_CAP);
                let softcap = 20.0f32;

                let mut cmd = ctx.command_buffer().unwrap();
                {
                    let mut enc = cmd.compute_encoder().unwrap();
                    let norm_p = MslNormParams {
                        t_count: t_n as u32,
                        h_dim: hidden as u32,
                        has_weight: 1,
                        has_next: 1,
                        has_next_weight: 0,
                        eps: 1e-6,
                        add_one: 0.0,
                        layer_scalar: 1.0,
                    };
                    enc.set_pipeline(&kernels.exl3().rmsnorm_exl3_prep_wht128_h16);
                    enc.set_buffer(0, &x_res_dev, 0);
                    enc.set_buffer(1, &norm_w_dev, 0);
                    enc.set_buffer(2, lm_suh_ref, 0);
                    enc.set_buffer(3, &scratch.exl3_x_rot, 0);
                    enc.set_buffer(4, &x_norm_dev, 0);
                    enc.set_bytes(5, &norm_p);
                    enc.dispatch_threadgroups(MtlSize::grid_1d(t_n), tg_1d(256));

                    encode_lm_head_topk_with_rot(
                        &mut enc,
                        &kernels,
                        &lm_exl3,
                        &x_norm_dev,
                        Some(&scratch.exl3_x_rot),
                        true,
                        0,
                        &scratch.lm_topk_part_scores,
                        &scratch.lm_topk_part_ids,
                        &scratch.lm_topk_out_scores,
                        &scratch.lm_topk_out_ids,
                        t_n,
                        vocab,
                        hidden,
                        n_parts,
                        k_top,
                        softcap,
                    )
                    .unwrap();

                    encode_lm_head_logits(
                        &mut enc,
                        &kernels,
                        &scratch.dummy,
                        &scratch.exl3_x_rot,
                        &lm_exl3,
                        &x_norm_dev,
                        0,
                        &logits_dev,
                        t_n,
                        vocab,
                        hidden,
                        softcap,
                    );
                    enc.end();
                }
                cmd.commit_and_wait().unwrap();

                let mut got_scores = vec![0.0f32; t_n * k_top];
                let mut got_ids = vec![0u32; t_n * k_top];
                let mut logits = vec![0.0f32; t_n * vocab];
                scratch.lm_topk_out_scores.read_pod(0, &mut got_scores).unwrap();
                scratch.lm_topk_out_ids.read_pod(0, &mut got_ids).unwrap();
                logits_dev.read_pod(0, &mut logits).unwrap();
                for ti in 0..t_n {
                    let (exp_s, exp_i) = UnifiedMetalEngine::extract_top_k_host(
                        &logits[ti * vocab..(ti + 1) * vocab],
                        k_top,
                    );
                    assert_eq!(
                        &got_ids[ti * k_top..(ti + 1) * k_top],
                        &exp_i[..],
                        "EXL3 fused topk IDs mismatch cb_id={cb_id} T={t_n} tok={ti}"
                    );
                    for j in 0..k_top {
                        let d = (got_scores[ti * k_top + j] - exp_s[j]).abs();
                        assert!(
                            d < 2e-2,
                            "EXL3 fused topk score mismatch cb_id={cb_id} T={t_n} tok={ti} j={j}: got={} exp={}",
                            got_scores[ti * k_top + j],
                            exp_s[j]
                        );
                    }
                }
            }
        }
    }
}

use crate::disk_checkpoint::SlotCheckpointPayload;
use crate::engine::RuntimeError;
use crate::loop_guard::{GuardAction, LoopGuard};
use crate::qwen4::{QuantLinear, Qwen4Profile, Qwen4RunStats};
use crate::sampling::{
    SamplingParams, TopKAdjustedOutcome, sample_logits, sample_logits_with_bias,
    sample_topk_candidates, sample_topk_candidates_with_adjustments,
};
use crate::suffix_spec::SuffixDrafter;
use crate::unified::kv_cache::{
    CachePriority, GpuPagedKvPool, HostKvPage, HostKvPageTier, SlotPageTable,
    UNIFIED_KV_PAGE_TOKENS,
};
use crate::unified::mtp::MtpEagleHead;
use crate::unified::weights::{
    UnifiedExperts, UnifiedFfnWeights, UnifiedGatedPair, UnifiedMoeWeights, UnifiedWeights,
    load_unified_weights_opts,
};
use crate::unified::{
    UnifiedKernels, UnifiedOptions, resolve_auto_quant, should_enable_pdl,
    solve_capture_calibrated_kv_pages,
};
use danlu_ir::model::{ActivationKind, LayerKind, ModelConfig};
use danlu_quant::ptx::LinearEpilogue;
use danlu_quant::{
    CudaBuffer, CudaDriverContext, CudaGraphExec, CudaPinnedBuf, CudaStream, PtxTarget,
    QuantError, TensorSource, Tokenizer,
};
use danlu_sched::spec::{AdaptiveDraftPolicy, SplitMix64};
use danlu_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, MaskResult, TokenBitmask};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

const UNIFIED_DENSE_T_CHUNK: usize = 128;
const UNIFIED_MOE_T_CHUNK: usize = 16;

pub type TopKRow = (Vec<f32>, Vec<u32>);
const UNIFIED_KV_SPLITS: usize = 16;
const UNIFIED_MAX_TOPK_PARTS: usize = 256;
const UNIFIED_MAX_GPU_TOPK: usize = 128;

pub struct UnifiedScratch {
    pub max_t_chunk: usize,
    pub tok_dev: CudaBuffer,
    pub ctrl_dev: CudaBuffer,
    pub ctrl_pinned: CudaPinnedBuf,
    pub argmax_pinned: CudaPinnedBuf,
    pub topk_scores_pinned: CudaPinnedBuf,
    pub topk_ids_pinned: CudaPinnedBuf,
    pub x_res: CudaBuffer,
    pub x_norm: CudaBuffer,
    pub q_buf: CudaBuffer,
    pub k_buf: CudaBuffer,
    pub v_buf: CudaBuffer,
    pub attn_out: CudaBuffer,
    pub branch_out: CudaBuffer,
    pub ffn_h: CudaBuffer,
    pub ffn_up_tmp: CudaBuffer,
    pub router_logits: CudaBuffer,
    pub topk_ids: CudaBuffer,
    pub topk_weights: CudaBuffer,
    pub shared_scale: CudaBuffer,
    pub uniq_ids: CudaBuffer,
    pub tok_mask: CudaBuffer,
    pub tok_weights: CudaBuffer,
    pub tok_kslots: CudaBuffer,
    pub uniq_count: CudaBuffer,
    pub csr_offsets: CudaBuffer,
    pub csr_toks: CudaBuffer,
    pub csr_weights: CudaBuffer,
    pub csr_kslots: CudaBuffer,
    pub moe_h: CudaBuffer,
    pub shared_h: CudaBuffer,
    pub shared_y: CudaBuffer,
    pub y_accum: CudaBuffer,
    pub splitk_o: CudaBuffer,
    pub splitk_m: CudaBuffer,
    pub splitk_l: CudaBuffer,
    pub lm_best_packed: CudaBuffer,
    pub lm_argmax_out: CudaBuffer,
    pub lm_topk_part_scores: CudaBuffer,
    pub lm_topk_part_ids: CudaBuffer,
    pub lm_topk_out_scores: CudaBuffer,
    pub lm_topk_out_ids: CudaBuffer,
    pub lm_logits_dev: CudaBuffer,
    pub exl3_splitk_part: CudaBuffer,
    pub quest_k_min: CudaBuffer,
    pub quest_k_max: CudaBuffer,
    pub quest_page_scores: CudaBuffer,
    pub quest_selected_pages: CudaBuffer,
    pub quest_max_pages: usize,
    pub mla_q_absorbed: CudaBuffer,
    pub mla_out_latent: CudaBuffer,
    pub mla_q_nope: CudaBuffer,
    pub mla_q_rope: CudaBuffer,
    pub mla_q_a: CudaBuffer,
    pub mla_q_a_norm: CudaBuffer,
    pub batch_slots_dev: CudaBuffer,
    pub batch_pos_dev: CudaBuffer,
    pub batch_seq_lens_dev: CudaBuffer,
    pub batch_ctrl_pinned: CudaPinnedBuf,
    pub batch_argmax_pinned: CudaPinnedBuf,
    pub total_vram_bytes: usize,
}

impl UnifiedScratch {
    pub fn allocate(
        ctx: &CudaDriverContext,
        stream: &CudaStream,
        cfg: &ModelConfig,
        can_use_csr_moe: bool,
    ) -> Result<Self, QuantError> {
        let hidden = (cfg.hidden_size as usize).max(1);
        let vocab = (cfg.vocab_size as usize).max(1);

        let mut max_q_dim = (cfg.num_heads * cfg.head_dim).max(1) as usize;
        let mut max_kv_dim = (cfg.num_kv_heads * cfg.head_dim).max(1) as usize;
        let mut max_heads = cfg.num_heads.max(1) as usize;
        let mut max_kv_heads = cfg.num_kv_heads.max(1) as usize;
        let mut max_hd = cfg.head_dim.max(1) as usize;
        for l in 0..cfg.num_layers as usize {
            let spec = cfg.layer_attn_spec(l);
            max_q_dim = max_q_dim.max((spec.num_heads * spec.head_dim) as usize);
            max_kv_dim = max_kv_dim.max((spec.num_kv_heads * spec.head_dim) as usize);
            max_heads = max_heads.max(spec.num_heads as usize);
            max_kv_heads = max_kv_heads.max(spec.num_kv_heads as usize);
            max_hd = max_hd.max(spec.head_dim as usize);
        }
        if let Some(ref mla) = cfg.mla {
            let mla_q = max_heads * ((mla.qk_nope_head_dim + mla.qk_rope_head_dim) as usize);
            let mla_v = max_heads * (mla.v_head_dim as usize);
            let mla_kv = (mla.kv_lora_rank + mla.qk_rope_head_dim) as usize;
            max_q_dim = max_q_dim.max(mla_q).max(mla_v);
            max_kv_dim = max_kv_dim.max(mla_kv);
        }

        let (moe_ne, moe_tk, moe_inter, moe_shared_inter) = match &cfg.moe {
            Some(m) => (
                m.num_experts as usize,
                m.num_experts_per_tok as usize,
                m.moe_intermediate_size as usize,
                m.shared_expert_intermediate_size.unwrap_or(0) as usize,
            ),
            None => (0, 0, 0, 0),
        };
        let max_t_chunk = if cfg.moe.is_some() && !can_use_csr_moe {
            UNIFIED_MOE_T_CHUNK
        } else {
            UNIFIED_DENSE_T_CHUNK
        };
        let max_inter = (cfg.intermediate_size as usize).max(moe_shared_inter).max(1);
        let dedup_t = max_t_chunk.min(UNIFIED_MOE_T_CHUNK);
        let max_unique = (dedup_t * moe_tk).max(1);
        let max_csr_slots = (max_t_chunk * moe_tk).max(1);

        let tok_dev = ctx.alloc(max_t_chunk * 4)?;
        let ctrl_dev = ctx.alloc(16)?;
        let ctrl_pinned = ctx.alloc_pinned(16)?;
        let argmax_pinned = ctx.alloc_pinned(4)?;
        let topk_scores_pinned = ctx.alloc_pinned(32 * UNIFIED_MAX_GPU_TOPK * 4)?;
        let topk_ids_pinned = ctx.alloc_pinned(32 * UNIFIED_MAX_GPU_TOPK * 4)?;
        let x_res = ctx.alloc(max_t_chunk * hidden * 2)?;
        let x_norm = ctx.alloc(max_t_chunk * hidden * 2)?;
        let q_buf = ctx.alloc(max_t_chunk * max_q_dim * 2)?;
        let k_buf = ctx.alloc(max_t_chunk * max_kv_dim * 2)?;
        let v_buf = ctx.alloc(max_t_chunk * max_kv_dim * 2)?;
        let attn_out = ctx.alloc(max_t_chunk * max_q_dim * 2)?;
        let branch_out = ctx.alloc(max_t_chunk * hidden * 2)?;
        let ffn_h = ctx.alloc(max_t_chunk * max_inter * 2)?;
        let ffn_up_tmp = ctx.alloc(max_t_chunk * max_inter * 2)?;

        let router_logits = ctx.alloc((max_t_chunk * moe_ne * 4).max(4))?;
        let topk_ids = ctx.alloc((max_t_chunk * moe_tk * 4).max(4))?;
        let topk_weights = ctx.alloc((max_t_chunk * moe_tk * 4).max(4))?;
        let shared_scale = ctx.alloc((max_t_chunk * 4).max(4))?;
        let uniq_ids = ctx.alloc((max_unique * 4).max(4))?;
        let tok_mask = ctx.alloc((max_unique * 4).max(4))?;
        let tok_weights = ctx.alloc((max_unique * dedup_t * 4).max(4))?;
        let tok_kslots = ctx.alloc((max_unique * dedup_t * 4).max(4))?;
        let uniq_count = ctx.alloc(4)?;
        let csr_offsets = ctx.alloc(((moe_ne + 1) * 4).max(4))?;
        let csr_toks = ctx.alloc((max_csr_slots * 4).max(4))?;
        let csr_weights = ctx.alloc((max_csr_slots * 4).max(4))?;
        let csr_kslots = ctx.alloc((max_csr_slots * 4).max(4))?;
        let moe_h = ctx.alloc(
            ((max_unique * dedup_t).max(max_csr_slots) * moe_inter * 2).max(4),
        )?;
        let shared_h = ctx.alloc((max_t_chunk * moe_shared_inter * 2).max(4))?;
        let shared_y = ctx.alloc(max_t_chunk * hidden * 2)?;
        let y_accum = ctx.alloc((max_t_chunk * moe_tk * hidden * 4).max(4))?;

        let splitk_o = ctx.alloc(UNIFIED_KV_SPLITS * max_heads * max_hd * 4)?;
        let splitk_m = ctx.alloc(UNIFIED_KV_SPLITS * max_heads * 4)?;
        let splitk_l = ctx.alloc(UNIFIED_KV_SPLITS * max_heads * 4)?;

        let lm_best_packed = ctx.alloc(max_t_chunk * 8)?;
        let lm_argmax_out = ctx.alloc(max_t_chunk * 4)?;
        let lm_topk_part_scores = ctx.alloc(max_t_chunk * UNIFIED_MAX_TOPK_PARTS * 16 * 4)?;
        let lm_topk_part_ids = ctx.alloc(max_t_chunk * UNIFIED_MAX_TOPK_PARTS * 16 * 4)?;
        let lm_topk_out_scores = ctx.alloc(32 * UNIFIED_MAX_GPU_TOPK * 4)?;
        let lm_topk_out_ids = ctx.alloc(32 * UNIFIED_MAX_GPU_TOPK * 4)?;
        let lm_logits_dev = ctx.alloc(vocab * 4)?;
        let max_exl3_rows = hidden.max(max_q_dim).max(max_kv_dim).max(max_inter);
        let exl3_splitk_part = ctx.alloc((32 * max_exl3_rows * 4 + max_exl3_rows * 2 + 256).max(256))?;
        let quest_max_pages = (cfg.max_seq_len as usize)
            .clamp(64, 32768)
            .div_ceil(UNIFIED_KV_PAGE_TOKENS)
            .max(2);
        let quest_k_min = ctx.alloc(quest_max_pages * max_kv_heads * max_hd * 2)?;
        let quest_k_max = ctx.alloc(quest_max_pages * max_kv_heads * max_hd * 2)?;
        let quest_page_scores = ctx.alloc(max_heads * quest_max_pages * 4)?;
        let quest_selected_pages = ctx.alloc(max_heads * quest_max_pages * 4)?;
        let mla_q_abs_bytes = cfg
            .mla
            .as_ref()
            .map_or(0, |m| max_heads * (m.kv_lora_rank as usize) * 2)
            .max(4);
        let mla_out_lat_bytes = cfg
            .mla
            .as_ref()
            .map_or(0, |m| max_heads * (m.kv_lora_rank as usize) * 4)
            .max(4);
        let mla_q_nope_bytes = cfg
            .mla
            .as_ref()
            .map_or(0, |m| max_t_chunk * max_heads * (m.qk_nope_head_dim as usize) * 2)
            .max(4);
        let mla_q_rope_bytes = cfg
            .mla
            .as_ref()
            .map_or(0, |m| max_t_chunk * max_heads * (m.qk_rope_head_dim as usize) * 2)
            .max(4);
        let mla_q_a_bytes = cfg
            .mla
            .as_ref()
            .and_then(|m| m.q_lora_rank)
            .map_or(0, |r| max_t_chunk * (r as usize) * 2)
            .max(4);
        let mla_q_absorbed = ctx.alloc(mla_q_abs_bytes)?;
        let mla_out_latent = ctx.alloc(mla_out_lat_bytes)?;
        let mla_q_nope = ctx.alloc(mla_q_nope_bytes)?;
        let mla_q_rope = ctx.alloc(mla_q_rope_bytes)?;
        let mla_q_a = ctx.alloc(mla_q_a_bytes)?;
        let mla_q_a_norm = ctx.alloc(mla_q_a_bytes)?;
        let batch_slots_dev = ctx.alloc(32 * 4)?;
        let batch_pos_dev = ctx.alloc(32 * 4)?;
        let batch_seq_lens_dev = ctx.alloc(32 * 4)?;
        let batch_ctrl_pinned = ctx.alloc_pinned(4 * 32 * 4)?;
        let batch_argmax_pinned = ctx.alloc_pinned(32 * 4)?;

        x_res.memset_zero_async(x_res.bytes, stream)?;
        x_norm.memset_zero_async(x_norm.bytes, stream)?;
        shared_scale.memset_zero_async(shared_scale.bytes, stream)?;
        shared_y.memset_zero_async(shared_y.bytes, stream)?;
        y_accum.memset_zero_async(y_accum.bytes, stream)?;
        stream.sync()?;

        let total_vram_bytes = tok_dev.bytes
            + ctrl_dev.bytes
            + x_res.bytes
            + x_norm.bytes
            + q_buf.bytes
            + k_buf.bytes
            + v_buf.bytes
            + attn_out.bytes
            + branch_out.bytes
            + ffn_h.bytes
            + ffn_up_tmp.bytes
            + router_logits.bytes
            + topk_ids.bytes
            + topk_weights.bytes
            + shared_scale.bytes
            + uniq_ids.bytes
            + tok_mask.bytes
            + tok_weights.bytes
            + tok_kslots.bytes
            + uniq_count.bytes
            + csr_offsets.bytes
            + csr_toks.bytes
            + csr_weights.bytes
            + csr_kslots.bytes
            + moe_h.bytes
            + shared_h.bytes
            + shared_y.bytes
            + y_accum.bytes
            + splitk_o.bytes
            + splitk_m.bytes
            + splitk_l.bytes
            + lm_best_packed.bytes
            + lm_argmax_out.bytes
            + lm_topk_part_scores.bytes
            + lm_topk_part_ids.bytes
            + lm_topk_out_scores.bytes
            + lm_topk_out_ids.bytes
            + lm_logits_dev.bytes
            + exl3_splitk_part.bytes
            + quest_k_min.bytes
            + quest_k_max.bytes
            + quest_page_scores.bytes
            + quest_selected_pages.bytes
            + mla_q_absorbed.bytes
            + mla_out_latent.bytes
            + mla_q_nope.bytes
            + mla_q_rope.bytes
            + mla_q_a.bytes
            + mla_q_a_norm.bytes
            + batch_slots_dev.bytes
            + batch_pos_dev.bytes
            + batch_seq_lens_dev.bytes;

        Ok(Self {
            max_t_chunk,
            tok_dev,
            ctrl_dev,
            ctrl_pinned,
            argmax_pinned,
            topk_scores_pinned,
            topk_ids_pinned,
            x_res,
            x_norm,
            q_buf,
            k_buf,
            v_buf,
            attn_out,
            branch_out,
            ffn_h,
            ffn_up_tmp,
            router_logits,
            topk_ids,
            topk_weights,
            shared_scale,
            uniq_ids,
            tok_mask,
            tok_weights,
            tok_kslots,
            uniq_count,
            csr_offsets,
            csr_toks,
            csr_weights,
            csr_kslots,
            moe_h,
            shared_h,
            shared_y,
            y_accum,
            splitk_o,
            splitk_m,
            splitk_l,
            lm_best_packed,
            lm_argmax_out,
            lm_topk_part_scores,
            lm_topk_part_ids,
            lm_topk_out_scores,
            lm_topk_out_ids,
            lm_logits_dev,
            exl3_splitk_part,
            quest_k_min,
            quest_k_max,
            quest_page_scores,
            quest_selected_pages,
            quest_max_pages,
            mla_q_absorbed,
            mla_out_latent,
            mla_q_nope,
            mla_q_rope,
            mla_q_a,
            mla_q_a_norm,
            batch_slots_dev,
            batch_pos_dev,
            batch_seq_lens_dev,
            batch_ctrl_pinned,
            batch_argmax_pinned,
            total_vram_bytes,
        })
    }

    #[inline]
    fn write_ctrl_pinned(&mut self, token: u32, pos: u32, seq_len: u32) {
        let buf = self.ctrl_pinned.as_mut_slice();
        buf[0..4].copy_from_slice(&token.to_le_bytes());
        buf[4..8].copy_from_slice(&pos.to_le_bytes());
        buf[8..12].copy_from_slice(&seq_len.to_le_bytes());
    }

    #[inline]
    fn write_batch_ctrl_pinned(
        &mut self,
        toks: &[u32],
        slots: &[u32],
        pos: &[u32],
        seq_lens: &[u32],
    ) {
        let buf = self.batch_ctrl_pinned.as_mut_slice();
        for (i, &v) in toks.iter().enumerate() {
            buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, &v) in slots.iter().enumerate() {
            let off = 128 + i * 4;
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, &v) in pos.iter().enumerate() {
            let off = 256 + i * 4;
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, &v) in seq_lens.iter().enumerate() {
            let off = 384 + i * 4;
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_linear(
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    mat: &QuantLinear,
    x: u64,
    out: u64,
    exl3_splitk_part_ptr: u64,
    t_count: usize,
    epi: LinearEpilogue,
    pdl: bool,
) -> Result<(), RuntimeError> {
    let t_u = t_count as u32;
    let row_div = if epi.is_gated_pair() { 4u32 } else { 8u32 };

    match mat {
        QuantLinear::Bf16 { w, rows, cols } => {
            let mut xp = x;
            let mut wp = w.dev_ptr();
            let mut op = out;
            let mut ap = 0u64;
            let mut xs = 0u64;
            let mut n_u = *rows;
            let mut c_u = *cols;
            if t_count == 1 && c_u * 4 <= 49152 {
                let gx = n_u.div_ceil(row_div);
                let smem = c_u * 4;
                if epi == LinearEpilogue::StoreBf16 {
                    let mut params = [
                        std::ptr::addr_of_mut!(xp).cast(),
                        std::ptr::addr_of_mut!(wp).cast(),
                        std::ptr::addr_of_mut!(op).cast(),
                        std::ptr::addr_of_mut!(n_u).cast(),
                        std::ptr::addr_of_mut!(c_u).cast(),
                    ];
                    // SAFETY: gemv_bf16_t1_bf16 reads cols*4 SMEM and writes out[rows] BF16.
                    unsafe {
                        kernels.gemv_bf16_t1_bf16.launch(
                            (gx, 1, 1),
                            (128, 1, 1),
                            smem,
                            stream,
                            pdl,
                            &mut params,
                        )?;
                    }
                } else {
                    let func = match epi {
                        LinearEpilogue::StoreF32 => &kernels.gemv_bf16_t1_f32,
                        LinearEpilogue::SwiGluPair => &kernels.gemv_bf16_t1_swiglu,
                        LinearEpilogue::GeGluPair => &kernels.gemv_bf16_t1_geglu,
                        _ => {
                            return Err(RuntimeError::InvalidArgument(format!(
                                "unsupported BF16 GEMV epilogue {epi:?}"
                            )));
                        }
                    };
                    let mut params = [
                        std::ptr::addr_of_mut!(xp).cast(),
                        std::ptr::addr_of_mut!(wp).cast(),
                        std::ptr::addr_of_mut!(op).cast(),
                        std::ptr::addr_of_mut!(ap).cast(),
                        std::ptr::addr_of_mut!(xs).cast(),
                        std::ptr::addr_of_mut!(n_u).cast(),
                        std::ptr::addr_of_mut!(c_u).cast(),
                    ];
                    // SAFETY: gemv_bf16_t1_universal matches 7-param signature and cols*4 dynamic SMEM.
                    unsafe {
                        func.launch((gx, 1, 1), (128, 1, 1), smem, stream, pdl, &mut params)?;
                    }
                }
                return Ok(());
            }

            let func = match epi {
                LinearEpilogue::StoreBf16 => &kernels.linear_bf16_bf16,
                LinearEpilogue::StoreF32 => &kernels.linear_bf16_f32,
                LinearEpilogue::SwiGluPair => &kernels.linear_bf16_swiglu,
                LinearEpilogue::GeGluPair => &kernels.linear_bf16_geglu,
                _ => {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "unsupported BF16 linear epilogue {epi:?}"
                    )));
                }
            };
            let mut t_reg = t_u;
            let mut params = [
                std::ptr::addr_of_mut!(xp).cast(),
                std::ptr::addr_of_mut!(wp).cast(),
                std::ptr::addr_of_mut!(op).cast(),
                std::ptr::addr_of_mut!(ap).cast(),
                std::ptr::addr_of_mut!(xs).cast(),
                std::ptr::addr_of_mut!(t_reg).cast(),
                std::ptr::addr_of_mut!(n_u).cast(),
                std::ptr::addr_of_mut!(c_u).cast(),
            ];
            // SAFETY: linear_bf16_* uses 16512 B static SMEM, grid (ceil(n/16), ceil(t/8), 1), 256 threads/CTA.
            unsafe {
                func.launch(
                    (n_u.div_ceil(16), t_u.div_ceil(8), 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut params,
                )?;
            }
            Ok(())
        }
        QuantLinear::Fp8 {
            w,
            scales,
            rows,
            cols,
        } => {
            let mut xp = x;
            let mut wp = w.dev_ptr();
            let mut sp = scales.dev_ptr();
            let mut op = out;
            let mut ap = 0u64;
            let mut xs = 0u64;
            let mut n_u = *rows;
            let mut c_u = *cols;
            if t_count == 1 && c_u * 4 <= 49152 {
                let func = match epi {
                    LinearEpilogue::StoreBf16 => &kernels.gemv_fp8_t1_bf16,
                    LinearEpilogue::StoreF32 => &kernels.gemv_fp8_t1_f32,
                    LinearEpilogue::SwiGluPair => &kernels.gemv_fp8_t1_swiglu,
                    LinearEpilogue::GeGluPair => &kernels.gemv_fp8_t1_geglu,
                    _ => {
                        return Err(RuntimeError::InvalidArgument(format!(
                            "unsupported FP8 GEMV epilogue {epi:?}"
                        )));
                    }
                };
                let mut params = [
                    std::ptr::addr_of_mut!(xp).cast(),
                    std::ptr::addr_of_mut!(wp).cast(),
                    std::ptr::addr_of_mut!(sp).cast(),
                    std::ptr::addr_of_mut!(op).cast(),
                    std::ptr::addr_of_mut!(ap).cast(),
                    std::ptr::addr_of_mut!(xs).cast(),
                    std::ptr::addr_of_mut!(n_u).cast(),
                    std::ptr::addr_of_mut!(c_u).cast(),
                ];
                // SAFETY: gemv_fp8_t1_* reads cols*4 SMEM with 128 threads/CTA.
                unsafe {
                    func.launch(
                        (n_u.div_ceil(row_div), 1, 1),
                        (128, 1, 1),
                        c_u * 4,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
                return Ok(());
            }

            if t_count >= 16
                && matches!(
                    epi,
                    LinearEpilogue::StoreBf16 | LinearEpilogue::SwiGluPair | LinearEpilogue::GeGluPair
                )
            {
                let func = match epi {
                    LinearEpilogue::StoreBf16 => &kernels.linear_fp8_t32_bf16,
                    LinearEpilogue::SwiGluPair => &kernels.linear_fp8_t32_swiglu,
                    _ => &kernels.linear_fp8_t32_geglu,
                };
                let mut t_reg = t_u;
                let mut params = [
                    std::ptr::addr_of_mut!(xp).cast(),
                    std::ptr::addr_of_mut!(wp).cast(),
                    std::ptr::addr_of_mut!(sp).cast(),
                    std::ptr::addr_of_mut!(op).cast(),
                    std::ptr::addr_of_mut!(ap).cast(),
                    std::ptr::addr_of_mut!(xs).cast(),
                    std::ptr::addr_of_mut!(t_reg).cast(),
                    std::ptr::addr_of_mut!(n_u).cast(),
                    std::ptr::addr_of_mut!(c_u).cast(),
                ];
                // SAFETY: linear_fp8_t32_* uses 8832 B static SMEM across (ceil(n/64), ceil(t/32), 1), 128 threads/CTA.
                unsafe {
                    func.launch(
                        (n_u.div_ceil(64), t_u.div_ceil(32), 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
                return Ok(());
            }

            let func = match epi {
                LinearEpilogue::StoreBf16 => &kernels.linear_fp8_bf16,
                LinearEpilogue::StoreF32 => &kernels.linear_fp8_f32,
                LinearEpilogue::SwiGluPair => &kernels.linear_fp8_swiglu,
                LinearEpilogue::GeGluPair => &kernels.linear_fp8_geglu,
                _ => {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "unsupported FP8 linear epilogue {epi:?}"
                    )));
                }
            };
            let mut t_reg = t_u;
            let mut params = [
                std::ptr::addr_of_mut!(xp).cast(),
                std::ptr::addr_of_mut!(wp).cast(),
                std::ptr::addr_of_mut!(sp).cast(),
                std::ptr::addr_of_mut!(op).cast(),
                std::ptr::addr_of_mut!(ap).cast(),
                std::ptr::addr_of_mut!(xs).cast(),
                std::ptr::addr_of_mut!(t_reg).cast(),
                std::ptr::addr_of_mut!(n_u).cast(),
                std::ptr::addr_of_mut!(c_u).cast(),
            ];
            // SAFETY: linear_fp8_* uses static 16544 B SMEM across (ceil(n/16), ceil(t/8), 1), 256 threads/CTA.
            unsafe {
                func.launch(
                    (n_u.div_ceil(16), t_u.div_ceil(8), 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut params,
                )?;
            }
            Ok(())
        }
        QuantLinear::Nvfp4 {
            packed,
            scales,
            scale2,
            rows,
            cols,
            use_hadamard,
        } => {
            let mut xp = x;
            let mut wp = packed.dev_ptr();
            let mut sp = scales.dev_ptr();
            let mut s2p = scale2.dev_ptr();
            let mut op = out;
            let mut ap = 0u64;
            let mut xs = 0u64;
            let mut n_u = *rows;
            let mut c_u = *cols;
            let mut had_u = *use_hadamard;
            let gemv_smem = 16 + c_u * 2;
            if t_count == 1 && gemv_smem <= 49152 {
                let func = match epi {
                    LinearEpilogue::StoreBf16 => &kernels.gemv_nvfp4_t1_bf16,
                    LinearEpilogue::StoreF32 => &kernels.gemv_nvfp4_t1_f32,
                    LinearEpilogue::SwiGluPair => &kernels.gemv_nvfp4_t1_swiglu,
                    LinearEpilogue::GeGluPair => &kernels.gemv_nvfp4_t1_geglu,
                    _ => {
                        return Err(RuntimeError::InvalidArgument(format!(
                            "unsupported NVFP4 GEMV epilogue {epi:?}"
                        )));
                    }
                };
                let mut params = [
                    std::ptr::addr_of_mut!(xp).cast(),
                    std::ptr::addr_of_mut!(wp).cast(),
                    std::ptr::addr_of_mut!(sp).cast(),
                    std::ptr::addr_of_mut!(s2p).cast(),
                    std::ptr::addr_of_mut!(op).cast(),
                    std::ptr::addr_of_mut!(ap).cast(),
                    std::ptr::addr_of_mut!(xs).cast(),
                    std::ptr::addr_of_mut!(n_u).cast(),
                    std::ptr::addr_of_mut!(c_u).cast(),
                    std::ptr::addr_of_mut!(had_u).cast(),
                ];
                // SAFETY: gemv_nvfp4_t1_* dynamic SMEM sized by gemv_smem with 128 threads/CTA.
                unsafe {
                    func.launch(
                        (n_u.div_ceil(row_div), 1, 1),
                        (128, 1, 1),
                        gemv_smem,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
                return Ok(());
            }

            if t_count >= 16
                && matches!(
                    epi,
                    LinearEpilogue::StoreBf16 | LinearEpilogue::SwiGluPair | LinearEpilogue::GeGluPair
                )
            {
                let func = match epi {
                    LinearEpilogue::StoreBf16 => &kernels.linear_nvfp4_t32_bf16,
                    LinearEpilogue::SwiGluPair => &kernels.linear_nvfp4_t32_swiglu,
                    _ => &kernels.linear_nvfp4_t32_geglu,
                };
                let mut t_reg = t_u;
                let mut params = [
                    std::ptr::addr_of_mut!(xp).cast(),
                    std::ptr::addr_of_mut!(wp).cast(),
                    std::ptr::addr_of_mut!(sp).cast(),
                    std::ptr::addr_of_mut!(s2p).cast(),
                    std::ptr::addr_of_mut!(op).cast(),
                    std::ptr::addr_of_mut!(ap).cast(),
                    std::ptr::addr_of_mut!(xs).cast(),
                    std::ptr::addr_of_mut!(t_reg).cast(),
                    std::ptr::addr_of_mut!(n_u).cast(),
                    std::ptr::addr_of_mut!(c_u).cast(),
                    std::ptr::addr_of_mut!(had_u).cast(),
                ];
                // SAFETY: linear_nvfp4_t32_* uses 33408 B static SMEM, grid (ceil(n/64), ceil(t/32), 1), 128 threads/CTA.
                unsafe {
                    func.launch(
                        (n_u.div_ceil(64), t_u.div_ceil(32), 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
                return Ok(());
            }

            if t_count > 1
                && epi == LinearEpilogue::StoreBf16
                && n_u >= 2048
                && launch_linear_kway_nvfp4_unified(stream, kernels, &[(mat, out)], x, t_count, pdl)?
            {
                return Ok(());
            }

            let func = match epi {
                LinearEpilogue::StoreBf16 => &kernels.linear_nvfp4_bf16,
                LinearEpilogue::StoreF32 => &kernels.linear_nvfp4_f32,
                LinearEpilogue::SwiGluPair => &kernels.linear_nvfp4_swiglu,
                LinearEpilogue::GeGluPair => &kernels.linear_nvfp4_geglu,
                _ => {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "unsupported NVFP4 linear epilogue {epi:?}"
                    )));
                }
            };
            let mut t_reg = t_u;
            let mut params = [
                std::ptr::addr_of_mut!(xp).cast(),
                std::ptr::addr_of_mut!(wp).cast(),
                std::ptr::addr_of_mut!(sp).cast(),
                std::ptr::addr_of_mut!(s2p).cast(),
                std::ptr::addr_of_mut!(op).cast(),
                std::ptr::addr_of_mut!(ap).cast(),
                std::ptr::addr_of_mut!(xs).cast(),
                std::ptr::addr_of_mut!(t_reg).cast(),
                std::ptr::addr_of_mut!(n_u).cast(),
                std::ptr::addr_of_mut!(c_u).cast(),
                std::ptr::addr_of_mut!(had_u).cast(),
            ];
            // SAFETY: linear_nvfp4_* uses 16576 B static SMEM, grid (ceil(n/16), ceil(t/8), 1), 256 threads/CTA.
            unsafe {
                func.launch(
                    (n_u.div_ceil(16), t_u.div_ceil(8), 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut params,
                )?;
            }
            Ok(())
        }
        QuantLinear::Exl3 {
            trellis,
            suh,
            svh,
            rows,
            cols,
            k_bits,
            cb_id,
        } => {
            if epi != LinearEpilogue::StoreBf16 {
                return Err(RuntimeError::InvalidArgument(format!(
                    "unsupported EXL3 linear epilogue {epi:?}"
                )));
            }
            let mut xp = x;
            let mut tp = trellis.dev_ptr();
            let mut suhp = suh.dev_ptr();
            let mut svhp = svh.dev_ptr();
            let mut op = out;
            let mut t_reg = t_u;
            let mut n_u = *rows;
            let mut c_u = *cols;
            let mut kb_u = *k_bits;
            let mut cb_u = *cb_id;
            let row_blocks = n_u.div_ceil(128);
            let k_tiles = c_u / 128;
            if t_count >= 2 && n_u.is_multiple_of(128) && c_u.is_multiple_of(128) {
                let mut params = [
                    std::ptr::addr_of_mut!(xp).cast(),
                    std::ptr::addr_of_mut!(tp).cast(),
                    std::ptr::addr_of_mut!(suhp).cast(),
                    std::ptr::addr_of_mut!(svhp).cast(),
                    std::ptr::addr_of_mut!(op).cast(),
                    std::ptr::addr_of_mut!(t_reg).cast(),
                    std::ptr::addr_of_mut!(n_u).cast(),
                    std::ptr::addr_of_mut!(c_u).cast(),
                    std::ptr::addr_of_mut!(kb_u).cast(),
                    std::ptr::addr_of_mut!(cb_u).cast(),
                ];
                // SAFETY: gemm_exl3_mt8_bf16 reuses trellis weights across MT=8 token tiles in 4096 B static SMEM.
                unsafe {
                    kernels.gemm_exl3_mt8_bf16.launch(
                        (row_blocks, t_u.div_ceil(8), 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
                return Ok(());
            }
            if t_count == 1
                && exl3_splitk_part_ptr != 0
                && n_u.is_multiple_of(128)
                && c_u.is_multiple_of(128)
                && row_blocks < 256
                && k_tiles >= 2
            {
                if (kb_u == 3 && cb_u != 2) || (kb_u == 4 && cb_u == 2) {
                    let mut x_wht_p = exl3_splitk_part_ptr;
                    let wht_bytes = (c_u * 2).div_ceil(256) * 256;
                    let mut part_p = exl3_splitk_part_ptr + u64::from(wht_bytes);
                    let mut k_splits = if row_blocks <= 16 {
                        32u32
                    } else if row_blocks <= 48 {
                        if k_tiles >= 64 { 32u32 } else { 16u32 }
                    } else {
                        8u32
                    }
                    .min(k_tiles);
                    let mut wht_params = [
                        std::ptr::addr_of_mut!(xp).cast(),
                        std::ptr::addr_of_mut!(suhp).cast(),
                        std::ptr::addr_of_mut!(x_wht_p).cast(),
                        std::ptr::addr_of_mut!(c_u).cast(),
                    ];
                    // SAFETY: exl3_wht128_vec_f16 writes cols F16 elements into x_wht_p.
                    unsafe {
                        kernels.exl3_wht128_vec_f16.launch(
                            (k_tiles.div_ceil(4), 1, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            false,
                            &mut wht_params,
                        )?;
                    }
                    if kb_u == 4 {
                        let mut part_params = [
                            std::ptr::addr_of_mut!(x_wht_p).cast(),
                            std::ptr::addr_of_mut!(tp).cast(),
                            std::ptr::addr_of_mut!(part_p).cast(),
                            std::ptr::addr_of_mut!(n_u).cast(),
                            std::ptr::addr_of_mut!(c_u).cast(),
                            std::ptr::addr_of_mut!(k_splits).cast(),
                        ];
                        // SAFETY: exl3_4bit_mul1_splitk_part_f32 uses 512 B static SMEM across (rows/128, k_splits, 1).
                        unsafe {
                            kernels.exl3_4bit_mul1_splitk_part_f32.launch(
                                (row_blocks, k_splits, 1),
                                (128, 1, 1),
                                0,
                                stream,
                                false,
                                &mut part_params,
                            )?;
                        }
                    } else {
                        let mut part_params = [
                            std::ptr::addr_of_mut!(x_wht_p).cast(),
                            std::ptr::addr_of_mut!(tp).cast(),
                            std::ptr::addr_of_mut!(part_p).cast(),
                            std::ptr::addr_of_mut!(n_u).cast(),
                            std::ptr::addr_of_mut!(c_u).cast(),
                            std::ptr::addr_of_mut!(cb_u).cast(),
                            std::ptr::addr_of_mut!(k_splits).cast(),
                        ];
                        // SAFETY: exl3_3bit_lcg_splitk_part_f32 uses 512 B static SMEM across (rows/128, k_splits, 1).
                        unsafe {
                            kernels.exl3_3bit_lcg_splitk_part_f32.launch(
                                (row_blocks, k_splits, 1),
                                (128, 1, 1),
                                0,
                                stream,
                                false,
                                &mut part_params,
                            )?;
                        }
                    }
                    let mut red_params = [
                        std::ptr::addr_of_mut!(part_p).cast(),
                        std::ptr::addr_of_mut!(svhp).cast(),
                        std::ptr::addr_of_mut!(op).cast(),
                        std::ptr::addr_of_mut!(t_reg).cast(),
                        std::ptr::addr_of_mut!(n_u).cast(),
                        std::ptr::addr_of_mut!(k_splits).cast(),
                    ];
                    // SAFETY: exl3_splitk_wht128_svh_bf16 reduces k_splits partials across (rows/128, 1, 1), 32 threads/CTA.
                    unsafe {
                        kernels.exl3_splitk_wht128_svh_bf16.launch(
                            (row_blocks, 1, 1),
                            (32, 1, 1),
                            0,
                            stream,
                            false,
                            &mut red_params,
                        )?;
                    }
                    return Ok(());
                }
                let mut k_splits = (256u32 / row_blocks.max(1)).clamp(2, 8).min(k_tiles);
                let mut part_p = exl3_splitk_part_ptr;
                if kb_u == 4 || kb_u == 3 {
                    let part_fn = if kb_u == 4 {
                        &kernels.exl3_4bit_splitk_part_f32
                    } else {
                        &kernels.exl3_3bit_splitk_part_f32
                    };
                    let mut part_params = [
                        std::ptr::addr_of_mut!(xp).cast(),
                        std::ptr::addr_of_mut!(tp).cast(),
                        std::ptr::addr_of_mut!(suhp).cast(),
                        std::ptr::addr_of_mut!(part_p).cast(),
                        std::ptr::addr_of_mut!(t_reg).cast(),
                        std::ptr::addr_of_mut!(n_u).cast(),
                        std::ptr::addr_of_mut!(c_u).cast(),
                        std::ptr::addr_of_mut!(cb_u).cast(),
                        std::ptr::addr_of_mut!(k_splits).cast(),
                    ];
                    // SAFETY: exl3_{4,3}bit_splitk_part_f32 uses 2560 B static SMEM across (rows/128, k_splits, t_u), 128 threads/CTA.
                    unsafe {
                        part_fn.launch(
                            (row_blocks, k_splits, t_u),
                            (128, 1, 1),
                            0,
                            stream,
                            false,
                            &mut part_params,
                        )?;
                    }
                } else {
                    let mut part_params = [
                        std::ptr::addr_of_mut!(xp).cast(),
                        std::ptr::addr_of_mut!(tp).cast(),
                        std::ptr::addr_of_mut!(suhp).cast(),
                        std::ptr::addr_of_mut!(part_p).cast(),
                        std::ptr::addr_of_mut!(t_reg).cast(),
                        std::ptr::addr_of_mut!(n_u).cast(),
                        std::ptr::addr_of_mut!(c_u).cast(),
                        std::ptr::addr_of_mut!(kb_u).cast(),
                        std::ptr::addr_of_mut!(cb_u).cast(),
                        std::ptr::addr_of_mut!(k_splits).cast(),
                    ];
                    // SAFETY: exl3_kbit_splitk_part_f32 uses 2560 B static SMEM across (rows/128, k_splits, t_u), 128 threads/CTA.
                    unsafe {
                        kernels.exl3_kbit_splitk_part_f32.launch(
                            (row_blocks, k_splits, t_u),
                            (128, 1, 1),
                            0,
                            stream,
                            false,
                            &mut part_params,
                        )?;
                    }
                }
                let mut red_params = [
                    std::ptr::addr_of_mut!(part_p).cast(),
                    std::ptr::addr_of_mut!(svhp).cast(),
                    std::ptr::addr_of_mut!(op).cast(),
                    std::ptr::addr_of_mut!(t_reg).cast(),
                    std::ptr::addr_of_mut!(n_u).cast(),
                    std::ptr::addr_of_mut!(k_splits).cast(),
                ];
                // SAFETY: exl3_splitk_wht128_svh_bf16 reduces k_splits partials across (rows/128, t_u, 1), 32 threads/CTA.
                unsafe {
                    kernels.exl3_splitk_wht128_svh_bf16.launch(
                        (row_blocks, t_u, 1),
                        (32, 1, 1),
                        0,
                        stream,
                        false,
                        &mut red_params,
                    )?;
                }
                return Ok(());
            }
            if kb_u != 4 {
                let mut params = [
                    std::ptr::addr_of_mut!(xp).cast(),
                    std::ptr::addr_of_mut!(tp).cast(),
                    std::ptr::addr_of_mut!(suhp).cast(),
                    std::ptr::addr_of_mut!(svhp).cast(),
                    std::ptr::addr_of_mut!(op).cast(),
                    std::ptr::addr_of_mut!(t_reg).cast(),
                    std::ptr::addr_of_mut!(n_u).cast(),
                    std::ptr::addr_of_mut!(c_u).cast(),
                    std::ptr::addr_of_mut!(kb_u).cast(),
                    std::ptr::addr_of_mut!(cb_u).cast(),
                ];
                // SAFETY: gemv_exl3_kbit_batch_bf16 uses 2560 B static SMEM across (rows/128, t_u, 1), 128 threads/CTA.
                unsafe {
                    kernels.gemv_exl3_kbit_batch_bf16.launch(
                        (row_blocks, t_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        false,
                        &mut params,
                    )?;
                }
                return Ok(());
            }
            let mut params = [
                std::ptr::addr_of_mut!(xp).cast(),
                std::ptr::addr_of_mut!(tp).cast(),
                std::ptr::addr_of_mut!(suhp).cast(),
                std::ptr::addr_of_mut!(svhp).cast(),
                std::ptr::addr_of_mut!(op).cast(),
                std::ptr::addr_of_mut!(t_reg).cast(),
                std::ptr::addr_of_mut!(n_u).cast(),
                std::ptr::addr_of_mut!(c_u).cast(),
                std::ptr::addr_of_mut!(cb_u).cast(),
            ];
            // SAFETY: gemv_exl3_4bit_batch_bf16 uses 2560 B static SMEM across (rows/128, t_u, 1), 128 threads/CTA.
            unsafe {
                kernels.gemv_exl3_4bit_batch_bf16.launch(
                    (row_blocks, t_u, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    false,
                    &mut params,
                )?;
            }
            Ok(())
        }
        QuantLinear::GgufNative {
            w,
            kind,
            rows,
            cols,
        } => {
            if epi != LinearEpilogue::StoreBf16 {
                return Err(RuntimeError::InvalidArgument(format!(
                    "unsupported GgufNative linear epilogue {epi:?}"
                )));
            }
            let r_u = *rows;
            let c_u = *cols;
            let w_p = w.dev_ptr();
            if t_count >= 2
                && exl3_splitk_part_ptr != 0
                && matches!(kind, GgufNativeKind::Q4K | GgufNativeKind::Q6K)
            {
                let mut q8_stride = (c_u + (c_u / 32) * 8).div_ceil(256) * 256;
                let mut t_off = 0usize;
                while t_off < t_count {
                    let chunk = (t_count - t_off).min(32);
                    let mut chunk_u = chunk as u32;
                    let mut x_c = x + (t_off * (c_u as usize) * 2) as u64;
                    let mut y_c = out + (t_off * (r_u as usize) * 2) as u64;
                    let mut q_p = exl3_splitk_part_ptr;
                    let mut c_m = c_u;
                    let mut q_params = [
                        std::ptr::addr_of_mut!(x_c).cast(),
                        std::ptr::addr_of_mut!(q_p).cast(),
                        std::ptr::addr_of_mut!(chunk_u).cast(),
                        std::ptr::addr_of_mut!(c_m).cast(),
                        std::ptr::addr_of_mut!(q8_stride).cast(),
                    ];
                    // SAFETY: quantize_x_bf16_to_q8_1_batch quantizes chunk_u tokens into q_p.
                    unsafe {
                        kernels.quantize_x_bf16_to_q8_1_batch.launch(
                            (c_u.div_ceil(128), chunk_u, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            false,
                            &mut q_params,
                        )?;
                    }
                    let mut w_m = w_p;
                    let mut r_m = r_u;
                    let func = if *kind == GgufNativeKind::Q4K {
                        &kernels.gemm_q4k_q8_1_mt8_bf16
                    } else {
                        &kernels.gemm_q6k_q8_1_mt8_bf16
                    };
                    let mut m_params = [
                        std::ptr::addr_of_mut!(q_p).cast(),
                        std::ptr::addr_of_mut!(w_m).cast(),
                        std::ptr::addr_of_mut!(y_c).cast(),
                        std::ptr::addr_of_mut!(chunk_u).cast(),
                        std::ptr::addr_of_mut!(r_m).cast(),
                        std::ptr::addr_of_mut!(c_m).cast(),
                        std::ptr::addr_of_mut!(q8_stride).cast(),
                    ];
                    // SAFETY: gemm_{q4k,q6k}_q8_1_mt8_bf16 computes 8 rows x 8 tokens per CTA.
                    unsafe {
                        func.launch(
                            (r_u.div_ceil(8), chunk_u.div_ceil(8), 1),
                            (128, 1, 1),
                            0,
                            stream,
                            false,
                            &mut m_params,
                        )?;
                    }
                    t_off += chunk;
                }
                return Ok(());
            }
            for ti in 0..t_count {
                let x_ti = x + (ti * (c_u as usize) * 2) as u64;
                let y_ti = out + (ti * (r_u as usize) * 2) as u64;
                if exl3_splitk_part_ptr != 0
                    && matches!(kind, GgufNativeKind::Q4K | GgufNativeKind::Q6K)
                {
                    launch_quantize_x_q8_1(stream, kernels, x_ti, exl3_splitk_part_ptr, c_u, pdl)?;
                    launch_gguf_native_gemv_q8_1_t1(
                        stream,
                        kernels,
                        *kind,
                        exl3_splitk_part_ptr,
                        w_p,
                        y_ti,
                        r_u,
                        c_u,
                        pdl,
                    )?;
                } else {
                    launch_gguf_native_gemv_t1(stream, kernels, *kind, x_ti, w_p, y_ti, r_u, c_u, pdl)?;
                }
            }
            Ok(())
        }
    }
}

fn launch_linear_kway_nvfp4_unified(
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    projs: &[(&QuantLinear, u64)],
    x: u64,
    t_count: usize,
    pdl: bool,
) -> Result<bool, RuntimeError> {
    if projs.is_empty() || projs.len() > 4 || t_count >= 16 {
        return Ok(false);
    }
    let mut wp = [0u64; 4];
    let mut ws = [0u64; 4];
    let mut s2 = [0u64; 4];
    let mut outs = [0u64; 4];
    let mut ns = [0u32; 4];
    let mut ends = [0u32; 4];
    let mut cols_ref = None;
    let mut had_ref = None;
    let mut total_rows = 0u32;
    for &(mat, _) in projs {
        let QuantLinear::Nvfp4 {
            rows,
            cols,
            use_hadamard,
            ..
        } = mat
        else {
            return Ok(false);
        };
        if let Some(c0) = cols_ref {
            if c0 != *cols || had_ref != Some(*use_hadamard) {
                return Ok(false);
            }
        } else {
            cols_ref = Some(*cols);
            had_ref = Some(*use_hadamard);
        }
        total_rows += *rows;
    }
    let mut c_u = cols_ref.unwrap_or(0);
    let gemv_smem = 16 + c_u * 2;
    let use_t1_gemv = t_count == 1 && gemv_smem <= 65536;
    let mut acc_cta = 0u32;
    let rows_per_cta = if use_t1_gemv {
        8u32
    } else if total_rows >= 2048 {
        32u32
    } else {
        16u32
    };
    for (i, &(mat, out_p)) in projs.iter().enumerate() {
        let QuantLinear::Nvfp4 {
            packed,
            scales,
            scale2,
            rows,
            ..
        } = mat
        else {
            return Ok(false);
        };
        wp[i] = packed.dev_ptr();
        ws[i] = scales.dev_ptr();
        s2[i] = scale2.dev_ptr();
        outs[i] = out_p;
        ns[i] = *rows;
        acc_cta += (*rows).div_ceil(rows_per_cta);
        ends[i] = acc_cta;
    }
    if acc_cta == 0 {
        return Ok(true);
    }
    for i in projs.len()..4 {
        wp[i] = wp[0];
        ws[i] = ws[0];
        s2[i] = s2[0];
        outs[i] = outs[0];
        ns[i] = 0;
        ends[i] = acc_cta;
    }
    let mut xp = x;
    let mut had_u = had_ref.unwrap_or(0);
    let [mut wp0, mut wp1, mut wp2, mut wp3] = wp;
    let [mut ws0, mut ws1, mut ws2, mut ws3] = ws;
    let [mut s20, mut s21, mut s22, mut s23] = s2;
    let [mut o0, mut o1, mut o2, mut o3] = outs;
    let [mut n0, mut n1, mut n2, mut n3] = ns;
    let [mut e0, mut e1, mut e2, mut e3] = ends;
    if use_t1_gemv {
        let mut params = [
            std::ptr::addr_of_mut!(xp).cast(),
            std::ptr::addr_of_mut!(wp0).cast(),
            std::ptr::addr_of_mut!(ws0).cast(),
            std::ptr::addr_of_mut!(s20).cast(),
            std::ptr::addr_of_mut!(o0).cast(),
            std::ptr::addr_of_mut!(n0).cast(),
            std::ptr::addr_of_mut!(e0).cast(),
            std::ptr::addr_of_mut!(wp1).cast(),
            std::ptr::addr_of_mut!(ws1).cast(),
            std::ptr::addr_of_mut!(s21).cast(),
            std::ptr::addr_of_mut!(o1).cast(),
            std::ptr::addr_of_mut!(n1).cast(),
            std::ptr::addr_of_mut!(e1).cast(),
            std::ptr::addr_of_mut!(wp2).cast(),
            std::ptr::addr_of_mut!(ws2).cast(),
            std::ptr::addr_of_mut!(s22).cast(),
            std::ptr::addr_of_mut!(o2).cast(),
            std::ptr::addr_of_mut!(n2).cast(),
            std::ptr::addr_of_mut!(e2).cast(),
            std::ptr::addr_of_mut!(wp3).cast(),
            std::ptr::addr_of_mut!(ws3).cast(),
            std::ptr::addr_of_mut!(s23).cast(),
            std::ptr::addr_of_mut!(o3).cast(),
            std::ptr::addr_of_mut!(n3).cast(),
            std::ptr::addr_of_mut!(e3).cast(),
            std::ptr::addr_of_mut!(c_u).cast(),
            std::ptr::addr_of_mut!(had_u).cast(),
        ];
        // SAFETY: linear_nvfp4_4way_t1 uses gemv_smem dynamic SMEM across (acc_cta, 1, 1), 128 threads/CTA.
        unsafe {
            kernels.linear_nvfp4_4way_t1.launch(
                (acc_cta, 1, 1),
                (128, 1, 1),
                gemv_smem,
                stream,
                pdl,
                &mut params,
            )?;
        }
        return Ok(true);
    }
    let mut t_u = t_count as u32;
    let mut params = [
        std::ptr::addr_of_mut!(xp).cast(),
        std::ptr::addr_of_mut!(wp0).cast(),
        std::ptr::addr_of_mut!(ws0).cast(),
        std::ptr::addr_of_mut!(s20).cast(),
        std::ptr::addr_of_mut!(o0).cast(),
        std::ptr::addr_of_mut!(n0).cast(),
        std::ptr::addr_of_mut!(e0).cast(),
        std::ptr::addr_of_mut!(wp1).cast(),
        std::ptr::addr_of_mut!(ws1).cast(),
        std::ptr::addr_of_mut!(s21).cast(),
        std::ptr::addr_of_mut!(o1).cast(),
        std::ptr::addr_of_mut!(n1).cast(),
        std::ptr::addr_of_mut!(e1).cast(),
        std::ptr::addr_of_mut!(wp2).cast(),
        std::ptr::addr_of_mut!(ws2).cast(),
        std::ptr::addr_of_mut!(s22).cast(),
        std::ptr::addr_of_mut!(o2).cast(),
        std::ptr::addr_of_mut!(n2).cast(),
        std::ptr::addr_of_mut!(e2).cast(),
        std::ptr::addr_of_mut!(wp3).cast(),
        std::ptr::addr_of_mut!(ws3).cast(),
        std::ptr::addr_of_mut!(s23).cast(),
        std::ptr::addr_of_mut!(o3).cast(),
        std::ptr::addr_of_mut!(n3).cast(),
        std::ptr::addr_of_mut!(e3).cast(),
        std::ptr::addr_of_mut!(t_u).cast(),
        std::ptr::addr_of_mut!(c_u).cast(),
        std::ptr::addr_of_mut!(had_u).cast(),
    ];
    let k_4way = if rows_per_cta == 32 {
        &kernels.linear_nvfp4_4way_32r_t8
    } else {
        &kernels.linear_nvfp4_4way_t8
    };
    // SAFETY: linear_nvfp4_4way_{t8,32r_t8} use static 16576 B SMEM across (acc_cta, ceil(t/8), 1).
    unsafe {
        k_4way.launch(
            (acc_cta, t_u.div_ceil(8), 1),
            (256, 1, 1),
            0,
            stream,
            pdl,
            &mut params,
        )?;
    }
    Ok(true)
}

pub use crate::qwen4::GgufNativeKind;

/// Launches native CUDA PTX GGUF block dequantization into BF16 (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`).
pub fn launch_gguf_native_dequant(
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    kind: GgufNativeKind,
    src_ptr: u64,
    dst_bf16_ptr: u64,
    num_blocks: u32,
    pdl: bool,
) -> Result<(), RuntimeError> {
    if num_blocks == 0 {
        return Ok(());
    }
    let func = match kind {
        GgufNativeKind::Q4K => &kernels.dequant_q4k_to_bf16,
        GgufNativeKind::Q5K => &kernels.dequant_q5k_to_bf16,
        GgufNativeKind::Q6K => &kernels.dequant_q6k_to_bf16,
        GgufNativeKind::Q8_0 => &kernels.dequant_q8_0_to_bf16,
        GgufNativeKind::Iq4Xs => {
            return Err(RuntimeError::InvalidPlan(
                "IQ4_XS native CUDA path uses gemv_iq4xs_t1_bf16 directly".into(),
            ));
        }
    };
    let mut sp = src_ptr;
    let mut dp = dst_bf16_ptr;
    let mut nb = num_blocks;
    let mut params = [
        std::ptr::addr_of_mut!(sp).cast(),
        std::ptr::addr_of_mut!(dp).cast(),
        std::ptr::addr_of_mut!(nb).cast(),
    ];
    // SAFETY: dequant_*_to_bf16 kernels process 4 blocks/CTA across (num_blocks.div_ceil(4), 1, 1) x (128, 1, 1).
    unsafe {
        func.launch(
            (num_blocks.div_ceil(4), 1, 1),
            (128, 1, 1),
            0,
            stream,
            pdl,
            &mut params,
        )?;
    }
    Ok(())
}

/// Pre-quantizes BF16 activation vector `x_bf16_ptr[cols]` once into L2-cached `x_q8_1_ptr`.
pub fn launch_quantize_x_q8_1(
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    x_bf16_ptr: u64,
    x_q8_1_ptr: u64,
    cols: u32,
    pdl: bool,
) -> Result<(), RuntimeError> {
    if cols == 0 {
        return Ok(());
    }
    let mut xp = x_bf16_ptr;
    let mut qp = x_q8_1_ptr;
    let mut c_u = cols;
    let mut params = [
        std::ptr::addr_of_mut!(xp).cast(),
        std::ptr::addr_of_mut!(qp).cast(),
        std::ptr::addr_of_mut!(c_u).cast(),
    ];
    // SAFETY: quantize_x_bf16_to_q8_1 quantizes 128 elements/CTA (4 warps x 32) into x_q8_1_ptr.
    unsafe {
        kernels.quantize_x_bf16_to_q8_1.launch(
            (cols.div_ceil(128), 1, 1),
            (128, 1, 1),
            0,
            stream,
            pdl,
            &mut params,
        )?;
    }
    Ok(())
}

/// Launches zero-SMEM L2-cached `Q8_1`-x-weight `dp4a` T=1 GEMV for `Q4_K` (8 rows/CTA) or `Q6_K` (4 rows/CTA).
#[allow(clippy::too_many_arguments)]
pub fn launch_gguf_native_gemv_q8_1_t1(
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    kind: GgufNativeKind,
    x_q8_1_ptr: u64,
    w_ptr: u64,
    y_bf16_ptr: u64,
    rows: u32,
    cols: u32,
    pdl: bool,
) -> Result<(), RuntimeError> {
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    let (func, grid_x) = match kind {
        GgufNativeKind::Q4K => (&kernels.gemv_q4k_q8_1_t1_bf16, rows.div_ceil(8)),
        GgufNativeKind::Q6K => (&kernels.gemv_q6k_q8_1_t1_bf16, rows.div_ceil(8)),
        _ => {
            return Err(RuntimeError::InvalidPlan(format!(
                "pre-quantized Q8_1 GEMV not implemented for {kind:?}"
            )));
        }
    };
    let mut xp = x_q8_1_ptr;
    let mut wp = w_ptr;
    let mut yp = y_bf16_ptr;
    let mut r_u = rows;
    let mut c_u = cols;
    let mut params = [
        std::ptr::addr_of_mut!(xp).cast(),
        std::ptr::addr_of_mut!(wp).cast(),
        std::ptr::addr_of_mut!(yp).cast(),
        std::ptr::addr_of_mut!(r_u).cast(),
        std::ptr::addr_of_mut!(c_u).cast(),
    ];
    // SAFETY: zero-SMEM Q8_1 GEMV reads L2-cached x_q8_1_ptr and emits 8 (Q4_K) or 4 (Q6_K) rows/CTA.
    unsafe {
        func.launch((grid_x, 1, 1), (128, 1, 1), 0, stream, pdl, &mut params)?;
    }
    Ok(())
}

/// Launches native CUDA PTX `T=1` GGUF Q8_1-x-weight `dp4a` GEMV (`Q4_K`/`IQ4_XS`/`Q5_K`/`Q6_K`/`Q8_0`).
#[allow(clippy::too_many_arguments)]
pub fn launch_gguf_native_gemv_t1(
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    kind: GgufNativeKind,
    x_bf16_ptr: u64,
    w_ptr: u64,
    y_bf16_ptr: u64,
    rows: u32,
    cols: u32,
    pdl: bool,
) -> Result<(), RuntimeError> {
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    let (func, dyn_smem) = match kind {
        GgufNativeKind::Q4K => (&kernels.gemv_q4k_t1_bf16, cols + (cols / 32) * 8),
        GgufNativeKind::Q5K => (&kernels.gemv_q5k_t1_bf16, cols + (cols / 32) * 8),
        GgufNativeKind::Iq4Xs => (&kernels.gemv_iq4xs_t1_bf16, cols + (cols / 32) * 4),
        GgufNativeKind::Q6K => (&kernels.gemv_q6k_t1_bf16, cols + (cols / 32) * 4),
        GgufNativeKind::Q8_0 => (&kernels.gemv_q8_0_t1_bf16, cols + (cols / 32) * 4),
    };
    if dyn_smem > 49152 {
        return Err(RuntimeError::InvalidPlan(format!(
            "native GGUF GEMV dynamic SMEM {dyn_smem} exceeds 49152 B for cols={cols}"
        )));
    }
    let mut xp = x_bf16_ptr;
    let mut wp = w_ptr;
    let mut yp = y_bf16_ptr;
    let mut r_u = rows;
    let mut c_u = cols;
    let mut params = [
        std::ptr::addr_of_mut!(xp).cast(),
        std::ptr::addr_of_mut!(wp).cast(),
        std::ptr::addr_of_mut!(yp).cast(),
        std::ptr::addr_of_mut!(r_u).cast(),
        std::ptr::addr_of_mut!(c_u).cast(),
    ];
    // SAFETY: gemv_*_t1_bf16 stages Q8_1(x) into `dyn_smem` bytes and emits 4 rows/CTA.
    unsafe {
        func.launch(
            (rows.div_ceil(4), 1, 1),
            (128, 1, 1),
            dyn_smem,
            stream,
            pdl,
            &mut params,
        )?;
    }
    Ok(())
}

/// Launches Blackwell `sm_120a` `mxf4nvf4` block-scaled MoE GEMM (with pre-Blackwell `prmt.b32` fallback).
#[allow(clippy::too_many_arguments)]
pub fn launch_moe_nvfp4_blockscale_gemm(
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    x_e2m1_ptr: u64,
    x_scales_ptr: u64,
    w_e2m1_ptr: u64,
    w_scales_ptr: u64,
    scale2_ptr: u64,
    topk_ids_ptr: u64,
    out_bf16_ptr: u64,
    t_count: u32,
    n_dim: u32,
    k_dim: u32,
    top_k: u32,
    pdl: bool,
) -> Result<(), RuntimeError> {
    if t_count == 0 || n_dim == 0 || k_dim == 0 || top_k == 0 {
        return Ok(());
    }
    let mut xe = x_e2m1_ptr;
    let mut xs = x_scales_ptr;
    let mut we = w_e2m1_ptr;
    let mut ws = w_scales_ptr;
    let mut s2 = scale2_ptr;
    let mut tids = topk_ids_ptr;
    let mut out = out_bf16_ptr;
    let mut t_u = t_count;
    let mut n_u = n_dim;
    let mut k_u = k_dim;
    let mut tk_u = top_k;
    let mut params = [
        std::ptr::addr_of_mut!(xe).cast(),
        std::ptr::addr_of_mut!(xs).cast(),
        std::ptr::addr_of_mut!(we).cast(),
        std::ptr::addr_of_mut!(ws).cast(),
        std::ptr::addr_of_mut!(s2).cast(),
        std::ptr::addr_of_mut!(tids).cast(),
        std::ptr::addr_of_mut!(out).cast(),
        std::ptr::addr_of_mut!(t_u).cast(),
        std::ptr::addr_of_mut!(n_u).cast(),
        std::ptr::addr_of_mut!(k_u).cast(),
        std::ptr::addr_of_mut!(tk_u).cast(),
    ];
    // SAFETY: moe_nvfp4_blockscale_gemm uses 128 B static SMEM, 32 threads/CTA across (ceil(n/16), t, top_k).
    unsafe {
        kernels.moe_nvfp4_blockscale_gemm.launch(
            (n_dim.div_ceil(16), t_count, top_k),
            (32, 1, 1),
            0,
            stream,
            pdl,
            &mut params,
        )?;
    }
    Ok(())
}

/// Measures driver-retained CUDA Graph pool VRAM via a dry capture (`ninfer` pattern).
fn calibrate_graph_capture_overhead_bytes(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &UnifiedKernels,
) -> Result<usize, RuntimeError> {
    let tmp = ctx.alloc(16)?;
    tmp.memset_zero_async(16, stream)?;
    stream.sync()?;
    let (free_before, _) = ctx.mem_free_total()?;
    let mut ptr = tmp.dev_ptr();
    let mut n_u = 0u32;
    let mut cap_f = 0.0f32;
    let mut params = [
        std::ptr::addr_of_mut!(ptr).cast(),
        std::ptr::addr_of_mut!(n_u).cast(),
        std::ptr::addr_of_mut!(cap_f).cast(),
    ];
    stream.begin_capture()?;
    // SAFETY: n_u == 0 makes logit_softcap_f32 exit immediately inside dry graph capture.
    unsafe {
        kernels
            .logit_softcap_f32
            .launch((1, 1, 1), (256, 1, 1), 0, stream, false, &mut params)?;
    }
    let exec = stream.end_capture_instantiate()?;
    exec.launch(stream)?;
    stream.sync()?;
    let (free_after, _) = ctx.mem_free_total()?;
    drop(exec);
    Ok(free_before.saturating_sub(free_after))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_gated_pair(
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    pair: &UnifiedGatedPair,
    x: u64,
    out: u64,
    up_tmp: u64,
    x_q8_1_ptr: u64,
    t_count: usize,
    epi: LinearEpilogue,
    pdl: bool,
) -> Result<(), RuntimeError> {
    let t_u = t_count as u32;
    let mut xp = x;
    let mut op = out;
    let mut ap = 0u64;
    let mut xs = 0u64;
    match pair {
        UnifiedGatedPair::Bf16 { w, inter, cols } => {
            let mut wp = w.dev_ptr();
            let mut n_u = *inter;
            let mut c_u = *cols;
            if t_count == 1 && c_u * 4 <= 49152 {
                let func = match epi {
                    LinearEpilogue::GeGluPair => &kernels.gemv_bf16_t1_geglu,
                    _ => &kernels.gemv_bf16_t1_swiglu,
                };
                let mut params = [
                    std::ptr::addr_of_mut!(xp).cast(),
                    std::ptr::addr_of_mut!(wp).cast(),
                    std::ptr::addr_of_mut!(op).cast(),
                    std::ptr::addr_of_mut!(ap).cast(),
                    std::ptr::addr_of_mut!(xs).cast(),
                    std::ptr::addr_of_mut!(n_u).cast(),
                    std::ptr::addr_of_mut!(c_u).cast(),
                ];
                // SAFETY: gemv_bf16_t1_{swiglu,geglu} reads 2*inter rows with cols*4 SMEM.
                unsafe {
                    func.launch(
                        (n_u.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        c_u * 4,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
                return Ok(());
            }
            let func = match epi {
                LinearEpilogue::GeGluPair => &kernels.linear_bf16_geglu,
                _ => &kernels.linear_bf16_swiglu,
            };
            let mut t_reg = t_u;
            let mut params = [
                std::ptr::addr_of_mut!(xp).cast(),
                std::ptr::addr_of_mut!(wp).cast(),
                std::ptr::addr_of_mut!(op).cast(),
                std::ptr::addr_of_mut!(ap).cast(),
                std::ptr::addr_of_mut!(xs).cast(),
                std::ptr::addr_of_mut!(t_reg).cast(),
                std::ptr::addr_of_mut!(n_u).cast(),
                std::ptr::addr_of_mut!(c_u).cast(),
            ];
            // SAFETY: linear_bf16_{swiglu,geglu} computes 16 pairs/CTA across 8-token chunks.
            unsafe {
                func.launch(
                    (n_u.div_ceil(16), t_u.div_ceil(8), 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut params,
                )?;
            }
            Ok(())
        }
        UnifiedGatedPair::Fp8 {
            w,
            scales,
            inter,
            cols,
        } => {
            let mut wp = w.dev_ptr();
            let mut sp = scales.dev_ptr();
            let mut n_u = *inter;
            let mut c_u = *cols;
            if t_count == 1 && c_u * 4 <= 49152 {
                let func = match epi {
                    LinearEpilogue::GeGluPair => &kernels.gemv_fp8_t1_geglu,
                    _ => &kernels.gemv_fp8_t1_swiglu,
                };
                let mut params = [
                    std::ptr::addr_of_mut!(xp).cast(),
                    std::ptr::addr_of_mut!(wp).cast(),
                    std::ptr::addr_of_mut!(sp).cast(),
                    std::ptr::addr_of_mut!(op).cast(),
                    std::ptr::addr_of_mut!(ap).cast(),
                    std::ptr::addr_of_mut!(xs).cast(),
                    std::ptr::addr_of_mut!(n_u).cast(),
                    std::ptr::addr_of_mut!(c_u).cast(),
                ];
                // SAFETY: gemv_fp8_t1_{swiglu,geglu} computes 4 pairs/CTA with cols*4 SMEM.
                unsafe {
                    func.launch(
                        (n_u.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        c_u * 4,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
                return Ok(());
            }
            if t_count >= 16 {
                let func = match epi {
                    LinearEpilogue::GeGluPair => &kernels.linear_fp8_t32_geglu,
                    _ => &kernels.linear_fp8_t32_swiglu,
                };
                let mut t_reg = t_u;
                let mut params = [
                    std::ptr::addr_of_mut!(xp).cast(),
                    std::ptr::addr_of_mut!(wp).cast(),
                    std::ptr::addr_of_mut!(sp).cast(),
                    std::ptr::addr_of_mut!(op).cast(),
                    std::ptr::addr_of_mut!(ap).cast(),
                    std::ptr::addr_of_mut!(xs).cast(),
                    std::ptr::addr_of_mut!(t_reg).cast(),
                    std::ptr::addr_of_mut!(n_u).cast(),
                    std::ptr::addr_of_mut!(c_u).cast(),
                ];
                // SAFETY: linear_fp8_t32_{swiglu,geglu} computes 64 pairs/CTA across 32-token chunks.
                unsafe {
                    func.launch(
                        (n_u.div_ceil(64), t_u.div_ceil(32), 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
                return Ok(());
            }
            let func = match epi {
                LinearEpilogue::GeGluPair => &kernels.linear_fp8_geglu,
                _ => &kernels.linear_fp8_swiglu,
            };
            let mut t_reg = t_u;
            let mut params = [
                std::ptr::addr_of_mut!(xp).cast(),
                std::ptr::addr_of_mut!(wp).cast(),
                std::ptr::addr_of_mut!(sp).cast(),
                std::ptr::addr_of_mut!(op).cast(),
                std::ptr::addr_of_mut!(ap).cast(),
                std::ptr::addr_of_mut!(xs).cast(),
                std::ptr::addr_of_mut!(t_reg).cast(),
                std::ptr::addr_of_mut!(n_u).cast(),
                std::ptr::addr_of_mut!(c_u).cast(),
            ];
            // SAFETY: linear_fp8_{swiglu,geglu} computes 16 pairs/CTA across 8-token chunks.
            unsafe {
                func.launch(
                    (n_u.div_ceil(16), t_u.div_ceil(8), 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut params,
                )?;
            }
            Ok(())
        }
        UnifiedGatedPair::Nvfp4 {
            packed,
            scales,
            scale2,
            inter,
            cols,
            use_hadamard,
        } => {
            let mut wp = packed.dev_ptr();
            let mut sp = scales.dev_ptr();
            let mut s2p = scale2.dev_ptr();
            let mut n_u = *inter;
            let mut c_u = *cols;
            let mut had_u = *use_hadamard;
            let gemv_smem = 16 + c_u * 2;
            if t_count == 1 && gemv_smem <= 49152 {
                let func = match epi {
                    LinearEpilogue::GeGluPair => &kernels.gemv_nvfp4_t1_geglu,
                    _ => &kernels.gemv_nvfp4_t1_swiglu,
                };
                let mut params = [
                    std::ptr::addr_of_mut!(xp).cast(),
                    std::ptr::addr_of_mut!(wp).cast(),
                    std::ptr::addr_of_mut!(sp).cast(),
                    std::ptr::addr_of_mut!(s2p).cast(),
                    std::ptr::addr_of_mut!(op).cast(),
                    std::ptr::addr_of_mut!(ap).cast(),
                    std::ptr::addr_of_mut!(xs).cast(),
                    std::ptr::addr_of_mut!(n_u).cast(),
                    std::ptr::addr_of_mut!(c_u).cast(),
                    std::ptr::addr_of_mut!(had_u).cast(),
                ];
                // SAFETY: gemv_nvfp4_t1_{swiglu,geglu} computes 4 pairs/CTA with gemv_smem SMEM.
                unsafe {
                    func.launch(
                        (n_u.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        gemv_smem,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
                return Ok(());
            }
            if t_count >= 16 {
                let func = match epi {
                    LinearEpilogue::GeGluPair => &kernels.linear_nvfp4_t32_geglu,
                    _ => &kernels.linear_nvfp4_t32_swiglu,
                };
                let mut t_reg = t_u;
                let mut params = [
                    std::ptr::addr_of_mut!(xp).cast(),
                    std::ptr::addr_of_mut!(wp).cast(),
                    std::ptr::addr_of_mut!(sp).cast(),
                    std::ptr::addr_of_mut!(s2p).cast(),
                    std::ptr::addr_of_mut!(op).cast(),
                    std::ptr::addr_of_mut!(ap).cast(),
                    std::ptr::addr_of_mut!(xs).cast(),
                    std::ptr::addr_of_mut!(t_reg).cast(),
                    std::ptr::addr_of_mut!(n_u).cast(),
                    std::ptr::addr_of_mut!(c_u).cast(),
                    std::ptr::addr_of_mut!(had_u).cast(),
                ];
                // SAFETY: linear_nvfp4_t32_{swiglu,geglu} computes 64 pairs/CTA across 32-token chunks.
                unsafe {
                    func.launch(
                        (n_u.div_ceil(64), t_u.div_ceil(32), 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
                return Ok(());
            }
            let func = match epi {
                LinearEpilogue::GeGluPair => &kernels.linear_nvfp4_geglu,
                _ => &kernels.linear_nvfp4_swiglu,
            };
            let mut t_reg = t_u;
            let mut params = [
                std::ptr::addr_of_mut!(xp).cast(),
                std::ptr::addr_of_mut!(wp).cast(),
                std::ptr::addr_of_mut!(sp).cast(),
                std::ptr::addr_of_mut!(s2p).cast(),
                std::ptr::addr_of_mut!(op).cast(),
                std::ptr::addr_of_mut!(ap).cast(),
                std::ptr::addr_of_mut!(xs).cast(),
                std::ptr::addr_of_mut!(t_reg).cast(),
                std::ptr::addr_of_mut!(n_u).cast(),
                std::ptr::addr_of_mut!(c_u).cast(),
                std::ptr::addr_of_mut!(had_u).cast(),
            ];
            // SAFETY: linear_nvfp4_{swiglu,geglu} computes 16 pairs/CTA across 8-token chunks.
            unsafe {
                func.launch(
                    (n_u.div_ceil(16), t_u.div_ceil(8), 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut params,
                )?;
            }
            Ok(())
        }
        UnifiedGatedPair::GgufNative {
            gate_w,
            gate_kind,
            up_w,
            up_kind,
            inter,
            cols,
        } => {
            let r_u = *inter;
            let c_u = *cols;
            let gw_p = gate_w.dev_ptr();
            let uw_p = up_w.dev_ptr();
            let both_fast = matches!(gate_kind, GgufNativeKind::Q4K | GgufNativeKind::Q6K)
                && matches!(up_kind, GgufNativeKind::Q4K | GgufNativeKind::Q6K);
            if t_count == 1
                && x_q8_1_ptr != 0
                && *gate_kind == GgufNativeKind::Q4K
                && *up_kind == GgufNativeKind::Q4K
                && matches!(epi, LinearEpilogue::SwiGluPair)
            {
                launch_quantize_x_q8_1(stream, kernels, x, x_q8_1_ptr, c_u, pdl)?;
                let mut xq_p = x_q8_1_ptr;
                let mut gw_m = gw_p;
                let mut uw_m = uw_p;
                let mut y_m = out;
                let mut r_m = r_u;
                let mut c_m = c_u;
                let mut params = [
                    std::ptr::addr_of_mut!(xq_p).cast(),
                    std::ptr::addr_of_mut!(gw_m).cast(),
                    std::ptr::addr_of_mut!(uw_m).cast(),
                    std::ptr::addr_of_mut!(y_m).cast(),
                    std::ptr::addr_of_mut!(r_m).cast(),
                    std::ptr::addr_of_mut!(c_m).cast(),
                ];
                // SAFETY: gemv_q4k_q8_1_swiglu_t1_bf16 fuses gate+up+SiLU across 8 rows/CTA.
                unsafe {
                    kernels.gemv_q4k_q8_1_swiglu_t1_bf16.launch(
                        (r_u.div_ceil(8), 1, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
                return Ok(());
            }
            if t_count >= 2 && both_fast && x_q8_1_ptr != 0 {
                let mut q8_stride = (c_u + (c_u / 32) * 8).div_ceil(256) * 256;
                let mut t_off = 0usize;
                while t_off < t_count {
                    let chunk = (t_count - t_off).min(32);
                    let mut chunk_u = chunk as u32;
                    let mut x_c = x + (t_off * (c_u as usize) * 2) as u64;
                    let mut g_c = out + (t_off * (r_u as usize) * 2) as u64;
                    let mut u_c = up_tmp + (t_off * (r_u as usize) * 2) as u64;
                    let mut q_p = x_q8_1_ptr;
                    let mut c_m = c_u;
                    let mut q_params = [
                        std::ptr::addr_of_mut!(x_c).cast(),
                        std::ptr::addr_of_mut!(q_p).cast(),
                        std::ptr::addr_of_mut!(chunk_u).cast(),
                        std::ptr::addr_of_mut!(c_m).cast(),
                        std::ptr::addr_of_mut!(q8_stride).cast(),
                    ];
                    // SAFETY: quantize_x_bf16_to_q8_1_batch quantizes chunk_u tokens once for gate+up.
                    unsafe {
                        kernels.quantize_x_bf16_to_q8_1_batch.launch(
                            (c_u.div_ceil(128), chunk_u, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            false,
                            &mut q_params,
                        )?;
                    }
                    let mut r_m = r_u;
                    for (kind_p, w_ptr, y_ptr) in [
                        (*gate_kind, gw_p, &mut g_c),
                        (*up_kind, uw_p, &mut u_c),
                    ] {
                        let mut w_m = w_ptr;
                        let func = if kind_p == GgufNativeKind::Q4K {
                            &kernels.gemm_q4k_q8_1_mt8_bf16
                        } else {
                            &kernels.gemm_q6k_q8_1_mt8_bf16
                        };
                        let mut m_params = [
                            std::ptr::addr_of_mut!(q_p).cast(),
                            std::ptr::addr_of_mut!(w_m).cast(),
                            std::ptr::addr_of_mut!(*y_ptr).cast(),
                            std::ptr::addr_of_mut!(chunk_u).cast(),
                            std::ptr::addr_of_mut!(r_m).cast(),
                            std::ptr::addr_of_mut!(c_m).cast(),
                            std::ptr::addr_of_mut!(q8_stride).cast(),
                        ];
                        // SAFETY: gemm_{q4k,q6k}_q8_1_mt8_bf16 computes 8 rows x 8 tokens per CTA.
                        unsafe {
                            func.launch(
                                (r_u.div_ceil(8), chunk_u.div_ceil(8), 1),
                                (128, 1, 1),
                                0,
                                stream,
                                false,
                                &mut m_params,
                            )?;
                        }
                    }
                    t_off += chunk;
                }
            } else {
                for ti in 0..t_count {
                    let x_ti = x + (ti * (c_u as usize) * 2) as u64;
                    let g_ti = out + (ti * (r_u as usize) * 2) as u64;
                    let u_ti = up_tmp + (ti * (r_u as usize) * 2) as u64;
                    if both_fast && x_q8_1_ptr != 0 {
                        launch_quantize_x_q8_1(stream, kernels, x_ti, x_q8_1_ptr, c_u, pdl)?;
                        launch_gguf_native_gemv_q8_1_t1(
                            stream, kernels, *gate_kind, x_q8_1_ptr, gw_p, g_ti, r_u, c_u, pdl,
                        )?;
                        launch_gguf_native_gemv_q8_1_t1(
                            stream, kernels, *up_kind, x_q8_1_ptr, uw_p, u_ti, r_u, c_u, pdl,
                        )?;
                    } else {
                        launch_gguf_native_gemv_t1(stream, kernels, *gate_kind, x_ti, gw_p, g_ti, r_u, c_u, pdl)?;
                        launch_gguf_native_gemv_t1(stream, kernels, *up_kind, x_ti, uw_p, u_ti, r_u, c_u, pdl)?;
                    }
                }
            }
            let mut g_p = out;
            let mut u_p = up_tmp;
            let mut o_p = out;
            let mut count_u = t_u * r_u;
            let mut is_geglu = u32::from(matches!(epi, LinearEpilogue::GeGluPair));
            let mut act_params = [
                std::ptr::addr_of_mut!(g_p).cast(),
                std::ptr::addr_of_mut!(u_p).cast(),
                std::ptr::addr_of_mut!(o_p).cast(),
                std::ptr::addr_of_mut!(count_u).cast(),
                std::ptr::addr_of_mut!(is_geglu).cast(),
            ];
            // SAFETY: act_mul_bf16 computes out[i] = act(gate[i]) * up[i] across count_u BF16 elements.
            unsafe {
                kernels.act_mul_bf16.launch(
                    (count_u.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut act_params,
                )?;
            }
            Ok(())
        }
        UnifiedGatedPair::Exl3 {
            gate,
            up,
            inter,
            ..
        } => {
            let r_u = *inter;
            launch_linear(
                stream,
                kernels,
                gate,
                x,
                out,
                x_q8_1_ptr,
                t_count,
                LinearEpilogue::StoreBf16,
                pdl,
            )?;
            launch_linear(
                stream,
                kernels,
                up,
                x,
                up_tmp,
                x_q8_1_ptr,
                t_count,
                LinearEpilogue::StoreBf16,
                pdl,
            )?;
            let mut g_p = out;
            let mut u_p = up_tmp;
            let mut o_p = out;
            let mut count_u = t_u * r_u;
            let mut is_geglu = u32::from(matches!(epi, LinearEpilogue::GeGluPair));
            let mut act_params = [
                std::ptr::addr_of_mut!(g_p).cast(),
                std::ptr::addr_of_mut!(u_p).cast(),
                std::ptr::addr_of_mut!(o_p).cast(),
                std::ptr::addr_of_mut!(count_u).cast(),
                std::ptr::addr_of_mut!(is_geglu).cast(),
            ];
            // SAFETY: act_mul_bf16 computes out[i] = act(gate[i]) * up[i] across count_u BF16 elements.
            unsafe {
                kernels.act_mul_bf16.launch(
                    (count_u.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut act_params,
                )?;
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_moe_ffn(
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    moe: &UnifiedMoeWeights,
    scratch: &UnifiedScratch,
    hidden: usize,
    t_count: usize,
    act_kind: u32,
    pdl: bool,
) -> Result<(), RuntimeError> {
    let t_u = t_count as u32;
    let h_u = hidden as u32;
    let ne_u = moe.num_experts;
    let tk_u = moe.top_k;
    let inter_u = moe.expert_inter;
    let mut act_u = act_kind;

    let mut x_p = scratch.x_norm.dev_ptr();
    let mut rl_p = scratch.router_logits.dev_ptr();
    launch_linear(
        stream,
        kernels,
        &moe.router_w,
        x_p,
        rl_p,
        0,
        t_count,
        LinearEpilogue::StoreF32,
        pdl,
    )?;

    let mut sgw_p = moe.shared_gate_w.as_ref().map_or(0u64, CudaBuffer::dev_ptr);
    let mut ssc_p = if moe.shared_gate_w.is_some() {
        scratch.shared_scale.dev_ptr()
    } else {
        0u64
    };
    let mut tids_p = scratch.topk_ids.dev_ptr();
    let mut tw_p = scratch.topk_weights.dev_ptr();
    let mut norm_pk_u = u32::from(moe.norm_topk_prob);
    let mut h_u_mut = h_u;
    let mut t_u_mut = t_u;
    let mut ne_u_mut = ne_u;
    let mut tk_u_mut = tk_u;
    let mut inter_u_mut = inter_u;

    let mut rt_params = [
        std::ptr::addr_of_mut!(rl_p).cast(),
        std::ptr::addr_of_mut!(x_p).cast(),
        std::ptr::addr_of_mut!(sgw_p).cast(),
        std::ptr::addr_of_mut!(tids_p).cast(),
        std::ptr::addr_of_mut!(tw_p).cast(),
        std::ptr::addr_of_mut!(ssc_p).cast(),
        std::ptr::addr_of_mut!(t_u_mut).cast(),
        std::ptr::addr_of_mut!(ne_u_mut).cast(),
        std::ptr::addr_of_mut!(tk_u_mut).cast(),
        std::ptr::addr_of_mut!(h_u_mut).cast(),
        std::ptr::addr_of_mut!(norm_pk_u).cast(),
    ];
    // SAFETY: moe_route_and_shared_gate computes softmax+top_k routing across t_u tokens.
    unsafe {
        kernels.moe_route_and_shared_gate.launch(
            (t_u, 1, 1),
            (256, 1, 1),
            0,
            stream,
            pdl,
            &mut rt_params,
        )?;
    }

    let mut moeh_p = scratch.moe_h.dev_ptr();
    let mut yacc_p = scratch.y_accum.dev_ptr();

    if t_count == 1 {
        match &moe.experts {
            UnifiedExperts::Bf16 { gate_up_w, down_w } => {
                let mut gu_p = gate_up_w.dev_ptr();
                let mut up_params = [
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(tids_p).cast(),
                    std::ptr::addr_of_mut!(gu_p).cast(),
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(act_u).cast(),
                ];
                // SAFETY: moe_up_act_bf16_t1 processes 8 rows/CTA with 4096 B static SMEM.
                unsafe {
                    kernels.moe_up_act_bf16_t1.launch(
                        (inter_u.div_ceil(8), tk_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut up_params,
                    )?;
                }
                let mut dn_p = down_w.dev_ptr();
                let mut dn_params = [
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(tids_p).cast(),
                    std::ptr::addr_of_mut!(tw_p).cast(),
                    std::ptr::addr_of_mut!(dn_p).cast(),
                    std::ptr::addr_of_mut!(yacc_p).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                ];
                // SAFETY: moe_down_combine_bf16_t1 processes 8 rows/CTA with 4096 B static SMEM.
                unsafe {
                    kernels.moe_down_combine_bf16_t1.launch(
                        (h_u.div_ceil(8), tk_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut dn_params,
                    )?;
                }
            }
            UnifiedExperts::Fp8 {
                gate_up_w,
                gate_up_scales,
                down_w,
                down_scales,
            } => {
                let mut gu_p = gate_up_w.dev_ptr();
                let mut gus_p = gate_up_scales.dev_ptr();
                let mut up_params = [
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(tids_p).cast(),
                    std::ptr::addr_of_mut!(gu_p).cast(),
                    std::ptr::addr_of_mut!(gus_p).cast(),
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(act_u).cast(),
                ];
                // SAFETY: moe_up_act_fp8_t1 processes 8 rows/CTA with 4096 B static SMEM.
                unsafe {
                    kernels.moe_up_act_fp8_t1.launch(
                        (inter_u.div_ceil(8), tk_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut up_params,
                    )?;
                }
                let mut dn_p = down_w.dev_ptr();
                let mut dns_p = down_scales.dev_ptr();
                let mut dn_params = [
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(tids_p).cast(),
                    std::ptr::addr_of_mut!(tw_p).cast(),
                    std::ptr::addr_of_mut!(dn_p).cast(),
                    std::ptr::addr_of_mut!(dns_p).cast(),
                    std::ptr::addr_of_mut!(yacc_p).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                ];
                // SAFETY: moe_down_combine_fp8_t1 processes 8 rows/CTA with 4096 B static SMEM.
                unsafe {
                    kernels.moe_down_combine_fp8_t1.launch(
                        (h_u.div_ceil(8), tk_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut dn_params,
                    )?;
                }
            }
            UnifiedExperts::Nvfp4 {
                gate_up_packed,
                gate_up_scales,
                gate_scale2,
                up_scale2,
                down_packed,
                down_scales,
                down_scale2,
            } => {
                let mut gup_p = gate_up_packed.dev_ptr();
                let mut gus_p = gate_up_scales.dev_ptr();
                let mut gs2_p = gate_scale2.dev_ptr();
                let mut us2_p = up_scale2.dev_ptr();
                let mut up_params = [
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(tids_p).cast(),
                    std::ptr::addr_of_mut!(gup_p).cast(),
                    std::ptr::addr_of_mut!(gus_p).cast(),
                    std::ptr::addr_of_mut!(gs2_p).cast(),
                    std::ptr::addr_of_mut!(us2_p).cast(),
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(act_u).cast(),
                ];
                // SAFETY: moe_up_act_nvfp4_t1 processes 16 rows/CTA with 16608 B static SMEM.
                unsafe {
                    kernels.moe_up_act_nvfp4_t1.launch(
                        (inter_u.div_ceil(16), tk_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut up_params,
                    )?;
                }
                let mut dnp_p = down_packed.dev_ptr();
                let mut dns_p = down_scales.dev_ptr();
                let mut ds2_p = down_scale2.dev_ptr();
                let mut dn_params = [
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(tids_p).cast(),
                    std::ptr::addr_of_mut!(tw_p).cast(),
                    std::ptr::addr_of_mut!(dnp_p).cast(),
                    std::ptr::addr_of_mut!(dns_p).cast(),
                    std::ptr::addr_of_mut!(ds2_p).cast(),
                    std::ptr::addr_of_mut!(yacc_p).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                ];
                // SAFETY: moe_down_combine_nvfp4_t1 processes 32 rows/CTA with 8384 B static SMEM.
                unsafe {
                    kernels.moe_down_combine_nvfp4_t1.launch(
                        (h_u.div_ceil(32), tk_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut dn_params,
                    )?;
                }
            }
            UnifiedExperts::Exl3 {
                gate_trellis,
                gate_suh,
                gate_svh,
                up_trellis,
                up_suh,
                up_svh,
                down_trellis,
                down_suh,
                down_svh,
                cb_id,
            } => {
                let mut gtr_p = gate_trellis.dev_ptr();
                let mut gsu_p = gate_suh.dev_ptr();
                let mut gsv_p = gate_svh.dev_ptr();
                let mut utr_p = up_trellis.dev_ptr();
                let mut usu_p = up_suh.dev_ptr();
                let mut usv_p = up_svh.dev_ptr();
                let mut cb_u = *cb_id;
                let mut up_params = [
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(tids_p).cast(),
                    std::ptr::addr_of_mut!(gtr_p).cast(),
                    std::ptr::addr_of_mut!(gsu_p).cast(),
                    std::ptr::addr_of_mut!(gsv_p).cast(),
                    std::ptr::addr_of_mut!(utr_p).cast(),
                    std::ptr::addr_of_mut!(usu_p).cast(),
                    std::ptr::addr_of_mut!(usv_p).cast(),
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(act_u).cast(),
                    std::ptr::addr_of_mut!(cb_u).cast(),
                ];
                // SAFETY: moe_up_act_exl3_t1 processes 128 rows/CTA with 3072 B static SMEM.
                unsafe {
                    kernels.moe_up_act_exl3_t1.launch(
                        (inter_u.div_ceil(128), tk_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut up_params,
                    )?;
                }
                let mut dtr_p = down_trellis.dev_ptr();
                let mut dsu_p = down_suh.dev_ptr();
                let mut dsv_p = down_svh.dev_ptr();
                let mut dn_params = [
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(tids_p).cast(),
                    std::ptr::addr_of_mut!(tw_p).cast(),
                    std::ptr::addr_of_mut!(dtr_p).cast(),
                    std::ptr::addr_of_mut!(dsu_p).cast(),
                    std::ptr::addr_of_mut!(dsv_p).cast(),
                    std::ptr::addr_of_mut!(yacc_p).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(cb_u).cast(),
                ];
                // SAFETY: moe_down_combine_exl3_t1 processes 128 rows/CTA with 2560 B static SMEM.
                unsafe {
                    kernels.moe_down_combine_exl3_t1.launch(
                        (h_u.div_ceil(128), tk_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut dn_params,
                    )?;
                }
            }
        }
    } else if t_count > UNIFIED_MOE_T_CHUNK {
        let UnifiedExperts::Nvfp4 {
            gate_up_packed,
            gate_up_scales,
            gate_scale2,
            up_scale2,
            down_packed,
            down_scales,
            down_scale2,
        } = &moe.experts
        else {
            return Err(RuntimeError::InvalidArgument(
                "CSR MoE prefill requires NVFP4 experts".into(),
            ));
        };
        let mut off_p = scratch.csr_offsets.dev_ptr();
        let mut ctok_p = scratch.csr_toks.dev_ptr();
        let mut cw_p = scratch.csr_weights.dev_ptr();
        let mut cks_p = scratch.csr_kslots.dev_ptr();
        let mut csr_params = [
            std::ptr::addr_of_mut!(tids_p).cast(),
            std::ptr::addr_of_mut!(tw_p).cast(),
            std::ptr::addr_of_mut!(off_p).cast(),
            std::ptr::addr_of_mut!(ctok_p).cast(),
            std::ptr::addr_of_mut!(cw_p).cast(),
            std::ptr::addr_of_mut!(cks_p).cast(),
            std::ptr::addr_of_mut!(t_u_mut).cast(),
            std::ptr::addr_of_mut!(tk_u_mut).cast(),
            std::ptr::addr_of_mut!(ne_u_mut).cast(),
        ];
        // SAFETY: moe_build_csr groups [t_u, top_k] into CSR buffers sized for max_t_chunk * top_k.
        unsafe {
            kernels.moe_build_csr.launch(
                (1, 1, 1),
                (256, 1, 1),
                0,
                stream,
                pdl,
                &mut csr_params,
            )?;
        }
        let mut gup_p = gate_up_packed.dev_ptr();
        let mut gus_p = gate_up_scales.dev_ptr();
        let mut gs2_p = gate_scale2.dev_ptr();
        let mut us2_p = up_scale2.dev_ptr();
        let mut up_params = [
            std::ptr::addr_of_mut!(x_p).cast(),
            std::ptr::addr_of_mut!(off_p).cast(),
            std::ptr::addr_of_mut!(ctok_p).cast(),
            std::ptr::addr_of_mut!(gup_p).cast(),
            std::ptr::addr_of_mut!(gus_p).cast(),
            std::ptr::addr_of_mut!(gs2_p).cast(),
            std::ptr::addr_of_mut!(us2_p).cast(),
            std::ptr::addr_of_mut!(moeh_p).cast(),
            std::ptr::addr_of_mut!(h_u_mut).cast(),
            std::ptr::addr_of_mut!(inter_u_mut).cast(),
        ];
        // SAFETY: moe_up_swiglu_nvfp4_csr iterates expert CSR ranges in 8-token MMA waves.
        unsafe {
            kernels.moe_up_swiglu_nvfp4_csr.launch(
                (inter_u.div_ceil(16), ne_u, 1),
                (256, 1, 1),
                0,
                stream,
                pdl,
                &mut up_params,
            )?;
        }
        let mut dnp_p = down_packed.dev_ptr();
        let mut dns_p = down_scales.dev_ptr();
        let mut ds2_p = down_scale2.dev_ptr();
        let mut dn_params = [
            std::ptr::addr_of_mut!(moeh_p).cast(),
            std::ptr::addr_of_mut!(off_p).cast(),
            std::ptr::addr_of_mut!(ctok_p).cast(),
            std::ptr::addr_of_mut!(cw_p).cast(),
            std::ptr::addr_of_mut!(cks_p).cast(),
            std::ptr::addr_of_mut!(dnp_p).cast(),
            std::ptr::addr_of_mut!(dns_p).cast(),
            std::ptr::addr_of_mut!(ds2_p).cast(),
            std::ptr::addr_of_mut!(yacc_p).cast(),
            std::ptr::addr_of_mut!(h_u_mut).cast(),
            std::ptr::addr_of_mut!(inter_u_mut).cast(),
            std::ptr::addr_of_mut!(tk_u_mut).cast(),
        ];
        // SAFETY: moe_down_combine_nvfp4_csr scatters weighted expert outputs into y_accum[t, k, h].
        unsafe {
            kernels.moe_down_combine_nvfp4_csr.launch(
                (h_u.div_ceil(32), ne_u, 1),
                (256, 1, 1),
                0,
                stream,
                pdl,
                &mut dn_params,
            )?;
        }
    } else {
        let mut uid_p = scratch.uniq_ids.dev_ptr();
        let mut tmask_p = scratch.tok_mask.dev_ptr();
        let mut uwt_p = scratch.tok_weights.dev_ptr();
        let mut uks_p = scratch.tok_kslots.dev_ptr();
        let mut ucnt_p = scratch.uniq_count.dev_ptr();
        let mut cmp_params = [
            std::ptr::addr_of_mut!(tids_p).cast(),
            std::ptr::addr_of_mut!(tw_p).cast(),
            std::ptr::addr_of_mut!(uid_p).cast(),
            std::ptr::addr_of_mut!(tmask_p).cast(),
            std::ptr::addr_of_mut!(uwt_p).cast(),
            std::ptr::addr_of_mut!(uks_p).cast(),
            std::ptr::addr_of_mut!(ucnt_p).cast(),
            std::ptr::addr_of_mut!(t_u_mut).cast(),
            std::ptr::addr_of_mut!(tk_u_mut).cast(),
            std::ptr::addr_of_mut!(ne_u_mut).cast(),
        ];
        // SAFETY: moe_compact_unique reduces [t_u, top_k] into deduplicated expert tables.
        unsafe {
            kernels.moe_compact_unique.launch(
                (1, 1, 1),
                (256, 1, 1),
                0,
                stream,
                pdl,
                &mut cmp_params,
            )?;
        }

        let max_u = t_u * tk_u;
        match &moe.experts {
            UnifiedExperts::Bf16 { gate_up_w, down_w } => {
                let mut gu_p = gate_up_w.dev_ptr();
                let mut up_params = [
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(uid_p).cast(),
                    std::ptr::addr_of_mut!(tmask_p).cast(),
                    std::ptr::addr_of_mut!(ucnt_p).cast(),
                    std::ptr::addr_of_mut!(gu_p).cast(),
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(t_u_mut).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(act_u).cast(),
                ];
                // SAFETY: moe_up_act_bf16_dedup writes deduplicated activated expert tiles.
                unsafe {
                    kernels.moe_up_act_bf16_dedup.launch(
                        (inter_u.div_ceil(8), max_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut up_params,
                    )?;
                }
                let mut dn_p = down_w.dev_ptr();
                let mut dn_params = [
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(uid_p).cast(),
                    std::ptr::addr_of_mut!(tmask_p).cast(),
                    std::ptr::addr_of_mut!(uwt_p).cast(),
                    std::ptr::addr_of_mut!(uks_p).cast(),
                    std::ptr::addr_of_mut!(ucnt_p).cast(),
                    std::ptr::addr_of_mut!(dn_p).cast(),
                    std::ptr::addr_of_mut!(yacc_p).cast(),
                    std::ptr::addr_of_mut!(t_u_mut).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(tk_u_mut).cast(),
                ];
                // SAFETY: moe_down_combine_bf16_dedup writes weighted y_accum[t, kslot, d].
                unsafe {
                    kernels.moe_down_combine_bf16_dedup.launch(
                        (h_u.div_ceil(8), max_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut dn_params,
                    )?;
                }
            }
            UnifiedExperts::Fp8 {
                gate_up_w,
                gate_up_scales,
                down_w,
                down_scales,
            } => {
                let mut gu_p = gate_up_w.dev_ptr();
                let mut gus_p = gate_up_scales.dev_ptr();
                let mut up_params = [
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(uid_p).cast(),
                    std::ptr::addr_of_mut!(tmask_p).cast(),
                    std::ptr::addr_of_mut!(ucnt_p).cast(),
                    std::ptr::addr_of_mut!(gu_p).cast(),
                    std::ptr::addr_of_mut!(gus_p).cast(),
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(t_u_mut).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(act_u).cast(),
                ];
                // SAFETY: moe_up_act_fp8_dedup writes deduplicated activated expert tiles.
                unsafe {
                    kernels.moe_up_act_fp8_dedup.launch(
                        (inter_u.div_ceil(8), max_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut up_params,
                    )?;
                }
                let mut dn_p = down_w.dev_ptr();
                let mut dns_p = down_scales.dev_ptr();
                let mut dn_params = [
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(uid_p).cast(),
                    std::ptr::addr_of_mut!(tmask_p).cast(),
                    std::ptr::addr_of_mut!(uwt_p).cast(),
                    std::ptr::addr_of_mut!(uks_p).cast(),
                    std::ptr::addr_of_mut!(ucnt_p).cast(),
                    std::ptr::addr_of_mut!(dn_p).cast(),
                    std::ptr::addr_of_mut!(dns_p).cast(),
                    std::ptr::addr_of_mut!(yacc_p).cast(),
                    std::ptr::addr_of_mut!(t_u_mut).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(tk_u_mut).cast(),
                ];
                // SAFETY: moe_down_combine_fp8_dedup writes weighted y_accum[t, kslot, d].
                unsafe {
                    kernels.moe_down_combine_fp8_dedup.launch(
                        (h_u.div_ceil(8), max_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut dn_params,
                    )?;
                }
            }
            UnifiedExperts::Nvfp4 {
                gate_up_packed,
                gate_up_scales,
                gate_scale2,
                up_scale2,
                down_packed,
                down_scales,
                down_scale2,
            } => {
                let mut gup_p = gate_up_packed.dev_ptr();
                let mut gus_p = gate_up_scales.dev_ptr();
                let mut gs2_p = gate_scale2.dev_ptr();
                let mut us2_p = up_scale2.dev_ptr();
                let mut up_params = [
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(uid_p).cast(),
                    std::ptr::addr_of_mut!(tmask_p).cast(),
                    std::ptr::addr_of_mut!(ucnt_p).cast(),
                    std::ptr::addr_of_mut!(gup_p).cast(),
                    std::ptr::addr_of_mut!(gus_p).cast(),
                    std::ptr::addr_of_mut!(gs2_p).cast(),
                    std::ptr::addr_of_mut!(us2_p).cast(),
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(t_u_mut).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(act_u).cast(),
                ];
                // SAFETY: moe_up_act_nvfp4_dedup processes 16 rows/CTA with 16608 B SMEM.
                unsafe {
                    kernels.moe_up_act_nvfp4_dedup.launch(
                        (inter_u.div_ceil(16), max_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut up_params,
                    )?;
                }
                let mut dnp_p = down_packed.dev_ptr();
                let mut dns_p = down_scales.dev_ptr();
                let mut ds2_p = down_scale2.dev_ptr();
                let mut dn_params = [
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(uid_p).cast(),
                    std::ptr::addr_of_mut!(tmask_p).cast(),
                    std::ptr::addr_of_mut!(uwt_p).cast(),
                    std::ptr::addr_of_mut!(uks_p).cast(),
                    std::ptr::addr_of_mut!(ucnt_p).cast(),
                    std::ptr::addr_of_mut!(dnp_p).cast(),
                    std::ptr::addr_of_mut!(dns_p).cast(),
                    std::ptr::addr_of_mut!(ds2_p).cast(),
                    std::ptr::addr_of_mut!(yacc_p).cast(),
                    std::ptr::addr_of_mut!(t_u_mut).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(tk_u_mut).cast(),
                ];
                // SAFETY: moe_down_combine_nvfp4_dedup processes 32 rows/CTA with 8384 B SMEM.
                unsafe {
                    kernels.moe_down_combine_nvfp4_dedup.launch(
                        (h_u.div_ceil(32), max_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut dn_params,
                    )?;
                }
            }
            UnifiedExperts::Exl3 {
                gate_trellis,
                gate_suh,
                gate_svh,
                up_trellis,
                up_suh,
                up_svh,
                down_trellis,
                down_suh,
                down_svh,
                cb_id,
            } => {
                let mut gtr_p = gate_trellis.dev_ptr();
                let mut gsu_p = gate_suh.dev_ptr();
                let mut gsv_p = gate_svh.dev_ptr();
                let mut utr_p = up_trellis.dev_ptr();
                let mut usu_p = up_suh.dev_ptr();
                let mut usv_p = up_svh.dev_ptr();
                let mut cb_u = *cb_id;
                let mut up_params = [
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(uid_p).cast(),
                    std::ptr::addr_of_mut!(tmask_p).cast(),
                    std::ptr::addr_of_mut!(ucnt_p).cast(),
                    std::ptr::addr_of_mut!(gtr_p).cast(),
                    std::ptr::addr_of_mut!(gsu_p).cast(),
                    std::ptr::addr_of_mut!(gsv_p).cast(),
                    std::ptr::addr_of_mut!(utr_p).cast(),
                    std::ptr::addr_of_mut!(usu_p).cast(),
                    std::ptr::addr_of_mut!(usv_p).cast(),
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(t_u_mut).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(act_u).cast(),
                    std::ptr::addr_of_mut!(cb_u).cast(),
                ];
                // SAFETY: moe_up_act_exl3_dedup processes 128 rows/CTA with 3072 B static SMEM.
                unsafe {
                    kernels.moe_up_act_exl3_dedup.launch(
                        (inter_u.div_ceil(128), max_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut up_params,
                    )?;
                }
                let mut dtr_p = down_trellis.dev_ptr();
                let mut dsu_p = down_suh.dev_ptr();
                let mut dsv_p = down_svh.dev_ptr();
                let mut dn_params = [
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(uid_p).cast(),
                    std::ptr::addr_of_mut!(tmask_p).cast(),
                    std::ptr::addr_of_mut!(uwt_p).cast(),
                    std::ptr::addr_of_mut!(uks_p).cast(),
                    std::ptr::addr_of_mut!(ucnt_p).cast(),
                    std::ptr::addr_of_mut!(dtr_p).cast(),
                    std::ptr::addr_of_mut!(dsu_p).cast(),
                    std::ptr::addr_of_mut!(dsv_p).cast(),
                    std::ptr::addr_of_mut!(yacc_p).cast(),
                    std::ptr::addr_of_mut!(t_u_mut).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(tk_u_mut).cast(),
                    std::ptr::addr_of_mut!(cb_u).cast(),
                ];
                // SAFETY: moe_down_combine_exl3_dedup processes 128 rows/CTA with 2560 B static SMEM.
                unsafe {
                    kernels.moe_down_combine_exl3_dedup.launch(
                        (h_u.div_ceil(128), max_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut dn_params,
                    )?;
                }
            }
        }
    }

    let mut sy_p = 0u64;
    if let (Some(shared_gu), Some(shared_dn)) = (&moe.shared_gate_up, &moe.shared_down) {
        let epi = if act_kind == 0 {
            LinearEpilogue::SwiGluPair
        } else {
            LinearEpilogue::GeGluPair
        };
        launch_gated_pair(
            stream,
            kernels,
            shared_gu,
            x_p,
            scratch.shared_h.dev_ptr(),
            scratch.ffn_up_tmp.dev_ptr(),
            scratch.exl3_splitk_part.dev_ptr(),
            t_count,
            epi,
            pdl,
        )?;
        sy_p = scratch.shared_y.dev_ptr();
        launch_linear(
            stream,
            kernels,
            shared_dn,
            scratch.shared_h.dev_ptr(),
            sy_p,
            scratch.exl3_splitk_part.dev_ptr(),
            t_count,
            LinearEpilogue::StoreBf16,
            pdl,
        )?;
    }

    let mut out_p = scratch.branch_out.dev_ptr();
    let mut red_params = [
        std::ptr::addr_of_mut!(yacc_p).cast(),
        std::ptr::addr_of_mut!(sy_p).cast(),
        std::ptr::addr_of_mut!(ssc_p).cast(),
        std::ptr::addr_of_mut!(out_p).cast(),
        std::ptr::addr_of_mut!(t_u_mut).cast(),
        std::ptr::addr_of_mut!(h_u_mut).cast(),
        std::ptr::addr_of_mut!(tk_u_mut).cast(),
    ];
    // SAFETY: moe_reduce_bf16 writes branch_out[t_u, h_u] cleanly without atomics.
    unsafe {
        kernels.moe_reduce_bf16.launch(
            (h_u.div_ceil(256), t_u, 1),
            (256, 1, 1),
            0,
            stream,
            pdl,
            &mut red_params,
        )?;
    }
    Ok(())
}

pub struct UnifiedEngine {
    pub ctx: Arc<CudaDriverContext>,
    pub stream: CudaStream,
    pub target: PtxTarget,
    pub config: ModelConfig,
    pub opts: UnifiedOptions,
    pub kernels: UnifiedKernels,
    pub weights: UnifiedWeights,
    pub kv_mgr: SlotPageTable,
    pub kv_pool: GpuPagedKvPool,
    pub host_kv_tier: HostKvPageTier,
    pub mtp_head: Option<MtpEagleHead>,
    pub scratch: UnifiedScratch,
    decode_graphs: HashMap<(usize, bool), CudaGraphExec>,
    greedy_decode_graphs: HashMap<(usize, bool), CudaGraphExec>,
    topk_decode_graphs: HashMap<(usize, bool, usize), CudaGraphExec>,
    batch_greedy_graphs: HashMap<usize, CudaGraphExec>,
    batch_topk_graphs: HashMap<(usize, usize), CudaGraphExec>,
    pub quest_page_budget: Option<usize>,
    pub calibrated_graph_vram_bytes: usize,
    measured_d2d_gb_s: f64,
    sm_count: u32,
}

impl UnifiedEngine {
    pub fn open_from_source(
        source: &dyn TensorSource,
        cfg: ModelConfig,
        opts: UnifiedOptions,
    ) -> Result<Self, RuntimeError> {
        let ctx = CudaDriverContext::open(opts.device_ordinal)?;
        ctx.make_current()?;
        let target = PtxTarget::from_device(&ctx.info);
        let stream = ctx.new_stream()?;
        let measured_d2d_gb_s = ctx.measure_d2d_bandwidth_gb_s(32 << 20, 12).unwrap_or(0.0);
        let kernels = UnifiedKernels::compile_and_load(&ctx, target)?;

        let (free_vram, _) = ctx.mem_free_total()?;
        let quant_mode = resolve_auto_quant(&cfg, target, free_vram, opts.quant);
        let prefer_native_gguf = opts.quant == crate::unified::UnifiedQuantPref::Auto
            && ([
                "blk.0.attn_q.weight",
                "blk.0.ffn_gate.weight",
                "blk.0.attn_kv_a_mqa.weight",
            ]
            .iter()
            .any(|name| source.tensor_meta(name).and_then(|m| m.ggml_type).is_some())
                || [
                    "model.layers.0.self_attn.q_proj.trellis",
                    "model.layers.0.mlp.gate_proj.trellis",
                ]
                .iter()
                .any(|name| source.tensor_meta(name).is_some()));
        let weights = load_unified_weights_opts(
            source,
            &cfg,
            &ctx,
            &stream,
            &kernels,
            quant_mode,
            None,
            prefer_native_gguf,
        )?;

        let max_slots = opts.max_slots.clamp(1, 32);
        let max_seq_len = opts.max_seq_len.clamp(64, cfg.max_seq_len.max(64) as usize);
        let desired_pages_per_slot = max_seq_len.div_ceil(UNIFIED_KV_PAGE_TOKENS).max(2);
        let desired_total_pages = (max_slots * desired_pages_per_slot).max(16);

        let calibrated_graph_vram_bytes = if opts.use_graphs {
            calibrate_graph_capture_overhead_bytes(&ctx, &stream, &kernels).unwrap_or(0)
        } else {
            0
        };
        let (post_free_vram, total_vram) = ctx.mem_free_total().unwrap_or((0, 0));
        let resolved_kv_mode =
            opts.kv_cache
                .resolve_with_vram(&cfg, desired_total_pages, post_free_vram as u64);
        let per_page_bytes = crate::unified::estimate_kv_cache_bytes_for_mode(
            &cfg,
            UNIFIED_KV_PAGE_TOKENS,
            1,
            resolved_kv_mode,
        )
        .max(1);
        let memory_budget_bytes = opts.effective_memory_budget_bytes(total_vram as u64, 90);
        let used_vram = total_vram.saturating_sub(post_free_vram) as u64;
        let kv_plan = solve_capture_calibrated_kv_pages(
            post_free_vram as u64,
            memory_budget_bytes,
            used_vram,
            calibrated_graph_vram_bytes as u64,
            per_page_bytes,
            desired_total_pages,
            crate::placement::detect_wddm_or_wsl2(),
        );
        if let Some(budget) = memory_budget_bytes {
            let min_kv_bytes = crate::unified::estimate_kv_cache_bytes_for_mode(
                &cfg,
                max_seq_len,
                1,
                resolved_kv_mode,
            );
            if used_vram
                .saturating_add(calibrated_graph_vram_bytes as u64)
                .saturating_add(min_kv_bytes)
                > budget
            {
                return Err(RuntimeError::InvalidPlan(format!(
                    "CUDA memory budget exceeded: used {:.2} GiB + graph_calib {:.2} GiB + min KV {:.2} GiB > budget {:.2} GiB; lower --max-seq, use compressed --kv-cache, or override --memory-budget-gib 0",
                    (used_vram as f64) / (1024.0 * 1024.0 * 1024.0),
                    (calibrated_graph_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                    (min_kv_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                    (budget as f64) / (1024.0 * 1024.0 * 1024.0),
                )));
            }
        }
        let total_pages = kv_plan.max_pages.max(max_slots * 2);
        let max_pages_per_slot = (total_pages / max_slots).clamp(2, desired_pages_per_slot);
        let kv_mgr = SlotPageTable::new(max_slots, total_pages, max_pages_per_slot)?;
        let kv_pool = GpuPagedKvPool::allocate(
            &ctx,
            &stream,
            &cfg,
            total_pages,
            max_slots,
            max_pages_per_slot,
            resolved_kv_mode,
        )?;
        let has_exl3_moe = weights.layers.iter().any(|lw| {
            matches!(
                lw.ffn,
                UnifiedFfnWeights::Moe(ref m) if matches!(m.experts, UnifiedExperts::Exl3 { .. })
            )
        });
        let can_use_csr_moe = !has_exl3_moe
            && cfg.moe.as_ref().is_some_and(|m| m.num_experts <= 256)
            && cfg.activation == danlu_ir::model::ActivationKind::SiLu
            && matches!(
                weights.quant_mode,
                crate::DenseQuantMode::Nvfp4 | crate::DenseQuantMode::Nvfp4NoHad
            );
        let mtp_head = MtpEagleHead::try_load(source, &cfg, &ctx, &stream, &kernels, quant_mode)?;
        let scratch = UnifiedScratch::allocate(&ctx, &stream, &cfg, can_use_csr_moe)?;
        let sm_count = ctx.info.sm_count.max(1) as u32;
        if ctx.info.persisting_l2_max_bytes > 0 {
            let persist_cap = ctx.info.persisting_l2_max_bytes.min(48 * 1024 * 1024);
            ctx.set_persisting_l2_cache_size(persist_cap)?;
            let pin_bytes = scratch.x_res.bytes.min(persist_cap);
            if pin_bytes > 0 {
                stream.set_l2_persisting_window(scratch.x_res.dev_ptr(), pin_bytes, 1.0)?;
            }
        }

        Ok(Self {
            ctx,
            stream,
            target,
            config: cfg,
            opts,
            kernels,
            weights,
            kv_mgr,
            kv_pool,
            host_kv_tier: HostKvPageTier::new(1024 * 1024 * 1024),
            mtp_head,
            scratch,
            decode_graphs: HashMap::new(),
            greedy_decode_graphs: HashMap::new(),
            topk_decode_graphs: HashMap::new(),
            batch_greedy_graphs: HashMap::new(),
            batch_topk_graphs: HashMap::new(),
            quest_page_budget: None,
            calibrated_graph_vram_bytes,
            measured_d2d_gb_s,
            sm_count,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn device_name(&self) -> &str {
        &self.ctx.info.name
    }

    pub fn quant_mode(&self) -> &'static str {
        match self.weights.quant_mode {
            crate::qwen4::DenseQuantMode::Bf16 => "bf16",
            crate::qwen4::DenseQuantMode::Fp8 => "fp8",
            crate::qwen4::DenseQuantMode::Nvfp4 | crate::qwen4::DenseQuantMode::Nvfp4NoHad => {
                "nvfp4"
            }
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
        self.kv_pool.invalidate_slot_overlay(slot, &self.stream)?;
        Ok(())
    }

    pub fn rewind_slot(&mut self, slot: usize, new_len: usize) -> Result<(), RuntimeError> {
        self.kv_mgr.rewind_slot(slot, new_len)?;
        self.kv_pool.invalidate_slot_overlay(slot, &self.stream)?;
        Ok(())
    }

    pub fn set_use_graphs(&mut self, use_graphs: bool) {
        self.opts.use_graphs = use_graphs;
    }

    pub fn set_quest_page_budget(&mut self, budget: Option<usize>) {
        self.quest_page_budget = budget.filter(|&b| b >= 3);
    }

    /// Executes the 3-stage CUDA FlashMLA matrix-absorption latent decode pipeline
    /// (`mla_absorb_q_bf16` -> `mla_latent_decode_bf16` -> `mla_project_v_bf16`) for one layer.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_latent_decode_step(
        &self,
        q_nope_ptr: u64,
        q_rope_ptr: u64,
        w_uk_ptr: u64,
        w_uv_ptr: u64,
        latent_kv_ptr: u64,
        out_v_ptr: u64,
        num_heads: u32,
        seq_len: u32,
        d_nope: u32,
        d_kv_lora: u32,
        d_rope: u32,
        d_v: u32,
        scale: f32,
    ) -> Result<(), RuntimeError> {
        if num_heads == 0 || seq_len == 0 || d_kv_lora == 0 {
            return Ok(());
        }
        let pdl = should_enable_pdl(self.opts.use_pdl, self.ctx.info.cc_major, self.sm_count, 1, num_heads);
        let mut qn_p = q_nope_ptr;
        let mut wuk_p = w_uk_ptr;
        let mut qabs_p = self.scratch.mla_q_absorbed.dev_ptr();
        let mut qr_p = q_rope_ptr;
        let mut lkv_p = latent_kv_ptr;
        let mut olat_p = self.scratch.mla_out_latent.dev_ptr();
        let mut wuv_p = w_uv_ptr;
        let mut ov_p = out_v_ptr;
        let mut nh_u = num_heads;
        let mut sl_u = seq_len;
        let mut dn_u = d_nope;
        let mut dl_u = d_kv_lora;
        let mut dr_u = d_rope;
        let mut dv_u = d_v;
        let mut sc_f = scale;

        let mut abs_params = [
            std::ptr::addr_of_mut!(qn_p).cast(),
            std::ptr::addr_of_mut!(wuk_p).cast(),
            std::ptr::addr_of_mut!(qabs_p).cast(),
            std::ptr::addr_of_mut!(nh_u).cast(),
            std::ptr::addr_of_mut!(dn_u).cast(),
            std::ptr::addr_of_mut!(dl_u).cast(),
        ];
        // SAFETY: mla_absorb_q_bf16 writes [num_heads, d_kv_lora] into scratch.mla_q_absorbed.
        unsafe {
            self.kernels.mla_absorb_q_bf16.launch(
                (d_kv_lora.div_ceil(128), num_heads, 1),
                (128, 1, 1),
                0,
                &self.stream,
                pdl,
                &mut abs_params,
            )?;
        }

        let mut dec_params = [
            std::ptr::addr_of_mut!(qabs_p).cast(),
            std::ptr::addr_of_mut!(qr_p).cast(),
            std::ptr::addr_of_mut!(lkv_p).cast(),
            std::ptr::addr_of_mut!(olat_p).cast(),
            std::ptr::addr_of_mut!(nh_u).cast(),
            std::ptr::addr_of_mut!(sl_u).cast(),
            std::ptr::addr_of_mut!(dl_u).cast(),
            std::ptr::addr_of_mut!(dr_u).cast(),
            std::ptr::addr_of_mut!(sc_f).cast(),
        ];
        // SAFETY: mla_latent_decode_bf16 uses 5136 B static SMEM to attend over latent_kv into scratch.mla_out_latent.
        unsafe {
            self.kernels.mla_latent_decode_bf16.launch(
                (num_heads, 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                pdl,
                &mut dec_params,
            )?;
        }

        let mut pv_params = [
            std::ptr::addr_of_mut!(olat_p).cast(),
            std::ptr::addr_of_mut!(wuv_p).cast(),
            std::ptr::addr_of_mut!(ov_p).cast(),
            std::ptr::addr_of_mut!(nh_u).cast(),
            std::ptr::addr_of_mut!(dv_u).cast(),
            std::ptr::addr_of_mut!(dl_u).cast(),
        ];
        // SAFETY: mla_project_v_bf16 projects out_latent[num_heads, d_kv_lora] into out_v[num_heads, d_v].
        unsafe {
            self.kernels.mla_project_v_bf16.launch(
                (d_v.div_ceil(4), num_heads, 1),
                (128, 1, 1),
                0,
                &self.stream,
                pdl,
                &mut pv_params,
            )?;
        }
        Ok(())
    }

    /// Runs CUDA Quest page-bound refresh, upper-bound page scoring, sink+local-pinned
    /// top-K selection, and sparse paged GQA decode for one attention layer.
    #[allow(clippy::too_many_arguments)]
    fn launch_quest_sparse_attention_decode(
        stream: &CudaStream,
        kernels: &UnifiedKernels,
        scratch: &UnifiedScratch,
        q_ptr: u64,
        kp_ptr: u64,
        vp_ptr: u64,
        pt_ptr: u64,
        aout_ptr: u64,
        n_heads: u32,
        n_kv: u32,
        hdim: u32,
        seq_len: u32,
        num_pages: u32,
        top_k_pages: u32,
        scale: f32,
        pdl: bool,
    ) -> Result<(), RuntimeError> {
        let mut q_p = q_ptr;
        let mut kp_p = kp_ptr;
        let mut vp_p = vp_ptr;
        let mut pt_p = pt_ptr;
        let mut aout_p = aout_ptr;
        let mut kmin_p = scratch.quest_k_min.dev_ptr();
        let mut kmax_p = scratch.quest_k_max.dev_ptr();
        let mut psc_p = scratch.quest_page_scores.dev_ptr();
        let mut sel_p = scratch.quest_selected_pages.dev_ptr();
        let mut np_u = num_pages;
        let mut tk_u = top_k_pages;
        let mut pt_tok_u = UNIFIED_KV_PAGE_TOKENS as u32;
        let mut nh_u = n_heads;
        let mut nkv_u = n_kv;
        let mut hd_u = hdim;
        let mut sl_u = seq_len;
        let mut sc_f = scale;

        let mut bnd_params = [
            std::ptr::addr_of_mut!(kp_p).cast(),
            std::ptr::addr_of_mut!(pt_p).cast(),
            std::ptr::addr_of_mut!(kmin_p).cast(),
            std::ptr::addr_of_mut!(kmax_p).cast(),
            std::ptr::addr_of_mut!(np_u).cast(),
            std::ptr::addr_of_mut!(nkv_u).cast(),
            std::ptr::addr_of_mut!(pt_tok_u).cast(),
            std::ptr::addr_of_mut!(hd_u).cast(),
            std::ptr::addr_of_mut!(sl_u).cast(),
        ];
        // SAFETY: quest_update_page_bounds_bf16 writes [num_pages, n_kv, hdim] bounds within scratch buffers.
        unsafe {
            kernels.quest_update_page_bounds_bf16.launch(
                (hdim.div_ceil(64), n_kv, num_pages),
                (64, 1, 1),
                0,
                stream,
                pdl,
                &mut bnd_params,
            )?;
        }

        let mut sc_params = [
            std::ptr::addr_of_mut!(q_p).cast(),
            std::ptr::addr_of_mut!(kmin_p).cast(),
            std::ptr::addr_of_mut!(kmax_p).cast(),
            std::ptr::addr_of_mut!(psc_p).cast(),
            std::ptr::addr_of_mut!(nh_u).cast(),
            std::ptr::addr_of_mut!(nkv_u).cast(),
            std::ptr::addr_of_mut!(np_u).cast(),
            std::ptr::addr_of_mut!(pt_tok_u).cast(),
            std::ptr::addr_of_mut!(hd_u).cast(),
            std::ptr::addr_of_mut!(sl_u).cast(),
        ];
        // SAFETY: quest_score_pages_bf16 writes [n_heads, num_pages] F32 upper-bound scores.
        unsafe {
            kernels.quest_score_pages_bf16.launch(
                (num_pages.div_ceil(4), n_heads, 1),
                (128, 1, 1),
                0,
                stream,
                pdl,
                &mut sc_params,
            )?;
        }

        let score_cnt = (n_heads as usize) * (num_pages as usize);
        let mut host_scores = vec![0.0f32; score_cnt];
        scratch
            .quest_page_scores
            .dtoh_async(&mut host_scores, stream)?;
        stream.sync()?;

        let np = num_pages as usize;
        let k_sel = (top_k_pages as usize).min(np);
        let mut selected = vec![0u32; (n_heads as usize) * k_sel];
        for h in 0..(n_heads as usize) {
            let row = &host_scores[h * np..(h + 1) * np];
            let mut picks = Vec::with_capacity(k_sel);
            if k_sel >= np {
                picks.extend(0..np);
            } else {
                picks.push(0);
                if k_sel >= 2 {
                    picks.push(np - 1);
                }
                let mid_budget = k_sel.saturating_sub(picks.len());
                if mid_budget > 0 && np > 2 {
                    let mut mid: Vec<(usize, f32)> =
                        (1..(np - 1)).map(|p| (p, row[p])).collect();
                    mid.sort_unstable_by(|a, b| {
                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                    for &(p, _) in mid.iter().take(mid_budget) {
                        picks.push(p);
                    }
                }
                picks.sort_unstable();
            }
            for (j, p) in picks.into_iter().take(k_sel).enumerate() {
                selected[h * k_sel + j] = p as u32;
            }
        }
        scratch.quest_selected_pages.htod_async(&selected, stream)?;

        let mut dec_params = [
            std::ptr::addr_of_mut!(q_p).cast(),
            std::ptr::addr_of_mut!(kp_p).cast(),
            std::ptr::addr_of_mut!(vp_p).cast(),
            std::ptr::addr_of_mut!(pt_p).cast(),
            std::ptr::addr_of_mut!(sel_p).cast(),
            std::ptr::addr_of_mut!(aout_p).cast(),
            std::ptr::addr_of_mut!(nh_u).cast(),
            std::ptr::addr_of_mut!(nkv_u).cast(),
            std::ptr::addr_of_mut!(np_u).cast(),
            std::ptr::addr_of_mut!(tk_u).cast(),
            std::ptr::addr_of_mut!(pt_tok_u).cast(),
            std::ptr::addr_of_mut!(hd_u).cast(),
            std::ptr::addr_of_mut!(sl_u).cast(),
            std::ptr::addr_of_mut!(sc_f).cast(),
        ];
        // SAFETY: paged_gqa_quest_decode_bf16 uses 2592 B static SMEM across selected_pages[n_heads, top_k_pages].
        unsafe {
            kernels.paged_gqa_quest_decode_bf16.launch(
                (n_heads, 1, 1),
                (128, 1, 1),
                0,
                stream,
                pdl,
                &mut dec_params,
            )?;
        }
        Ok(())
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
        let chunk_cap = self.scratch.max_t_chunk;
        let mut out = Vec::with_capacity(tokens.len());
        for chunk in tokens.chunks(chunk_cap) {
            let start_pos = self.kv_mgr.slot_seq_len(slot)?;
            let _last_row = self.run_hidden_forward_chunk(slot, chunk, start_pos)?;
            for row_idx in 0..chunk.len() {
                let mut row_logits = vec![0.0f32; vocab];
                self.read_logits_row(row_idx, &mut row_logits)?;
                out.push(row_logits);
            }
        }
        Ok(out)
    }

    /// Proposes up to `k_draft` speculative tokens using the built-in MTP or EAGLE-3 head.
    pub fn draft_mtp_tokens(
        &mut self,
        prev_tok: u32,
        k_draft: usize,
    ) -> Result<Vec<u32>, RuntimeError> {
        let Some(ref head) = self.mtp_head else {
            return Ok(Vec::new());
        };
        if k_draft == 0 {
            return Ok(Vec::new());
        }
        self.ctx.make_current()?;
        let pdl = should_enable_pdl(
            self.opts.use_pdl,
            self.ctx.info.cc_major,
            self.sm_count,
            1,
            self.config.hidden_size.div_ceil(8),
        );
        let mut draft = Vec::with_capacity(k_draft);
        let mut cur_tok = prev_tok;
        let mut hidden_ptr = self.scratch.x_res.dev_ptr();
        for _ in 0..k_draft {
            head.record_draft_step(
                &self.stream,
                &self.kernels,
                &self.weights,
                &self.scratch,
                &self.config,
                cur_tok,
                hidden_ptr,
                pdl,
            )?;
            let raw_id = self.greedy_argmax_row(0)?;
            let mapped = head.map_draft_token(raw_id);
            draft.push(mapped);
            cur_tok = mapped;
            hidden_ptr = head.h_state.dev_ptr();
        }
        Ok(draft)
    }

    pub fn verify_tokens_greedy(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<Vec<u32>, RuntimeError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let chunk_cap = self.scratch.max_t_chunk;
        let mut out = Vec::with_capacity(tokens.len());
        for chunk in tokens.chunks(chunk_cap) {
            let start_pos = self.kv_mgr.slot_seq_len(slot)?;
            let _last_row = self.run_hidden_forward_chunk(slot, chunk, start_pos)?;
            let old_len = out.len();
            out.resize(old_len + chunk.len(), 0);
            self.greedy_argmax_rows_into(0, &mut out[old_len..])?;
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_forward_chunk(
        ctx: &CudaDriverContext,
        stream: &CudaStream,
        kernels: &UnifiedKernels,
        weights: &UnifiedWeights,
        kv_pool: &GpuPagedKvPool,
        scratch: &UnifiedScratch,
        cfg: &ModelConfig,
        opts: &UnifiedOptions,
        slot: usize,
        t_count: usize,
        tok_ptr: u64,
        pos_ptr: u64,
        pos_imm: u32,
        seq_len_ptr: u64,
        seq_len_imm: u32,
        decode_splitk: bool,
        batch_slots: Option<(u64, u64, u64, u32)>,
    ) -> Result<(), RuntimeError> {
        Self::record_forward_chunk_with_quest(
            ctx,
            stream,
            kernels,
            weights,
            kv_pool,
            scratch,
            cfg,
            opts,
            slot,
            t_count,
            tok_ptr,
            pos_ptr,
            pos_imm,
            seq_len_ptr,
            seq_len_imm,
            decode_splitk,
            batch_slots,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_forward_chunk_with_quest(
        ctx: &CudaDriverContext,
        stream: &CudaStream,
        kernels: &UnifiedKernels,
        weights: &UnifiedWeights,
        kv_pool: &GpuPagedKvPool,
        scratch: &UnifiedScratch,
        cfg: &ModelConfig,
        opts: &UnifiedOptions,
        slot: usize,
        t_count: usize,
        tok_ptr: u64,
        pos_ptr: u64,
        pos_imm: u32,
        seq_len_ptr: u64,
        seq_len_imm: u32,
        decode_splitk: bool,
        batch_slots: Option<(u64, u64, u64, u32)>,
        quest_page_budget: Option<usize>,
    ) -> Result<(), RuntimeError> {
        let t_u = t_count as u32;
        let h_u = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let add_one = if cfg.rms_norm_add_one { 1.0f32 } else { 0.0f32 };
        let embed_scale = cfg.embed_scale.unwrap_or(1.0f32);
        let softcap = cfg.attn_logit_softcapping.unwrap_or(0.0f32);
        let sm_count = ctx.info.sm_count.max(1) as u32;
        let pdl = should_enable_pdl(
            opts.use_pdl,
            ctx.info.cc_major,
            sm_count,
            t_count,
            h_u.div_ceil(8).saturating_mul(t_u),
        );
        let page_table_ptr = kv_pool.slot_page_table_ptr(slot);
        let act_kind: u32 = match cfg.activation {
            ActivationKind::SiLu => 0,
            ActivationKind::GeLuTanh => 1,
            ActivationKind::GeLu => 2,
        };
        let dense_epi = match cfg.activation {
            ActivationKind::SiLu => LinearEpilogue::SwiGluPair,
            ActivationKind::GeLuTanh | ActivationKind::GeLu => LinearEpilogue::GeGluPair,
        };

        let mut tok_p = tok_ptr;
        let mut emb_p = weights.embed_bf16.dev_ptr();
        let mut res_p = scratch.x_res.dev_ptr();
        let mut xnorm_p = scratch.x_norm.dev_ptr();
        let mut t_mut = t_u;
        let mut h_mut = h_u;
        let mut esc_mut = embed_scale;
        let mut emb_params = [
            std::ptr::addr_of_mut!(tok_p).cast(),
            std::ptr::addr_of_mut!(emb_p).cast(),
            std::ptr::addr_of_mut!(res_p).cast(),
            std::ptr::addr_of_mut!(t_mut).cast(),
            std::ptr::addr_of_mut!(h_mut).cast(),
            std::ptr::addr_of_mut!(esc_mut).cast(),
        ];
        // SAFETY: tok_dev holds t_u token IDs and x_res holds [t_u, hidden] BF16.
        unsafe {
            kernels.embed_gather_scaled_bf16.launch(
                (h_u.div_ceil(256), t_u, 1),
                (256, 1, 1),
                0,
                stream,
                pdl,
                &mut emb_params,
            )?;
        }

        let mut nw0 = weights.layers[0].attn_norm.dev_ptr();
        let mut eps_mut = eps;
        let mut add1_mut = add_one;
        let mut norm_params = [
            std::ptr::addr_of_mut!(res_p).cast(),
            std::ptr::addr_of_mut!(nw0).cast(),
            std::ptr::addr_of_mut!(xnorm_p).cast(),
            std::ptr::addr_of_mut!(t_mut).cast(),
            std::ptr::addr_of_mut!(h_mut).cast(),
            std::ptr::addr_of_mut!(eps_mut).cast(),
            std::ptr::addr_of_mut!(add1_mut).cast(),
        ];
        // SAFETY: rmsnorm_bf16 normalizes x_res into x_norm across (t_u, 1, 1) blocks of 256 threads.
        unsafe {
            kernels.rmsnorm_bf16.launch(
                (t_u, 1, 1),
                (256, 1, 1),
                0,
                stream,
                pdl,
                &mut norm_params,
            )?;
        }

        let num_layers = weights.layers.len();
        for (l, lw) in weights.layers.iter().enumerate() {
            let mut bout_p = scratch.branch_out.dev_ptr();
            if let Some(ref mla) = lw.mla {
                let mla_cfg = cfg.mla.as_ref().ok_or_else(|| {
                    RuntimeError::InvalidPlan("MLA layer weights present without MlaConfig".into())
                })?;
                let spec = lw.attn_spec;
                let mut n_heads = spec.num_heads;
                let mut d_nope = mla_cfg.qk_nope_head_dim;
                let mut d_rope = mla_cfg.qk_rope_head_dim;
                let mut d_kv_lora = mla_cfg.kv_lora_rank;
                let mut d_v = mla_cfg.v_head_dim;
                let mut mla_rotary_dim = d_rope & !1;
                let mut mla_rope_neox = u32::from(cfg.rope_neox);
                let mut mla_scale = cfg.mla_attn_scale(l);
                let mut latent_kv_p = kv_pool
                    .layer_mla_latent_ptr(lw.kv_layer_idx, slot)
                    .ok_or_else(|| {
                        RuntimeError::InvalidPlan("missing MLA latent KV pool for layer".into())
                    })?;

                let exl3_sk = scratch.exl3_splitk_part.dev_ptr();
                let mut q_p = scratch.q_buf.dev_ptr();
                let mut k_p = scratch.k_buf.dev_ptr();
                let aout_p = scratch.attn_out.dev_ptr();
                let mut q_nope_p = scratch.mla_q_nope.dev_ptr();
                let mut q_rope_p = scratch.mla_q_rope.dev_ptr();
                let mut q_abs_p = scratch.mla_q_absorbed.dev_ptr();
                let mut out_lat_p = scratch.mla_out_latent.dev_ptr();

                if let (Some(qa), Some(qn), Some(qb)) =
                    (&mla.q_a_proj, &mla.q_a_norm, &mla.q_b_proj)
                {
                    let mut qa_out_p = scratch.mla_q_a.dev_ptr();
                    let mut qa_norm_p = scratch.mla_q_a_norm.dev_ptr();
                    launch_linear(
                        stream,
                        kernels,
                        qa,
                        xnorm_p,
                        qa_out_p,
                        exl3_sk,
                        t_count,
                        LinearEpilogue::StoreBf16,
                        pdl,
                    )?;
                    let mut qn_w = qn.dev_ptr();
                    let mut qa_h = qa.rows();
                    let mut qn_params = [
                        std::ptr::addr_of_mut!(qa_out_p).cast(),
                        std::ptr::addr_of_mut!(qn_w).cast(),
                        std::ptr::addr_of_mut!(qa_norm_p).cast(),
                        std::ptr::addr_of_mut!(t_mut).cast(),
                        std::ptr::addr_of_mut!(qa_h).cast(),
                        std::ptr::addr_of_mut!(eps_mut).cast(),
                        std::ptr::addr_of_mut!(add1_mut).cast(),
                    ];
                    // SAFETY: rmsnorm_bf16 normalizes mla_q_a[t_count, q_lora_rank] into mla_q_a_norm.
                    unsafe {
                        kernels.rmsnorm_bf16.launch(
                            (t_u, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            pdl,
                            &mut qn_params,
                        )?;
                    }
                    launch_linear(
                        stream,
                        kernels,
                        qb,
                        qa_norm_p,
                        q_p,
                        exl3_sk,
                        t_count,
                        LinearEpilogue::StoreBf16,
                        pdl,
                    )?;
                } else if let Some(ref qp) = mla.q_proj {
                    launch_linear(
                        stream,
                        kernels,
                        qp,
                        xnorm_p,
                        q_p,
                        exl3_sk,
                        t_count,
                        LinearEpilogue::StoreBf16,
                        pdl,
                    )?;
                }

                launch_linear(
                    stream,
                    kernels,
                    &mla.kv_a_proj,
                    xnorm_p,
                    k_p,
                    exl3_sk,
                    t_count,
                    LinearEpilogue::StoreBf16,
                    pdl,
                )?;

                let mut sq_params = [
                    std::ptr::addr_of_mut!(q_p).cast(),
                    std::ptr::addr_of_mut!(q_nope_p).cast(),
                    std::ptr::addr_of_mut!(q_rope_p).cast(),
                    std::ptr::addr_of_mut!(t_mut).cast(),
                    std::ptr::addr_of_mut!(n_heads).cast(),
                    std::ptr::addr_of_mut!(d_nope).cast(),
                    std::ptr::addr_of_mut!(d_rope).cast(),
                ];
                // SAFETY: mla_split_q_bf16 splits q_buf[t, h, d_nope+d_rope] into mla_q_nope and mla_q_rope.
                unsafe {
                    kernels.mla_split_q_bf16.launch(
                        ((d_nope + d_rope).div_ceil(256), n_heads, t_u),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut sq_params,
                    )?;
                }

                let mut kvan_p = mla.kv_a_norm.dev_ptr();
                let mut mla_inv_p = mla.inv_freq_dev.dev_ptr();
                let mut pp_mut = pos_ptr;
                let mut pi_mut = pos_imm;
                let mut app_params = [
                    std::ptr::addr_of_mut!(k_p).cast(),
                    std::ptr::addr_of_mut!(kvan_p).cast(),
                    std::ptr::addr_of_mut!(mla_inv_p).cast(),
                    std::ptr::addr_of_mut!(q_rope_p).cast(),
                    std::ptr::addr_of_mut!(latent_kv_p).cast(),
                    std::ptr::addr_of_mut!(pp_mut).cast(),
                    std::ptr::addr_of_mut!(pi_mut).cast(),
                    std::ptr::addr_of_mut!(t_mut).cast(),
                    std::ptr::addr_of_mut!(n_heads).cast(),
                    std::ptr::addr_of_mut!(d_kv_lora).cast(),
                    std::ptr::addr_of_mut!(d_rope).cast(),
                    std::ptr::addr_of_mut!(mla_rotary_dim).cast(),
                    std::ptr::addr_of_mut!(mla_rope_neox).cast(),
                    std::ptr::addr_of_mut!(eps_mut).cast(),
                ];
                // SAFETY: mla_kv_rope_append_bf16 normalizes c_kv, rotates k_pe & q_rope, and appends to latent_kv.
                unsafe {
                    kernels.mla_kv_rope_append_bf16.launch(
                        (t_u, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut app_params,
                    )?;
                }

                let mut wuk_p = mla.w_uk.dev_ptr();
                let mut wuv_p = mla.w_uv.dev_ptr();
                for ti in 0..t_count {
                    let mut qn_ti =
                        q_nope_p + (ti * (n_heads as usize) * (d_nope as usize) * 2) as u64;
                    let mut qr_ti =
                        q_rope_p + (ti * (n_heads as usize) * (d_rope as usize) * 2) as u64;
                    let mut ov_ti =
                        aout_p + (ti * (n_heads as usize) * (d_v as usize) * 2) as u64;
                    let mut cur_seq = pos_imm + (ti as u32) + 1;

                    let mut abs_params = [
                        std::ptr::addr_of_mut!(qn_ti).cast(),
                        std::ptr::addr_of_mut!(wuk_p).cast(),
                        std::ptr::addr_of_mut!(q_abs_p).cast(),
                        std::ptr::addr_of_mut!(n_heads).cast(),
                        std::ptr::addr_of_mut!(d_nope).cast(),
                        std::ptr::addr_of_mut!(d_kv_lora).cast(),
                    ];
                    // SAFETY: mla_absorb_q_bf16 writes [n_heads, d_kv_lora] into scratch.mla_q_absorbed.
                    unsafe {
                        kernels.mla_absorb_q_bf16.launch(
                            (d_kv_lora.div_ceil(128), n_heads, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            pdl,
                            &mut abs_params,
                        )?;
                    }

                    if t_count == 1 && seq_len_ptr != 0 {
                        let mut sl_p = seq_len_ptr;
                        let mut dec_params = [
                            std::ptr::addr_of_mut!(q_abs_p).cast(),
                            std::ptr::addr_of_mut!(qr_ti).cast(),
                            std::ptr::addr_of_mut!(latent_kv_p).cast(),
                            std::ptr::addr_of_mut!(out_lat_p).cast(),
                            std::ptr::addr_of_mut!(n_heads).cast(),
                            std::ptr::addr_of_mut!(sl_p).cast(),
                            std::ptr::addr_of_mut!(cur_seq).cast(),
                            std::ptr::addr_of_mut!(d_kv_lora).cast(),
                            std::ptr::addr_of_mut!(d_rope).cast(),
                            std::ptr::addr_of_mut!(mla_scale).cast(),
                        ];
                        // SAFETY: mla_latent_decode_ptr_bf16 reads live seq_len from seq_len_ptr for CUDA graph replay.
                        unsafe {
                            kernels.mla_latent_decode_ptr_bf16.launch(
                                (n_heads, 1, 1),
                                (128, 1, 1),
                                0,
                                stream,
                                pdl,
                                &mut dec_params,
                            )?;
                        }
                    } else {
                        let mut dec_params = [
                            std::ptr::addr_of_mut!(q_abs_p).cast(),
                            std::ptr::addr_of_mut!(qr_ti).cast(),
                            std::ptr::addr_of_mut!(latent_kv_p).cast(),
                            std::ptr::addr_of_mut!(out_lat_p).cast(),
                            std::ptr::addr_of_mut!(n_heads).cast(),
                            std::ptr::addr_of_mut!(cur_seq).cast(),
                            std::ptr::addr_of_mut!(d_kv_lora).cast(),
                            std::ptr::addr_of_mut!(d_rope).cast(),
                            std::ptr::addr_of_mut!(mla_scale).cast(),
                        ];
                        // SAFETY: mla_latent_decode_bf16 attends over latent_kv[0..cur_seq] into scratch.mla_out_latent.
                        unsafe {
                            kernels.mla_latent_decode_bf16.launch(
                                (n_heads, 1, 1),
                                (128, 1, 1),
                                0,
                                stream,
                                pdl,
                                &mut dec_params,
                            )?;
                        }
                    }

                    let mut pv_params = [
                        std::ptr::addr_of_mut!(out_lat_p).cast(),
                        std::ptr::addr_of_mut!(wuv_p).cast(),
                        std::ptr::addr_of_mut!(ov_ti).cast(),
                        std::ptr::addr_of_mut!(n_heads).cast(),
                        std::ptr::addr_of_mut!(d_v).cast(),
                        std::ptr::addr_of_mut!(d_kv_lora).cast(),
                    ];
                    // SAFETY: mla_project_v_bf16 projects mla_out_latent into attn_out slice ov_ti.
                    unsafe {
                        kernels.mla_project_v_bf16.launch(
                            (d_v.div_ceil(4), n_heads, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            pdl,
                            &mut pv_params,
                        )?;
                    }
                }

                launch_linear(
                    stream,
                    kernels,
                    &mla.o_proj,
                    aout_p,
                    bout_p,
                    exl3_sk,
                    t_count,
                    LinearEpilogue::StoreBf16,
                    pdl,
                )?;
            } else {
            let spec = lw.attn_spec;
            let n_heads = spec.num_heads;
            let n_kv = spec.num_kv_heads;
            let hdim = spec.head_dim;
            let rotary_dim = (((hdim as f32) * spec.partial_rotary_factor).round() as u32)
                .clamp(2, hdim)
                & !1;
            let mut flags_u = u32::from(cfg.rope_neox)
                | (u32::from(cfg.has_v_norm) << 1)
                | (u32::from(spec.k_eq_v) << 2)
                | (u32::from(spec.proportional_rope) << 3);

            let mut q_p = scratch.q_buf.dev_ptr();
            let mut k_p = scratch.k_buf.dev_ptr();
            let mut v_p = scratch.v_buf.dev_ptr();
            let fused_qkv = if let Some(ref vp) = lw.v_proj {
                launch_linear_kway_nvfp4_unified(
                    stream,
                    kernels,
                    &[(&lw.q_proj, q_p), (&lw.k_proj, k_p), (vp, v_p)],
                    xnorm_p,
                    t_count,
                    pdl,
                )?
            } else {
                launch_linear_kway_nvfp4_unified(
                    stream,
                    kernels,
                    &[(&lw.q_proj, q_p), (&lw.k_proj, k_p)],
                    xnorm_p,
                    t_count,
                    pdl,
                )?
            };
            if !fused_qkv {
                let exl3_sk = scratch.exl3_splitk_part.dev_ptr();
                let hoisted_q8_1 = if t_count == 1 && exl3_sk != 0 {
                    match (&lw.q_proj, &lw.k_proj, lw.v_proj.as_ref()) {
                        (
                            QuantLinear::GgufNative {
                                w: qw,
                                kind: qk,
                                rows: qr,
                                cols: qc,
                            },
                            QuantLinear::GgufNative {
                                w: kw,
                                kind: kk,
                                rows: kr,
                                cols: kc,
                            },
                            Some(QuantLinear::GgufNative {
                                w: vw,
                                kind: vk,
                                rows: vr,
                                cols: vc,
                            }),
                        ) if *qc == *kc
                            && *qc == *vc
                            && matches!(qk, GgufNativeKind::Q4K | GgufNativeKind::Q6K)
                            && matches!(kk, GgufNativeKind::Q4K | GgufNativeKind::Q6K)
                            && matches!(vk, GgufNativeKind::Q4K | GgufNativeKind::Q6K) =>
                        {
                            launch_quantize_x_q8_1(stream, kernels, xnorm_p, exl3_sk, *qc, pdl)?;
                            if *qk == GgufNativeKind::Q4K && *kk == GgufNativeKind::Q4K {
                                let mut xq_p = exl3_sk;
                                let mut wa_p = qw.dev_ptr();
                                let mut ya_p = q_p;
                                let mut ra_u = *qr;
                                let mut cta_a_u = ra_u.div_ceil(8);
                                let mut wb_p = kw.dev_ptr();
                                let mut yb_p = k_p;
                                let mut rb_u = *kr;
                                let mut c_u = *qc;
                                let total_ctas = cta_a_u + rb_u.div_ceil(8);
                                let mut params = [
                                    std::ptr::addr_of_mut!(xq_p).cast(),
                                    std::ptr::addr_of_mut!(wa_p).cast(),
                                    std::ptr::addr_of_mut!(ya_p).cast(),
                                    std::ptr::addr_of_mut!(ra_u).cast(),
                                    std::ptr::addr_of_mut!(cta_a_u).cast(),
                                    std::ptr::addr_of_mut!(wb_p).cast(),
                                    std::ptr::addr_of_mut!(yb_p).cast(),
                                    std::ptr::addr_of_mut!(rb_u).cast(),
                                    std::ptr::addr_of_mut!(c_u).cast(),
                                ];
                                // SAFETY: gemv_q4k_q8_1_kway2_t1_bf16 fuses Q+K Q4_K GEMVs across total_ctas.
                                unsafe {
                                    kernels.gemv_q4k_q8_1_kway2_t1_bf16.launch(
                                        (total_ctas, 1, 1),
                                        (128, 1, 1),
                                        0,
                                        stream,
                                        pdl,
                                        &mut params,
                                    )?;
                                }
                            } else {
                                launch_gguf_native_gemv_q8_1_t1(
                                    stream,
                                    kernels,
                                    *qk,
                                    exl3_sk,
                                    qw.dev_ptr(),
                                    q_p,
                                    *qr,
                                    *qc,
                                    pdl,
                                )?;
                                launch_gguf_native_gemv_q8_1_t1(
                                    stream,
                                    kernels,
                                    *kk,
                                    exl3_sk,
                                    kw.dev_ptr(),
                                    k_p,
                                    *kr,
                                    *kc,
                                    pdl,
                                )?;
                            }
                            launch_gguf_native_gemv_q8_1_t1(
                                stream,
                                kernels,
                                *vk,
                                exl3_sk,
                                vw.dev_ptr(),
                                v_p,
                                *vr,
                                *vc,
                                pdl,
                            )?;
                            true
                        }
                        _ => false,
                    }
                } else {
                    false
                };
                if !hoisted_q8_1 {
                    launch_linear(
                        stream,
                        kernels,
                        &lw.q_proj,
                        xnorm_p,
                        q_p,
                        exl3_sk,
                        t_count,
                        LinearEpilogue::StoreBf16,
                        pdl,
                    )?;
                    launch_linear(
                        stream,
                        kernels,
                        &lw.k_proj,
                        xnorm_p,
                        k_p,
                        exl3_sk,
                        t_count,
                        LinearEpilogue::StoreBf16,
                        pdl,
                    )?;
                    if let Some(ref vp) = lw.v_proj {
                        launch_linear(
                            stream,
                            kernels,
                            vp,
                            xnorm_p,
                            v_p,
                            exl3_sk,
                            t_count,
                            LinearEpilogue::StoreBf16,
                            pdl,
                        )?;
                    }
                }
            }

            let mut qb_p = lw.q_bias.as_ref().map_or(0u64, CudaBuffer::dev_ptr);
            let mut kb_p = lw.k_bias.as_ref().map_or(0u64, CudaBuffer::dev_ptr);
            let mut vb_p = lw.v_bias.as_ref().map_or(0u64, CudaBuffer::dev_ptr);
            let mut qn_p = lw.q_norm.as_ref().map_or(0u64, CudaBuffer::dev_ptr);
            let mut kn_p = lw.k_norm.as_ref().map_or(0u64, CudaBuffer::dev_ptr);
            let mut inv_p = lw.inv_freq_dev.dev_ptr();
            let (kp_raw, vp_raw) = kv_pool.layer_kv_ptrs(lw.kv_layer_idx);
            let mut kp_p = kp_raw;
            let mut vp_p = vp_raw;
            let k8v4_scales = if kv_pool.is_k8v4() {
                kv_pool.layer_kv_scale_ptrs(lw.kv_layer_idx)
            } else {
                None
            };
            let tq_ctx = kv_pool.tq_bits().and_then(|bits| {
                let (ks, vs) = kv_pool.layer_kv_scale_ptrs(lw.kv_layer_idx)?;
                let (ok, ov, tags) = kv_pool.layer_tq_overlay_ptrs(lw.kv_layer_idx)?;
                let tbl = kv_pool.tq_tables_ptr()?;
                Some((bits, ks, vs, ok, ov, tags, tbl))
            });
            let mut pt_p = if batch_slots.is_some() {
                kv_pool.page_table_dev.dev_ptr()
            } else {
                page_table_ptr
            };
            let mut pp_mut = pos_ptr;
            let mut pi_mut = pos_imm;
            let mut nh_mut = n_heads;
            let mut nkv_mut = n_kv;
            let mut hd_mut = hdim;
            let mut rd_mut = rotary_dim;

            if tq_ctx.is_some() && batch_slots.is_some() {
                return Err(RuntimeError::InvalidPlan(
                    "TurboQuant KV cache does not support batched multi-slot CUDA decode".into(),
                ));
            }
            if let Some((mut tq_bits_u, mut ks_p, mut vs_p, mut ovk_p, mut ovv_p, mut ovt_p, mut tbl_p)) =
                tq_ctx
            {
                let mut slot_u = slot as u32;
                let mut qk_params = [
                    std::ptr::addr_of_mut!(q_p).cast(),
                    std::ptr::addr_of_mut!(k_p).cast(),
                    std::ptr::addr_of_mut!(v_p).cast(),
                    std::ptr::addr_of_mut!(qb_p).cast(),
                    std::ptr::addr_of_mut!(kb_p).cast(),
                    std::ptr::addr_of_mut!(vb_p).cast(),
                    std::ptr::addr_of_mut!(qn_p).cast(),
                    std::ptr::addr_of_mut!(kn_p).cast(),
                    std::ptr::addr_of_mut!(inv_p).cast(),
                    std::ptr::addr_of_mut!(kp_p).cast(),
                    std::ptr::addr_of_mut!(vp_p).cast(),
                    std::ptr::addr_of_mut!(ks_p).cast(),
                    std::ptr::addr_of_mut!(vs_p).cast(),
                    std::ptr::addr_of_mut!(ovk_p).cast(),
                    std::ptr::addr_of_mut!(ovv_p).cast(),
                    std::ptr::addr_of_mut!(ovt_p).cast(),
                    std::ptr::addr_of_mut!(tbl_p).cast(),
                    std::ptr::addr_of_mut!(pt_p).cast(),
                    std::ptr::addr_of_mut!(pp_mut).cast(),
                    std::ptr::addr_of_mut!(pi_mut).cast(),
                    std::ptr::addr_of_mut!(t_mut).cast(),
                    std::ptr::addr_of_mut!(nh_mut).cast(),
                    std::ptr::addr_of_mut!(nkv_mut).cast(),
                    std::ptr::addr_of_mut!(hd_mut).cast(),
                    std::ptr::addr_of_mut!(rd_mut).cast(),
                    std::ptr::addr_of_mut!(slot_u).cast(),
                    std::ptr::addr_of_mut!(tq_bits_u).cast(),
                    std::ptr::addr_of_mut!(eps_mut).cast(),
                    std::ptr::addr_of_mut!(add1_mut).cast(),
                    std::ptr::addr_of_mut!(flags_u).cast(),
                ];
                // SAFETY: qk_norm_rope_tq_kv_append rotates Q/K/V, writes f16 overlay + TQ bit-planes.
                unsafe {
                    kernels.qk_norm_rope_tq_kv_append.launch(
                        (n_heads + 2 * n_kv, t_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut qk_params,
                    )?;
                }
            } else if let Some((mut bs_p, mut bp_p, _, mut mpps_u)) = batch_slots {
                if let Some((mut ks_p, mut vs_p)) = k8v4_scales {
                    let mut qk_params = [
                        std::ptr::addr_of_mut!(q_p).cast(),
                        std::ptr::addr_of_mut!(k_p).cast(),
                        std::ptr::addr_of_mut!(v_p).cast(),
                        std::ptr::addr_of_mut!(qb_p).cast(),
                        std::ptr::addr_of_mut!(kb_p).cast(),
                        std::ptr::addr_of_mut!(vb_p).cast(),
                        std::ptr::addr_of_mut!(qn_p).cast(),
                        std::ptr::addr_of_mut!(kn_p).cast(),
                        std::ptr::addr_of_mut!(inv_p).cast(),
                        std::ptr::addr_of_mut!(kp_p).cast(),
                        std::ptr::addr_of_mut!(vp_p).cast(),
                        std::ptr::addr_of_mut!(ks_p).cast(),
                        std::ptr::addr_of_mut!(vs_p).cast(),
                        std::ptr::addr_of_mut!(pt_p).cast(),
                        std::ptr::addr_of_mut!(bs_p).cast(),
                        std::ptr::addr_of_mut!(bp_p).cast(),
                        std::ptr::addr_of_mut!(mpps_u).cast(),
                        std::ptr::addr_of_mut!(t_mut).cast(),
                        std::ptr::addr_of_mut!(nh_mut).cast(),
                        std::ptr::addr_of_mut!(nkv_mut).cast(),
                        std::ptr::addr_of_mut!(hd_mut).cast(),
                        std::ptr::addr_of_mut!(rd_mut).cast(),
                        std::ptr::addr_of_mut!(eps_mut).cast(),
                        std::ptr::addr_of_mut!(add1_mut).cast(),
                        std::ptr::addr_of_mut!(flags_u).cast(),
                    ];
                    // SAFETY: qk_norm_rope_paged_kv_append_batch_k8v4 appends multi-slot K8/V4-Hadamard KV + scales.
                    unsafe {
                        kernels.qk_norm_rope_paged_kv_append_batch_k8v4.launch(
                            (n_heads + 2 * n_kv, t_u, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            pdl,
                            &mut qk_params,
                        )?;
                    }
                } else {
                    let mut qk_params = [
                        std::ptr::addr_of_mut!(q_p).cast(),
                        std::ptr::addr_of_mut!(k_p).cast(),
                        std::ptr::addr_of_mut!(v_p).cast(),
                        std::ptr::addr_of_mut!(qb_p).cast(),
                        std::ptr::addr_of_mut!(kb_p).cast(),
                        std::ptr::addr_of_mut!(vb_p).cast(),
                        std::ptr::addr_of_mut!(qn_p).cast(),
                        std::ptr::addr_of_mut!(kn_p).cast(),
                        std::ptr::addr_of_mut!(inv_p).cast(),
                        std::ptr::addr_of_mut!(kp_p).cast(),
                        std::ptr::addr_of_mut!(vp_p).cast(),
                        std::ptr::addr_of_mut!(pt_p).cast(),
                        std::ptr::addr_of_mut!(bs_p).cast(),
                        std::ptr::addr_of_mut!(bp_p).cast(),
                        std::ptr::addr_of_mut!(mpps_u).cast(),
                        std::ptr::addr_of_mut!(t_mut).cast(),
                        std::ptr::addr_of_mut!(nh_mut).cast(),
                        std::ptr::addr_of_mut!(nkv_mut).cast(),
                        std::ptr::addr_of_mut!(hd_mut).cast(),
                        std::ptr::addr_of_mut!(rd_mut).cast(),
                        std::ptr::addr_of_mut!(eps_mut).cast(),
                        std::ptr::addr_of_mut!(add1_mut).cast(),
                        std::ptr::addr_of_mut!(flags_u).cast(),
                    ];
                    // SAFETY: qk_norm_rope_paged_kv_append_batch appends multi-slot BF16 KV pages.
                    unsafe {
                        kernels.qk_norm_rope_paged_kv_append_batch.launch(
                            (n_heads + 2 * n_kv, t_u, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            pdl,
                            &mut qk_params,
                        )?;
                    }
                }
            } else if let Some((mut ks_p, mut vs_p)) = k8v4_scales {
                let mut qk_params = [
                    std::ptr::addr_of_mut!(q_p).cast(),
                    std::ptr::addr_of_mut!(k_p).cast(),
                    std::ptr::addr_of_mut!(v_p).cast(),
                    std::ptr::addr_of_mut!(qb_p).cast(),
                    std::ptr::addr_of_mut!(kb_p).cast(),
                    std::ptr::addr_of_mut!(vb_p).cast(),
                    std::ptr::addr_of_mut!(qn_p).cast(),
                    std::ptr::addr_of_mut!(kn_p).cast(),
                    std::ptr::addr_of_mut!(inv_p).cast(),
                    std::ptr::addr_of_mut!(kp_p).cast(),
                    std::ptr::addr_of_mut!(vp_p).cast(),
                    std::ptr::addr_of_mut!(ks_p).cast(),
                    std::ptr::addr_of_mut!(vs_p).cast(),
                    std::ptr::addr_of_mut!(pt_p).cast(),
                    std::ptr::addr_of_mut!(pp_mut).cast(),
                    std::ptr::addr_of_mut!(pi_mut).cast(),
                    std::ptr::addr_of_mut!(t_mut).cast(),
                    std::ptr::addr_of_mut!(nh_mut).cast(),
                    std::ptr::addr_of_mut!(nkv_mut).cast(),
                    std::ptr::addr_of_mut!(hd_mut).cast(),
                    std::ptr::addr_of_mut!(rd_mut).cast(),
                    std::ptr::addr_of_mut!(eps_mut).cast(),
                    std::ptr::addr_of_mut!(add1_mut).cast(),
                    std::ptr::addr_of_mut!(flags_u).cast(),
                ];
                // SAFETY: qk_norm_rope_paged_kv_append_k8v4 updates q_buf in-place and appends K8/V4-Hadamard KV + scales.
                unsafe {
                    kernels.qk_norm_rope_paged_kv_append_k8v4.launch(
                        (n_heads + 2 * n_kv, t_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut qk_params,
                    )?;
                }
            } else {
                let mut qk_params = [
                    std::ptr::addr_of_mut!(q_p).cast(),
                    std::ptr::addr_of_mut!(k_p).cast(),
                    std::ptr::addr_of_mut!(v_p).cast(),
                    std::ptr::addr_of_mut!(qb_p).cast(),
                    std::ptr::addr_of_mut!(kb_p).cast(),
                    std::ptr::addr_of_mut!(vb_p).cast(),
                    std::ptr::addr_of_mut!(qn_p).cast(),
                    std::ptr::addr_of_mut!(kn_p).cast(),
                    std::ptr::addr_of_mut!(inv_p).cast(),
                    std::ptr::addr_of_mut!(kp_p).cast(),
                    std::ptr::addr_of_mut!(vp_p).cast(),
                    std::ptr::addr_of_mut!(pt_p).cast(),
                    std::ptr::addr_of_mut!(pp_mut).cast(),
                    std::ptr::addr_of_mut!(pi_mut).cast(),
                    std::ptr::addr_of_mut!(t_mut).cast(),
                    std::ptr::addr_of_mut!(nh_mut).cast(),
                    std::ptr::addr_of_mut!(nkv_mut).cast(),
                    std::ptr::addr_of_mut!(hd_mut).cast(),
                    std::ptr::addr_of_mut!(rd_mut).cast(),
                    std::ptr::addr_of_mut!(eps_mut).cast(),
                    std::ptr::addr_of_mut!(add1_mut).cast(),
                    std::ptr::addr_of_mut!(flags_u).cast(),
                ];
                // SAFETY: qk_norm_rope_paged_kv_append updates q_buf in-place and appends K/V to paged pool.
                unsafe {
                    kernels.qk_norm_rope_paged_kv_append.launch(
                        (n_heads + 2 * n_kv, t_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut qk_params,
                    )?;
                }
            }

            let mut aout_p = scratch.attn_out.dev_ptr();
            let mut win_mut = spec.sliding_window.unwrap_or(0);
            let mut scale_mut = cfg.attn_scale(l);
            let mut cap_mut = softcap;
            if let Some((mut tq_bits_u, mut ks_p, mut vs_p, mut ovk_p, mut ovv_p, mut ovt_p, mut tbl_p)) =
                tq_ctx
            {
                let mut slot_u = slot as u32;
                if t_count > 1 {
                    let mut sp_mut = pos_imm;
                    let mut pf_params = [
                        std::ptr::addr_of_mut!(q_p).cast(),
                        std::ptr::addr_of_mut!(kp_p).cast(),
                        std::ptr::addr_of_mut!(vp_p).cast(),
                        std::ptr::addr_of_mut!(ks_p).cast(),
                        std::ptr::addr_of_mut!(vs_p).cast(),
                        std::ptr::addr_of_mut!(ovk_p).cast(),
                        std::ptr::addr_of_mut!(ovv_p).cast(),
                        std::ptr::addr_of_mut!(ovt_p).cast(),
                        std::ptr::addr_of_mut!(tbl_p).cast(),
                        std::ptr::addr_of_mut!(pt_p).cast(),
                        std::ptr::addr_of_mut!(aout_p).cast(),
                        std::ptr::addr_of_mut!(sp_mut).cast(),
                        std::ptr::addr_of_mut!(t_mut).cast(),
                        std::ptr::addr_of_mut!(nh_mut).cast(),
                        std::ptr::addr_of_mut!(nkv_mut).cast(),
                        std::ptr::addr_of_mut!(hd_mut).cast(),
                        std::ptr::addr_of_mut!(win_mut).cast(),
                        std::ptr::addr_of_mut!(slot_u).cast(),
                        std::ptr::addr_of_mut!(tq_bits_u).cast(),
                        std::ptr::addr_of_mut!(scale_mut).cast(),
                        std::ptr::addr_of_mut!(cap_mut).cast(),
                    ];
                    // SAFETY: paged_gqa_tq_prefill_causal attends over TQ bit-planes + f16 overlay and unrotates output.
                    unsafe {
                        kernels.paged_gqa_tq_prefill_causal.launch(
                            (n_heads, t_u, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            pdl,
                            &mut pf_params,
                        )?;
                    }
                } else {
                    let mut slp_mut = seq_len_ptr;
                    let mut sli_mut = seq_len_imm;
                    let mut dec_params = [
                        std::ptr::addr_of_mut!(q_p).cast(),
                        std::ptr::addr_of_mut!(kp_p).cast(),
                        std::ptr::addr_of_mut!(vp_p).cast(),
                        std::ptr::addr_of_mut!(ks_p).cast(),
                        std::ptr::addr_of_mut!(vs_p).cast(),
                        std::ptr::addr_of_mut!(ovk_p).cast(),
                        std::ptr::addr_of_mut!(ovv_p).cast(),
                        std::ptr::addr_of_mut!(ovt_p).cast(),
                        std::ptr::addr_of_mut!(tbl_p).cast(),
                        std::ptr::addr_of_mut!(pt_p).cast(),
                        std::ptr::addr_of_mut!(aout_p).cast(),
                        std::ptr::addr_of_mut!(slp_mut).cast(),
                        std::ptr::addr_of_mut!(sli_mut).cast(),
                        std::ptr::addr_of_mut!(nh_mut).cast(),
                        std::ptr::addr_of_mut!(nkv_mut).cast(),
                        std::ptr::addr_of_mut!(hd_mut).cast(),
                        std::ptr::addr_of_mut!(win_mut).cast(),
                        std::ptr::addr_of_mut!(slot_u).cast(),
                        std::ptr::addr_of_mut!(tq_bits_u).cast(),
                        std::ptr::addr_of_mut!(scale_mut).cast(),
                        std::ptr::addr_of_mut!(cap_mut).cast(),
                    ];
                    // SAFETY: paged_gqa_tq_decode_direct reduces TQ bit-planes + f16 overlay with online softmax.
                    unsafe {
                        kernels.paged_gqa_tq_decode_direct.launch(
                            (n_heads, 1, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            pdl,
                            &mut dec_params,
                        )?;
                    }
                }
            } else if let Some((mut bs_p, _, mut bsl_p, mut mpps_u)) = batch_slots {
                if let Some((mut ks_p, mut vs_p)) = k8v4_scales {
                    let mut dec_params = [
                        std::ptr::addr_of_mut!(q_p).cast(),
                        std::ptr::addr_of_mut!(kp_p).cast(),
                        std::ptr::addr_of_mut!(vp_p).cast(),
                        std::ptr::addr_of_mut!(ks_p).cast(),
                        std::ptr::addr_of_mut!(vs_p).cast(),
                        std::ptr::addr_of_mut!(pt_p).cast(),
                        std::ptr::addr_of_mut!(aout_p).cast(),
                        std::ptr::addr_of_mut!(bs_p).cast(),
                        std::ptr::addr_of_mut!(bsl_p).cast(),
                        std::ptr::addr_of_mut!(mpps_u).cast(),
                        std::ptr::addr_of_mut!(t_mut).cast(),
                        std::ptr::addr_of_mut!(nh_mut).cast(),
                        std::ptr::addr_of_mut!(nkv_mut).cast(),
                        std::ptr::addr_of_mut!(hd_mut).cast(),
                        std::ptr::addr_of_mut!(win_mut).cast(),
                        std::ptr::addr_of_mut!(scale_mut).cast(),
                        std::ptr::addr_of_mut!(cap_mut).cast(),
                    ];
                    // SAFETY: paged_gqa_flash_decode_direct_batch_k8v4 decodes B slots concurrently in one launch.
                    unsafe {
                        kernels.paged_gqa_flash_decode_direct_batch_k8v4.launch(
                            (n_heads, t_u, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            pdl,
                            &mut dec_params,
                        )?;
                    }
                } else {
                    let mut dec_params = [
                        std::ptr::addr_of_mut!(q_p).cast(),
                        std::ptr::addr_of_mut!(kp_p).cast(),
                        std::ptr::addr_of_mut!(vp_p).cast(),
                        std::ptr::addr_of_mut!(pt_p).cast(),
                        std::ptr::addr_of_mut!(aout_p).cast(),
                        std::ptr::addr_of_mut!(bs_p).cast(),
                        std::ptr::addr_of_mut!(bsl_p).cast(),
                        std::ptr::addr_of_mut!(mpps_u).cast(),
                        std::ptr::addr_of_mut!(t_mut).cast(),
                        std::ptr::addr_of_mut!(nh_mut).cast(),
                        std::ptr::addr_of_mut!(nkv_mut).cast(),
                        std::ptr::addr_of_mut!(hd_mut).cast(),
                        std::ptr::addr_of_mut!(win_mut).cast(),
                        std::ptr::addr_of_mut!(scale_mut).cast(),
                        std::ptr::addr_of_mut!(cap_mut).cast(),
                    ];
                    // SAFETY: paged_gqa_flash_decode_direct_batch decodes B slots concurrently in one launch.
                    unsafe {
                        kernels.paged_gqa_flash_decode_direct_batch.launch(
                            (n_heads, t_u, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            pdl,
                            &mut dec_params,
                        )?;
                    }
                }
            } else if t_count > 1 {
                let mut sp_mut = pos_imm;
                let use_sage2pp = kernels.supports_fp8_mma && hdim == 128 && t_count >= 16;
                if let Some((mut ks_p, mut vs_p)) = k8v4_scales {
                    let mut pf_params = [
                        std::ptr::addr_of_mut!(q_p).cast(),
                        std::ptr::addr_of_mut!(kp_p).cast(),
                        std::ptr::addr_of_mut!(vp_p).cast(),
                        std::ptr::addr_of_mut!(ks_p).cast(),
                        std::ptr::addr_of_mut!(vs_p).cast(),
                        std::ptr::addr_of_mut!(pt_p).cast(),
                        std::ptr::addr_of_mut!(aout_p).cast(),
                        std::ptr::addr_of_mut!(sp_mut).cast(),
                        std::ptr::addr_of_mut!(t_mut).cast(),
                        std::ptr::addr_of_mut!(nh_mut).cast(),
                        std::ptr::addr_of_mut!(nkv_mut).cast(),
                        std::ptr::addr_of_mut!(hd_mut).cast(),
                        std::ptr::addr_of_mut!(win_mut).cast(),
                        std::ptr::addr_of_mut!(scale_mut).cast(),
                        std::ptr::addr_of_mut!(cap_mut).cast(),
                    ];
                    if use_sage2pp {
                        // SAFETY: sage2pp_prefill_causal_k8v4 tiles 64 Q rows x 32 KV rows with INT8 QK^T + FP8-F16 PV.
                        unsafe {
                            kernels.sage2pp_prefill_causal_k8v4.launch(
                                (n_heads, t_u.div_ceil(64), 1),
                                (128, 1, 1),
                                0,
                                stream,
                                pdl,
                                &mut pf_params,
                            )?;
                        }
                    } else {
                        // SAFETY: paged_gqa_prefill_causal_k8v4 reads K8/V4-Hadamard paged KV [0..=pos] for causal prefill.
                        unsafe {
                            kernels.paged_gqa_prefill_causal_k8v4.launch(
                                (n_heads, t_u, 1),
                                (128, 1, 1),
                                0,
                                stream,
                                pdl,
                                &mut pf_params,
                            )?;
                        }
                    }
                } else {
                    let mut pf_params = [
                        std::ptr::addr_of_mut!(q_p).cast(),
                        std::ptr::addr_of_mut!(kp_p).cast(),
                        std::ptr::addr_of_mut!(vp_p).cast(),
                        std::ptr::addr_of_mut!(pt_p).cast(),
                        std::ptr::addr_of_mut!(aout_p).cast(),
                        std::ptr::addr_of_mut!(sp_mut).cast(),
                        std::ptr::addr_of_mut!(t_mut).cast(),
                        std::ptr::addr_of_mut!(nh_mut).cast(),
                        std::ptr::addr_of_mut!(nkv_mut).cast(),
                        std::ptr::addr_of_mut!(hd_mut).cast(),
                        std::ptr::addr_of_mut!(win_mut).cast(),
                        std::ptr::addr_of_mut!(scale_mut).cast(),
                        std::ptr::addr_of_mut!(cap_mut).cast(),
                    ];
                    if use_sage2pp {
                        // SAFETY: sage2pp_prefill_causal tiles 64 Q rows x 32 KV rows with INT8 QK^T + FP8-F16 PV.
                        unsafe {
                            kernels.sage2pp_prefill_causal.launch(
                                (n_heads, t_u.div_ceil(64), 1),
                                (128, 1, 1),
                                0,
                                stream,
                                pdl,
                                &mut pf_params,
                            )?;
                        }
                    } else {
                        // SAFETY: paged_gqa_prefill_causal reads paged KV pool [0..=pos] for each causal prefill token.
                        unsafe {
                            kernels.paged_gqa_prefill_causal.launch(
                                (n_heads, t_u, 1),
                                (128, 1, 1),
                                0,
                                stream,
                                pdl,
                                &mut pf_params,
                            )?;
                        }
                    }
                }
            } else if let Some(q_budget) = quest_page_budget
                && t_count == 1
                && batch_slots.is_none()
                && !kv_pool.is_k8v4()
                && kv_pool.tq_bits().is_none()
                && seq_len_imm > 0
                && seq_len_imm.div_ceil(UNIFIED_KV_PAGE_TOKENS as u32) > (q_budget as u32)
            {
                let num_pages = seq_len_imm
                    .div_ceil(UNIFIED_KV_PAGE_TOKENS as u32)
                    .min(scratch.quest_max_pages as u32);
                let top_k_pages = (q_budget as u32).min(num_pages);
                Self::launch_quest_sparse_attention_decode(
                    stream,
                    kernels,
                    scratch,
                    q_p,
                    kp_p,
                    vp_p,
                    pt_p,
                    aout_p,
                    n_heads,
                    n_kv,
                    hdim,
                    seq_len_imm,
                    num_pages,
                    top_k_pages,
                    scale_mut,
                    pdl,
                )?;
            } else if !decode_splitk || spec.sliding_window.is_some_and(|w| w <= 128) {
                let mut slp_mut = seq_len_ptr;
                let mut sli_mut = seq_len_imm;
                if let Some((mut ks_p, mut vs_p)) = k8v4_scales {
                    let mut dec_params = [
                        std::ptr::addr_of_mut!(q_p).cast(),
                        std::ptr::addr_of_mut!(kp_p).cast(),
                        std::ptr::addr_of_mut!(vp_p).cast(),
                        std::ptr::addr_of_mut!(ks_p).cast(),
                        std::ptr::addr_of_mut!(vs_p).cast(),
                        std::ptr::addr_of_mut!(pt_p).cast(),
                        std::ptr::addr_of_mut!(aout_p).cast(),
                        std::ptr::addr_of_mut!(slp_mut).cast(),
                        std::ptr::addr_of_mut!(sli_mut).cast(),
                        std::ptr::addr_of_mut!(nh_mut).cast(),
                        std::ptr::addr_of_mut!(nkv_mut).cast(),
                        std::ptr::addr_of_mut!(hd_mut).cast(),
                        std::ptr::addr_of_mut!(win_mut).cast(),
                        std::ptr::addr_of_mut!(scale_mut).cast(),
                        std::ptr::addr_of_mut!(cap_mut).cast(),
                    ];
                    // SAFETY: paged_gqa_flash_decode_direct_k8v4 reduces K8/V4-Hadamard KV context with online softmax per head.
                    unsafe {
                        kernels.paged_gqa_flash_decode_direct_k8v4.launch(
                            (n_heads, 1, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            pdl,
                            &mut dec_params,
                        )?;
                    }
                } else {
                    let mut dec_params = [
                        std::ptr::addr_of_mut!(q_p).cast(),
                        std::ptr::addr_of_mut!(kp_p).cast(),
                        std::ptr::addr_of_mut!(vp_p).cast(),
                        std::ptr::addr_of_mut!(pt_p).cast(),
                        std::ptr::addr_of_mut!(aout_p).cast(),
                        std::ptr::addr_of_mut!(slp_mut).cast(),
                        std::ptr::addr_of_mut!(sli_mut).cast(),
                        std::ptr::addr_of_mut!(nh_mut).cast(),
                        std::ptr::addr_of_mut!(nkv_mut).cast(),
                        std::ptr::addr_of_mut!(hd_mut).cast(),
                        std::ptr::addr_of_mut!(win_mut).cast(),
                        std::ptr::addr_of_mut!(scale_mut).cast(),
                        std::ptr::addr_of_mut!(cap_mut).cast(),
                    ];
                    // SAFETY: paged_gqa_flash_decode_direct reduces context with online softmax per head.
                    unsafe {
                        kernels.paged_gqa_flash_decode_direct.launch(
                            (n_heads, 1, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            pdl,
                            &mut dec_params,
                        )?;
                    }
                }
            } else {
                let mut po_p = scratch.splitk_o.dev_ptr();
                let mut pm_p = scratch.splitk_m.dev_ptr();
                let mut pl_p = scratch.splitk_l.dev_ptr();
                let mut slp_mut = seq_len_ptr;
                let mut sli_mut = seq_len_imm;
                let mut ns_mut = UNIFIED_KV_SPLITS as u32;
                if let Some((mut ks_p, mut vs_p)) = k8v4_scales {
                    let mut sk_params = [
                        std::ptr::addr_of_mut!(q_p).cast(),
                        std::ptr::addr_of_mut!(kp_p).cast(),
                        std::ptr::addr_of_mut!(vp_p).cast(),
                        std::ptr::addr_of_mut!(ks_p).cast(),
                        std::ptr::addr_of_mut!(vs_p).cast(),
                        std::ptr::addr_of_mut!(pt_p).cast(),
                        std::ptr::addr_of_mut!(po_p).cast(),
                        std::ptr::addr_of_mut!(pm_p).cast(),
                        std::ptr::addr_of_mut!(pl_p).cast(),
                        std::ptr::addr_of_mut!(slp_mut).cast(),
                        std::ptr::addr_of_mut!(sli_mut).cast(),
                        std::ptr::addr_of_mut!(nh_mut).cast(),
                        std::ptr::addr_of_mut!(nkv_mut).cast(),
                        std::ptr::addr_of_mut!(hd_mut).cast(),
                        std::ptr::addr_of_mut!(win_mut).cast(),
                        std::ptr::addr_of_mut!(ns_mut).cast(),
                        std::ptr::addr_of_mut!(scale_mut).cast(),
                        std::ptr::addr_of_mut!(cap_mut).cast(),
                    ];
                    // SAFETY: paged_gqa_flash_decode_splitk_k8v4 writes Hadamard-domain partial accumulators across num_splits CTAs/head.
                    unsafe {
                        kernels.paged_gqa_flash_decode_splitk_k8v4.launch(
                            (n_heads, UNIFIED_KV_SPLITS as u32, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            pdl,
                            &mut sk_params,
                        )?;
                    }
                    let mut mg_params = [
                        std::ptr::addr_of_mut!(po_p).cast(),
                        std::ptr::addr_of_mut!(pm_p).cast(),
                        std::ptr::addr_of_mut!(pl_p).cast(),
                        std::ptr::addr_of_mut!(aout_p).cast(),
                        std::ptr::addr_of_mut!(nh_mut).cast(),
                        std::ptr::addr_of_mut!(hd_mut).cast(),
                        std::ptr::addr_of_mut!(ns_mut).cast(),
                    ];
                    // SAFETY: paged_gqa_flash_decode_merge_k8v4 merges splitk partitions and applies inverse H_128 once before BF16 store.
                    unsafe {
                        kernels.paged_gqa_flash_decode_merge_k8v4.launch(
                            (n_heads, 1, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            pdl,
                            &mut mg_params,
                        )?;
                    }
                } else {
                    let mut sk_params = [
                        std::ptr::addr_of_mut!(q_p).cast(),
                        std::ptr::addr_of_mut!(kp_p).cast(),
                        std::ptr::addr_of_mut!(vp_p).cast(),
                        std::ptr::addr_of_mut!(pt_p).cast(),
                        std::ptr::addr_of_mut!(po_p).cast(),
                        std::ptr::addr_of_mut!(pm_p).cast(),
                        std::ptr::addr_of_mut!(pl_p).cast(),
                        std::ptr::addr_of_mut!(slp_mut).cast(),
                        std::ptr::addr_of_mut!(sli_mut).cast(),
                        std::ptr::addr_of_mut!(nh_mut).cast(),
                        std::ptr::addr_of_mut!(nkv_mut).cast(),
                        std::ptr::addr_of_mut!(hd_mut).cast(),
                        std::ptr::addr_of_mut!(win_mut).cast(),
                        std::ptr::addr_of_mut!(ns_mut).cast(),
                        std::ptr::addr_of_mut!(scale_mut).cast(),
                        std::ptr::addr_of_mut!(cap_mut).cast(),
                    ];
                    // SAFETY: paged_gqa_flash_decode_splitk writes partial accumulators across num_splits CTAs/head.
                    unsafe {
                        kernels.paged_gqa_flash_decode_splitk.launch(
                            (n_heads, UNIFIED_KV_SPLITS as u32, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            pdl,
                            &mut sk_params,
                        )?;
                    }
                    let mut mg_params = [
                        std::ptr::addr_of_mut!(po_p).cast(),
                        std::ptr::addr_of_mut!(pm_p).cast(),
                        std::ptr::addr_of_mut!(pl_p).cast(),
                        std::ptr::addr_of_mut!(aout_p).cast(),
                        std::ptr::addr_of_mut!(nh_mut).cast(),
                        std::ptr::addr_of_mut!(hd_mut).cast(),
                        std::ptr::addr_of_mut!(ns_mut).cast(),
                    ];
                    // SAFETY: paged_gqa_flash_decode_merge reduces splitk partitions into attn_out[n_heads, hdim].
                    unsafe {
                        kernels.paged_gqa_flash_decode_merge.launch(
                            (n_heads, 1, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            pdl,
                            &mut mg_params,
                        )?;
                    }
                }
            }

            launch_linear(
                stream,
                kernels,
                &lw.o_proj,
                aout_p,
                bout_p,
                scratch.exl3_splitk_part.dev_ptr(),
                t_count,
                LinearEpilogue::StoreBf16,
                pdl,
            )?;
            }

            let mut ffn_nw = lw.ffn_norm.dev_ptr();
            let mut one_sc = 1.0f32;
            if let Some(ref pan) = lw.post_attn_norm {
                let mut pw_p = pan.dev_ptr();
                let mut params = [
                    std::ptr::addr_of_mut!(res_p).cast(),
                    std::ptr::addr_of_mut!(bout_p).cast(),
                    std::ptr::addr_of_mut!(pw_p).cast(),
                    std::ptr::addr_of_mut!(ffn_nw).cast(),
                    std::ptr::addr_of_mut!(xnorm_p).cast(),
                    std::ptr::addr_of_mut!(t_mut).cast(),
                    std::ptr::addr_of_mut!(h_mut).cast(),
                    std::ptr::addr_of_mut!(eps_mut).cast(),
                    std::ptr::addr_of_mut!(add1_mut).cast(),
                    std::ptr::addr_of_mut!(one_sc).cast(),
                ];
                // SAFETY: post_norm_residual_pre_norm_bf16 normalizes branch_out before residual add and pre-norms x_norm.
                unsafe {
                    kernels.post_norm_residual_pre_norm_bf16.launch(
                        (t_u, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
            } else {
                let mut params = [
                    std::ptr::addr_of_mut!(res_p).cast(),
                    std::ptr::addr_of_mut!(bout_p).cast(),
                    std::ptr::addr_of_mut!(ffn_nw).cast(),
                    std::ptr::addr_of_mut!(xnorm_p).cast(),
                    std::ptr::addr_of_mut!(t_mut).cast(),
                    std::ptr::addr_of_mut!(h_mut).cast(),
                    std::ptr::addr_of_mut!(eps_mut).cast(),
                    std::ptr::addr_of_mut!(add1_mut).cast(),
                    std::ptr::addr_of_mut!(one_sc).cast(),
                ];
                // SAFETY: residual_add_rmsnorm_bf16 adds residual+delta and pre-norms x_norm for FFN.
                unsafe {
                    kernels.residual_add_rmsnorm_bf16.launch(
                        (t_u, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }

            match &lw.ffn {
                UnifiedFfnWeights::Dense { gate_up, down, .. } => {
                    let ffnh_p = scratch.ffn_h.dev_ptr();
                    launch_gated_pair(
                        stream,
                        kernels,
                        gate_up,
                        xnorm_p,
                        ffnh_p,
                        scratch.ffn_up_tmp.dev_ptr(),
                        scratch.exl3_splitk_part.dev_ptr(),
                        t_count,
                        dense_epi,
                        pdl,
                    )?;
                    launch_linear(
                        stream,
                        kernels,
                        down,
                        ffnh_p,
                        bout_p,
                        scratch.exl3_splitk_part.dev_ptr(),
                        t_count,
                        LinearEpilogue::StoreBf16,
                        pdl,
                    )?;
                }
                UnifiedFfnWeights::Moe(moe) => {
                    launch_moe_ffn(stream, kernels, moe, scratch, h_u as usize, t_count, act_kind, pdl)?;
                }
            }

            let mut next_nw = if l + 1 < num_layers {
                weights.layers[l + 1].attn_norm.dev_ptr()
            } else {
                weights.final_norm.dev_ptr()
            };
            let mut lsc_mut = lw.layer_scalar;
            if let Some(ref pfn) = lw.post_ffn_norm {
                let mut pw_p = pfn.dev_ptr();
                let mut params = [
                    std::ptr::addr_of_mut!(res_p).cast(),
                    std::ptr::addr_of_mut!(bout_p).cast(),
                    std::ptr::addr_of_mut!(pw_p).cast(),
                    std::ptr::addr_of_mut!(next_nw).cast(),
                    std::ptr::addr_of_mut!(xnorm_p).cast(),
                    std::ptr::addr_of_mut!(t_mut).cast(),
                    std::ptr::addr_of_mut!(h_mut).cast(),
                    std::ptr::addr_of_mut!(eps_mut).cast(),
                    std::ptr::addr_of_mut!(add1_mut).cast(),
                    std::ptr::addr_of_mut!(lsc_mut).cast(),
                ];
                // SAFETY: post_norm_residual_pre_norm_bf16 normalizes FFN output, applies layer_scalar, and pre-norms next layer/final.
                unsafe {
                    kernels.post_norm_residual_pre_norm_bf16.launch(
                        (t_u, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
            } else {
                let mut params = [
                    std::ptr::addr_of_mut!(res_p).cast(),
                    std::ptr::addr_of_mut!(bout_p).cast(),
                    std::ptr::addr_of_mut!(next_nw).cast(),
                    std::ptr::addr_of_mut!(xnorm_p).cast(),
                    std::ptr::addr_of_mut!(t_mut).cast(),
                    std::ptr::addr_of_mut!(h_mut).cast(),
                    std::ptr::addr_of_mut!(eps_mut).cast(),
                    std::ptr::addr_of_mut!(add1_mut).cast(),
                    std::ptr::addr_of_mut!(lsc_mut).cast(),
                ];
                // SAFETY: residual_add_rmsnorm_bf16 adds FFN delta, applies layer_scalar, and pre-norms next layer/final.
                unsafe {
                    kernels.residual_add_rmsnorm_bf16.launch(
                        (t_u, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn run_hidden_forward_chunk(
        &mut self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<usize, RuntimeError> {
        let t_count = tokens.len();
        if t_count == 0 || t_count > self.scratch.max_t_chunk {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid forward chunk len {t_count}"
            )));
        }

        let end_len = start_pos + t_count;
        let table_grew = self.kv_mgr.advance_seq_len(slot, end_len)?;
        if table_grew || t_count > 1 || start_pos == 0 {
            let pages = self.kv_mgr.slot_pages(slot)?;
            self.kv_pool
                .sync_slot_page_table(slot, pages, &self.stream)?;
        }

        if t_count == 1 && self.opts.use_graphs && self.quest_page_budget.is_none() {
            let kv_gt_128 = end_len > 128;
            self.scratch
                .write_ctrl_pinned(tokens[0], start_pos as u32, end_len as u32);

            if let std::collections::hash_map::Entry::Vacant(e) =
                self.decode_graphs.entry((slot, kv_gt_128))
            {
                self.stream.begin_capture()?;
                // SAFETY: ctrl_pinned and ctrl_dev hold 12 bytes of [token, pos, seq_len].
                unsafe {
                    self.stream.htod_ptr_async(
                        self.scratch.ctrl_dev.dev_ptr(),
                        self.scratch.ctrl_pinned.as_ptr(),
                        12,
                    )?;
                }
                Self::record_forward_chunk(
                    &self.ctx,
                    &self.stream,
                    &self.kernels,
                    &self.weights,
                    &self.kv_pool,
                    &self.scratch,
                    &self.config,
                    &self.opts,
                    slot,
                    1,
                    self.scratch.ctrl_dev.dev_ptr(),
                    self.scratch.ctrl_dev.slice_ptr(4),
                    0,
                    self.scratch.ctrl_dev.slice_ptr(8),
                    0,
                    kv_gt_128,
                    None,
                )?;
                let exec = self.stream.end_capture_instantiate()?;
                e.insert(exec);
            }
            self.decode_graphs[&(slot, kv_gt_128)].launch(&self.stream)?;
        } else {
            self.scratch.tok_dev.htod_async(tokens, &self.stream)?;
            Self::record_forward_chunk_with_quest(
                &self.ctx,
                &self.stream,
                &self.kernels,
                &self.weights,
                &self.kv_pool,
                &self.scratch,
                &self.config,
                &self.opts,
                slot,
                t_count,
                self.scratch.tok_dev.dev_ptr(),
                0,
                start_pos as u32,
                0,
                end_len as u32,
                end_len > 128,
                None,
                self.quest_page_budget,
            )?;
        }

        Ok(t_count - 1)
    }

    fn launch_lm_head_logits_row(&self, row_idx: usize) -> Result<(), RuntimeError> {
        let pdl = should_enable_pdl(
            self.opts.use_pdl,
            self.ctx.info.cc_major,
            self.sm_count,
            1,
            self.config.vocab_size.div_ceil(4),
        );
        let mut h_p = self
            .scratch
            .x_norm
            .slice_ptr(row_idx * (self.config.hidden_size as usize) * 2);
        let mut out_p = self.scratch.lm_logits_dev.dev_ptr();
        let mut t_u = 1u32;
        let mut v_u = self.config.vocab_size;
        let mut h_u = self.config.hidden_size;

        match &self.weights.lm_head {
            QuantLinear::Bf16 { w, .. } => {
                let mut w_p = w.dev_ptr();
                let mut params = [
                    std::ptr::addr_of_mut!(h_p).cast(),
                    std::ptr::addr_of_mut!(w_p).cast(),
                    std::ptr::addr_of_mut!(out_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                // SAFETY: lm_head_logits_bf16 computes 4 vocab rows/CTA into lm_logits_dev[vocab].
                unsafe {
                    self.kernels.lm_head_logits_bf16.launch(
                        (v_u.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }
            QuantLinear::Fp8 { w, scales, .. } => {
                let mut w_p = w.dev_ptr();
                let mut s_p = scales.dev_ptr();
                let mut params = [
                    std::ptr::addr_of_mut!(h_p).cast(),
                    std::ptr::addr_of_mut!(w_p).cast(),
                    std::ptr::addr_of_mut!(s_p).cast(),
                    std::ptr::addr_of_mut!(out_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                // SAFETY: lm_head_logits_fp8 computes 4 vocab rows/CTA into lm_logits_dev[vocab].
                unsafe {
                    self.kernels.lm_head_logits_fp8.launch(
                        (v_u.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }
            QuantLinear::Nvfp4 { packed, scales, .. } => {
                let mut wp_p = packed.dev_ptr();
                let mut ws_p = scales.dev_ptr();
                let mut sc2 = self.weights.lm_head_nvfp4_scale2.unwrap_or(1.0);
                let mut params = [
                    std::ptr::addr_of_mut!(h_p).cast(),
                    std::ptr::addr_of_mut!(wp_p).cast(),
                    std::ptr::addr_of_mut!(ws_p).cast(),
                    std::ptr::addr_of_mut!(sc2).cast(),
                    std::ptr::addr_of_mut!(out_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                // SAFETY: lm_head_logits_nvfp4 computes 4 vocab rows/CTA into lm_logits_dev[vocab].
                unsafe {
                    self.kernels.lm_head_logits_nvfp4.launch(
                        (v_u.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }
            QuantLinear::Exl3 { .. } | QuantLinear::GgufNative { .. } => {
                return Err(RuntimeError::InvalidArgument(
                    "lm_head logits require bf16, fp8, or nvfp4".into(),
                ));
            }
        }

        if let Some(cap) = self.config.final_logit_softcapping
            && cap > 0.0
        {
            let mut cap_mut = cap;
            let mut n_mut = v_u;
            let mut sc_params = [
                std::ptr::addr_of_mut!(out_p).cast(),
                std::ptr::addr_of_mut!(n_mut).cast(),
                std::ptr::addr_of_mut!(cap_mut).cast(),
            ];
            // SAFETY: logit_softcap_f32 updates lm_logits_dev[vocab] in-place.
            unsafe {
                self.kernels.logit_softcap_f32.launch(
                    (v_u.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    pdl,
                    &mut sc_params,
                )?;
            }
        }
        Ok(())
    }

    fn read_logits_row(&self, row_idx: usize, out_logits: &mut [f32]) -> Result<(), RuntimeError> {
        let vocab = self.config.vocab_size as usize;
        self.launch_lm_head_logits_row(row_idx)?;
        self.scratch
            .lm_logits_dev
            .dtoh_async(&mut out_logits[..vocab], &self.stream)?;
        self.stream.sync()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_lm_head_topk_rows(
        stream: &CudaStream,
        kernels: &UnifiedKernels,
        weights: &UnifiedWeights,
        scratch: &UnifiedScratch,
        cfg: &ModelConfig,
        pdl: bool,
        start_row: usize,
        count: usize,
        k_clamped: usize,
        apply_softcap: bool,
    ) -> Result<(), RuntimeError> {
        let mut h_p = scratch.x_norm.slice_ptr(start_row * (cfg.hidden_size as usize) * 2);
        let mut ps_p = scratch.lm_topk_part_scores.dev_ptr();
        let mut pi_p = scratch.lm_topk_part_ids.dev_ptr();
        let mut os_p = scratch.lm_topk_out_scores.dev_ptr();
        let mut oi_p = scratch.lm_topk_out_ids.dev_ptr();
        let mut t_u = count as u32;
        let mut v_u = cfg.vocab_size;
        let mut h_u = cfg.hidden_size;
        let mut n_parts = v_u.div_ceil(64).clamp(1, UNIFIED_MAX_TOPK_PARTS as u32);

        match &weights.lm_head {
            QuantLinear::Bf16 { w, .. } => {
                let mut w_p = w.dev_ptr();
                let mut params = [
                    std::ptr::addr_of_mut!(h_p).cast(),
                    std::ptr::addr_of_mut!(w_p).cast(),
                    std::ptr::addr_of_mut!(ps_p).cast(),
                    std::ptr::addr_of_mut!(pi_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                    std::ptr::addr_of_mut!(n_parts).cast(),
                ];
                // SAFETY: lm_head_topk_bf16 writes count * n_parts * 16 candidate scores/IDs.
                unsafe {
                    kernels.lm_head_topk_bf16.launch(
                        (n_parts, t_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }
            QuantLinear::Fp8 { w, scales, .. } => {
                let mut w_p = w.dev_ptr();
                let mut s_p = scales.dev_ptr();
                let mut params = [
                    std::ptr::addr_of_mut!(h_p).cast(),
                    std::ptr::addr_of_mut!(w_p).cast(),
                    std::ptr::addr_of_mut!(s_p).cast(),
                    std::ptr::addr_of_mut!(ps_p).cast(),
                    std::ptr::addr_of_mut!(pi_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                    std::ptr::addr_of_mut!(n_parts).cast(),
                ];
                // SAFETY: lm_head_topk_fp8 writes count * n_parts * 16 candidate scores/IDs.
                unsafe {
                    kernels.lm_head_topk_fp8.launch(
                        (n_parts, t_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }
            QuantLinear::Nvfp4 { packed, scales, .. } => {
                let mut wp_p = packed.dev_ptr();
                let mut ws_p = scales.dev_ptr();
                let mut sc2 = weights.lm_head_nvfp4_scale2.unwrap_or(1.0);
                let mut params = [
                    std::ptr::addr_of_mut!(h_p).cast(),
                    std::ptr::addr_of_mut!(wp_p).cast(),
                    std::ptr::addr_of_mut!(ws_p).cast(),
                    std::ptr::addr_of_mut!(sc2).cast(),
                    std::ptr::addr_of_mut!(ps_p).cast(),
                    std::ptr::addr_of_mut!(pi_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                    std::ptr::addr_of_mut!(n_parts).cast(),
                ];
                // SAFETY: lm_head_topk_nvfp4 writes count * n_parts * 16 candidate scores/IDs.
                unsafe {
                    kernels.lm_head_topk_nvfp4.launch(
                        (n_parts, t_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }
            QuantLinear::Exl3 { .. } | QuantLinear::GgufNative { .. } => {
                return Err(RuntimeError::InvalidArgument(
                    "lm_head topk requires bf16, fp8, or nvfp4".into(),
                ));
            }
        }

        let mut k_u = k_clamped as u32;
        let mut cap_mut = if apply_softcap {
            cfg.final_logit_softcapping.unwrap_or(0.0)
        } else {
            0.0
        };
        let mut red_params = [
            std::ptr::addr_of_mut!(ps_p).cast(),
            std::ptr::addr_of_mut!(pi_p).cast(),
            std::ptr::addr_of_mut!(os_p).cast(),
            std::ptr::addr_of_mut!(oi_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(n_parts).cast(),
            std::ptr::addr_of_mut!(k_u).cast(),
            std::ptr::addr_of_mut!(cap_mut).cast(),
        ];
        // SAFETY: lm_head_topk_reduce reduces n_parts*16 entries into count * k_clamped outputs cleanly.
        unsafe {
            kernels.lm_head_topk_reduce.launch(
                (t_u, 1, 1),
                (256, 1, 1),
                0,
                stream,
                pdl,
                &mut red_params,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_lm_head_topk_row(
        stream: &CudaStream,
        kernels: &UnifiedKernels,
        weights: &UnifiedWeights,
        scratch: &UnifiedScratch,
        cfg: &ModelConfig,
        pdl: bool,
        row_idx: usize,
        k_clamped: usize,
        apply_softcap: bool,
    ) -> Result<(), RuntimeError> {
        Self::record_lm_head_topk_rows(
            stream,
            kernels,
            weights,
            scratch,
            cfg,
            pdl,
            row_idx,
            1,
            k_clamped,
            apply_softcap,
        )
    }

    fn launch_lm_head_topk_row(&self, row_idx: usize, k_top: usize, apply_softcap: bool) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        let pdl = should_enable_pdl(
            self.opts.use_pdl,
            self.ctx.info.cc_major,
            self.sm_count,
            1,
            self.config.vocab_size.div_ceil(128).min(UNIFIED_MAX_TOPK_PARTS as u32),
        );
        let k_clamped = k_top.clamp(1, UNIFIED_MAX_GPU_TOPK);
        Self::record_lm_head_topk_row(
            &self.stream,
            &self.kernels,
            &self.weights,
            &self.scratch,
            &self.config,
            pdl,
            row_idx,
            k_clamped,
            apply_softcap,
        )?;
        let mut scores = vec![0.0f32; UNIFIED_MAX_GPU_TOPK];
        let mut ids = vec![u32::MAX; UNIFIED_MAX_GPU_TOPK];
        self.scratch
            .lm_topk_out_scores
            .dtoh_async(&mut scores, &self.stream)?;
        self.scratch
            .lm_topk_out_ids
            .dtoh_async(&mut ids, &self.stream)?;
        self.stream.sync()?;
        scores.truncate(k_clamped);
        ids.truncate(k_clamped);
        Ok((scores, ids))
    }

    fn run_topk_decode_graph_step(
        &mut self,
        slot: usize,
        token: u32,
        start_pos: usize,
        k_top: usize,
    ) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        let end_len = start_pos + 1;
        let table_grew = self.kv_mgr.advance_seq_len(slot, end_len)?;
        if table_grew || start_pos == 0 {
            let pages = self.kv_mgr.slot_pages(slot)?;
            self.kv_pool
                .sync_slot_page_table(slot, pages, &self.stream)?;
        }
        let kv_gt_128 = end_len > 128;
        let k_clamped = k_top.clamp(1, UNIFIED_MAX_GPU_TOPK);
        self.scratch
            .write_ctrl_pinned(token, start_pos as u32, end_len as u32);

        let pdl = should_enable_pdl(
            self.opts.use_pdl,
            self.ctx.info.cc_major,
            self.sm_count,
            1,
            self.config.hidden_size.div_ceil(8),
        );
        if let std::collections::hash_map::Entry::Vacant(e) =
            self.topk_decode_graphs.entry((slot, kv_gt_128, k_clamped))
        {
            self.stream.begin_capture()?;
            // SAFETY: ctrl_pinned and ctrl_dev hold 12 bytes of [token, pos, seq_len].
            unsafe {
                self.stream.htod_ptr_async(
                    self.scratch.ctrl_dev.dev_ptr(),
                    self.scratch.ctrl_pinned.as_ptr(),
                    12,
                )?;
            }
            Self::record_forward_chunk(
                &self.ctx,
                &self.stream,
                &self.kernels,
                &self.weights,
                &self.kv_pool,
                &self.scratch,
                &self.config,
                &self.opts,
                slot,
                1,
                self.scratch.ctrl_dev.dev_ptr(),
                self.scratch.ctrl_dev.slice_ptr(4),
                0,
                self.scratch.ctrl_dev.slice_ptr(8),
                0,
                kv_gt_128,
                None,
            )?;
            Self::record_lm_head_topk_row(
                &self.stream,
                &self.kernels,
                &self.weights,
                &self.scratch,
                &self.config,
                pdl,
                0,
                k_clamped,
                true,
            )?;
            // SAFETY: topk_scores_pinned and topk_ids_pinned hold at least k_clamped * 4 bytes.
            unsafe {
                self.stream.dtoh_ptr_async(
                    self.scratch
                        .topk_scores_pinned
                        .as_mut_slice()
                        .as_mut_ptr()
                        .cast(),
                    self.scratch.lm_topk_out_scores.dev_ptr(),
                    k_clamped * 4,
                )?;
                self.stream.dtoh_ptr_async(
                    self.scratch
                        .topk_ids_pinned
                        .as_mut_slice()
                        .as_mut_ptr()
                        .cast(),
                    self.scratch.lm_topk_out_ids.dev_ptr(),
                    k_clamped * 4,
                )?;
            }
            let exec = self.stream.end_capture_instantiate()?;
            e.insert(exec);
        }
        self.topk_decode_graphs[&(slot, kv_gt_128, k_clamped)].launch(&self.stream)?;
        self.stream.sync()?;
        let scores: Vec<f32> = self
            .scratch
            .topk_scores_pinned
            .as_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .take(k_clamped)
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        let ids: Vec<u32> = self
            .scratch
            .topk_ids_pinned
            .as_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .take(k_clamped)
            .map(|&b| u32::from_le_bytes(b))
            .collect();
        Ok((scores, ids))
    }

    fn can_use_full_argmax_kernel(&self, count: usize) -> bool {
        let h_u = self.config.hidden_size;
        if !h_u.is_multiple_of(32) || count == 0 {
            return false;
        }
        let t_u = count as u32;
        let smem = match &self.weights.lm_head {
            QuantLinear::Bf16 { .. } | QuantLinear::Fp8 { .. } => {
                if t_u == 1 {
                    h_u.saturating_mul(2)
                } else {
                    h_u.saturating_mul(16)
                }
            }
            QuantLinear::Nvfp4 { .. } | QuantLinear::Exl3 { .. } | QuantLinear::GgufNative { .. } => {
                t_u.min(8).saturating_mul(h_u).saturating_mul(2)
            }
        };
        smem <= 49_152
    }

    #[allow(clippy::too_many_arguments)]
    fn record_full_argmax_rows(
        stream: &CudaStream,
        kernels: &UnifiedKernels,
        weights: &UnifiedWeights,
        scratch: &UnifiedScratch,
        cfg: &ModelConfig,
        sm_count: u32,
        pdl: bool,
        start_row: usize,
        count: usize,
    ) -> Result<(), RuntimeError> {
        let h_u = cfg.hidden_size;
        scratch.lm_best_packed.memset_zero_async(count * 8, stream)?;
        let mut h_p = scratch.x_norm.slice_ptr(start_row * (h_u as usize) * 2);
        let mut bp_p = scratch.lm_best_packed.dev_ptr();
        let mut arg_p = scratch.lm_argmax_out.dev_ptr();
        let mut t_u = count as u32;
        let mut v_u = cfg.vocab_size;
        let mut h_u_mut = h_u;
        let full_smem = match &weights.lm_head {
            QuantLinear::Bf16 { .. } | QuantLinear::Fp8 { .. } => {
                if t_u == 1 {
                    h_u * 2
                } else {
                    8 * h_u * 2
                }
            }
            QuantLinear::Nvfp4 { .. } | QuantLinear::Exl3 { .. } | QuantLinear::GgufNative { .. } => {
                t_u.min(8) * h_u * 2
            }
        };
        let full_ctas = (sm_count * 2).clamp(32, 512);
        let grid_y = t_u.div_ceil(8);

        match &weights.lm_head {
            QuantLinear::Bf16 { w, .. } => {
                let mut w_p = w.dev_ptr();
                let mut params = [
                    std::ptr::addr_of_mut!(h_p).cast(),
                    std::ptr::addr_of_mut!(w_p).cast(),
                    std::ptr::addr_of_mut!(bp_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                ];
                // SAFETY: lm_head_full_argmax_bf16 computes row argmax into lm_best_packed[0..t_u].
                unsafe {
                    kernels.lm_head_full_argmax_bf16.launch(
                        (full_ctas, grid_y, 1),
                        (128, 1, 1),
                        full_smem,
                        stream,
                        false,
                        &mut params,
                    )?;
                }
            }
            QuantLinear::Fp8 { w, scales, .. } => {
                let mut w_p = w.dev_ptr();
                let mut s_p = scales.dev_ptr();
                let mut params = [
                    std::ptr::addr_of_mut!(h_p).cast(),
                    std::ptr::addr_of_mut!(w_p).cast(),
                    std::ptr::addr_of_mut!(s_p).cast(),
                    std::ptr::addr_of_mut!(bp_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                ];
                // SAFETY: lm_head_full_argmax_fp8 computes row argmax into lm_best_packed[0..t_u].
                unsafe {
                    kernels.lm_head_full_argmax_fp8.launch(
                        (full_ctas, grid_y, 1),
                        (128, 1, 1),
                        full_smem,
                        stream,
                        false,
                        &mut params,
                    )?;
                }
            }
            QuantLinear::Nvfp4 {
                packed,
                scales,
                scale2,
                ..
            } => {
                let mut wp_p = packed.dev_ptr();
                let mut ws_p = scales.dev_ptr();
                let mut s2_p = scale2.dev_ptr();
                let mut params = [
                    std::ptr::addr_of_mut!(h_p).cast(),
                    std::ptr::addr_of_mut!(wp_p).cast(),
                    std::ptr::addr_of_mut!(ws_p).cast(),
                    std::ptr::addr_of_mut!(s2_p).cast(),
                    std::ptr::addr_of_mut!(bp_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                ];
                // SAFETY: lm_head_full_argmax_nvfp4 computes row argmax into lm_best_packed[0..t_u].
                unsafe {
                    kernels.lm_head_full_argmax_nvfp4.launch(
                        (full_ctas, grid_y, 1),
                        (128, 1, 1),
                        full_smem,
                        stream,
                        false,
                        &mut params,
                    )?;
                }
            }
            QuantLinear::Exl3 { .. } | QuantLinear::GgufNative { .. } => {
                return Err(RuntimeError::InvalidArgument(
                    "lm_head argmax requires bf16, fp8, or nvfp4".into(),
                ));
            }
        }

        let mut unpk_params = [
            std::ptr::addr_of_mut!(bp_p).cast(),
            std::ptr::addr_of_mut!(arg_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
        ];
        // SAFETY: lm_head_unpack_argmax extracts best token IDs to lm_argmax_out[0..t_u].
        unsafe {
            kernels.lm_head_unpack_argmax.launch(
                (1, 1, 1),
                (64, 1, 1),
                0,
                stream,
                pdl,
                &mut unpk_params,
            )?;
        }
        Ok(())
    }

    fn run_greedy_decode_graph_step(
        &mut self,
        slot: usize,
        token: u32,
        start_pos: usize,
    ) -> Result<u32, RuntimeError> {
        let end_len = start_pos + 1;
        let table_grew = self.kv_mgr.advance_seq_len(slot, end_len)?;
        if table_grew || start_pos == 0 {
            let pages = self.kv_mgr.slot_pages(slot)?;
            self.kv_pool
                .sync_slot_page_table(slot, pages, &self.stream)?;
        }
        let kv_gt_128 = end_len > 128;
        self.scratch
            .write_ctrl_pinned(token, start_pos as u32, end_len as u32);

        let pdl = should_enable_pdl(
            self.opts.use_pdl,
            self.ctx.info.cc_major,
            self.sm_count,
            1,
            self.config.hidden_size.div_ceil(8),
        );
        if let std::collections::hash_map::Entry::Vacant(e) =
            self.greedy_decode_graphs.entry((slot, kv_gt_128))
        {
            self.stream.begin_capture()?;
            // SAFETY: ctrl_pinned and ctrl_dev hold 12 bytes of [token, pos, seq_len].
            unsafe {
                self.stream.htod_ptr_async(
                    self.scratch.ctrl_dev.dev_ptr(),
                    self.scratch.ctrl_pinned.as_ptr(),
                    12,
                )?;
            }
            Self::record_forward_chunk(
                &self.ctx,
                &self.stream,
                &self.kernels,
                &self.weights,
                &self.kv_pool,
                &self.scratch,
                &self.config,
                &self.opts,
                slot,
                1,
                self.scratch.ctrl_dev.dev_ptr(),
                self.scratch.ctrl_dev.slice_ptr(4),
                0,
                self.scratch.ctrl_dev.slice_ptr(8),
                0,
                kv_gt_128,
                None,
            )?;
            Self::record_full_argmax_rows(
                &self.stream,
                &self.kernels,
                &self.weights,
                &self.scratch,
                &self.config,
                self.sm_count,
                pdl,
                0,
                1,
            )?;
            // SAFETY: argmax_pinned holds 4 bytes for the single u32 argmax token ID.
            unsafe {
                self.stream.dtoh_ptr_async(
                    self.scratch
                        .argmax_pinned
                        .as_mut_slice()
                        .as_mut_ptr()
                        .cast(),
                    self.scratch.lm_argmax_out.dev_ptr(),
                    4,
                )?;
            }
            let exec = self.stream.end_capture_instantiate()?;
            e.insert(exec);
        }
        self.greedy_decode_graphs[&(slot, kv_gt_128)].launch(&self.stream)?;
        self.stream.sync()?;
        let b = self.scratch.argmax_pinned.as_slice();
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn greedy_argmax_rows_into(&self, start_row: usize, out: &mut [u32]) -> Result<(), RuntimeError> {
        let count = out.len();
        if count == 0 {
            return Ok(());
        }
        if start_row + count > self.scratch.max_t_chunk {
            return Err(RuntimeError::InvalidArgument(format!(
                "greedy_argmax_rows range [{start_row}..{}) exceeds chunk limit {}",
                start_row + count,
                self.scratch.max_t_chunk
            )));
        }
        let pdl = should_enable_pdl(
            self.opts.use_pdl,
            self.ctx.info.cc_major,
            self.sm_count,
            count,
            self.config.vocab_size.div_ceil(64).min(self.sm_count * 4),
        );
        if self.can_use_full_argmax_kernel(count) {
            Self::record_full_argmax_rows(
                &self.stream,
                &self.kernels,
                &self.weights,
                &self.scratch,
                &self.config,
                self.sm_count,
                pdl,
                start_row,
                count,
            )?;
            self.scratch.lm_argmax_out.dtoh_async(out, &self.stream)?;
            self.stream.sync()?;
            return Ok(());
        }

        for (r, dst) in out.iter_mut().enumerate() {
            let (_, ids) = self.launch_lm_head_topk_row(start_row + r, 1, false)?;
            *dst = ids.first().copied().unwrap_or(0);
        }
        Ok(())
    }

    pub fn greedy_argmax_rows(
        &self,
        start_row: usize,
        count: usize,
    ) -> Result<Vec<u32>, RuntimeError> {
        let mut out = vec![0u32; count];
        self.greedy_argmax_rows_into(start_row, &mut out)?;
        Ok(out)
    }

    fn greedy_argmax_row(&self, row_idx: usize) -> Result<u32, RuntimeError> {
        let mut tok = [0u32; 1];
        self.greedy_argmax_rows_into(row_idx, &mut tok)?;
        Ok(tok[0])
    }

    /// Prepares `slot` for prefilling `tokens`, restoring any VRAM-evicted 64-token radix pages
    /// from `host_kv_tier` via `htod_async`, and returns the starting token cursor for compute.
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
        self.ctx.make_current()?;
        let mut matched = self
            .kv_mgr
            .prepare_prefill_with_policy(slot, tokens, priority, session_id)?;
        self.kv_pool.invalidate_slot_overlay(slot, &self.stream)?;
        let pages = self.kv_mgr.slot_pages(slot)?.to_vec();
        self.kv_pool
            .sync_slot_page_table(slot, &pages, &self.stream)?;

        // Restore any full 64-token radix pages strictly before the last token from Host RAM tier.
        let share_pages = (tokens.len().saturating_sub(1)) / UNIFIED_KV_PAGE_TOKENS;
        let mut pg_idx = matched / UNIFIED_KV_PAGE_TOKENS;
        while pg_idx < share_pages {
            let end_tok = (pg_idx + 1) * UNIFIED_KV_PAGE_TOKENS;
            if let Some(host_page) = self.host_kv_tier.get(&tokens[..end_tok]) {
                self.kv_pool
                    .restore_page_from_host(pages[pg_idx], host_page, &self.stream)?;
                matched = end_tok;
                pg_idx += 1;
            } else {
                break;
            }
        }
        if matched > 0 {
            self.kv_mgr.advance_seq_len(slot, matched)?;
        }
        Ok(matched)
    }

    /// Commits computed prefix pages (aligned to 64 tokens) when prefill is cancelled early.
    pub fn commit_partial_prefill(
        &mut self,
        slot: usize,
        computed_tokens: &[u32],
        priority: CachePriority,
    ) -> Result<usize, RuntimeError> {
        self.ctx.make_current()?;
        if priority == CachePriority::Ephemeral {
            return Ok(0);
        }
        let aligned = (computed_tokens.len() / UNIFIED_KV_PAGE_TOKENS) * UNIFIED_KV_PAGE_TOKENS;
        let pages = self.kv_mgr.slot_pages(slot)?.to_vec();
        let n_pages = aligned / UNIFIED_KV_PAGE_TOKENS;
        for (pg_idx, &pg) in pages.iter().enumerate().take(n_pages) {
            let tok_end = (pg_idx + 1) * UNIFIED_KV_PAGE_TOKENS;
            if !self.host_kv_tier.contains_prefix(&computed_tokens[..tok_end]) {
                let host_page = self.kv_pool.dump_page_to_host(
                    pg,
                    computed_tokens[..tok_end].to_vec(),
                    &self.stream,
                )?;
                self.host_kv_tier.insert(host_page);
            }
        }
        self.kv_mgr
            .commit_partial_prefix(slot, computed_tokens, priority)
    }

    pub fn export_slot_kv_checkpoint(
        &mut self,
        slot: usize,
        tokens: Vec<u32>,
    ) -> Result<Option<SlotCheckpointPayload>, RuntimeError> {
        self.ctx.make_current()?;
        if self.config.gdn_layer_count() > 0 {
            return Ok(None);
        }
        let aligned = (tokens.len() / UNIFIED_KV_PAGE_TOKENS) * UNIFIED_KV_PAGE_TOKENS;
        let n_pages = aligned / UNIFIED_KV_PAGE_TOKENS;
        if n_pages == 0 {
            return Ok(None);
        }
        let slot_pages = self.kv_mgr.slot_pages(slot)?.to_vec();
        if slot_pages.len() < n_pages {
            return Ok(None);
        }
        let mut packed = Vec::new();
        for (pg_idx, &pg) in slot_pages.iter().enumerate().take(n_pages) {
            let tok_end = (pg_idx + 1) * UNIFIED_KV_PAGE_TOKENS;
            let host_page = if let Some(cached) = self.host_kv_tier.get(&tokens[..tok_end]) {
                cached.clone()
            } else {
                self.kv_pool.dump_page_to_host(
                    pg,
                    tokens[..tok_end].to_vec(),
                    &self.stream,
                )?
            };
            let encoded = host_page.encode_binary(pg_idx as u64, 0xD41C_0001)?;
            packed.extend_from_slice(&(encoded.len() as u64).to_le_bytes());
            packed.extend_from_slice(&encoded);
        }
        Ok(Some(SlotCheckpointPayload {
            backend_kind: 1,
            tokens: tokens[..aligned].to_vec(),
            seq_len: aligned,
            num_pages: n_pages,
            k_pages: packed,
            v_pages: Vec::new(),
            gdn_conv: Vec::new(),
            gdn_s: Vec::new(),
            hq_residual: Vec::new(),
        }))
    }

    pub fn import_slot_kv_checkpoint(
        &mut self,
        payload: &SlotCheckpointPayload,
    ) -> Result<usize, RuntimeError> {
        if payload.backend_kind != 1 {
            return Ok(0);
        }
        let mut pos = 0usize;
        let mut pg_idx = 0usize;
        let mut decoded = Vec::with_capacity(payload.num_pages);
        while pos + 8 <= payload.k_pages.len() {
            let len = u64::from_le_bytes([
                payload.k_pages[pos],
                payload.k_pages[pos + 1],
                payload.k_pages[pos + 2],
                payload.k_pages[pos + 3],
                payload.k_pages[pos + 4],
                payload.k_pages[pos + 5],
                payload.k_pages[pos + 6],
                payload.k_pages[pos + 7],
            ]) as usize;
            pos += 8;
            if pos + len > payload.k_pages.len() {
                return Err(RuntimeError::StateError(
                    "truncated packed HostKvPage in disk checkpoint".into(),
                ));
            }
            let page = HostKvPage::decode_binary(
                &payload.k_pages[pos..pos + len],
                pg_idx as u64,
                0xD41C_0001,
            )?;
            decoded.push(page);
            pos += len;
            pg_idx += 1;
        }
        if pos != payload.k_pages.len() || decoded.len() != payload.num_pages {
            return Err(RuntimeError::StateError(
                "mismatched HostKvPage count in disk checkpoint".into(),
            ));
        }
        for page in decoded {
            self.host_kv_tier.insert(page);
        }
        Ok(payload.seq_len)
    }

    /// Runs a slice of prefill tokens `[start_pos..start_pos + tokens.len()]` on `slot`,
    /// snapshotting any newly completed full 64-token radix pages into `host_kv_tier`.
    pub fn prefill_slice_hidden(
        &mut self,
        slot: usize,
        full_prompt: &[u32],
        start_pos: usize,
        end_pos: usize,
    ) -> Result<usize, RuntimeError> {
        self.ctx.make_current()?;
        let mut last_row = 0usize;
        let mut cursor = start_pos;
        let chunk_cap = self.scratch.max_t_chunk;
        while cursor < end_pos {
            let chunk_end = (cursor + chunk_cap).min(end_pos);
            last_row =
                self.run_hidden_forward_chunk(slot, &full_prompt[cursor..chunk_end], cursor)?;
            cursor = chunk_end;
        }

        // Snapshot any newly computed full 64-token radix pages into the Host RAM tier.
        let share_end = (full_prompt.len().saturating_sub(1) / UNIFIED_KV_PAGE_TOKENS)
            * UNIFIED_KV_PAGE_TOKENS;
        let snap_end = end_pos.min(share_end);
        let first_pg = start_pos / UNIFIED_KV_PAGE_TOKENS;
        let last_pg = snap_end / UNIFIED_KV_PAGE_TOKENS;
        if last_pg > first_pg {
            let pages = self.kv_mgr.slot_pages(slot)?.to_vec();
            for (pg_idx, &pg) in pages.iter().enumerate().take(last_pg).skip(first_pg) {
                let tok_end = (pg_idx + 1) * UNIFIED_KV_PAGE_TOKENS;
                if !self.host_kv_tier.contains_prefix(&full_prompt[..tok_end]) {
                    let host_page = self.kv_pool.dump_page_to_host(
                        pg,
                        full_prompt[..tok_end].to_vec(),
                        &self.stream,
                    )?;
                    self.host_kv_tier.insert(host_page);
                }
            }
        }
        Ok(last_row)
    }

    pub fn finish_prefill_greedy(&mut self, last_row: usize) -> Result<u32, RuntimeError> {
        self.ctx.make_current()?;
        self.greedy_argmax_row(last_row)
    }

    pub fn finish_prefill_topk(
        &mut self,
        last_row: usize,
        k_top: usize,
    ) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        self.ctx.make_current()?;
        self.launch_lm_head_topk_row(last_row, k_top, true)
    }

    pub fn finish_prefill_logits(
        &mut self,
        last_row: usize,
    ) -> Result<(u32, Vec<f32>), RuntimeError> {
        self.ctx.make_current()?;
        let vocab = self.config.vocab_size as usize;
        let mut logits = vec![0.0f32; vocab];
        self.read_logits_row(last_row, &mut logits)?;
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

    fn run_prefill_sequence(&mut self, slot: usize, tokens: &[u32]) -> Result<usize, RuntimeError> {
        let matched = self.prefill_prepare_range(slot, tokens)?;
        self.prefill_slice_hidden(slot, tokens, matched, tokens.len())
    }

    pub fn prefill_with_logits(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<(u32, Vec<f32>), RuntimeError> {
        self.ctx.make_current()?;
        let last_row = self.run_prefill_sequence(slot, tokens)?;
        let vocab = self.config.vocab_size as usize;
        let mut logits = vec![0.0f32; vocab];
        self.read_logits_row(last_row, &mut logits)?;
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
        self.ctx.make_current()?;
        let start_pos = self.kv_mgr.slot_seq_len(slot)?;
        let last_row = self.run_hidden_forward_chunk(slot, &[token], start_pos)?;
        self.read_logits_row(last_row, out_logits)?;
        let vocab = self.config.vocab_size as usize;
        let next_tok = sample_logits(
            &out_logits[..vocab],
            None,
            None,
            &[token],
            &SamplingParams::default(),
            &mut SplitMix64(1),
        )
        .unwrap_or(0);
        Ok(next_tok)
    }

    pub fn decode_step_greedy(&mut self, slot: usize, token: u32) -> Result<u32, RuntimeError> {
        self.ctx.make_current()?;
        let start_pos = self.kv_mgr.slot_seq_len(slot)?;
        if self.opts.use_graphs && self.can_use_full_argmax_kernel(1) {
            return self.run_greedy_decode_graph_step(slot, token, start_pos);
        }
        let last_row = self.run_hidden_forward_chunk(slot, &[token], start_pos)?;
        self.greedy_argmax_row(last_row)
    }

    pub fn decode_batch_greedy(&mut self, batch: &[(usize, u32)]) -> Result<Vec<u32>, RuntimeError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        self.ctx.make_current()?;
        if batch.len() == 1 {
            let (slot, tok) = batch[0];
            return Ok(vec![self.decode_step_greedy(slot, tok)?]);
        }

        let max_chunk = self.scratch.max_t_chunk.min(32);
        let mut results = Vec::with_capacity(batch.len());
        let mut toks_host = Vec::with_capacity(max_chunk);
        let mut slots_host = Vec::with_capacity(max_chunk);
        let mut pos_host = Vec::with_capacity(max_chunk);
        let mut seq_lens_host = Vec::with_capacity(max_chunk);

        for chunk in batch.chunks(max_chunk) {
            let b = chunk.len();
            toks_host.clear();
            slots_host.clear();
            pos_host.clear();
            seq_lens_host.clear();

            for &(slot, tok) in chunk {
                let pos = self.kv_mgr.slot_seq_len(slot)?;
                let end_len = pos + 1;
                let grew = self.kv_mgr.advance_seq_len(slot, end_len)?;
                if grew || pos == 0 {
                    let pages = self.kv_mgr.slot_pages(slot)?;
                    self.kv_pool
                        .sync_slot_page_table(slot, pages, &self.stream)?;
                }
                toks_host.push(tok);
                slots_host.push(slot as u32);
                pos_host.push(pos as u32);
                seq_lens_host.push(end_len as u32);
            }

            if self.opts.use_graphs && b >= 2 && self.can_use_full_argmax_kernel(b) {
                self.scratch
                    .write_batch_ctrl_pinned(&toks_host, &slots_host, &pos_host, &seq_lens_host);
                let pdl = should_enable_pdl(
                    self.opts.use_pdl,
                    self.ctx.info.cc_major,
                    self.sm_count,
                    b,
                    self.config.hidden_size.div_ceil(8).saturating_mul(b as u32),
                );
                if let std::collections::hash_map::Entry::Vacant(e) =
                    self.batch_greedy_graphs.entry(b)
                {
                    self.stream.begin_capture()?;
                    // SAFETY: batch_ctrl_pinned holds 4 contiguous 128-byte lanes for [toks, slots, pos, seq_lens].
                    unsafe {
                        let base = self.scratch.batch_ctrl_pinned.as_ptr();
                        self.stream
                            .htod_ptr_async(self.scratch.tok_dev.dev_ptr(), base, b * 4)?;
                        self.stream.htod_ptr_async(
                            self.scratch.batch_slots_dev.dev_ptr(),
                            base.add(128),
                            b * 4,
                        )?;
                        self.stream.htod_ptr_async(
                            self.scratch.batch_pos_dev.dev_ptr(),
                            base.add(256),
                            b * 4,
                        )?;
                        self.stream.htod_ptr_async(
                            self.scratch.batch_seq_lens_dev.dev_ptr(),
                            base.add(384),
                            b * 4,
                        )?;
                    }
                    Self::record_forward_chunk(
                        &self.ctx,
                        &self.stream,
                        &self.kernels,
                        &self.weights,
                        &self.kv_pool,
                        &self.scratch,
                        &self.config,
                        &self.opts,
                        0,
                        b,
                        self.scratch.tok_dev.dev_ptr(),
                        0,
                        0,
                        0,
                        0,
                        false,
                        Some((
                            self.scratch.batch_slots_dev.dev_ptr(),
                            self.scratch.batch_pos_dev.dev_ptr(),
                            self.scratch.batch_seq_lens_dev.dev_ptr(),
                            self.kv_pool.max_pages_per_slot as u32,
                        )),
                    )?;
                    Self::record_full_argmax_rows(
                        &self.stream,
                        &self.kernels,
                        &self.weights,
                        &self.scratch,
                        &self.config,
                        self.sm_count,
                        pdl,
                        0,
                        b,
                    )?;
                    // SAFETY: batch_argmax_pinned holds 32 u32 token IDs (>= b * 4 bytes).
                    unsafe {
                        self.stream.dtoh_ptr_async(
                            self.scratch
                                .batch_argmax_pinned
                                .as_mut_slice()
                                .as_mut_ptr()
                                .cast(),
                            self.scratch.lm_argmax_out.dev_ptr(),
                            b * 4,
                        )?;
                    }
                    let exec = self.stream.end_capture_instantiate()?;
                    e.insert(exec);
                }
                self.batch_greedy_graphs[&b].launch(&self.stream)?;
                self.stream.sync()?;
                let raw = self.scratch.batch_argmax_pinned.as_slice();
                for i in 0..b {
                    let off = i * 4;
                    results.push(u32::from_le_bytes([
                        raw[off],
                        raw[off + 1],
                        raw[off + 2],
                        raw[off + 3],
                    ]));
                }
            } else {
                self.scratch.tok_dev.htod_async(&toks_host, &self.stream)?;
                self.scratch
                    .batch_slots_dev
                    .htod_async(&slots_host, &self.stream)?;
                self.scratch
                    .batch_pos_dev
                    .htod_async(&pos_host, &self.stream)?;
                self.scratch
                    .batch_seq_lens_dev
                    .htod_async(&seq_lens_host, &self.stream)?;

                Self::record_forward_chunk(
                    &self.ctx,
                    &self.stream,
                    &self.kernels,
                    &self.weights,
                    &self.kv_pool,
                    &self.scratch,
                    &self.config,
                    &self.opts,
                    0,
                    b,
                    self.scratch.tok_dev.dev_ptr(),
                    0,
                    0,
                    0,
                    0,
                    false,
                    Some((
                        self.scratch.batch_slots_dev.dev_ptr(),
                        self.scratch.batch_pos_dev.dev_ptr(),
                        self.scratch.batch_seq_lens_dev.dev_ptr(),
                        self.kv_pool.max_pages_per_slot as u32,
                    )),
                )?;

                let mut out_chunk = vec![0u32; b];
                self.greedy_argmax_rows_into(0, &mut out_chunk)?;
                results.extend_from_slice(&out_chunk);
            }
        }

        Ok(results)
    }

    pub fn decode_batch_topk(
        &mut self,
        batch: &[(usize, u32)],
        k_top: usize,
    ) -> Result<Vec<TopKRow>, RuntimeError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        self.ctx.make_current()?;
        let k_clamped = k_top.clamp(1, UNIFIED_MAX_GPU_TOPK);
        if batch.len() == 1 {
            let (slot, tok) = batch[0];
            let start_pos = self.kv_mgr.slot_seq_len(slot)?;
            let pair = if self.opts.use_graphs {
                self.run_topk_decode_graph_step(slot, tok, start_pos, k_clamped)?
            } else {
                let last_row = self.run_hidden_forward_chunk(slot, &[tok], start_pos)?;
                self.launch_lm_head_topk_row(last_row, k_clamped, true)?
            };
            return Ok(vec![pair]);
        }

        let max_chunk = self.scratch.max_t_chunk.min(32);
        let mut results = Vec::with_capacity(batch.len());
        let mut toks_host = Vec::with_capacity(max_chunk);
        let mut slots_host = Vec::with_capacity(max_chunk);
        let mut pos_host = Vec::with_capacity(max_chunk);
        let mut seq_lens_host = Vec::with_capacity(max_chunk);
        let pdl = should_enable_pdl(
            self.opts.use_pdl,
            self.ctx.info.cc_major,
            self.sm_count,
            max_chunk,
            self.config.hidden_size.div_ceil(8).saturating_mul(max_chunk as u32),
        );

        for chunk in batch.chunks(max_chunk) {
            let b = chunk.len();
            toks_host.clear();
            slots_host.clear();
            pos_host.clear();
            seq_lens_host.clear();

            for &(slot, tok) in chunk {
                let pos = self.kv_mgr.slot_seq_len(slot)?;
                let end_len = pos + 1;
                let grew = self.kv_mgr.advance_seq_len(slot, end_len)?;
                if grew || pos == 0 {
                    let pages = self.kv_mgr.slot_pages(slot)?;
                    self.kv_pool
                        .sync_slot_page_table(slot, pages, &self.stream)?;
                }
                toks_host.push(tok);
                slots_host.push(slot as u32);
                pos_host.push(pos as u32);
                seq_lens_host.push(end_len as u32);
            }

            let total_elems = b * k_clamped;
            if self.opts.use_graphs && b >= 2 {
                self.scratch
                    .write_batch_ctrl_pinned(&toks_host, &slots_host, &pos_host, &seq_lens_host);
                if let std::collections::hash_map::Entry::Vacant(e) =
                    self.batch_topk_graphs.entry((b, k_clamped))
                {
                    self.stream.begin_capture()?;
                    // SAFETY: batch_ctrl_pinned holds 4 contiguous 128-byte lanes for [toks, slots, pos, seq_lens].
                    unsafe {
                        let base = self.scratch.batch_ctrl_pinned.as_ptr();
                        self.stream
                            .htod_ptr_async(self.scratch.tok_dev.dev_ptr(), base, b * 4)?;
                        self.stream.htod_ptr_async(
                            self.scratch.batch_slots_dev.dev_ptr(),
                            base.add(128),
                            b * 4,
                        )?;
                        self.stream.htod_ptr_async(
                            self.scratch.batch_pos_dev.dev_ptr(),
                            base.add(256),
                            b * 4,
                        )?;
                        self.stream.htod_ptr_async(
                            self.scratch.batch_seq_lens_dev.dev_ptr(),
                            base.add(384),
                            b * 4,
                        )?;
                    }
                    Self::record_forward_chunk(
                        &self.ctx,
                        &self.stream,
                        &self.kernels,
                        &self.weights,
                        &self.kv_pool,
                        &self.scratch,
                        &self.config,
                        &self.opts,
                        0,
                        b,
                        self.scratch.tok_dev.dev_ptr(),
                        0,
                        0,
                        0,
                        0,
                        false,
                        Some((
                            self.scratch.batch_slots_dev.dev_ptr(),
                            self.scratch.batch_pos_dev.dev_ptr(),
                            self.scratch.batch_seq_lens_dev.dev_ptr(),
                            self.kv_pool.max_pages_per_slot as u32,
                        )),
                    )?;
                    Self::record_lm_head_topk_rows(
                        &self.stream,
                        &self.kernels,
                        &self.weights,
                        &self.scratch,
                        &self.config,
                        pdl,
                        0,
                        b,
                        k_clamped,
                        true,
                    )?;
                    // SAFETY: topk_scores_pinned and topk_ids_pinned hold 32 * 128 * 4 bytes (>= total_elems * 4).
                    unsafe {
                        self.stream.dtoh_ptr_async(
                            self.scratch
                                .topk_scores_pinned
                                .as_mut_slice()
                                .as_mut_ptr()
                                .cast(),
                            self.scratch.lm_topk_out_scores.dev_ptr(),
                            total_elems * 4,
                        )?;
                        self.stream.dtoh_ptr_async(
                            self.scratch
                                .topk_ids_pinned
                                .as_mut_slice()
                                .as_mut_ptr()
                                .cast(),
                            self.scratch.lm_topk_out_ids.dev_ptr(),
                            total_elems * 4,
                        )?;
                    }
                    let exec = self.stream.end_capture_instantiate()?;
                    e.insert(exec);
                }
                self.batch_topk_graphs[&(b, k_clamped)].launch(&self.stream)?;
                self.stream.sync()?;
                let sc_raw = self.scratch.topk_scores_pinned.as_slice();
                let id_raw = self.scratch.topk_ids_pinned.as_slice();
                for row in 0..b {
                    let mut scores = Vec::with_capacity(k_clamped);
                    let mut ids = Vec::with_capacity(k_clamped);
                    for j in 0..k_clamped {
                        let off = (row * k_clamped + j) * 4;
                        scores.push(f32::from_le_bytes([
                            sc_raw[off],
                            sc_raw[off + 1],
                            sc_raw[off + 2],
                            sc_raw[off + 3],
                        ]));
                        ids.push(u32::from_le_bytes([
                            id_raw[off],
                            id_raw[off + 1],
                            id_raw[off + 2],
                            id_raw[off + 3],
                        ]));
                    }
                    results.push((scores, ids));
                }
            } else {
                self.scratch.tok_dev.htod_async(&toks_host, &self.stream)?;
                self.scratch
                    .batch_slots_dev
                    .htod_async(&slots_host, &self.stream)?;
                self.scratch
                    .batch_pos_dev
                    .htod_async(&pos_host, &self.stream)?;
                self.scratch
                    .batch_seq_lens_dev
                    .htod_async(&seq_lens_host, &self.stream)?;
                Self::record_forward_chunk(
                    &self.ctx,
                    &self.stream,
                    &self.kernels,
                    &self.weights,
                    &self.kv_pool,
                    &self.scratch,
                    &self.config,
                    &self.opts,
                    0,
                    b,
                    self.scratch.tok_dev.dev_ptr(),
                    0,
                    0,
                    0,
                    0,
                    false,
                    Some((
                        self.scratch.batch_slots_dev.dev_ptr(),
                        self.scratch.batch_pos_dev.dev_ptr(),
                        self.scratch.batch_seq_lens_dev.dev_ptr(),
                        self.kv_pool.max_pages_per_slot as u32,
                    )),
                )?;
                Self::record_lm_head_topk_rows(
                    &self.stream,
                    &self.kernels,
                    &self.weights,
                    &self.scratch,
                    &self.config,
                    pdl,
                    0,
                    b,
                    k_clamped,
                    true,
                )?;
                let mut scores_flat = vec![0.0f32; total_elems];
                let mut ids_flat = vec![u32::MAX; total_elems];
                self.scratch
                    .lm_topk_out_scores
                    .dtoh_async(&mut scores_flat, &self.stream)?;
                self.scratch
                    .lm_topk_out_ids
                    .dtoh_async(&mut ids_flat, &self.stream)?;
                self.stream.sync()?;
                for row in 0..b {
                    let s0 = row * k_clamped;
                    results.push((
                        scores_flat[s0..s0 + k_clamped].to_vec(),
                        ids_flat[s0..s0 + k_clamped].to_vec(),
                    ));
                }
            }
        }

        Ok(results)
    }

    pub fn prefill_topk(
        &mut self,
        slot: usize,
        tokens: &[u32],
        k_top: usize,
    ) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        if tokens.is_empty() {
            return Err(RuntimeError::InvalidArgument(
                "prefill_topk requires non-empty tokens".into(),
            ));
        }
        self.ctx.make_current()?;
        let last_row = self.run_prefill_sequence(slot, tokens)?;
        self.launch_lm_head_topk_row(last_row, k_top, true)
    }

    pub fn prefill_greedy(&mut self, slot: usize, tokens: &[u32]) -> Result<u32, RuntimeError> {
        if tokens.is_empty() {
            return Err(RuntimeError::InvalidArgument(
                "prefill_greedy requires non-empty tokens".into(),
            ));
        }
        self.ctx.make_current()?;
        let last_row = self.run_prefill_sequence(slot, tokens)?;
        self.greedy_argmax_row(last_row)
    }

    pub fn hidden_states(&mut self, tokens: &[u32]) -> Result<Vec<f32>, RuntimeError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        self.ctx.make_current()?;
        self.kv_mgr.reset_slot(0)?;
        let hidden = self.config.hidden_size as usize;
        let chunk_cap = self.scratch.max_t_chunk;
        let mut out = Vec::with_capacity(tokens.len() * hidden);
        let mut bf16_buf = vec![0u16; tokens.len().min(chunk_cap) * hidden];
        let mut cursor = 0usize;
        for chunk in tokens.chunks(chunk_cap) {
            let _last_row = self.run_hidden_forward_chunk(0, chunk, cursor)?;
            let elem_count = chunk.len() * hidden;
            self.scratch
                .x_norm
                .dtoh_async(&mut bf16_buf[..elem_count], &self.stream)?;
            self.stream.sync()?;
            out.extend(
                bf16_buf[..elem_count]
                    .iter()
                    .copied()
                    .map(|b| half::bf16::from_bits(b).to_f32()),
            );
            cursor += chunk.len();
        }
        self.kv_mgr.reset_slot(0)?;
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
        let (tokens, stats, _) = self.generate_stream_with_guard(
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
        Ok((tokens, stats))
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
        self.ctx.make_current()?;

        let t0 = Instant::now();
        let vocab = self.config.vocab_size as usize;
        let track_history = sampling.has_token_penalties() || sampling.has_dry() || guard.is_some();
        let mut history = if track_history {
            let mut v = Vec::with_capacity(prompt_ids.len() + max_new_tokens);
            v.extend_from_slice(prompt_ids);
            v
        } else {
            Vec::new()
        };
        let mut bitmask = automaton.as_ref().map(|_| TokenBitmask::new(vocab));
        let mut logits_buf: Vec<f32> = Vec::new();
        let mut rng = SplitMix64(sampling.seed);

        let pick_token = |engine: &Self,
                          row_idx: usize,
                          hist: &[u32],
                          aut: &mut Option<&mut JsonSchemaAutomaton>,
                          bm: &mut Option<TokenBitmask>,
                          logits: &mut Vec<f32>,
                          guard_action: Option<GuardAction>,
                          schema_active: bool,
                          rng: &mut SplitMix64|
         -> Result<Option<(u32, bool)>, RuntimeError> {
            let mut active_bias = None;
            if let Some(action) = guard_action {
                match action {
                    GuardAction::StopRepetition => return Ok(None),
                    GuardAction::ForceToken(forced_tok) => {
                        if schema_active && let Some(aut_ref) = aut.as_deref_mut() {
                            if aut_ref
                                .try_accept_token(forced_tok)
                                .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
                            {
                                return Ok(Some((forced_tok, false)));
                            }
                        } else {
                            return Ok(Some((forced_tok, false)));
                        }
                    }
                    GuardAction::BiasToken { token, bias } => {
                        active_bias = Some((token, bias));
                    }
                    GuardAction::Continue => {}
                }
            }

            if schema_active && let Some(aut_ref) = aut.as_deref_mut() {
                let bm_ref = bm.as_mut().expect("bitmask allocated with automaton");
                match aut_ref
                    .compute_mask_into(bm_ref)
                    .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
                {
                    MaskResult::Terminated => return Ok(None),
                    MaskResult::ForcedTokens(ff) => {
                        if let Some(&forced_tok) = ff.first() {
                            let _ = aut_ref.try_accept_token(forced_tok); // ignore: best-effort advance
                            return Ok(Some((forced_tok, true)));
                        }
                        return Ok(None);
                    }
                    MaskResult::AllAllowed => {
                        if logits.len() != vocab {
                            logits.resize(vocab, 0.0);
                        }
                        engine.read_logits_row(row_idx, logits)?;
                        let tok = sample_logits_with_bias(
                            logits,
                            None,
                            None,
                            hist,
                            sampling,
                            active_bias,
                            rng,
                        )
                        .unwrap_or(0);
                        let _ = aut_ref.try_accept_token(tok); // ignore: best-effort advance
                        return Ok(Some((tok, false)));
                    }
                    MaskResult::Bitmask(_) => {
                        if logits.len() != vocab {
                            logits.resize(vocab, 0.0);
                        }
                        engine.read_logits_row(row_idx, logits)?;
                        let tok = sample_logits_with_bias(
                            logits,
                            Some(bm_ref),
                            None,
                            hist,
                            sampling,
                            active_bias,
                            rng,
                        )
                        .unwrap_or(0);
                        let _ = aut_ref.try_accept_token(tok); // ignore: best-effort advance
                        return Ok(Some((tok, false)));
                    }
                }
            }

            let need_full = sampling.needs_full_logits(hist, active_bias);
            let is_greedy = !sampling.temperature.is_finite()
                || sampling.temperature <= 0.0
                || sampling.top_k == 1;
            if !need_full && is_greedy {
                return Ok(Some((engine.greedy_argmax_row(row_idx)?, false)));
            }
            if !need_full
                && sampling.top_k > 1
                && sampling.top_k <= UNIFIED_MAX_GPU_TOPK
            {
                let (scores, ids) = engine.launch_lm_head_topk_row(row_idx, sampling.top_k, true)?;
                return Ok(Some((sample_topk_candidates(&scores, &ids, sampling, rng), false)));
            }

            if logits.len() != vocab {
                logits.resize(vocab, 0.0);
            }
            engine.read_logits_row(row_idx, logits)?;
            let tok = sample_logits_with_bias(
                logits,
                None,
                None,
                hist,
                sampling,
                active_bias,
                rng,
            )
            .unwrap_or(0);
            Ok(Some((tok, false)))
        };

        let last_row = self.run_prefill_sequence(slot, prompt_ids)?;
        let mut ttft_ms: Option<f64> = None;
        let mut decode_start: Option<Instant> = None;

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut repetition_stopped = false;
        let mut utf8_tail = [0u8; 8];
        let mut utf8_len = 0usize;
        let mut piece_scratch = [0u8; 64];
        let mut suffix_drafter = SuffixDrafter::new(prompt_ids, 6);
        let mut adaptive_policy = AdaptiveDraftPolicy::default();
        let suffix_spec_eligible = !self
            .config
            .layer_kinds
            .iter()
            .any(|k| matches!(k, LayerKind::GatedDeltaNet { .. }));

        if max_new_tokens > 0 && !cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            let mut row_idx = last_row;
            while generated.len() < max_new_tokens {
                let step = generated.len();
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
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

                let active_bias = match guard_action {
                    Some(GuardAction::BiasToken { token, bias }) => Some((token, bias)),
                    _ => None,
                };
                let need_full = sampling.needs_full_logits(&history, active_bias);
                let is_greedy = !sampling.temperature.is_finite()
                    || sampling.temperature <= 0.0
                    || sampling.top_k == 1;

                // Model-free lossless SuffixDecoding fast path: verifies K+1 tokens in 1 forward pass.
                if step > 0
                    && suffix_spec_eligible
                    && is_greedy
                    && !need_full
                    && !schema_active
                    && matches!(guard_action, None | Some(GuardAction::Continue))
                    && self.can_use_full_argmax_kernel(1)
                {
                    let remaining = max_new_tokens - generated.len();
                    let draft_cap = remaining.saturating_sub(1).min(6);
                    let mut draft = if draft_cap >= 2 {
                        suffix_drafter.propose(draft_cap)
                    } else {
                        Vec::new()
                    };
                    if draft.len() < 2 && self.mtp_head.is_some() && remaining >= 3 {
                        let prev_tok =
                            *generated.last().expect("step > 0 implies generated non-empty");
                        draft = self.draft_mtp_tokens(prev_tok, remaining.saturating_sub(1).min(3))?;
                    }
                    let mut draft_confs = vec![0.82f32; draft.len()];
                    if draft.len() >= 2 {
                        let chosen_w = adaptive_policy.select_draft_width(&draft_confs, draft.len());
                        if chosen_w < 2 {
                            draft.clear();
                            draft_confs.clear();
                        } else if chosen_w < draft.len() {
                            draft.truncate(chosen_w);
                            draft_confs.truncate(chosen_w);
                        }
                    }
                    if draft.len() >= 2 {
                        let round_t0 = Instant::now();
                        let prev_tok =
                            *generated.last().expect("step > 0 implies generated non-empty");
                        let pos_before = self.kv_mgr.slot_seq_len(slot)?;
                        let mut verify_batch = Vec::with_capacity(draft.len() + 1);
                        verify_batch.push(prev_tok);
                        verify_batch.extend_from_slice(&draft);
                        let targets = self.verify_tokens_greedy(slot, &verify_batch)?;
                        let round_ms = round_t0.elapsed().as_secs_f64() * 1000.0;
                        let mut accepted = 0usize;
                        let mut stopped = false;
                        for (i, &d_tok) in draft.iter().enumerate() {
                            let t_tok = targets[i];
                            let matched = t_tok == d_tok;
                            let is_eos_stop = stop_on_eos
                                && (self.config.eos_token_ids.contains(&t_tok)
                                    || tokenizer.is_some_and(|t| t.eos_id() == Some(t_tok)));
                            generated.push(t_tok);
                            suffix_drafter.push(t_tok);
                            if track_history {
                                history.push(t_tok);
                            }
                            let cont = on_token(t_tok);
                            if matched {
                                accepted += 1;
                            }
                            let mut guard_stop = false;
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
                                    GuardAction::ForceToken(_) | GuardAction::BiasToken { .. } => {
                                        break;
                                    }
                                }
                            }
                            if !cont || is_eos_stop || guard_stop || generated.len() >= max_new_tokens {
                                stopped = true;
                                break;
                            }
                            if !matched {
                                break;
                            }
                        }
                        if !stopped
                            && accepted == draft.len()
                            && generated.len() < max_new_tokens
                            && matches!(
                                guard.as_deref().map(LoopGuard::next_action),
                                None | Some(GuardAction::Continue)
                            )
                        {
                            let bonus = targets[draft.len()];
                            let is_eos_stop = stop_on_eos
                                && (self.config.eos_token_ids.contains(&bonus)
                                    || tokenizer.is_some_and(|t| t.eos_id() == Some(bonus)));
                            generated.push(bonus);
                            suffix_drafter.push(bonus);
                            if track_history {
                                history.push(bonus);
                            }
                            let cont = on_token(bonus);
                            if let Some(g) = guard.as_deref_mut() {
                                let piece = decode_guard_piece(
                                    bonus,
                                    tokenizer,
                                    &mut utf8_tail,
                                    &mut utf8_len,
                                    &mut piece_scratch,
                                );
                                if g.observe_token(bonus, piece, false)
                                    == GuardAction::StopRepetition
                                {
                                    repetition_stopped = true;
                                    stopped = true;
                                }
                            }
                            if !cont || is_eos_stop {
                                stopped = true;
                            }
                        }
                        self.rewind_slot(slot, pos_before + 1 + accepted)?;
                        suffix_drafter.record_outcome(draft.len(), accepted);
                        adaptive_policy.observe_round(&draft_confs, accepted, round_ms);
                        if stopped {
                            break;
                        }
                        continue;
                    }
                }
                let plain_step_t0 = Instant::now();
                let base_graph_ok = step > 0
                    && !schema_active
                    && matches!(
                        guard_action,
                        None | Some(GuardAction::Continue | GuardAction::BiasToken { .. })
                    )
                    && self.opts.use_graphs
                    && self.quest_page_budget.is_none();
                let can_fused_greedy_graph =
                    base_graph_ok && is_greedy && self.can_use_full_argmax_kernel(1);
                let can_fused_topk_graph = base_graph_ok
                    && !is_greedy
                    && sampling.top_k > 1
                    && sampling.top_k <= UNIFIED_MAX_GPU_TOPK;

                let picked = if can_fused_greedy_graph {
                    let prev_tok = *generated.last().expect("step > 0 implies generated non-empty");
                    let start_pos = self.kv_mgr.slot_seq_len(slot)?;
                    let tok = self.run_greedy_decode_graph_step(slot, prev_tok, start_pos)?;
                    if !need_full || sampling.greedy_argmax_unaffected(tok, &history, active_bias) {
                        Some((tok, false))
                    } else {
                        if logits_buf.len() != vocab {
                            logits_buf.resize(vocab, 0.0);
                        }
                        self.read_logits_row(0, &mut logits_buf)?;
                        let fallback_tok = sample_logits_with_bias(
                            &logits_buf,
                            None,
                            None,
                            &history,
                            sampling,
                            active_bias,
                            &mut rng,
                        )
                        .unwrap_or(tok);
                        Some((fallback_tok, false))
                    }
                } else if can_fused_topk_graph {
                    let prev_tok = *generated.last().expect("step > 0 implies generated non-empty");
                    let start_pos = self.kv_mgr.slot_seq_len(slot)?;
                    let (scores, ids) =
                        self.run_topk_decode_graph_step(slot, prev_tok, start_pos, sampling.top_k)?;
                    if !need_full {
                        Some((sample_topk_candidates(&scores, &ids, sampling, &mut rng), false))
                    } else {
                        match sample_topk_candidates_with_adjustments(
                            &scores,
                            &ids,
                            vocab,
                            &history,
                            sampling,
                            active_bias,
                            &mut rng,
                        ) {
                            TopKAdjustedOutcome::Picked(tok) => Some((tok, false)),
                            TopKAdjustedOutcome::NeedFullLogits => {
                                if logits_buf.len() != vocab {
                                    logits_buf.resize(vocab, 0.0);
                                }
                                self.read_logits_row(0, &mut logits_buf)?;
                                let fallback_tok = sample_logits_with_bias(
                                    &logits_buf,
                                    None,
                                    None,
                                    &history,
                                    sampling,
                                    active_bias,
                                    &mut rng,
                                )
                                .unwrap_or(0);
                                Some((fallback_tok, false))
                            }
                        }
                    }
                } else {
                    if step > 0 {
                        let prev_tok =
                            *generated.last().expect("step > 0 implies generated non-empty");
                        let start_pos = self.kv_mgr.slot_seq_len(slot)?;
                        row_idx = self.run_hidden_forward_chunk(slot, &[prev_tok], start_pos)?;
                    }
                    pick_token(
                        self,
                        row_idx,
                        &history,
                        &mut automaton,
                        &mut bitmask,
                        &mut logits_buf,
                        guard_action,
                        schema_active,
                        &mut rng,
                    )?
                };
                if step == 0 {
                    ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                    decode_start = Some(Instant::now());
                } else {
                    adaptive_policy.observe_plain_step(plain_step_t0.elapsed().as_secs_f64() * 1000.0);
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

        let ttft_ms = if let Some(ms) = ttft_ms {
            ms
        } else {
            self.stream.sync()?;
            t0.elapsed().as_secs_f64() * 1000.0
        };
        let decode_ms = decode_start
            .map(|start| start.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let gen_decode_cnt = generated.len().saturating_sub(1);
        let decode_tps = if gen_decode_cnt > 0 && decode_ms > 0.0 {
            (gen_decode_cnt as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let active_bytes = self.weights.total_vram_bytes as u64;
        let effective_bw = if decode_tps > 0.0 {
            (active_bytes as f64) * decode_tps / 1e9
        } else {
            0.0
        };
        let vram_used =
            self.weights.total_vram_bytes + self.kv_pool.total_vram_bytes + self.scratch.total_vram_bytes;
        let (_free_b, vram_total) = self.ctx.mem_free_total().unwrap_or((0, vram_used));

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
            sm_count: self.ctx.info.sm_count,
            measured_d2d_gb_s: self.measured_d2d_gb_s,
            theoretical_bw_gb_s: self.ctx.info.theoretical_bw_gb_s(),
            mean_accept_len: 1.0,
            decode_rounds: generated.len(),
            true_round_ms: if !generated.is_empty() {
                decode_ms / (generated.len() as f64)
            } else {
                0.0
            },
            profile: None::<Qwen4Profile>,
        };

        Ok((generated, stats, repetition_stopped))
    }
}

pub(crate) fn decode_guard_piece<'a>(
    tok: u32,
    tokenizer: Option<&'a Tokenizer>,
    tail: &mut [u8; 8],
    tail_len: &mut usize,
    scratch: &'a mut [u8; 64],
) -> &'a str {
    let Some(bytes) = tokenizer.and_then(|t| t.token_bytes(tok)) else {
        return "";
    };
    if *tail_len == 0
        && let Ok(s) = std::str::from_utf8(bytes)
    {
        return s;
    }
    let mut out_len = 0usize;
    let mut idx = 0usize;
    while idx < bytes.len() && out_len < scratch.len() {
        if *tail_len == 0 {
            match std::str::from_utf8(&bytes[idx..]) {
                Ok(rest) => {
                    let mut take = rest.len().min(scratch.len() - out_len);
                    while take > 0 && !rest.is_char_boundary(take) {
                        take -= 1;
                    }
                    scratch[out_len..out_len + take].copy_from_slice(&rest.as_bytes()[..take]);
                    out_len += take;
                    break;
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    if valid > 0 {
                        let take = valid.min(scratch.len() - out_len);
                        scratch[out_len..out_len + take].copy_from_slice(&bytes[idx..idx + take]);
                        out_len += take;
                        idx += valid;
                    }
                    if err.error_len().is_none() {
                        let rem = bytes.len() - idx;
                        if rem <= tail.len() {
                            tail[..rem].copy_from_slice(&bytes[idx..]);
                            *tail_len = rem;
                        }
                        break;
                    }
                    idx += err.error_len().unwrap_or(1);
                }
            }
        } else {
            let take = (tail.len() - *tail_len).min(bytes.len() - idx);
            if take == 0 {
                *tail_len = 0;
                continue;
            }
            tail[*tail_len..*tail_len + take].copy_from_slice(&bytes[idx..idx + take]);
            *tail_len += take;
            idx += take;
            match std::str::from_utf8(&tail[..*tail_len]) {
                Ok(s) => {
                    let cp = s.len().min(scratch.len() - out_len);
                    scratch[out_len..out_len + cp].copy_from_slice(&s.as_bytes()[..cp]);
                    out_len += cp;
                    *tail_len = 0;
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    if valid > 0 {
                        let cp = valid.min(scratch.len() - out_len);
                        scratch[out_len..out_len + cp].copy_from_slice(&tail[..cp]);
                        out_len += cp;
                        tail.copy_within(valid..*tail_len, 0);
                        *tail_len -= valid;
                    } else if let Some(bad) = err.error_len() {
                        tail.copy_within(bad..*tail_len, 0);
                        *tail_len -= bad;
                    }
                }
            }
        }
    }
    std::str::from_utf8(&scratch[..out_len]).unwrap_or("")
}

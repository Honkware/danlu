use crate::engine::RuntimeError;
use crate::metal::MetalKernels;
use crate::metal::forward::{
    METAL_TOPK_PARTS_CAP, MetalPagedKvPool, MetalScratch, encode_gated_pair_prehad, encode_linear,
    encode_lm_head_logits, encode_lm_head_topk_into_offset, encode_lm_head_topk_with_rot_into_offset,
    lm_head_linear_supports_fused_topk, push_metal_ffn_bufs,
    push_metal_linear_bufs, tg_1d,
};
use crate::metal::weights::{
    MetalFfnWeights, MetalGatedPair, MetalLinear, MetalUnifiedWeights,
    materialize_matrix_bf16_if_exl3, upload_metal_gated_pair, upload_metal_gated_pair_with_gguf,
    upload_metal_linear, upload_metal_linear_with_gguf,
};
use crate::qwen4::DenseQuantMode;
use crate::unified::kv_cache::UNIFIED_KV_PAGE_TOKENS;
use crate::unified::mtp::SpecHeadKind;
use crate::unified::weights::{
    DecodedMatrix, load_f32_candidates, load_matrix_candidates, nvfp4_lm_head_mode,
    try_load_f32_candidates, try_load_matrix_candidates,
};
use athanor_ir::model::{ActivationKind, GgufMetaValue, LayerKind, ModelConfig};
use athanor_quant::msl::{
    MslAttnParams, MslEmbedParams, MslNormParams, MslQkNormRopeParams, MslQkNormRopeTqParams,
    MslSdpa2PassParams, MslSoftcapParams, MslTqAttnParams,
};
use athanor_quant::{
    GgufArchive, MetalBuffer, MetalComputeEncoder, MetalContext, MtlSize, TensorSource,
};
use half::bf16;
use std::path::Path;

const MAX_FUSED_MTP_STEPS: usize = 7;
const MTP_STRIDE_BYTES: usize = 256;
const MTP_TOPK_SAMPLE: usize = 4;

/// Built-in Multi-Token Prediction (MTP) / EAGLE-3 single-layer speculative draft head
/// or Gemma-4 companion `gemma4-assistant` (`MTP/*.gguf`) multi-block target-KV-sharing
/// drafter for `UnifiedMetalEngine`.
pub struct MetalMtpEagleHead {
    pub kind: SpecHeadKind,
    backend: MtpHeadBackend,
    pub total_vram_bytes: usize,
}

enum MtpHeadBackend {
    Eagle(Box<EagleMtpState>),
    Gemma4Assistant(Box<Gemma4AssistantState>),
}

struct EagleMtpState {
    enorm: Option<MetalBuffer>,
    hnorm: Option<MetalBuffer>,
    eh_proj: MetalLinear,
    attn_norm: MetalBuffer,
    q_proj: MetalLinear,
    q_gate_proj: Option<MetalLinear>,
    k_proj: MetalLinear,
    v_proj: MetalLinear,
    o_proj: MetalLinear,
    q_bias: Option<MetalBuffer>,
    k_bias: Option<MetalBuffer>,
    v_bias: Option<MetalBuffer>,
    q_norm: Option<MetalBuffer>,
    k_norm: Option<MetalBuffer>,
    inv_freq_dev: MetalBuffer,
    ffn_norm: MetalBuffer,
    ffn: MetalFfnWeights,
    final_norm: MetalBuffer,
    d2t: Option<Vec<i32>>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_neox: bool,
    attn_scale: f32,
    emb_buf: MetalBuffer,
    cat_buf: MetalBuffer,
    h_state: MetalBuffer,
    h_normed: MetalBuffer,
    q_buf: MetalBuffer,
    q_gate_buf: MetalBuffer,
    k_buf: MetalBuffer,
    v_buf: MetalBuffer,
    attn_out: MetalBuffer,
    ffn_h: MetalBuffer,
    kv_page_table: MetalBuffer,
    k_pool: MetalBuffer,
    v_pool: MetalBuffer,
    tok_buf: MetalBuffer,
    draft_scores: MetalBuffer,
}

struct Gemma4AssistantBlock {
    attn_norm: MetalBuffer,
    wq: MetalLinear,
    q_norm: MetalBuffer,
    wo: MetalLinear,
    attn_post_norm: MetalBuffer,
    ffn_norm: MetalBuffer,
    ffn_gate_up: MetalGatedPair,
    ffn_down: MetalLinear,
    ffn_post_norm: MetalBuffer,
    out_scale: f32,
    inv_freq_dev: MetalBuffer,
    head_dim: usize,
    rotary_dim: usize,
    rope_flags: u32,
    is_swa: bool,
    target_kv_layer_idx: usize,
    target_kv_heads: usize,
    swa_window: u32,
}

struct Gemma4AssistantState {
    n_predict_layers: usize,
    assistant_hidden: usize,
    target_hidden: usize,
    num_heads: usize,
    rms_norm_eps: f32,
    pre_proj_emb: MetalLinear,
    pre_proj_h: MetalLinear,
    post_proj: MetalLinear,
    output_lm_head: MetalLinear,
    output_norm: MetalBuffer,
    blocks: Vec<Gemma4AssistantBlock>,
    emb_buf: MetalBuffer,
    h_state: MetalBuffer,
    h_normed: MetalBuffer,
    branch_out: MetalBuffer,
    q_buf: MetalBuffer,
    attn_out: MetalBuffer,
    ffn_h: MetalBuffer,
    h_next_buf: MetalBuffer,
    tok_buf: MetalBuffer,
    draft_scores: MetalBuffer,
}

impl MetalMtpEagleHead {
    /// Attempts to load a built-in MTP or EAGLE-3 speculative head from `source`.
    /// Returns `Ok(None)` cleanly when no MTP/EAGLE-3 tensors are present in the checkpoint.
    pub fn try_load(
        source: &dyn TensorSource,
        cfg: &ModelConfig,
        ctx: &MetalContext,
        kernels: &MetalKernels,
        mode: DenseQuantMode,
    ) -> Result<Option<Self>, RuntimeError> {
        let n_layers = cfg.num_layers as usize;
        let eh_cands = [
            "mtp.fc.weight".to_string(),
            "model.mtp.fc.weight".to_string(),
            "mtp.layers.0.eh_proj.weight".to_string(),
            "model.mtp.layers.0.eh_proj.weight".to_string(),
            format!("blk.{n_layers}.nextn.eh_proj.weight"),
            format!("blk.{n_layers}.nextn.fc.weight"),
            "blk.0.nextn.eh_proj.weight".to_string(),
            "blk.0.nextn.fc.weight".to_string(),
            "nextn.eh_proj.weight".to_string(),
            "nextn.fc.weight".to_string(),
            "fc.weight".to_string(),
        ];
        let Some((eh_meta, eh_mat)) = try_load_matrix_candidates(source, &eh_cands)? else {
            return Ok(None);
        };
        let hidden = cfg.hidden_size as usize;
        if eh_mat.rows() != hidden || eh_mat.cols() != 2 * hidden {
            return Ok(None);
        }

        let is_eagle3 = eh_meta.name == "fc.weight";
        let kind = if is_eagle3 {
            SpecHeadKind::Eagle3
        } else {
            SpecHeadKind::Mtp
        };

        let nextn_pfx = format!("blk.{n_layers}.nextn");
        let prefixes: Vec<&str> = if is_eagle3 {
            vec!["midlayer"]
        } else {
            vec![
                "mtp.layers.0",
                "model.mtp.layers.0",
                "mtp",
                nextn_pfx.as_str(),
                "blk.0.nextn",
                "blk.0",
                "nextn",
            ]
        };

        let find_mat_any = |suffixes: &[&str]| -> Result<Option<DecodedMatrix>, RuntimeError> {
            let mut cands = Vec::with_capacity(prefixes.len() * suffixes.len() + suffixes.len());
            for p in &prefixes {
                for s in suffixes {
                    cands.push(format!("{p}.{s}"));
                }
            }
            for s in suffixes {
                cands.push((*s).to_string());
            }
            Ok(try_load_matrix_candidates(source, &cands)?.map(|(_, m)| m))
        };
        let find_f32 = |suffixes: &[&str]| -> Result<Option<Vec<f32>>, RuntimeError> {
            let mut cands = Vec::with_capacity(prefixes.len() * suffixes.len() + suffixes.len());
            for p in &prefixes {
                for s in suffixes {
                    cands.push(format!("{p}.{s}"));
                }
            }
            for s in suffixes {
                cands.push((*s).to_string());
            }
            try_load_f32_candidates(source, &cands)
        };

        let (Some(q_m), Some(k_m), Some(v_m), Some(o_m)) = (
            find_mat_any(&["self_attn.q_proj.weight", "attn_q.weight"])?,
            find_mat_any(&["self_attn.k_proj.weight", "attn_k.weight"])?,
            find_mat_any(&["self_attn.v_proj.weight", "attn_v.weight"])?,
            find_mat_any(&["self_attn.o_proj.weight", "attn_output.weight"])?,
        ) else {
            return Ok(None);
        };
        let (Some(gate_m), Some(up_m), Some(down_m)) = (
            find_mat_any(&["mlp.gate_proj.weight", "ffn_gate.weight"])?,
            find_mat_any(&["mlp.up_proj.weight", "ffn_up.weight"])?,
            find_mat_any(&["mlp.down_proj.weight", "ffn_down.weight"])?,
        ) else {
            return Ok(None);
        };

        let attn_layer_idx = (0..n_layers)
            .rev()
            .find(|&l| {
                matches!(
                    cfg.layer_kinds
                        .get(l)
                        .copied()
                        .unwrap_or(LayerKind::FullAttention),
                    LayerKind::FullAttention | LayerKind::SlidingWindowAttention { .. }
                )
            })
            .unwrap_or(0);
        let attn_spec = cfg.layer_attn_spec(attn_layer_idx);
        let q_norm_v = find_f32(&["self_attn.q_norm.weight", "attn_q_norm.weight"])?;
        let k_norm_v = find_f32(&["self_attn.k_norm.weight", "attn_k_norm.weight"])?;

        let head_dim = q_norm_v
            .as_ref()
            .map_or(attn_spec.head_dim as usize, Vec::len)
            .max(1);
        let q_dim = o_m.cols();
        if !q_dim.is_multiple_of(head_dim) || !k_m.rows().is_multiple_of(head_dim) {
            return Ok(None);
        }
        let num_heads = (q_dim / head_dim).max(1);
        let num_kv_heads = (k_m.rows() / head_dim).max(1);
        let kv_dim = num_kv_heads * head_dim;
        let prf = attn_spec.partial_rotary_factor.clamp(0.0, 1.0);
        let half = (head_dim / 2).max(1);
        let rotary_pairs = (((head_dim as f32 * prf).round() as usize) / 2).clamp(1, half);
        let rotary_dim = (rotary_pairs * 2).min(head_dim);
        let rope_neox = cfg.rope_neox;
        let attn_scale = cfg.attn_scale(attn_layer_idx);
        let inv_freq = cfg.compute_rope_inv_freq(attn_layer_idx);
        let inv_freq_dev = ctx.upload_pod(&inv_freq)?;

        let (q_mat, q_gate_mat) = if q_m.rows() == q_dim * 2 {
            let q_mat_mat = materialize_matrix_bf16_if_exl3(ctx, kernels, q_m)?;
            let (qh, gh) = q_mat_mat.split_interleaved_head_halves(num_heads, head_dim)?;
            (qh, Some(gh))
        } else {
            (q_m, None)
        };

        let inter_dim = gate_m.rows().max(1);
        let eh_proj = upload_metal_linear(ctx, kernels, eh_mat, mode, true)?;
        let q_proj = upload_metal_linear(ctx, kernels, q_mat, mode, true)?;
        let q_gate_proj = q_gate_mat
            .map(|gm| upload_metal_linear(ctx, kernels, gm, mode, true))
            .transpose()?;
        let k_proj = upload_metal_linear(ctx, kernels, k_m, mode, true)?;
        let v_proj = upload_metal_linear(ctx, kernels, v_m, mode, true)?;
        let o_proj = upload_metal_linear(ctx, kernels, o_m, mode, true)?;
        let gate_up = upload_metal_gated_pair(ctx, kernels, gate_m, up_m, mode)?;
        let down = upload_metal_linear(ctx, kernels, down_m, mode, true)?;
        let ffn = MetalFfnWeights::Dense { gate_up, down };

        let ones = vec![1.0f32; hidden];
        let enorm = match find_f32(&["enorm.weight", "pre_fc_norm_embedding.weight"])? {
            Some(v) if v.len() == hidden => Some(ctx.upload_pod(&v)?),
            _ => None,
        };
        let hnorm = match find_f32(&["hnorm.weight", "pre_fc_norm_hidden.weight"])? {
            Some(v) if v.len() == hidden => Some(ctx.upload_pod(&v)?),
            _ => None,
        };
        let attn_norm_v =
            find_f32(&["input_layernorm.weight", "attn_norm.weight"])?.unwrap_or_else(|| ones.clone());
        let ffn_norm_v = find_f32(&["post_attention_layernorm.weight", "ffn_norm.weight"])?
            .unwrap_or_else(|| ones.clone());
        let final_norm_v = find_f32(&[
            "shared_head.norm.weight",
            "shared_head_norm.weight",
            "norm.weight",
            "output_norm.weight",
        ])?
        .unwrap_or(ones);

        let attn_norm = ctx.upload_pod(&attn_norm_v)?;
        let ffn_norm = ctx.upload_pod(&ffn_norm_v)?;
        let final_norm = ctx.upload_pod(&final_norm_v)?;

        let q_bias = find_f32(&["self_attn.q_proj.bias", "attn_q.bias"])?
            .filter(|v| v.len() == q_dim)
            .map(|v| ctx.upload_pod(&v))
            .transpose()?;
        let k_bias = find_f32(&["self_attn.k_proj.bias", "attn_k.bias"])?
            .filter(|v| v.len() == kv_dim)
            .map(|v| ctx.upload_pod(&v))
            .transpose()?;
        let v_bias = find_f32(&["self_attn.v_proj.bias", "attn_v.bias"])?
            .filter(|v| v.len() == kv_dim)
            .map(|v| ctx.upload_pod(&v))
            .transpose()?;
        let q_norm = q_norm_v
            .filter(|v| v.len() == head_dim)
            .map(|v| ctx.upload_pod(&v))
            .transpose()?;
        let k_norm = k_norm_v
            .filter(|v| v.len() == head_dim)
            .map(|v| ctx.upload_pod(&v))
            .transpose()?;

        let d2t = if is_eagle3 && source.tensor_meta("d2t").is_some() {
            let raw = source.read_tensor_cow("d2t")?;
            let vals: Vec<i32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(i32::from_le_bytes)
                .collect();
            Some(vals)
        } else {
            None
        };

        let emb_buf = ctx.alloc_zeroed(hidden * 2)?;
        let cat_buf = ctx.alloc_zeroed(2 * hidden * 2)?;
        let h_state = ctx.alloc_zeroed(hidden * 2)?;
        let h_normed = ctx.alloc_zeroed(hidden * 2)?;
        let q_buf = ctx.alloc_zeroed(q_dim * 2)?;
        let q_gate_buf = ctx.alloc_zeroed(if q_gate_proj.is_some() { q_dim * 2 } else { 16 })?;
        let k_buf = ctx.alloc_zeroed(kv_dim * 2)?;
        let v_buf = ctx.alloc_zeroed(kv_dim * 2)?;
        let attn_out = ctx.alloc_zeroed(q_dim * 2)?;
        let ffn_h = ctx.alloc_zeroed(inter_dim.max(hidden) * 2)?;
        let kv_page_table = ctx.upload_pod(&[0u32])?;
        let kv_pool_elems = UNIFIED_KV_PAGE_TOKENS * kv_dim;
        let k_pool = ctx.alloc_zeroed(kv_pool_elems * 2)?;
        let v_pool = ctx.alloc_zeroed(kv_pool_elems * 2)?;
        let tok_buf = ctx.alloc_zeroed((MAX_FUSED_MTP_STEPS + 1) * MTP_STRIDE_BYTES)?;
        let draft_scores = ctx.alloc_zeroed((MAX_FUSED_MTP_STEPS + 1) * MTP_STRIDE_BYTES)?;

        let total_vram_bytes = eh_proj.byte_len()
            + q_proj.byte_len()
            + q_gate_proj.as_ref().map_or(0, MetalLinear::byte_len)
            + k_proj.byte_len()
            + v_proj.byte_len()
            + o_proj.byte_len()
            + ffn.byte_len()
            + attn_norm.bytes
            + ffn_norm.bytes
            + final_norm.bytes
            + inv_freq_dev.bytes
            + enorm.as_ref().map_or(0, |b| b.bytes)
            + hnorm.as_ref().map_or(0, |b| b.bytes)
            + q_bias.as_ref().map_or(0, |b| b.bytes)
            + k_bias.as_ref().map_or(0, |b| b.bytes)
            + v_bias.as_ref().map_or(0, |b| b.bytes)
            + q_norm.as_ref().map_or(0, |b| b.bytes)
            + k_norm.as_ref().map_or(0, |b| b.bytes)
            + emb_buf.bytes
            + cat_buf.bytes
            + h_state.bytes
            + h_normed.bytes
            + q_buf.bytes
            + q_gate_buf.bytes
            + k_buf.bytes
            + v_buf.bytes
            + attn_out.bytes
            + ffn_h.bytes
            + kv_page_table.bytes
            + k_pool.bytes
            + v_pool.bytes
            + tok_buf.bytes
            + draft_scores.bytes;

        let state = EagleMtpState {
            enorm,
            hnorm,
            eh_proj,
            attn_norm,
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
            inv_freq_dev,
            ffn_norm,
            ffn,
            final_norm,
            d2t,
            num_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            rope_neox,
            attn_scale,
            emb_buf,
            cat_buf,
            h_state,
            h_normed,
            q_buf,
            q_gate_buf,
            k_buf,
            v_buf,
            attn_out,
            ffn_h,
            kv_page_table,
            k_pool,
            v_pool,
            tok_buf,
            draft_scores,
        };

        Ok(Some(Self {
            kind,
            backend: MtpHeadBackend::Eagle(Box::new(state)),
            total_vram_bytes,
        }))
    }

    /// Loads an external companion `MTP/*.gguf` speculative head checkpoint
    /// (supports both standard `nextn` EAGLE/MTP and Gemma-4 `gemma4-assistant` GGUFs).
    pub fn try_load_gguf_path(
        path: &Path,
        cfg: &ModelConfig,
        ctx: &MetalContext,
        kernels: &MetalKernels,
        mode: DenseQuantMode,
    ) -> Result<Option<Self>, RuntimeError> {
        let gguf = GgufArchive::open(path)?;
        let arch = gguf
            .kv_metadata()
            .get("general.architecture")
            .and_then(GgufMetaValue::as_str);
        if arch == Some("gemma4-assistant") {
            return try_load_gemma4_assistant(&gguf, cfg, ctx, kernels, mode);
        }
        Self::try_load(&gguf, cfg, ctx, kernels, mode)
    }

    #[inline]
    pub fn uses_target_lm_head(&self) -> bool {
        matches!(self.backend, MtpHeadBackend::Eagle(_))
    }

    /// Collects every device buffer owned by this MTP head for Metal residency pinning.
    pub fn push_residency_bufs<'a>(&'a self, bufs: &mut Vec<&'a MetalBuffer>) {
        match &self.backend {
            MtpHeadBackend::Eagle(s) => s.push_residency_bufs(bufs),
            MtpHeadBackend::Gemma4Assistant(s) => s.push_residency_bufs(bufs),
        }
    }

    #[inline]
    pub fn map_draft_token(&self, draft_id: u32) -> u32 {
        match &self.backend {
            MtpHeadBackend::Eagle(s) => s.map_draft_token(draft_id),
            MtpHeadBackend::Gemma4Assistant(_) => draft_id,
        }
    }

    /// Drafts `k_draft` speculative tokens with per-step softmax confidence scores.
    /// When `target_kv` is `Some((kv_pool, slot, target_kv_len))`, supports target-KV-sharing
    /// drafters (`gemma4-assistant`) in addition to self-contained `Eagle` / `Mtp` heads.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tokens_with_confs_in_ctx(
        &self,
        ctx: &MetalContext,
        kernels: &MetalKernels,
        weights: &MetalUnifiedWeights,
        kv_pool: Option<&MetalPagedKvPool>,
        scratch: &MetalScratch,
        cfg: &ModelConfig,
        slot: usize,
        target_kv_len: usize,
        prev_tok: u32,
        prev_hidden_row: usize,
        k_draft: usize,
    ) -> Result<Vec<(u32, f32)>, RuntimeError> {
        match &self.backend {
            MtpHeadBackend::Eagle(s) => s.draft_tokens_with_confs(
                ctx,
                kernels,
                weights,
                scratch,
                cfg,
                prev_tok,
                prev_hidden_row,
                k_draft,
            ),
            MtpHeadBackend::Gemma4Assistant(s) => {
                let Some(pool) = kv_pool else {
                    return Ok(Vec::new());
                };
                if target_kv_len == 0 {
                    return Ok(Vec::new());
                }
                s.draft_tokens_with_confs(
                    ctx,
                    kernels,
                    weights,
                    pool,
                    scratch,
                    cfg,
                    slot,
                    target_kv_len,
                    prev_tok,
                    prev_hidden_row,
                    k_draft,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_tokens_with_confs(
        &self,
        ctx: &MetalContext,
        kernels: &MetalKernels,
        weights: &MetalUnifiedWeights,
        scratch: &MetalScratch,
        cfg: &ModelConfig,
        prev_tok: u32,
        prev_hidden_row: usize,
        k_draft: usize,
    ) -> Result<Vec<(u32, f32)>, RuntimeError> {
        self.draft_tokens_with_confs_in_ctx(
            ctx,
            kernels,
            weights,
            None,
            scratch,
            cfg,
            0,
            0,
            prev_tok,
            prev_hidden_row,
            k_draft,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_tokens(
        &self,
        ctx: &MetalContext,
        kernels: &MetalKernels,
        weights: &MetalUnifiedWeights,
        scratch: &MetalScratch,
        cfg: &ModelConfig,
        prev_tok: u32,
        prev_hidden_row: usize,
        k_draft: usize,
    ) -> Result<Vec<u32>, RuntimeError> {
        let pairs = self.draft_tokens_with_confs(
            ctx,
            kernels,
            weights,
            scratch,
            cfg,
            prev_tok,
            prev_hidden_row,
            k_draft,
        )?;
        Ok(pairs.into_iter().map(|(tok, _)| tok).collect())
    }
}

impl EagleMtpState {
    fn push_residency_bufs<'a>(&'a self, bufs: &mut Vec<&'a MetalBuffer>) {
        if let Some(ref b) = self.enorm {
            bufs.push(b);
        }
        if let Some(ref b) = self.hnorm {
            bufs.push(b);
        }
        push_metal_linear_bufs(&self.eh_proj, bufs);
        bufs.push(&self.attn_norm);
        push_metal_linear_bufs(&self.q_proj, bufs);
        if let Some(ref qg) = self.q_gate_proj {
            push_metal_linear_bufs(qg, bufs);
        }
        push_metal_linear_bufs(&self.k_proj, bufs);
        push_metal_linear_bufs(&self.v_proj, bufs);
        push_metal_linear_bufs(&self.o_proj, bufs);
        for b in [
            &self.q_bias,
            &self.k_bias,
            &self.v_bias,
            &self.q_norm,
            &self.k_norm,
        ]
        .into_iter()
        .flatten()
        {
            bufs.push(b);
        }
        bufs.push(&self.inv_freq_dev);
        bufs.push(&self.ffn_norm);
        push_metal_ffn_bufs(&self.ffn, bufs);
        bufs.push(&self.final_norm);
        bufs.extend_from_slice(&[
            &self.emb_buf,
            &self.cat_buf,
            &self.h_state,
            &self.h_normed,
            &self.q_buf,
            &self.q_gate_buf,
            &self.k_buf,
            &self.v_buf,
            &self.attn_out,
            &self.ffn_h,
            &self.kv_page_table,
            &self.k_pool,
            &self.v_pool,
            &self.tok_buf,
            &self.draft_scores,
        ]);
    }

    #[inline]
    fn map_draft_token(&self, draft_id: u32) -> u32 {
        if let Some(ref d2t) = self.d2t
            && let Some(&delta) = d2t.get(draft_id as usize)
        {
            return (draft_id as i64 + delta as i64).max(0) as u32;
        }
        draft_id
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_draft_step(
        &self,
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &MetalKernels,
        weights: &MetalUnifiedWeights,
        scratch: &MetalScratch,
        cfg: &ModelConfig,
        tok_buf: &MetalBuffer,
        tok_off: usize,
        prev_h_buf: &MetalBuffer,
        prev_h_off: usize,
        kv_pos: usize,
    ) {
        let h_u = cfg.hidden_size;
        let hidden = h_u as usize;
        let eps = cfg.rms_norm_eps;
        let add_one = if cfg.rms_norm_add_one { 1.0f32 } else { 0.0f32 };

        let emb_p = MslEmbedParams {
            t_count: 1,
            h_dim: h_u,
            vocab_size: cfg.vocab_size,
            _pad0: 0,
            scale: cfg.embed_scale.unwrap_or(1.0),
        };
        enc.set_pipeline(&kernels.embed_gather_scaled_bf16);
        enc.set_buffer(0, tok_buf, tok_off);
        enc.set_buffer(1, &weights.embed_bf16, 0);
        enc.set_buffer(2, &self.emb_buf, 0);
        enc.set_bytes(3, &emb_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(hidden.div_ceil(256), 1), tg_1d(256));

        let norm_p = MslNormParams {
            t_count: 1,
            h_dim: h_u,
            has_weight: 1,
            has_next: 0,
            has_next_weight: 0,
            eps,
            add_one,
            layer_scalar: 1.0,
        };
        let enw = self.enorm.as_ref().unwrap_or(&self.attn_norm);
        enc.set_pipeline(&kernels.rmsnorm_bf16);
        enc.set_buffer(0, &self.emb_buf, 0);
        enc.set_buffer(1, enw, 0);
        enc.set_buffer(2, &self.cat_buf, 0);
        enc.set_bytes(3, &norm_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(1), tg_1d(256));

        let hnw = self.hnorm.as_ref().unwrap_or(&self.attn_norm);
        enc.set_pipeline(&kernels.rmsnorm_bf16);
        enc.set_buffer(0, prev_h_buf, prev_h_off);
        enc.set_buffer(1, hnw, 0);
        enc.set_buffer(2, &self.cat_buf, hidden * 2);
        enc.set_bytes(3, &norm_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(1), tg_1d(256));

        encode_linear(
            enc,
            kernels,
            &scratch.dummy,
            scratch.exl3_refs(),
            &self.eh_proj,
            &self.cat_buf,
            0,
            &self.h_state,
            &scratch.dummy,
            1,
            0,
        );

        enc.set_pipeline(&kernels.rmsnorm_bf16);
        enc.set_buffer(0, &self.h_state, 0);
        enc.set_buffer(1, &self.attn_norm, 0);
        enc.set_buffer(2, &self.h_normed, 0);
        enc.set_bytes(3, &norm_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(1), tg_1d(256));

        encode_linear(
            enc,
            kernels,
            &scratch.dummy,
            scratch.exl3_refs(),
            &self.q_proj,
            &self.h_normed,
            0,
            &self.q_buf,
            &scratch.dummy,
            1,
            0,
        );
        if let Some(ref qg_proj) = self.q_gate_proj {
            encode_linear(
                enc,
                kernels,
                &scratch.dummy,
                scratch.exl3_refs(),
                qg_proj,
                &self.h_normed,
                0,
                &self.q_gate_buf,
                &scratch.dummy,
                1,
                0,
            );
        }
        encode_linear(
            enc,
            kernels,
            &scratch.dummy,
            scratch.exl3_refs(),
            &self.k_proj,
            &self.h_normed,
            0,
            &self.k_buf,
            &scratch.dummy,
            1,
            0,
        );
        encode_linear(
            enc,
            kernels,
            &scratch.dummy,
            scratch.exl3_refs(),
            &self.v_proj,
            &self.h_normed,
            0,
            &self.v_buf,
            &scratch.dummy,
            1,
            0,
        );

        let qk_params = MslQkNormRopeParams {
            t_count: 1,
            num_heads: self.num_heads as u32,
            num_kv_heads: self.num_kv_heads as u32,
            head_dim: self.head_dim as u32,
            rotary_dim: self.rotary_dim as u32,
            pos_start: kv_pos as u32,
            flags: u32::from(self.rope_neox),
            has_q_bias: u32::from(self.q_bias.is_some()),
            has_k_bias: u32::from(self.k_bias.is_some()),
            has_v_bias: u32::from(self.v_bias.is_some()),
            has_q_norm: u32::from(self.q_norm.is_some()),
            has_k_norm: u32::from(self.k_norm.is_some()),
            eps,
            add_one,
        };
        enc.set_pipeline(&kernels.qk_norm_rope_paged_kv_append);
        enc.set_buffer(0, &self.q_buf, 0);
        enc.set_buffer(1, &self.k_buf, 0);
        enc.set_buffer(2, &self.v_buf, 0);
        enc.set_buffer(3, self.q_bias.as_ref().unwrap_or(&scratch.dummy), 0);
        enc.set_buffer(4, self.k_bias.as_ref().unwrap_or(&scratch.dummy), 0);
        enc.set_buffer(5, self.v_bias.as_ref().unwrap_or(&scratch.dummy), 0);
        enc.set_buffer(6, self.q_norm.as_ref().unwrap_or(&scratch.dummy), 0);
        enc.set_buffer(7, self.k_norm.as_ref().unwrap_or(&scratch.dummy), 0);
        enc.set_buffer(8, &self.inv_freq_dev, 0);
        enc.set_buffer(9, &self.kv_page_table, 0);
        enc.set_buffer(10, &self.k_pool, 0);
        enc.set_buffer(11, &self.v_pool, 0);
        enc.set_bytes(12, &qk_params);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d(self.num_heads + 2 * self.num_kv_heads, 1),
            tg_1d(256),
        );

        let attn_params = MslAttnParams {
            t_count: 1,
            num_heads: self.num_heads as u32,
            num_kv_heads: self.num_kv_heads as u32,
            head_dim: self.head_dim as u32,
            pos_start: kv_pos as u32,
            sliding_window: 0,
            scale: self.attn_scale,
            softcap: cfg.attn_logit_softcapping.unwrap_or(0.0),
        };
        enc.set_pipeline(&kernels.paged_gqa_flash_decode);
        enc.set_buffer(0, &self.q_buf, 0);
        enc.set_buffer(1, &self.k_pool, 0);
        enc.set_buffer(2, &self.v_pool, 0);
        enc.set_buffer(3, &self.kv_page_table, 0);
        enc.set_buffer(4, &self.attn_out, 0);
        enc.set_bytes(5, &attn_params);
        enc.dispatch_threadgroups(MtlSize::grid_2d(self.num_heads, 1), tg_1d(256));

        let q_dim = self.num_heads * self.head_dim;
        if self.q_gate_proj.is_some() {
            let sg_p = MslSoftcapParams {
                n: q_dim as u32,
                softcap: 0.0,
            };
            enc.set_pipeline(&kernels.mul_sigmoid_inplace_bf16);
            enc.set_buffer(0, &self.attn_out, 0);
            enc.set_buffer(1, &self.q_gate_buf, 0);
            enc.set_bytes(2, &sg_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(q_dim.div_ceil(256)), tg_1d(256));
        }

        encode_linear(
            enc,
            kernels,
            &scratch.dummy,
            scratch.exl3_refs(),
            &self.o_proj,
            &self.attn_out,
            0,
            &scratch.branch_out,
            &scratch.dummy,
            1,
            0,
        );

        let attn_res_p = MslNormParams {
            t_count: 1,
            h_dim: h_u,
            has_weight: 0,
            has_next: 1,
            has_next_weight: 1,
            eps,
            add_one,
            layer_scalar: 1.0,
        };
        enc.set_pipeline(&kernels.residual_add_rmsnorm_bf16);
        enc.set_buffer(0, &self.h_state, 0);
        enc.set_buffer(1, &scratch.branch_out, 0);
        enc.set_buffer(2, &self.ffn_norm, 0);
        enc.set_buffer(3, &self.h_normed, 0);
        enc.set_bytes(4, &attn_res_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(1), tg_1d(256));

        let act_epilogue = match cfg.activation {
            ActivationKind::SiLu => 2u32,
            ActivationKind::GeLu | ActivationKind::GeLuTanh => 3u32,
        };
        let MetalFfnWeights::Dense { gate_up, down } = &self.ffn else {
            return;
        };
        encode_gated_pair_prehad(
            enc,
            kernels,
            &scratch.dummy,
            scratch.exl3_refs(),
            gate_up,
            &self.h_normed,
            None,
            &self.ffn_h,
            1,
            act_epilogue,
        );
        encode_linear(
            enc,
            kernels,
            &scratch.dummy,
            scratch.exl3_refs(),
            down,
            &self.ffn_h,
            0,
            &scratch.branch_out,
            &scratch.dummy,
            1,
            0,
        );

        let res_p = MslNormParams {
            t_count: 1,
            h_dim: h_u,
            has_weight: 0,
            has_next: 1,
            has_next_weight: 1,
            eps,
            add_one,
            layer_scalar: 1.0,
        };
        enc.set_pipeline(&kernels.residual_add_rmsnorm_bf16);
        enc.set_buffer(0, &self.h_state, 0);
        enc.set_buffer(1, &scratch.branch_out, 0);
        enc.set_buffer(2, &self.final_norm, 0);
        enc.set_buffer(3, &scratch.x_norm, 0);
        enc.set_bytes(4, &res_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(1), tg_1d(256));
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_tokens_with_confs(
        &self,
        ctx: &MetalContext,
        kernels: &MetalKernels,
        weights: &MetalUnifiedWeights,
        scratch: &MetalScratch,
        cfg: &ModelConfig,
        prev_tok: u32,
        prev_hidden_row: usize,
        k_draft: usize,
    ) -> Result<Vec<(u32, f32)>, RuntimeError> {
        let steps = k_draft.min(MAX_FUSED_MTP_STEPS);
        if steps == 0 {
            return Ok(Vec::new());
        }
        let hidden = cfg.hidden_size as usize;
        let vocab = cfg.vocab_size as usize;
        let n_parts = vocab.div_ceil(8).clamp(1, METAL_TOPK_PARTS_CAP);
        let softcap = cfg.final_logit_softcapping.unwrap_or(0.0);
        let topk = MTP_TOPK_SAMPLE.min(vocab).max(1);

        let fused_topk = lm_head_linear_supports_fused_topk(&weights.lm_head);
        if self.d2t.is_none() && fused_topk {
            self.tok_buf.write_pod(0, &[prev_tok])?;
            let mut cmd = ctx.command_buffer_unretained()?;
            {
                let mut enc = cmd.compute_encoder()?;
                for i in 0..steps {
                    let cur_tok_off = i * MTP_STRIDE_BYTES;
                    let next_tok_off = (i + 1) * MTP_STRIDE_BYTES;
                    let (prev_h_buf, prev_h_off) = if i == 0 {
                        (&scratch.x_res, prev_hidden_row * hidden * 2)
                    } else {
                        (&self.h_state, 0)
                    };
                    self.encode_draft_step(
                        &mut enc,
                        kernels,
                        weights,
                        scratch,
                        cfg,
                        &self.tok_buf,
                        cur_tok_off,
                        prev_h_buf,
                        prev_h_off,
                        i,
                    );
                    encode_lm_head_topk_with_rot_into_offset(
                        &mut enc,
                        kernels,
                        &weights.lm_head,
                        &scratch.x_norm,
                        Some(&scratch.exl3_x_rot),
                        false,
                        0,
                        &scratch.lm_topk_part_scores,
                        &scratch.lm_topk_part_ids,
                        &self.draft_scores,
                        &self.tok_buf,
                        next_tok_off,
                        1,
                        vocab,
                        hidden,
                        n_parts,
                        topk,
                        softcap,
                    )?;
                }
                enc.end();
            }
            cmd.commit_and_wait()?;

            let stride_u32 = MTP_STRIDE_BYTES / 4;
            let mut raw_ids = vec![0u32; (steps + 1) * stride_u32];
            let mut raw_scores = vec![0.0f32; (steps + 1) * stride_u32];
            self.tok_buf.read_pod(0, &mut raw_ids)?;
            self.draft_scores.read_pod(0, &mut raw_scores)?;
            let mut draft = Vec::with_capacity(steps);
            for i in 0..steps {
                let base = (i + 1) * stride_u32;
                let conf = score_to_conf(&raw_scores[base..base + topk]);
                draft.push((raw_ids[base], conf));
            }
            return Ok(draft);
        }

        if !fused_topk {
            let mut draft = Vec::with_capacity(steps);
            let mut cur_tok = prev_tok;
            let mut logits = vec![0.0f32; vocab];
            for i in 0..steps {
                self.tok_buf.write_pod(0, &[cur_tok])?;
                let (prev_h_buf, prev_h_off) = if i == 0 {
                    (&scratch.x_res, prev_hidden_row * hidden * 2)
                } else {
                    (&self.h_state, 0)
                };
                let mut cmd = ctx.command_buffer_unretained()?;
                {
                    let mut enc = cmd.compute_encoder()?;
                    self.encode_draft_step(
                        &mut enc,
                        kernels,
                        weights,
                        scratch,
                        cfg,
                        &self.tok_buf,
                        0,
                        prev_h_buf,
                        prev_h_off,
                        i,
                    );
                    encode_lm_head_logits(
                        &mut enc,
                        kernels,
                        &scratch.dummy,
                        &scratch.exl3_x_rot,
                        &weights.lm_head,
                        &scratch.x_norm,
                        0,
                        &scratch.lm_logits_dev,
                        1,
                        vocab,
                        hidden,
                        softcap,
                    );
                    enc.end();
                }
                cmd.commit_and_wait()?;
                scratch.lm_logits_dev.read_pod(0, &mut logits)?;
                let mut top: Vec<(f32, u32)> = Vec::with_capacity(topk + 1);
                for (idx, &val) in logits.iter().enumerate() {
                    let v = if val.is_finite() { val } else { f32::NEG_INFINITY };
                    if top.len() < topk || v > top.last().map_or(f32::NEG_INFINITY, |x| x.0) {
                        let pos = top
                            .binary_search_by(|a| {
                                v.total_cmp(&a.0).then_with(|| a.1.cmp(&(idx as u32)))
                            })
                            .unwrap_or_else(|e| e);
                        top.insert(pos, (v, idx as u32));
                        if top.len() > topk {
                            top.pop();
                        }
                    }
                }
                let top_scores: Vec<f32> = top.iter().map(|&(s, _)| s).collect();
                let top_id = top.first().map_or(cur_tok, |&(_, id)| id);
                let mapped = self.map_draft_token(top_id);
                draft.push((mapped, score_to_conf(&top_scores)));
                cur_tok = mapped;
            }
            return Ok(draft);
        }

        let mut draft = Vec::with_capacity(steps);
        let mut cur_tok = prev_tok;
        for i in 0..steps {
            self.tok_buf.write_pod(0, &[cur_tok])?;
            let (prev_h_buf, prev_h_off) = if i == 0 {
                (&scratch.x_res, prev_hidden_row * hidden * 2)
            } else {
                (&self.h_state, 0)
            };
            let mut cmd = ctx.command_buffer_unretained()?;
            {
                let mut enc = cmd.compute_encoder()?;
                self.encode_draft_step(
                    &mut enc,
                    kernels,
                    weights,
                    scratch,
                    cfg,
                    &self.tok_buf,
                    0,
                    prev_h_buf,
                    prev_h_off,
                    i,
                );
                encode_lm_head_topk_with_rot_into_offset(
                    &mut enc,
                    kernels,
                    &weights.lm_head,
                    &scratch.x_norm,
                    Some(&scratch.exl3_x_rot),
                    false,
                    0,
                    &scratch.lm_topk_part_scores,
                    &scratch.lm_topk_part_ids,
                    &scratch.lm_topk_out_scores,
                    &scratch.lm_topk_out_ids,
                    0,
                    1,
                    vocab,
                    hidden,
                    n_parts,
                    topk,
                    softcap,
                )?;
                enc.end();
            }
            cmd.commit_and_wait()?;

            let mut topk_ids = vec![0u32; topk];
            let mut topk_scores = vec![0.0f32; topk];
            scratch.lm_topk_out_ids.read_pod(0, &mut topk_ids)?;
            scratch.lm_topk_out_scores.read_pod(0, &mut topk_scores)?;
            let mapped = self.map_draft_token(topk_ids[0]);
            draft.push((mapped, score_to_conf(&topk_scores)));
            cur_tok = mapped;
        }
        Ok(draft)
    }
}

impl Gemma4AssistantState {
    fn push_residency_bufs<'a>(&'a self, bufs: &mut Vec<&'a MetalBuffer>) {
        push_metal_linear_bufs(&self.pre_proj_emb, bufs);
        push_metal_linear_bufs(&self.pre_proj_h, bufs);
        push_metal_linear_bufs(&self.post_proj, bufs);
        push_metal_linear_bufs(&self.output_lm_head, bufs);
        bufs.push(&self.output_norm);
        for blk in &self.blocks {
            bufs.push(&blk.attn_norm);
            push_metal_linear_bufs(&blk.wq, bufs);
            bufs.push(&blk.q_norm);
            push_metal_linear_bufs(&blk.wo, bufs);
            bufs.push(&blk.attn_post_norm);
            bufs.push(&blk.ffn_norm);
            match &blk.ffn_gate_up {
                MetalGatedPair::Bf16 { w, .. }
                | MetalGatedPair::Q4K { w, .. }
                | MetalGatedPair::Iq4Nl { w, .. }
                | MetalGatedPair::Iq4Xs { w, .. }
                | MetalGatedPair::Q5K { w, .. }
                | MetalGatedPair::Q6K { w, .. }
                | MetalGatedPair::Q8_0 { w, .. } => bufs.push(w),
                MetalGatedPair::Fp8 { w, scales, .. } => {
                    bufs.push(w);
                    bufs.push(scales);
                }
                MetalGatedPair::Nvfp4 {
                    packed,
                    scales,
                    scale2,
                    ..
                } => {
                    bufs.push(packed);
                    bufs.push(scales);
                    bufs.push(scale2);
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
                    bufs.extend_from_slice(&[
                        gate_trellis,
                        gate_suh,
                        gate_svh,
                        up_trellis,
                        up_suh,
                        up_svh,
                    ]);
                }
            }
            push_metal_linear_bufs(&blk.ffn_down, bufs);
            bufs.push(&blk.ffn_post_norm);
            bufs.push(&blk.inv_freq_dev);
        }
        bufs.extend_from_slice(&[
            &self.emb_buf,
            &self.h_state,
            &self.h_normed,
            &self.branch_out,
            &self.q_buf,
            &self.attn_out,
            &self.ffn_h,
            &self.h_next_buf,
            &self.tok_buf,
            &self.draft_scores,
        ]);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_draft_step(
        &self,
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &MetalKernels,
        weights: &MetalUnifiedWeights,
        kv_pool: &MetalPagedKvPool,
        scratch: &MetalScratch,
        cfg: &ModelConfig,
        slot: usize,
        target_kv_len: usize,
        tok_buf: &MetalBuffer,
        tok_off: usize,
        prev_h_buf: &MetalBuffer,
        prev_h_off: usize,
        emit_next_h: bool,
    ) {
        let th_u = self.target_hidden as u32;
        let ah_u = self.assistant_hidden as u32;
        let eps = self.rms_norm_eps;
        let attn_kv_pos = target_kv_len.saturating_sub(1) as u32;
        let rope_pos = target_kv_len as u32;
        let pt_single_off = slot * kv_pool.slot_pt_stride_u32 * 4;

        let emb_p = MslEmbedParams {
            t_count: 1,
            h_dim: th_u,
            vocab_size: cfg.vocab_size,
            _pad0: 0,
            scale: cfg.embed_scale.unwrap_or((self.target_hidden as f32).sqrt()),
        };
        enc.set_pipeline(&kernels.embed_gather_scaled_bf16);
        enc.set_buffer(0, tok_buf, tok_off);
        enc.set_buffer(1, &weights.embed_bf16, 0);
        enc.set_buffer(2, &self.emb_buf, 0);
        enc.set_bytes(3, &emb_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d(self.target_hidden.div_ceil(256), 1),
            tg_1d(256),
        );

        encode_linear(
            enc,
            kernels,
            &scratch.dummy,
            scratch.exl3_refs(),
            &self.pre_proj_emb,
            &self.emb_buf,
            0,
            &self.h_state,
            &scratch.dummy,
            1,
            0,
        );
        encode_linear(
            enc,
            kernels,
            &scratch.dummy,
            scratch.exl3_refs(),
            &self.pre_proj_h,
            prev_h_buf,
            prev_h_off,
            &self.branch_out,
            &scratch.dummy,
            1,
            0,
        );

        let pre_res_p = MslNormParams {
            t_count: 1,
            h_dim: ah_u,
            has_weight: 0,
            has_next: 1,
            has_next_weight: 1,
            eps,
            add_one: 0.0,
            layer_scalar: 1.0,
        };
        enc.set_pipeline(&kernels.residual_add_rmsnorm_bf16);
        enc.set_buffer(0, &self.h_state, 0);
        enc.set_buffer(1, &self.branch_out, 0);
        enc.set_buffer(2, &self.blocks[0].attn_norm, 0);
        enc.set_buffer(3, &self.h_normed, 0);
        enc.set_bytes(4, &pre_res_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(1), tg_1d(256));

        for (il, blk) in self.blocks.iter().enumerate() {
            encode_linear(
                enc,
                kernels,
                &scratch.dummy,
                scratch.exl3_refs(),
                &blk.wq,
                &self.h_normed,
                0,
                &self.q_buf,
                &scratch.dummy,
                1,
                0,
            );

            let qk_p = MslQkNormRopeTqParams {
                t_count: 1,
                num_heads: self.num_heads as u32,
                num_kv_heads: 1,
                head_dim: blk.head_dim as u32,
                rotary_dim: blk.rotary_dim as u32,
                pos_start: rope_pos,
                flags: blk.rope_flags,
                has_q_bias: 0,
                has_k_bias: 0,
                has_v_bias: 0,
                has_q_norm: 1,
                has_k_norm: 0,
                slot_id: 1,
                tq_bits: 0,
                eps,
                add_one: 0.0,
            };
            enc.set_pipeline(&kernels.swa_qk_norm_rope_ring_write_bf16);
            enc.set_buffer(0, &self.q_buf, 0);
            enc.set_buffer(1, &scratch.dummy, 0);
            enc.set_buffer(2, &scratch.dummy, 0);
            enc.set_buffer(3, &scratch.dummy, 0);
            enc.set_buffer(4, &scratch.dummy, 0);
            enc.set_buffer(5, &scratch.dummy, 0);
            enc.set_buffer(6, &blk.q_norm, 0);
            enc.set_buffer(7, &scratch.dummy, 0);
            enc.set_buffer(8, &blk.inv_freq_dev, 0);
            enc.set_buffer(9, &scratch.dummy, 0);
            enc.set_buffer(10, &scratch.dummy, 0);
            enc.set_bytes(11, &qk_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(self.num_heads, 1), tg_1d(256));

            let kv_layer = &kv_pool.layers[blk.target_kv_layer_idx];
            if let (Some(k_ring), Some(v_ring)) = (&kv_layer.swa_k_ring, &kv_layer.swa_v_ring) {
                let slot_off = slot * kv_layer.swa_slot_bytes;
                let swa_p = MslSdpa2PassParams {
                    t_count: 1,
                    num_heads: self.num_heads as u32,
                    num_kv_heads: blk.target_kv_heads as u32,
                    head_dim: blk.head_dim as u32,
                    pos_start: attn_kv_pos,
                    sliding_window: blk.swa_window,
                    n_splits: kv_layer.swa_ring_cap as u32,
                    _pad0: 0,
                    scale: 1.0,
                    softcap: 0.0,
                };
                enc.set_pipeline(&kernels.paged_gqa_swa_ring_decode);
                enc.set_buffer(0, &self.q_buf, 0);
                enc.set_buffer(1, k_ring, slot_off);
                enc.set_buffer(2, v_ring, slot_off);
                enc.set_buffer(3, &self.attn_out, 0);
                enc.set_bytes(4, &swa_p);
                enc.dispatch_threadgroups(MtlSize::grid_1d(self.num_heads), tg_1d(128));
            } else if blk.head_dim <= 256
                && let (
                    Some(k_scales),
                    Some(v_scales),
                    Some(ov_k),
                    Some(ov_v),
                    Some(ov_tags),
                ) = (
                    &kv_layer.k_scales,
                    &kv_layer.v_scales,
                    &kv_layer.ov_k,
                    &kv_layer.ov_v,
                    &kv_layer.ov_tags,
                )
            {
                let tq_bits = kv_pool.kv_mode.resolve_for_config(cfg).tq_bits().unwrap_or(4);
                let tq_p = MslTqAttnParams {
                    t_count: 1,
                    num_heads: self.num_heads as u32,
                    num_kv_heads: blk.target_kv_heads as u32,
                    head_dim: blk.head_dim as u32,
                    pos_start: attn_kv_pos,
                    sliding_window: if blk.is_swa { blk.swa_window } else { 0 },
                    slot_id: slot as u32,
                    tq_bits,
                    scale: 1.0,
                    softcap: 0.0,
                };
                enc.set_pipeline(&kernels.paged_gqa_tq_decode);
                enc.set_buffer(0, &self.q_buf, 0);
                enc.set_buffer(1, &kv_layer.k_pool, 0);
                enc.set_buffer(2, &kv_layer.v_pool, 0);
                enc.set_buffer(3, k_scales, 0);
                enc.set_buffer(4, v_scales, 0);
                enc.set_buffer(5, &kv_pool.page_table_all, pt_single_off);
                enc.set_buffer(6, ov_k, 0);
                enc.set_buffer(7, ov_v, 0);
                enc.set_buffer(8, ov_tags, 0);
                enc.set_buffer(9, &self.attn_out, 0);
                enc.set_bytes(10, &tq_p);
                enc.dispatch_threadgroups(MtlSize::grid_2d(self.num_heads, 1), tg_1d(256));
            } else {
                let attn_p = MslAttnParams {
                    t_count: 1,
                    num_heads: self.num_heads as u32,
                    num_kv_heads: blk.target_kv_heads as u32,
                    head_dim: blk.head_dim as u32,
                    pos_start: attn_kv_pos,
                    sliding_window: if blk.is_swa { blk.swa_window } else { 0 },
                    scale: 1.0,
                    softcap: 0.0,
                };
                enc.set_pipeline(&kernels.paged_gqa_flash_decode);
                enc.set_buffer(0, &self.q_buf, 0);
                enc.set_buffer(1, &kv_layer.k_pool, 0);
                enc.set_buffer(2, &kv_layer.v_pool, 0);
                enc.set_buffer(3, &kv_pool.page_table_all, pt_single_off);
                enc.set_buffer(4, &self.attn_out, 0);
                enc.set_bytes(5, &attn_p);
                enc.dispatch_threadgroups(MtlSize::grid_2d(self.num_heads, 1), tg_1d(256));
            }

            encode_linear(
                enc,
                kernels,
                &scratch.dummy,
                scratch.exl3_refs(),
                &blk.wo,
                &self.attn_out,
                0,
                &self.branch_out,
                &scratch.dummy,
                1,
                0,
            );

            let attn_post_p = MslNormParams {
                t_count: 1,
                h_dim: ah_u,
                has_weight: 1,
                has_next: 1,
                has_next_weight: 1,
                eps,
                add_one: 0.0,
                layer_scalar: 1.0,
            };
            enc.set_pipeline(&kernels.post_norm_residual_pre_norm_bf16);
            enc.set_buffer(0, &self.h_state, 0);
            enc.set_buffer(1, &self.branch_out, 0);
            enc.set_buffer(2, &blk.attn_post_norm, 0);
            enc.set_buffer(3, &blk.ffn_norm, 0);
            enc.set_buffer(4, &self.h_normed, 0);
            enc.set_bytes(5, &attn_post_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(1), tg_1d(256));

            encode_gated_pair_prehad(
                enc,
                kernels,
                &scratch.dummy,
                scratch.exl3_refs(),
                &blk.ffn_gate_up,
                &self.h_normed,
                None,
                &self.ffn_h,
                1,
                3,
            );
            encode_linear(
                enc,
                kernels,
                &scratch.dummy,
                scratch.exl3_refs(),
                &blk.ffn_down,
                &self.ffn_h,
                0,
                &self.branch_out,
                &scratch.dummy,
                1,
                0,
            );

            let next_norm = self
                .blocks
                .get(il + 1)
                .map_or(&self.output_norm, |b| &b.attn_norm);
            let ffn_post_p = MslNormParams {
                t_count: 1,
                h_dim: ah_u,
                has_weight: 1,
                has_next: 1,
                has_next_weight: 1,
                eps,
                add_one: 0.0,
                layer_scalar: blk.out_scale,
            };
            enc.set_pipeline(&kernels.post_norm_residual_pre_norm_bf16);
            enc.set_buffer(0, &self.h_state, 0);
            enc.set_buffer(1, &self.branch_out, 0);
            enc.set_buffer(2, &blk.ffn_post_norm, 0);
            enc.set_buffer(3, next_norm, 0);
            enc.set_buffer(4, &self.h_normed, 0);
            enc.set_bytes(5, &ffn_post_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(1), tg_1d(256));
        }

        if emit_next_h {
            encode_linear(
                enc,
                kernels,
                &scratch.dummy,
                scratch.exl3_refs(),
                &self.post_proj,
                &self.h_normed,
                0,
                &self.h_next_buf,
                &scratch.dummy,
                1,
                0,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_tokens_with_confs(
        &self,
        ctx: &MetalContext,
        kernels: &MetalKernels,
        weights: &MetalUnifiedWeights,
        kv_pool: &MetalPagedKvPool,
        scratch: &MetalScratch,
        cfg: &ModelConfig,
        slot: usize,
        target_kv_len: usize,
        prev_tok: u32,
        prev_hidden_row: usize,
        k_draft: usize,
    ) -> Result<Vec<(u32, f32)>, RuntimeError> {
        let steps = k_draft.min(self.n_predict_layers).min(MAX_FUSED_MTP_STEPS);
        if steps == 0 || target_kv_len == 0 {
            return Ok(Vec::new());
        }
        let vocab = cfg.vocab_size as usize;
        let n_parts = vocab.div_ceil(8).clamp(1, METAL_TOPK_PARTS_CAP);
        let topk = MTP_TOPK_SAMPLE.min(vocab).max(1);

        self.tok_buf.write_pod(0, &[prev_tok])?;
        let mut cmd = ctx.command_buffer_unretained()?;
        {
            let mut enc = cmd.compute_encoder()?;
            for i in 0..steps {
                let cur_tok_off = i * MTP_STRIDE_BYTES;
                let next_tok_off = (i + 1) * MTP_STRIDE_BYTES;
                let (prev_h_buf, prev_h_off) = if i == 0 {
                    (&scratch.x_norm, prev_hidden_row * self.target_hidden * 2)
                } else {
                    (&self.h_next_buf, 0)
                };
                self.encode_draft_step(
                    &mut enc,
                    kernels,
                    weights,
                    kv_pool,
                    scratch,
                    cfg,
                    slot,
                    target_kv_len,
                    &self.tok_buf,
                    cur_tok_off,
                    prev_h_buf,
                    prev_h_off,
                    i + 1 < steps,
                );
                encode_lm_head_topk_into_offset(
                    &mut enc,
                    kernels,
                    &self.output_lm_head,
                    &self.h_normed,
                    0,
                    &scratch.lm_topk_part_scores,
                    &scratch.lm_topk_part_ids,
                    &self.draft_scores,
                    &self.tok_buf,
                    next_tok_off,
                    1,
                    vocab,
                    self.assistant_hidden,
                    n_parts,
                    topk,
                    0.0,
                )?;
            }
            enc.end();
        }
        cmd.commit_and_wait()?;

        let stride_u32 = MTP_STRIDE_BYTES / 4;
        let mut raw_ids = vec![0u32; (steps + 1) * stride_u32];
        let mut raw_scores = vec![0.0f32; (steps + 1) * stride_u32];
        self.tok_buf.read_pod(0, &mut raw_ids)?;
        self.draft_scores.read_pod(0, &mut raw_scores)?;
        let mut draft = Vec::with_capacity(steps);
        for i in 0..steps {
            let base = (i + 1) * stride_u32;
            let conf = score_to_conf(&raw_scores[base..base + topk]);
            draft.push((raw_ids[base], conf));
        }
        Ok(draft)
    }
}

fn score_to_conf(scores: &[f32]) -> f32 {
    let s0 = scores[0];
    let mut denom = 1.0f32;
    for &s in scores.iter().skip(1) {
        if s.is_finite() && s > -1e30 {
            denom += (s - s0).clamp(-30.0, 30.0).exp();
        }
    }
    (1.0f32 / denom).clamp(0.15, 0.99)
}

fn split_matrix_cols_in_two(
    mat: DecodedMatrix,
    half_cols: usize,
) -> Result<(DecodedMatrix, DecodedMatrix), RuntimeError> {
    let rows = mat.rows();
    let cols = mat.cols();
    if cols != 2 * half_cols {
        return Err(RuntimeError::InvalidArgument(format!(
            "cannot split matrix {}x{} into 2x{half_cols} columns",
            rows, cols
        )));
    }
    if let DecodedMatrix::RawQ8_0 { bytes, .. } = &mat
        && half_cols.is_multiple_of(32)
    {
        let half_row_bytes = (half_cols / 32) * 34;
        let full_row_bytes = half_row_bytes * 2;
        if bytes.len() == rows * full_row_bytes {
            let mut left = Vec::with_capacity(rows * half_row_bytes);
            let mut right = Vec::with_capacity(rows * half_row_bytes);
            for r in 0..rows {
                let row = &bytes[r * full_row_bytes..(r + 1) * full_row_bytes];
                left.extend_from_slice(&row[..half_row_bytes]);
                right.extend_from_slice(&row[half_row_bytes..]);
            }
            return Ok((
                DecodedMatrix::RawQ8_0 {
                    rows,
                    cols: half_cols,
                    bytes: left,
                },
                DecodedMatrix::RawQ8_0 {
                    rows,
                    cols: half_cols,
                    bytes: right,
                },
            ));
        }
    }
    let flat = mat.to_bf16();
    let mut left = Vec::with_capacity(rows * half_cols);
    let mut right = Vec::with_capacity(rows * half_cols);
    for r in 0..rows {
        let row = &flat[r * cols..(r + 1) * cols];
        left.extend_from_slice(&row[..half_cols]);
        right.extend_from_slice(&row[half_cols..]);
    }
    Ok((
        DecodedMatrix::Bf16 {
            rows,
            cols: half_cols,
            bf16: left,
        },
        DecodedMatrix::Bf16 {
            rows,
            cols: half_cols,
            bf16: right,
        },
    ))
}

struct TargetKvEndpoints {
    swa_kv_idx: usize,
    swa_kv_heads: usize,
    swa_win: u32,
    full_kv_idx: usize,
    full_kv_heads: usize,
}

fn resolve_target_swa_and_full_kv_layers(cfg: &ModelConfig) -> Option<TargetKvEndpoints> {
    let mut kv_layer_idx = 0usize;
    let mut last_swa: Option<(usize, usize, u32)> = None;
    let mut last_full: Option<(usize, usize)> = None;
    for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
        if matches!(kind, LayerKind::GatedDeltaNet { .. }) {
            continue;
        }
        if cfg.is_kv_shared_layer(l) {
            continue;
        }
        let spec = cfg.layer_attn_spec(l);
        match kind {
            LayerKind::SlidingWindowAttention { window } => {
                last_swa = Some((kv_layer_idx, spec.num_kv_heads as usize, window));
            }
            LayerKind::FullAttention => {
                last_full = Some((kv_layer_idx, spec.num_kv_heads as usize));
            }
            LayerKind::GatedDeltaNet { .. } => {}
        }
        kv_layer_idx += 1;
    }
    match (last_swa, last_full) {
        (Some((swa_kv_idx, swa_kv_heads, swa_win)), Some((full_kv_idx, full_kv_heads))) => {
            Some(TargetKvEndpoints {
                swa_kv_idx,
                swa_kv_heads,
                swa_win,
                full_kv_idx,
                full_kv_heads,
            })
        }
        (None, Some((full_kv_idx, full_kv_heads))) => Some(TargetKvEndpoints {
            swa_kv_idx: full_kv_idx,
            swa_kv_heads: full_kv_heads,
            swa_win: 0,
            full_kv_idx,
            full_kv_heads,
        }),
        _ => None,
    }
}

fn try_load_gemma4_assistant(
    gguf: &GgufArchive,
    cfg: &ModelConfig,
    ctx: &MetalContext,
    kernels: &MetalKernels,
    mode: DenseQuantMode,
) -> Result<Option<MetalMtpEagleHead>, RuntimeError> {
    let kv = gguf.kv_metadata();
    let pfx = "gemma4-assistant";
    let Some(assistant_hidden) = kv
        .get(&format!("{pfx}.embedding_length"))
        .and_then(GgufMetaValue::as_u32)
        .map(|v| v as usize)
    else {
        return Ok(None);
    };
    let target_hidden = kv
        .get(&format!("{pfx}.embedding_length_out"))
        .and_then(GgufMetaValue::as_u32)
        .map(|v| v as usize)
        .unwrap_or(cfg.hidden_size as usize);
    if target_hidden != cfg.hidden_size as usize || assistant_hidden == 0 {
        return Ok(None);
    }
    let block_count = kv
        .get(&format!("{pfx}.block_count"))
        .and_then(GgufMetaValue::as_u32)
        .map(|v| v as usize)
        .unwrap_or(0);
    if block_count == 0 {
        return Ok(None);
    }
    let n_predict_layers = kv
        .get(&format!("{pfx}.nextn_predict_layers"))
        .and_then(GgufMetaValue::as_u32)
        .map(|v| v as usize)
        .unwrap_or(block_count);
    let num_heads = kv
        .get(&format!("{pfx}.attention.head_count"))
        .and_then(GgufMetaValue::as_u32)
        .map(|v| v as usize)
        .unwrap_or(16);
    let swa_window = kv
        .get(&format!("{pfx}.attention.sliding_window"))
        .and_then(GgufMetaValue::as_u32)
        .unwrap_or(1024);
    let key_len_full = kv
        .get(&format!("{pfx}.attention.key_length"))
        .and_then(GgufMetaValue::as_u32)
        .map(|v| v as usize)
        .unwrap_or(512);
    let key_len_swa = kv
        .get(&format!("{pfx}.attention.key_length_swa"))
        .and_then(GgufMetaValue::as_u32)
        .map(|v| v as usize)
        .unwrap_or(256);
    let rope_theta_full = kv
        .get(&format!("{pfx}.rope.freq_base"))
        .and_then(GgufMetaValue::as_f32)
        .unwrap_or(1_000_000.0);
    let rope_theta_swa = kv
        .get(&format!("{pfx}.rope.freq_base_swa"))
        .and_then(GgufMetaValue::as_f32)
        .unwrap_or(10_000.0);
    let rms_norm_eps = kv
        .get(&format!("{pfx}.attention.layer_norm_rms_epsilon"))
        .and_then(GgufMetaValue::as_f32)
        .unwrap_or(cfg.rms_norm_eps);

    let swa_pattern: Vec<bool> = match kv.get(&format!("{pfx}.attention.sliding_window_pattern")) {
        Some(GgufMetaValue::BoolArray(v)) => v.clone(),
        Some(GgufMetaValue::U32Array(v)) => v.iter().map(|&x| x != 0).collect(),
        _ => (0..block_count).map(|i| i + 1 < block_count).collect(),
    };

    let Some(TargetKvEndpoints {
        swa_kv_idx,
        swa_kv_heads,
        swa_win: tgt_swa_win,
        full_kv_idx,
        full_kv_heads,
    }) = resolve_target_swa_and_full_kv_layers(cfg)
    else {
        return Ok(None);
    };

    let (_, pre_raw) = load_matrix_candidates(gguf, &["nextn.pre_projection.weight".into()])?;
    if pre_raw.rows() != assistant_hidden || pre_raw.cols() != 2 * target_hidden {
        return Ok(None);
    }
    let (pre_emb_mat, pre_h_mat) = split_matrix_cols_in_two(pre_raw, target_hidden)?;
    let pre_proj_emb = upload_metal_linear_with_gguf(ctx, kernels, pre_emb_mat, mode, false, true)?;
    let pre_proj_h = upload_metal_linear_with_gguf(ctx, kernels, pre_h_mat, mode, false, true)?;

    let (_, post_mat) = load_matrix_candidates(gguf, &["nextn.post_projection.weight".into()])?;
    let post_proj = upload_metal_linear_with_gguf(ctx, kernels, post_mat, mode, false, true)?;

    let (_, out_tok_mat) = load_matrix_candidates(gguf, &["token_embd.weight".into()])?;
    let lm_req = nvfp4_lm_head_mode(
        if mode == DenseQuantMode::Bf16 {
            DenseQuantMode::Fp8
        } else {
            mode
        },
        block_count + 8,
        cfg.vocab_size as usize,
    );
    let output_lm_head =
        upload_metal_linear_with_gguf(ctx, kernels, out_tok_mat, lm_req, false, false)?;

    let output_norm_v = load_f32_candidates(gguf, &["output_norm.weight".into()])?;
    let output_norm = ctx.upload_pod(&output_norm_v)?;

    let rope_freqs_v = try_load_f32_candidates(gguf, &["rope_freqs.weight".into()])?;

    let mut blocks = Vec::with_capacity(block_count);
    let mut max_q_dim = 1usize;
    let mut max_inter = assistant_hidden;
    let mut blk_vram = 0usize;

    for il in 0..block_count {
        let is_swa = swa_pattern.get(il).copied().unwrap_or(il + 1 < block_count);
        let head_dim = if is_swa { key_len_swa } else { key_len_full };
        let q_dim = num_heads * head_dim;
        max_q_dim = max_q_dim.max(q_dim);

        let attn_norm =
            ctx.upload_pod(&load_f32_candidates(gguf, &[format!("blk.{il}.attn_norm.weight")])?)?;
        let q_mat = load_matrix_candidates(gguf, &[format!("blk.{il}.attn_q.weight")])?.1;
        let wq = upload_metal_linear_with_gguf(ctx, kernels, q_mat, mode, false, true)?;
        let q_norm =
            ctx.upload_pod(&load_f32_candidates(gguf, &[format!("blk.{il}.attn_q_norm.weight")])?)?;
        let o_mat = load_matrix_candidates(gguf, &[format!("blk.{il}.attn_output.weight")])?.1;
        let wo = upload_metal_linear_with_gguf(ctx, kernels, o_mat, mode, false, true)?;
        let attn_post_norm = ctx.upload_pod(&load_f32_candidates(
            gguf,
            &[format!("blk.{il}.post_attention_norm.weight")],
        )?)?;
        let ffn_norm =
            ctx.upload_pod(&load_f32_candidates(gguf, &[format!("blk.{il}.ffn_norm.weight")])?)?;
        let g_mat = load_matrix_candidates(gguf, &[format!("blk.{il}.ffn_gate.weight")])?.1;
        let u_mat = load_matrix_candidates(gguf, &[format!("blk.{il}.ffn_up.weight")])?.1;
        max_inter = max_inter.max(g_mat.rows());
        let ffn_gate_up =
            upload_metal_gated_pair_with_gguf(ctx, kernels, g_mat, u_mat, mode, true)?;
        let d_mat = load_matrix_candidates(gguf, &[format!("blk.{il}.ffn_down.weight")])?.1;
        let ffn_down = upload_metal_linear_with_gguf(ctx, kernels, d_mat, mode, false, true)?;
        let ffn_post_norm = ctx.upload_pod(&load_f32_candidates(
            gguf,
            &[format!("blk.{il}.post_ffw_norm.weight")],
        )?)?;
        let out_scale = try_load_f32_candidates(
            gguf,
            &[format!("blk.{il}.layer_output_scale.weight")],
        )?
        .and_then(|v| v.first().copied())
        .unwrap_or(1.0);

        let half_d = (head_dim / 2).max(1);
        let (inv_freq, rotary_dim, rope_flags) = if is_swa {
            let inv: Vec<f32> = (0..half_d)
                .map(|i| 1.0f32 / rope_theta_swa.powf((2 * i) as f32 / (head_dim as f32)))
                .collect();
            (inv, head_dim, u32::from(cfg.rope_neox))
        } else {
            let freqs = rope_freqs_v.as_deref();
            let mut active_pairs = 0usize;
            let mut inv = vec![0.0f32; half_d];
            for (i, slot) in inv.iter_mut().enumerate() {
                let f = freqs.and_then(|arr| arr.get(i).copied()).unwrap_or(1.0);
                if f.is_finite() && f > 0.0 && f < 1e20 {
                    *slot = 1.0f32 / (rope_theta_full.powf((2 * i) as f32 / (head_dim as f32)) * f);
                    active_pairs = i + 1;
                }
            }
            let rot_dim = (active_pairs * 2).max(2).min(head_dim);
            let prop_flag = if rot_dim < head_dim { 8u32 } else { 0u32 };
            (inv, rot_dim, u32::from(cfg.rope_neox) | prop_flag)
        };
        let inv_freq_dev = ctx.upload_pod(&inv_freq)?;

        let (target_kv_layer_idx, target_kv_heads, eff_win) = if is_swa {
            (swa_kv_idx, swa_kv_heads, swa_window.min(tgt_swa_win.max(swa_window)))
        } else {
            (full_kv_idx, full_kv_heads, 0)
        };

        let gp_bytes = match &ffn_gate_up {
            MetalGatedPair::Bf16 { w, .. }
            | MetalGatedPair::Q4K { w, .. }
            | MetalGatedPair::Iq4Nl { w, .. }
            | MetalGatedPair::Iq4Xs { w, .. }
            | MetalGatedPair::Q5K { w, .. }
            | MetalGatedPair::Q6K { w, .. }
            | MetalGatedPair::Q8_0 { w, .. } => w.bytes,
            MetalGatedPair::Fp8 { w, scales, .. } => w.bytes + scales.bytes,
            MetalGatedPair::Nvfp4 {
                packed,
                scales,
                scale2,
                ..
            } => packed.bytes + scales.bytes + scale2.bytes,
            MetalGatedPair::Exl3 {
                gate_trellis,
                gate_suh,
                gate_svh,
                up_trellis,
                up_suh,
                up_svh,
                ..
            } => {
                gate_trellis.bytes
                    + gate_suh.bytes
                    + gate_svh.bytes
                    + up_trellis.bytes
                    + up_suh.bytes
                    + up_svh.bytes
            }
        };
        blk_vram += attn_norm.bytes
            + wq.byte_len()
            + q_norm.bytes
            + wo.byte_len()
            + attn_post_norm.bytes
            + ffn_norm.bytes
            + gp_bytes
            + ffn_down.byte_len()
            + ffn_post_norm.bytes
            + inv_freq_dev.bytes;

        blocks.push(Gemma4AssistantBlock {
            attn_norm,
            wq,
            q_norm,
            wo,
            attn_post_norm,
            ffn_norm,
            ffn_gate_up,
            ffn_down,
            ffn_post_norm,
            out_scale,
            inv_freq_dev,
            head_dim,
            rotary_dim,
            rope_flags,
            is_swa,
            target_kv_layer_idx,
            target_kv_heads,
            swa_window: eff_win,
        });
    }

    let emb_buf = ctx.alloc_zeroed(target_hidden * 2)?;
    let h_state = ctx.alloc_zeroed(assistant_hidden * 2)?;
    let h_normed = ctx.alloc_zeroed(assistant_hidden * 2)?;
    let branch_out = ctx.alloc_zeroed(assistant_hidden * 2)?;
    let q_buf = ctx.alloc_zeroed(max_q_dim * 2)?;
    let attn_out = ctx.alloc_zeroed(max_q_dim * 2)?;
    let ffn_h = ctx.alloc_zeroed(max_inter * 2)?;
    let h_next_buf = ctx.alloc_zeroed(target_hidden * 2)?;
    let tok_buf = ctx.alloc_zeroed((MAX_FUSED_MTP_STEPS + 1) * MTP_STRIDE_BYTES)?;
    let draft_scores = ctx.alloc_zeroed((MAX_FUSED_MTP_STEPS + 1) * MTP_STRIDE_BYTES)?;

    let total_vram_bytes = pre_proj_emb.byte_len()
        + pre_proj_h.byte_len()
        + post_proj.byte_len()
        + output_lm_head.byte_len()
        + output_norm.bytes
        + blk_vram
        + emb_buf.bytes
        + h_state.bytes
        + h_normed.bytes
        + branch_out.bytes
        + q_buf.bytes
        + attn_out.bytes
        + ffn_h.bytes
        + h_next_buf.bytes
        + tok_buf.bytes
        + draft_scores.bytes;

    let _ = bf16::ZERO;

    let state = Gemma4AssistantState {
        n_predict_layers,
        assistant_hidden,
        target_hidden,
        num_heads,
        rms_norm_eps,
        pre_proj_emb,
        pre_proj_h,
        post_proj,
        output_lm_head,
        output_norm,
        blocks,
        emb_buf,
        h_state,
        h_normed,
        branch_out,
        q_buf,
        attn_out,
        ffn_h,
        h_next_buf,
        tok_buf,
        draft_scores,
    };

    Ok(Some(MetalMtpEagleHead {
        kind: SpecHeadKind::Mtp,
        backend: MtpHeadBackend::Gemma4Assistant(Box::new(state)),
        total_vram_bytes,
    }))
}

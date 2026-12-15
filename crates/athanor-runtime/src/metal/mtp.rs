use crate::engine::RuntimeError;
use crate::metal::MetalKernels;
use crate::metal::forward::{
    METAL_TOPK_PARTS_CAP, MetalScratch, encode_gated_pair_prehad, encode_linear,
    encode_lm_head_topk_into_offset, push_metal_ffn_bufs, push_metal_linear_bufs, tg_1d,
};
use crate::metal::weights::{
    MetalFfnWeights, MetalLinear, MetalUnifiedWeights, materialize_matrix_bf16_if_exl3,
    upload_metal_gated_pair, upload_metal_linear,
};
use crate::qwen4::DenseQuantMode;
use crate::unified::kv_cache::UNIFIED_KV_PAGE_TOKENS;
use crate::unified::mtp::SpecHeadKind;
use crate::unified::weights::{DecodedMatrix, try_load_f32_candidates, try_load_matrix_candidates};
use athanor_ir::model::{ActivationKind, LayerKind, ModelConfig};
use athanor_quant::msl::{
    MslAttnParams, MslEmbedParams, MslNormParams, MslQkNormRopeParams, MslSoftcapParams,
};
use athanor_quant::{
    GgufArchive, MetalBuffer, MetalComputeEncoder, MetalContext, MtlSize, TensorSource,
};
use std::path::Path;

const MAX_FUSED_MTP_STEPS: usize = 7;
const MTP_STRIDE_BYTES: usize = 256;
const MTP_TOPK_SAMPLE: usize = 4;

/// Built-in Multi-Token Prediction (MTP) / EAGLE-3 single-layer speculative draft head
/// for `UnifiedMetalEngine`, supporting full single-layer self-attention (including Q-gate
/// and QK-norm + RoPE), EXL3 `turboderp/Qwen3.8-27B` `mtp.*`, and companion `MTP/*.gguf`.
pub struct MetalMtpEagleHead {
    pub kind: SpecHeadKind,
    pub enorm: Option<MetalBuffer>,
    pub hnorm: Option<MetalBuffer>,
    pub eh_proj: MetalLinear,
    pub attn_norm: MetalBuffer,
    pub q_proj: MetalLinear,
    pub q_gate_proj: Option<MetalLinear>,
    pub k_proj: MetalLinear,
    pub v_proj: MetalLinear,
    pub o_proj: MetalLinear,
    pub q_bias: Option<MetalBuffer>,
    pub k_bias: Option<MetalBuffer>,
    pub v_bias: Option<MetalBuffer>,
    pub q_norm: Option<MetalBuffer>,
    pub k_norm: Option<MetalBuffer>,
    pub inv_freq_dev: MetalBuffer,
    pub ffn_norm: MetalBuffer,
    pub ffn: MetalFfnWeights,
    pub final_norm: MetalBuffer,
    pub d2t: Option<Vec<i32>>,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_neox: bool,
    pub attn_scale: f32,
    pub emb_buf: MetalBuffer,
    pub cat_buf: MetalBuffer,
    pub h_state: MetalBuffer,
    pub h_normed: MetalBuffer,
    pub q_buf: MetalBuffer,
    pub q_gate_buf: MetalBuffer,
    pub k_buf: MetalBuffer,
    pub v_buf: MetalBuffer,
    pub attn_out: MetalBuffer,
    pub ffn_h: MetalBuffer,
    pub kv_page_table: MetalBuffer,
    pub k_pool: MetalBuffer,
    pub v_pool: MetalBuffer,
    pub tok_buf: MetalBuffer,
    pub draft_scores: MetalBuffer,
    pub total_vram_bytes: usize,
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
                    cfg.layer_kinds.get(l).copied().unwrap_or(LayerKind::FullAttention),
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

        Ok(Some(Self {
            kind,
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
            total_vram_bytes,
        }))
    }

    /// Loads an external companion `MTP/*.gguf` speculative head checkpoint.
    pub fn try_load_gguf_path(
        path: &Path,
        cfg: &ModelConfig,
        ctx: &MetalContext,
        kernels: &MetalKernels,
        mode: DenseQuantMode,
    ) -> Result<Option<Self>, RuntimeError> {
        let gguf = GgufArchive::open(path)?;
        Self::try_load(&gguf, cfg, ctx, kernels, mode)
    }

    /// Collects every device buffer owned by this MTP head for Metal residency pinning.
    pub fn push_residency_bufs<'a>(&'a self, bufs: &mut Vec<&'a MetalBuffer>) {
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
    pub fn map_draft_token(&self, draft_id: u32) -> u32 {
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

        // Pre-attention RMSNorm + single-layer self-attention (including Q-gate and QK-norm).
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

        let dense_epi = match cfg.activation {
            ActivationKind::SiLu => 2u32,
            ActivationKind::GeLuTanh | ActivationKind::GeLu => 3u32,
        };
        if let MetalFfnWeights::Dense { gate_up, down, .. } = &self.ffn {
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
                dense_epi,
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
        }

        let fin_p = MslNormParams {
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
        enc.set_bytes(4, &fin_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(1), tg_1d(256));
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
        let steps = k_draft.min(MAX_FUSED_MTP_STEPS);
        if steps == 0 {
            return Ok(Vec::new());
        }
        let hidden = cfg.hidden_size as usize;
        let vocab = cfg.vocab_size as usize;
        let n_parts = vocab.div_ceil(8).clamp(1, METAL_TOPK_PARTS_CAP);
        let softcap = cfg.final_logit_softcapping.unwrap_or(0.0);
        let topk = MTP_TOPK_SAMPLE.min(vocab).max(1);

        let score_to_conf = |scores: &[f32]| -> f32 {
            let s0 = scores[0];
            let mut denom = 1.0f32;
            for &s in scores.iter().skip(1) {
                if s.is_finite() && s > -1e30 {
                    denom += (s - s0).clamp(-30.0, 30.0).exp();
                }
            }
            (1.0f32 / denom).clamp(0.15, 0.99)
        };

        if self.d2t.is_none() {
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
                    encode_lm_head_topk_into_offset(
                        &mut enc,
                        kernels,
                        &weights.lm_head,
                        &scratch.x_norm,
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
                encode_lm_head_topk_into_offset(
                    &mut enc,
                    kernels,
                    &weights.lm_head,
                    &scratch.x_norm,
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

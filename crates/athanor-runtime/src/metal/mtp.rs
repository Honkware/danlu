use crate::engine::RuntimeError;
use crate::metal::forward::{
    METAL_TOPK_PARTS_CAP, MetalScratch, encode_gated_pair_prehad, encode_linear,
    encode_lm_head_topk_into_offset, tg_1d,
};
use crate::metal::weights::{
    MetalFfnWeights, MetalLinear, MetalUnifiedWeights, upload_metal_gated_pair,
    upload_metal_linear,
};
use crate::metal::MetalKernels;
use crate::qwen4::DenseQuantMode;
use crate::unified::mtp::SpecHeadKind;
use crate::unified::weights::{DecodedMatrix, try_load_f32_candidates, try_load_matrix_candidates};
use athanor_ir::model::{ActivationKind, ModelConfig};
use athanor_quant::msl::{MslEmbedParams, MslNormParams};
use athanor_quant::{MetalBuffer, MetalComputeEncoder, MetalContext, MtlSize, TensorSource};

const MAX_FUSED_MTP_STEPS: usize = 7;
const MTP_STRIDE_BYTES: usize = 256;

/// Built-in Multi-Token Prediction (MTP) / EAGLE-3 single-layer speculative draft head
/// for `UnifiedMetalEngine`. Shares the target `embed_bf16` and `lm_head` with zero extra MSL kernels.
pub struct MetalMtpEagleHead {
    pub kind: SpecHeadKind,
    pub enorm: Option<MetalBuffer>,
    pub hnorm: Option<MetalBuffer>,
    pub eh_proj: MetalLinear,
    pub attn_norm: MetalBuffer,
    pub q_proj: MetalLinear,
    pub k_proj: MetalLinear,
    pub v_proj: MetalLinear,
    pub o_proj: MetalLinear,
    pub ffn_norm: MetalBuffer,
    pub ffn: MetalFfnWeights,
    pub final_norm: MetalBuffer,
    pub d2t: Option<Vec<i32>>,
    pub emb_buf: MetalBuffer,
    pub cat_buf: MetalBuffer,
    pub h_state: MetalBuffer,
    pub h_normed: MetalBuffer,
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
        let eh_cands = [
            "mtp.fc.weight".to_string(),
            "model.mtp.fc.weight".to_string(),
            "mtp.layers.0.eh_proj.weight".to_string(),
            "model.mtp.layers.0.eh_proj.weight".to_string(),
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

        let prefixes: &[&str] = if is_eagle3 {
            &["midlayer"]
        } else {
            &["mtp.layers.0", "model.mtp.layers.0", "mtp"]
        };

        let find_mat = |suffix: &str| -> Result<Option<DecodedMatrix>, RuntimeError> {
            let cands: Vec<String> = prefixes.iter().map(|p| format!("{p}.{suffix}")).collect();
            Ok(try_load_matrix_candidates(source, &cands)?.map(|(_, m)| m))
        };
        let find_f32 = |suffixes: &[&str]| -> Result<Option<Vec<f32>>, RuntimeError> {
            let mut cands = Vec::new();
            for p in prefixes {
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
            find_mat("self_attn.q_proj.weight")?,
            find_mat("self_attn.k_proj.weight")?,
            find_mat("self_attn.v_proj.weight")?,
            find_mat("self_attn.o_proj.weight")?,
        ) else {
            return Ok(None);
        };
        let (Some(gate_m), Some(up_m), Some(down_m)) = (
            find_mat("mlp.gate_proj.weight")?,
            find_mat("mlp.up_proj.weight")?,
            find_mat("mlp.down_proj.weight")?,
        ) else {
            return Ok(None);
        };

        let eh_proj = upload_metal_linear(ctx, kernels, eh_mat, mode, true)?;
        let q_proj = upload_metal_linear(ctx, kernels, q_m, mode, true)?;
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
        let attn_norm_v = find_f32(&["input_layernorm.weight"])?.unwrap_or_else(|| ones.clone());
        let ffn_norm_v =
            find_f32(&["post_attention_layernorm.weight"])?.unwrap_or_else(|| ones.clone());
        let final_norm_v =
            find_f32(&["shared_head.norm.weight", "norm.weight"])?.unwrap_or(ones);

        let attn_norm = ctx.upload_pod(&attn_norm_v)?;
        let ffn_norm = ctx.upload_pod(&ffn_norm_v)?;
        let final_norm = ctx.upload_pod(&final_norm_v)?;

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
        let tok_buf = ctx.alloc_zeroed((MAX_FUSED_MTP_STEPS + 1) * MTP_STRIDE_BYTES)?;
        let draft_scores = ctx.alloc_zeroed((MAX_FUSED_MTP_STEPS + 1) * MTP_STRIDE_BYTES)?;

        let total_vram_bytes = eh_proj.byte_len()
            + q_proj.byte_len()
            + k_proj.byte_len()
            + v_proj.byte_len()
            + o_proj.byte_len()
            + ffn.byte_len()
            + attn_norm.bytes
            + ffn_norm.bytes
            + final_norm.bytes
            + enorm.as_ref().map_or(0, |b| b.bytes)
            + hnorm.as_ref().map_or(0, |b| b.bytes)
            + emb_buf.bytes
            + cat_buf.bytes
            + h_state.bytes
            + h_normed.bytes
            + tok_buf.bytes
            + draft_scores.bytes;

        Ok(Some(Self {
            kind,
            enorm,
            hnorm,
            eh_proj,
            attn_norm,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            ffn_norm,
            ffn,
            final_norm,
            d2t,
            emb_buf,
            cat_buf,
            h_state,
            h_normed,
            tok_buf,
            draft_scores,
            total_vram_bytes,
        }))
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
        enc.set_buffer(1, &self.ffn_norm, 0);
        enc.set_buffer(2, &self.h_normed, 0);
        enc.set_bytes(3, &norm_p);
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
                &scratch.ffn_h,
                1,
                dense_epi,
            );
            encode_linear(
                enc,
                kernels,
                &scratch.dummy,
                scratch.exl3_refs(),
                down,
                &scratch.ffn_h,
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
        let steps = k_draft.min(MAX_FUSED_MTP_STEPS);
        if steps == 0 {
            return Ok(Vec::new());
        }
        let hidden = cfg.hidden_size as usize;
        let vocab = cfg.vocab_size as usize;
        let n_parts = vocab.div_ceil(8).clamp(1, METAL_TOPK_PARTS_CAP);
        let softcap = cfg.final_logit_softcapping.unwrap_or(0.0);

        if self.d2t.is_none() {
            self.tok_buf.write_pod(0, &[prev_tok])?;
            let mut cmd = ctx.command_buffer()?;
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
                        1,
                        softcap,
                    )?;
                }
                enc.end();
            }
            cmd.commit_and_wait()?;

            let stride_u32 = MTP_STRIDE_BYTES / 4;
            let mut raw = vec![0u32; (steps + 1) * stride_u32];
            self.tok_buf.read_pod(0, &mut raw)?;
            let mut draft = Vec::with_capacity(steps);
            for i in 0..steps {
                draft.push(raw[(i + 1) * stride_u32]);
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
            let mut cmd = ctx.command_buffer()?;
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
                    1,
                    softcap,
                )?;
                enc.end();
            }
            cmd.commit_and_wait()?;

            let mut top1 = [0u32; 1];
            scratch.lm_topk_out_ids.read_pod(0, &mut top1)?;
            let mapped = self.map_draft_token(top1[0]);
            draft.push(mapped);
            cur_tok = mapped;
        }
        Ok(draft)
    }
}

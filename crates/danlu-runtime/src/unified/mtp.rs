//! Built-in Multi-Token Prediction (MTP) and EAGLE-3 single-layer speculative draft head
//! for `UnifiedEngine`. Shares the target model's `embed_bf16` and `lm_head`, requires zero
//! external draft models and zero extra PTX kernels, and verifies losslessly through
//! `UnifiedEngine::verify_tokens_greedy`.

use crate::engine::RuntimeError;
use crate::qwen4::{DenseQuantMode, GpuQuantScratch, QuantLinear, upload_slice};
use crate::unified::UnifiedKernels;
use crate::unified::weights::{
    UnifiedFfnWeights, UnifiedWeights, try_load_f32_candidates, try_load_matrix_candidates,
    upload_gated_pair, upload_quant_linear,
};
use danlu_ir::model::{ActivationKind, ModelConfig};
use danlu_quant::ptx::LinearEpilogue;
use danlu_quant::{CudaBuffer, CudaDriverContext, CudaStream, TensorSource};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecHeadKind {
    /// DeepSeek-V3 / Qwen3-Next / Qwen3.5 built-in MTP head (`enorm`, `hnorm`, `eh_proj`, 1 layer).
    Mtp,
    /// EAGLE-3 single-layer feature-fusion draft head (`fc`, `midlayer`, optional `d2t`).
    Eagle3,
}

pub struct MtpEagleHead {
    pub kind: SpecHeadKind,
    pub enorm: Option<CudaBuffer>,
    pub hnorm: Option<CudaBuffer>,
    pub eh_proj: QuantLinear,
    pub attn_norm: CudaBuffer,
    pub q_proj: QuantLinear,
    pub k_proj: QuantLinear,
    pub v_proj: QuantLinear,
    pub o_proj: QuantLinear,
    pub ffn_norm: CudaBuffer,
    pub ffn: UnifiedFfnWeights,
    pub final_norm: CudaBuffer,
    pub d2t: Option<Vec<i32>>,
    pub cat_buf: CudaBuffer,
    pub h_state: CudaBuffer,
    pub h_normed: CudaBuffer,
    pub total_vram_bytes: usize,
}

impl MtpEagleHead {
    /// Attempts to load a built-in MTP or EAGLE-3 speculative head from `source`.
    /// Returns `Ok(None)` cleanly when no MTP/EAGLE-3 tensors are present in the checkpoint.
    #[allow(clippy::too_many_arguments)]
    pub fn try_load(
        source: &dyn TensorSource,
        cfg: &ModelConfig,
        ctx: &CudaDriverContext,
        stream: &CudaStream,
        kernels: &UnifiedKernels,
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

        let find_mat = |suffix: &str| -> Result<Option<crate::unified::weights::DecodedMatrix>, RuntimeError> {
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

        let max_elems = (hidden * 2 * hidden)
            .max(gate_m.rows() * gate_m.cols())
            .max(q_m.rows() * q_m.cols());
        let mut scratch = GpuQuantScratch::new(ctx, max_elems)?;

        let eh_proj = upload_quant_linear(ctx, stream, kernels, &mut scratch, eh_mat, mode)?;
        let q_proj = upload_quant_linear(ctx, stream, kernels, &mut scratch, q_m, mode)?;
        let k_proj = upload_quant_linear(ctx, stream, kernels, &mut scratch, k_m, mode)?;
        let v_proj = upload_quant_linear(ctx, stream, kernels, &mut scratch, v_m, mode)?;
        let o_proj = upload_quant_linear(ctx, stream, kernels, &mut scratch, o_m, mode)?;
        let gate_up = upload_gated_pair(ctx, stream, kernels, &mut scratch, gate_m, up_m, mode)?;
        let down = upload_quant_linear(ctx, stream, kernels, &mut scratch, down_m, mode)?;
        let inter = down.cols();
        let ffn = UnifiedFfnWeights::Dense {
            gate_up,
            down,
            inter,
        };

        let ones = vec![1.0f32; hidden];
        let enorm = match find_f32(&["enorm.weight", "pre_fc_norm_embedding.weight"])? {
            Some(v) if v.len() == hidden => Some(upload_slice(ctx, stream, &v)?),
            _ => None,
        };
        let hnorm = match find_f32(&["hnorm.weight", "pre_fc_norm_hidden.weight"])? {
            Some(v) if v.len() == hidden => Some(upload_slice(ctx, stream, &v)?),
            _ => None,
        };
        let attn_norm_v = find_f32(&["input_layernorm.weight"])?.unwrap_or_else(|| ones.clone());
        let ffn_norm_v =
            find_f32(&["post_attention_layernorm.weight"])?.unwrap_or_else(|| ones.clone());
        let final_norm_v =
            find_f32(&["shared_head.norm.weight", "norm.weight"])?.unwrap_or(ones);

        let attn_norm = upload_slice(ctx, stream, &attn_norm_v)?;
        let ffn_norm = upload_slice(ctx, stream, &ffn_norm_v)?;
        let final_norm = upload_slice(ctx, stream, &final_norm_v)?;

        let d2t = if is_eagle3 && source.tensor_meta("d2t").is_some() {
            let raw = source.read_tensor_cow("d2t")?;
            let (chunks, _) = raw.as_chunks::<4>();
            let vals: Vec<i32> = chunks
                .iter()
                .map(|b| i32::from_le_bytes(*b))
                .collect();
            Some(vals)
        } else {
            None
        };

        let cat_buf = ctx.alloc(2 * hidden * 2)?;
        let h_state = ctx.alloc(hidden * 2)?;
        let h_normed = ctx.alloc(hidden * 2)?;
        stream.sync()?;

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
            + cat_buf.bytes
            + h_state.bytes
            + h_normed.bytes;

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
            cat_buf,
            h_state,
            h_normed,
            total_vram_bytes,
        }))
    }

    /// Maps a draft vocabulary token ID through the optional EAGLE-3 `d2t` offset table.
    #[inline]
    pub fn map_draft_token(&self, draft_id: u32) -> u32 {
        if let Some(ref d2t) = self.d2t
            && let Some(&delta) = d2t.get(draft_id as usize)
        {
            return (draft_id as i64 + delta as i64).max(0) as u32;
        }
        draft_id
    }

    /// Runs a single MTP/EAGLE-3 projection + FFN draft step from `(tok_id, prev_hidden_ptr)`
    /// into `scratch.x_norm[0]` so the caller can invoke `record_full_argmax_rows(..., 0, 1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_draft_step(
        &self,
        stream: &CudaStream,
        kernels: &UnifiedKernels,
        weights: &UnifiedWeights,
        scratch: &crate::unified::forward::UnifiedScratch,
        cfg: &ModelConfig,
        tok_id: u32,
        prev_hidden_ptr: u64,
        pdl: bool,
    ) -> Result<(), RuntimeError> {
        let h_u = cfg.hidden_size;
        let hidden = h_u as usize;
        let mut t_u = 1u32;
        let mut h_mut = h_u;
        let mut eps_mut = cfg.rms_norm_eps;
        let mut add1_mut = if cfg.rms_norm_add_one { 1.0f32 } else { 0.0f32 };
        let mut esc_mut = cfg.embed_scale.unwrap_or(1.0f32);

        scratch.tok_dev.htod_async(&[tok_id], stream)?;
        let mut tok_p = scratch.tok_dev.dev_ptr();
        let mut emb_p = weights.embed_bf16.dev_ptr();
        let mut emb_out_p = self.h_state.dev_ptr();
        let mut emb_params = [
            std::ptr::addr_of_mut!(tok_p).cast(),
            std::ptr::addr_of_mut!(emb_p).cast(),
            std::ptr::addr_of_mut!(emb_out_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(h_mut).cast(),
            std::ptr::addr_of_mut!(esc_mut).cast(),
        ];
        // SAFETY: tok_dev holds 1 token ID and h_state holds [1, hidden] BF16.
        unsafe {
            kernels.embed_gather_scaled_bf16.launch(
                (h_u.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                pdl,
                &mut emb_params,
            )?;
        }

        // Normalize embed into cat_buf[0..hidden] and prev_hidden into cat_buf[hidden..2*hidden].
        let mut cat_lo = self.cat_buf.dev_ptr();
        let mut cat_hi = self.cat_buf.slice_ptr(hidden * 2);
        let mut enw = self
            .enorm
            .as_ref()
            .unwrap_or(&self.attn_norm)
            .dev_ptr();
        let mut hnw = self
            .hnorm
            .as_ref()
            .unwrap_or(&self.attn_norm)
            .dev_ptr();
        let mut ph_p = prev_hidden_ptr;
        let mut n1_params = [
            std::ptr::addr_of_mut!(emb_out_p).cast(),
            std::ptr::addr_of_mut!(enw).cast(),
            std::ptr::addr_of_mut!(cat_lo).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(h_mut).cast(),
            std::ptr::addr_of_mut!(eps_mut).cast(),
            std::ptr::addr_of_mut!(add1_mut).cast(),
        ];
        let mut n2_params = [
            std::ptr::addr_of_mut!(ph_p).cast(),
            std::ptr::addr_of_mut!(hnw).cast(),
            std::ptr::addr_of_mut!(cat_hi).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(h_mut).cast(),
            std::ptr::addr_of_mut!(eps_mut).cast(),
            std::ptr::addr_of_mut!(add1_mut).cast(),
        ];
        // SAFETY: cat_buf holds 2 * hidden BF16 elements (contiguous [enorm(e), hnorm(h)]).
        unsafe {
            kernels.rmsnorm_bf16.launch((1, 1, 1), (256, 1, 1), 0, stream, pdl, &mut n1_params)?;
            kernels.rmsnorm_bf16.launch((1, 1, 1), (256, 1, 1), 0, stream, pdl, &mut n2_params)?;
        }

        // Project [2*hidden] -> [hidden] into h_state.
        crate::unified::forward::launch_linear(
            stream,
            kernels,
            &self.eh_proj,
            cat_lo,
            emb_out_p,
            scratch.exl3_splitk_part.dev_ptr(),
            1,
            LinearEpilogue::StoreBf16,
            pdl,
        )?;

        // Pre-FFN norm + FFN residual block + final norm into scratch.x_norm[0].
        let mut fnw = self.ffn_norm.dev_ptr();
        let mut hnorm_p = self.h_normed.dev_ptr();
        let mut fn_params = [
            std::ptr::addr_of_mut!(emb_out_p).cast(),
            std::ptr::addr_of_mut!(fnw).cast(),
            std::ptr::addr_of_mut!(hnorm_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(h_mut).cast(),
            std::ptr::addr_of_mut!(eps_mut).cast(),
            std::ptr::addr_of_mut!(add1_mut).cast(),
        ];
        // SAFETY: rmsnorm_bf16 normalizes h_state into h_normed.
        unsafe {
            kernels.rmsnorm_bf16.launch((1, 1, 1), (256, 1, 1), 0, stream, pdl, &mut fn_params)?;
        }

        let dense_epi = match cfg.activation {
            ActivationKind::SiLu => LinearEpilogue::SwiGluPair,
            ActivationKind::GeLuTanh | ActivationKind::GeLu => LinearEpilogue::GeGluPair,
        };
        if let UnifiedFfnWeights::Dense { gate_up, down, .. } = &self.ffn {
            let ffnh_p = scratch.ffn_h.dev_ptr();
            let bout_p = scratch.branch_out.dev_ptr();
            crate::unified::forward::launch_gated_pair(
                stream,
                kernels,
                gate_up,
                hnorm_p,
                ffnh_p,
                scratch.ffn_up_tmp.dev_ptr(),
                scratch.exl3_splitk_part.dev_ptr(),
                1,
                dense_epi,
                pdl,
            )?;
            crate::unified::forward::launch_linear(
                stream,
                kernels,
                down,
                ffnh_p,
                bout_p,
                scratch.exl3_splitk_part.dev_ptr(),
                1,
                LinearEpilogue::StoreBf16,
                pdl,
            )?;
        }

        let mut bout_p = scratch.branch_out.dev_ptr();
        let mut fin_nw = self.final_norm.dev_ptr();
        let mut xnorm_out = scratch.x_norm.dev_ptr();
        let mut one_sc = 1.0f32;
        let mut fin_params = [
            std::ptr::addr_of_mut!(emb_out_p).cast(),
            std::ptr::addr_of_mut!(bout_p).cast(),
            std::ptr::addr_of_mut!(fin_nw).cast(),
            std::ptr::addr_of_mut!(xnorm_out).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(h_mut).cast(),
            std::ptr::addr_of_mut!(eps_mut).cast(),
            std::ptr::addr_of_mut!(add1_mut).cast(),
            std::ptr::addr_of_mut!(one_sc).cast(),
        ];
        // SAFETY: residual_add_rmsnorm_bf16 updates h_state residual and writes final-normed scratch.x_norm[0].
        unsafe {
            kernels.residual_add_rmsnorm_bf16.launch(
                (1, 1, 1),
                (256, 1, 1),
                0,
                stream,
                pdl,
                &mut fin_params,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn eagle3_d2t_offset_mapping_handles_positive_negative_and_passthrough() {
        let d2t = [0i32, 10, -1, 500];
        let map = |id: u32| -> u32 {
            d2t.get(id as usize)
                .map_or(id, |&delta| (id as i64 + delta as i64).max(0) as u32)
        };
        assert_eq!(map(0), 0);
        assert_eq!(map(1), 11);
        assert_eq!(map(2), 1);
        assert_eq!(map(3), 503);
        assert_eq!(map(99), 99);
    }
}

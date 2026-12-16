use crate::backend::layer_candidates;
use crate::engine::RuntimeError;
use crate::metal::MetalKernels;
use crate::metal::forward::{
    Exl3ScratchRefs, encode_gated_pair, encode_linear, encode_lm_head_logits,
    encode_lm_head_topk_with_rot, lm_head_linear_supports_fused_topk, push_metal_gated_pair_bufs,
    push_metal_linear_bufs, tg_1d,
};
use crate::metal::weights::{
    MetalGatedPair, MetalLinear, upload_metal_gated_pair_with_gguf, upload_metal_linear_with_gguf,
};
use crate::qwen4::DenseQuantMode;
use crate::unified::weights::{
    load_f32_candidates, load_matrix_candidates, try_load_f32_candidates,
    try_load_matrix_candidates,
};
use athanor_ir::model::ModelConfig;
use athanor_quant::msl::{MslNormParams, build_msl_qwen4_module};
use athanor_quant::{
    GgufArchive, MetalBuffer, MetalContext, MetalLibrary, MetalPipeline, MtlSize, QuantError,
    SafetensorsArchive, TensorSource,
};
use half::bf16;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const METAL_DFLASH_KV_CAP: usize = 4096;
pub const METAL_DFLASH_TOPK_PARTS_CAP: usize = 216;
pub const METAL_DFLASH_DEFAULT_BLOCK_SIZE: usize = 16;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MetalDFlashSourcePaths {
    Gguf(PathBuf),
    Safetensors {
        config_path: PathBuf,
        weights_path: PathBuf,
    },
}

pub struct MetalDFlash2DynConvWeights {
    pub base_kernel_bf16: Vec<u16>,
    pub base_kernel_buf: MetalBuffer,
    pub kernel_proj: MetalLinear,
}

impl MetalDFlash2DynConvWeights {
    pub fn byte_len(&self) -> usize {
        self.base_kernel_bf16.len() * 2 + self.base_kernel_buf.bytes + self.kernel_proj.byte_len()
    }

    pub fn push_residency_bufs<'a>(&'a self, out: &mut Vec<&'a MetalBuffer>) {
        out.push(&self.base_kernel_buf);
        push_metal_linear_bufs(&self.kernel_proj, out);
    }
}

pub struct MetalDFlash2LayerWeights {
    pub input_layernorm: MetalBuffer,
    pub post_attention_layernorm: MetalBuffer,
    pub attn_conv: Option<MetalDFlash2DynConvWeights>,
    pub mlp_conv: Option<MetalDFlash2DynConvWeights>,
    pub q_proj: MetalLinear,
    pub k_proj: MetalLinear,
    pub v_proj: MetalLinear,
    pub o_proj: MetalLinear,
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub q_bias_buf: Option<MetalBuffer>,
    pub k_bias_buf: Option<MetalBuffer>,
    pub v_bias_buf: Option<MetalBuffer>,
    pub q_norm_buf: Option<MetalBuffer>,
    pub k_norm_buf: Option<MetalBuffer>,
    pub mlp_gate_up: MetalGatedPair,
    pub mlp_down: MetalLinear,
}

impl MetalDFlash2LayerWeights {
    pub fn byte_len(&self) -> usize {
        self.input_layernorm.bytes
            + self.post_attention_layernorm.bytes
            + self.attn_conv.as_ref().map_or(0, |c| c.byte_len())
            + self.mlp_conv.as_ref().map_or(0, |c| c.byte_len())
            + self.q_proj.byte_len()
            + self.k_proj.byte_len()
            + self.v_proj.byte_len()
            + self.o_proj.byte_len()
            + self.q_bias_buf.as_ref().map_or(0, |b| b.bytes)
            + self.k_bias_buf.as_ref().map_or(0, |b| b.bytes)
            + self.v_bias_buf.as_ref().map_or(0, |b| b.bytes)
            + self.q_norm_buf.as_ref().map_or(0, |b| b.bytes)
            + self.k_norm_buf.as_ref().map_or(0, |b| b.bytes)
            + self.mlp_gate_up.byte_len()
            + self.mlp_down.byte_len()
    }

    pub fn push_residency_bufs<'a>(&'a self, out: &mut Vec<&'a MetalBuffer>) {
        out.push(&self.input_layernorm);
        out.push(&self.post_attention_layernorm);
        if let Some(c) = &self.attn_conv {
            c.push_residency_bufs(out);
        }
        if let Some(c) = &self.mlp_conv {
            c.push_residency_bufs(out);
        }
        push_metal_linear_bufs(&self.q_proj, out);
        push_metal_linear_bufs(&self.k_proj, out);
        push_metal_linear_bufs(&self.v_proj, out);
        push_metal_linear_bufs(&self.o_proj, out);
        for b in [
            &self.q_bias_buf,
            &self.k_bias_buf,
            &self.v_bias_buf,
            &self.q_norm_buf,
            &self.k_norm_buf,
        ]
        .into_iter()
        .flatten()
        {
            out.push(b);
        }
        push_metal_gated_pair_bufs(&self.mlp_gate_up, out);
        push_metal_linear_bufs(&self.mlp_down, out);
    }
}

pub struct MetalDFlash2SelectorWeights {
    pub hidden_projection: MetalLinear,
    pub pred_codebook_bf16: Vec<u16>,
    pub succ_codebook_bf16: Vec<u16>,
    pub rank: usize,
    pub top_k: usize,
}

impl MetalDFlash2SelectorWeights {
    pub fn byte_len(&self) -> usize {
        self.hidden_projection.byte_len()
            + (self.pred_codebook_bf16.len() + self.succ_codebook_bf16.len()) * 2
    }

    pub fn push_residency_bufs<'a>(&'a self, out: &mut Vec<&'a MetalBuffer>) {
        push_metal_linear_bufs(&self.hidden_projection, out);
    }
}

pub struct MetalDFlash2DraftOutput {
    pub tokens: Vec<u32>,
    pub confidences: Vec<f32>,
}

struct MetalDFlash2Scratch {
    dummy: MetalBuffer,
    exl3_x_rot: MetalBuffer,
    exl3_x_rot_b: MetalBuffer,
    exl3_part_a: MetalBuffer,
    exl3_part_b: MetalBuffer,
    taps_in: MetalBuffer,
    x_res: MetalBuffer,
    x_res_f32: MetalBuffer,
    x_norm: MetalBuffer,
    x_prep: MetalBuffer,
    q_buf: MetalBuffer,
    k_buf: MetalBuffer,
    v_buf: MetalBuffer,
    attn_out: MetalBuffer,
    attn_proj: MetalBuffer,
    mlp_mid: MetalBuffer,
    delta_conv: MetalBuffer,
    final_h: MetalBuffer,
    selector_h: MetalBuffer,
    topk_part_scores: MetalBuffer,
    topk_part_ids: MetalBuffer,
    topk_out_scores: MetalBuffer,
    topk_out_ids: MetalBuffer,
    logits_fallback: Option<MetalBuffer>,
    logits_fallback_vocab: usize,
}

impl MetalDFlash2Scratch {
    #[allow(clippy::too_many_arguments)]
    fn allocate(
        ctx: &MetalContext,
        hidden: usize,
        inter: usize,
        n_taps: usize,
        q_dim: usize,
        kv_dim: usize,
        conv_out_rows: usize,
        block_size: usize,
        max_ctx_batch: usize,
        selector_rank: usize,
        selector_top_k: usize,
    ) -> Result<Self, RuntimeError> {
        let max_t = max_ctx_batch.max(block_size).max(1);
        let max_cols = (n_taps * hidden).max(hidden).max(inter).max(q_dim).max(256);
        let max_rows = max_cols.max(conv_out_rows).max(selector_rank).max(256);
        let topk_cap = selector_top_k.max(16);
        let n_slots = block_size.saturating_sub(1).max(1);
        Ok(Self {
            dummy: ctx.alloc_zeroed(4096)?,
            exl3_x_rot: ctx.alloc_zeroed(max_t * max_cols * 2)?,
            exl3_x_rot_b: ctx.alloc_zeroed(max_t * max_cols * 2)?,
            exl3_part_a: ctx.alloc_zeroed(max_t * max_rows * 4)?,
            exl3_part_b: ctx.alloc_zeroed(max_t * max_rows * 4)?,
            taps_in: ctx.alloc_zeroed(max_t * n_taps.max(1) * hidden * 2)?,
            x_res: ctx.alloc_zeroed(max_t * hidden * 2)?,
            x_res_f32: ctx.alloc_zeroed(block_size.max(1) * hidden * 4)?,
            x_norm: ctx.alloc_zeroed(max_t * hidden * 2)?,
            x_prep: ctx.alloc_zeroed(max_t * hidden * 2)?,
            q_buf: ctx.alloc_zeroed(block_size * q_dim.max(hidden) * 2)?,
            k_buf: ctx.alloc_zeroed(max_t * kv_dim.max(hidden) * 2)?,
            v_buf: ctx.alloc_zeroed(max_t * kv_dim.max(hidden) * 2)?,
            attn_out: ctx.alloc_zeroed(block_size * q_dim.max(hidden) * 2)?,
            attn_proj: ctx.alloc_zeroed(block_size * hidden * 2)?,
            mlp_mid: ctx.alloc_zeroed(block_size * inter.max(hidden) * 2)?,
            delta_conv: ctx.alloc_zeroed(block_size * conv_out_rows.max(16) * 2)?,
            final_h: ctx.alloc_zeroed(block_size * hidden * 2)?,
            selector_h: ctx.alloc_zeroed(n_slots * selector_rank.max(16) * 2)?,
            topk_part_scores: ctx.alloc_zeroed(n_slots * METAL_DFLASH_TOPK_PARTS_CAP * 16 * 4)?,
            topk_part_ids: ctx.alloc_zeroed(n_slots * METAL_DFLASH_TOPK_PARTS_CAP * 16 * 4)?,
            topk_out_scores: ctx.alloc_zeroed(n_slots * topk_cap * 4)?,
            topk_out_ids: ctx.alloc_zeroed(n_slots * topk_cap * 4)?,
            logits_fallback: None,
            logits_fallback_vocab: 0,
        })
    }

    fn exl3_refs(&self) -> Exl3ScratchRefs<'_> {
        Exl3ScratchRefs {
            x_rot: &self.exl3_x_rot,
            x_rot_b: &self.exl3_x_rot_b,
            part_a: &self.exl3_part_a,
            part_b: &self.exl3_part_b,
        }
    }

    fn ensure_logits_fallback(
        &mut self,
        ctx: &MetalContext,
        n_slots: usize,
        vocab: usize,
    ) -> Result<(), RuntimeError> {
        let need_elems = n_slots * vocab;
        if self.logits_fallback.is_none() || self.logits_fallback_vocab < need_elems {
            self.logits_fallback = Some(ctx.alloc_zeroed(need_elems * 4)?);
            self.logits_fallback_vocab = need_elems;
        }
        Ok(())
    }

    fn byte_len(&self) -> usize {
        self.dummy.bytes
            + self.exl3_x_rot.bytes
            + self.exl3_x_rot_b.bytes
            + self.exl3_part_a.bytes
            + self.exl3_part_b.bytes
            + self.taps_in.bytes
            + self.x_res.bytes
            + self.x_res_f32.bytes
            + self.x_norm.bytes
            + self.x_prep.bytes
            + self.q_buf.bytes
            + self.k_buf.bytes
            + self.v_buf.bytes
            + self.attn_out.bytes
            + self.attn_proj.bytes
            + self.mlp_mid.bytes
            + self.delta_conv.bytes
            + self.final_h.bytes
            + self.selector_h.bytes
            + self.topk_part_scores.bytes
            + self.topk_part_ids.bytes
            + self.topk_out_scores.bytes
            + self.topk_out_ids.bytes
            + self.logits_fallback.as_ref().map_or(0, |b| b.bytes)
    }

    fn push_residency_bufs<'a>(&'a self, out: &mut Vec<&'a MetalBuffer>) {
        out.push(&self.dummy);
        out.push(&self.exl3_x_rot);
        out.push(&self.exl3_x_rot_b);
        out.push(&self.exl3_part_a);
        out.push(&self.exl3_part_b);
        out.push(&self.taps_in);
        out.push(&self.x_res);
        out.push(&self.x_res_f32);
        out.push(&self.x_norm);
        out.push(&self.x_prep);
        out.push(&self.q_buf);
        out.push(&self.k_buf);
        out.push(&self.v_buf);
        out.push(&self.attn_out);
        out.push(&self.attn_proj);
        out.push(&self.mlp_mid);
        out.push(&self.delta_conv);
        out.push(&self.final_h);
        out.push(&self.selector_h);
        out.push(&self.topk_part_scores);
        out.push(&self.topk_part_ids);
        out.push(&self.topk_out_scores);
        out.push(&self.topk_out_ids);
        if let Some(b) = &self.logits_fallback {
            out.push(b);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MslQwen4DflashEmbedParams {
    blk: u32,
    h_dim: u32,
    anchor_token: u32,
    mask_token_id: u32,
    vocab_size: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MslQwen4DflashDynConvParams {
    blk: u32,
    h_dim: u32,
    group_size: u32,
    side: u32,
    has_acc: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MslQwen4DflashQkNormRopeParams {
    t_count: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos_base: u32,
    dst_kv_offset: u32,
    rms_eps: f32,
    has_q: u32,
    has_q_bias: u32,
    has_k_bias: u32,
    has_v_bias: u32,
    has_q_norm: u32,
    has_k_norm: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MslQwen4DflashSwaAttnParams {
    ctx_len: u32,
    blk: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    window: u32,
    is_causal: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MslQwen4DflashResAddParams {
    n_elems: u32,
    _pad0: u32,
}

struct MetalDFlash2Kernels {
    _lib: Arc<MetalLibrary>,
    embed_assemble_bf16: MetalPipeline,
    grouped_dyn_conv_bf16: MetalPipeline,
    qk_norm_rope_kv_bf16: MetalPipeline,
    block_swa_attn_bf16: MetalPipeline,
    res_add_bf16: MetalPipeline,
    tap_scatter_bf16: MetalPipeline,
}

impl MetalDFlash2Kernels {
    fn compile_and_load(ctx: &Arc<MetalContext>) -> Result<Self, QuantError> {
        let lib = ctx.compile_library(&build_msl_qwen4_module())?;
        Ok(Self {
            embed_assemble_bf16: lib.pipeline("qwen4_dflash_embed_assemble_bf16")?,
            grouped_dyn_conv_bf16: lib.pipeline("qwen4_dflash_grouped_dyn_conv_bf16")?,
            qk_norm_rope_kv_bf16: lib.pipeline("qwen4_dflash_qk_norm_rope_kv_bf16")?,
            block_swa_attn_bf16: lib.pipeline("qwen4_dflash_block_swa_attn_bf16")?,
            res_add_bf16: lib.pipeline("qwen4_dflash_res_add_bf16")?,
            tap_scatter_bf16: lib.pipeline("qwen4_tap_scatter_bf16")?,
            _lib: lib,
        })
    }
}

pub struct MetalDFlash2Module {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub inter_size: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub window: usize,
    pub is_causal: bool,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub group_size: usize,
    pub selector_top_k: usize,
    pub vocab_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub fc: MetalLinear,
    pub hidden_norm: MetalBuffer,
    pub final_norm: MetalBuffer,
    pub selector: Option<MetalDFlash2SelectorWeights>,
    pub layers: Vec<MetalDFlash2LayerWeights>,
    inv_freq_gpu: MetalBuffer,
    ctx_k_gpu: Vec<MetalBuffer>,
    ctx_v_gpu: Vec<MetalBuffer>,
    pub kv_len: usize,
    max_ctx_batch: usize,
    df_kernels: MetalDFlash2Kernels,
    scratch: MetalDFlash2Scratch,
}

impl MetalDFlash2Module {
    pub fn reset(&mut self) {
        self.kv_len = 0;
    }

    pub fn truncate_kv(&mut self, new_kv_len: usize) {
        self.kv_len = new_kv_len.min(self.kv_len);
    }

    pub fn vram_bytes(&self) -> usize {
        let mut total = self.fc.byte_len()
            + self.hidden_norm.bytes
            + self.final_norm.bytes
            + self.inv_freq_gpu.bytes
            + self.selector.as_ref().map_or(0, |s| s.byte_len())
            + self.scratch.byte_len();
        for (k, v) in self.ctx_k_gpu.iter().zip(self.ctx_v_gpu.iter()) {
            total += k.bytes + v.bytes;
        }
        for l in &self.layers {
            total += l.byte_len();
        }
        total
    }

    pub fn push_residency_bufs<'a>(&'a self, out: &mut Vec<&'a MetalBuffer>) {
        push_metal_linear_bufs(&self.fc, out);
        out.push(&self.hidden_norm);
        out.push(&self.final_norm);
        out.push(&self.inv_freq_gpu);
        for k in &self.ctx_k_gpu {
            out.push(k);
        }
        for v in &self.ctx_v_gpu {
            out.push(v);
        }
        if let Some(sel) = &self.selector {
            sel.push_residency_bufs(out);
        }
        for l in &self.layers {
            l.push_residency_bufs(out);
        }
        self.scratch.push_residency_bufs(out);
    }

    pub fn target_layer_ids(&self) -> &[usize] {
        &self.target_layer_ids
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn kv_len(&self) -> usize {
        self.kv_len
    }

    pub fn mask_token_id(&self) -> u32 {
        self.mask_token_id
    }

    pub fn tap_scatter_pipeline(&self) -> &MetalPipeline {
        &self.df_kernels.tap_scatter_bf16
    }

    pub fn ingest_context_taps(
        &mut self,
        ctx: &MetalContext,
        kernels: &MetalKernels,
        taps_bf16: &[u16],
        num_new_tokens: usize,
    ) -> Result<(), RuntimeError> {
        if num_new_tokens == 0 {
            return Ok(());
        }
        let n_taps = self.target_layer_ids.len().max(1);
        let expect = num_new_tokens * n_taps * self.hidden_size;
        if taps_bf16.len() != expect {
            return Err(RuntimeError::InvalidArgument(format!(
                "dflash2 ingest_context_taps expected {expect} bf16 elements, got {}",
                taps_bf16.len()
            )));
        }
        let kv_dim = self.n_kv_heads * self.head_dim;
        let mut offset = 0usize;
        while offset < num_new_tokens {
            let chunk = (num_new_tokens - offset)
                .min(self.max_ctx_batch)
                .min(METAL_DFLASH_KV_CAP);
            if self.kv_len + chunk > METAL_DFLASH_KV_CAP {
                let drop = (self.kv_len + chunk) - METAL_DFLASH_KV_CAP;
                let keep = self.kv_len.saturating_sub(drop);
                if keep > 0 {
                    let drop_bytes = drop * kv_dim * 2;
                    let mut tmp = vec![0u16; keep * kv_dim];
                    for (k_buf, v_buf) in self.ctx_k_gpu.iter().zip(self.ctx_v_gpu.iter()) {
                        k_buf.read_pod(drop_bytes, &mut tmp)?;
                        k_buf.write_pod(0, &tmp)?;
                        v_buf.read_pod(drop_bytes, &mut tmp)?;
                        v_buf.write_pod(0, &tmp)?;
                    }
                }
                self.kv_len = keep;
            }
            let start_elem = offset * n_taps * self.hidden_size;
            let end_elem = (offset + chunk) * n_taps * self.hidden_size;
            self.scratch
                .taps_in
                .write_pod(0, &taps_bf16[start_elem..end_elem])?;

            let pos_base = self.kv_len;
            let mut cmd = ctx.command_buffer_unretained()?;
            {
                let mut enc = cmd.compute_encoder()?;
                encode_linear(
                    &mut enc,
                    kernels,
                    &self.scratch.dummy,
                    self.scratch.exl3_refs(),
                    &self.fc,
                    &self.scratch.taps_in,
                    0,
                    &self.scratch.x_res,
                    &self.scratch.dummy,
                    chunk,
                    0,
                );
                enc.memory_barrier_buffers();
                let norm_p = MslNormParams {
                    t_count: chunk as u32,
                    h_dim: self.hidden_size as u32,
                    has_weight: 1,
                    has_next: 0,
                    has_next_weight: 0,
                    eps: self.rms_eps,
                    add_one: 0.0,
                    layer_scalar: 1.0,
                };
                enc.set_pipeline(&kernels.rmsnorm_bf16);
                enc.set_buffer(0, &self.scratch.x_res, 0);
                enc.set_buffer(1, &self.hidden_norm, 0);
                enc.set_buffer(2, &self.scratch.x_norm, 0);
                enc.set_bytes(3, &norm_p);
                enc.dispatch_threadgroups(MtlSize::grid_1d(chunk), tg_1d(256));
                enc.memory_barrier_buffers();

                for (l_idx, layer) in self.layers.iter().enumerate() {
                    encode_linear(
                        &mut enc,
                        kernels,
                        &self.scratch.dummy,
                        self.scratch.exl3_refs(),
                        &layer.k_proj,
                        &self.scratch.x_norm,
                        0,
                        &self.scratch.k_buf,
                        &self.scratch.dummy,
                        chunk,
                        0,
                    );
                    encode_linear(
                        &mut enc,
                        kernels,
                        &self.scratch.dummy,
                        self.scratch.exl3_refs(),
                        &layer.v_proj,
                        &self.scratch.x_norm,
                        0,
                        &self.scratch.v_buf,
                        &self.scratch.dummy,
                        chunk,
                        0,
                    );
                    enc.memory_barrier_buffers();

                    let qk_p = MslQwen4DflashQkNormRopeParams {
                        t_count: chunk as u32,
                        n_q_heads: self.n_q_heads as u32,
                        n_kv_heads: self.n_kv_heads as u32,
                        head_dim: self.head_dim as u32,
                        pos_base: pos_base as u32,
                        dst_kv_offset: pos_base as u32,
                        rms_eps: self.rms_eps,
                        has_q: 0,
                        has_q_bias: 0,
                        has_k_bias: u32::from(layer.k_bias_buf.is_some()),
                        has_v_bias: u32::from(layer.v_bias_buf.is_some()),
                        has_q_norm: 0,
                        has_k_norm: u32::from(layer.k_norm_buf.is_some()),
                        _pad0: 0,
                    };
                    enc.set_pipeline(&self.df_kernels.qk_norm_rope_kv_bf16);
                    enc.set_buffer(0, &self.scratch.dummy, 0);
                    enc.set_buffer(1, &self.scratch.k_buf, 0);
                    enc.set_buffer(2, &self.scratch.v_buf, 0);
                    enc.set_buffer(3, &self.ctx_k_gpu[l_idx], 0);
                    enc.set_buffer(4, &self.ctx_v_gpu[l_idx], 0);
                    enc.set_buffer(5, &self.scratch.dummy, 0);
                    enc.set_buffer(6, layer.k_bias_buf.as_ref().unwrap_or(&self.scratch.dummy), 0);
                    enc.set_buffer(7, layer.v_bias_buf.as_ref().unwrap_or(&self.scratch.dummy), 0);
                    enc.set_buffer(8, &self.scratch.dummy, 0);
                    enc.set_buffer(9, layer.k_norm_buf.as_ref().unwrap_or(&self.scratch.dummy), 0);
                    enc.set_buffer(10, &self.inv_freq_gpu, 0);
                    enc.set_bytes(11, &qk_p);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d(2 * self.n_kv_heads, chunk),
                        tg_1d(256),
                    );
                    enc.memory_barrier_buffers();
                }
                enc.end();
            }
            cmd.commit_and_wait()?;
            self.kv_len = (self.kv_len + chunk).min(METAL_DFLASH_KV_CAP);
            offset += chunk;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        &mut self,
        ctx: &MetalContext,
        kernels: &MetalKernels,
        embed_bf16: &MetalBuffer,
        lm_head: &MetalLinear,
        lm_softcap: f32,
        anchor_token: u32,
        max_draft: usize,
    ) -> Result<MetalDFlash2DraftOutput, RuntimeError> {
        let blk = self.block_size.max(2);
        let h = self.hidden_size;
        let n_slots = blk - 1;
        let want_slots = max_draft.min(n_slots);
        if want_slots == 0 {
            return Ok(MetalDFlash2DraftOutput {
                tokens: Vec::new(),
                confidences: Vec::new(),
            });
        }

        let ctx_len = self.kv_len;
        let pos_base = ctx_len;
        let k_top = self.selector_top_k.clamp(1, 16);
        let vocab = self.vocab_size;
        let h_off = h * 2;
        let use_gpu_topk = lm_head_linear_supports_fused_topk(lm_head);
        if !use_gpu_topk {
            self.scratch.ensure_logits_fallback(ctx, n_slots, vocab)?;
        }

        let mut cmd = ctx.command_buffer_unretained()?;
        {
            let mut enc = cmd.compute_encoder()?;
            let emb_p = MslQwen4DflashEmbedParams {
                blk: blk as u32,
                h_dim: h as u32,
                anchor_token,
                mask_token_id: self.mask_token_id,
                vocab_size: vocab as u32,
                _pad0: 0,
            };
            enc.set_pipeline(&self.df_kernels.embed_assemble_bf16);
            enc.set_buffer(0, embed_bf16, 0);
            enc.set_buffer(1, &self.scratch.x_res, 0);
            enc.set_buffer(2, &self.scratch.x_res_f32, 0);
            enc.set_bytes(3, &emb_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(h.div_ceil(256), blk), tg_1d(256));
            enc.memory_barrier_buffers();

            let norm_p = MslNormParams {
                t_count: blk as u32,
                h_dim: h as u32,
                has_weight: 1,
                has_next: 0,
                has_next_weight: 0,
                eps: self.rms_eps,
                add_one: 0.0,
                layer_scalar: 1.0,
            };
            let res_p = MslQwen4DflashResAddParams {
                n_elems: (blk * h) as u32,
                _pad0: 0,
            };

            for (l_idx, layer) in self.layers.iter().enumerate() {
                enc.set_pipeline(&kernels.rmsnorm_bf16);
                enc.set_buffer(0, &self.scratch.x_res, 0);
                enc.set_buffer(1, &layer.input_layernorm, 0);
                enc.set_buffer(2, &self.scratch.x_norm, 0);
                enc.set_bytes(3, &norm_p);
                enc.dispatch_threadgroups(MtlSize::grid_1d(blk), tg_1d(256));
                enc.memory_barrier_buffers();

                let attn_in_buf = if let Some(conv) = &layer.attn_conv {
                    encode_linear(
                        &mut enc,
                        kernels,
                        &self.scratch.dummy,
                        self.scratch.exl3_refs(),
                        &conv.kernel_proj,
                        &self.scratch.x_norm,
                        0,
                        &self.scratch.delta_conv,
                        &self.scratch.dummy,
                        blk,
                        0,
                    );
                    enc.memory_barrier_buffers();
                    let conv_p = MslQwen4DflashDynConvParams {
                        blk: blk as u32,
                        h_dim: h as u32,
                        group_size: self.group_size as u32,
                        side: 0,
                        has_acc: 0,
                        _pad0: 0,
                    };
                    enc.set_pipeline(&self.df_kernels.grouped_dyn_conv_bf16);
                    enc.set_buffer(0, &self.scratch.x_norm, 0);
                    enc.set_buffer(1, &self.scratch.delta_conv, 0);
                    enc.set_buffer(2, &conv.base_kernel_buf, 0);
                    enc.set_buffer(3, &self.scratch.dummy, 0);
                    enc.set_buffer(4, &self.scratch.x_prep, 0);
                    enc.set_bytes(5, &conv_p);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(h.div_ceil(256), blk), tg_1d(256));
                    enc.memory_barrier_buffers();
                    &self.scratch.x_prep
                } else {
                    &self.scratch.x_norm
                };

                encode_linear(
                    &mut enc,
                    kernels,
                    &self.scratch.dummy,
                    self.scratch.exl3_refs(),
                    &layer.q_proj,
                    attn_in_buf,
                    0,
                    &self.scratch.q_buf,
                    &self.scratch.dummy,
                    blk,
                    0,
                );
                encode_linear(
                    &mut enc,
                    kernels,
                    &self.scratch.dummy,
                    self.scratch.exl3_refs(),
                    &layer.k_proj,
                    attn_in_buf,
                    0,
                    &self.scratch.k_buf,
                    &self.scratch.dummy,
                    blk,
                    0,
                );
                encode_linear(
                    &mut enc,
                    kernels,
                    &self.scratch.dummy,
                    self.scratch.exl3_refs(),
                    &layer.v_proj,
                    attn_in_buf,
                    0,
                    &self.scratch.v_buf,
                    &self.scratch.dummy,
                    blk,
                    0,
                );
                enc.memory_barrier_buffers();

                let qk_p = MslQwen4DflashQkNormRopeParams {
                    t_count: blk as u32,
                    n_q_heads: self.n_q_heads as u32,
                    n_kv_heads: self.n_kv_heads as u32,
                    head_dim: self.head_dim as u32,
                    pos_base: pos_base as u32,
                    dst_kv_offset: 0,
                    rms_eps: self.rms_eps,
                    has_q: 1,
                    has_q_bias: u32::from(layer.q_bias_buf.is_some()),
                    has_k_bias: u32::from(layer.k_bias_buf.is_some()),
                    has_v_bias: u32::from(layer.v_bias_buf.is_some()),
                    has_q_norm: u32::from(layer.q_norm_buf.is_some()),
                    has_k_norm: u32::from(layer.k_norm_buf.is_some()),
                    _pad0: 0,
                };
                enc.set_pipeline(&self.df_kernels.qk_norm_rope_kv_bf16);
                enc.set_buffer(0, &self.scratch.q_buf, 0);
                enc.set_buffer(1, &self.scratch.k_buf, 0);
                enc.set_buffer(2, &self.scratch.v_buf, 0);
                enc.set_buffer(3, &self.scratch.k_buf, 0);
                enc.set_buffer(4, &self.scratch.v_buf, 0);
                enc.set_buffer(5, layer.q_bias_buf.as_ref().unwrap_or(&self.scratch.dummy), 0);
                enc.set_buffer(6, layer.k_bias_buf.as_ref().unwrap_or(&self.scratch.dummy), 0);
                enc.set_buffer(7, layer.v_bias_buf.as_ref().unwrap_or(&self.scratch.dummy), 0);
                enc.set_buffer(8, layer.q_norm_buf.as_ref().unwrap_or(&self.scratch.dummy), 0);
                enc.set_buffer(9, layer.k_norm_buf.as_ref().unwrap_or(&self.scratch.dummy), 0);
                enc.set_buffer(10, &self.inv_freq_gpu, 0);
                enc.set_bytes(11, &qk_p);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(self.n_q_heads + 2 * self.n_kv_heads, blk),
                    tg_1d(256),
                );
                enc.memory_barrier_buffers();

                let swa_p = MslQwen4DflashSwaAttnParams {
                    ctx_len: ctx_len as u32,
                    blk: blk as u32,
                    n_q_heads: self.n_q_heads as u32,
                    n_kv_heads: self.n_kv_heads as u32,
                    head_dim: self.head_dim as u32,
                    window: self.window as u32,
                    is_causal: u32::from(self.is_causal),
                    _pad0: 0,
                };
                enc.set_pipeline(&self.df_kernels.block_swa_attn_bf16);
                enc.set_buffer(0, &self.scratch.q_buf, 0);
                enc.set_buffer(1, &self.ctx_k_gpu[l_idx], 0);
                enc.set_buffer(2, &self.ctx_v_gpu[l_idx], 0);
                enc.set_buffer(3, &self.scratch.k_buf, 0);
                enc.set_buffer(4, &self.scratch.v_buf, 0);
                enc.set_buffer(5, &self.scratch.attn_out, 0);
                enc.set_bytes(6, &swa_p);
                enc.dispatch_threadgroups(MtlSize::grid_2d(self.n_q_heads, blk), tg_1d(256));
                enc.memory_barrier_buffers();

                encode_linear(
                    &mut enc,
                    kernels,
                    &self.scratch.dummy,
                    self.scratch.exl3_refs(),
                    &layer.o_proj,
                    &self.scratch.attn_out,
                    0,
                    &self.scratch.attn_proj,
                    &self.scratch.dummy,
                    blk,
                    0,
                );
                enc.memory_barrier_buffers();

                let attn_branch_buf = if let Some(conv) = &layer.attn_conv {
                    let conv_p = MslQwen4DflashDynConvParams {
                        blk: blk as u32,
                        h_dim: h as u32,
                        group_size: self.group_size as u32,
                        side: 1,
                        has_acc: 0,
                        _pad0: 0,
                    };
                    enc.set_pipeline(&self.df_kernels.grouped_dyn_conv_bf16);
                    enc.set_buffer(0, &self.scratch.attn_proj, 0);
                    enc.set_buffer(1, &self.scratch.delta_conv, 0);
                    enc.set_buffer(2, &conv.base_kernel_buf, 0);
                    enc.set_buffer(3, &self.scratch.dummy, 0);
                    enc.set_buffer(4, &self.scratch.x_prep, 0);
                    enc.set_bytes(5, &conv_p);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(h.div_ceil(256), blk), tg_1d(256));
                    enc.memory_barrier_buffers();
                    &self.scratch.x_prep
                } else {
                    &self.scratch.attn_proj
                };

                enc.set_pipeline(&self.df_kernels.res_add_bf16);
                enc.set_buffer(0, &self.scratch.x_res_f32, 0);
                enc.set_buffer(1, &self.scratch.x_res, 0);
                enc.set_buffer(2, attn_branch_buf, 0);
                enc.set_bytes(3, &res_p);
                enc.dispatch_threadgroups(MtlSize::grid_1d((blk * h).div_ceil(256)), tg_1d(256));
                enc.memory_barrier_buffers();

                enc.set_pipeline(&kernels.rmsnorm_bf16);
                enc.set_buffer(0, &self.scratch.x_res, 0);
                enc.set_buffer(1, &layer.post_attention_layernorm, 0);
                enc.set_buffer(2, &self.scratch.x_norm, 0);
                enc.set_bytes(3, &norm_p);
                enc.dispatch_threadgroups(MtlSize::grid_1d(blk), tg_1d(256));
                enc.memory_barrier_buffers();

                let mlp_in_buf = if let Some(conv) = &layer.mlp_conv {
                    encode_linear(
                        &mut enc,
                        kernels,
                        &self.scratch.dummy,
                        self.scratch.exl3_refs(),
                        &conv.kernel_proj,
                        &self.scratch.x_norm,
                        0,
                        &self.scratch.delta_conv,
                        &self.scratch.dummy,
                        blk,
                        0,
                    );
                    enc.memory_barrier_buffers();
                    let conv_p = MslQwen4DflashDynConvParams {
                        blk: blk as u32,
                        h_dim: h as u32,
                        group_size: self.group_size as u32,
                        side: 0,
                        has_acc: 0,
                        _pad0: 0,
                    };
                    enc.set_pipeline(&self.df_kernels.grouped_dyn_conv_bf16);
                    enc.set_buffer(0, &self.scratch.x_norm, 0);
                    enc.set_buffer(1, &self.scratch.delta_conv, 0);
                    enc.set_buffer(2, &conv.base_kernel_buf, 0);
                    enc.set_buffer(3, &self.scratch.dummy, 0);
                    enc.set_buffer(4, &self.scratch.x_prep, 0);
                    enc.set_bytes(5, &conv_p);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(h.div_ceil(256), blk), tg_1d(256));
                    enc.memory_barrier_buffers();
                    &self.scratch.x_prep
                } else {
                    &self.scratch.x_norm
                };

                encode_gated_pair(
                    &mut enc,
                    kernels,
                    &self.scratch.dummy,
                    self.scratch.exl3_refs(),
                    &layer.mlp_gate_up,
                    mlp_in_buf,
                    &self.scratch.mlp_mid,
                    blk,
                    2,
                );
                enc.memory_barrier_buffers();
                encode_linear(
                    &mut enc,
                    kernels,
                    &self.scratch.dummy,
                    self.scratch.exl3_refs(),
                    &layer.mlp_down,
                    &self.scratch.mlp_mid,
                    0,
                    &self.scratch.attn_proj,
                    &self.scratch.dummy,
                    blk,
                    0,
                );
                enc.memory_barrier_buffers();

                let mlp_branch_buf = if let Some(conv) = &layer.mlp_conv {
                    let conv_p = MslQwen4DflashDynConvParams {
                        blk: blk as u32,
                        h_dim: h as u32,
                        group_size: self.group_size as u32,
                        side: 1,
                        has_acc: 0,
                        _pad0: 0,
                    };
                    enc.set_pipeline(&self.df_kernels.grouped_dyn_conv_bf16);
                    enc.set_buffer(0, &self.scratch.attn_proj, 0);
                    enc.set_buffer(1, &self.scratch.delta_conv, 0);
                    enc.set_buffer(2, &conv.base_kernel_buf, 0);
                    enc.set_buffer(3, &self.scratch.dummy, 0);
                    enc.set_buffer(4, &self.scratch.x_prep, 0);
                    enc.set_bytes(5, &conv_p);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(h.div_ceil(256), blk), tg_1d(256));
                    enc.memory_barrier_buffers();
                    &self.scratch.x_prep
                } else {
                    &self.scratch.attn_proj
                };

                enc.set_pipeline(&self.df_kernels.res_add_bf16);
                enc.set_buffer(0, &self.scratch.x_res_f32, 0);
                enc.set_buffer(1, &self.scratch.x_res, 0);
                enc.set_buffer(2, mlp_branch_buf, 0);
                enc.set_bytes(3, &res_p);
                enc.dispatch_threadgroups(MtlSize::grid_1d((blk * h).div_ceil(256)), tg_1d(256));
                enc.memory_barrier_buffers();
            }

            let final_norm_p = MslNormParams {
                t_count: blk as u32,
                h_dim: h as u32,
                has_weight: 1,
                has_next: 0,
                has_next_weight: 0,
                eps: self.rms_eps,
                add_one: 0.0,
                layer_scalar: 1.0,
            };
            enc.set_pipeline(&kernels.rmsnorm_bf16);
            enc.set_buffer(0, &self.scratch.x_res, 0);
            enc.set_buffer(1, &self.final_norm, 0);
            enc.set_buffer(2, &self.scratch.final_h, 0);
            enc.set_bytes(3, &final_norm_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(blk), tg_1d(256));
            enc.memory_barrier_buffers();

            if use_gpu_topk {
                let n_parts = vocab.div_ceil(8).clamp(1, METAL_DFLASH_TOPK_PARTS_CAP);
                encode_lm_head_topk_with_rot(
                    &mut enc,
                    kernels,
                    lm_head,
                    &self.scratch.final_h,
                    Some(&self.scratch.exl3_x_rot),
                    false,
                    h_off,
                    &self.scratch.topk_part_scores,
                    &self.scratch.topk_part_ids,
                    &self.scratch.topk_out_scores,
                    &self.scratch.topk_out_ids,
                    n_slots,
                    vocab,
                    h,
                    n_parts,
                    k_top,
                    lm_softcap,
                )?;
            } else {
                let logits_buf = self
                    .scratch
                    .logits_fallback
                    .as_ref()
                    .expect("logits_fallback allocated");
                encode_lm_head_logits(
                    &mut enc,
                    kernels,
                    &self.scratch.dummy,
                    &self.scratch.exl3_x_rot,
                    lm_head,
                    &self.scratch.final_h,
                    h_off,
                    logits_buf,
                    n_slots,
                    vocab,
                    h,
                    lm_softcap,
                );
            }
            if let Some(sel) = &self.selector {
                enc.memory_barrier_buffers();
                encode_linear(
                    &mut enc,
                    kernels,
                    &self.scratch.dummy,
                    self.scratch.exl3_refs(),
                    &sel.hidden_projection,
                    &self.scratch.final_h,
                    h_off,
                    &self.scratch.selector_h,
                    &self.scratch.dummy,
                    n_slots,
                    0,
                );
            }
            enc.end();
        }
        cmd.commit_and_wait()?;

        let (cand_scores, cand_ids) = if use_gpu_topk {
            let mut scores = vec![0.0f32; n_slots * k_top];
            let mut ids = vec![0u32; n_slots * k_top];
            self.scratch.topk_out_scores.read_pod(0, &mut scores)?;
            self.scratch.topk_out_ids.read_pod(0, &mut ids)?;
            (scores, ids)
        } else {
            let logits_buf = self
                .scratch
                .logits_fallback
                .as_ref()
                .expect("logits_fallback allocated");
            let mut logits = vec![0.0f32; n_slots * vocab];
            logits_buf.read_pod(0, &mut logits)?;
            topk_from_logits(&logits, n_slots, vocab, k_top)
        };

        let mut tokens = Vec::with_capacity(want_slots);
        let mut confidences = Vec::with_capacity(want_slots);
        if let Some(sel) = &self.selector {
            let mut proj_bf16 = vec![0u16; n_slots * sel.rank];
            self.scratch.selector_h.read_pod(0, &mut proj_bf16)?;
            let (sel_toks, sel_confs) = select_candidates_with_codebooks(
                anchor_token,
                &cand_scores,
                &cand_ids,
                &proj_bf16,
                &sel.pred_codebook_bf16,
                &sel.succ_codebook_bf16,
                n_slots,
                k_top,
                sel.rank,
                vocab,
            );
            tokens.extend_from_slice(&sel_toks[..want_slots]);
            confidences.extend_from_slice(&sel_confs[..want_slots]);
        } else {
            for s in 0..want_slots {
                let row_s = &cand_scores[s * k_top..(s + 1) * k_top];
                let row_i = &cand_ids[s * k_top..(s + 1) * k_top];
                tokens.push(row_i[0]);
                confidences.push(softmax_top1_prob(row_s));
            }
        }

        Ok(MetalDFlash2DraftOutput {
            tokens,
            confidences,
        })
    }
}

pub fn resolve_metal_dflash_paths(
    model_path: &Path,
    explicit_draft: Option<&Path>,
) -> Result<Option<MetalDFlashSourcePaths>, RuntimeError> {
    if let Some(exp) = explicit_draft {
        if exp.is_file() {
            let is_gguf = exp
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
            if is_gguf {
                return Ok(Some(MetalDFlashSourcePaths::Gguf(exp.to_path_buf())));
            }
            let parent = exp.parent().unwrap_or_else(|| Path::new("."));
            let cfg = parent.join("config.json");
            if cfg.is_file() {
                return Ok(Some(MetalDFlashSourcePaths::Safetensors {
                    config_path: cfg,
                    weights_path: exp.to_path_buf(),
                }));
            }
            return Err(RuntimeError::InvalidArgument(format!(
                "explicit draft file {} must be .gguf or sit beside config.json",
                exp.display()
            )));
        }
        if exp.is_dir() {
            if let Some(found) = probe_dflash_dir(exp)? {
                return Ok(Some(found));
            }
            return Err(RuntimeError::InvalidArgument(format!(
                "explicit dflash dir {} must contain config.json+model.safetensors or a .gguf file",
                exp.display()
            )));
        }
        return Err(RuntimeError::InvalidArgument(format!(
            "explicit dflash path {} does not exist",
            exp.display()
        )));
    }

    let search_root = if model_path.is_file() {
        model_path.parent().unwrap_or_else(|| Path::new("."))
    } else {
        model_path
    };
    for candidate_name in ["dflash2", "dflash", "draft"] {
        let sub = search_root.join(candidate_name);
        if sub.is_dir()
            && let Some(found) = probe_dflash_dir(&sub)?
        {
            return Ok(Some(found));
        }
    }
    if let Some(found) = probe_dflash_gguf_dir(search_root)? {
        return Ok(Some(found));
    }
    let mtp_roots = [Some(search_root), search_root.parent()];
    for root in mtp_roots.into_iter().flatten() {
        for mtp_name in ["MTP", "mtp"] {
            let sub = root.join(mtp_name);
            if sub.is_dir()
                && let Some(found) = probe_dflash_gguf_dir(&sub)?
            {
                return Ok(Some(found));
            }
        }
    }
    Ok(None)
}

fn probe_dflash_gguf_dir(dir: &Path) -> Result<Option<MetalDFlashSourcePaths>, RuntimeError> {
    if !dir.is_dir() {
        return Ok(None);
    }
    let mut ggufs = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let p = entry?.path();
        if p.is_file()
            && let Some(name) = p.file_name().and_then(|n| n.to_str())
        {
            let lower = name.to_ascii_lowercase();
            if lower.ends_with(".gguf") && lower.contains("dflash") {
                ggufs.push(p);
            }
        }
    }
    ggufs.sort();
    Ok(ggufs.into_iter().next().map(MetalDFlashSourcePaths::Gguf))
}

fn probe_dflash_dir(dir: &Path) -> Result<Option<MetalDFlashSourcePaths>, RuntimeError> {
    let cfg = dir.join("config.json");
    let st = dir.join("model.safetensors");
    if cfg.is_file() && st.is_file() {
        return Ok(Some(MetalDFlashSourcePaths::Safetensors {
            config_path: cfg,
            weights_path: st,
        }));
    }
    let mut ggufs = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let p = entry?.path();
        if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            ggufs.push(p);
        }
    }
    ggufs.sort();
    if let Some(first) = ggufs.into_iter().next() {
        return Ok(Some(MetalDFlashSourcePaths::Gguf(first)));
    }
    Ok(None)
}

pub fn load_metal_dflash2_if_present(
    model_path: &Path,
    explicit_draft: Option<&Path>,
    ctx: &Arc<MetalContext>,
    kernels: &MetalKernels,
    target_cfg: &ModelConfig,
    quant_mode: DenseQuantMode,
    preserve_native_gguf: bool,
) -> Result<Option<MetalDFlash2Module>, RuntimeError> {
    let Some(src_paths) = resolve_metal_dflash_paths(model_path, explicit_draft)? else {
        return Ok(None);
    };
    match src_paths {
        MetalDFlashSourcePaths::Gguf(gguf_path) => {
            let ar = GgufArchive::open(&gguf_path)?;
            let df_ir = ModelConfig::from_gguf_kv(ar.kv_metadata())?;
            let target_layer_ids = resolve_dflash_target_layers(
                df_ir.dflash.as_ref().map(|d| d.target_layer_ids.as_slice()),
                target_cfg.num_layers as usize,
            );
            let block_size = df_ir
                .dflash
                .as_ref()
                .map_or(METAL_DFLASH_DEFAULT_BLOCK_SIZE, |d| (d.block_size as usize).max(2));
            let mask_token_id = df_ir
                .dflash
                .as_ref()
                .and_then(|d| d.mask_token_id)
                .unwrap_or_else(|| default_mask_token_id(target_cfg));
            let group_size = df_ir
                .dflash
                .as_ref()
                .map_or(16, |d| (d.conv_group_size as usize).max(1));
            let selector_top_k = df_ir
                .dflash
                .as_ref()
                .map_or(16, |d| (d.selector_top_k as usize).clamp(1, 16));
            let is_causal = df_ir.dflash.as_ref().is_some_and(|d| d.is_causal);
            let df = build_metal_dflash2_from_source(
                &ar,
                ctx,
                kernels,
                df_ir.num_layers as usize,
                df_ir.hidden_size as usize,
                df_ir.intermediate_size as usize,
                df_ir.num_heads as usize,
                df_ir.num_kv_heads as usize,
                df_ir.head_dim as usize,
                df_ir.layer_attn_spec(0).sliding_window.unwrap_or(2048) as usize,
                is_causal,
                df_ir.rms_norm_eps,
                df_ir.rope_theta,
                block_size,
                mask_token_id,
                group_size,
                selector_top_k,
                target_cfg.vocab_size as usize,
                target_layer_ids,
                quant_mode,
                preserve_native_gguf,
            )?;
            Ok(Some(df))
        }
        MetalDFlashSourcePaths::Safetensors {
            config_path,
            weights_path,
        } => {
            let cfg_v: Value = serde_json::from_str(&std::fs::read_to_string(&config_path)?)?;
            let df_cfg = cfg_v.get("dflash_config").unwrap_or(&cfg_v);
            let num_layers = cfg_v["num_hidden_layers"].as_u64().unwrap_or(5) as usize;
            let hidden_size = cfg_v["hidden_size"]
                .as_u64()
                .unwrap_or(target_cfg.hidden_size as u64) as usize;
            let inter_size = cfg_v["intermediate_size"]
                .as_u64()
                .unwrap_or(hidden_size as u64 * 3) as usize;
            let n_q_heads = cfg_v["num_attention_heads"]
                .as_u64()
                .unwrap_or(target_cfg.num_heads as u64)
                as usize;
            let n_kv_heads = cfg_v["num_key_value_heads"]
                .as_u64()
                .unwrap_or(target_cfg.num_kv_heads as u64) as usize;
            let head_dim = cfg_v["head_dim"]
                .as_u64()
                .unwrap_or(target_cfg.head_dim as u64) as usize;
            let window = cfg_v["sliding_window"].as_u64().unwrap_or(2048) as usize;
            let is_causal = cfg_v["is_causal"]
                .as_bool()
                .or_else(|| df_cfg["is_causal"].as_bool())
                .unwrap_or(false);
            let rms_eps = cfg_v["rms_norm_eps"]
                .as_f64()
                .unwrap_or(target_cfg.rms_norm_eps as f64) as f32;
            let rope_theta = cfg_v["rope_theta"]
                .as_f64()
                .unwrap_or(target_cfg.rope_theta as f64) as f32;
            let block_size = df_cfg["block_size"]
                .as_u64()
                .unwrap_or(METAL_DFLASH_DEFAULT_BLOCK_SIZE as u64)
                .max(2) as usize;
            let mask_token_id = df_cfg["mask_token_id"]
                .as_u64()
                .map(|v| v as u32)
                .unwrap_or_else(|| default_mask_token_id(target_cfg));
            let group_size = df_cfg["conv_group_size"].as_u64().unwrap_or(16).max(1) as usize;
            let selector_top_k = df_cfg["selector_top_k"]
                .as_u64()
                .unwrap_or(16)
                .clamp(1, 16) as usize;
            let explicit_ids: Option<Vec<u32>> = df_cfg["target_layer_ids"].as_array().map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64().map(|x| x as u32))
                    .collect()
            });
            let target_layer_ids =
                resolve_dflash_target_layers(explicit_ids.as_deref(), target_cfg.num_layers as usize);
            let ar = SafetensorsArchive::open(&weights_path)?;
            let df = build_metal_dflash2_from_source(
                &ar,
                ctx,
                kernels,
                num_layers,
                hidden_size,
                inter_size,
                n_q_heads,
                n_kv_heads,
                head_dim,
                window,
                is_causal,
                rms_eps,
                rope_theta,
                block_size,
                mask_token_id,
                group_size,
                selector_top_k,
                target_cfg.vocab_size as usize,
                target_layer_ids,
                quant_mode,
                preserve_native_gguf,
            )?;
            Ok(Some(df))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_metal_dflash2_from_source(
    source: &dyn TensorSource,
    ctx: &Arc<MetalContext>,
    kernels: &MetalKernels,
    num_layers: usize,
    hidden_size: usize,
    inter_size: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    window: usize,
    is_causal: bool,
    rms_eps: f32,
    rope_theta: f32,
    block_size: usize,
    mask_token_id: u32,
    group_size: usize,
    selector_top_k: usize,
    vocab_size: usize,
    target_layer_ids: Vec<usize>,
    quant_mode: DenseQuantMode,
    preserve_native_gguf: bool,
) -> Result<MetalDFlash2Module, RuntimeError> {
    let (_, fc_mat) = load_matrix_candidates(source, &["fc.weight".into()])?;
    let fc = upload_metal_linear_with_gguf(
        ctx,
        kernels,
        fc_mat,
        quant_mode,
        true,
        preserve_native_gguf,
    )?;
    let hidden_norm_v = load_f32_candidates(
        source,
        &["hidden_norm.weight".into(), "enc.output_norm.weight".into()],
    )?;
    let hidden_norm = ctx.upload_pod(&hidden_norm_v)?;
    let final_norm_v =
        load_f32_candidates(source, &["norm.weight".into(), "output_norm.weight".into()])?;
    let final_norm = ctx.upload_pod(&final_norm_v)?;

    let selector = if let Some((_, proj_mat)) = try_load_matrix_candidates(
        source,
        &[
            "candidate_selector.hidden_projection.weight".into(),
            "selector_hidden.weight".into(),
        ],
    )? {
        let rank = proj_mat.rows();
        let hidden_projection = upload_metal_linear_with_gguf(
            ctx,
            kernels,
            proj_mat,
            quant_mode,
            true,
            preserve_native_gguf,
        )?;
        let (_, pred_mat) = load_matrix_candidates(
            source,
            &[
                "candidate_selector.predecessor_codebook".into(),
                "selector_predecessor.weight".into(),
            ],
        )?;
        let (_, succ_mat) = load_matrix_candidates(
            source,
            &[
                "candidate_selector.successor_codebook".into(),
                "selector_successor.weight".into(),
            ],
        )?;
        Some(MetalDFlash2SelectorWeights {
            hidden_projection,
            pred_codebook_bf16: pred_mat.to_bf16(),
            succ_codebook_bf16: succ_mat.to_bf16(),
            rank,
            top_k: selector_top_k,
        })
    } else {
        None
    };

    let mut conv_out_rows = 2 * 2 * (hidden_size / group_size.max(1)).max(1);
    let mut layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let input_layernorm_v = load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_norm.weight"], &["input_layernorm.weight"]),
        )?;
        let post_attention_layernorm_v = load_f32_candidates(
            source,
            &layer_candidates(
                l,
                &["ffn_norm.weight", "post_attention_norm.weight"],
                &["post_attention_layernorm.weight"],
            ),
        )?;

        let attn_conv = try_load_dyn_conv(
            source,
            ctx,
            kernels,
            l,
            "attention_conv",
            quant_mode,
            preserve_native_gguf,
        )?;
        if let Some(c) = &attn_conv {
            conv_out_rows = conv_out_rows.max(c.kernel_proj.rows() as usize);
        }
        let mlp_conv = try_load_dyn_conv(
            source,
            ctx,
            kernels,
            l,
            "mlp_conv",
            quant_mode,
            preserve_native_gguf,
        )?;
        if let Some(c) = &mlp_conv {
            conv_out_rows = conv_out_rows.max(c.kernel_proj.rows() as usize);
        }

        let (_, q_mat) = load_matrix_candidates(
            source,
            &layer_candidates(l, &["attn_q.weight"], &["self_attn.q_proj.weight"]),
        )?;
        let (_, k_mat) = load_matrix_candidates(
            source,
            &layer_candidates(l, &["attn_k.weight"], &["self_attn.k_proj.weight"]),
        )?;
        let (_, v_mat) = load_matrix_candidates(
            source,
            &layer_candidates(l, &["attn_v.weight"], &["self_attn.v_proj.weight"]),
        )?;
        let (_, o_mat) = load_matrix_candidates(
            source,
            &layer_candidates(l, &["attn_output.weight"], &["self_attn.o_proj.weight"]),
        )?;

        let q_bias = try_load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_q.bias"], &["self_attn.q_proj.bias"]),
        )?;
        let k_bias = try_load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_k.bias"], &["self_attn.k_proj.bias"]),
        )?;
        let v_bias = try_load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_v.bias"], &["self_attn.v_proj.bias"]),
        )?;
        let q_norm = try_load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_q_norm.weight"], &["self_attn.q_norm.weight"]),
        )?;
        let k_norm = try_load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_k_norm.weight"], &["self_attn.k_norm.weight"]),
        )?;

        let (_, gate_mat) = load_matrix_candidates(
            source,
            &layer_candidates(l, &["ffn_gate.weight"], &["mlp.gate_proj.weight"]),
        )?;
        let (_, up_mat) = load_matrix_candidates(
            source,
            &layer_candidates(l, &["ffn_up.weight"], &["mlp.up_proj.weight"]),
        )?;
        let (_, down_mat) = load_matrix_candidates(
            source,
            &layer_candidates(l, &["ffn_down.weight"], &["mlp.down_proj.weight"]),
        )?;

        let q_bias_buf = q_bias.as_ref().map(|v| ctx.upload_pod(v)).transpose()?;
        let k_bias_buf = k_bias.as_ref().map(|v| ctx.upload_pod(v)).transpose()?;
        let v_bias_buf = v_bias.as_ref().map(|v| ctx.upload_pod(v)).transpose()?;
        let q_norm_buf = q_norm.as_ref().map(|v| ctx.upload_pod(v)).transpose()?;
        let k_norm_buf = k_norm.as_ref().map(|v| ctx.upload_pod(v)).transpose()?;

        layers.push(MetalDFlash2LayerWeights {
            input_layernorm: ctx.upload_pod(&input_layernorm_v)?,
            post_attention_layernorm: ctx.upload_pod(&post_attention_layernorm_v)?,
            attn_conv,
            mlp_conv,
            q_proj: upload_metal_linear_with_gguf(
                ctx,
                kernels,
                q_mat,
                quant_mode,
                true,
                preserve_native_gguf,
            )?,
            k_proj: upload_metal_linear_with_gguf(
                ctx,
                kernels,
                k_mat,
                quant_mode,
                true,
                preserve_native_gguf,
            )?,
            v_proj: upload_metal_linear_with_gguf(
                ctx,
                kernels,
                v_mat,
                quant_mode,
                true,
                preserve_native_gguf,
            )?,
            o_proj: upload_metal_linear_with_gguf(
                ctx,
                kernels,
                o_mat,
                quant_mode,
                true,
                preserve_native_gguf,
            )?,
            q_bias,
            k_bias,
            v_bias,
            q_norm,
            k_norm,
            q_bias_buf,
            k_bias_buf,
            v_bias_buf,
            q_norm_buf,
            k_norm_buf,
            mlp_gate_up: upload_metal_gated_pair_with_gguf(
                ctx,
                kernels,
                gate_mat,
                up_mat,
                quant_mode,
                preserve_native_gguf,
            )?,
            mlp_down: upload_metal_linear_with_gguf(
                ctx,
                kernels,
                down_mat,
                quant_mode,
                true,
                preserve_native_gguf,
            )?,
        });
    }

    let n_taps = target_layer_ids.len().max(1);
    let q_dim = n_q_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let max_ctx_batch = 256usize;
    let selector_rank = selector.as_ref().map_or(0, |s| s.rank);
    let scratch = MetalDFlash2Scratch::allocate(
        ctx,
        hidden_size,
        inter_size,
        n_taps,
        q_dim,
        kv_dim,
        conv_out_rows,
        block_size,
        max_ctx_batch,
        selector_rank,
        selector_top_k,
    )?;

    let inv_freq: Vec<f32> = (0..(head_dim / 2))
        .map(|i| 1.0f32 / rope_theta.powf((2 * i) as f32 / (head_dim as f32)))
        .collect();
    let inv_freq_gpu = ctx.upload_pod(&inv_freq)?;
    let df_kernels = MetalDFlash2Kernels::compile_and_load(ctx)?;
    let ctx_k_gpu = (0..num_layers)
        .map(|_| ctx.alloc_zeroed(METAL_DFLASH_KV_CAP * kv_dim * 2))
        .collect::<Result<Vec<_>, _>>()?;
    let ctx_v_gpu = (0..num_layers)
        .map(|_| ctx.alloc_zeroed(METAL_DFLASH_KV_CAP * kv_dim * 2))
        .collect::<Result<Vec<_>, _>>()?;

    Ok(MetalDFlash2Module {
        num_layers,
        hidden_size,
        inter_size,
        n_q_heads,
        n_kv_heads,
        head_dim,
        window,
        is_causal,
        rms_eps,
        rope_theta,
        block_size,
        mask_token_id,
        group_size,
        selector_top_k,
        vocab_size,
        target_layer_ids,
        fc,
        hidden_norm,
        final_norm,
        selector,
        layers,
        inv_freq_gpu,
        ctx_k_gpu,
        ctx_v_gpu,
        kv_len: 0,
        max_ctx_batch,
        df_kernels,
        scratch,
    })
}

fn try_load_dyn_conv(
    source: &dyn TensorSource,
    ctx: &MetalContext,
    kernels: &MetalKernels,
    layer_idx: usize,
    stem: &str,
    quant_mode: DenseQuantMode,
    preserve_native_gguf: bool,
) -> Result<Option<MetalDFlash2DynConvWeights>, RuntimeError> {
    let gguf_stem = match stem {
        "attention_conv" => Some("attn_conv"),
        "mlp_conv" => Some("ffn_conv"),
        _ => None,
    };
    let mut base_cands = vec![
        format!("layers.{layer_idx}.{stem}.base_kernel"),
        format!("blk.{layer_idx}.{stem}.base_kernel"),
    ];
    let mut proj_cands = vec![
        format!("layers.{layer_idx}.{stem}.kernel_projection.weight"),
        format!("blk.{layer_idx}.{stem}.kernel_projection.weight"),
    ];
    if let Some(gs) = gguf_stem {
        base_cands.push(format!("blk.{layer_idx}.{gs}_base"));
        base_cands.push(format!("blk.{layer_idx}.{gs}.base_kernel"));
        proj_cands.push(format!("blk.{layer_idx}.{gs}_proj.weight"));
        proj_cands.push(format!("blk.{layer_idx}.{gs}.kernel_projection.weight"));
    }
    let Some((_, base_mat)) = try_load_matrix_candidates(source, &base_cands)? else {
        return Ok(None);
    };
    let (_, proj_mat) = load_matrix_candidates(source, &proj_cands)?;
    let kernel_proj = upload_metal_linear_with_gguf(
        ctx,
        kernels,
        proj_mat,
        quant_mode,
        true,
        preserve_native_gguf,
    )?;
    let base_kernel_bf16 = base_mat.to_bf16();
    let base_kernel_buf = ctx.upload_pod(&base_kernel_bf16)?;
    Ok(Some(MetalDFlash2DynConvWeights {
        base_kernel_bf16,
        base_kernel_buf,
        kernel_proj,
    }))
}

pub(crate) fn resolve_dflash_target_layers(
    explicit: Option<&[u32]>,
    target_num_layers: usize,
) -> Vec<usize> {
    if let Some(ids) = explicit
        && !ids.is_empty()
    {
        return ids
            .iter()
            .map(|&v| (v as usize).min(target_num_layers.saturating_sub(1)))
            .collect();
    }
    if target_num_layers >= 36 {
        vec![19, 23, 27, 31, 35]
    } else if target_num_layers >= 5 {
        let step = (target_num_layers / 5).max(1);
        (0..5)
            .map(|i| ((i + 1) * step - 1).min(target_num_layers - 1))
            .collect()
    } else {
        (0..target_num_layers.max(1)).collect()
    }
}

fn default_mask_token_id(target_cfg: &ModelConfig) -> u32 {
    if target_cfg.vocab_size > 248_077 {
        248_077
    } else {
        target_cfg.eos_token_ids.first().copied().unwrap_or(2)
    }
}

#[cfg(test)]
fn add_bias_rows(buf: &mut [f32], bias: &[f32], rows: usize, dim: usize) {
    for r in 0..rows {
        let row = &mut buf[r * dim..(r + 1) * dim];
        for (dst, &b) in row.iter_mut().zip(bias.iter()) {
            *dst += b;
        }
    }
}

#[cfg(test)]
fn rmsnorm_heads_inplace(x: &mut [f32], weight: &[f32], num_heads_total: usize, head_dim: usize, eps: f32) {
    for h in 0..num_heads_total {
        let row = &mut x[h * head_dim..(h + 1) * head_dim];
        let mut sq = 0.0f64;
        for &v in row.iter() {
            sq += (v as f64) * (v as f64);
        }
        let inv = (1.0 / ((sq / (head_dim as f64)) + (eps as f64)).sqrt()) as f32;
        for (idx, v) in row.iter_mut().enumerate() {
            let w = weight.get(idx).copied().unwrap_or(1.0);
            *v *= inv * w;
        }
    }
}

#[cfg(test)]
fn apply_neox_rope_inplace(
    x: &mut [f32],
    inv_freq: &[f32],
    t_count: usize,
    n_heads: usize,
    head_dim: usize,
    pos_base: usize,
) {
    let half = head_dim / 2;
    for t in 0..t_count {
        let pos = (pos_base + t) as f32;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for i in 0..half {
                let angle = pos * inv_freq[i];
                let (s, c) = angle.sin_cos();
                let x0 = x[base + i];
                let x1 = x[base + half + i];
                x[base + i] = x0 * c - x1 * s;
                x[base + half + i] = x0 * s + x1 * c;
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn block_swa_attention_f32(
    q: &[f32],
    ctx_k: &[f32],
    ctx_v: &[f32],
    blk_k: &[f32],
    blk_v: &[f32],
    ctx_len: usize,
    blk: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    window: usize,
    is_causal: bool,
) -> Vec<f32> {
    let q_dim = n_q_heads * head_dim;
    let group = (n_q_heads / n_kv_heads.max(1)).max(1);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let total_kv = ctx_len + blk;
    let mut out = vec![0.0f32; blk * q_dim];
    let mut scores = Vec::with_capacity(total_kv);

    for t in 0..blk {
        let q_abs = ctx_len + t;
        let max_kv_idx = if is_causal { q_abs } else { total_kv - 1 };
        let min_kv_idx = if window > 0 {
            q_abs.saturating_sub(window)
        } else {
            0
        };
        for h in 0..n_q_heads {
            let kv_h = h / group;
            let q_vec = &q[(t * n_q_heads + h) * head_dim..(t * n_q_heads + h + 1) * head_dim];
            scores.clear();
            let mut max_s = f32::NEG_INFINITY;
            for kv_t in min_kv_idx..=max_kv_idx {
                let k_vec = if kv_t < ctx_len {
                    &ctx_k[(kv_t * n_kv_heads + kv_h) * head_dim..(kv_t * n_kv_heads + kv_h + 1) * head_dim]
                } else {
                    let bt = kv_t - ctx_len;
                    &blk_k[(bt * n_kv_heads + kv_h) * head_dim..(bt * n_kv_heads + kv_h + 1) * head_dim]
                };
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_vec[d] * k_vec[d];
                }
                let s = dot * scale;
                if s > max_s {
                    max_s = s;
                }
                scores.push(s);
            }
            let mut sum_exp = 0.0f32;
            for s in &mut scores {
                let w = (*s - max_s).exp();
                *s = w;
                sum_exp += w;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            let out_vec = &mut out[(t * n_q_heads + h) * head_dim..(t * n_q_heads + h + 1) * head_dim];
            for (idx, kv_t) in (min_kv_idx..=max_kv_idx).enumerate() {
                let w = scores[idx] * inv_sum;
                let v_vec = if kv_t < ctx_len {
                    &ctx_v[(kv_t * n_kv_heads + kv_h) * head_dim..(kv_t * n_kv_heads + kv_h + 1) * head_dim]
                } else {
                    let bt = kv_t - ctx_len;
                    &blk_v[(bt * n_kv_heads + kv_h) * head_dim..(bt * n_kv_heads + kv_h + 1) * head_dim]
                };
                for d in 0..head_dim {
                    out_vec[d] += w * v_vec[d];
                }
            }
        }
    }
    out
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_grouped_dyn_conv_bf16(
    x_bf16: &[u16],
    delta_bf16: &[u16],
    base_k_bf16: &[u16],
    acc_opt: Option<&[u16]>,
    blk: usize,
    h_dim: usize,
    group_size: usize,
    side: usize,
) -> Vec<u16> {
    let gs = group_size.max(1);
    let num_groups = (h_dim / gs).max(1);
    let mut out = vec![0u16; blk * h_dim];
    for t in 0..blk {
        for d in 0..h_dim {
            let g = (d / gs).min(num_groups - 1);
            let b_off0 = side * 2 * h_dim + d;
            let b_off1 = (side * 2 + 1) * h_dim + d;
            let d_off0 = t * 4 * num_groups + side * 2 * num_groups + g;
            let d_off1 = t * 4 * num_groups + (side * 2 + 1) * num_groups + g;
            let c0 = bf16::from_bits(base_k_bf16[b_off0]).to_f32()
                + bf16::from_bits(delta_bf16[d_off0]).to_f32();
            let c1 = bf16::from_bits(base_k_bf16[b_off1]).to_f32()
                + bf16::from_bits(delta_bf16[d_off1]).to_f32();
            let x0 = bf16::from_bits(x_bf16[t * h_dim + d]).to_f32();
            let x1 = if t > 0 {
                bf16::from_bits(x_bf16[(t - 1) * h_dim + d]).to_f32()
            } else {
                0.0
            };
            let base_acc = acc_opt.map_or(0.0, |acc| bf16::from_bits(acc[t * h_dim + d]).to_f32());
            out[t * h_dim + d] = bf16::from_f32(base_acc + c0 * x0 + c1 * x1).to_bits();
        }
    }
    out
}

pub(crate) fn topk_from_logits(
    logits: &[f32],
    n_slots: usize,
    vocab: usize,
    k_top: usize,
) -> (Vec<f32>, Vec<u32>) {
    let mut scores = Vec::with_capacity(n_slots * k_top);
    let mut ids = Vec::with_capacity(n_slots * k_top);
    let mut row_buf: Vec<(f32, u32)> = Vec::with_capacity(k_top + 1);
    for s in 0..n_slots {
        let row = &logits[s * vocab..(s + 1) * vocab];
        row_buf.clear();
        for (tok, &val) in row.iter().enumerate() {
            if row_buf.len() < k_top {
                row_buf.push((val, tok as u32));
                if row_buf.len() == k_top {
                    row_buf.sort_by(|a, b| b.0.total_cmp(&a.0));
                }
            } else if val > row_buf[k_top - 1].0 {
                row_buf[k_top - 1] = (val, tok as u32);
                row_buf.sort_by(|a, b| b.0.total_cmp(&a.0));
            }
        }
        row_buf.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(v, id) in row_buf.iter().take(k_top) {
            scores.push(v);
            ids.push(id);
        }
        for _ in row_buf.len()..k_top {
            scores.push(f32::NEG_INFINITY);
            ids.push(0);
        }
    }
    (scores, ids)
}

#[inline]
pub(crate) fn softmax_top1_prob(scores: &[f32]) -> f32 {
    let mut max_v = f32::NEG_INFINITY;
    let mut top_v = f32::NEG_INFINITY;
    for (idx, &v) in scores.iter().enumerate() {
        if idx == 0 {
            top_v = v;
        }
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() || !top_v.is_finite() {
        return 0.5;
    }
    let mut sum_exp = 0.0f32;
    for &v in scores {
        if v.is_finite() {
            sum_exp += (v - max_v).exp();
        }
    }
    if sum_exp > 0.0 {
        ((top_v - max_v).exp() / sum_exp).clamp(0.01, 0.999)
    } else {
        0.5
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn select_candidates_with_codebooks(
    anchor_token: u32,
    cand_scores: &[f32],
    cand_ids: &[u32],
    proj_bf16: &[u16],
    pred_cb_bf16: &[u16],
    succ_cb_bf16: &[u16],
    n_slots: usize,
    k_top: usize,
    rank: usize,
    vocab: usize,
) -> (Vec<u32>, Vec<f32>) {
    let mut prev_tok = (anchor_token as usize).min(vocab.saturating_sub(1));
    let mut out_toks = Vec::with_capacity(n_slots);
    let mut out_confs = Vec::with_capacity(n_slots);
    let mut tots = vec![0.0f32; k_top];

    for s in 0..n_slots {
        let mut best_tot = f32::NEG_INFINITY;
        let mut best_id = cand_ids[s * k_top];
        for c in 0..k_top {
            let cid = (cand_ids[s * k_top + c] as usize).min(vocab.saturating_sub(1));
            let u = cand_scores[s * k_top + c];
            let mut pair_dot = 0.0f32;
            for r in 0..rank {
                pair_dot += bf16::from_bits(pred_cb_bf16[prev_tok * rank + r]).to_f32()
                    * bf16::from_bits(proj_bf16[s * rank + r]).to_f32()
                    * bf16::from_bits(succ_cb_bf16[cid * rank + r]).to_f32();
            }
            let tot = u + pair_dot;
            tots[c] = tot;
            if tot > best_tot {
                best_tot = tot;
                best_id = cand_ids[s * k_top + c];
            }
        }
        let mut sum_exp = 0.0f32;
        for &tot in &tots {
            if tot.is_finite() {
                sum_exp += (tot - best_tot).exp();
            }
        }
        let conf = if sum_exp > 0.0 {
            (1.0 / sum_exp).clamp(0.01, 0.999)
        } else {
            0.5
        };
        out_toks.push(best_id);
        out_confs.push(conf);
        prev_tok = (best_id as usize).min(vocab.saturating_sub(1));
    }

    (out_toks, out_confs)
}

#[cfg(test)]
mod tests {
    use super::{
        MetalDFlashSourcePaths, apply_grouped_dyn_conv_bf16, block_swa_attention_f32,
        resolve_dflash_target_layers, resolve_metal_dflash_paths, select_candidates_with_codebooks,
        softmax_top1_prob, topk_from_logits,
    };
    use half::bf16;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let p = std::env::temp_dir().join(format!("athanor_metal_dflash2_{tag}_{nanos}"));
        std::fs::create_dir_all(&p).expect("mkdir");
        p
    }

    #[test]
    fn resolve_metal_dflash_paths_supports_gguf_and_safetensors() {
        let root = make_temp_dir("paths");
        let model_dir = root.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        assert!(resolve_metal_dflash_paths(&model_dir, None).unwrap().is_none());

        let df_gguf = model_dir.join("qwen4-dflash.gguf");
        std::fs::write(&df_gguf, b"GGUF").unwrap();
        assert_eq!(
            resolve_metal_dflash_paths(&model_dir, None).unwrap(),
            Some(MetalDFlashSourcePaths::Gguf(df_gguf.clone()))
        );

        let st_dir = root.join("st_draft");
        std::fs::create_dir_all(&st_dir).unwrap();
        std::fs::write(st_dir.join("config.json"), b"{}").unwrap();
        std::fs::write(st_dir.join("model.safetensors"), b"{}").unwrap();
        assert_eq!(
            resolve_metal_dflash_paths(&model_dir, Some(&st_dir)).unwrap(),
            Some(MetalDFlashSourcePaths::Safetensors {
                config_path: st_dir.join("config.json"),
                weights_path: st_dir.join("model.safetensors"),
            })
        );

        // MTP/*dflash*.gguf discovery from both model root and nested quant subdir (ignoring non-dflash MTP files).
        let quant_root = root.join("qwen4_gguf");
        let quant_sub = quant_root.join("UD-Q4_K_M");
        let mtp_dir = quant_root.join("MTP");
        std::fs::create_dir_all(&quant_sub).unwrap();
        std::fs::create_dir_all(&mtp_dir).unwrap();
        let dummy_model = quant_sub.join("Qwen4-35B-A3B-UD-Q4_K_M.gguf");
        std::fs::write(&dummy_model, b"GGUF").unwrap();
        std::fs::write(mtp_dir.join("model-mtp-bf16.gguf"), b"GGUF").unwrap();
        let mtp_dflash = mtp_dir.join("dflash-Qwen4-35B-A3B-Q8_0.gguf");
        std::fs::write(&mtp_dflash, b"GGUF").unwrap();
        assert_eq!(
            resolve_metal_dflash_paths(&dummy_model, None).unwrap(),
            Some(MetalDFlashSourcePaths::Gguf(mtp_dflash.clone()))
        );
        assert_eq!(
            resolve_metal_dflash_paths(&quant_root, None).unwrap(),
            Some(MetalDFlashSourcePaths::Gguf(mtp_dflash))
        );
        let _ = std::fs::remove_dir_all(&root); // ignore: cleanup temporary test directory
    }

    #[test]
    fn dflash2_unsloth_gguf_tensor_aliases_resolve_cleanly() {
        use crate::metal::MetalKernels;
        use crate::qwen4::DenseQuantMode;
        use athanor_ir::quant::WeightFormat;
        use athanor_quant::{
            FileByteRange, GgmlType, MetalContext, QuantError, TensorMeta, TensorSource,
        };
        use std::borrow::Cow;
        use std::collections::HashMap;

        if athanor_quant::probe_metal_device(0).is_none() {
            return;
        }

        struct MockDFlashSource {
            tensors: HashMap<String, (TensorMeta, Vec<u8>)>,
        }
        impl MockDFlashSource {
            fn add_f32(&mut self, name: &str, gguf_shape: Vec<u64>, vals: &[f32]) {
                let mut bytes = Vec::with_capacity(vals.len() * 4);
                for &v in vals {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                let meta = TensorMeta {
                    name: name.to_string(),
                    shape: gguf_shape,
                    format: WeightFormat::F32,
                    dtype: None,
                    ggml_type: Some(GgmlType::F32),
                    range: FileByteRange {
                        file_index: 0,
                        offset: 0,
                        len: bytes.len() as u64,
                    },
                };
                self.tensors.insert(name.to_string(), (meta, bytes));
            }
            fn add_q8_0_zero(&mut self, name: &str, cols: usize, rows: usize) {
                let n_blocks = rows * (cols / 32);
                let bytes = vec![0u8; n_blocks * 34];
                let meta = TensorMeta {
                    name: name.to_string(),
                    shape: vec![cols as u64, rows as u64],
                    format: WeightFormat::Q8_0,
                    dtype: None,
                    ggml_type: Some(GgmlType::Q8_0),
                    range: FileByteRange {
                        file_index: 0,
                        offset: 0,
                        len: bytes.len() as u64,
                    },
                };
                self.tensors.insert(name.to_string(), (meta, bytes));
            }
        }
        impl TensorSource for MockDFlashSource {
            fn model_config(&self) -> Option<&athanor_ir::model::ModelConfig> {
                None
            }
            fn tensor_names(&self) -> Vec<&str> {
                self.tensors.keys().map(String::as_str).collect()
            }
            fn tensor_meta(&self, name: &str) -> Option<&TensorMeta> {
                self.tensors.get(name).map(|(m, _)| m)
            }
            fn tensor_bytes(&self, name: &str) -> Result<&[u8], QuantError> {
                self.tensors
                    .get(name)
                    .map(|(_, b)| b.as_slice())
                    .ok_or_else(|| QuantError::MissingTensor(name.to_string()))
            }
            fn read_tensor_cow<'a>(&'a self, name: &str) -> Result<Cow<'a, [u8]>, QuantError> {
                self.tensor_bytes(name).map(Cow::Borrowed)
            }
        }

        let ctx = MetalContext::open(0).expect("MetalContext");
        let kernels = MetalKernels::compile_and_load(&ctx).expect("MetalKernels");
        let h = 32usize;
        let inter = 32usize;
        let hd = 32usize;
        let rank = 16usize;
        let vocab = 32usize;
        let gs = 16usize;
        let mut src = MockDFlashSource {
            tensors: HashMap::new(),
        };
        src.add_q8_0_zero("fc.weight", h * 2, h);
        src.add_f32("enc.output_norm.weight", vec![h as u64], &vec![1.0f32; h]);
        src.add_f32("output_norm.weight", vec![h as u64], &vec![1.0f32; h]);
        src.add_q8_0_zero("selector_hidden.weight", h, rank);
        src.add_q8_0_zero("selector_predecessor.weight", 32, vocab);
        src.add_q8_0_zero("selector_successor.weight", 32, vocab);
        src.add_f32("blk.0.attn_norm.weight", vec![h as u64], &vec![1.0f32; h]);
        src.add_f32("blk.0.ffn_norm.weight", vec![h as u64], &vec![1.0f32; h]);
        src.add_f32("blk.0.attn_conv_base", vec![h as u64, 2, 2], &vec![0.5f32; 4 * h]);
        src.add_q8_0_zero("blk.0.attn_conv_proj.weight", h, 4 * (h / gs));
        src.add_f32("blk.0.ffn_conv_base", vec![h as u64, 2, 2], &vec![0.5f32; 4 * h]);
        src.add_q8_0_zero("blk.0.ffn_conv_proj.weight", h, 4 * (h / gs));
        src.add_q8_0_zero("blk.0.attn_q.weight", h, hd);
        src.add_q8_0_zero("blk.0.attn_k.weight", h, hd);
        src.add_q8_0_zero("blk.0.attn_v.weight", h, hd);
        src.add_q8_0_zero("blk.0.attn_output.weight", hd, h);
        src.add_f32("blk.0.attn_q_norm.weight", vec![hd as u64], &vec![1.0f32; hd]);
        src.add_f32("blk.0.attn_k_norm.weight", vec![hd as u64], &vec![1.0f32; hd]);
        src.add_q8_0_zero("blk.0.ffn_gate.weight", h, inter);
        src.add_q8_0_zero("blk.0.ffn_up.weight", h, inter);
        src.add_q8_0_zero("blk.0.ffn_down.weight", inter, h);

        let mut df = super::build_metal_dflash2_from_source(
            &src,
            &ctx,
            &kernels,
            1,
            h,
            inter,
            1,
            1,
            hd,
            64,
            true,
            1e-6,
            10000.0,
            8,
            0,
            gs,
            4,
            vocab,
            vec![0, 1],
            DenseQuantMode::Bf16,
            true,
        )
        .expect("Unsloth DFlash GGUF tensor aliases must load cleanly");
        assert!(df.selector.is_some());
        assert_eq!(df.layers.len(), 1);
        assert!(df.layers[0].attn_conv.is_some());
        assert!(df.layers[0].mlp_conv.is_some());

        let taps = vec![bf16::from_f32(0.1).to_bits(); 2 * 2 * h];
        df.ingest_context_taps(&ctx, &kernels, &taps, 2)
            .expect("single-CB gpu ingest_context_taps");
        assert_eq!(df.kv_len(), 2);
        let emb_raw = vec![bf16::from_f32(0.1).to_bits(); vocab * h];
        let emb_buf = ctx.upload_pod(&emb_raw).unwrap();
        let lm_head = crate::metal::weights::MetalLinear::Bf16 {
            w: ctx.upload_pod(&emb_raw).unwrap(),
            rows: vocab as u32,
            cols: h as u32,
        };
        let draft = df
            .draft_block(&ctx, &kernels, &emb_buf, &lm_head, 0.0, 1, 7)
            .expect("single-CB gpu draft_block");
        assert_eq!(draft.tokens.len(), 7);
        df.truncate_kv(1);
        assert_eq!(df.kv_len(), 1);
    }

    #[test]
    fn dflash2_candidate_selector_dyn_conv_and_swa_masking_parity() {
        assert_eq!(resolve_dflash_target_layers(None, 40), vec![19, 23, 27, 31, 35]);
        assert_eq!(resolve_dflash_target_layers(Some(&[2, 9, 99]), 16), vec![2, 9, 15]);

        // Verify candidate_selector bigram override + softmax confidence normalization.
        let logits = vec![2.0f32, 1.5, 0.1, 0.2, 1.9, 1.8];
        let (cand_scores, cand_ids) = topk_from_logits(&logits, 2, 3, 2);
        assert_eq!(cand_ids, vec![0, 1, 1, 2]);
        assert!((softmax_top1_prob(&cand_scores[0..2]) - (1.0 / (1.0 + (-0.5f32).exp()))).abs() < 1e-4);

        let pred_cb = vec![bf16::from_f32(1.0).to_bits(); 3 * 2];
        let mut succ_cb = vec![bf16::from_f32(0.0).to_bits(); 3 * 2];
        succ_cb[2] = bf16::from_f32(3.0).to_bits();
        succ_cb[3] = bf16::from_f32(3.0).to_bits();
        let proj = vec![bf16::from_f32(1.0).to_bits(); 2 * 2];
        let (toks, confs) = select_candidates_with_codebooks(
            0,
            &cand_scores,
            &cand_ids,
            &proj,
            &pred_cb,
            &succ_cb,
            2,
            2,
            2,
            3,
        );
        assert_eq!(toks, vec![1, 1]);
        assert!(confs[0] > 0.99);

        // Verify grouped dynamic conv side=0 and side=1 residual accumulation.
        let x = vec![
            bf16::from_f32(1.0).to_bits(),
            bf16::from_f32(2.0).to_bits(),
            bf16::from_f32(3.0).to_bits(),
            bf16::from_f32(4.0).to_bits(),
        ];
        let delta = vec![bf16::from_f32(0.5).to_bits(); 2 * 4];
        let mut base = vec![bf16::from_f32(0.5).to_bits(); 4 * 2];
        base[0] = bf16::from_f32(1.5).to_bits();
        let out = apply_grouped_dyn_conv_bf16(&x, &delta, &base, None, 2, 2, 2, 0);
        assert!((bf16::from_bits(out[0]).to_f32() - 2.0).abs() < 1e-2);
        assert!((bf16::from_bits(out[2]).to_f32() - 7.0).abs() < 1e-2);

        // Verify causal vs bidirectional DFlash block masking.
        let q = vec![1.0f32; 4 * 2];
        let k = vec![1.0f32; 4 * 2];
        let mut v = vec![0.0f32; 4 * 2];
        v[6] = 8.0;
        v[7] = 8.0;
        let causal = block_swa_attention_f32(&q, &[], &[], &k, &v, 0, 4, 1, 1, 2, 16, true);
        let non_causal = block_swa_attention_f32(&q, &[], &[], &k, &v, 0, 4, 1, 1, 2, 16, false);
        assert_eq!(causal[0], 0.0);
        assert!(non_causal[0] > 1.5);
    }

    #[test]
    fn dflash2_gpu_single_cb_kernels_match_cpu_reference() {
        use super::{
            MetalDFlash2Kernels, MslQwen4DflashDynConvParams, MslQwen4DflashQkNormRopeParams,
            MslQwen4DflashSwaAttnParams, add_bias_rows, apply_neox_rope_inplace,
            rmsnorm_heads_inplace,
        };
        use crate::metal::forward::tg_1d;
        use crate::unified::weights::f32_slice_to_bf16_bits;
        use athanor_quant::{MetalContext, MtlSize};

        let Ok(ctx) = MetalContext::open(0) else {
            return;
        };
        let dfk = MetalDFlash2Kernels::compile_and_load(&ctx).expect("compile dflash2 kernels");

        // 1) Grouped dynamic conv GPU vs CPU parity (side=0 without acc and side=1 with acc).
        let blk = 4usize;
        let h_dim = 16usize;
        let group_size = 4usize;
        let num_groups = h_dim / group_size;
        let x_bf16: Vec<u16> = (0..(blk * h_dim))
            .map(|i| bf16::from_f32(((i % 11) as f32 - 5.0) * 0.25).to_bits())
            .collect();
        let delta_bf16: Vec<u16> = (0..(blk * 4 * num_groups))
            .map(|i| bf16::from_f32(((i % 7) as f32 - 3.0) * 0.1).to_bits())
            .collect();
        let base_bf16: Vec<u16> = (0..(4 * h_dim))
            .map(|i| bf16::from_f32(((i % 9) as f32 - 4.0) * 0.15).to_bits())
            .collect();
        let acc_bf16: Vec<u16> = (0..(blk * h_dim))
            .map(|i| bf16::from_f32(((i % 5) as f32) * 0.3).to_bits())
            .collect();
        let x_buf = ctx.upload_pod(&x_bf16).unwrap();
        let delta_buf = ctx.upload_pod(&delta_bf16).unwrap();
        let base_buf = ctx.upload_pod(&base_bf16).unwrap();
        let acc_buf = ctx.upload_pod(&acc_bf16).unwrap();
        let out0_buf = ctx.alloc_zeroed(blk * h_dim * 2).unwrap();
        let out1_buf = ctx.alloc_zeroed(blk * h_dim * 2).unwrap();
        {
            let mut cmd = ctx.command_buffer_unretained().unwrap();
            let mut enc = cmd.compute_encoder().unwrap();
            let p0 = MslQwen4DflashDynConvParams {
                blk: blk as u32,
                h_dim: h_dim as u32,
                group_size: group_size as u32,
                side: 0,
                has_acc: 0,
                _pad0: 0,
            };
            enc.set_pipeline(&dfk.grouped_dyn_conv_bf16);
            enc.set_buffer(0, &x_buf, 0);
            enc.set_buffer(1, &delta_buf, 0);
            enc.set_buffer(2, &base_buf, 0);
            enc.set_buffer(3, &acc_buf, 0);
            enc.set_buffer(4, &out0_buf, 0);
            enc.set_bytes(5, &p0);
            enc.dispatch_threadgroups(MtlSize::grid_2d(h_dim.div_ceil(256), blk), tg_1d(256));

            let p1 = MslQwen4DflashDynConvParams {
                blk: blk as u32,
                h_dim: h_dim as u32,
                group_size: group_size as u32,
                side: 1,
                has_acc: 1,
                _pad0: 0,
            };
            enc.set_pipeline(&dfk.grouped_dyn_conv_bf16);
            enc.set_buffer(0, &x_buf, 0);
            enc.set_buffer(1, &delta_buf, 0);
            enc.set_buffer(2, &base_buf, 0);
            enc.set_buffer(3, &acc_buf, 0);
            enc.set_buffer(4, &out1_buf, 0);
            enc.set_bytes(5, &p1);
            enc.dispatch_threadgroups(MtlSize::grid_2d(h_dim.div_ceil(256), blk), tg_1d(256));
            enc.end();
            cmd.commit_and_wait().unwrap();
        }
        let mut gpu0 = vec![0u16; blk * h_dim];
        let mut gpu1 = vec![0u16; blk * h_dim];
        out0_buf.read_pod(0, &mut gpu0).unwrap();
        out1_buf.read_pod(0, &mut gpu1).unwrap();
        let cpu0 = apply_grouped_dyn_conv_bf16(&x_bf16, &delta_bf16, &base_bf16, None, blk, h_dim, group_size, 0);
        let cpu1 = apply_grouped_dyn_conv_bf16(&x_bf16, &delta_bf16, &base_bf16, Some(&acc_bf16), blk, h_dim, group_size, 1);
        for i in 0..gpu0.len() {
            let d0 = (bf16::from_bits(gpu0[i]).to_f32() - bf16::from_bits(cpu0[i]).to_f32()).abs();
            let d1 = (bf16::from_bits(gpu1[i]).to_f32() - bf16::from_bits(cpu1[i]).to_f32()).abs();
            assert!(d0 < 1e-2, "dyn_conv side=0 mismatch idx {i}: {d0}");
            assert!(d1 < 1e-2, "dyn_conv side=1 mismatch idx {i}: {d1}");
        }

        // 2) QK norm + NeoX RoPE + Block SWA Attention GPU vs CPU parity.
        let n_q = 4usize;
        let n_kv = 2usize;
        let hd = 8usize;
        let ctx_len = 5usize;
        let pos_base = ctx_len;
        let q_dim = n_q * hd;
        let kv_dim = n_kv * hd;
        let q_init: Vec<f32> = (0..(blk * q_dim)).map(|i| ((i % 13) as f32 - 6.0) * 0.2).collect();
        let k_init: Vec<f32> = (0..(blk * kv_dim)).map(|i| ((i % 11) as f32 - 5.0) * 0.2).collect();
        let v_init: Vec<f32> = (0..(blk * kv_dim)).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let ctx_k: Vec<f32> = (0..(ctx_len * kv_dim)).map(|i| ((i % 9) as f32 - 4.0) * 0.15).collect();
        let ctx_v: Vec<f32> = (0..(ctx_len * kv_dim)).map(|i| ((i % 5) as f32 - 2.0) * 0.3).collect();
        let qb: Vec<f32> = (0..q_dim).map(|i| (i as f32) * 0.01).collect();
        let kb: Vec<f32> = (0..kv_dim).map(|i| (i as f32) * -0.02).collect();
        let vb: Vec<f32> = (0..kv_dim).map(|i| (i as f32) * 0.015).collect();
        let qn: Vec<f32> = (0..hd).map(|i| 0.9 + 0.05 * (i as f32)).collect();
        let kn: Vec<f32> = (0..hd).map(|i| 1.1 - 0.04 * (i as f32)).collect();
        let inv_freq: Vec<f32> = (0..(hd / 2)).map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / (hd as f32))).collect();

        let q_buf = ctx.upload_pod(&f32_slice_to_bf16_bits(&q_init)).unwrap();
        let k_buf = ctx.upload_pod(&f32_slice_to_bf16_bits(&k_init)).unwrap();
        let v_buf = ctx.upload_pod(&f32_slice_to_bf16_bits(&v_init)).unwrap();
        let ctx_k_buf = ctx.upload_pod(&f32_slice_to_bf16_bits(&ctx_k)).unwrap();
        let ctx_v_buf = ctx.upload_pod(&f32_slice_to_bf16_bits(&ctx_v)).unwrap();
        let qb_buf = ctx.upload_pod(&qb).unwrap();
        let kb_buf = ctx.upload_pod(&kb).unwrap();
        let vb_buf = ctx.upload_pod(&vb).unwrap();
        let qn_buf = ctx.upload_pod(&qn).unwrap();
        let kn_buf = ctx.upload_pod(&kn).unwrap();
        let inv_buf = ctx.upload_pod(&inv_freq).unwrap();
        let attn_out_buf = ctx.alloc_zeroed(blk * q_dim * 2).unwrap();
        {
            let mut cmd = ctx.command_buffer_unretained().unwrap();
            let mut enc = cmd.compute_encoder().unwrap();
            let qk_p = MslQwen4DflashQkNormRopeParams {
                t_count: blk as u32,
                n_q_heads: n_q as u32,
                n_kv_heads: n_kv as u32,
                head_dim: hd as u32,
                pos_base: pos_base as u32,
                dst_kv_offset: 0,
                rms_eps: 1e-6,
                has_q: 1,
                has_q_bias: 1,
                has_k_bias: 1,
                has_v_bias: 1,
                has_q_norm: 1,
                has_k_norm: 1,
                _pad0: 0,
            };
            enc.set_pipeline(&dfk.qk_norm_rope_kv_bf16);
            enc.set_buffer(0, &q_buf, 0);
            enc.set_buffer(1, &k_buf, 0);
            enc.set_buffer(2, &v_buf, 0);
            enc.set_buffer(3, &k_buf, 0);
            enc.set_buffer(4, &v_buf, 0);
            enc.set_buffer(5, &qb_buf, 0);
            enc.set_buffer(6, &kb_buf, 0);
            enc.set_buffer(7, &vb_buf, 0);
            enc.set_buffer(8, &qn_buf, 0);
            enc.set_buffer(9, &kn_buf, 0);
            enc.set_buffer(10, &inv_buf, 0);
            enc.set_bytes(11, &qk_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_q + 2 * n_kv, blk), tg_1d(256));
            enc.memory_barrier_buffers();

            let swa_p = MslQwen4DflashSwaAttnParams {
                ctx_len: ctx_len as u32,
                blk: blk as u32,
                n_q_heads: n_q as u32,
                n_kv_heads: n_kv as u32,
                head_dim: hd as u32,
                window: 6,
                is_causal: 0,
                _pad0: 0,
            };
            enc.set_pipeline(&dfk.block_swa_attn_bf16);
            enc.set_buffer(0, &q_buf, 0);
            enc.set_buffer(1, &ctx_k_buf, 0);
            enc.set_buffer(2, &ctx_v_buf, 0);
            enc.set_buffer(3, &k_buf, 0);
            enc.set_buffer(4, &v_buf, 0);
            enc.set_buffer(5, &attn_out_buf, 0);
            enc.set_bytes(6, &swa_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_q, blk), tg_1d(256));
            enc.end();
            cmd.commit_and_wait().unwrap();
        }

        let mut q_cpu = q_init.clone();
        let mut k_cpu = k_init.clone();
        let mut v_cpu = v_init.clone();
        add_bias_rows(&mut q_cpu, &qb, blk, q_dim);
        add_bias_rows(&mut k_cpu, &kb, blk, kv_dim);
        add_bias_rows(&mut v_cpu, &vb, blk, kv_dim);
        rmsnorm_heads_inplace(&mut q_cpu, &qn, blk * n_q, hd, 1e-6);
        rmsnorm_heads_inplace(&mut k_cpu, &kn, blk * n_kv, hd, 1e-6);
        apply_neox_rope_inplace(&mut q_cpu, &inv_freq, blk, n_q, hd, pos_base);
        apply_neox_rope_inplace(&mut k_cpu, &inv_freq, blk, n_kv, hd, pos_base);
        let cpu_attn = block_swa_attention_f32(&q_cpu, &ctx_k, &ctx_v, &k_cpu, &v_cpu, ctx_len, blk, n_q, n_kv, hd, 6, false);

        let mut gpu_attn_bf16 = vec![0u16; blk * q_dim];
        attn_out_buf.read_pod(0, &mut gpu_attn_bf16).unwrap();
        for (i, (&got, &want)) in gpu_attn_bf16.iter().zip(cpu_attn.iter()).enumerate() {
            let err = (bf16::from_bits(got).to_f32() - want).abs();
            assert!(err < 3e-2, "gpu block_swa_attn mismatch idx {i}: err={err}");
        }
    }
}

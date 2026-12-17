use crate::backend::{WeightMatrix, layer_candidates};
use crate::engine::RuntimeError;
use crate::qwen4::weights::{quantize_bf16_matrix_fns, quantize_staged_bf16_fns, upload_slice};
use crate::qwen4::{DenseQuantMode, GgufNativeKind, GpuQuantScratch, QuantLinear};
use crate::unified::UnifiedKernels;
use danlu_ir::model::{DType, LayerAttentionSpec, LayerKind, ModelConfig};
use danlu_ir::quant::{SmartQuantPolicy, SmartQuantTier, WeightFormat};
use danlu_quant::blocks::{
    BlockIq4Xs, BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8_0, KVALUES_IQ4NL, QuantFormat, UE4M3_LUT,
};
use danlu_quant::{
    CudaBuffer, CudaDriverContext, CudaStream, GgmlType, QuantError, TensorMeta, TensorSource,
};
use half::{bf16, f16};

pub enum UnifiedGatedPair {
    Bf16 {
        w: CudaBuffer,
        inter: u32,
        cols: u32,
    },
    Fp8 {
        w: CudaBuffer,
        scales: CudaBuffer,
        inter: u32,
        cols: u32,
    },
    Nvfp4 {
        packed: CudaBuffer,
        scales: CudaBuffer,
        scale2: CudaBuffer,
        inter: u32,
        cols: u32,
        use_hadamard: u32,
    },
    GgufNative {
        gate_w: CudaBuffer,
        gate_kind: GgufNativeKind,
        up_w: CudaBuffer,
        up_kind: GgufNativeKind,
        inter: u32,
        cols: u32,
    },
    Exl3 {
        gate: Box<QuantLinear>,
        up: Box<QuantLinear>,
        inter: u32,
        cols: u32,
    },
}

impl UnifiedGatedPair {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Bf16 { w, .. } => w.bytes,
            Self::Fp8 { w, scales, .. } => w.bytes + scales.bytes,
            Self::Nvfp4 {
                packed,
                scales,
                scale2,
                ..
            } => packed.bytes + scales.bytes + scale2.bytes,
            Self::GgufNative { gate_w, up_w, .. } => gate_w.bytes + up_w.bytes,
            Self::Exl3 { gate, up, .. } => gate.byte_len() + up.byte_len(),
        }
    }
}

pub enum UnifiedExperts {
    Bf16 {
        gate_up_w: CudaBuffer,
        down_w: CudaBuffer,
    },
    Fp8 {
        gate_up_w: CudaBuffer,
        gate_up_scales: CudaBuffer,
        down_w: CudaBuffer,
        down_scales: CudaBuffer,
    },
    Nvfp4 {
        gate_up_packed: CudaBuffer,
        gate_up_scales: CudaBuffer,
        gate_scale2: CudaBuffer,
        up_scale2: CudaBuffer,
        down_packed: CudaBuffer,
        down_scales: CudaBuffer,
        down_scale2: CudaBuffer,
    },
    Exl3 {
        gate_trellis: CudaBuffer,
        gate_suh: CudaBuffer,
        gate_svh: CudaBuffer,
        up_trellis: CudaBuffer,
        up_suh: CudaBuffer,
        up_svh: CudaBuffer,
        down_trellis: CudaBuffer,
        down_suh: CudaBuffer,
        down_svh: CudaBuffer,
        cb_id: u32,
    },
}

impl UnifiedExperts {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Bf16 { gate_up_w, down_w } => gate_up_w.bytes + down_w.bytes,
            Self::Fp8 {
                gate_up_w,
                gate_up_scales,
                down_w,
                down_scales,
            } => gate_up_w.bytes + gate_up_scales.bytes + down_w.bytes + down_scales.bytes,
            Self::Nvfp4 {
                gate_up_packed,
                gate_up_scales,
                gate_scale2,
                up_scale2,
                down_packed,
                down_scales,
                down_scale2,
            } => {
                gate_up_packed.bytes
                    + gate_up_scales.bytes
                    + gate_scale2.bytes
                    + up_scale2.bytes
                    + down_packed.bytes
                    + down_scales.bytes
                    + down_scale2.bytes
            }
            Self::Exl3 {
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
                gate_trellis.bytes
                    + gate_suh.bytes
                    + gate_svh.bytes
                    + up_trellis.bytes
                    + up_suh.bytes
                    + up_svh.bytes
                    + down_trellis.bytes
                    + down_suh.bytes
                    + down_svh.bytes
            }
        }
    }
}

pub struct UnifiedMoeWeights {
    pub router_w: QuantLinear,
    pub experts: UnifiedExperts,
    pub shared_gate_up: Option<UnifiedGatedPair>,
    pub shared_down: Option<QuantLinear>,
    pub shared_gate_w: Option<CudaBuffer>,
    pub num_experts: u32,
    pub top_k: u32,
    pub expert_inter: u32,
    pub shared_inter: u32,
    pub norm_topk_prob: bool,
}

impl UnifiedMoeWeights {
    pub fn byte_len(&self) -> usize {
        self.router_w.byte_len()
            + self.experts.byte_len()
            + self
                .shared_gate_up
                .as_ref()
                .map_or(0, UnifiedGatedPair::byte_len)
            + self.shared_down.as_ref().map_or(0, QuantLinear::byte_len)
            + self.shared_gate_w.as_ref().map_or(0, |b| b.bytes)
    }
}

#[allow(clippy::large_enum_variant)]
pub enum UnifiedFfnWeights {
    Dense {
        gate_up: UnifiedGatedPair,
        down: QuantLinear,
        inter: u32,
    },
    Moe(Box<UnifiedMoeWeights>),
}

impl UnifiedFfnWeights {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Dense { gate_up, down, .. } => gate_up.byte_len() + down.byte_len(),
            Self::Moe(moe) => moe.byte_len(),
        }
    }
}

pub struct UnifiedMlaWeights {
    pub inv_freq_dev: CudaBuffer,
    pub q_proj: Option<QuantLinear>,
    pub q_a_proj: Option<QuantLinear>,
    pub q_a_norm: Option<CudaBuffer>,
    pub q_b_proj: Option<QuantLinear>,
    pub kv_a_proj: QuantLinear,
    pub kv_a_norm: CudaBuffer,
    pub w_uk: CudaBuffer,
    pub w_uv: CudaBuffer,
    pub o_proj: QuantLinear,
}

impl UnifiedMlaWeights {
    pub fn byte_len(&self) -> usize {
        self.inv_freq_dev.bytes
            + self.q_proj.as_ref().map_or(0, QuantLinear::byte_len)
            + self.q_a_proj.as_ref().map_or(0, QuantLinear::byte_len)
            + self.q_a_norm.as_ref().map_or(0, |b| b.bytes)
            + self.q_b_proj.as_ref().map_or(0, QuantLinear::byte_len)
            + self.kv_a_proj.byte_len()
            + self.kv_a_norm.bytes
            + self.w_uk.bytes
            + self.w_uv.bytes
            + self.o_proj.byte_len()
    }
}

pub struct UnifiedLayerWeights {
    pub kv_layer_idx: usize,
    pub shared_kv_source_layer: Option<usize>,
    pub attn_spec: LayerAttentionSpec,
    pub inv_freq_dev: CudaBuffer,
    pub attn_norm: CudaBuffer,
    pub q_proj: QuantLinear,
    pub k_proj: QuantLinear,
    pub v_proj: Option<QuantLinear>,
    pub o_proj: QuantLinear,
    pub q_bias: Option<CudaBuffer>,
    pub k_bias: Option<CudaBuffer>,
    pub v_bias: Option<CudaBuffer>,
    pub q_norm: Option<CudaBuffer>,
    pub k_norm: Option<CudaBuffer>,
    pub mla: Option<Box<UnifiedMlaWeights>>,
    pub post_attn_norm: Option<CudaBuffer>,
    pub ffn_norm: CudaBuffer,
    pub ffn: UnifiedFfnWeights,
    pub post_ffn_norm: Option<CudaBuffer>,
    pub layer_scalar: f32,
}

impl UnifiedLayerWeights {
    pub fn byte_len(&self) -> usize {
        self.inv_freq_dev.bytes
            + self.attn_norm.bytes
            + self.q_proj.byte_len()
            + self.k_proj.byte_len()
            + self.v_proj.as_ref().map_or(0, QuantLinear::byte_len)
            + self.o_proj.byte_len()
            + self.q_bias.as_ref().map_or(0, |b| b.bytes)
            + self.k_bias.as_ref().map_or(0, |b| b.bytes)
            + self.v_bias.as_ref().map_or(0, |b| b.bytes)
            + self.q_norm.as_ref().map_or(0, |b| b.bytes)
            + self.k_norm.as_ref().map_or(0, |b| b.bytes)
            + self.mla.as_ref().map_or(0, |m| m.byte_len())
            + self.post_attn_norm.as_ref().map_or(0, |b| b.bytes)
            + self.ffn_norm.bytes
            + self.ffn.byte_len()
            + self.post_ffn_norm.as_ref().map_or(0, |b| b.bytes)
    }
}

pub struct UnifiedWeights {
    pub quant_mode: DenseQuantMode,
    pub embed_bf16: CudaBuffer,
    pub layers: Vec<UnifiedLayerWeights>,
    pub final_norm: CudaBuffer,
    pub lm_head: QuantLinear,
    pub lm_head_nvfp4_scale2: Option<f32>,
    pub total_vram_bytes: usize,
}

#[inline]
fn signed_e4m3_to_f32(b: u8) -> f32 {
    let mag = UE4M3_LUT[(b & 0x7F) as usize];
    if (b & 0x80) != 0 { -mag } else { mag }
}

pub(crate) fn infer_rows_cols(meta: &TensorMeta) -> Result<(usize, usize), RuntimeError> {
    let is_gguf = meta.ggml_type.is_some();
    if meta.shape.is_empty() {
        return Err(QuantError::InvalidShape(format!("{} empty shape", meta.name)).into());
    }
    if meta.shape.len() == 1 {
        Ok((1, meta.shape[0] as usize))
    } else if is_gguf {
        let cols = meta.shape[0] as usize;
        let mut rows = 1usize;
        for &d in &meta.shape[1..] {
            rows = rows.saturating_mul(d as usize);
        }
        Ok((rows, cols))
    } else {
        let rows = meta.shape[0] as usize;
        let mut cols = 1usize;
        for &d in &meta.shape[1..] {
            cols = cols.saturating_mul(d as usize);
        }
        Ok((rows, cols))
    }
}

fn find_fp8_scale_tensor(source: &dyn TensorSource, name: &str) -> Option<(TensorMeta, Vec<f32>)> {
    let mut cands = Vec::with_capacity(6);
    if let Some(stem) = name.strip_suffix(".weight") {
        cands.push(format!("{stem}.weight_scale_inv"));
        cands.push(format!("{stem}.weight_scale"));
        cands.push(format!("{stem}.scale"));
    }
    cands.push(format!("{name}_scale_inv"));
    cands.push(format!("{name}_scale"));
    for cname in cands {
        if let Some(smeta) = source.tensor_meta(&cname)
            && let Ok(sbytes) = source.read_tensor_cow(&cname)
            && let Ok(mat) = WeightMatrix::from_tensor(smeta, &sbytes)
            && let Ok(vals) = mat.to_f32_vec()
        {
            return Some((smeta.clone(), vals));
        }
    }
    None
}

pub(crate) enum DecodedMatrix {
    Bf16 {
        rows: usize,
        cols: usize,
        bf16: Vec<u16>,
    },
    PreFp8 {
        rows: usize,
        cols: usize,
        w_u8: Vec<u8>,
        row_scales: Vec<f32>,
    },
    RawQ4K {
        rows: usize,
        cols: usize,
        bytes: Vec<u8>,
    },
    RawIq4Nl {
        rows: usize,
        cols: usize,
        bytes: Vec<u8>,
    },
    RawIq4Xs {
        rows: usize,
        cols: usize,
        bytes: Vec<u8>,
    },
    RawQ5K {
        rows: usize,
        cols: usize,
        bytes: Vec<u8>,
    },
    RawQ6K {
        rows: usize,
        cols: usize,
        bytes: Vec<u8>,
    },
    RawQ8_0 {
        rows: usize,
        cols: usize,
        bytes: Vec<u8>,
    },
    RawExl3 {
        rows: usize,
        cols: usize,
        k_bits: u32,
        cb_id: u32,
        trellis: Vec<u8>,
        suh: Vec<u8>,
        svh: Vec<u8>,
    },
    RawMlxAffine {
        rows: usize,
        cols: usize,
        bits: u8,
        group_size: u16,
        w_bytes: Vec<u8>,
        scales_bf16: Vec<u16>,
        biases_bf16: Vec<u16>,
    },
}

fn raw_iq4nl_to_f32(rows: usize, cols: usize, bytes: &[u8]) -> Vec<f32> {
    let blocks_per_row = cols / 32;
    let total_blocks = rows * blocks_per_row;
    let mut out = Vec::with_capacity(rows * cols);
    for b in 0..total_blocks {
        let off = b * 18;
        let d = f16::from_bits(u16::from_le_bytes([bytes[off], bytes[off + 1]])).to_f32();
        let qs = &bytes[off + 2..off + 18];
        for &q in qs {
            out.push(d * (KVALUES_IQ4NL[(q & 0x0F) as usize] as f32));
        }
        for &q in qs {
            out.push(d * (KVALUES_IQ4NL[(q >> 4) as usize] as f32));
        }
    }
    out
}

fn raw_iq4nl_to_bf16(rows: usize, cols: usize, bytes: &[u8]) -> Vec<u16> {
    raw_iq4nl_to_f32(rows, cols, bytes)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_bits())
        .collect()
}

fn raw_blocks_to_bf16<B: QuantFormat + bytemuck::Pod>(
    rows: usize,
    cols: usize,
    bytes: &[u8],
) -> Vec<u16> {
    let total_elems = rows * cols;
    let mut out = vec![0u16; total_elems];
    let blk_elems = B::BLOCK_ELEMS;
    let blk_bytes = B::BLOCK_BYTES;
    let total_blocks = bytes.len() / blk_bytes;
    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(total_blocks.max(1));
    if total_elems >= 65_536 && workers > 1 {
        let blks_per_worker = total_blocks.div_ceil(workers);
        std::thread::scope(|scope| {
            for (w, out_chunk) in out.chunks_mut(blks_per_worker * blk_elems).enumerate() {
                let b_start = w * blks_per_worker;
                let b_count = (out_chunk.len() / blk_elems).min(total_blocks.saturating_sub(b_start));
                let src_slice = &bytes[b_start * blk_bytes..(b_start + b_count) * blk_bytes];
                scope.spawn(move || {
                    let mut f32_blk = [0.0f32; 256];
                    for (bi, chunk) in src_slice.chunks_exact(blk_bytes).enumerate() {
                        let blk: B = bytemuck::pod_read_unaligned(chunk);
                        if blk.dequantize_block(&mut f32_blk[..blk_elems]).is_ok() {
                            let dst = &mut out_chunk[bi * blk_elems..(bi + 1) * blk_elems];
                            for (d, &v) in dst.iter_mut().zip(&f32_blk[..blk_elems]) {
                                *d = bf16::from_f32(v).to_bits();
                            }
                        }
                    }
                });
            }
        });
    } else {
        let mut f32_blk = [0.0f32; 256];
        for (bi, chunk) in bytes.chunks_exact(blk_bytes).enumerate() {
            let blk: B = bytemuck::pod_read_unaligned(chunk);
            if blk.dequantize_block(&mut f32_blk[..blk_elems]).is_ok() {
                let dst = &mut out[bi * blk_elems..(bi + 1) * blk_elems];
                for (d, &v) in dst.iter_mut().zip(&f32_blk[..blk_elems]) {
                    *d = bf16::from_f32(v).to_bits();
                }
            }
        }
    }
    out
}

fn raw_blocks_to_f32<B: QuantFormat + bytemuck::Pod>(
    rows: usize,
    cols: usize,
    bytes: &[u8],
) -> Vec<f32> {
    let total_elems = rows * cols;
    let mut out = vec![0.0f32; total_elems];
    let blk_elems = B::BLOCK_ELEMS;
    let blk_bytes = B::BLOCK_BYTES;
    let total_blocks = bytes.len() / blk_bytes;
    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(total_blocks.max(1));
    if total_elems >= 65_536 && workers > 1 {
        let blks_per_worker = total_blocks.div_ceil(workers);
        std::thread::scope(|scope| {
            for (w, out_chunk) in out.chunks_mut(blks_per_worker * blk_elems).enumerate() {
                let b_start = w * blks_per_worker;
                let b_count = (out_chunk.len() / blk_elems).min(total_blocks.saturating_sub(b_start));
                let src_slice = &bytes[b_start * blk_bytes..(b_start + b_count) * blk_bytes];
                scope.spawn(move || {
                    for (bi, chunk) in src_slice.chunks_exact(blk_bytes).enumerate() {
                        let blk: B = bytemuck::pod_read_unaligned(chunk);
                        if blk
                            .dequantize_block(&mut out_chunk[bi * blk_elems..(bi + 1) * blk_elems])
                            .is_err()
                        {
                            break;
                        }
                    }
                });
            }
        });
    } else {
        for (bi, chunk) in bytes.chunks_exact(blk_bytes).enumerate() {
            let blk: B = bytemuck::pod_read_unaligned(chunk);
            if blk
                .dequantize_block(&mut out[bi * blk_elems..(bi + 1) * blk_elems])
                .is_err()
            {
                break;
            }
        }
    }
    out
}

fn split_raw_head_halves(
    bytes: &[u8],
    num_heads: usize,
    head_dim: usize,
    cols: usize,
    block_elems: usize,
    block_bytes: usize,
) -> Result<(Vec<u8>, Vec<u8>), RuntimeError> {
    if !cols.is_multiple_of(block_elems) {
        return Err(RuntimeError::InvalidPlan(format!(
            "split_interleaved_head_halves requires cols={cols} divisible by {block_elems}"
        )));
    }
    let half_rows = num_heads * head_dim;
    let row_bytes = (cols / block_elems) * block_bytes;
    let head_bytes = head_dim * row_bytes;
    let mut left = Vec::with_capacity(half_rows * row_bytes);
    let mut right = Vec::with_capacity(half_rows * row_bytes);
    for h in 0..num_heads {
        let q0 = h * 2 * head_bytes;
        let g0 = q0 + head_bytes;
        left.extend_from_slice(&bytes[q0..q0 + head_bytes]);
        right.extend_from_slice(&bytes[g0..g0 + head_bytes]);
    }
    Ok((left, right))
}

impl DecodedMatrix {
    pub(crate) fn rows(&self) -> usize {
        match self {
            Self::Bf16 { rows, .. }
            | Self::PreFp8 { rows, .. }
            | Self::RawQ4K { rows, .. }
            | Self::RawIq4Nl { rows, .. }
            | Self::RawIq4Xs { rows, .. }
            | Self::RawQ5K { rows, .. }
            | Self::RawQ6K { rows, .. }
            | Self::RawQ8_0 { rows, .. }
            | Self::RawExl3 { rows, .. }
            | Self::RawMlxAffine { rows, .. } => *rows,
        }
    }

    pub(crate) fn cols(&self) -> usize {
        match self {
            Self::Bf16 { cols, .. }
            | Self::PreFp8 { cols, .. }
            | Self::RawQ4K { cols, .. }
            | Self::RawIq4Nl { cols, .. }
            | Self::RawIq4Xs { cols, .. }
            | Self::RawQ5K { cols, .. }
            | Self::RawQ6K { cols, .. }
            | Self::RawQ8_0 { cols, .. }
            | Self::RawExl3 { cols, .. }
            | Self::RawMlxAffine { cols, .. } => *cols,
        }
    }

    pub(crate) fn to_bf16(&self) -> Vec<u16> {
        match self {
            Self::Bf16 { bf16, .. } => bf16.clone(),
            Self::PreFp8 {
                rows,
                cols,
                w_u8,
                row_scales,
            } => {
                let mut out = Vec::with_capacity(rows * cols);
                for r in 0..*rows {
                    let s = row_scales[r];
                    for &b in &w_u8[r * cols..(r + 1) * cols] {
                        out.push(bf16::from_f32(signed_e4m3_to_f32(b) * s).to_bits());
                    }
                }
                out
            }
            Self::RawQ4K { rows, cols, bytes } => raw_blocks_to_bf16::<BlockQ4K>(*rows, *cols, bytes),
            Self::RawIq4Nl { rows, cols, bytes } => raw_iq4nl_to_bf16(*rows, *cols, bytes),
            Self::RawIq4Xs { rows, cols, bytes } => {
                raw_blocks_to_bf16::<BlockIq4Xs>(*rows, *cols, bytes)
            }
            Self::RawQ5K { rows, cols, bytes } => raw_blocks_to_bf16::<BlockQ5K>(*rows, *cols, bytes),
            Self::RawQ6K { rows, cols, bytes } => raw_blocks_to_bf16::<BlockQ6K>(*rows, *cols, bytes),
            Self::RawQ8_0 { rows, cols, bytes } => {
                raw_blocks_to_bf16::<BlockQ8_0>(*rows, *cols, bytes)
            }
            Self::RawExl3 { rows, cols, .. } => vec![0u16; rows * cols],
            Self::RawMlxAffine {
                rows,
                cols,
                bits,
                group_size,
                w_bytes,
                scales_bf16,
                biases_bf16,
            } => unpack_mlx_affine_to_bf16(
                *rows,
                *cols,
                *bits as usize,
                *group_size as usize,
                w_bytes,
                scales_bf16,
                biases_bf16,
            ),
        }
    }

    pub(crate) fn into_bf16(self) -> Vec<u16> {
        match self {
            Self::Bf16 { bf16, .. } => bf16,
            other => other.to_bf16(),
        }
    }

    pub(crate) fn to_f32(&self) -> Vec<f32> {
        match self {
            Self::Bf16 { bf16, .. } => bf16
                .iter()
                .map(|&bits| half::bf16::from_bits(bits).to_f32())
                .collect(),
            Self::PreFp8 {
                rows,
                cols,
                w_u8,
                row_scales,
            } => {
                let mut out = Vec::with_capacity(rows * cols);
                for r in 0..*rows {
                    let s = row_scales[r];
                    for &b in &w_u8[r * cols..(r + 1) * cols] {
                        out.push(signed_e4m3_to_f32(b) * s);
                    }
                }
                out
            }
            Self::RawQ4K { rows, cols, bytes } => raw_blocks_to_f32::<BlockQ4K>(*rows, *cols, bytes),
            Self::RawIq4Nl { rows, cols, bytes } => raw_iq4nl_to_f32(*rows, *cols, bytes),
            Self::RawIq4Xs { rows, cols, bytes } => {
                raw_blocks_to_f32::<BlockIq4Xs>(*rows, *cols, bytes)
            }
            Self::RawQ5K { rows, cols, bytes } => raw_blocks_to_f32::<BlockQ5K>(*rows, *cols, bytes),
            Self::RawQ6K { rows, cols, bytes } => raw_blocks_to_f32::<BlockQ6K>(*rows, *cols, bytes),
            Self::RawQ8_0 { rows, cols, bytes } => raw_blocks_to_f32::<BlockQ8_0>(*rows, *cols, bytes),
            Self::RawExl3 { rows, cols, .. } => vec![0.0f32; rows * cols],
            Self::RawMlxAffine { .. } => self
                .to_bf16()
                .into_iter()
                .map(|b| half::bf16::from_bits(b).to_f32())
                .collect(),
        }
    }

    pub(crate) fn slice_rows(&self, start_row: usize, count: usize) -> Result<Self, RuntimeError> {
        let rows = self.rows();
        let cols = self.cols();
        if start_row.saturating_add(count) > rows {
            return Err(RuntimeError::InvalidArgument(format!(
                "slice_rows [{start_row}, {}) out of bounds for {rows} rows",
                start_row + count
            )));
        }
        match self {
            Self::Bf16 { bf16, .. } => Ok(Self::Bf16 {
                rows: count,
                cols,
                bf16: bf16[start_row * cols..(start_row + count) * cols].to_vec(),
            }),
            Self::PreFp8 {
                w_u8, row_scales, ..
            } => Ok(Self::PreFp8 {
                rows: count,
                cols,
                w_u8: w_u8[start_row * cols..(start_row + count) * cols].to_vec(),
                row_scales: row_scales[start_row..start_row + count].to_vec(),
            }),
            Self::RawQ4K { bytes, .. } => {
                let row_bytes = (cols / 256) * 144;
                Ok(Self::RawQ4K {
                    rows: count,
                    cols,
                    bytes: bytes[start_row * row_bytes..(start_row + count) * row_bytes].to_vec(),
                })
            }
            Self::RawIq4Nl { bytes, .. } => {
                let row_bytes = (cols / 32) * 18;
                Ok(Self::RawIq4Nl {
                    rows: count,
                    cols,
                    bytes: bytes[start_row * row_bytes..(start_row + count) * row_bytes].to_vec(),
                })
            }
            Self::RawIq4Xs { bytes, .. } => {
                let row_bytes = (cols / 256) * 136;
                Ok(Self::RawIq4Xs {
                    rows: count,
                    cols,
                    bytes: bytes[start_row * row_bytes..(start_row + count) * row_bytes].to_vec(),
                })
            }
            Self::RawQ5K { bytes, .. } => {
                let row_bytes = (cols / 256) * 176;
                Ok(Self::RawQ5K {
                    rows: count,
                    cols,
                    bytes: bytes[start_row * row_bytes..(start_row + count) * row_bytes].to_vec(),
                })
            }
            Self::RawQ6K { bytes, .. } => {
                let row_bytes = (cols / 256) * 210;
                Ok(Self::RawQ6K {
                    rows: count,
                    cols,
                    bytes: bytes[start_row * row_bytes..(start_row + count) * row_bytes].to_vec(),
                })
            }
            Self::RawQ8_0 { bytes, .. } => {
                let row_bytes = (cols / 32) * 34;
                Ok(Self::RawQ8_0 {
                    rows: count,
                    cols,
                    bytes: bytes[start_row * row_bytes..(start_row + count) * row_bytes].to_vec(),
                })
            }
            Self::RawExl3 { .. } => Err(RuntimeError::InvalidArgument(
                "slice_rows unsupported on RawExl3 trellis tiles".into(),
            )),
            Self::RawMlxAffine {
                bits,
                group_size,
                w_bytes,
                scales_bf16,
                biases_bf16,
                ..
            } => {
                let row_bytes = (cols * (*bits as usize)) / 8;
                let num_groups = cols / (*group_size as usize);
                Ok(Self::RawMlxAffine {
                    rows: count,
                    cols,
                    bits: *bits,
                    group_size: *group_size,
                    w_bytes: w_bytes[start_row * row_bytes..(start_row + count) * row_bytes]
                        .to_vec(),
                    scales_bf16: scales_bf16
                        [start_row * num_groups..(start_row + count) * num_groups]
                        .to_vec(),
                    biases_bf16: biases_bf16
                        [start_row * num_groups..(start_row + count) * num_groups]
                        .to_vec(),
                })
            }
        }
    }

    pub(crate) fn split_interleaved_head_halves(
        &self,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(Self, Self), RuntimeError> {
        let half_rows = num_heads * head_dim;
        if self.rows() != half_rows * 2 {
            return Err(RuntimeError::InvalidPlan(format!(
                "split_interleaved_head_halves expected {} rows, got {}",
                half_rows * 2,
                self.rows()
            )));
        }
        let cols = self.cols();
        let span = head_dim * cols;
        match self {
            Self::Bf16 { bf16, .. } => {
                let mut left = Vec::with_capacity(half_rows * cols);
                let mut right = Vec::with_capacity(half_rows * cols);
                for h in 0..num_heads {
                    let q0 = h * 2 * head_dim * cols;
                    let g0 = q0 + span;
                    left.extend_from_slice(&bf16[q0..q0 + span]);
                    right.extend_from_slice(&bf16[g0..g0 + span]);
                }
                Ok((
                    Self::Bf16 { rows: half_rows, cols, bf16: left },
                    Self::Bf16 { rows: half_rows, cols, bf16: right },
                ))
            }
            Self::PreFp8 { w_u8, row_scales, .. } => {
                let mut lw = Vec::with_capacity(half_rows * cols);
                let mut rw = Vec::with_capacity(half_rows * cols);
                let mut ls = Vec::with_capacity(half_rows);
                let mut rs = Vec::with_capacity(half_rows);
                for h in 0..num_heads {
                    let q_row = h * 2 * head_dim;
                    let g_row = q_row + head_dim;
                    lw.extend_from_slice(&w_u8[q_row * cols..(q_row + head_dim) * cols]);
                    rw.extend_from_slice(&w_u8[g_row * cols..(g_row + head_dim) * cols]);
                    ls.extend_from_slice(&row_scales[q_row..q_row + head_dim]);
                    rs.extend_from_slice(&row_scales[g_row..g_row + head_dim]);
                }
                Ok((
                    Self::PreFp8 { rows: half_rows, cols, w_u8: lw, row_scales: ls },
                    Self::PreFp8 { rows: half_rows, cols, w_u8: rw, row_scales: rs },
                ))
            }
            Self::RawQ4K { bytes, .. } => {
                let (left, right) = split_raw_head_halves(bytes, num_heads, head_dim, cols, 256, 144)?;
                Ok((
                    Self::RawQ4K { rows: half_rows, cols, bytes: left },
                    Self::RawQ4K { rows: half_rows, cols, bytes: right },
                ))
            }
            Self::RawIq4Nl { bytes, .. } => {
                let (left, right) = split_raw_head_halves(bytes, num_heads, head_dim, cols, 32, 18)?;
                Ok((
                    Self::RawIq4Nl { rows: half_rows, cols, bytes: left },
                    Self::RawIq4Nl { rows: half_rows, cols, bytes: right },
                ))
            }
            Self::RawIq4Xs { bytes, .. } => {
                let (left, right) = split_raw_head_halves(bytes, num_heads, head_dim, cols, 256, 136)?;
                Ok((
                    Self::RawIq4Xs { rows: half_rows, cols, bytes: left },
                    Self::RawIq4Xs { rows: half_rows, cols, bytes: right },
                ))
            }
            Self::RawQ5K { bytes, .. } => {
                let (left, right) = split_raw_head_halves(bytes, num_heads, head_dim, cols, 256, 176)?;
                Ok((
                    Self::RawQ5K { rows: half_rows, cols, bytes: left },
                    Self::RawQ5K { rows: half_rows, cols, bytes: right },
                ))
            }
            Self::RawQ6K { bytes, .. } => {
                let (left, right) = split_raw_head_halves(bytes, num_heads, head_dim, cols, 256, 210)?;
                Ok((
                    Self::RawQ6K { rows: half_rows, cols, bytes: left },
                    Self::RawQ6K { rows: half_rows, cols, bytes: right },
                ))
            }
            Self::RawQ8_0 { bytes, .. } => {
                let (left, right) = split_raw_head_halves(bytes, num_heads, head_dim, cols, 32, 34)?;
                Ok((
                    Self::RawQ8_0 { rows: half_rows, cols, bytes: left },
                    Self::RawQ8_0 { rows: half_rows, cols, bytes: right },
                ))
            }
            Self::RawExl3 { .. } => Err(RuntimeError::InvalidArgument(
                "split_interleaved_head_halves unsupported on RawExl3 trellis tiles".into(),
            )),
            Self::RawMlxAffine {
                bits,
                group_size,
                w_bytes,
                scales_bf16,
                biases_bf16,
                ..
            } => {
                let row_bytes = (cols * (*bits as usize)) / 8;
                let num_groups = cols / (*group_size as usize);
                let mut lw = Vec::with_capacity(half_rows * row_bytes);
                let mut rw = Vec::with_capacity(half_rows * row_bytes);
                let mut ls = Vec::with_capacity(half_rows * num_groups);
                let mut rs = Vec::with_capacity(half_rows * num_groups);
                let mut lb = Vec::with_capacity(half_rows * num_groups);
                let mut rb = Vec::with_capacity(half_rows * num_groups);
                for h in 0..num_heads {
                    let q_row = h * 2 * head_dim;
                    let g_row = q_row + head_dim;
                    lw.extend_from_slice(&w_bytes[q_row * row_bytes..(q_row + head_dim) * row_bytes]);
                    rw.extend_from_slice(&w_bytes[g_row * row_bytes..(g_row + head_dim) * row_bytes]);
                    ls.extend_from_slice(
                        &scales_bf16[q_row * num_groups..(q_row + head_dim) * num_groups],
                    );
                    rs.extend_from_slice(
                        &scales_bf16[g_row * num_groups..(g_row + head_dim) * num_groups],
                    );
                    lb.extend_from_slice(
                        &biases_bf16[q_row * num_groups..(q_row + head_dim) * num_groups],
                    );
                    rb.extend_from_slice(
                        &biases_bf16[g_row * num_groups..(g_row + head_dim) * num_groups],
                    );
                }
                Ok((
                    Self::RawMlxAffine {
                        rows: half_rows,
                        cols,
                        bits: *bits,
                        group_size: *group_size,
                        w_bytes: lw,
                        scales_bf16: ls,
                        biases_bf16: lb,
                    },
                    Self::RawMlxAffine {
                        rows: half_rows,
                        cols,
                        bits: *bits,
                        group_size: *group_size,
                        w_bytes: rw,
                        scales_bf16: rs,
                        biases_bf16: rb,
                    },
                ))
            }
        }
    }
}

pub(crate) fn resolve_mlx_bits_and_group(
    packed_cols: usize,
    num_groups: usize,
    cfg: Option<&ModelConfig>,
) -> Option<(usize, usize, usize)> {
    let total_bits = packed_cols.checked_mul(32)?;
    if let Some(c) = cfg
        && let Some(gs) = c.mlx_quant_group_size
    {
        let g = gs as usize;
        if let Some(cols) = num_groups.checked_mul(g) {
            if let Some(bits) = c.mlx_quant_bits
                && cols.checked_mul(bits as usize) == Some(total_bits)
            {
                return Some((bits as usize, g, cols));
            }
            for b in [8usize, 6, 4, 3, 2] {
                if cols.checked_mul(b) == Some(total_bits) {
                    return Some((b, g, cols));
                }
            }
        }
    }
    for g in [64usize, 128, 32] {
        let Some(cols) = num_groups.checked_mul(g) else {
            continue;
        };
        for b in [4usize, 8, 6, 3, 2] {
            if cols.checked_mul(b) == Some(total_bits) {
                return Some((b, g, cols));
            }
        }
    }
    None
}

#[derive(Clone, Copy)]
struct MlxAffineLayout {
    row_bytes_len: usize,
    num_groups: usize,
    group_size: usize,
    cols: usize,
    bits: usize,
}

fn unpack_mlx_rows_bf16(
    raw_bytes: &[u8],
    scales_bf16: &[u16],
    biases_bf16: &[u16],
    bf16_out: &mut [u16],
    row_start: usize,
    layout: MlxAffineLayout,
) {
    let MlxAffineLayout {
        row_bytes_len,
        num_groups,
        group_size,
        cols,
        bits,
    } = layout;
    let row_count = bf16_out.len() / cols;
    let mask: u32 = (1u32 << bits) - 1;
    for local_r in 0..row_count {
        let r = row_start + local_r;
        let row_bytes = &raw_bytes[r * row_bytes_len..(r + 1) * row_bytes_len];
        let s_row = &scales_bf16[r * num_groups..(r + 1) * num_groups];
        let b_row = &biases_bf16[r * num_groups..(r + 1) * num_groups];
        let out_row = &mut bf16_out[local_r * cols..(local_r + 1) * cols];
        match bits {
            4 => {
                for g in 0..num_groups {
                    let scale = bf16::from_bits(s_row[g]).to_f32();
                    let bias = bf16::from_bits(b_row[g]).to_f32();
                    let c0 = g * group_size;
                    let byte_base = c0 >> 1;
                    let pairs = group_size >> 1;
                    for p in 0..pairs {
                        let byte = row_bytes[byte_base + p];
                        let q0 = (byte & 0x0f) as f32;
                        let q1 = (byte >> 4) as f32;
                        out_row[c0 + p * 2] = bf16::from_f32(q0 * scale + bias).to_bits();
                        out_row[c0 + p * 2 + 1] = bf16::from_f32(q1 * scale + bias).to_bits();
                    }
                }
            }
            8 => {
                for g in 0..num_groups {
                    let scale = bf16::from_bits(s_row[g]).to_f32();
                    let bias = bf16::from_bits(b_row[g]).to_f32();
                    let c0 = g * group_size;
                    for k in 0..group_size {
                        let q = row_bytes[c0 + k] as f32;
                        out_row[c0 + k] = bf16::from_f32(q * scale + bias).to_bits();
                    }
                }
            }
            _ => {
                for g in 0..num_groups {
                    let scale = bf16::from_bits(s_row[g]).to_f32();
                    let bias = bf16::from_bits(b_row[g]).to_f32();
                    let c0 = g * group_size;
                    for k in 0..group_size {
                        let bit_pos = (c0 + k) * bits;
                        let byte_idx = bit_pos >> 3;
                        let bit_off = bit_pos & 7;
                        let b0 = row_bytes[byte_idx] as u32;
                        let b1 = if byte_idx + 1 < row_bytes.len() {
                            row_bytes[byte_idx + 1] as u32
                        } else {
                            0
                        };
                        let q = ((b0 | (b1 << 8)) >> bit_off) & mask;
                        out_row[c0 + k] = bf16::from_f32((q as f32) * scale + bias).to_bits();
                    }
                }
            }
        }
    }
}

fn unpack_mlx_affine_to_bf16(
    rows: usize,
    cols: usize,
    bits: usize,
    group_size: usize,
    raw_bytes: &[u8],
    scales_bf16: &[u16],
    biases_bf16: &[u16],
) -> Vec<u16> {
    let layout = MlxAffineLayout {
        row_bytes_len: (cols * bits) / 8,
        num_groups: cols / group_size,
        group_size,
        cols,
        bits,
    };
    let total_elems = rows * cols;
    let mut bf16_out = vec![0u16; total_elems];
    let n_threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(rows.max(1));
    if total_elems >= 65_536 && n_threads > 1 {
        let rows_per_chunk = rows.div_ceil(n_threads);
        std::thread::scope(|scope| {
            for (idx, out_chunk) in bf16_out.chunks_mut(rows_per_chunk * cols).enumerate() {
                let row_start = idx * rows_per_chunk;
                scope.spawn(move || {
                    unpack_mlx_rows_bf16(
                        raw_bytes,
                        scales_bf16,
                        biases_bf16,
                        out_chunk,
                        row_start,
                        layout,
                    );
                });
            }
        });
    } else {
        unpack_mlx_rows_bf16(
            raw_bytes,
            scales_bf16,
            biases_bf16,
            &mut bf16_out,
            0,
            layout,
        );
    }
    bf16_out
}

pub(crate) fn tensor_bytes_to_bf16_vec(meta: &TensorMeta, raw: &[u8]) -> Result<Vec<u16>, RuntimeError> {
    if meta.dtype == Some(DType::Bf16) && raw.len().is_multiple_of(2) {
        let mut out = Vec::with_capacity(raw.len() / 2);
        for &chunk in raw.as_chunks::<2>().0 {
            out.push(u16::from_le_bytes(chunk));
        }
        return Ok(out);
    }
    let vals = WeightMatrix::from_tensor(meta, raw)?.to_f32_vec()?;
    Ok(vals
        .into_iter()
        .map(|v| bf16::from_f32(v).to_bits())
        .collect())
}

pub(crate) fn infer_mlx_rows_last_col(meta: &TensorMeta) -> Result<(usize, usize), RuntimeError> {
    if meta.shape.is_empty() {
        return Err(QuantError::InvalidShape(format!("{} empty shape", meta.name)).into());
    }
    if meta.shape.len() == 1 {
        return Ok((1, meta.shape[0] as usize));
    }
    let last = *meta.shape.last().unwrap_or(&0) as usize;
    let mut rows = 1usize;
    for &d in &meta.shape[..meta.shape.len() - 1] {
        rows = rows.saturating_mul(d as usize);
    }
    Ok((rows, last))
}

pub(crate) fn try_decode_mlx_affine_matrix(
    source: &dyn TensorSource,
    name: &str,
    meta: &TensorMeta,
    raw_bytes: &[u8],
) -> Result<Option<(TensorMeta, DecodedMatrix)>, RuntimeError> {
    if meta.dtype != Some(DType::U32) {
        return Ok(None);
    }
    let Some(stem) = name.strip_suffix(".weight") else {
        return Ok(None);
    };
    let scales_name = format!("{stem}.scales");
    let biases_name = format!("{stem}.biases");
    let (Some(smeta), Some(bmeta)) = (
        source.tensor_meta(&scales_name),
        source.tensor_meta(&biases_name),
    ) else {
        return Ok(None);
    };

    let (rows, packed_cols) = infer_mlx_rows_last_col(meta)?;
    let (s_rows, num_groups) = infer_mlx_rows_last_col(smeta)?;
    let (b_rows, b_groups) = infer_mlx_rows_last_col(bmeta)?;
    if rows == 0 || packed_cols == 0 || num_groups == 0 {
        return Ok(None);
    }
    if s_rows != rows || b_rows != rows || b_groups != num_groups {
        return Err(QuantError::InvalidShape(format!(
            "{name}: MLX scales/biases shape mismatch ({s_rows}x{num_groups}, {b_rows}x{b_groups} vs rows={rows})"
        ))
        .into());
    }
    let row_bytes_len = packed_cols * 4;
    if raw_bytes.len() != rows * row_bytes_len {
        return Err(QuantError::InvalidShape(format!(
            "{name}: MLX packed U32 byte len {} != {}x{row_bytes_len}",
            raw_bytes.len(),
            rows
        ))
        .into());
    }

    let (bits, group_size, cols) =
        resolve_mlx_bits_and_group(packed_cols, num_groups, source.model_config()).ok_or_else(
            || {
                QuantError::InvalidShape(format!(
                    "{name}: cannot infer MLX affine bits/group_size from packed_cols={packed_cols}, num_groups={num_groups}"
                ))
            },
        )?;

    let sbytes = source.read_tensor_cow(&scales_name)?;
    let bbytes = source.read_tensor_cow(&biases_name)?;
    let scales_bf16 = tensor_bytes_to_bf16_vec(smeta, &sbytes)?;
    let biases_bf16 = tensor_bytes_to_bf16_vec(bmeta, &bbytes)?;
    if scales_bf16.len() != rows * num_groups || biases_bf16.len() != rows * num_groups {
        return Err(QuantError::InvalidShape(format!(
            "{name}: MLX scales/biases length mismatch"
        ))
        .into());
    }

    let mut unpacked_meta = meta.clone();
    if let Some(last) = unpacked_meta.shape.last_mut() {
        *last = cols as u64;
    }
    Ok(Some((
        unpacked_meta,
        DecodedMatrix::RawMlxAffine {
            rows,
            cols,
            bits: bits as u8,
            group_size: group_size as u16,
            w_bytes: raw_bytes.to_vec(),
            scales_bf16,
            biases_bf16,
        },
    )))
}

pub(crate) fn decode_tensor_matrix(
    source: &dyn TensorSource,
    name: &str,
) -> Result<(TensorMeta, DecodedMatrix), RuntimeError> {
    let meta = source
        .tensor_meta(name)
        .ok_or_else(|| RuntimeError::MissingTensor(name.to_string()))?;
    let bytes = source.read_tensor_cow(name)?;
    if let Some(mlx) = try_decode_mlx_affine_matrix(source, name, meta, &bytes)? {
        return Ok(mlx);
    }
    let (rows, cols) = infer_rows_cols(meta)?;

    if meta.ggml_type == Some(GgmlType::Q4_K)
        && cols >= 256
        && cols.is_multiple_of(256)
        && bytes.len() == rows * (cols / 256) * 144
    {
        return Ok((
            meta.clone(),
            DecodedMatrix::RawQ4K {
                rows,
                cols,
                bytes: bytes.into_owned(),
            },
        ));
    }
    if meta.ggml_type == Some(GgmlType::IQ4_NL)
        && cols >= 32
        && cols.is_multiple_of(32)
        && bytes.len() == rows * (cols / 32) * 18
    {
        return Ok((
            meta.clone(),
            DecodedMatrix::RawIq4Nl {
                rows,
                cols,
                bytes: bytes.into_owned(),
            },
        ));
    }
    if meta.ggml_type == Some(GgmlType::IQ4_XS)
        && cols >= 256
        && cols.is_multiple_of(256)
        && bytes.len() == rows * (cols / 256) * 136
    {
        return Ok((
            meta.clone(),
            DecodedMatrix::RawIq4Xs {
                rows,
                cols,
                bytes: bytes.into_owned(),
            },
        ));
    }
    if meta.ggml_type == Some(GgmlType::Q5_K)
        && cols >= 256
        && cols.is_multiple_of(256)
        && bytes.len() == rows * (cols / 256) * 176
    {
        return Ok((
            meta.clone(),
            DecodedMatrix::RawQ5K {
                rows,
                cols,
                bytes: bytes.into_owned(),
            },
        ));
    }
    if meta.ggml_type == Some(GgmlType::Q6_K)
        && cols >= 256
        && cols.is_multiple_of(256)
        && bytes.len() == rows * (cols / 256) * 210
    {
        return Ok((
            meta.clone(),
            DecodedMatrix::RawQ6K {
                rows,
                cols,
                bytes: bytes.into_owned(),
            },
        ));
    }
    if meta.ggml_type == Some(GgmlType::Q8_0)
        && cols >= 32
        && cols.is_multiple_of(32)
        && bytes.len() == rows * (cols / 32) * 34
    {
        return Ok((
            meta.clone(),
            DecodedMatrix::RawQ8_0 {
                rows,
                cols,
                bytes: bytes.into_owned(),
            },
        ));
    }

    if meta.dtype == Some(DType::F8E4m3) {
        if bytes.len() != rows * cols {
            return Err(QuantError::InvalidShape(format!(
                "{name} F8_E4M3 byte len {} != {}x{cols}",
                bytes.len(),
                rows
            ))
            .into());
        }
        let scale_opt = find_fp8_scale_tensor(source, name);
        match scale_opt {
            None => {
                return Ok((
                    meta.clone(),
                    DecodedMatrix::PreFp8 {
                        rows,
                        cols,
                        w_u8: bytes.to_vec(),
                        row_scales: vec![1.0f32; rows],
                    },
                ));
            }
            Some((_, svals)) if svals.len() == 1 => {
                return Ok((
                    meta.clone(),
                    DecodedMatrix::PreFp8 {
                        rows,
                        cols,
                        w_u8: bytes.to_vec(),
                        row_scales: vec![svals[0]; rows],
                    },
                ));
            }
            Some((_, svals)) if svals.len() == rows => {
                return Ok((
                    meta.clone(),
                    DecodedMatrix::PreFp8 {
                        rows,
                        cols,
                        w_u8: bytes.to_vec(),
                        row_scales: svals,
                    },
                ));
            }
            Some((smeta, svals)) if smeta.shape.len() == 2 => {
                let sr = smeta.shape[0] as usize;
                let sc = smeta.shape[1] as usize;
                if sr > 0 && sc > 0 && svals.len() == sr * sc {
                    let br = rows.div_ceil(sr);
                    let bc = cols.div_ceil(sc);
                    let mut out = Vec::with_capacity(rows * cols);
                    for r in 0..rows {
                        let sb_r = r / br;
                        for c in 0..cols {
                            let s = svals[sb_r * sc + (c / bc)];
                            out.push(
                                bf16::from_f32(signed_e4m3_to_f32(bytes[r * cols + c]) * s)
                                    .to_bits(),
                            );
                        }
                    }
                    return Ok((
                        meta.clone(),
                        DecodedMatrix::Bf16 {
                            rows,
                            cols,
                            bf16: out,
                        },
                    ));
                }
            }
            Some(_) => {}
        }
        let bf16_vec: Vec<u16> = bytes
            .iter()
            .map(|&b| bf16::from_f32(signed_e4m3_to_f32(b)).to_bits())
            .collect();
        return Ok((
            meta.clone(),
            DecodedMatrix::Bf16 {
                rows,
                cols,
                bf16: bf16_vec,
            },
        ));
    }

    let wm = WeightMatrix::from_tensor(meta, &bytes)?;
    let w_rows = wm.rows();
    let w_cols = wm.cols();
    let bf16_vec = wm.to_bf16_bits_vec()?;
    Ok((
        meta.clone(),
        DecodedMatrix::Bf16 {
            rows: w_rows,
            cols: w_cols,
            bf16: bf16_vec,
        },
    ))
}

fn unpack_exl3_sign_to_f16_bytes(
    tensor_name: &str,
    raw: &[u8],
    expected_elems: usize,
    dtype: Option<DType>,
) -> Result<Vec<u8>, RuntimeError> {
    let f16_bytes = expected_elems * 2;
    let packed_i16_bytes = (expected_elems / 16) * 2;
    let is_packed_i16 = dtype == Some(DType::I16)
        || (dtype.is_none()
            && expected_elems.is_multiple_of(16)
            && raw.len() == packed_i16_bytes
            && raw.len() != f16_bytes);

    if is_packed_i16 {
        if !expected_elems.is_multiple_of(16) || raw.len() != packed_i16_bytes {
            return Err(RuntimeError::InvalidArgument(format!(
                "{tensor_name}: expected {} bytes for packed i16 sign bitfield (elems={expected_elems}), got {}",
                packed_i16_bytes,
                raw.len()
            )));
        }
        let mut out = Vec::with_capacity(f16_bytes);
        let (chunks, _) = raw.as_chunks::<2>();
        for &word_bytes in chunks {
            let word = u16::from_le_bytes(word_bytes);
            for bit in 0..16u32 {
                let bits = if (word >> bit) & 1 != 0 { 0xBC00u16 } else { 0x3C00u16 };
                out.extend_from_slice(&bits.to_le_bytes());
            }
        }
        return Ok(out);
    }

    match dtype {
        Some(DType::F16) | None => {
            if raw.len() != f16_bytes {
                return Err(RuntimeError::InvalidArgument(format!(
                    "{tensor_name}: expected {f16_bytes} bytes for F16 signs (elems={expected_elems}), got {}",
                    raw.len()
                )));
            }
            Ok(raw.to_vec())
        }
        Some(DType::Bf16) => {
            if raw.len() != f16_bytes {
                return Err(RuntimeError::InvalidArgument(format!(
                    "{tensor_name}: expected {f16_bytes} bytes for BF16 signs, got {}",
                    raw.len()
                )));
            }
            let mut out = Vec::with_capacity(f16_bytes);
            let (chunks, _) = raw.as_chunks::<2>();
            for &chunk in chunks {
                let v = bf16::from_bits(u16::from_le_bytes(chunk)).to_f32();
                out.extend_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
            }
            Ok(out)
        }
        Some(DType::F32) => {
            let expect = expected_elems * 4;
            if raw.len() != expect {
                return Err(RuntimeError::InvalidArgument(format!(
                    "{tensor_name}: expected {expect} bytes for F32 signs, got {}",
                    raw.len()
                )));
            }
            let mut out = Vec::with_capacity(f16_bytes);
            let (chunks, _) = raw.as_chunks::<4>();
            for &chunk in chunks {
                let v = f32::from_le_bytes(chunk);
                out.extend_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
            }
            Ok(out)
        }
        Some(other) => Err(RuntimeError::InvalidArgument(format!(
            "{tensor_name}: unsupported EXL3 sign dtype {other:?}"
        ))),
    }
}

pub(crate) fn try_decode_exl3_matrix(
    source: &dyn TensorSource,
    weight_name: &str,
) -> Result<Option<(TensorMeta, DecodedMatrix)>, RuntimeError> {
    let Some(stem) = weight_name.strip_suffix(".weight") else {
        return Ok(None);
    };
    let tr_name = format!("{stem}.trellis");
    let suh_name = format!("{stem}.suh");
    let svh_name = format!("{stem}.svh");
    let (Some(tm), Some(suh_meta), Some(svh_meta)) = (
        source.tensor_meta(&tr_name),
        source.tensor_meta(&suh_name),
        source.tensor_meta(&svh_name),
    ) else {
        return Ok(None);
    };
    if tm.shape.len() != 3 {
        return Ok(None);
    }
    let k_tiles = tm.shape[0] as usize;
    let n_tiles = tm.shape[1] as usize;
    let tile_i16 = tm.shape[2] as usize;
    if !tile_i16.is_multiple_of(16) {
        return Ok(None);
    }
    let k_bits = (tile_i16 / 16) as u32;
    if !(2..=8).contains(&k_bits) {
        return Err(RuntimeError::InvalidArgument(format!(
            "{tr_name}: EXL3 k_bits={k_bits} currently supports 2..=8 bpw"
        )));
    }
    let cols = k_tiles * 16;
    let rows = n_tiles * 16;
    let cb_id = if source.tensor_meta(&format!("{stem}.mul1")).is_some() {
        2u32
    } else if source.tensor_meta(&format!("{stem}.mcg")).is_some() {
        1u32
    } else {
        0u32
    };
    let trellis = source.read_tensor_cow(&tr_name)?.into_owned();
    let suh_raw = source.read_tensor_cow(&suh_name)?;
    let svh_raw = source.read_tensor_cow(&svh_name)?;
    let suh = unpack_exl3_sign_to_f16_bytes(&suh_name, &suh_raw, cols, suh_meta.dtype)?;
    let svh = unpack_exl3_sign_to_f16_bytes(&svh_name, &svh_raw, rows, svh_meta.dtype)?;
    let mut synth_meta = tm.clone();
    synth_meta.name = weight_name.to_string();
    synth_meta.shape = vec![rows as u64, cols as u64];
    Ok(Some((
        synth_meta,
        DecodedMatrix::RawExl3 {
            rows,
            cols,
            k_bits,
            cb_id,
            trellis,
            suh,
            svh,
        },
    )))
}

pub(crate) fn load_matrix_candidates(
    source: &dyn TensorSource,
    names: &[String],
) -> Result<(TensorMeta, DecodedMatrix), RuntimeError> {
    for name in names {
        if source.tensor_meta(name).is_some() {
            return decode_tensor_matrix(source, name);
        }
        if let Some(exl3) = try_decode_exl3_matrix(source, name)? {
            return Ok(exl3);
        }
    }
    Err(RuntimeError::MissingTensor(names.join(" | ")))
}

pub(crate) fn try_load_matrix_candidates(
    source: &dyn TensorSource,
    names: &[String],
) -> Result<Option<(TensorMeta, DecodedMatrix)>, RuntimeError> {
    for name in names {
        if source.tensor_meta(name).is_some() {
            return Ok(Some(decode_tensor_matrix(source, name)?));
        }
        if let Some(exl3) = try_decode_exl3_matrix(source, name)? {
            return Ok(Some(exl3));
        }
    }
    Ok(None)
}

pub(crate) fn load_f32_candidates(
    source: &dyn TensorSource,
    names: &[String],
) -> Result<Vec<f32>, RuntimeError> {
    let (_, mat) = load_matrix_candidates(source, names)?;
    Ok(mat.to_f32())
}

pub(crate) fn try_load_f32_candidates(
    source: &dyn TensorSource,
    names: &[String],
) -> Result<Option<Vec<f32>>, RuntimeError> {
    let Some((_, mat)) = try_load_matrix_candidates(source, names)? else {
        return Ok(None);
    };
    Ok(Some(mat.to_f32()))
}

pub(crate) fn f32_slice_to_bf16_bits(vals: &[f32]) -> Vec<u16> {
    vals.iter().map(|&v| f16_or_bf16_from_f32(v)).collect()
}

#[inline]
fn f16_or_bf16_from_f32(v: f32) -> u16 {
    let _ = f16::ZERO;
    bf16::from_f32(v).to_bits()
}

pub(crate) fn effective_quant_mode(mode: DenseQuantMode, cols: usize) -> DenseQuantMode {
    match mode {
        DenseQuantMode::Bf16 => DenseQuantMode::Bf16,
        DenseQuantMode::Fp8 => {
            if cols >= 4 && cols.is_multiple_of(4) {
                DenseQuantMode::Fp8
            } else {
                DenseQuantMode::Bf16
            }
        }
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            if cols >= 16 && cols.is_multiple_of(16) {
                mode
            } else if cols >= 4 && cols.is_multiple_of(4) {
                DenseQuantMode::Fp8
            } else {
                DenseQuantMode::Bf16
            }
        }
    }
}

pub(crate) fn nvfp4_lm_head_mode(
    mode: DenseQuantMode,
    num_layers: usize,
    vocab_size: usize,
) -> DenseQuantMode {
    match mode {
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            if num_layers >= 8 && vocab_size >= 8192 {
                DenseQuantMode::Fp8
            } else {
                DenseQuantMode::Nvfp4NoHad
            }
        }
        other => other,
    }
}

pub(crate) fn matrix_has_super_weight_spike(mat: &DecodedMatrix, threshold_ratio: f32) -> bool {
    let total = mat.rows().saturating_mul(mat.cols());
    if total == 0 {
        return false;
    }
    let vals = mat.to_f32();
    let mut sum_sq = 0.0f64;
    let mut max_abs = 0.0f32;
    for &v in &vals {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
        sum_sq += (v as f64) * (v as f64);
    }
    let rms = ((sum_sq / (total as f64)).sqrt()) as f32;
    max_abs > 1.0 && rms > 0.0 && max_abs >= rms * threshold_ratio
}

pub fn build_smart_quant_policy(
    is_gguf: bool,
    extra_spike_layers: &[u32],
) -> SmartQuantPolicy {
    let mut policy = if is_gguf {
        SmartQuantPolicy::for_gguf_q4k()
    } else {
        SmartQuantPolicy::for_nvfp4()
    };
    if !extra_spike_layers.is_empty() {
        policy = policy.with_spike_layers(extra_spike_layers.to_vec());
    }
    policy
}

pub(crate) fn resolve_smart_tensor_mode(
    policy: &SmartQuantPolicy,
    tensor_name: &str,
    layer_idx: Option<usize>,
    num_layers: usize,
    fallback_mode: DenseQuantMode,
) -> DenseQuantMode {
    if fallback_mode == DenseQuantMode::Bf16 {
        return DenseQuantMode::Bf16;
    }
    let decision = policy.classify(tensor_name, layer_idx.map(|l| l as u32), num_layers as u32);
    match decision.tier {
        SmartQuantTier::Tier0Critical => match decision.format {
            WeightFormat::F16 | WeightFormat::Bf16 | WeightFormat::F32 => DenseQuantMode::Bf16,
            _ => DenseQuantMode::Fp8,
        },
        SmartQuantTier::Tier1HighPrecision => DenseQuantMode::Fp8,
        SmartQuantTier::Tier2BulkQuant => fallback_mode,
    }
}

pub(crate) fn resolve_kv_donor_layer(cfg: &ModelConfig, layer_idx: usize) -> Option<usize> {
    if !cfg.is_kv_shared_layer(layer_idx) {
        return None;
    }
    let first_shared = (cfg.num_layers as usize).saturating_sub(cfg.shared_kv_layers as usize);
    let target_kind = cfg.layer_kinds.get(layer_idx).copied();
    let exact = (0..first_shared).rev().find(|&d| {
        !matches!(cfg.layer_kinds[d], LayerKind::GatedDeltaNet { .. })
            && Some(cfg.layer_kinds[d]) == target_kind
    });
    exact.or_else(|| {
        (0..first_shared)
            .rev()
            .find(|&d| !matches!(cfg.layer_kinds[d], LayerKind::GatedDeltaNet { .. }))
    })
}

pub(crate) fn split_hf_mla_kv_b_proj_bf16(
    mat: &DecodedMatrix,
    num_heads: usize,
    qk_nope_head_dim: usize,
    v_head_dim: usize,
    kv_lora_rank: usize,
) -> Result<(Vec<u16>, Vec<u16>), RuntimeError> {
    let expect_rows = num_heads * (qk_nope_head_dim + v_head_dim);
    if mat.rows() != expect_rows || mat.cols() != kv_lora_rank {
        return Err(RuntimeError::InvalidArgument(format!(
            "kv_b_proj shape {}x{} does not match num_heads={num_heads}, qk_nope={qk_nope_head_dim}, v={v_head_dim}, kv_lora_rank={kv_lora_rank}",
            mat.rows(),
            mat.cols()
        )));
    }
    let src = mat.to_bf16();
    let head_stride = (qk_nope_head_dim + v_head_dim) * kv_lora_rank;
    let mut w_uk = vec![0u16; num_heads * kv_lora_rank * qk_nope_head_dim];
    let mut w_uv = Vec::with_capacity(num_heads * v_head_dim * kv_lora_rank);
    for h in 0..num_heads {
        let h_base = h * head_stride;
        let uk_dst_base = h * kv_lora_rank * qk_nope_head_dim;
        for nope in 0..qk_nope_head_dim {
            for r in 0..kv_lora_rank {
                w_uk[uk_dst_base + r * qk_nope_head_dim + nope] =
                    src[h_base + nope * kv_lora_rank + r];
            }
        }
        let v_off = h_base + qk_nope_head_dim * kv_lora_rank;
        let v_len = v_head_dim * kv_lora_rank;
        w_uv.extend_from_slice(&src[v_off..v_off + v_len]);
    }
    Ok((w_uk, w_uv))
}

fn transpose_mla_uk_bf16(
    src: &[u16],
    num_heads: usize,
    d_kv_lora: usize,
    d_nope: usize,
) -> Result<Vec<u16>, RuntimeError> {
    let expect = num_heads
        .checked_mul(d_kv_lora)
        .and_then(|v| v.checked_mul(d_nope))
        .ok_or_else(|| RuntimeError::InvalidArgument("MLA w_uk size overflow".into()))?;
    if src.len() != expect {
        return Err(RuntimeError::InvalidArgument(format!(
            "MLA w_uk len {} != expected {} ([{}, {}, {}])",
            src.len(),
            expect,
            num_heads,
            d_kv_lora,
            d_nope
        )));
    }
    let mut dst = vec![0u16; expect];
    for h in 0..num_heads {
        let head_off = h * d_kv_lora * d_nope;
        for r in 0..d_kv_lora {
            for d in 0..d_nope {
                dst[head_off + d * d_kv_lora + r] = src[head_off + r * d_nope + d];
            }
        }
    }
    Ok(dst)
}

fn empty_bf16_linear(ctx: &CudaDriverContext, stream: &CudaStream) -> Result<QuantLinear, RuntimeError> {
    let w = upload_slice(ctx, stream, &[0u16])?;
    Ok(QuantLinear::Bf16 { w, rows: 0, cols: 0 })
}

pub(crate) fn nvfp4_layer_modes(
    mode: DenseQuantMode,
    num_layers: usize,
    layer_idx: usize,
) -> (DenseQuantMode, DenseQuantMode) {
    match mode {
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad if num_layers >= 8 => {
            if layer_idx == 0 || layer_idx + 1 == num_layers {
                (DenseQuantMode::Fp8, DenseQuantMode::Fp8)
            } else if layer_idx <= 2 {
                (mode, DenseQuantMode::Fp8)
            } else {
                (mode, mode)
            }
        }
        other => (other, other),
    }
}

#[allow(clippy::too_many_arguments)]
fn stage_raw_q4k_to_bf16_gpu(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    scratch: &mut GpuQuantScratch,
    raw_bytes: &[u8],
    num_elems: usize,
) -> Result<(), RuntimeError> {
    let num_blocks = num_elems / 256;
    scratch.ensure_capacity(ctx, num_elems)?;
    scratch.ensure_raw_capacity(ctx, raw_bytes.len())?;
    scratch.raw_stage.htod_async(raw_bytes, stream)?;
    let mut src_p = scratch.raw_stage.dev_ptr();
    let mut dst_p = scratch.bf16_stage.dev_ptr();
    let mut nb_u = num_blocks as u32;
    let gx = nb_u.div_ceil(4);
    let mut params = [
        std::ptr::addr_of_mut!(src_p).cast(),
        std::ptr::addr_of_mut!(dst_p).cast(),
        std::ptr::addr_of_mut!(nb_u).cast(),
    ];
    // SAFETY: dequant_q4k_to_bf16 reads num_blocks*144 B from raw_stage and writes num_blocks*512 B to bf16_stage.
    unsafe {
        kernels
            .dequant_q4k_to_bf16
            .launch((gx, 1, 1), (128, 1, 1), 0, stream, false, &mut params)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn stage_raw_exl3_to_bf16_gpu(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    scratch: &mut GpuQuantScratch,
    trellis: &[u8],
    suh: &[u8],
    svh: &[u8],
    rows: usize,
    cols: usize,
    k_bits: u32,
    cb_id: u32,
) -> Result<(), RuntimeError> {
    let n = rows * cols;
    scratch.ensure_capacity(ctx, n)?;
    scratch.ensure_raw_capacity(ctx, trellis.len())?;
    scratch.raw_stage.htod_async(trellis, stream)?;
    let suh_dev = upload_slice(ctx, stream, suh)?;
    let svh_dev = upload_slice(ctx, stream, svh)?;

    let mut trp = scratch.raw_stage.dev_ptr();
    let mut wp = scratch.bf16_stage.dev_ptr();
    let mut suhp = suh_dev.dev_ptr();
    let mut svhp = svh_dev.dev_ptr();
    let mut r_u = rows as u32;
    let mut c_u = cols as u32;
    let mut kb_u = k_bits;
    let mut cb_u = cb_id;

    let k_tiles = cols / 16;
    let n_tiles = rows / 16;
    let gx_tiles = ((k_tiles * n_tiles) as u32).div_ceil(4);
    let gx_suh = ((rows * (cols / 128)) as u32).div_ceil(4);
    let gx_svh = (((rows / 128) * cols) as u32).div_ceil(4);

    let mut p_dq = [
        std::ptr::addr_of_mut!(trp).cast(),
        std::ptr::addr_of_mut!(wp).cast(),
        std::ptr::addr_of_mut!(r_u).cast(),
        std::ptr::addr_of_mut!(c_u).cast(),
        std::ptr::addr_of_mut!(kb_u).cast(),
        std::ptr::addr_of_mut!(cb_u).cast(),
    ];
    let mut p_suh = [
        std::ptr::addr_of_mut!(wp).cast(),
        std::ptr::addr_of_mut!(suhp).cast(),
        std::ptr::addr_of_mut!(r_u).cast(),
        std::ptr::addr_of_mut!(c_u).cast(),
    ];
    let mut p_svh = [
        std::ptr::addr_of_mut!(wp).cast(),
        std::ptr::addr_of_mut!(svhp).cast(),
        std::ptr::addr_of_mut!(r_u).cast(),
        std::ptr::addr_of_mut!(c_u).cast(),
    ];
    // SAFETY: EXL3 trellis dequant + WHT-128 suh/svh operate within allocated scratch extents.
    unsafe {
        kernels
            .dequant_exl3_mul1_tiles_bf16
            .launch((gx_tiles, 1, 1), (128, 1, 1), 0, stream, false, &mut p_dq)?;
        kernels
            .exl3_wht128_rows_suh_bf16
            .launch((gx_suh, 1, 1), (128, 1, 1), 0, stream, false, &mut p_suh)?;
        kernels
            .exl3_wht128_cols_svh_bf16
            .launch((gx_svh, 1, 1), (128, 1, 1), 0, stream, false, &mut p_svh)?;
    }
    stream.sync()?;
    Ok(())
}

fn raw_gguf_native_parts(mat: &DecodedMatrix) -> Option<(GgufNativeKind, &[u8], usize, usize)> {
    let (kind, bytes, rows, cols, blk_elems, smem_extra_per_32) = match mat {
        DecodedMatrix::RawQ4K { rows, cols, bytes } => (GgufNativeKind::Q4K, bytes.as_slice(), *rows, *cols, 256, 8),
        DecodedMatrix::RawQ5K { rows, cols, bytes } => (GgufNativeKind::Q5K, bytes.as_slice(), *rows, *cols, 256, 8),
        DecodedMatrix::RawIq4Xs { rows, cols, bytes } => (GgufNativeKind::Iq4Xs, bytes.as_slice(), *rows, *cols, 256, 4),
        DecodedMatrix::RawQ6K { rows, cols, bytes } => (GgufNativeKind::Q6K, bytes.as_slice(), *rows, *cols, 256, 4),
        DecodedMatrix::RawQ8_0 { rows, cols, bytes } => (GgufNativeKind::Q8_0, bytes.as_slice(), *rows, *cols, 32, 4),
        _ => return None,
    };
    if rows == 0 || cols == 0 || !cols.is_multiple_of(blk_elems) {
        return None;
    }
    let dyn_smem = cols + (cols / 32) * smem_extra_per_32;
    if dyn_smem > 49152 {
        return None;
    }
    Some((kind, bytes, rows, cols))
}

#[allow(clippy::too_many_arguments)]
fn upload_quant_linear_inner(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    scratch: &mut GpuQuantScratch,
    mat: DecodedMatrix,
    mode: DenseQuantMode,
    allow_native_exl3: bool,
    allow_native_gguf: bool,
) -> Result<QuantLinear, RuntimeError> {
    let rows = mat.rows();
    let cols = mat.cols();
    if allow_native_gguf
        && let Some((kind, bytes, r, c)) = raw_gguf_native_parts(&mat)
    {
        return Ok(QuantLinear::GgufNative {
            w: upload_slice(ctx, stream, bytes)?,
            kind,
            rows: r as u32,
            cols: c as u32,
        });
    }
    let eff = effective_quant_mode(mode, cols);
    if let DecodedMatrix::PreFp8 {
        w_u8, row_scales, ..
    } = &mat
        && eff == DenseQuantMode::Fp8
    {
        return Ok(QuantLinear::Fp8 {
            w: upload_slice(ctx, stream, w_u8)?,
            scales: upload_slice(ctx, stream, row_scales)?,
            rows: rows as u32,
            cols: cols as u32,
        });
    }
    if let DecodedMatrix::RawExl3 {
        k_bits,
        cb_id,
        trellis,
        suh,
        svh,
        ..
    } = &mat
    {
        if allow_native_exl3
            && (2..=8).contains(k_bits)
            && (allow_native_gguf
                || matches!(eff, DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad))
            && rows.is_multiple_of(128)
            && cols.is_multiple_of(128)
            && rows < 32768
        {
            return Ok(QuantLinear::Exl3 {
                trellis: upload_slice(ctx, stream, trellis)?,
                suh: upload_slice(ctx, stream, suh)?,
                svh: upload_slice(ctx, stream, svh)?,
                rows: rows as u32,
                cols: cols as u32,
                k_bits: *k_bits,
                cb_id: *cb_id,
            });
        }
        stage_raw_exl3_to_bf16_gpu(
            ctx, stream, kernels, scratch, trellis, suh, svh, rows, cols, *k_bits, *cb_id,
        )?;
        return quantize_staged_bf16_fns(
            ctx,
            stream,
            &kernels.reduce_absmax_bf16,
            &kernels.quantize_bf16_to_fp8,
            &kernels.quantize_bf16_to_nvfp4,
            scratch,
            rows,
            cols,
            eff,
        );
    }
    if let DecodedMatrix::RawQ4K { bytes, .. } = &mat {
        if eff == DenseQuantMode::Bf16 {
            let w = ctx.alloc(rows * cols * 2)?;
            let num_blocks = (rows * cols) / 256;
            scratch.ensure_raw_capacity(ctx, bytes.len())?;
            scratch.raw_stage.htod_async(bytes, stream)?;
            let mut src_p = scratch.raw_stage.dev_ptr();
            let mut dst_p = w.dev_ptr();
            let mut nb_u = num_blocks as u32;
            let mut params = [
                std::ptr::addr_of_mut!(src_p).cast(),
                std::ptr::addr_of_mut!(dst_p).cast(),
                std::ptr::addr_of_mut!(nb_u).cast(),
            ];
            // SAFETY: dequant_q4k_to_bf16 writes directly into newly allocated BF16 weight buffer w.
            unsafe {
                kernels.dequant_q4k_to_bf16.launch(
                    (nb_u.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    false,
                    &mut params,
                )?;
            }
            stream.sync()?;
            return Ok(QuantLinear::Bf16 {
                w,
                rows: rows as u32,
                cols: cols as u32,
            });
        }
        stage_raw_q4k_to_bf16_gpu(ctx, stream, kernels, scratch, bytes, rows * cols)?;
        return quantize_staged_bf16_fns(
            ctx,
            stream,
            &kernels.reduce_absmax_bf16,
            &kernels.quantize_bf16_to_fp8,
            &kernels.quantize_bf16_to_nvfp4,
            scratch,
            rows,
            cols,
            eff,
        );
    }
    let bf16_vec = mat.into_bf16();
    quantize_bf16_matrix_fns(
        ctx,
        stream,
        &kernels.reduce_absmax_bf16,
        &kernels.quantize_bf16_to_fp8,
        &kernels.quantize_bf16_to_nvfp4,
        scratch,
        &bf16_vec,
        rows,
        cols,
        eff,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn upload_quant_linear(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    scratch: &mut GpuQuantScratch,
    mat: DecodedMatrix,
    mode: DenseQuantMode,
) -> Result<QuantLinear, RuntimeError> {
    upload_quant_linear_inner(ctx, stream, kernels, scratch, mat, mode, true, false)
}

#[allow(clippy::too_many_arguments)]
fn upload_quant_linear_with_native(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    scratch: &mut GpuQuantScratch,
    mat: DecodedMatrix,
    mode: DenseQuantMode,
    allow_native_gguf: bool,
) -> Result<QuantLinear, RuntimeError> {
    upload_quant_linear_inner(ctx, stream, kernels, scratch, mat, mode, true, allow_native_gguf)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn upload_gated_pair(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    scratch: &mut GpuQuantScratch,
    gate: DecodedMatrix,
    up: DecodedMatrix,
    mode: DenseQuantMode,
) -> Result<UnifiedGatedPair, RuntimeError> {
    upload_gated_pair_with_native(ctx, stream, kernels, scratch, gate, up, mode, false)
}

#[allow(clippy::too_many_arguments)]
fn upload_gated_pair_with_native(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    scratch: &mut GpuQuantScratch,
    gate: DecodedMatrix,
    up: DecodedMatrix,
    mode: DenseQuantMode,
    allow_native_gguf: bool,
) -> Result<UnifiedGatedPair, RuntimeError> {
    let inter = gate.rows();
    let cols = gate.cols();
    if up.rows() != inter || up.cols() != cols {
        return Err(QuantError::InvalidShape(format!(
            "gated pair mismatch: gate ({inter}, {cols}) vs up ({}, {})",
            up.rows(),
            up.cols()
        ))
        .into());
    }
    if allow_native_gguf
        && matches!(gate, DecodedMatrix::RawExl3 { .. })
        && matches!(up, DecodedMatrix::RawExl3 { .. })
        && inter.is_multiple_of(128)
        && cols.is_multiple_of(128)
        && inter < 32768
    {
        let gq = upload_quant_linear_inner(ctx, stream, kernels, scratch, gate, mode, true, true)?;
        let uq = upload_quant_linear_inner(ctx, stream, kernels, scratch, up, mode, true, true)?;
        return Ok(UnifiedGatedPair::Exl3 {
            gate: Box::new(gq),
            up: Box::new(uq),
            inter: inter as u32,
            cols: cols as u32,
        });
    }
    if allow_native_gguf
        && let (Some((gate_kind, g_bytes, _, _)), Some((up_kind, u_bytes, _, _))) =
            (raw_gguf_native_parts(&gate), raw_gguf_native_parts(&up))
    {
        return Ok(UnifiedGatedPair::GgufNative {
            gate_w: upload_slice(ctx, stream, g_bytes)?,
            gate_kind,
            up_w: upload_slice(ctx, stream, u_bytes)?,
            up_kind,
            inter: inter as u32,
            cols: cols as u32,
        });
    }
    let eff = effective_quant_mode(mode, cols);

    if let (
        DecodedMatrix::PreFp8 {
            w_u8: gw,
            row_scales: gs,
            ..
        },
        DecodedMatrix::PreFp8 {
            w_u8: uw,
            row_scales: us,
            ..
        },
    ) = (&gate, &up)
        && eff == DenseQuantMode::Fp8
    {
        let mut combined_w = Vec::with_capacity(gw.len() + uw.len());
        combined_w.extend_from_slice(gw);
        combined_w.extend_from_slice(uw);
        let mut combined_s = Vec::with_capacity(gs.len() + us.len());
        combined_s.extend_from_slice(gs);
        combined_s.extend_from_slice(us);
        return Ok(UnifiedGatedPair::Fp8 {
            w: upload_slice(ctx, stream, &combined_w)?,
            scales: upload_slice(ctx, stream, &combined_s)?,
            inter: inter as u32,
            cols: cols as u32,
        });
    }

    if matches!(eff, DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad)
        || matches!(gate, DecodedMatrix::RawExl3 { .. })
        || matches!(up, DecodedMatrix::RawExl3 { .. })
    {
        let gq = upload_quant_linear_inner(ctx, stream, kernels, scratch, gate, eff, false, false)?;
        let uq = upload_quant_linear_inner(ctx, stream, kernels, scratch, up, eff, false, false)?;
        return match (gq, uq) {
            (QuantLinear::Bf16 { w: gw, .. }, QuantLinear::Bf16 { w: uw, .. }) => {
                let half = inter * cols * 2;
                let mut host = vec![0u8; half * 2];
                gw.dtoh_async(&mut host[..half], stream)?;
                uw.dtoh_async(&mut host[half..], stream)?;
                stream.sync()?;
                Ok(UnifiedGatedPair::Bf16 {
                    w: upload_slice(ctx, stream, &host)?,
                    inter: inter as u32,
                    cols: cols as u32,
                })
            }
            (
                QuantLinear::Fp8 {
                    w: gw, scales: gs, ..
                },
                QuantLinear::Fp8 {
                    w: uw, scales: us, ..
                },
            ) => {
                let half_w = inter * cols;
                let half_s = inter * 4;
                let mut host_w = vec![0u8; half_w * 2];
                let mut host_s = vec![0u8; half_s * 2];
                gw.dtoh_async(&mut host_w[..half_w], stream)?;
                uw.dtoh_async(&mut host_w[half_w..], stream)?;
                gs.dtoh_async(&mut host_s[..half_s], stream)?;
                us.dtoh_async(&mut host_s[half_s..], stream)?;
                stream.sync()?;
                Ok(UnifiedGatedPair::Fp8 {
                    w: upload_slice(ctx, stream, &host_w)?,
                    scales: upload_slice(ctx, stream, &host_s)?,
                    inter: inter as u32,
                    cols: cols as u32,
                })
            }
            (
                QuantLinear::Nvfp4 {
                    packed: gp,
                    scales: gs,
                    scale2: gs2,
                    use_hadamard,
                    ..
                },
                QuantLinear::Nvfp4 {
                    packed: up_buf,
                    scales: us,
                    scale2: us2,
                    ..
                },
            ) => {
                let mut g_s2 = [0.0f32; 1];
                let mut u_s2 = [0.0f32; 1];
                gs2.dtoh_async(&mut g_s2, stream)?;
                us2.dtoh_async(&mut u_s2, stream)?;
                stream.sync()?;
                let half_w = inter * cols / 2;
                let half_s = inter * cols / 16;
                let packed = ctx.alloc(half_w * 2)?;
                let scales = ctx.alloc(half_s * 2)?;
                let scale2 = upload_slice(ctx, stream, &[g_s2[0], u_s2[0]])?;
                let mut host_p = vec![0u8; half_w * 2];
                let mut host_s = vec![0u8; half_s * 2];
                gp.dtoh_async(&mut host_p[..half_w], stream)?;
                up_buf.dtoh_async(&mut host_p[half_w..], stream)?;
                gs.dtoh_async(&mut host_s[..half_s], stream)?;
                us.dtoh_async(&mut host_s[half_s..], stream)?;
                stream.sync()?;
                packed.htod_async(&host_p, stream)?;
                scales.htod_async(&host_s, stream)?;
                stream.sync()?;
                Ok(UnifiedGatedPair::Nvfp4 {
                    packed,
                    scales,
                    scale2,
                    inter: inter as u32,
                    cols: cols as u32,
                    use_hadamard,
                })
            }
            _ => Err(RuntimeError::InvalidArgument(
                "mismatched gated pair quant modes".into(),
            )),
        };
    }

    let g_bf16 = gate.into_bf16();
    let u_bf16 = up.into_bf16();
    let mut combined = Vec::with_capacity(g_bf16.len() + u_bf16.len());
    combined.extend_from_slice(&g_bf16);
    combined.extend_from_slice(&u_bf16);

    match eff {
        DenseQuantMode::Bf16 => Ok(UnifiedGatedPair::Bf16 {
            w: upload_slice(ctx, stream, &combined)?,
            inter: inter as u32,
            cols: cols as u32,
        }),
        DenseQuantMode::Fp8 => match quantize_bf16_matrix_fns(
            ctx,
            stream,
            &kernels.reduce_absmax_bf16,
            &kernels.quantize_bf16_to_fp8,
            &kernels.quantize_bf16_to_nvfp4,
            scratch,
            &combined,
            inter * 2,
            cols,
            DenseQuantMode::Fp8,
        )? {
            QuantLinear::Fp8 { w, scales, .. } => Ok(UnifiedGatedPair::Fp8 {
                w,
                scales,
                inter: inter as u32,
                cols: cols as u32,
            }),
            _ => unreachable!(),
        },
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            let gq = quantize_bf16_matrix_fns(
                ctx,
                stream,
                &kernels.reduce_absmax_bf16,
                &kernels.quantize_bf16_to_fp8,
                &kernels.quantize_bf16_to_nvfp4,
                scratch,
                &g_bf16,
                inter,
                cols,
                eff,
            )?;
            let uq = quantize_bf16_matrix_fns(
                ctx,
                stream,
                &kernels.reduce_absmax_bf16,
                &kernels.quantize_bf16_to_fp8,
                &kernels.quantize_bf16_to_nvfp4,
                scratch,
                &u_bf16,
                inter,
                cols,
                eff,
            )?;
            match (gq, uq) {
                (
                    QuantLinear::Nvfp4 {
                        packed: gp,
                        scales: gs,
                        scale2: gs2,
                        use_hadamard,
                        ..
                    },
                    QuantLinear::Nvfp4 {
                        packed: up_buf,
                        scales: us,
                        scale2: us2,
                        ..
                    },
                ) => {
                    let mut g_s2 = [0.0f32; 1];
                    let mut u_s2 = [0.0f32; 1];
                    gs2.dtoh_async(&mut g_s2, stream)?;
                    us2.dtoh_async(&mut u_s2, stream)?;
                    stream.sync()?;
                    let half_w = inter * cols / 2;
                    let half_s = inter * cols / 16;
                    let packed = ctx.alloc(half_w * 2)?;
                    let scales = ctx.alloc(half_s * 2)?;
                    let scale2 = ctx.alloc(8)?;
                    scale2.htod_async(&[g_s2[0], u_s2[0]], stream)?;
                    stream.sync()?;
                    let mut host_p = vec![0u8; half_w * 2];
                    let mut host_s = vec![0u8; half_s * 2];
                    gp.dtoh_async(&mut host_p[..half_w], stream)?;
                    up_buf.dtoh_async(&mut host_p[half_w..], stream)?;
                    gs.dtoh_async(&mut host_s[..half_s], stream)?;
                    us.dtoh_async(&mut host_s[half_s..], stream)?;
                    stream.sync()?;
                    packed.htod_async(&host_p, stream)?;
                    scales.htod_async(&host_s, stream)?;
                    stream.sync()?;
                    Ok(UnifiedGatedPair::Nvfp4 {
                        packed,
                        scales,
                        scale2,
                        inter: inter as u32,
                        cols: cols as u32,
                        use_hadamard,
                    })
                }
                _ => Err(RuntimeError::InvalidArgument(
                    "expected nvfp4 gated pair".into(),
                )),
            }
        }
    }
}

pub(crate) fn transpose_bf16_rows_cols(src: &[u16], src_rows: usize, src_cols: usize) -> Vec<u16> {
    let mut dst = vec![0u16; src.len()];
    for r in 0..src_rows {
        let r_off = r * src_cols;
        for c in 0..src_cols {
            dst[c * src_rows + r] = src[r_off + c];
        }
    }
    dst
}

pub(crate) type ExpertTripleBf16 = (Vec<u16>, Vec<u16>, Vec<u16>);

pub(crate) fn load_expert_triples(
    source: &dyn TensorSource,
    layer: usize,
    ne: usize,
    hidden: usize,
    inter: usize,
) -> Result<Vec<ExpertTripleBf16>, RuntimeError> {
    let e0_gate_names = layer_candidates(
        layer,
        &["ffn_gate.0.weight"],
        &[
            "mlp.experts.0.gate_proj.weight",
            "block_sparse_moe.experts.0.w1.weight",
            "experts.0.gate_proj.weight",
        ],
    );
    if try_load_matrix_candidates(source, &e0_gate_names)?.is_some() {
        let mut out = Vec::with_capacity(ne);
        for e in 0..ne {
            let g_gguf = format!("ffn_gate.{e}.weight");
            let u_gguf = format!("ffn_up.{e}.weight");
            let d_gguf = format!("ffn_down.{e}.weight");
            let g_hf0 = format!("mlp.experts.{e}.gate_proj.weight");
            let g_hf1 = format!("block_sparse_moe.experts.{e}.w1.weight");
            let g_hf2 = format!("experts.{e}.gate_proj.weight");
            let u_hf0 = format!("mlp.experts.{e}.up_proj.weight");
            let u_hf1 = format!("block_sparse_moe.experts.{e}.w3.weight");
            let u_hf2 = format!("experts.{e}.up_proj.weight");
            let d_hf0 = format!("mlp.experts.{e}.down_proj.weight");
            let d_hf1 = format!("block_sparse_moe.experts.{e}.w2.weight");
            let d_hf2 = format!("experts.{e}.down_proj.weight");
            let (_, ge) = load_matrix_candidates(
                source,
                &layer_candidates(layer, &[&g_gguf], &[&g_hf0, &g_hf1, &g_hf2]),
            )?;
            let (_, ue) = load_matrix_candidates(
                source,
                &layer_candidates(layer, &[&u_gguf], &[&u_hf0, &u_hf1, &u_hf2]),
            )?;
            let (_, de) = load_matrix_candidates(
                source,
                &layer_candidates(layer, &[&d_gguf], &[&d_hf0, &d_hf1, &d_hf2]),
            )?;
            out.push((ge.into_bf16(), ue.into_bf16(), de.into_bf16()));
        }
        return Ok(out);
    }

    let fused_gu_cands = layer_candidates(
        layer,
        &[],
        &["mlp.experts.gate_up_proj", "mlp.experts.gate_up_proj.weight"],
    );
    if let Some((gu_meta, gu_all)) = try_load_matrix_candidates(source, &fused_gu_cands)? {
        let dn_cands = layer_candidates(
            layer,
            &[],
            &["mlp.experts.down_proj", "mlp.experts.down_proj.weight"],
        );
        let (dn_meta, dn_all) = load_matrix_candidates(source, &dn_cands)?;
        let gu_bf16 = gu_all.into_bf16();
        let dn_bf16 = dn_all.into_bf16();
        let gu_transposed = gu_meta.shape.len() == 3
            && gu_meta.shape[1] as usize == hidden
            && gu_meta.shape[2] as usize == 2 * inter
            && hidden != 2 * inter;
        let dn_transposed = dn_meta.shape.len() == 3
            && dn_meta.shape[1] as usize == inter
            && dn_meta.shape[2] as usize == hidden
            && hidden != inter;

        let gu_exp_elems = 2 * inter * hidden;
        let half_elems = inter * hidden;
        let dn_exp_elems = hidden * inter;
        if gu_bf16.len() != ne * gu_exp_elems || dn_bf16.len() != ne * dn_exp_elems {
            return Err(QuantError::InvalidShape(format!(
                "layer {layer} fused 3D MoE shape mismatch"
            ))
            .into());
        }
        let mut out = Vec::with_capacity(ne);
        for e in 0..ne {
            let raw_gu = &gu_bf16[e * gu_exp_elems..(e + 1) * gu_exp_elems];
            let gu_rc = if gu_transposed {
                transpose_bf16_rows_cols(raw_gu, hidden, 2 * inter)
            } else {
                raw_gu.to_vec()
            };
            let g_vec = gu_rc[..half_elems].to_vec();
            let u_vec = gu_rc[half_elems..].to_vec();
            let raw_dn = &dn_bf16[e * dn_exp_elems..(e + 1) * dn_exp_elems];
            let d_vec = if dn_transposed {
                transpose_bf16_rows_cols(raw_dn, inter, hidden)
            } else {
                raw_dn.to_vec()
            };
            out.push((g_vec, u_vec, d_vec));
        }
        return Ok(out);
    }

    let g_cands = layer_candidates(
        layer,
        &["ffn_gate_exps.weight"],
        &[
            "mlp.switch_mlp.gate_proj.weight",
            "block_sparse_moe.switch_mlp.gate_proj.weight",
            "block_sparse_moe.switch_mlp.w1.weight",
        ],
    );
    let u_cands = layer_candidates(
        layer,
        &["ffn_up_exps.weight"],
        &[
            "mlp.switch_mlp.up_proj.weight",
            "block_sparse_moe.switch_mlp.up_proj.weight",
            "block_sparse_moe.switch_mlp.w3.weight",
        ],
    );
    let d_cands = layer_candidates(
        layer,
        &["ffn_down_exps.weight"],
        &[
            "mlp.switch_mlp.down_proj.weight",
            "block_sparse_moe.switch_mlp.down_proj.weight",
            "block_sparse_moe.switch_mlp.w2.weight",
        ],
    );
    let (_, g_all) = load_matrix_candidates(source, &g_cands)?;
    let (_, u_all) = load_matrix_candidates(source, &u_cands)?;
    let (_, d_all) = load_matrix_candidates(source, &d_cands)?;
    let mut out = Vec::with_capacity(ne);
    for e in 0..ne {
        let g = g_all.slice_rows(e * inter, inter)?.into_bf16();
        let u = u_all.slice_rows(e * inter, inter)?.into_bf16();
        let d = d_all.slice_rows(e * hidden, hidden)?.into_bf16();
        out.push((g, u, d));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn try_upload_experts_raw_exl3(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    source: &dyn TensorSource,
    layer: usize,
    ne: usize,
    hidden: usize,
    inter: usize,
) -> Result<Option<UnifiedExperts>, RuntimeError> {
    if !hidden.is_multiple_of(128) || !inter.is_multiple_of(128) || ne == 0 {
        return Ok(None);
    }
    let e0_names = layer_candidates(
        layer,
        &[],
        &[
            "mlp.experts.0.gate_proj.weight",
            "block_sparse_moe.experts.0.w1.weight",
            "experts.0.gate_proj.weight",
        ],
    );
    let mut matched_idx = None;
    for (idx, name) in e0_names.iter().enumerate() {
        if let Some((_, DecodedMatrix::RawExl3 { k_bits, .. })) =
            try_decode_exl3_matrix(source, name)?
            && k_bits == 4
        {
            matched_idx = Some(idx);
            break;
        }
    }
    let Some(pat_idx) = matched_idx else {
        return Ok(None);
    };

    let gu_tr_bytes = (hidden * inter) / 2;
    let dn_tr_bytes = (inter * hidden) / 2;
    let mut gate_trellis = Vec::with_capacity(ne * gu_tr_bytes);
    let mut gate_suh = Vec::with_capacity(ne * hidden);
    let mut gate_svh = Vec::with_capacity(ne * inter);
    let mut up_trellis = Vec::with_capacity(ne * gu_tr_bytes);
    let mut up_suh = Vec::with_capacity(ne * hidden);
    let mut up_svh = Vec::with_capacity(ne * inter);
    let mut down_trellis = Vec::with_capacity(ne * dn_tr_bytes);
    let mut down_suh = Vec::with_capacity(ne * inter);
    let mut down_svh = Vec::with_capacity(ne * hidden);
    let mut cb_ref: Option<u32> = None;

    for e in 0..ne {
        let g_hf = [
            format!("mlp.experts.{e}.gate_proj.weight"),
            format!("block_sparse_moe.experts.{e}.w1.weight"),
            format!("experts.{e}.gate_proj.weight"),
        ];
        let u_hf = [
            format!("mlp.experts.{e}.up_proj.weight"),
            format!("block_sparse_moe.experts.{e}.w3.weight"),
            format!("experts.{e}.up_proj.weight"),
        ];
        let d_hf = [
            format!("mlp.experts.{e}.down_proj.weight"),
            format!("block_sparse_moe.experts.{e}.w2.weight"),
            format!("experts.{e}.down_proj.weight"),
        ];
        let g_cands = layer_candidates(layer, &[], &[&g_hf[0], &g_hf[1], &g_hf[2]]);
        let u_cands = layer_candidates(layer, &[], &[&u_hf[0], &u_hf[1], &u_hf[2]]);
        let d_cands = layer_candidates(layer, &[], &[&d_hf[0], &d_hf[1], &d_hf[2]]);

        let Some((_, DecodedMatrix::RawExl3 {
            rows: gr,
            cols: gc,
            k_bits: gkb,
            cb_id: gcb,
            trellis: gtr,
            suh: gsu,
            svh: gsv,
        })) = try_decode_exl3_matrix(source, &g_cands[pat_idx])?
        else {
            return Ok(None);
        };
        let Some((_, DecodedMatrix::RawExl3 {
            rows: ur,
            cols: uc,
            k_bits: ukb,
            cb_id: ucb,
            trellis: utr,
            suh: usu,
            svh: usv,
        })) = try_decode_exl3_matrix(source, &u_cands[pat_idx])?
        else {
            return Ok(None);
        };
        let Some((_, DecodedMatrix::RawExl3 {
            rows: dr,
            cols: dc,
            k_bits: dkb,
            cb_id: dcb,
            trellis: dtr,
            suh: dsu,
            svh: dsv,
        })) = try_decode_exl3_matrix(source, &d_cands[pat_idx])?
        else {
            return Ok(None);
        };

        if gkb != 4
            || ukb != 4
            || dkb != 4
            || gcb != ucb
            || gcb != dcb
            || gr != inter
            || gc != hidden
            || ur != inter
            || uc != hidden
            || dr != hidden
            || dc != inter
            || gtr.len() != gu_tr_bytes
            || utr.len() != gu_tr_bytes
            || dtr.len() != dn_tr_bytes
        {
            return Ok(None);
        }
        if let Some(prev) = cb_ref {
            if prev != gcb {
                return Ok(None);
            }
        } else {
            cb_ref = Some(gcb);
        }

        gate_trellis.extend_from_slice(&gtr);
        gate_suh.extend_from_slice(&gsu);
        gate_svh.extend_from_slice(&gsv);
        up_trellis.extend_from_slice(&utr);
        up_suh.extend_from_slice(&usu);
        up_svh.extend_from_slice(&usv);
        down_trellis.extend_from_slice(&dtr);
        down_suh.extend_from_slice(&dsu);
        down_svh.extend_from_slice(&dsv);
    }

    Ok(Some(UnifiedExperts::Exl3 {
        gate_trellis: upload_slice(ctx, stream, &gate_trellis)?,
        gate_suh: upload_slice(ctx, stream, &gate_suh)?,
        gate_svh: upload_slice(ctx, stream, &gate_svh)?,
        up_trellis: upload_slice(ctx, stream, &up_trellis)?,
        up_suh: upload_slice(ctx, stream, &up_suh)?,
        up_svh: upload_slice(ctx, stream, &up_svh)?,
        down_trellis: upload_slice(ctx, stream, &down_trellis)?,
        down_suh: upload_slice(ctx, stream, &down_suh)?,
        down_svh: upload_slice(ctx, stream, &down_svh)?,
        cb_id: cb_ref.unwrap_or(2),
    }))
}

#[allow(clippy::too_many_arguments)]
fn upload_experts(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    scratch: &mut GpuQuantScratch,
    triples: Vec<(Vec<u16>, Vec<u16>, Vec<u16>)>,
    hidden: usize,
    inter: usize,
    mode: DenseQuantMode,
) -> Result<UnifiedExperts, RuntimeError> {
    let ne = triples.len();
    let eff = match mode {
        DenseQuantMode::Bf16 => DenseQuantMode::Bf16,
        DenseQuantMode::Fp8 => {
            if hidden.is_multiple_of(4) && inter.is_multiple_of(4) && hidden >= 4 && inter >= 4 {
                DenseQuantMode::Fp8
            } else {
                DenseQuantMode::Bf16
            }
        }
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            if hidden >= 16
                && inter >= 16
                && hidden.is_multiple_of(16)
                && inter.is_multiple_of(16)
            {
                // Routed MoE kernels consume un-rotated NVFP4 without Hadamard transform.
                DenseQuantMode::Nvfp4NoHad
            } else if hidden >= 4 && inter >= 4 && hidden.is_multiple_of(4) && inter.is_multiple_of(4)
            {
                DenseQuantMode::Fp8
            } else {
                DenseQuantMode::Bf16
            }
        }
    };

    match eff {
        DenseQuantMode::Bf16 => {
            let mut gu = Vec::with_capacity(ne * 2 * inter * hidden);
            let mut dn = Vec::with_capacity(ne * hidden * inter);
            for (g, u, d) in triples {
                gu.extend_from_slice(&g);
                gu.extend_from_slice(&u);
                dn.extend_from_slice(&d);
            }
            Ok(UnifiedExperts::Bf16 {
                gate_up_w: upload_slice(ctx, stream, &gu)?,
                down_w: upload_slice(ctx, stream, &dn)?,
            })
        }
        DenseQuantMode::Fp8 => {
            let mut gu_w = vec![0u8; ne * 2 * inter * hidden];
            let mut gu_s = vec![0.0f32; ne * 2 * inter];
            let mut dn_w = vec![0u8; ne * hidden * inter];
            let mut dn_s = vec![0.0f32; ne * hidden];
            let gu_w_len = 2 * inter * hidden;
            let gu_s_len = 2 * inter;
            let dn_w_len = hidden * inter;

            for (e, (g, u, d)) in triples.into_iter().enumerate() {
                let mut combined = Vec::with_capacity(gu_w_len);
                combined.extend_from_slice(&g);
                combined.extend_from_slice(&u);
                let QuantLinear::Fp8 { w, scales, .. } = quantize_bf16_matrix_fns(
                    ctx,
                    stream,
                    &kernels.reduce_absmax_bf16,
                    &kernels.quantize_bf16_to_fp8,
                    &kernels.quantize_bf16_to_nvfp4,
                    scratch,
                    &combined,
                    2 * inter,
                    hidden,
                    DenseQuantMode::Fp8,
                )?
                else {
                    unreachable!();
                };
                w.dtoh_async(&mut gu_w[e * gu_w_len..(e + 1) * gu_w_len], stream)?;
                scales.dtoh_async(&mut gu_s[e * gu_s_len..(e + 1) * gu_s_len], stream)?;

                let QuantLinear::Fp8 { w: dw, scales: ds, .. } = quantize_bf16_matrix_fns(
                    ctx,
                    stream,
                    &kernels.reduce_absmax_bf16,
                    &kernels.quantize_bf16_to_fp8,
                    &kernels.quantize_bf16_to_nvfp4,
                    scratch,
                    &d,
                    hidden,
                    inter,
                    DenseQuantMode::Fp8,
                )?
                else {
                    unreachable!();
                };
                dw.dtoh_async(&mut dn_w[e * dn_w_len..(e + 1) * dn_w_len], stream)?;
                ds.dtoh_async(&mut dn_s[e * hidden..(e + 1) * hidden], stream)?;
                stream.sync()?;
            }

            Ok(UnifiedExperts::Fp8 {
                gate_up_w: upload_slice(ctx, stream, &gu_w)?,
                gate_up_scales: upload_slice(ctx, stream, &gu_s)?,
                down_w: upload_slice(ctx, stream, &dn_w)?,
                down_scales: upload_slice(ctx, stream, &dn_s)?,
            })
        }
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            let half_gu_w = inter * (hidden / 2);
            let half_gu_s = inter * (hidden / 16);
            let gu_w_exp = half_gu_w * 2;
            let gu_s_exp = half_gu_s * 2;
            let dn_w_exp = hidden * (inter / 2);
            let dn_s_exp = hidden * (inter / 16);

            let bf16_amax = |slice: &[u16]| -> f32 {
                let mut best: u16 = 0;
                for &bits in slice {
                    let ab = bits & 0x7fff;
                    if ab < 0x7f80 && ab > best {
                        best = ab;
                    }
                }
                bf16::from_bits(best).to_f32()
            };

            let mut stg_gs2 = Vec::with_capacity(ne);
            let mut stg_us2 = Vec::with_capacity(ne);
            let mut stg_ds2 = Vec::with_capacity(ne);
            for (g, u, d) in &triples {
                stg_gs2.push((bf16_amax(g) / (6.0f32 * 448.0f32)).max(1e-8f32));
                stg_us2.push((bf16_amax(u) / (6.0f32 * 448.0f32)).max(1e-8f32));
                stg_ds2.push((bf16_amax(d) / (6.0f32 * 448.0f32)).max(1e-8f32));
            }

            let gate_up_packed = ctx.alloc(ne * gu_w_exp)?;
            let gate_up_scales = ctx.alloc(ne * gu_s_exp)?;
            let gate_scale2 = upload_slice(ctx, stream, &stg_gs2)?;
            let up_scale2 = upload_slice(ctx, stream, &stg_us2)?;
            let down_packed = ctx.alloc(ne * dn_w_exp)?;
            let down_scales = ctx.alloc(ne * dn_s_exp)?;
            let down_scale2 = upload_slice(ctx, stream, &stg_ds2)?;

            let gu_elems = inter * hidden;
            let dn_elems = hidden * inter;
            scratch.ensure_capacity(ctx, gu_elems.max(dn_elems))?;

            let launch_q = |src: &[u16],
                            rows: usize,
                            cols: usize,
                            dst_p_in: u64,
                            dst_s_in: u64,
                            s2_p_in: u64,
                            scratch: &mut GpuQuantScratch|
             -> Result<(), RuntimeError> {
                scratch.bf16_stage.htod_async(src, stream)?;
                let mut src_p = scratch.bf16_stage.dev_ptr();
                let mut dst_p = dst_p_in;
                let mut dst_s = dst_s_in;
                let mut s2_p = s2_p_in;
                let mut r_u = rows as u32;
                let mut c_u = cols as u32;
                let mut had_u = 0u32;
                let mut perm_u = 0u32;
                let q_gx = ((rows * cols) as u32).div_ceil(16 * 128);
                let mut q_params = [
                    std::ptr::addr_of_mut!(src_p).cast(),
                    std::ptr::addr_of_mut!(dst_p).cast(),
                    std::ptr::addr_of_mut!(dst_s).cast(),
                    std::ptr::addr_of_mut!(s2_p).cast(),
                    std::ptr::addr_of_mut!(r_u).cast(),
                    std::ptr::addr_of_mut!(c_u).cast(),
                    std::ptr::addr_of_mut!(had_u).cast(),
                    std::ptr::addr_of_mut!(perm_u).cast(),
                ];
                // SAFETY: pre-allocated layer buffers and scratch match quantize_bf16_to_nvfp4 signature.
                unsafe {
                    kernels.quantize_bf16_to_nvfp4.launch(
                        (q_gx, 1, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        false,
                        &mut q_params,
                    )?;
                }
                Ok(())
            };

            for (e, (g, u, d)) in triples.iter().enumerate() {
                launch_q(
                    g,
                    inter,
                    hidden,
                    gate_up_packed.slice_ptr(e * gu_w_exp),
                    gate_up_scales.slice_ptr(e * gu_s_exp),
                    gate_scale2.slice_ptr(e * 4),
                    scratch,
                )?;
                launch_q(
                    u,
                    inter,
                    hidden,
                    gate_up_packed.slice_ptr(e * gu_w_exp + half_gu_w),
                    gate_up_scales.slice_ptr(e * gu_s_exp + half_gu_s),
                    up_scale2.slice_ptr(e * 4),
                    scratch,
                )?;
                launch_q(
                    d,
                    hidden,
                    inter,
                    down_packed.slice_ptr(e * dn_w_exp),
                    down_scales.slice_ptr(e * dn_s_exp),
                    down_scale2.slice_ptr(e * 4),
                    scratch,
                )?;
            }
            stream.sync()?;
            drop(triples);

            Ok(UnifiedExperts::Nvfp4 {
                gate_up_packed,
                gate_up_scales,
                gate_scale2,
                up_scale2,
                down_packed,
                down_scales,
                down_scale2,
            })
        }
    }
}

/// Fast tight upper bound on `max(|w|)` directly from raw `Q4_K` 144-byte super-block headers
/// without dequantizing nibbles or synchronizing the GPU per expert.
fn q4k_raw_absmax_bound(raw: &[u8]) -> f32 {
    let mut best = 0.0f32;
    let (chunks, _) = raw.as_chunks::<144>();
    for chunk in chunks {
        let d = f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32().abs();
        let dmin = f16::from_bits(u16::from_le_bytes([chunk[2], chunk[3]])).to_f32().abs();
        if !d.is_finite() || !dmin.is_finite() {
            continue;
        }
        let scales: [u8; 12] = chunk[4..16].try_into().unwrap_or([0u8; 12]);
        let (sc, m) = danlu_quant::blocks::unpack_q4k_scales(&scales);
        for j in 0..8 {
            let hi = (d * (sc[j] as f32) * 15.0 - dmin * (m[j] as f32)).abs();
            let lo = (dmin * (m[j] as f32)).abs();
            let cand = hi.max(lo);
            if cand > best {
                best = cand;
            }
        }
    }
    best
}

/// Fast zero-CPU-dequant, sync-free MoE expert loader for 3D GGUF `Q4_K` expert tensors
/// (`blk.{l}.ffn_{gate,up,down}_exps.weight`) directly into GPU NVFP4.
#[allow(clippy::too_many_arguments)]
fn try_upload_experts_raw_q4k(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    scratch: &mut GpuQuantScratch,
    source: &dyn TensorSource,
    layer: usize,
    ne: usize,
    hidden: usize,
    inter: usize,
    mode: DenseQuantMode,
) -> Result<Option<UnifiedExperts>, RuntimeError> {
    if !matches!(mode, DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad)
        || !hidden.is_multiple_of(256)
        || !inter.is_multiple_of(256)
        || hidden < 256
        || inter < 256
    {
        return Ok(None);
    }
    let g_name = format!("blk.{layer}.ffn_gate_exps.weight");
    let u_name = format!("blk.{layer}.ffn_up_exps.weight");
    let d_name = format!("blk.{layer}.ffn_down_exps.weight");
    let (Some(gm), Some(um), Some(dm)) = (
        source.tensor_meta(&g_name),
        source.tensor_meta(&u_name),
        source.tensor_meta(&d_name),
    ) else {
        return Ok(None);
    };
    if gm.ggml_type != Some(GgmlType::Q4_K)
        || um.ggml_type != Some(GgmlType::Q4_K)
        || dm.ggml_type != Some(GgmlType::Q4_K)
    {
        return Ok(None);
    }

    let g_bytes = source.read_tensor_cow(&g_name)?;
    let u_bytes = source.read_tensor_cow(&u_name)?;
    let d_bytes = source.read_tensor_cow(&d_name)?;
    let gu_raw_exp = inter * (hidden / 256) * 144;
    let dn_raw_exp = hidden * (inter / 256) * 144;
    if g_bytes.len() != ne * gu_raw_exp
        || u_bytes.len() != ne * gu_raw_exp
        || d_bytes.len() != ne * dn_raw_exp
    {
        return Ok(None);
    }

    let mut stg_gs2 = Vec::with_capacity(ne);
    let mut stg_us2 = Vec::with_capacity(ne);
    let mut stg_ds2 = Vec::with_capacity(ne);
    for e in 0..ne {
        let ga = q4k_raw_absmax_bound(&g_bytes[e * gu_raw_exp..(e + 1) * gu_raw_exp]);
        let ua = q4k_raw_absmax_bound(&u_bytes[e * gu_raw_exp..(e + 1) * gu_raw_exp]);
        let da = q4k_raw_absmax_bound(&d_bytes[e * dn_raw_exp..(e + 1) * dn_raw_exp]);
        stg_gs2.push((ga / (6.0f32 * 448.0f32)).max(1e-8f32));
        stg_us2.push((ua / (6.0f32 * 448.0f32)).max(1e-8f32));
        stg_ds2.push((da / (6.0f32 * 448.0f32)).max(1e-8f32));
    }

    let half_gu_w = inter * (hidden / 2);
    let half_gu_s = inter * (hidden / 16);
    let gu_w_exp = half_gu_w * 2;
    let gu_s_exp = half_gu_s * 2;
    let dn_w_exp = hidden * (inter / 2);
    let dn_s_exp = hidden * (inter / 16);

    let gate_up_packed = ctx.alloc(ne * gu_w_exp)?;
    let gate_up_scales = ctx.alloc(ne * gu_s_exp)?;
    let gate_scale2 = upload_slice(ctx, stream, &stg_gs2)?;
    let up_scale2 = upload_slice(ctx, stream, &stg_us2)?;
    let down_packed = ctx.alloc(ne * dn_w_exp)?;
    let down_scales = ctx.alloc(ne * dn_s_exp)?;
    let down_scale2 = upload_slice(ctx, stream, &stg_ds2)?;

    let gu_elems = inter * hidden;
    let dn_elems = hidden * inter;
    scratch.ensure_capacity(ctx, gu_elems.max(dn_elems))?;
    scratch.ensure_raw_capacity(ctx, gu_raw_exp.max(dn_raw_exp))?;

    let transcode_async = |raw: &[u8],
                           rows: usize,
                           cols: usize,
                           dst_p_in: u64,
                           dst_s_in: u64,
                           s2_p_in: u64,
                           scratch: &mut GpuQuantScratch|
     -> Result<(), RuntimeError> {
        let n = rows * cols;
        stage_raw_q4k_to_bf16_gpu(ctx, stream, kernels, scratch, raw, n)?;
        let mut src_p = scratch.bf16_stage.dev_ptr();
        let mut dst_p = dst_p_in;
        let mut dst_s = dst_s_in;
        let mut s2_p = s2_p_in;
        let mut r_u = rows as u32;
        let mut c_u = cols as u32;
        let mut had_u = 0u32;
        let mut perm_u = 0u32;
        let q_gx = (n as u32).div_ceil(16 * 128);
        let mut q_params = [
            std::ptr::addr_of_mut!(src_p).cast(),
            std::ptr::addr_of_mut!(dst_p).cast(),
            std::ptr::addr_of_mut!(dst_s).cast(),
            std::ptr::addr_of_mut!(s2_p).cast(),
            std::ptr::addr_of_mut!(r_u).cast(),
            std::ptr::addr_of_mut!(c_u).cast(),
            std::ptr::addr_of_mut!(had_u).cast(),
            std::ptr::addr_of_mut!(perm_u).cast(),
        ];
        // SAFETY: quantize_bf16_to_nvfp4 writes directly into pre-allocated expert slices.
        unsafe {
            kernels.quantize_bf16_to_nvfp4.launch(
                (q_gx, 1, 1),
                (128, 1, 1),
                0,
                stream,
                false,
                &mut q_params,
            )?;
        }
        Ok(())
    };

    for e in 0..ne {
        transcode_async(
            &g_bytes[e * gu_raw_exp..(e + 1) * gu_raw_exp],
            inter,
            hidden,
            gate_up_packed.slice_ptr(e * gu_w_exp),
            gate_up_scales.slice_ptr(e * gu_s_exp),
            gate_scale2.slice_ptr(e * 4),
            scratch,
        )?;
        transcode_async(
            &u_bytes[e * gu_raw_exp..(e + 1) * gu_raw_exp],
            inter,
            hidden,
            gate_up_packed.slice_ptr(e * gu_w_exp + half_gu_w),
            gate_up_scales.slice_ptr(e * gu_s_exp + half_gu_s),
            up_scale2.slice_ptr(e * 4),
            scratch,
        )?;
        transcode_async(
            &d_bytes[e * dn_raw_exp..(e + 1) * dn_raw_exp],
            hidden,
            inter,
            down_packed.slice_ptr(e * dn_w_exp),
            down_scales.slice_ptr(e * dn_s_exp),
            down_scale2.slice_ptr(e * 4),
            scratch,
        )?;
    }
    stream.sync()?;

    Ok(Some(UnifiedExperts::Nvfp4 {
        gate_up_packed,
        gate_up_scales,
        gate_scale2,
        up_scale2,
        down_packed,
        down_scales,
        down_scale2,
    }))
}

pub fn load_unified_weights(
    source: &dyn TensorSource,
    cfg: &ModelConfig,
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    mode: DenseQuantMode,
) -> Result<UnifiedWeights, RuntimeError> {
    load_unified_weights_with_policy(source, cfg, ctx, stream, kernels, mode, None)
}

pub fn load_unified_weights_with_policy(
    source: &dyn TensorSource,
    cfg: &ModelConfig,
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    mode: DenseQuantMode,
    smart_policy: Option<&SmartQuantPolicy>,
) -> Result<UnifiedWeights, RuntimeError> {
    load_unified_weights_opts(source, cfg, ctx, stream, kernels, mode, smart_policy, false)
}

#[allow(clippy::too_many_arguments)]
pub fn load_unified_weights_opts(
    source: &dyn TensorSource,
    cfg: &ModelConfig,
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    mode: DenseQuantMode,
    smart_policy: Option<&SmartQuantPolicy>,
    allow_native_gguf: bool,
) -> Result<UnifiedWeights, RuntimeError> {
    let hidden = cfg.hidden_size as usize;
    let inter = cfg.intermediate_size as usize;
    let mut scratch = GpuQuantScratch::new(ctx, (hidden * inter.max(hidden)).max(65536))?;

    let (_, embed_mat) = load_matrix_candidates(
        source,
        &[
            "token_embd.weight".into(),
            "tok_embd.weight".into(),
            "model.embed_tokens.weight".into(),
            "language_model.model.embed_tokens.weight".into(),
            "model.language_model.embed_tokens.weight".into(),
        ],
    )?;
    let embed_bf16_host = embed_mat.to_bf16();
    let embed_bf16 = upload_slice(ctx, stream, &embed_bf16_host)?;

    let final_norm_vec = load_f32_candidates(
        source,
        &[
            "output_norm.weight".into(),
            "model.norm.weight".into(),
            "language_model.model.norm.weight".into(),
            "model.language_model.norm.weight".into(),
        ],
    )?;
    let final_norm = upload_slice(ctx, stream, &final_norm_vec)?;

    let num_layers = cfg.layer_kinds.len();
    let mut lm_mode = match smart_policy {
        Some(policy) => resolve_smart_tensor_mode(policy, "lm_head.weight", None, num_layers, mode),
        None => nvfp4_lm_head_mode(mode, num_layers, cfg.vocab_size as usize),
    };
    if allow_native_gguf && lm_mode == DenseQuantMode::Bf16 && hidden.is_multiple_of(128) {
        lm_mode = DenseQuantMode::Fp8;
    }
    let lm_head = match try_load_matrix_candidates(
        source,
        &[
            "output.weight".into(),
            "lm_head.weight".into(),
            "language_model.lm_head.weight".into(),
        ],
    )? {
        Some((_, mat)) => {
            upload_quant_linear_inner(ctx, stream, kernels, &mut scratch, mat, lm_mode, false, false)?
        }
        None if cfg.tie_word_embeddings
            || (embed_mat.rows() == cfg.vocab_size as usize && embed_mat.cols() == hidden) =>
        {
            upload_quant_linear_inner(
                ctx,
                stream,
                kernels,
                &mut scratch,
                embed_mat,
                lm_mode,
                false,
                false,
            )?
        }
        None => {
            return Err(RuntimeError::MissingTensor(
                "output.weight | lm_head.weight".into(),
            ));
        }
    };
    let lm_head_nvfp4_scale2 = match &lm_head {
        QuantLinear::Nvfp4 { scale2, .. } => {
            let mut s = [0.0f32; 1];
            scale2.dtoh_async(&mut s, stream)?;
            stream.sync()?;
            Some(s[0])
        }
        _ => None,
    };
    scratch.shrink(ctx, (hidden * inter.max(hidden)).max(65536))?;

    let mut total_vram_bytes = embed_bf16.bytes + final_norm.bytes + lm_head.byte_len();
    let mut layers = Vec::with_capacity(cfg.num_layers as usize);
    let mut layer_kv_slots: Vec<usize> = Vec::with_capacity(num_layers);

    for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
        if matches!(kind, LayerKind::GatedDeltaNet { .. }) {
            return Err(RuntimeError::InvalidPlan(
                "Unified PTX backend supports Attention + MoE models; GDN hybrids use Qwen4 or CPU backend".into(),
            ));
        }
        let (layer_mode, down_mode) = nvfp4_layer_modes(mode, num_layers, l);
        let select_mode = |tensor_name: &str, fallback: DenseQuantMode| -> DenseQuantMode {
            match smart_policy {
                Some(policy) => {
                    resolve_smart_tensor_mode(policy, tensor_name, Some(l), num_layers, mode)
                }
                None => fallback,
            }
        };
        let spec = cfg.layer_attn_spec(l);
        let q_dim = (spec.num_heads * spec.head_dim) as usize;
        let kv_dim = (spec.num_kv_heads * spec.head_dim) as usize;
        let inv_freq = cfg.compute_rope_inv_freq(l);
        let inv_freq_dev = upload_slice(ctx, stream, &inv_freq)?;

        let shared_kv_source_layer = resolve_kv_donor_layer(cfg, l);
        let kv_layer_idx = shared_kv_source_layer
            .and_then(|d| layer_kv_slots.get(d).copied())
            .unwrap_or(l);
        layer_kv_slots.push(kv_layer_idx);

        let attn_norm_vec = load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_norm.weight"], &["input_layernorm.weight"]),
        )?;
        let attn_norm = upload_slice(ctx, stream, &attn_norm_vec)?;

        let (q_proj, k_proj, v_proj, o_proj, mla_weights) = if let Some(mla) = &cfg.mla {
            let mla_inv_freq = upload_slice(ctx, stream, &inv_freq)?;
            let (q_proj_opt, q_a_proj, q_a_norm, q_b_proj) = if mla.q_lora_rank.is_some() {
                let (_, qa_mat) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["attn_q_a.weight"], &["self_attn.q_a_proj.weight"]),
                )?;
                let qa_norm_v = load_f32_candidates(
                    source,
                    &layer_candidates(
                        l,
                        &["attn_q_a_norm.weight"],
                        &["self_attn.q_a_layernorm.weight"],
                    ),
                )?;
                let (_, qb_mat) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["attn_q_b.weight"], &["self_attn.q_b_proj.weight"]),
                )?;
                let qa_mode = select_mode("attn_q_a.weight", layer_mode);
                let qb_mode = select_mode("attn_q_b.weight", layer_mode);
                (
                    None,
                    Some(upload_quant_linear_with_native(
                        ctx,
                        stream,
                        kernels,
                        &mut scratch,
                        qa_mat,
                        qa_mode,
                        allow_native_gguf,
                    )?),
                    Some(upload_slice(ctx, stream, &qa_norm_v)?),
                    Some(upload_quant_linear_with_native(
                        ctx,
                        stream,
                        kernels,
                        &mut scratch,
                        qb_mat,
                        qb_mode,
                        allow_native_gguf,
                    )?),
                )
            } else {
                let (_, q_mat) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["attn_q.weight"], &["self_attn.q_proj.weight"]),
                )?;
                let q_mode = select_mode("attn_q.weight", layer_mode);
                (
                    Some(upload_quant_linear_with_native(
                        ctx,
                        stream,
                        kernels,
                        &mut scratch,
                        q_mat,
                        q_mode,
                        allow_native_gguf,
                    )?),
                    None,
                    None,
                    None,
                )
            };

            let (_, kv_a_mat) = load_matrix_candidates(
                source,
                &layer_candidates(
                    l,
                    &["attn_kv_a_mqa.weight", "attn_kv_a_proj_with_mqa.weight"],
                    &["self_attn.kv_a_proj_with_mqa.weight"],
                ),
            )?;
            let kv_a_mode = select_mode("attn_kv_a_mqa.weight", layer_mode);
            let kv_a_proj = upload_quant_linear_with_native(
                ctx,
                stream,
                kernels,
                &mut scratch,
                kv_a_mat,
                kv_a_mode,
                allow_native_gguf,
            )?;

            let kv_a_norm_v = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["attn_kv_a_norm.weight"],
                    &["self_attn.kv_a_layernorm.weight"],
                ),
            )?;
            let kv_a_norm = upload_slice(ctx, stream, &kv_a_norm_v)?;

            let (w_uk_raw_bf16, w_uv_bf16) = if let (Some((_, kb_mat)), Some((_, vb_mat))) = (
                try_load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["attn_k_b.weight"], &["self_attn.k_b_proj.weight"]),
                )?,
                try_load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["attn_v_b.weight"], &["self_attn.v_b_proj.weight"]),
                )?,
            ) {
                (kb_mat.to_bf16(), vb_mat.to_bf16())
            } else {
                let (_, kv_b_mat) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["attn_kv_b.weight"], &["self_attn.kv_b_proj.weight"]),
                )?;
                split_hf_mla_kv_b_proj_bf16(
                    &kv_b_mat,
                    spec.num_heads as usize,
                    mla.qk_nope_head_dim as usize,
                    mla.v_head_dim as usize,
                    mla.kv_lora_rank as usize,
                )?
            };
            let w_uk_bf16 = transpose_mla_uk_bf16(
                &w_uk_raw_bf16,
                spec.num_heads as usize,
                mla.kv_lora_rank as usize,
                mla.qk_nope_head_dim as usize,
            )?;
            let w_uk = upload_slice(ctx, stream, &w_uk_bf16)?;
            let w_uv = upload_slice(ctx, stream, &w_uv_bf16)?;

            let (_, o_mat) = load_matrix_candidates(
                source,
                &layer_candidates(l, &["attn_output.weight"], &["self_attn.o_proj.weight"]),
            )?;
            let o_mode = select_mode("attn_output.weight", layer_mode);
            let mla_o_proj = upload_quant_linear_with_native(
                ctx,
                stream,
                kernels,
                &mut scratch,
                o_mat,
                o_mode,
                allow_native_gguf,
            )?;

            let mla_box = Box::new(UnifiedMlaWeights {
                inv_freq_dev: mla_inv_freq,
                q_proj: q_proj_opt,
                q_a_proj,
                q_a_norm,
                q_b_proj,
                kv_a_proj,
                kv_a_norm,
                w_uk,
                w_uv,
                o_proj: mla_o_proj,
            });
            (
                empty_bf16_linear(ctx, stream)?,
                empty_bf16_linear(ctx, stream)?,
                None,
                empty_bf16_linear(ctx, stream)?,
                Some(mla_box),
            )
        } else {
            let (q_mat, k_mat_opt, v_mat) = if let Some((_, qm)) = try_load_matrix_candidates(
                source,
                &layer_candidates(l, &["attn_q.weight"], &["self_attn.q_proj.weight"]),
            )? {
                let km = if shared_kv_source_layer.is_some() {
                    try_load_matrix_candidates(
                        source,
                        &layer_candidates(l, &["attn_k.weight"], &["self_attn.k_proj.weight"]),
                    )?
                    .map(|(_, m)| m)
                } else {
                    Some(
                        load_matrix_candidates(
                            source,
                            &layer_candidates(l, &["attn_k.weight"], &["self_attn.k_proj.weight"]),
                        )?
                        .1,
                    )
                };
                let vm = if spec.k_eq_v || shared_kv_source_layer.is_some() {
                    try_load_matrix_candidates(
                        source,
                        &layer_candidates(l, &["attn_v.weight"], &["self_attn.v_proj.weight"]),
                    )?
                    .filter(|_| !spec.k_eq_v)
                    .map(|(_, m)| m)
                } else {
                    Some(
                        load_matrix_candidates(
                            source,
                            &layer_candidates(l, &["attn_v.weight"], &["self_attn.v_proj.weight"]),
                        )?
                        .1,
                    )
                };
                (qm, km, vm)
            } else {
                let (_, fused) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["attn_qkv.weight"], &["self_attn.qkv_proj.weight"]),
                )?;
                let qm = fused.slice_rows(0, q_dim)?;
                let km = fused.slice_rows(q_dim, kv_dim)?;
                let vm = if spec.k_eq_v && fused.rows() < q_dim + 2 * kv_dim {
                    None
                } else {
                    Some(fused.slice_rows(q_dim + kv_dim, kv_dim)?)
                };
                (qm, Some(km), vm)
            };
            let (_, o_mat) = load_matrix_candidates(
                source,
                &layer_candidates(l, &["attn_output.weight"], &["self_attn.o_proj.weight"]),
            )?;

            let q_mode = select_mode("attn_q.weight", layer_mode);
            let k_mode = select_mode("attn_k.weight", layer_mode);
            let v_mode = select_mode("attn_v.weight", layer_mode);
            let o_mode = select_mode("attn_output.weight", layer_mode);

            let q_proj = upload_quant_linear_with_native(
                ctx,
                stream,
                kernels,
                &mut scratch,
                q_mat,
                q_mode,
                allow_native_gguf,
            )?;
            let k_proj = match k_mat_opt {
                Some(km) => upload_quant_linear_with_native(
                    ctx,
                    stream,
                    kernels,
                    &mut scratch,
                    km,
                    k_mode,
                    allow_native_gguf,
                )?,
                None => empty_bf16_linear(ctx, stream)?,
            };
            let v_proj = match v_mat {
                Some(vm) => Some(upload_quant_linear_with_native(
                    ctx,
                    stream,
                    kernels,
                    &mut scratch,
                    vm,
                    v_mode,
                    allow_native_gguf,
                )?),
                None => None,
            };
            let o_proj = upload_quant_linear_with_native(
                ctx,
                stream,
                kernels,
                &mut scratch,
                o_mat,
                o_mode,
                allow_native_gguf,
            )?;
            (q_proj, k_proj, v_proj, o_proj, None)
        };

        let q_bias = match try_load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_q.bias"], &["self_attn.q_proj.bias"]),
        )? {
            Some(v) => Some(upload_slice(ctx, stream, &v)?),
            None => None,
        };
        let k_bias = match try_load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_k.bias"], &["self_attn.k_proj.bias"]),
        )? {
            Some(v) => Some(upload_slice(ctx, stream, &v)?),
            None => None,
        };
        let v_bias = match try_load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_v.bias"], &["self_attn.v_proj.bias"]),
        )? {
            Some(v) => Some(upload_slice(ctx, stream, &v)?),
            None => None,
        };
        let q_norm = match try_load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_q_norm.weight"], &["self_attn.q_norm.weight"]),
        )? {
            Some(v) => Some(upload_slice(ctx, stream, &v)?),
            None => None,
        };
        let k_norm = match try_load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_k_norm.weight"], &["self_attn.k_norm.weight"]),
        )? {
            Some(v) => Some(upload_slice(ctx, stream, &v)?),
            None => None,
        };

        let (post_attn_vec, ffn_norm_vec, post_ffn_vec) = if cfg.has_post_attn_norm {
            let pa = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["post_attention_norm.weight", "attn_post_norm.weight"],
                    &["post_attention_layernorm.weight"],
                ),
            )?;
            let pn = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["ffn_norm.weight", "pre_ffn_norm.weight"],
                    &["pre_feedforward_layernorm.weight"],
                ),
            )?;
            let pf = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["post_ffw_norm.weight", "post_ffn_norm.weight"],
                    &["post_feedforward_layernorm.weight"],
                ),
            )?;
            (Some(pa), pn, Some(pf))
        } else {
            let fn_v = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["ffn_norm.weight", "post_attention_norm.weight"],
                    &["post_attention_layernorm.weight"],
                ),
            )?;
            (None, fn_v, None)
        };
        let post_attn_norm = match post_attn_vec {
            Some(v) => Some(upload_slice(ctx, stream, &v)?),
            None => None,
        };
        let ffn_norm = upload_slice(ctx, stream, &ffn_norm_vec)?;
        let post_ffn_norm = match post_ffn_vec {
            Some(v) => Some(upload_slice(ctx, stream, &v)?),
            None => None,
        };

        let layer_scalar = try_load_f32_candidates(
            source,
            &layer_candidates(
                l,
                &["layer_output_scale.weight"],
                &["layer_scalar", "layer_scalar.weight"],
            ),
        )?
        .and_then(|v| v.first().copied())
        .unwrap_or(1.0);

        let ffn = if let Some(moe) = &cfg.moe
            && l >= cfg.leading_dense_layers as usize
        {
            let (_, router_mat) = load_matrix_candidates(
                source,
                &layer_candidates(
                    l,
                    &["ffn_gate_inp.weight"],
                    &[
                        "mlp.gate.weight",
                        "block_sparse_moe.gate.weight",
                        "router.proj.weight",
                        "mlp.router.proj.weight",
                    ],
                ),
            )?;
            let router_w = upload_quant_linear(
                ctx,
                stream,
                kernels,
                &mut scratch,
                router_mat,
                DenseQuantMode::Bf16,
            )?;

            let ne = moe.num_experts as usize;
            let e_inter = moe.moe_intermediate_size as usize;
            let exp_mode = select_mode("ffn_gate_exps.weight", mode);
            let raw_q4k_exp_mode = if allow_native_gguf {
                DenseQuantMode::Nvfp4
            } else {
                exp_mode
            };
            let experts = if let Some(exl3_fast) = try_upload_experts_raw_exl3(
                ctx, stream, source, l, ne, hidden, e_inter,
            )? {
                exl3_fast
            } else if let Some(fast) = try_upload_experts_raw_q4k(
                ctx,
                stream,
                kernels,
                &mut scratch,
                source,
                l,
                ne,
                hidden,
                e_inter,
                raw_q4k_exp_mode,
            )? {
                fast
            } else {
                let triples = load_expert_triples(source, l, ne, hidden, e_inter)?;
                upload_experts(
                    ctx,
                    stream,
                    kernels,
                    &mut scratch,
                    triples,
                    hidden,
                    e_inter,
                    exp_mode,
                )?
            };

            let shared_mats = if let Some((_, sg)) = try_load_matrix_candidates(
                source,
                &layer_candidates(
                    l,
                    &["ffn_gate_shexp.weight"],
                    &["mlp.shared_expert.gate_proj.weight"],
                ),
            )? {
                let (_, su) = load_matrix_candidates(
                    source,
                    &layer_candidates(
                        l,
                        &["ffn_up_shexp.weight"],
                        &["mlp.shared_expert.up_proj.weight"],
                    ),
                )?;
                let (_, sd) = load_matrix_candidates(
                    source,
                    &layer_candidates(
                        l,
                        &["ffn_down_shexp.weight"],
                        &["mlp.shared_expert.down_proj.weight"],
                    ),
                )?;
                Some(("ffn_gate_shexp.weight", "ffn_down_shexp.weight", sg, su, sd))
            } else if let Some((_, sg)) = try_load_matrix_candidates(
                source,
                &layer_candidates(l, &["ffn_gate.weight"], &["mlp.gate_proj.weight"]),
            )? {
                let (_, su) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["ffn_up.weight"], &["mlp.up_proj.weight"]),
                )?;
                let (_, sd) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["ffn_down.weight"], &["mlp.down_proj.weight"]),
                )?;
                Some(("ffn_gate.weight", "ffn_down.weight", sg, su, sd))
            } else {
                None
            };
            let (shared_gate_up, shared_down, shared_inter) = match shared_mats {
                Some((sg_name, sd_name, sg, su, sd)) => {
                    let s_inter = sg.rows() as u32;
                    let sg_mode = select_mode(sg_name, layer_mode);
                    let mut sd_mode = select_mode(sd_name, down_mode);
                    if smart_policy.is_some()
                        && l < 8
                        && sd_mode != DenseQuantMode::Bf16
                        && matrix_has_super_weight_spike(&sd, 24.0)
                    {
                        sd_mode = DenseQuantMode::Bf16;
                    }
                    let sgu = upload_gated_pair_with_native(
                        ctx,
                        stream,
                        kernels,
                        &mut scratch,
                        sg,
                        su,
                        sg_mode,
                        allow_native_gguf,
                    )?;
                    let sdn = upload_quant_linear_with_native(
                        ctx,
                        stream,
                        kernels,
                        &mut scratch,
                        sd,
                        sd_mode,
                        allow_native_gguf,
                    )?;
                    (Some(sgu), Some(sdn), s_inter)
                }
                None => (None, None, 0),
            };
            let shared_gate_w = match try_load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["ffn_gate_inp_shexp.weight"],
                    &["mlp.shared_expert_gate.weight"],
                ),
            )? {
                Some(v) => Some(upload_slice(ctx, stream, &f32_slice_to_bf16_bits(&v))?),
                None => None,
            };

            UnifiedFfnWeights::Moe(Box::new(UnifiedMoeWeights {
                router_w,
                experts,
                shared_gate_up,
                shared_down,
                shared_gate_w,
                num_experts: moe.num_experts,
                top_k: moe.num_experts_per_tok,
                expert_inter: moe.moe_intermediate_size,
                shared_inter,
                norm_topk_prob: moe.norm_topk_prob,
            }))
        } else {
            let (_, gate) = load_matrix_candidates(
                source,
                &layer_candidates(l, &["ffn_gate.weight"], &["mlp.gate_proj.weight"]),
            )?;
            let (_, up) = load_matrix_candidates(
                source,
                &layer_candidates(l, &["ffn_up.weight"], &["mlp.up_proj.weight"]),
            )?;
            let (_, down) = load_matrix_candidates(
                source,
                &layer_candidates(l, &["ffn_down.weight"], &["mlp.down_proj.weight"]),
            )?;
            let dense_inter = gate.rows() as u32;
            let gu_mode = select_mode("ffn_gate.weight", layer_mode);
            let mut d_mode = select_mode("ffn_down.weight", down_mode);
            if smart_policy.is_some()
                && l < 8
                && d_mode != DenseQuantMode::Bf16
                && matrix_has_super_weight_spike(&down, 24.0)
            {
                d_mode = DenseQuantMode::Bf16;
            }
            let gate_up = upload_gated_pair_with_native(
                ctx,
                stream,
                kernels,
                &mut scratch,
                gate,
                up,
                gu_mode,
                allow_native_gguf,
            )?;
            let down_q = upload_quant_linear_with_native(
                ctx,
                stream,
                kernels,
                &mut scratch,
                down,
                d_mode,
                allow_native_gguf,
            )?;
            UnifiedFfnWeights::Dense {
                gate_up,
                down: down_q,
                inter: dense_inter,
            }
        };

        let lw = UnifiedLayerWeights {
            kv_layer_idx,
            shared_kv_source_layer,
            attn_spec: spec,
            inv_freq_dev,
            attn_norm,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_bias,
            k_bias,
            v_bias,
            q_norm,
            k_norm,
            mla: mla_weights,
            post_attn_norm,
            ffn_norm,
            ffn,
            post_ffn_norm,
            layer_scalar,
        };
        total_vram_bytes += lw.byte_len();
        layers.push(lw);
    }

    stream.sync()?;
    Ok(UnifiedWeights {
        quant_mode: mode,
        embed_bf16,
        layers,
        final_norm,
        lm_head,
        lm_head_nvfp4_scale2,
        total_vram_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        DecodedMatrix, DenseQuantMode, build_smart_quant_policy, matrix_has_super_weight_spike,
        nvfp4_layer_modes, nvfp4_lm_head_mode, resolve_kv_donor_layer,
        resolve_smart_tensor_mode, split_hf_mla_kv_b_proj_bf16, unpack_exl3_sign_to_f16_bytes,
    };
    use crate::engine::RuntimeError;
    use danlu_ir::model::{DType, LayerKind, ModelConfig};
    use danlu_quant::blocks::KVALUES_IQ4NL;
    use half::{bf16, f16};

    #[test]
    fn nvfp4_mixed_precision_policy_protects_real_models_only() {
        assert_eq!(
            nvfp4_lm_head_mode(DenseQuantMode::Nvfp4, 2, 2048),
            DenseQuantMode::Nvfp4NoHad
        );
        assert_eq!(nvfp4_layer_modes(DenseQuantMode::Nvfp4, 2, 0), (DenseQuantMode::Nvfp4, DenseQuantMode::Nvfp4));
        assert_eq!(nvfp4_layer_modes(DenseQuantMode::Nvfp4, 2, 1), (DenseQuantMode::Nvfp4, DenseQuantMode::Nvfp4));

        assert_eq!(
            nvfp4_lm_head_mode(DenseQuantMode::Nvfp4, 28, 151936),
            DenseQuantMode::Fp8
        );
        assert_eq!(
            nvfp4_lm_head_mode(DenseQuantMode::Nvfp4NoHad, 28, 151936),
            DenseQuantMode::Fp8
        );
        assert_eq!(nvfp4_layer_modes(DenseQuantMode::Nvfp4, 28, 0), (DenseQuantMode::Fp8, DenseQuantMode::Fp8));
        assert_eq!(nvfp4_layer_modes(DenseQuantMode::Nvfp4, 28, 1), (DenseQuantMode::Nvfp4, DenseQuantMode::Fp8));
        assert_eq!(nvfp4_layer_modes(DenseQuantMode::Nvfp4, 28, 2), (DenseQuantMode::Nvfp4, DenseQuantMode::Fp8));
        assert_eq!(nvfp4_layer_modes(DenseQuantMode::Nvfp4, 28, 3), (DenseQuantMode::Nvfp4, DenseQuantMode::Nvfp4));
        assert_eq!(nvfp4_layer_modes(DenseQuantMode::Nvfp4, 28, 27), (DenseQuantMode::Fp8, DenseQuantMode::Fp8));

        for mode in [DenseQuantMode::Bf16, DenseQuantMode::Fp8] {
            assert_eq!(nvfp4_lm_head_mode(mode, 28, 151936), mode);
            for l in 0..28 {
                assert_eq!(nvfp4_layer_modes(mode, 28, l), (mode, mode));
            }
        }
    }

    #[test]
    fn unpack_exl3_sign_bitfield_supports_packed_i16_and_fails_closed() {
        // 0xA55A = 1010_0101_0101_1010 in binary -> bit 0=0 (+1), bit 1=1 (-1), etc.
        let raw = 0xA55Au16.to_le_bytes();
        let unpacked = unpack_exl3_sign_to_f16_bytes("test.suh", &raw, 16, Some(DType::I16)).unwrap();
        assert_eq!(unpacked.len(), 32);
        for bit in 0..16 {
            let bits = u16::from_le_bytes([unpacked[bit * 2], unpacked[bit * 2 + 1]]);
            let expect = if (0xA55Au16 >> bit) & 1 != 0 { 0xBC00 } else { 0x3C00 };
            assert_eq!(bits, expect, "bit {bit} mismatch");
        }
        // Fail closed on wrong byte length or unsupported dtype.
        assert!(matches!(
            unpack_exl3_sign_to_f16_bytes("bad.suh", &raw, 32, Some(DType::I16)).unwrap_err(),
            RuntimeError::InvalidArgument(_)
        ));
        assert!(matches!(
            unpack_exl3_sign_to_f16_bytes("bad.suh", &raw, 16, Some(DType::U8)).unwrap_err(),
            RuntimeError::InvalidArgument(_)
        ));
    }

    #[test]
    fn iq4_nl_decode_slice_and_head_split_roundtrip() {
        let mut block = [0u8; 18];
        block[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        for j in 0..16 {
            block[2 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
        let mut raw = Vec::with_capacity(4 * 18);
        for row in 0..4u8 {
            let mut b = block;
            b[0..2].copy_from_slice(&f16::from_f32((row + 1) as f32 * 0.5).to_le_bytes());
            raw.extend_from_slice(&b);
        }
        let mat = DecodedMatrix::RawIq4Nl {
            rows: 4,
            cols: 32,
            bytes: raw,
        };
        let f32_vals = mat.to_f32();
        assert!((f32_vals[0] - 0.5 * (KVALUES_IQ4NL[0] as f32)).abs() < 1e-3);
        assert!((f32_vals[16] - 0.5 * (KVALUES_IQ4NL[15] as f32)).abs() < 1e-3);

        let sliced = mat.slice_rows(1, 2).unwrap();
        assert_eq!(sliced.rows(), 2);
        let (left, right) = mat.split_interleaved_head_halves(2, 1).unwrap();
        assert_eq!(left.rows(), 2);
        assert_eq!(right.rows(), 2);
        let lf = left.to_f32();
        let rf = right.to_f32();
        assert!((lf[0] - 0.5 * (KVALUES_IQ4NL[0] as f32)).abs() < 1e-3);
        assert!((rf[0] - 1.0 * (KVALUES_IQ4NL[0] as f32)).abs() < 1e-3);
        assert!((lf[32] - 1.5 * (KVALUES_IQ4NL[0] as f32)).abs() < 1e-3);
        assert!((rf[32] - 2.0 * (KVALUES_IQ4NL[0] as f32)).abs() < 1e-3);
    }

    #[test]
    fn smart_quant_policy_and_super_weight_spike_promotion() {
        let mut calm = vec![bf16::from_f32(0.05).to_bits(); 4096];
        let calm_mat = DecodedMatrix::Bf16 {
            rows: 64,
            cols: 64,
            bf16: calm.clone(),
        };
        assert!(!matrix_has_super_weight_spike(&calm_mat, 24.0));

        calm[17] = bf16::from_f32(96.0).to_bits();
        let spiked_mat = DecodedMatrix::Bf16 {
            rows: 64,
            cols: 64,
            bf16: calm,
        };
        assert!(matrix_has_super_weight_spike(&spiked_mat, 24.0));

        let policy = build_smart_quant_policy(false, &[4]);
        assert_eq!(
            resolve_smart_tensor_mode(&policy, "blk.10.ffn_gate_inp.weight", Some(10), 24, DenseQuantMode::Nvfp4),
            DenseQuantMode::Bf16
        );
        assert_eq!(
            resolve_smart_tensor_mode(&policy, "blk.4.ffn_down.weight", Some(4), 24, DenseQuantMode::Nvfp4),
            DenseQuantMode::Fp8
        );
        assert_eq!(
            resolve_smart_tensor_mode(&policy, "blk.0.attn_v.weight", Some(0), 24, DenseQuantMode::Nvfp4),
            DenseQuantMode::Fp8
        );
        assert_eq!(
            resolve_smart_tensor_mode(&policy, "blk.10.ffn_gate_exps.weight", Some(10), 24, DenseQuantMode::Nvfp4),
            DenseQuantMode::Nvfp4
        );
    }

    #[test]
    fn mla_kv_b_proj_split_and_gemma4_shared_kv_donor_mapping() {
        let vals = vec![
            1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0,
            7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ];
        let bf16_vals: Vec<u16> = vals.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let mat = DecodedMatrix::Bf16 {
            rows: 6,
            cols: 2,
            bf16: bf16_vals,
        };
        let (uk, uv) = split_hf_mla_kv_b_proj_bf16(&mat, 2, 2, 1, 2).unwrap();
        let uk_f: Vec<f32> = uk.iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
        let uv_f: Vec<f32> = uv.iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
        assert_eq!(uk_f, vec![1.0, 3.0, 2.0, 4.0, 7.0, 9.0, 8.0, 10.0]);
        assert_eq!(uv_f, vec![5.0, 6.0, 11.0, 12.0]);

        let mut cfg = ModelConfig::qwen4_35b_a3b();
        cfg.num_layers = 6;
        cfg.shared_kv_layers = 2;
        cfg.layer_kinds = vec![
            LayerKind::SlidingWindowAttention { window: 512 },
            LayerKind::SlidingWindowAttention { window: 512 },
            LayerKind::FullAttention,
            LayerKind::SlidingWindowAttention { window: 512 },
            LayerKind::SlidingWindowAttention { window: 512 },
            LayerKind::FullAttention,
        ];
        assert_eq!(resolve_kv_donor_layer(&cfg, 3), None);
        assert_eq!(resolve_kv_donor_layer(&cfg, 4), Some(3));
        assert_eq!(resolve_kv_donor_layer(&cfg, 5), Some(2));
    }

    #[test]
    fn mlx_affine_2_3_4_6_8bit_and_switch_mlp_moe_oracle_parity() {
        use super::{QuantError, TensorMeta, TensorSource, decode_tensor_matrix};
        use std::collections::HashMap;
        struct MemSource {
            cfg: ModelConfig,
            metas: HashMap<String, TensorMeta>,
            blobs: HashMap<String, Vec<u8>>,
        }
        impl TensorSource for MemSource {
            fn model_config(&self) -> Option<&ModelConfig> {
                Some(&self.cfg)
            }
            fn tensor_names(&self) -> Vec<&str> {
                self.metas.keys().map(String::as_str).collect()
            }
            fn tensor_meta(&self, name: &str) -> Option<&TensorMeta> {
                self.metas.get(name)
            }
            fn tensor_bytes(&self, name: &str) -> Result<&[u8], QuantError> {
                self.blobs
                    .get(name)
                    .map(Vec::as_slice)
                    .ok_or_else(|| QuantError::MissingTensor(name.to_string()))
            }
        }

        fn pack_mlx_row(vals: &[u32], bits: usize) -> Vec<u8> {
            let total_bits = vals.len() * bits;
            assert_eq!(total_bits % 32, 0);
            let mut bytes = vec![0u8; total_bits / 8];
            for (col, &q) in vals.iter().enumerate() {
                let bit_pos = col * bits;
                let byte_idx = bit_pos >> 3;
                let bit_off = bit_pos & 7;
                let shifted = (q as u16) << bit_off;
                bytes[byte_idx] |= (shifted & 0xFF) as u8;
                if byte_idx + 1 < bytes.len() {
                    bytes[byte_idx + 1] |= (shifted >> 8) as u8;
                }
            }
            bytes
        }

        for &(bits, gs) in &[(2usize, 64usize), (3, 64), (4, 64), (6, 64), (8, 64), (4, 128)] {
            let rows = 4usize;
            let cols = gs * 2;
            let num_groups = cols / gs;
            let packed_cols = (cols * bits) / 32;
            let mask = (1u32 << bits) - 1;

            let mut w_bytes = Vec::new();
            let mut s_bytes = Vec::new();
            let mut b_bytes = Vec::new();
            let mut expected = Vec::with_capacity(rows * cols);

            for r in 0..rows {
                let mut q_row = Vec::with_capacity(cols);
                for g in 0..num_groups {
                    let scale = bf16::from_f32(0.125 * (1 + r + g) as f32);
                    let bias = bf16::from_f32(-0.5 * (r as f32) + 0.25 * (g as f32));
                    s_bytes.extend_from_slice(&scale.to_le_bytes());
                    b_bytes.extend_from_slice(&bias.to_le_bytes());
                    for k in 0..gs {
                        let q = ((r * 17 + g * 31 + k * 7) as u32) & mask;
                        q_row.push(q);
                        let v = bf16::from_f32((q as f32) * scale.to_f32() + bias.to_f32()).to_f32();
                        expected.push(v);
                    }
                }
                w_bytes.extend_from_slice(&pack_mlx_row(&q_row, bits));
            }

            let cfg = ModelConfig {
                mlx_quant_bits: Some(bits as u32),
                mlx_quant_group_size: Some(gs as u32),
                ..Default::default()
            };
            let mut metas = HashMap::new();
            let mut blobs = HashMap::new();
            let mut insert = |n: &str, dtype: DType, shape: Vec<u64>, data: Vec<u8>| {
                metas.insert(
                    n.to_string(),
                    TensorMeta {
                        name: n.to_string(),
                        shape,
                        format: danlu_ir::quant::WeightFormat::Bf16,
                        dtype: Some(dtype),
                        ggml_type: None,
                        range: danlu_quant::FileByteRange {
                            file_index: 0,
                            offset: 0,
                            len: data.len() as u64,
                        },
                    },
                );
                blobs.insert(n.to_string(), data);
            };
            insert(
                "model.layers.0.mlp.switch_mlp.gate_proj.weight",
                DType::U32,
                vec![2, 2, packed_cols as u64],
                w_bytes,
            );
            insert(
                "model.layers.0.mlp.switch_mlp.gate_proj.scales",
                DType::Bf16,
                vec![2, 2, num_groups as u64],
                s_bytes,
            );
            insert(
                "model.layers.0.mlp.switch_mlp.gate_proj.biases",
                DType::Bf16,
                vec![2, 2, num_groups as u64],
                b_bytes,
            );

            let src = MemSource { cfg, metas, blobs };
            let (umeta, decoded) =
                decode_tensor_matrix(&src, "model.layers.0.mlp.switch_mlp.gate_proj.weight")
                    .expect("mlx decode must succeed");
            assert_eq!(umeta.shape, vec![2, 2, cols as u64]);
            assert_eq!(decoded.rows(), rows);
            assert_eq!(decoded.cols(), cols);
            assert_eq!(decoded.to_f32(), expected);
        }

        // Mixed-bit lm_head (config bits=4, group_size=32, tensor bits=8, group_size=32)
        // plus parallel path (>= 65_536 elements).
        let rows = 512usize;
        let cols = 128usize;
        let gs = 32usize;
        let num_groups = cols / gs;
        let packed_cols = (cols * 8) / 32;
        let mut expected = Vec::with_capacity(rows * cols);
        let mut w_bytes = Vec::with_capacity(rows * packed_cols * 4);
        let mut s_bytes = Vec::with_capacity(rows * num_groups * 2);
        let mut b_bytes = Vec::with_capacity(rows * num_groups * 2);
        for r in 0..rows {
            let mut q_row = Vec::with_capacity(cols);
            for g in 0..num_groups {
                let scale = bf16::from_f32(0.015 * ((r % 7 + g + 1) as f32));
                let bias = bf16::from_f32(-0.25 + 0.05 * (g as f32));
                s_bytes.extend_from_slice(&scale.to_le_bytes());
                b_bytes.extend_from_slice(&bias.to_le_bytes());
                for k in 0..gs {
                    let q = ((r * 13 + g * 29 + k * 5) & 0xff) as u32;
                    q_row.push(q);
                    expected.push(bf16::from_f32((q as f32) * scale.to_f32() + bias.to_f32()).to_f32());
                }
            }
            w_bytes.extend_from_slice(&pack_mlx_row(&q_row, 8));
        }
        let cfg = ModelConfig {
            mlx_quant_bits: Some(4),
            mlx_quant_group_size: Some(32),
            ..Default::default()
        };
        let mut metas = HashMap::new();
        let mut blobs = HashMap::new();
        let mut add = |n: &str, dtype: DType, shape: Vec<u64>, data: Vec<u8>| {
            metas.insert(
                n.to_string(),
                TensorMeta {
                    name: n.to_string(),
                    shape,
                    format: danlu_ir::quant::WeightFormat::Bf16,
                    dtype: Some(dtype),
                    ggml_type: None,
                    range: danlu_quant::FileByteRange {
                        file_index: 0,
                        offset: 0,
                        len: data.len() as u64,
                    },
                },
            );
            blobs.insert(n.to_string(), data);
        };
        add("lm_head.weight", DType::U32, vec![rows as u64, packed_cols as u64], w_bytes);
        add("lm_head.scales", DType::Bf16, vec![rows as u64, num_groups as u64], s_bytes);
        add("lm_head.biases", DType::Bf16, vec![rows as u64, num_groups as u64], b_bytes);
        let src = MemSource { cfg, metas, blobs };
        let (umeta, decoded) = decode_tensor_matrix(&src, "lm_head.weight").unwrap();
        assert_eq!(umeta.shape, vec![rows as u64, cols as u64]);
        assert_eq!(decoded.to_f32(), expected);
    }
}

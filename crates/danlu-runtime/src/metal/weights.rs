use crate::backend::layer_candidates;
use crate::engine::RuntimeError;
use crate::hybrid_state::GdnLayerShape;
use crate::metal::MetalKernels;
use crate::qwen4::DenseQuantMode;
use crate::unified::weights::{
    DecodedMatrix, effective_quant_mode, infer_mlx_rows_last_col, infer_rows_cols,
    load_expert_triples, load_f32_candidates, load_matrix_candidates,
    matrix_has_super_weight_spike, nvfp4_layer_modes, nvfp4_lm_head_mode, resolve_kv_donor_layer,
    resolve_mlx_bits_and_group, resolve_smart_tensor_mode, split_hf_mla_kv_b_proj_bf16,
    tensor_bytes_to_bf16_vec, transpose_bf16_rows_cols, try_decode_exl3_matrix,
    try_load_f32_candidates, try_load_matrix_candidates,
};
use danlu_ir::model::{DType, LayerKind, ModelConfig, MoeConfig};
use danlu_ir::quant::SmartQuantPolicy;
use danlu_quant::blocks::UE4M3_LUT;
use danlu_quant::msl::MslExl3LinearParams;
use danlu_quant::{
    GgmlType, MappedTensorRef, MetalBuffer, MetalContext, MtlSize, TensorSource, encode_ue4m3,
};
use half::bf16;
use std::collections::HashMap;
use std::sync::Mutex;

const E2M1_POSITIVE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

pub enum MetalLinear {
    Bf16 {
        w: MetalBuffer,
        rows: u32,
        cols: u32,
    },
    Fp8 {
        w: MetalBuffer,
        scales: MetalBuffer,
        rows: u32,
        cols: u32,
    },
    Nvfp4 {
        packed: MetalBuffer,
        scales: MetalBuffer,
        scale2: MetalBuffer,
        scale2_host: f32,
        rows: u32,
        cols: u32,
        use_hadamard: u32,
    },
    Exl3 {
        trellis: MetalBuffer,
        suh: MetalBuffer,
        svh: MetalBuffer,
        rows: u32,
        cols: u32,
        k_bits: u32,
        cb_id: u32,
    },
    Q4K {
        w: MetalBuffer,
        rows: u32,
        cols: u32,
    },
    Iq4Nl {
        w: MetalBuffer,
        rows: u32,
        cols: u32,
    },
    Iq4Xs {
        w: MetalBuffer,
        rows: u32,
        cols: u32,
    },
    Q5K {
        w: MetalBuffer,
        rows: u32,
        cols: u32,
    },
    Q6K {
        w: MetalBuffer,
        rows: u32,
        cols: u32,
    },
    Q8_0 {
        w: MetalBuffer,
        rows: u32,
        cols: u32,
    },
    MlxAffine {
        w: MetalBuffer,
        scales: MetalBuffer,
        biases: MetalBuffer,
        rows: u32,
        cols: u32,
        bits: u32,
        group_size: u32,
    },
}

impl MetalLinear {
    pub fn rows(&self) -> u32 {
        match self {
            Self::Bf16 { rows, .. }
            | Self::Fp8 { rows, .. }
            | Self::Nvfp4 { rows, .. }
            | Self::Exl3 { rows, .. }
            | Self::Q4K { rows, .. }
            | Self::Iq4Nl { rows, .. }
            | Self::Iq4Xs { rows, .. }
            | Self::Q5K { rows, .. }
            | Self::Q6K { rows, .. }
            | Self::Q8_0 { rows, .. }
            | Self::MlxAffine { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> u32 {
        match self {
            Self::Bf16 { cols, .. }
            | Self::Fp8 { cols, .. }
            | Self::Nvfp4 { cols, .. }
            | Self::Exl3 { cols, .. }
            | Self::Q4K { cols, .. }
            | Self::Iq4Nl { cols, .. }
            | Self::Iq4Xs { cols, .. }
            | Self::Q5K { cols, .. }
            | Self::Q6K { cols, .. }
            | Self::Q8_0 { cols, .. }
            | Self::MlxAffine { cols, .. } => *cols,
        }
    }

    pub fn byte_len(&self) -> usize {
        match self {
            Self::Bf16 { w, .. }
            | Self::Q4K { w, .. }
            | Self::Iq4Nl { w, .. }
            | Self::Iq4Xs { w, .. }
            | Self::Q5K { w, .. }
            | Self::Q6K { w, .. }
            | Self::Q8_0 { w, .. } => w.bytes,
            Self::Fp8 { w, scales, .. } => w.bytes + scales.bytes,
            Self::Nvfp4 {
                packed,
                scales,
                scale2,
                ..
            } => packed.bytes + scales.bytes + scale2.bytes,
            Self::Exl3 {
                trellis, suh, svh, ..
            } => trellis.bytes + suh.bytes + svh.bytes,
            Self::MlxAffine {
                w, scales, biases, ..
            } => w.bytes + scales.bytes + biases.bytes,
        }
    }
}

pub enum MetalGatedPair {
    Bf16 {
        w: MetalBuffer,
        inter: u32,
        cols: u32,
    },
    Fp8 {
        w: MetalBuffer,
        scales: MetalBuffer,
        inter: u32,
        cols: u32,
    },
    Nvfp4 {
        packed: MetalBuffer,
        scales: MetalBuffer,
        scale2: MetalBuffer,
        inter: u32,
        cols: u32,
        use_hadamard: u32,
    },
    Exl3 {
        gate_trellis: MetalBuffer,
        gate_suh: MetalBuffer,
        gate_svh: MetalBuffer,
        up_trellis: MetalBuffer,
        up_suh: MetalBuffer,
        up_svh: MetalBuffer,
        inter: u32,
        cols: u32,
        gate_k_bits: u32,
        gate_cb_id: u32,
        up_k_bits: u32,
        up_cb_id: u32,
        interleaved_trellis: bool,
    },
    Q4K {
        w_gate: MetalBuffer,
        w_up: MetalBuffer,
        inter: u32,
        cols: u32,
    },
    Iq4Nl {
        w_gate: MetalBuffer,
        w_up: MetalBuffer,
        inter: u32,
        cols: u32,
    },
    Iq4Xs {
        w_gate: MetalBuffer,
        w_up: MetalBuffer,
        inter: u32,
        cols: u32,
    },
    Q5K {
        w_gate: MetalBuffer,
        w_up: MetalBuffer,
        inter: u32,
        cols: u32,
    },
    Q6K {
        w_gate: MetalBuffer,
        w_up: MetalBuffer,
        inter: u32,
        cols: u32,
    },
    Q8_0 {
        w_gate: MetalBuffer,
        w_up: MetalBuffer,
        inter: u32,
        cols: u32,
    },
    MlxAffine {
        w_gate: MetalBuffer,
        scales_gate: MetalBuffer,
        biases_gate: MetalBuffer,
        w_up: MetalBuffer,
        scales_up: MetalBuffer,
        biases_up: MetalBuffer,
        inter: u32,
        cols: u32,
        bits: u32,
        group_size: u32,
    },
}

impl MetalGatedPair {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Bf16 { w, .. } => w.bytes,
            Self::Q4K { w_gate, w_up, .. }
            | Self::Iq4Nl { w_gate, w_up, .. }
            | Self::Iq4Xs { w_gate, w_up, .. }
            | Self::Q5K { w_gate, w_up, .. }
            | Self::Q6K { w_gate, w_up, .. }
            | Self::Q8_0 { w_gate, w_up, .. } => w_gate.bytes + w_up.bytes,
            Self::Fp8 { w, scales, .. } => w.bytes + scales.bytes,
            Self::Nvfp4 {
                packed,
                scales,
                scale2,
                ..
            } => packed.bytes + scales.bytes + scale2.bytes,
            Self::Exl3 {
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
            Self::MlxAffine {
                w_gate,
                scales_gate,
                biases_gate,
                w_up,
                scales_up,
                biases_up,
                ..
            } => {
                w_gate.bytes
                    + scales_gate.bytes
                    + biases_gate.bytes
                    + w_up.bytes
                    + scales_up.bytes
                    + biases_up.bytes
            }
        }
    }
}

pub enum MetalExperts {
    Bf16 {
        gate_up_w: MetalBuffer,
        down_w: MetalBuffer,
    },
    Fp8 {
        gate_up_w: MetalBuffer,
        gate_up_scales: MetalBuffer,
        down_w: MetalBuffer,
        down_scales: MetalBuffer,
    },
    Nvfp4 {
        gate_up_packed: MetalBuffer,
        gate_up_scales: MetalBuffer,
        gate_scale2: MetalBuffer,
        up_scale2: MetalBuffer,
        down_packed: MetalBuffer,
        down_scales: MetalBuffer,
        down_scale2: MetalBuffer,
    },
    Exl3 {
        gate_trellis: MetalBuffer,
        gate_suh: MetalBuffer,
        gate_svh: MetalBuffer,
        up_trellis: MetalBuffer,
        up_suh: MetalBuffer,
        up_svh: MetalBuffer,
        down_trellis: MetalBuffer,
        down_suh: MetalBuffer,
        down_svh: MetalBuffer,
        gate_k_bits: u32,
        gate_cb_id: u32,
        up_k_bits: u32,
        up_cb_id: u32,
        down_k_bits: u32,
        down_cb_id: u32,
    },
    Gguf {
        gate_up_w: MetalBuffer,
        gate_up_fmt: MetalGgufExpertFormat,
        down_w: MetalBuffer,
        down_fmt: MetalGgufExpertFormat,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalGgufExpertFormat {
    Q4K,
    Q5K,
    Q6K,
    Q8_0,
    Iq4Xs,
    Iq4Nl,
}

impl MetalGgufExpertFormat {
    #[inline]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::Q4K | Self::Q5K | Self::Q6K | Self::Iq4Xs => 256,
            Self::Q8_0 | Self::Iq4Nl => 32,
        }
    }

    #[inline]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8_0 => 34,
            Self::Iq4Xs => 136,
            Self::Iq4Nl => 18,
        }
    }

    #[inline]
    pub const fn row_bytes(self, cols: usize) -> usize {
        (cols / self.block_elems()) * self.block_bytes()
    }
}

impl MetalExperts {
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
            Self::Gguf {
                gate_up_w, down_w, ..
            } => gate_up_w.bytes + down_w.bytes,
        }
    }
}

pub struct MetalMoeWeights {
    pub num_experts: u32,
    pub top_k: u32,
    pub expert_inter: u32,
    pub norm_topk_prob: bool,
    pub sigmoid_router: bool,
    pub routed_scaling_factor: f32,
    pub router_w: MetalLinear,
    pub router_bias: Option<MetalBuffer>,
    pub router_norm_w: Option<MetalBuffer>,
    pub expert_out_scale: Option<MetalBuffer>,
    pub experts: MetalExperts,
    pub shared_gate_up: Option<MetalGatedPair>,
    pub shared_down: Option<MetalLinear>,
    pub shared_gate_w: Option<MetalBuffer>,
}

impl MetalMoeWeights {
    pub fn byte_len(&self) -> usize {
        self.router_w.byte_len()
            + self.router_bias.as_ref().map_or(0, |b| b.bytes)
            + self.router_norm_w.as_ref().map_or(0, |b| b.bytes)
            + self.expert_out_scale.as_ref().map_or(0, |b| b.bytes)
            + self.experts.byte_len()
            + self.shared_gate_up.as_ref().map_or(0, MetalGatedPair::byte_len)
            + self.shared_down.as_ref().map_or(0, MetalLinear::byte_len)
            + self.shared_gate_w.as_ref().map_or(0, |b| b.bytes)
    }
}

#[allow(clippy::large_enum_variant)]
pub enum MetalFfnWeights {
    Dense {
        gate_up: MetalGatedPair,
        down: MetalLinear,
    },
    Moe(MetalMoeWeights),
    ParallelDenseAndMoe {
        gate_up: MetalGatedPair,
        down: MetalLinear,
        post_ffn_norm_1: MetalBuffer,
        pre_ffn_norm_2: MetalBuffer,
        moe: MetalMoeWeights,
        post_ffn_norm_2: MetalBuffer,
    },
}

impl MetalFfnWeights {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Dense { gate_up, down } => gate_up.byte_len() + down.byte_len(),
            Self::Moe(moe) => moe.byte_len(),
            Self::ParallelDenseAndMoe {
                gate_up,
                down,
                post_ffn_norm_1,
                pre_ffn_norm_2,
                moe,
                post_ffn_norm_2,
            } => {
                gate_up.byte_len()
                    + down.byte_len()
                    + post_ffn_norm_1.bytes
                    + pre_ffn_norm_2.bytes
                    + moe.byte_len()
                    + post_ffn_norm_2.bytes
            }
        }
    }
}

pub struct MetalGdnWeights {
    pub gdn_layer_idx: usize,
    pub qk_heads: u32,
    pub v_heads: u32,
    pub head_dim: u32,
    pub conv_channels: u32,
    pub in_proj_qkv: MetalLinear,
    pub in_proj_z: MetalLinear,
    pub in_proj_a: MetalLinear,
    pub in_proj_b: MetalLinear,
    pub conv1d_w: MetalBuffer,
    pub a_log: MetalBuffer,
    pub dt_bias: MetalBuffer,
    pub norm_w: MetalBuffer,
    pub out_proj: MetalLinear,
}

impl MetalGdnWeights {
    pub fn byte_len(&self) -> usize {
        self.in_proj_qkv.byte_len()
            + self.in_proj_z.byte_len()
            + self.in_proj_a.byte_len()
            + self.in_proj_b.byte_len()
            + self.conv1d_w.bytes
            + self.a_log.bytes
            + self.dt_bias.bytes
            + self.norm_w.bytes
            + self.out_proj.byte_len()
    }
}

pub struct MetalMlaWeights {
    pub kv_layer_idx: usize,
    pub inv_freq_dev: MetalBuffer,
    pub q_proj: Option<MetalLinear>,
    pub q_a_proj: Option<MetalLinear>,
    pub q_a_norm: Option<MetalBuffer>,
    pub q_b_proj: Option<MetalLinear>,
    pub kv_a_proj: MetalLinear,
    pub kv_a_norm: MetalBuffer,
    pub w_uk: MetalBuffer,
    pub w_uv: MetalBuffer,
    pub o_proj: MetalLinear,
}

impl MetalMlaWeights {
    pub fn byte_len(&self) -> usize {
        self.inv_freq_dev.bytes
            + self.q_proj.as_ref().map_or(0, MetalLinear::byte_len)
            + self.q_a_proj.as_ref().map_or(0, MetalLinear::byte_len)
            + self.q_a_norm.as_ref().map_or(0, |b| b.bytes)
            + self.q_b_proj.as_ref().map_or(0, MetalLinear::byte_len)
            + self.kv_a_proj.byte_len()
            + self.kv_a_norm.bytes
            + self.w_uk.bytes
            + self.w_uv.bytes
            + self.o_proj.byte_len()
    }
}

pub enum MetalTokenMixerWeights {
    Attention {
        kv_layer_idx: usize,
        inv_freq_dev: MetalBuffer,
        q_proj: MetalLinear,
        q_gate_proj: Option<MetalLinear>,
        k_proj: MetalLinear,
        v_proj: Option<MetalLinear>,
        o_proj: MetalLinear,
        q_bias: Option<MetalBuffer>,
        k_bias: Option<MetalBuffer>,
        v_bias: Option<MetalBuffer>,
        q_norm: Option<MetalBuffer>,
        k_norm: Option<MetalBuffer>,
    },
    Gdn(MetalGdnWeights),
    Mla(MetalMlaWeights),
}

impl MetalTokenMixerWeights {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Attention {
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
                inv_freq_dev.bytes
                    + q_proj.byte_len()
                    + q_gate_proj.as_ref().map_or(0, MetalLinear::byte_len)
                    + k_proj.byte_len()
                    + v_proj.as_ref().map_or(0, MetalLinear::byte_len)
                    + o_proj.byte_len()
                    + q_bias.as_ref().map_or(0, |b| b.bytes)
                    + k_bias.as_ref().map_or(0, |b| b.bytes)
                    + v_bias.as_ref().map_or(0, |b| b.bytes)
                    + q_norm.as_ref().map_or(0, |b| b.bytes)
                    + k_norm.as_ref().map_or(0, |b| b.bytes)
            }
            Self::Gdn(gdn) => gdn.byte_len(),
            Self::Mla(mla) => mla.byte_len(),
        }
    }
}

pub struct MetalLayerWeights {
    pub shared_kv_source_layer: Option<usize>,
    pub attn_norm: MetalBuffer,
    pub post_attn_norm: Option<MetalBuffer>,
    pub ffn_norm: MetalBuffer,
    pub post_ffn_norm: Option<MetalBuffer>,
    pub layer_scalar: f32,
    pub mixer: MetalTokenMixerWeights,
    pub ffn: MetalFfnWeights,
}

impl MetalLayerWeights {
    pub fn byte_len(&self) -> usize {
        self.attn_norm.bytes
            + self.post_attn_norm.as_ref().map_or(0, |b| b.bytes)
            + self.ffn_norm.bytes
            + self.post_ffn_norm.as_ref().map_or(0, |b| b.bytes)
            + self.mixer.byte_len()
            + self.ffn.byte_len()
    }
}

pub struct MetalUnifiedWeights {
    pub embed_bf16: MetalBuffer,
    pub final_norm: MetalBuffer,
    pub lm_head: MetalLinear,
    pub layers: Vec<MetalLayerWeights>,
    pub total_bytes: usize,
    pub max_ffn_cols: usize,
}

#[inline]
pub(crate) fn f32_to_signed_e4m3(val: f32) -> u8 {
    if !val.is_finite() || val == 0.0 {
        return 0;
    }
    let sign = if val.is_sign_negative() { 0x80u8 } else { 0u8 };
    let mag = val.abs().min(448.0);
    if mag < 1.0 / 64.0 {
        let mant = (mag * 512.0).round() as u32;
        if mant >= 8 {
            return sign | 0x08;
        }
        return sign | (mant as u8);
    }
    let bits = mag.to_bits();
    let mut exp = ((bits >> 23) & 0xFF) as i32 - 127 + 7;
    let m23 = bits & 0x007F_FFFF;
    let rounding = 0x8_0000 + ((m23 >> 20) & 1);
    let mut mant = (m23 + rounding) >> 20;
    if mant >= 8 {
        mant = 0;
        exp += 1;
    }
    if exp >= 15 {
        exp = 15;
        if mant > 6 {
            mant = 6;
        }
    }
    sign | (((exp as u8) << 3) | (mant as u8))
}

#[inline]
fn hadamard16_host_inplace(v: &mut [f32; 16]) {
    for stride in [1usize, 2, 4, 8] {
        let mut i = 0usize;
        while i < 16 {
            for j in 0..stride {
                let a = v[i + j];
                let b = v[i + j + stride];
                v[i + j] = a + b;
                v[i + j + stride] = a - b;
            }
            i += stride * 2;
        }
    }
    for x in v.iter_mut() {
        *x *= 0.25;
    }
}

#[inline]
fn quantize_e2m1_nibble(v: f32, inv_step: f32) -> (u8, f32) {
    let sign_bit = if v < 0.0 { 8u8 } else { 0u8 };
    let q = (v.abs() * inv_step).min(6.0);
    let idx = if q < 0.25 {
        0usize
    } else if q < 0.75 {
        1
    } else if q < 1.25 {
        2
    } else if q < 1.75 {
        3
    } else if q < 2.5 {
        4
    } else if q < 3.5 {
        5
    } else if q < 5.0 {
        6
    } else {
        7
    };
    let signed_val = if v < 0.0 {
        -E2M1_POSITIVE[idx]
    } else {
        E2M1_POSITIVE[idx]
    };
    (sign_bit | (idx as u8), signed_val)
}

pub fn quantize_bf16_to_fp8_host(
    bf16_data: &[u16],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<f32>) {
    let mut w_u8 = vec![0u8; rows * cols];
    let mut scales = vec![0.0f32; rows];
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows.max(1));

    if rows * cols >= 65_536 && workers > 1 {
        let chunk_rows = rows.div_ceil(workers);
        std::thread::scope(|scope| {
            for (c_idx, (w_chunk, s_chunk)) in w_u8
                .chunks_mut(chunk_rows * cols)
                .zip(scales.chunks_mut(chunk_rows))
                .enumerate()
            {
                let r_start = c_idx * chunk_rows;
                let n_rows = s_chunk.len();
                let src_chunk = &bf16_data[r_start * cols..(r_start + n_rows) * cols];
                scope.spawn(move || {
                    for r in 0..n_rows {
                        let row = &src_chunk[r * cols..(r + 1) * cols];
                        let dst = &mut w_chunk[r * cols..(r + 1) * cols];
                        let mut amax = 0.0f32;
                        for &bits in row {
                            let v = bf16::from_bits(bits).to_f32().abs();
                            if v > amax {
                                amax = v;
                            }
                        }
                        let sc = (amax / 448.0).max(1e-12);
                        let inv = 1.0 / sc;
                        s_chunk[r] = sc;
                        for (d, &bits) in dst.iter_mut().zip(row.iter()) {
                            *d = f32_to_signed_e4m3(bf16::from_bits(bits).to_f32() * inv);
                        }
                    }
                });
            }
        });
    } else {
        for r in 0..rows {
            let row = &bf16_data[r * cols..(r + 1) * cols];
            let dst = &mut w_u8[r * cols..(r + 1) * cols];
            let mut amax = 0.0f32;
            for &bits in row {
                let v = bf16::from_bits(bits).to_f32().abs();
                if v > amax {
                    amax = v;
                }
            }
            let sc = (amax / 448.0).max(1e-12);
            let inv = 1.0 / sc;
            scales[r] = sc;
            for (d, &bits) in dst.iter_mut().zip(row.iter()) {
                *d = f32_to_signed_e4m3(bf16::from_bits(bits).to_f32() * inv);
            }
        }
    }
    (w_u8, scales)
}

pub fn quantize_bf16_to_nvfp4_host(
    bf16_data: &[u16],
    rows: usize,
    cols: usize,
    use_hadamard: bool,
) -> (Vec<u8>, Vec<u8>, f32) {
    debug_assert!(cols.is_multiple_of(16));
    let blk_cols = cols / 16;
    let half_cols = cols / 2;

    let mut transformed = vec![0.0f32; rows * cols];
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows.max(1));

    let amax = if rows * cols >= 65_536 && workers > 1 {
        let chunk_rows = rows.div_ceil(workers);
        let mut chunk_maxes = vec![0.0f32; rows.div_ceil(chunk_rows)];
        std::thread::scope(|scope| {
            for (c_idx, (dst_chunk, max_slot)) in transformed
                .chunks_mut(chunk_rows * cols)
                .zip(chunk_maxes.iter_mut())
                .enumerate()
            {
                let r_start = c_idx * chunk_rows;
                let n_rows = dst_chunk.len() / cols;
                let src_chunk = &bf16_data[r_start * cols..(r_start + n_rows) * cols];
                scope.spawn(move || {
                    let mut local_amax = 0.0f32;
                    for r in 0..n_rows {
                        let src = &src_chunk[r * cols..(r + 1) * cols];
                        let dst = &mut dst_chunk[r * cols..(r + 1) * cols];
                        for b in 0..blk_cols {
                            let off = b * 16;
                            let mut blk = [0.0f32; 16];
                            for j in 0..16 {
                                blk[j] = bf16::from_bits(src[off + j]).to_f32();
                            }
                            if use_hadamard {
                                hadamard16_host_inplace(&mut blk);
                            }
                            for &v in &blk {
                                let av = v.abs();
                                if av > local_amax {
                                    local_amax = av;
                                }
                            }
                            dst[off..off + 16].copy_from_slice(&blk);
                        }
                    }
                    *max_slot = local_amax;
                });
            }
        });
        chunk_maxes.into_iter().fold(0.0f32, f32::max)
    } else {
        let mut local_amax = 0.0f32;
        for r in 0..rows {
            let src = &bf16_data[r * cols..(r + 1) * cols];
            let dst = &mut transformed[r * cols..(r + 1) * cols];
            for b in 0..blk_cols {
                let off = b * 16;
                let mut blk = [0.0f32; 16];
                for j in 0..16 {
                    blk[j] = bf16::from_bits(src[off + j]).to_f32();
                }
                if use_hadamard {
                    hadamard16_host_inplace(&mut blk);
                }
                for &v in &blk {
                    let av = v.abs();
                    if av > local_amax {
                        local_amax = av;
                    }
                }
                dst[off..off + 16].copy_from_slice(&blk);
            }
        }
        local_amax
    };

    let scale2 = (amax / (6.0 * 448.0)).max(1e-8);
    let denom = 6.0 * scale2;
    let min_bs = f32::from_bits(0x3b00_0000);

    let mut packed = vec![0u8; rows * half_cols];
    let mut scales = vec![0u8; rows * blk_cols];

    let quant_row = |row: &[f32], p_row: &mut [u8], s_row: &mut [u8]| {
        for b in 0..blk_cols {
            let blk = &row[b * 16..(b + 1) * 16];
            let mut bmax = 0.0f32;
            for &v in blk {
                let av = v.abs();
                if av > bmax {
                    bmax = av;
                }
            }
            let raw_bs = (bmax / denom).max(min_bs);
            let base = encode_ue4m3(raw_bs).clamp(0x01, 0x7e) as i32;

            let mut best_code = base as usize;
            let mut best_err = f32::MAX;
            for delta in [-1i32, 0, 1] {
                let cand = (base + delta).clamp(0x01, 0x7e) as usize;
                let step = UE4M3_LUT[cand] * scale2;
                let inv_step = 1.0 / step;
                let mut err = 0.0f32;
                for &v in blk {
                    let (_, qv) = quantize_e2m1_nibble(v, inv_step);
                    let diff = v - qv * step;
                    err += diff * diff;
                }
                if err < best_err {
                    best_err = err;
                    best_code = cand;
                }
            }

            let step = UE4M3_LUT[best_code] * scale2;
            let inv_step = 1.0 / step;
            s_row[b] = best_code as u8;
            for pair in 0..8 {
                let (lo, _) = quantize_e2m1_nibble(blk[pair * 2], inv_step);
                let (hi, _) = quantize_e2m1_nibble(blk[pair * 2 + 1], inv_step);
                p_row[b * 8 + pair] = lo | (hi << 4);
            }
        }
    };

    if rows * cols >= 65_536 && workers > 1 {
        let chunk_rows = rows.div_ceil(workers);
        std::thread::scope(|scope| {
            for (c_idx, (p_chunk, s_chunk)) in packed
                .chunks_mut(chunk_rows * half_cols)
                .zip(scales.chunks_mut(chunk_rows * blk_cols))
                .enumerate()
            {
                let r_start = c_idx * chunk_rows;
                let n_rows = s_chunk.len() / blk_cols;
                let t_chunk = &transformed[r_start * cols..(r_start + n_rows) * cols];
                scope.spawn(move || {
                    for r in 0..n_rows {
                        quant_row(
                            &t_chunk[r * cols..(r + 1) * cols],
                            &mut p_chunk[r * half_cols..(r + 1) * half_cols],
                            &mut s_chunk[r * blk_cols..(r + 1) * blk_cols],
                        );
                    }
                });
            }
        });
    } else {
        for r in 0..rows {
            quant_row(
                &transformed[r * cols..(r + 1) * cols],
                &mut packed[r * half_cols..(r + 1) * half_cols],
                &mut scales[r * blk_cols..(r + 1) * blk_cols],
            );
        }
    }

    (packed, scales, scale2)
}

pub(crate) fn upload_bf16_linear(
    ctx: &MetalContext,
    bf16_data: &[u16],
    rows: usize,
    cols: usize,
    mode: DenseQuantMode,
) -> Result<MetalLinear, RuntimeError> {
    let eff = effective_quant_mode(mode, cols);
    match eff {
        DenseQuantMode::Bf16 => Ok(MetalLinear::Bf16 {
            w: ctx.upload_pod(bf16_data)?,
            rows: rows as u32,
            cols: cols as u32,
        }),
        DenseQuantMode::Fp8 => {
            let (w_u8, scales) = quantize_bf16_to_fp8_host(bf16_data, rows, cols);
            Ok(MetalLinear::Fp8 {
                w: ctx.upload_bytes(&w_u8)?,
                scales: ctx.upload_pod(&scales)?,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            let use_had = eff == DenseQuantMode::Nvfp4;
            let (packed, scales, scale2_host) =
                quantize_bf16_to_nvfp4_host(bf16_data, rows, cols, use_had);
            Ok(MetalLinear::Nvfp4 {
                packed: ctx.upload_bytes(&packed)?,
                scales: ctx.upload_bytes(&scales)?,
                scale2: ctx.upload_pod(&[scale2_host])?,
                scale2_host,
                rows: rows as u32,
                cols: cols as u32,
                use_hadamard: u32::from(use_had),
            })
        }
    }
}

pub(crate) fn validate_exl3_dims(
    rows: usize,
    cols: usize,
    k_bits: u32,
    cb_id: u32,
) -> Result<(), RuntimeError> {
    if !(2..=8).contains(&k_bits) {
        return Err(RuntimeError::InvalidArgument(format!(
            "EXL3 k_bits={k_bits} outside supported 2..=8"
        )));
    }
    if cb_id > 2 {
        return Err(RuntimeError::InvalidArgument(format!(
            "EXL3 cb_id={cb_id} outside supported 0..=2"
        )));
    }
    if rows == 0 || cols == 0 || !rows.is_multiple_of(128) || !cols.is_multiple_of(128) {
        return Err(RuntimeError::InvalidArgument(format!(
            "Metal EXL3 requires non-zero rows and cols divisible by 128, got {rows}x{cols}"
        )));
    }
    Ok(())
}

/// Losslessly permutes EXL3 trellis tiles from `[k_tiles, n_tiles, k_bits*8]` u32 words
/// to `[n_tiles, k_tiles, k_bits*8]` for coalesced Metal `gemv_coal` / `mma_few_coal` reads.
pub(crate) fn transpose_exl3_trellis_tk_to_tn(
    trellis_tk: &[u8],
    rows: usize,
    cols: usize,
    k_bits: u32,
) -> Result<Vec<u8>, RuntimeError> {
    let n_tiles = rows / 16;
    let k_tiles = cols / 16;
    let tile_bytes = (k_bits as usize) * 8 * 4;
    let expect = n_tiles * k_tiles * tile_bytes;
    if trellis_tk.len() != expect {
        return Err(RuntimeError::InvalidArgument(format!(
            "EXL3 trellis byte len {} != expected {} for {rows}x{cols} {k_bits}-bit",
            trellis_tk.len(),
            expect
        )));
    }
    let mut out = vec![0u8; expect];
    let row_bytes = k_tiles * tile_bytes;
    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(n_tiles.max(1));
    if expect >= 262_144 && workers > 1 {
        let tn_per_worker = n_tiles.div_ceil(workers);
        std::thread::scope(|scope| {
            for (w, out_chunk) in out.chunks_mut(tn_per_worker * row_bytes).enumerate() {
                let tn_start = w * tn_per_worker;
                let tn_count = out_chunk.len() / row_bytes;
                scope.spawn(move || {
                    for local_tn in 0..tn_count {
                        let tn = tn_start + local_tn;
                        for tk in 0..k_tiles {
                            let src = (tk * n_tiles + tn) * tile_bytes;
                            let dst = (local_tn * k_tiles + tk) * tile_bytes;
                            out_chunk[dst..dst + tile_bytes]
                                .copy_from_slice(&trellis_tk[src..src + tile_bytes]);
                        }
                    }
                });
            }
        });
    } else {
        for tn in 0..n_tiles {
            for tk in 0..k_tiles {
                let src = (tk * n_tiles + tn) * tile_bytes;
                let dst = (tn * k_tiles + tk) * tile_bytes;
                out[dst..dst + tile_bytes].copy_from_slice(&trellis_tk[src..src + tile_bytes]);
            }
        }
    }
    Ok(out)
}

pub(crate) fn interleave_exl3_gate_up_trellis_tn(
    gate_tk: &[u8],
    up_tk: &[u8],
    inter: usize,
    cols: usize,
    k_bits: u32,
) -> Result<Vec<u8>, RuntimeError> {
    let n_tiles = inter / 16;
    let k_tiles = cols / 16;
    let tile_bytes = (k_bits as usize) * 8 * 4;
    let expect = n_tiles * k_tiles * tile_bytes;
    if gate_tk.len() != expect || up_tk.len() != expect {
        return Err(RuntimeError::InvalidArgument(format!(
            "EXL3 gate/up trellis byte len ({}, {}) != expected {} for {inter}x{cols} {k_bits}-bit",
            gate_tk.len(),
            up_tk.len(),
            expect
        )));
    }
    let mut out = vec![0u8; 2 * expect];
    let row_bytes = k_tiles * 2 * tile_bytes;
    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(n_tiles.max(1));
    if expect >= 262_144 && workers > 1 {
        let tn_per_worker = n_tiles.div_ceil(workers);
        std::thread::scope(|scope| {
            for (w, out_chunk) in out.chunks_mut(tn_per_worker * row_bytes).enumerate() {
                let tn_start = w * tn_per_worker;
                let tn_count = out_chunk.len() / row_bytes;
                scope.spawn(move || {
                    for local_tn in 0..tn_count {
                        let tn = tn_start + local_tn;
                        for tk in 0..k_tiles {
                            let src = (tk * n_tiles + tn) * tile_bytes;
                            let dst = ((local_tn * k_tiles + tk) * 2) * tile_bytes;
                            out_chunk[dst..dst + tile_bytes]
                                .copy_from_slice(&gate_tk[src..src + tile_bytes]);
                            out_chunk[dst + tile_bytes..dst + 2 * tile_bytes]
                                .copy_from_slice(&up_tk[src..src + tile_bytes]);
                        }
                    }
                });
            }
        });
    } else {
        for tn in 0..n_tiles {
            for tk in 0..k_tiles {
                let src = (tk * n_tiles + tn) * tile_bytes;
                let dst = ((tn * k_tiles + tk) * 2) * tile_bytes;
                out[dst..dst + tile_bytes].copy_from_slice(&gate_tk[src..src + tile_bytes]);
                out[dst + tile_bytes..dst + 2 * tile_bytes]
                    .copy_from_slice(&up_tk[src..src + tile_bytes]);
            }
        }
    }
    Ok(out)
}

pub(crate) fn try_split_raw_exl3_interleaved_head_halves(
    mat: &DecodedMatrix,
    num_heads: usize,
    head_dim: usize,
) -> Result<Option<(DecodedMatrix, DecodedMatrix)>, RuntimeError> {
    let DecodedMatrix::RawExl3 {
        rows,
        cols,
        k_bits,
        cb_id,
        trellis,
        suh,
        svh,
    } = mat
    else {
        return Ok(None);
    };
    let q_dim = num_heads.checked_mul(head_dim).unwrap_or(0);
    if num_heads == 0
        || q_dim == 0
        || *rows != q_dim * 2
        || !head_dim.is_multiple_of(128)
        || !cols.is_multiple_of(128)
        || !(2..=8).contains(k_bits)
        || *cb_id > 2
    {
        return Ok(None);
    }
    let n_tiles_total = *rows / 16;
    let k_tiles = *cols / 16;
    let tile_bytes = (*k_bits as usize) * 8 * 4;
    if trellis.len() != n_tiles_total * k_tiles * tile_bytes
        || svh.len() != *rows * 2
        || suh.len() != *cols * 2
    {
        return Ok(None);
    }
    let tiles_per_head = head_dim / 16;
    let q_tiles = q_dim / 16;
    let head_tr_bytes = tiles_per_head * tile_bytes;
    let mut q_trellis = Vec::with_capacity(k_tiles * q_tiles * tile_bytes);
    let mut g_trellis = Vec::with_capacity(k_tiles * q_tiles * tile_bytes);
    for tk in 0..k_tiles {
        let tk_base = tk * n_tiles_total * tile_bytes;
        for h in 0..num_heads {
            let off = tk_base + h * 2 * head_tr_bytes;
            q_trellis.extend_from_slice(&trellis[off..off + head_tr_bytes]);
            g_trellis.extend_from_slice(&trellis[off + head_tr_bytes..off + 2 * head_tr_bytes]);
        }
    }
    let head_svh_bytes = head_dim * 2;
    let mut q_svh = Vec::with_capacity(q_dim * 2);
    let mut g_svh = Vec::with_capacity(q_dim * 2);
    for h in 0..num_heads {
        let off = h * 2 * head_svh_bytes;
        q_svh.extend_from_slice(&svh[off..off + head_svh_bytes]);
        g_svh.extend_from_slice(&svh[off + head_svh_bytes..off + 2 * head_svh_bytes]);
    }
    Ok(Some((
        DecodedMatrix::RawExl3 {
            rows: q_dim,
            cols: *cols,
            k_bits: *k_bits,
            cb_id: *cb_id,
            trellis: q_trellis,
            suh: suh.clone(),
            svh: q_svh,
        },
        DecodedMatrix::RawExl3 {
            rows: q_dim,
            cols: *cols,
            k_bits: *k_bits,
            cb_id: *cb_id,
            trellis: g_trellis,
            suh: suh.clone(),
            svh: g_svh,
        },
    )))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dequant_exl3_to_bf16_metal(
    ctx: &MetalContext,
    kernels: &MetalKernels,
    trellis: &[u8],
    suh: &[u8],
    svh: &[u8],
    rows: usize,
    cols: usize,
    k_bits: u32,
    cb_id: u32,
) -> Result<Vec<u16>, RuntimeError> {
    validate_exl3_dims(rows, cols, k_bits, cb_id)?;
    let expect_tr = (rows * cols * k_bits as usize) / 8;
    let expect_suh = cols * 2;
    let expect_svh = rows * 2;
    if trellis.len() != expect_tr || suh.len() != expect_suh || svh.len() != expect_svh {
        return Err(RuntimeError::InvalidArgument(format!(
            "EXL3 buffer length mismatch for {rows}x{cols} {k_bits}-bit: got tr={}, suh={}, svh={}",
            trellis.len(),
            suh.len(),
            svh.len()
        )));
    }

    let tr_dev = ctx.upload_bytes(trellis)?;
    let suh_dev = ctx.upload_bytes(suh)?;
    let svh_dev = ctx.upload_bytes(svh)?;
    let dst_dev = ctx.alloc_zeroed(rows * cols * 2)?;

    let params = MslExl3LinearParams {
        t_count: 1,
        rows: rows as u32,
        cols: cols as u32,
        k_bits,
        cb_id,
        epilogue: 0,
        k_splits: 1,
        _pad0: 0,
    };
    let tot_tiles = (rows / 16) * (cols / 16);
    let suh_items = rows * (cols / 128);
    let svh_items = (rows / 128) * cols;
    let tg = MtlSize::new(128, 1, 1);

    let mut cmd = ctx.command_buffer()?;
    let exl3_k = kernels.exl3();
    {
        let mut enc = cmd.compute_encoder()?;
        enc.set_pipeline(&exl3_k.dequant_exl3_tiles_bf16);
        enc.set_buffer(0, &tr_dev, 0);
        enc.set_buffer(1, &dst_dev, 0);
        enc.set_bytes(2, &params);
        enc.dispatch_threadgroups(MtlSize::grid_1d(tot_tiles.div_ceil(4)), tg);

        enc.set_pipeline(&exl3_k.exl3_wht128_rows_suh_bf16);
        enc.set_buffer(0, &dst_dev, 0);
        enc.set_buffer(1, &suh_dev, 0);
        enc.set_bytes(2, &params);
        enc.dispatch_threadgroups(MtlSize::grid_1d(suh_items.div_ceil(4)), tg);

        enc.set_pipeline(&exl3_k.exl3_wht128_cols_svh_bf16);
        enc.set_buffer(0, &dst_dev, 0);
        enc.set_buffer(1, &svh_dev, 0);
        enc.set_bytes(2, &params);
        enc.dispatch_threadgroups(MtlSize::grid_1d(svh_items.div_ceil(4)), tg);
        enc.end();
    }
    cmd.commit_and_wait()?;

    let mut out = vec![0u16; rows * cols];
    dst_dev.read_pod(0, &mut out)?;
    Ok(out)
}

pub(crate) fn materialize_matrix_bf16_if_exl3(
    ctx: &MetalContext,
    kernels: &MetalKernels,
    mat: DecodedMatrix,
) -> Result<DecodedMatrix, RuntimeError> {
    if let DecodedMatrix::RawExl3 {
        rows,
        cols,
        k_bits,
        cb_id,
        trellis,
        suh,
        svh,
    } = mat
    {
        let bf16 =
            dequant_exl3_to_bf16_metal(ctx, kernels, &trellis, &suh, &svh, rows, cols, k_bits, cb_id)?;
        Ok(DecodedMatrix::Bf16 { bf16, rows, cols })
    } else {
        Ok(mat)
    }
}

pub(crate) fn upload_metal_linear(
    ctx: &MetalContext,
    kernels: &MetalKernels,
    mat: DecodedMatrix,
    mode: DenseQuantMode,
    allow_native_exl3: bool,
) -> Result<MetalLinear, RuntimeError> {
    upload_metal_linear_with_gguf(
        ctx,
        kernels,
        mat,
        mode,
        allow_native_exl3,
        allow_native_exl3 && mode != DenseQuantMode::Bf16,
    )
}

pub(crate) fn upload_metal_linear_with_gguf(
    ctx: &MetalContext,
    kernels: &MetalKernels,
    mat: DecodedMatrix,
    mode: DenseQuantMode,
    allow_native_exl3: bool,
    allow_native_gguf: bool,
) -> Result<MetalLinear, RuntimeError> {
    let rows = mat.rows();
    let cols = mat.cols();
    let eff = effective_quant_mode(mode, cols);
    if let DecodedMatrix::PreFp8 {
        w_u8, row_scales, ..
    } = &mat
        && eff == DenseQuantMode::Fp8
    {
        return Ok(MetalLinear::Fp8 {
            w: ctx.upload_bytes(w_u8)?,
            scales: ctx.upload_pod(row_scales)?,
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
        validate_exl3_dims(rows, cols, *k_bits, *cb_id)?;
        if allow_native_exl3 && rows < 32768 {
            let trellis_tn = transpose_exl3_trellis_tk_to_tn(trellis, rows, cols, *k_bits)?;
            return Ok(MetalLinear::Exl3 {
                trellis: ctx.upload_bytes(&trellis_tn)?,
                suh: ctx.upload_bytes(suh)?,
                svh: ctx.upload_bytes(svh)?,
                rows: rows as u32,
                cols: cols as u32,
                k_bits: *k_bits,
                cb_id: *cb_id,
            });
        }
        let bf16_vec =
            dequant_exl3_to_bf16_metal(ctx, kernels, trellis, suh, svh, rows, cols, *k_bits, *cb_id)?;
        return upload_bf16_linear(ctx, &bf16_vec, rows, cols, eff);
    }
    if allow_native_gguf
        && let DecodedMatrix::RawMlxAffine {
            bits,
            group_size,
            w_bytes,
            scales_bf16,
            biases_bf16,
            ..
        } = &mat
        && matches!(*bits, 2 | 3 | 4 | 6 | 8)
        && matches!(*group_size, 32 | 64 | 128)
        && cols.is_multiple_of(*group_size as usize)
    {
        return Ok(MetalLinear::MlxAffine {
            w: ctx.upload_bytes(w_bytes)?,
            scales: ctx.upload_pod(scales_bf16)?,
            biases: ctx.upload_pod(biases_bf16)?,
            rows: rows as u32,
            cols: cols as u32,
            bits: *bits as u32,
            group_size: *group_size as u32,
        });
    }
    if allow_native_gguf {
        if cols >= 256 && cols.is_multiple_of(256) {
            match &mat {
                DecodedMatrix::RawQ4K { bytes, .. } => {
                    return Ok(MetalLinear::Q4K {
                        w: ctx.upload_bytes(bytes)?,
                        rows: rows as u32,
                        cols: cols as u32,
                    });
                }
                DecodedMatrix::RawIq4Xs { bytes, .. } => {
                    return Ok(MetalLinear::Iq4Xs {
                        w: ctx.upload_bytes(bytes)?,
                        rows: rows as u32,
                        cols: cols as u32,
                    });
                }
                DecodedMatrix::RawQ5K { bytes, .. } => {
                    return Ok(MetalLinear::Q5K {
                        w: ctx.upload_bytes(bytes)?,
                        rows: rows as u32,
                        cols: cols as u32,
                    });
                }
                DecodedMatrix::RawQ6K { bytes, .. } => {
                    return Ok(MetalLinear::Q6K {
                        w: ctx.upload_bytes(bytes)?,
                        rows: rows as u32,
                        cols: cols as u32,
                    });
                }
                _ => {}
            }
        }
        if cols >= 32 && cols.is_multiple_of(32) {
            match &mat {
                DecodedMatrix::RawIq4Nl { bytes, .. } => {
                    return Ok(MetalLinear::Iq4Nl {
                        w: ctx.upload_bytes(bytes)?,
                        rows: rows as u32,
                        cols: cols as u32,
                    });
                }
                DecodedMatrix::RawQ8_0 { bytes, .. } => {
                    return Ok(MetalLinear::Q8_0 {
                        w: ctx.upload_bytes(bytes)?,
                        rows: rows as u32,
                        cols: cols as u32,
                    });
                }
                _ => {}
            }
        }
    }
    let bf16_vec = mat.into_bf16();
    upload_bf16_linear(ctx, &bf16_vec, rows, cols, eff)
}

pub(crate) fn upload_metal_gated_pair(
    ctx: &MetalContext,
    kernels: &MetalKernels,
    gate: DecodedMatrix,
    up: DecodedMatrix,
    mode: DenseQuantMode,
) -> Result<MetalGatedPair, RuntimeError> {
    upload_metal_gated_pair_with_gguf(
        ctx,
        kernels,
        gate,
        up,
        mode,
        mode != DenseQuantMode::Bf16,
    )
}

pub(crate) fn upload_metal_gated_pair_with_gguf(
    ctx: &MetalContext,
    kernels: &MetalKernels,
    gate: DecodedMatrix,
    up: DecodedMatrix,
    mode: DenseQuantMode,
    allow_native_gguf: bool,
) -> Result<MetalGatedPair, RuntimeError> {
    let inter = gate.rows();
    let cols = gate.cols();
    if up.rows() != inter || up.cols() != cols {
        return Err(RuntimeError::InvalidArgument(format!(
            "gated pair shape mismatch: gate {}x{} vs up {}x{}",
            inter,
            cols,
            up.rows(),
            up.cols()
        )));
    }
    if let (
        DecodedMatrix::RawExl3 {
            k_bits: g_kb,
            cb_id: g_cb,
            trellis: g_tr,
            suh: g_su,
            svh: g_sv,
            ..
        },
        DecodedMatrix::RawExl3 {
            k_bits: u_kb,
            cb_id: u_cb,
            trellis: u_tr,
            suh: u_su,
            svh: u_sv,
            ..
        },
    ) = (&gate, &up)
    {
        validate_exl3_dims(inter, cols, *g_kb, *g_cb)?;
        validate_exl3_dims(inter, cols, *u_kb, *u_cb)?;
        let can_interleave = *g_kb == *u_kb
            && *g_cb == *u_cb
            && matches!(*g_kb, 2 | 3 | 4 | 5 | 6 | 8);
        if can_interleave {
            let gu_tn = interleave_exl3_gate_up_trellis_tn(g_tr, u_tr, inter, cols, *g_kb)?;
            return Ok(MetalGatedPair::Exl3 {
                gate_trellis: ctx.upload_bytes(&gu_tn)?,
                gate_suh: ctx.upload_bytes(g_su)?,
                gate_svh: ctx.upload_bytes(g_sv)?,
                up_trellis: ctx.alloc_zeroed(16)?,
                up_suh: ctx.upload_bytes(u_su)?,
                up_svh: ctx.upload_bytes(u_sv)?,
                inter: inter as u32,
                cols: cols as u32,
                gate_k_bits: *g_kb,
                gate_cb_id: *g_cb,
                up_k_bits: *u_kb,
                up_cb_id: *u_cb,
                interleaved_trellis: true,
            });
        }
        let g_tn = transpose_exl3_trellis_tk_to_tn(g_tr, inter, cols, *g_kb)?;
        let u_tn = transpose_exl3_trellis_tk_to_tn(u_tr, inter, cols, *u_kb)?;
        return Ok(MetalGatedPair::Exl3 {
            gate_trellis: ctx.upload_bytes(&g_tn)?,
            gate_suh: ctx.upload_bytes(g_su)?,
            gate_svh: ctx.upload_bytes(g_sv)?,
            up_trellis: ctx.upload_bytes(&u_tn)?,
            up_suh: ctx.upload_bytes(u_su)?,
            up_svh: ctx.upload_bytes(u_sv)?,
            inter: inter as u32,
            cols: cols as u32,
            gate_k_bits: *g_kb,
            gate_cb_id: *g_cb,
            up_k_bits: *u_kb,
            up_cb_id: *u_cb,
            interleaved_trellis: false,
        });
    }
    let (gate, up) = if allow_native_gguf {
        match (gate, up) {
            (
                DecodedMatrix::RawMlxAffine {
                    bits: gb,
                    group_size: gg,
                    w_bytes: gw,
                    scales_bf16: gs,
                    biases_bf16: gbi,
                    ..
                },
                DecodedMatrix::RawMlxAffine {
                    bits: ub,
                    group_size: ug,
                    w_bytes: uw,
                    scales_bf16: us,
                    biases_bf16: ubi,
                    ..
                },
            ) if gb == ub
                && gg == ug
                && matches!(gb, 2 | 3 | 4 | 6 | 8)
                && matches!(gg, 32 | 64 | 128)
                && cols.is_multiple_of(gg as usize) =>
            {
                return Ok(MetalGatedPair::MlxAffine {
                    w_gate: ctx.upload_bytes(&gw)?,
                    scales_gate: ctx.upload_pod(&gs)?,
                    biases_gate: ctx.upload_pod(&gbi)?,
                    w_up: ctx.upload_bytes(&uw)?,
                    scales_up: ctx.upload_pod(&us)?,
                    biases_up: ctx.upload_pod(&ubi)?,
                    inter: inter as u32,
                    cols: cols as u32,
                    bits: gb as u32,
                    group_size: gg as u32,
                });
            }
            other => other,
        }
    } else {
        (gate, up)
    };
    let (gate, up) = if allow_native_gguf && inter < 32768 && cols >= 256 && cols.is_multiple_of(256)
    {
        match (gate, up) {
            (
                DecodedMatrix::RawQ4K { bytes: g_bytes, .. },
                DecodedMatrix::RawQ4K { bytes: u_bytes, .. },
            ) => {
                return Ok(MetalGatedPair::Q4K {
                    w_gate: ctx.upload_bytes(&g_bytes)?,
                    w_up: ctx.upload_bytes(&u_bytes)?,
                    inter: inter as u32,
                    cols: cols as u32,
                });
            }
            (
                DecodedMatrix::RawIq4Xs { bytes: g_bytes, .. },
                DecodedMatrix::RawIq4Xs { bytes: u_bytes, .. },
            ) => {
                return Ok(MetalGatedPair::Iq4Xs {
                    w_gate: ctx.upload_bytes(&g_bytes)?,
                    w_up: ctx.upload_bytes(&u_bytes)?,
                    inter: inter as u32,
                    cols: cols as u32,
                });
            }
            (
                DecodedMatrix::RawQ5K { bytes: g_bytes, .. },
                DecodedMatrix::RawQ5K { bytes: u_bytes, .. },
            ) => {
                return Ok(MetalGatedPair::Q5K {
                    w_gate: ctx.upload_bytes(&g_bytes)?,
                    w_up: ctx.upload_bytes(&u_bytes)?,
                    inter: inter as u32,
                    cols: cols as u32,
                });
            }
            (
                DecodedMatrix::RawQ6K { bytes: g_bytes, .. },
                DecodedMatrix::RawQ6K { bytes: u_bytes, .. },
            ) => {
                return Ok(MetalGatedPair::Q6K {
                    w_gate: ctx.upload_bytes(&g_bytes)?,
                    w_up: ctx.upload_bytes(&u_bytes)?,
                    inter: inter as u32,
                    cols: cols as u32,
                });
            }
            other => other,
        }
    } else {
        (gate, up)
    };
    let (gate, up) = if allow_native_gguf && inter < 32768 && cols >= 32 && cols.is_multiple_of(32)
    {
        match (gate, up) {
            (
                DecodedMatrix::RawIq4Nl { bytes: g_bytes, .. },
                DecodedMatrix::RawIq4Nl { bytes: u_bytes, .. },
            ) => {
                return Ok(MetalGatedPair::Iq4Nl {
                    w_gate: ctx.upload_bytes(&g_bytes)?,
                    w_up: ctx.upload_bytes(&u_bytes)?,
                    inter: inter as u32,
                    cols: cols as u32,
                });
            }
            (
                DecodedMatrix::RawQ8_0 { bytes: g_bytes, .. },
                DecodedMatrix::RawQ8_0 { bytes: u_bytes, .. },
            ) => {
                return Ok(MetalGatedPair::Q8_0 {
                    w_gate: ctx.upload_bytes(&g_bytes)?,
                    w_up: ctx.upload_bytes(&u_bytes)?,
                    inter: inter as u32,
                    cols: cols as u32,
                });
            }
            other => other,
        }
    } else {
        (gate, up)
    };
    let gate = materialize_matrix_bf16_if_exl3(ctx, kernels, gate)?;
    let up = materialize_matrix_bf16_if_exl3(ctx, kernels, up)?;
    let eff = effective_quant_mode(mode, cols);
    match eff {
        DenseQuantMode::Bf16 => {
            let mut combined = gate.into_bf16();
            combined.extend_from_slice(&up.into_bf16());
            Ok(MetalGatedPair::Bf16 {
                w: ctx.upload_pod(&combined)?,
                inter: inter as u32,
                cols: cols as u32,
            })
        }
        DenseQuantMode::Fp8 => {
            let (gw, gs) = match gate {
                DecodedMatrix::PreFp8 {
                    w_u8, row_scales, ..
                } => (w_u8, row_scales),
                other => quantize_bf16_to_fp8_host(&other.into_bf16(), inter, cols),
            };
            let (uw, us) = match up {
                DecodedMatrix::PreFp8 {
                    w_u8, row_scales, ..
                } => (w_u8, row_scales),
                other => quantize_bf16_to_fp8_host(&other.into_bf16(), inter, cols),
            };
            let mut combined_w = gw;
            combined_w.extend_from_slice(&uw);
            let mut combined_s = gs;
            combined_s.extend_from_slice(&us);
            Ok(MetalGatedPair::Fp8 {
                w: ctx.upload_bytes(&combined_w)?,
                scales: ctx.upload_pod(&combined_s)?,
                inter: inter as u32,
                cols: cols as u32,
            })
        }
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            let use_had = eff == DenseQuantMode::Nvfp4;
            let (gp, gs, gs2) =
                quantize_bf16_to_nvfp4_host(&gate.into_bf16(), inter, cols, use_had);
            let (up_p, up_s, us2) =
                quantize_bf16_to_nvfp4_host(&up.into_bf16(), inter, cols, use_had);
            let mut combined_p = gp;
            combined_p.extend_from_slice(&up_p);
            let mut combined_s = gs;
            combined_s.extend_from_slice(&up_s);
            Ok(MetalGatedPair::Nvfp4 {
                packed: ctx.upload_bytes(&combined_p)?,
                scales: ctx.upload_bytes(&combined_s)?,
                scale2: ctx.upload_pod(&[gs2, us2])?,
                inter: inter as u32,
                cols: cols as u32,
                use_hadamard: u32::from(use_had),
            })
        }
    }
}

pub(crate) fn upload_metal_experts(
    ctx: &MetalContext,
    triples: Vec<(Vec<u16>, Vec<u16>, Vec<u16>)>,
    hidden: usize,
    inter: usize,
    mode: DenseQuantMode,
) -> Result<MetalExperts, RuntimeError> {
    let ne = triples.len();
    let eff_gu = effective_quant_mode(mode, hidden);
    let eff_dn = effective_quant_mode(mode, inter);
    let use_fp8 = eff_gu == DenseQuantMode::Fp8 && eff_dn == DenseQuantMode::Fp8;
    let use_nvfp4 = matches!(eff_gu, DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad)
        && matches!(eff_dn, DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad);

    if !use_fp8 && !use_nvfp4 {
        let mut gu_all = Vec::with_capacity(ne * 2 * inter * hidden);
        let mut dn_all = Vec::with_capacity(ne * hidden * inter);
        for (g, u, d) in triples {
            gu_all.extend_from_slice(&g);
            gu_all.extend_from_slice(&u);
            dn_all.extend_from_slice(&d);
        }
        return Ok(MetalExperts::Bf16 {
            gate_up_w: ctx.upload_pod(&gu_all)?,
            down_w: ctx.upload_pod(&dn_all)?,
        });
    }

    if use_fp8 {
        let mut gu_w = Vec::with_capacity(ne * 2 * inter * hidden);
        let mut gu_s = Vec::with_capacity(ne * 2 * inter);
        let mut dn_w = Vec::with_capacity(ne * hidden * inter);
        let mut dn_s = Vec::with_capacity(ne * hidden);
        for (g, u, d) in triples {
            let (gw, gs) = quantize_bf16_to_fp8_host(&g, inter, hidden);
            let (uw, us) = quantize_bf16_to_fp8_host(&u, inter, hidden);
            let (dw, ds) = quantize_bf16_to_fp8_host(&d, hidden, inter);
            gu_w.extend_from_slice(&gw);
            gu_w.extend_from_slice(&uw);
            gu_s.extend_from_slice(&gs);
            gu_s.extend_from_slice(&us);
            dn_w.extend_from_slice(&dw);
            dn_s.extend_from_slice(&ds);
        }
        return Ok(MetalExperts::Fp8 {
            gate_up_w: ctx.upload_bytes(&gu_w)?,
            gate_up_scales: ctx.upload_pod(&gu_s)?,
            down_w: ctx.upload_bytes(&dn_w)?,
            down_scales: ctx.upload_pod(&dn_s)?,
        });
    }

    let mut gu_p = Vec::with_capacity(ne * 2 * inter * (hidden / 2));
    let mut gu_s = Vec::with_capacity(ne * 2 * inter * (hidden / 16));
    let mut g_s2 = Vec::with_capacity(ne);
    let mut u_s2 = Vec::with_capacity(ne);
    let mut dn_p = Vec::with_capacity(ne * hidden * (inter / 2));
    let mut dn_s = Vec::with_capacity(ne * hidden * (inter / 16));
    let mut dn_s2 = Vec::with_capacity(ne);

    for (g, u, d) in triples {
        let (gp, gs, gs2) = quantize_bf16_to_nvfp4_host(&g, inter, hidden, false);
        let (up_p, up_s, us2) = quantize_bf16_to_nvfp4_host(&u, inter, hidden, false);
        let (dp, ds, ds2) = quantize_bf16_to_nvfp4_host(&d, hidden, inter, false);
        gu_p.extend_from_slice(&gp);
        gu_p.extend_from_slice(&up_p);
        gu_s.extend_from_slice(&gs);
        gu_s.extend_from_slice(&up_s);
        g_s2.push(gs2);
        u_s2.push(us2);
        dn_p.extend_from_slice(&dp);
        dn_s.extend_from_slice(&ds);
        dn_s2.push(ds2);
    }

    Ok(MetalExperts::Nvfp4 {
        gate_up_packed: ctx.upload_bytes(&gu_p)?,
        gate_up_scales: ctx.upload_bytes(&gu_s)?,
        gate_scale2: ctx.upload_pod(&g_s2)?,
        up_scale2: ctx.upload_pod(&u_s2)?,
        down_packed: ctx.upload_bytes(&dn_p)?,
        down_scales: ctx.upload_bytes(&dn_s)?,
        down_scale2: ctx.upload_pod(&dn_s2)?,
    })
}

pub(crate) fn try_upload_metal_experts_raw_exl3(
    ctx: &MetalContext,
    source: &dyn TensorSource,
    layer: usize,
    ne: usize,
    hidden: usize,
    inter: usize,
) -> Result<Option<MetalExperts>, RuntimeError> {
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
        if let Some((_, DecodedMatrix::RawExl3 { k_bits, cb_id, .. })) =
            try_decode_exl3_matrix(source, name)?
            && (2..=8).contains(&k_bits)
            && cb_id <= 2
        {
            matched_idx = Some(idx);
            break;
        }
    }
    let Some(pat_idx) = matched_idx else {
        return Ok(None);
    };

    let mut gate_trellis = Vec::new();
    let mut gate_suh = Vec::new();
    let mut gate_svh = Vec::new();
    let mut up_trellis = Vec::new();
    let mut up_suh = Vec::new();
    let mut up_svh = Vec::new();
    let mut down_trellis = Vec::new();
    let mut down_suh = Vec::new();
    let mut down_svh = Vec::new();
    let mut spec_ref: Option<(u32, u32, u32, u32, u32, u32)> = None;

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

        if validate_exl3_dims(gr, gc, gkb, gcb).is_err()
            || validate_exl3_dims(ur, uc, ukb, ucb).is_err()
            || validate_exl3_dims(dr, dc, dkb, dcb).is_err()
            || gr != inter
            || gc != hidden
            || ur != inter
            || uc != hidden
            || dr != hidden
            || dc != inter
        {
            return Ok(None);
        }
        let gu_tr_bytes = (hidden * inter * gkb as usize) / 8;
        let up_tr_bytes = (hidden * inter * ukb as usize) / 8;
        let dn_tr_bytes = (inter * hidden * dkb as usize) / 8;
        if gtr.len() != gu_tr_bytes || utr.len() != up_tr_bytes || dtr.len() != dn_tr_bytes {
            return Ok(None);
        }
        let cur_spec = (gkb, gcb, ukb, ucb, dkb, dcb);
        if let Some(prev) = spec_ref {
            if prev != cur_spec {
                return Ok(None);
            }
        } else {
            spec_ref = Some(cur_spec);
            gate_trellis.reserve(ne * gu_tr_bytes);
            gate_suh.reserve(ne * hidden * 2);
            gate_svh.reserve(ne * inter * 2);
            up_trellis.reserve(ne * up_tr_bytes);
            up_suh.reserve(ne * hidden * 2);
            up_svh.reserve(ne * inter * 2);
            down_trellis.reserve(ne * dn_tr_bytes);
            down_suh.reserve(ne * inter * 2);
            down_svh.reserve(ne * hidden * 2);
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

    let (gate_k_bits, gate_cb_id, up_k_bits, up_cb_id, down_k_bits, down_cb_id) =
        spec_ref.unwrap_or((4, 2, 4, 2, 4, 2));
    Ok(Some(MetalExperts::Exl3 {
        gate_trellis: ctx.upload_bytes(&gate_trellis)?,
        gate_suh: ctx.upload_bytes(&gate_suh)?,
        gate_svh: ctx.upload_bytes(&gate_svh)?,
        up_trellis: ctx.upload_bytes(&up_trellis)?,
        up_suh: ctx.upload_bytes(&up_suh)?,
        up_svh: ctx.upload_bytes(&up_svh)?,
        down_trellis: ctx.upload_bytes(&down_trellis)?,
        down_suh: ctx.upload_bytes(&down_suh)?,
        down_svh: ctx.upload_bytes(&down_svh)?,
        gate_k_bits,
        gate_cb_id,
        up_k_bits,
        up_cb_id,
        down_k_bits,
        down_cb_id,
    }))
}

fn decoded_matrix_gguf_expert_raw(
    mat: &DecodedMatrix,
    expected_cols: usize,
) -> Option<(MetalGgufExpertFormat, &[u8])> {
    if mat.cols() != expected_cols {
        return None;
    }
    let (fmt, bytes) = match mat {
        DecodedMatrix::RawQ4K { bytes, .. } => (MetalGgufExpertFormat::Q4K, bytes.as_slice()),
        DecodedMatrix::RawQ5K { bytes, .. } => (MetalGgufExpertFormat::Q5K, bytes.as_slice()),
        DecodedMatrix::RawQ6K { bytes, .. } => (MetalGgufExpertFormat::Q6K, bytes.as_slice()),
        DecodedMatrix::RawQ8_0 { bytes, .. } => (MetalGgufExpertFormat::Q8_0, bytes.as_slice()),
        DecodedMatrix::RawIq4Xs { bytes, .. } => (MetalGgufExpertFormat::Iq4Xs, bytes.as_slice()),
        DecodedMatrix::RawIq4Nl { bytes, .. } => (MetalGgufExpertFormat::Iq4Nl, bytes.as_slice()),
        _ => return None,
    };
    if expected_cols < fmt.block_elems() || !expected_cols.is_multiple_of(fmt.block_elems()) {
        return None;
    }
    let expect_bytes = mat.rows() * fmt.row_bytes(expected_cols);
    (bytes.len() == expect_bytes).then_some((fmt, bytes))
}

fn has_raw_gguf_expert_tensor(source: &dyn TensorSource, names: &[String]) -> bool {
    names.iter().any(|name| {
        source.tensor_meta(name).is_some_and(|meta| {
            matches!(
                meta.ggml_type,
                Some(
                    GgmlType::Q4_K
                        | GgmlType::Q5_K
                        | GgmlType::Q6_K
                        | GgmlType::Q8_0
                        | GgmlType::IQ4_XS
                        | GgmlType::IQ4_NL
                )
            )
        })
    })
}

pub(crate) struct MetalShardPool {
    enabled: bool,
    shards: Mutex<HashMap<usize, Option<MetalBuffer>>>,
}

impl MetalShardPool {
    pub(crate) fn new() -> Self {
        let enabled = !matches!(
            std::env::var("DANLU_METAL_ZERO_COPY")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "OFF")
        );
        Self {
            enabled,
            shards: Mutex::new(HashMap::new()),
        }
    }

    pub(crate) fn slice_ref(
        &self,
        ctx: &MetalContext,
        mapped: &MappedTensorRef,
        min_align: usize,
    ) -> Option<MetalBuffer> {
        if !self.enabled || mapped.byte_len == 0 || !mapped.byte_offset.is_multiple_of(min_align) {
            return None;
        }
        let key = mapped.mmap.as_ptr() as usize;
        let mut map = self.shards.lock().ok()?;
        if let Some(cached) = map.get(&key) {
            return cached
                .as_ref()?
                .slice(mapped.byte_offset, mapped.byte_len)
                .ok();
        }
        let wrapped = ctx.wrap_mmap_no_copy(std::sync::Arc::clone(&mapped.mmap)).ok();
        let sliced = wrapped
            .as_ref()
            .and_then(|whole| whole.slice(mapped.byte_offset, mapped.byte_len).ok());
        map.insert(key, wrapped);
        sliced
    }
}

fn try_slice_bf16_or_upload(
    ctx: &MetalContext,
    pool: &MetalShardPool,
    source: &dyn TensorSource,
    name: &str,
    expected_elems: usize,
    min_align: usize,
) -> Result<Option<MetalBuffer>, RuntimeError> {
    let Some(meta) = source.tensor_meta(name) else {
        return Ok(None);
    };
    if meta.dtype == Some(DType::Bf16)
        && let Some(mref) = source.mapped_tensor_ref(name)
        && mref.byte_len == expected_elems * 2
        && let Some(buf) = pool.slice_ref(ctx, &mref, min_align)
    {
        return Ok(Some(buf));
    }
    let raw = source.read_tensor_cow(name)?;
    let bf16_vec = tensor_bytes_to_bf16_vec(meta, &raw)?;
    if bf16_vec.len() != expected_elems {
        return Ok(None);
    }
    Ok(Some(ctx.upload_pod(&bf16_vec)?))
}

fn try_load_metal_linear_zero_copy(
    source: &dyn TensorSource,
    candidates: &[String],
    ctx: &MetalContext,
    pool: &MetalShardPool,
    mode: DenseQuantMode,
    allow_native_gguf: bool,
    forbid_rows: Option<usize>,
) -> Result<Option<MetalLinear>, RuntimeError> {
    if !pool.enabled {
        return Ok(None);
    }
    for name in candidates {
        let Some(meta) = source.tensor_meta(name) else {
            continue;
        };
        if allow_native_gguf
            && meta.dtype == Some(DType::U32)
            && let Some(stem) = name.strip_suffix(".weight")
        {
            let scales_name = format!("{stem}.scales");
            let biases_name = format!("{stem}.biases");
            if let (Some(smeta), Some(bmeta), Some(w_ref)) = (
                source.tensor_meta(&scales_name),
                source.tensor_meta(&biases_name),
                source.mapped_tensor_ref(name),
            ) {
                let (rows, packed_cols) = infer_mlx_rows_last_col(meta)?;
                let (s_rows, num_groups) = infer_mlx_rows_last_col(smeta)?;
                let (b_rows, b_groups) = infer_mlx_rows_last_col(bmeta)?;
                if forbid_rows == Some(rows) {
                    return Ok(None);
                }
                if rows > 0
                    && packed_cols > 0
                    && num_groups > 0
                    && s_rows == rows
                    && b_rows == rows
                    && b_groups == num_groups
                    && w_ref.byte_len == rows * packed_cols * 4
                    && let Some((bits, group_size, cols)) =
                        resolve_mlx_bits_and_group(packed_cols, num_groups, source.model_config())
                    && matches!(bits, 2 | 3 | 4 | 6 | 8)
                    && matches!(group_size, 32 | 64 | 128)
                    && cols.is_multiple_of(group_size)
                    && let Some(w_buf) = pool.slice_ref(ctx, &w_ref, 8)
                {
                    let sb_elems = rows * num_groups;
                    if let (Some(s_buf), Some(b_buf)) = (
                        try_slice_bf16_or_upload(ctx, pool, source, &scales_name, sb_elems, 8)?,
                        try_slice_bf16_or_upload(ctx, pool, source, &biases_name, sb_elems, 8)?,
                    ) {
                        return Ok(Some(MetalLinear::MlxAffine {
                            w: w_buf,
                            scales: s_buf,
                            biases: b_buf,
                            rows: rows as u32,
                            cols: cols as u32,
                            bits: bits as u32,
                            group_size: group_size as u32,
                        }));
                    }
                }
            }
            return Ok(None);
        }

        let Some(mref) = source.mapped_tensor_ref(name) else {
            return Ok(None);
        };
        let Ok((rows, cols)) = infer_rows_cols(meta) else {
            return Ok(None);
        };
        if forbid_rows == Some(rows) {
            return Ok(None);
        }
        if allow_native_gguf {
            match meta.ggml_type {
                Some(GgmlType::Q4_K)
                    if cols >= 256
                        && cols.is_multiple_of(256)
                        && mref.byte_len == rows * (cols / 256) * 144 =>
                {
                    if let Some(w) = pool.slice_ref(ctx, &mref, 16) {
                        return Ok(Some(MetalLinear::Q4K {
                            w,
                            rows: rows as u32,
                            cols: cols as u32,
                        }));
                    }
                }
                Some(GgmlType::IQ4_XS)
                    if cols >= 256
                        && cols.is_multiple_of(256)
                        && mref.byte_len == rows * (cols / 256) * 136 =>
                {
                    if let Some(w) = pool.slice_ref(ctx, &mref, 16) {
                        return Ok(Some(MetalLinear::Iq4Xs {
                            w,
                            rows: rows as u32,
                            cols: cols as u32,
                        }));
                    }
                }
                Some(GgmlType::Q5_K)
                    if cols >= 256
                        && cols.is_multiple_of(256)
                        && mref.byte_len == rows * (cols / 256) * 176 =>
                {
                    if let Some(w) = pool.slice_ref(ctx, &mref, 16) {
                        return Ok(Some(MetalLinear::Q5K {
                            w,
                            rows: rows as u32,
                            cols: cols as u32,
                        }));
                    }
                }
                Some(GgmlType::Q6_K)
                    if cols >= 256
                        && cols.is_multiple_of(256)
                        && mref.byte_len == rows * (cols / 256) * 210 =>
                {
                    if let Some(w) = pool.slice_ref(ctx, &mref, 16) {
                        return Ok(Some(MetalLinear::Q6K {
                            w,
                            rows: rows as u32,
                            cols: cols as u32,
                        }));
                    }
                }
                Some(GgmlType::IQ4_NL)
                    if cols >= 32
                        && cols.is_multiple_of(32)
                        && mref.byte_len == rows * (cols / 32) * 18 =>
                {
                    if let Some(w) = pool.slice_ref(ctx, &mref, 16) {
                        return Ok(Some(MetalLinear::Iq4Nl {
                            w,
                            rows: rows as u32,
                            cols: cols as u32,
                        }));
                    }
                }
                Some(GgmlType::Q8_0)
                    if cols >= 32
                        && cols.is_multiple_of(32)
                        && mref.byte_len == rows * (cols / 32) * 34 =>
                {
                    if let Some(w) = pool.slice_ref(ctx, &mref, 16) {
                        return Ok(Some(MetalLinear::Q8_0 {
                            w,
                            rows: rows as u32,
                            cols: cols as u32,
                        }));
                    }
                }
                _ => {}
            }
        }
        let eff = effective_quant_mode(mode, cols);
        if eff == DenseQuantMode::Bf16
            && (meta.dtype == Some(DType::Bf16) || meta.ggml_type == Some(GgmlType::BF16))
            && mref.byte_len == rows * cols * 2
            && let Some(w) = pool.slice_ref(ctx, &mref, 16)
        {
            return Ok(Some(MetalLinear::Bf16 {
                w,
                rows: rows as u32,
                cols: cols as u32,
            }));
        }
        return Ok(None);
    }
    Ok(None)
}

fn try_load_metal_gated_pair_zero_copy(
    source: &dyn TensorSource,
    gate_candidates: &[String],
    up_candidates: &[String],
    ctx: &MetalContext,
    pool: &MetalShardPool,
    mode: DenseQuantMode,
    allow_native_gguf: bool,
) -> Result<Option<MetalGatedPair>, RuntimeError> {
    if !pool.enabled || !allow_native_gguf {
        return Ok(None);
    }
    let Some(gate) =
        try_load_metal_linear_zero_copy(source, gate_candidates, ctx, pool, mode, true, None)?
    else {
        return Ok(None);
    };
    let Some(up) =
        try_load_metal_linear_zero_copy(source, up_candidates, ctx, pool, mode, true, None)?
    else {
        return Ok(None);
    };
    match (gate, up) {
        (
            MetalLinear::MlxAffine {
                w: w_gate,
                scales: scales_gate,
                biases: biases_gate,
                rows: gr,
                cols: gc,
                bits: gb,
                group_size: gg,
            },
            MetalLinear::MlxAffine {
                w: w_up,
                scales: scales_up,
                biases: biases_up,
                rows: ur,
                cols: uc,
                bits: ub,
                group_size: ug,
            },
        ) if gr == ur && gc == uc && gb == ub && gg == ug => Ok(Some(MetalGatedPair::MlxAffine {
            w_gate,
            scales_gate,
            biases_gate,
            w_up,
            scales_up,
            biases_up,
            inter: gr,
            cols: gc,
            bits: gb,
            group_size: gg,
        })),
        (
            MetalLinear::Q4K {
                w: w_gate,
                rows: gr,
                cols: gc,
            },
            MetalLinear::Q4K {
                w: w_up,
                rows: ur,
                cols: uc,
            },
        ) if gr == ur && gc == uc && gr < 32768 => Ok(Some(MetalGatedPair::Q4K {
            w_gate,
            w_up,
            inter: gr,
            cols: gc,
        })),
        (
            MetalLinear::Q5K {
                w: w_gate,
                rows: gr,
                cols: gc,
            },
            MetalLinear::Q5K {
                w: w_up,
                rows: ur,
                cols: uc,
            },
        ) if gr == ur && gc == uc && gr < 32768 => Ok(Some(MetalGatedPair::Q5K {
            w_gate,
            w_up,
            inter: gr,
            cols: gc,
        })),
        (
            MetalLinear::Q6K {
                w: w_gate,
                rows: gr,
                cols: gc,
            },
            MetalLinear::Q6K {
                w: w_up,
                rows: ur,
                cols: uc,
            },
        ) if gr == ur && gc == uc && gr < 32768 => Ok(Some(MetalGatedPair::Q6K {
            w_gate,
            w_up,
            inter: gr,
            cols: gc,
        })),
        (
            MetalLinear::Q8_0 {
                w: w_gate,
                rows: gr,
                cols: gc,
            },
            MetalLinear::Q8_0 {
                w: w_up,
                rows: ur,
                cols: uc,
            },
        ) if gr == ur && gc == uc && gr < 32768 => Ok(Some(MetalGatedPair::Q8_0 {
            w_gate,
            w_up,
            inter: gr,
            cols: gc,
        })),
        (
            MetalLinear::Iq4Xs {
                w: w_gate,
                rows: gr,
                cols: gc,
            },
            MetalLinear::Iq4Xs {
                w: w_up,
                rows: ur,
                cols: uc,
            },
        ) if gr == ur && gc == uc && gr < 32768 => Ok(Some(MetalGatedPair::Iq4Xs {
            w_gate,
            w_up,
            inter: gr,
            cols: gc,
        })),
        (
            MetalLinear::Iq4Nl {
                w: w_gate,
                rows: gr,
                cols: gc,
            },
            MetalLinear::Iq4Nl {
                w: w_up,
                rows: ur,
                cols: uc,
            },
        ) if gr == ur && gc == uc && gr < 32768 => Ok(Some(MetalGatedPair::Iq4Nl {
            w_gate,
            w_up,
            inter: gr,
            cols: gc,
        })),
        _ => Ok(None),
    }
}

fn ggml_type_to_expert_format(gt: GgmlType) -> Option<MetalGgufExpertFormat> {
    match gt {
        GgmlType::Q4_K => Some(MetalGgufExpertFormat::Q4K),
        GgmlType::Q5_K => Some(MetalGgufExpertFormat::Q5K),
        GgmlType::Q6_K => Some(MetalGgufExpertFormat::Q6K),
        GgmlType::Q8_0 => Some(MetalGgufExpertFormat::Q8_0),
        GgmlType::IQ4_XS => Some(MetalGgufExpertFormat::Iq4Xs),
        GgmlType::IQ4_NL => Some(MetalGgufExpertFormat::Iq4Nl),
        _ => None,
    }
}

pub(crate) fn try_upload_metal_experts_raw_gguf(
    ctx: &MetalContext,
    pool: Option<&MetalShardPool>,
    source: &dyn TensorSource,
    layer: usize,
    ne: usize,
    hidden: usize,
    inter: usize,
) -> Result<Option<MetalExperts>, RuntimeError> {
    if ne == 0 || hidden == 0 || inter == 0 {
        return Ok(None);
    }

    let fused_gu_name = format!("blk.{layer}.ffn_gate_up_exps.weight");
    let fused_dn_name = format!("blk.{layer}.ffn_down_exps.weight");
    if let (Some(pool), Some(gu_meta), Some(dn_meta), Some(gu_ref), Some(dn_ref)) = (
        pool,
        source.tensor_meta(&fused_gu_name),
        source.tensor_meta(&fused_dn_name),
        source.mapped_tensor_ref(&fused_gu_name),
        source.mapped_tensor_ref(&fused_dn_name),
    ) && let (Some(gate_up_fmt), Some(down_fmt)) = (
        gu_meta.ggml_type.and_then(ggml_type_to_expert_format),
        dn_meta.ggml_type.and_then(ggml_type_to_expert_format),
    ) && hidden >= gate_up_fmt.block_elems()
        && hidden.is_multiple_of(gate_up_fmt.block_elems())
        && inter >= down_fmt.block_elems()
        && inter.is_multiple_of(down_fmt.block_elems())
        && gu_ref.byte_len == ne * 2 * inter * gate_up_fmt.row_bytes(hidden)
        && dn_ref.byte_len == ne * hidden * down_fmt.row_bytes(inter)
        && let (Some(gate_up_w), Some(down_w)) = (
            pool.slice_ref(ctx, &gu_ref, 16),
            pool.slice_ref(ctx, &dn_ref, 16),
        )
    {
        return Ok(Some(MetalExperts::Gguf {
            gate_up_w,
            gate_up_fmt,
            down_w,
            down_fmt,
        }));
    }
    if has_raw_gguf_expert_tensor(source, std::slice::from_ref(&fused_gu_name))
        && has_raw_gguf_expert_tensor(source, std::slice::from_ref(&fused_dn_name))
        && let Some((_, gu_all)) = try_load_matrix_candidates(source, &[fused_gu_name])?
        && let Some((_, dn_all)) =
            try_load_matrix_candidates(source, std::slice::from_ref(&fused_dn_name))?
    {
        if gu_all.rows() == ne * 2 * inter
            && dn_all.rows() == ne * hidden
            && let Some((gate_up_fmt, gu_bytes)) = decoded_matrix_gguf_expert_raw(&gu_all, hidden)
            && let Some((down_fmt, dn_bytes)) = decoded_matrix_gguf_expert_raw(&dn_all, inter)
        {
            return Ok(Some(MetalExperts::Gguf {
                gate_up_w: ctx.upload_bytes(gu_bytes)?,
                gate_up_fmt,
                down_w: ctx.upload_bytes(dn_bytes)?,
                down_fmt,
            }));
        }
        return Ok(None);
    }

    let gate_exps_name = format!("blk.{layer}.ffn_gate_exps.weight");
    let up_exps_name = format!("blk.{layer}.ffn_up_exps.weight");
    if has_raw_gguf_expert_tensor(source, std::slice::from_ref(&gate_exps_name))
        && has_raw_gguf_expert_tensor(source, std::slice::from_ref(&up_exps_name))
        && has_raw_gguf_expert_tensor(source, std::slice::from_ref(&fused_dn_name))
        && let Some((_, g_all)) = try_load_matrix_candidates(source, &[gate_exps_name])?
        && let Some((_, u_all)) = try_load_matrix_candidates(source, &[up_exps_name])?
        && let Some((_, d_all)) = try_load_matrix_candidates(source, &[fused_dn_name])?
    {
        if g_all.rows() == ne * inter
            && u_all.rows() == ne * inter
            && d_all.rows() == ne * hidden
            && let Some((gate_fmt, g_bytes)) = decoded_matrix_gguf_expert_raw(&g_all, hidden)
            && let Some((up_fmt, u_bytes)) = decoded_matrix_gguf_expert_raw(&u_all, hidden)
            && let Some((down_fmt, d_bytes)) = decoded_matrix_gguf_expert_raw(&d_all, inter)
            && gate_fmt == up_fmt
        {
            let exp_half = inter * gate_fmt.row_bytes(hidden);
            let mut gu_bytes = Vec::with_capacity(ne * 2 * exp_half);
            for e in 0..ne {
                let s = e * exp_half;
                gu_bytes.extend_from_slice(&g_bytes[s..s + exp_half]);
                gu_bytes.extend_from_slice(&u_bytes[s..s + exp_half]);
            }
            return Ok(Some(MetalExperts::Gguf {
                gate_up_w: ctx.upload_bytes(&gu_bytes)?,
                gate_up_fmt: gate_fmt,
                down_w: ctx.upload_bytes(d_bytes)?,
                down_fmt,
            }));
        }
        return Ok(None);
    }

    let e0_gate_names = layer_candidates(
        layer,
        &["ffn_gate.0.weight"],
        &[
            "mlp.experts.0.gate_proj.weight",
            "block_sparse_moe.experts.0.w1.weight",
            "experts.0.gate_proj.weight",
        ],
    );
    if has_raw_gguf_expert_tensor(source, &e0_gate_names)
        && try_load_matrix_candidates(source, &e0_gate_names)?.is_some()
    {
        let mut gu_bytes = Vec::new();
        let mut dn_bytes = Vec::new();
        let mut fmt_pair: Option<(MetalGgufExpertFormat, MetalGgufExpertFormat)> = None;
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
            if ge.rows() != inter || ue.rows() != inter || de.rows() != hidden {
                return Ok(None);
            }
            let (Some((gf, gb)), Some((uf, ub)), Some((df, db))) = (
                decoded_matrix_gguf_expert_raw(&ge, hidden),
                decoded_matrix_gguf_expert_raw(&ue, hidden),
                decoded_matrix_gguf_expert_raw(&de, inter),
            ) else {
                return Ok(None);
            };
            if gf != uf {
                return Ok(None);
            }
            match fmt_pair {
                Some((eg, ed)) if eg != gf || ed != df => return Ok(None),
                None => {
                    fmt_pair = Some((gf, df));
                    gu_bytes.reserve(ne * (gb.len() + ub.len()));
                    dn_bytes.reserve(ne * db.len());
                }
                _ => {}
            }
            gu_bytes.extend_from_slice(gb);
            gu_bytes.extend_from_slice(ub);
            dn_bytes.extend_from_slice(db);
        }
        if let Some((gate_up_fmt, down_fmt)) = fmt_pair {
            return Ok(Some(MetalExperts::Gguf {
                gate_up_w: ctx.upload_bytes(&gu_bytes)?,
                gate_up_fmt,
                down_w: ctx.upload_bytes(&dn_bytes)?,
                down_fmt,
            }));
        }
    }

    Ok(None)
}

type MetalExpertTriple = (Vec<u16>, Vec<u16>, Vec<u16>);

fn load_expert_triples_metal(
    ctx: &MetalContext,
    kernels: &MetalKernels,
    source: &dyn TensorSource,
    layer: usize,
    ne: usize,
    hidden: usize,
    inter: usize,
) -> Result<Vec<MetalExpertTriple>, RuntimeError> {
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
            let g_bf16 = materialize_matrix_bf16_if_exl3(ctx, kernels, ge)?.into_bf16();
            let u_bf16 = materialize_matrix_bf16_if_exl3(ctx, kernels, ue)?.into_bf16();
            let d_bf16 = materialize_matrix_bf16_if_exl3(ctx, kernels, de)?.into_bf16();
            out.push((g_bf16, u_bf16, d_bf16));
        }
        return Ok(out);
    }
    let fused_gguf = format!("blk.{layer}.ffn_gate_up_exps.weight");
    if let Some((_, gu_all)) = try_load_matrix_candidates(source, &[fused_gguf])? {
        let (_, d_all) = load_matrix_candidates(
            source,
            &[format!("blk.{layer}.ffn_down_exps.weight")],
        )?;
        let mut out = Vec::with_capacity(ne);
        for e in 0..ne {
            let gu_e = gu_all.slice_rows(e * 2 * inter, 2 * inter)?;
            let g = gu_e.slice_rows(0, inter)?.into_bf16();
            let u = gu_e.slice_rows(inter, inter)?.into_bf16();
            let d = d_all.slice_rows(e * hidden, hidden)?.into_bf16();
            out.push((g, u, d));
        }
        return Ok(out);
    }
    load_expert_triples(source, layer, ne, hidden, inter)
}

struct LayerQuantEnv<'a> {
    ctx: &'a MetalContext,
    pool: &'a MetalShardPool,
    kernels: &'a MetalKernels,
    source: &'a dyn TensorSource,
    cfg: &'a ModelConfig,
    smart_policy: Option<&'a SmartQuantPolicy>,
    mode: DenseQuantMode,
    ffn_mode: DenseQuantMode,
    preserve_native_gguf: bool,
    layer: usize,
    num_layers: usize,
    hidden: usize,
    max_ffn_cols: &'a mut usize,
}

impl LayerQuantEnv<'_> {
    fn select_ffn_mode(&self, tensor_name: &str) -> DenseQuantMode {
        match self.smart_policy {
            Some(policy) => resolve_smart_tensor_mode(
                policy,
                tensor_name,
                Some(self.layer),
                self.num_layers,
                self.mode,
            ),
            None => self.ffn_mode,
        }
    }
}

fn load_dense_ffn_metal(
    env: &mut LayerQuantEnv<'_>,
) -> Result<(MetalGatedPair, MetalLinear), RuntimeError> {
    let l = env.layer;
    let gu_mode = env.select_ffn_mode("ffn_gate.weight");
    let dn_mode_init = env.select_ffn_mode("ffn_down.weight");
    let gate_cands = layer_candidates(l, &["ffn_gate.weight"], &["mlp.gate_proj.weight"]);
    let up_cands = layer_candidates(l, &["ffn_up.weight"], &["mlp.up_proj.weight"]);
    let dn_cands = layer_candidates(l, &["ffn_down.weight"], &["mlp.down_proj.weight"]);

    let gate_up = if let Some(zc) = try_load_metal_gated_pair_zero_copy(
        env.source,
        &gate_cands,
        &up_cands,
        env.ctx,
        env.pool,
        gu_mode,
        env.preserve_native_gguf,
    )? {
        zc
    } else {
        let (gate_mat, up_mat) =
            if let Some((_, gm)) = try_load_matrix_candidates(env.source, &gate_cands)? {
                let (_, um) = load_matrix_candidates(env.source, &up_cands)?;
                (gm, um)
            } else {
                let (_, fused_raw) = load_matrix_candidates(
                    env.source,
                    &layer_candidates(l, &["ffn_gate_up.weight"], &["mlp.gate_up_proj.weight"]),
                )?;
                let fused = materialize_matrix_bf16_if_exl3(env.ctx, env.kernels, fused_raw)?;
                let half = fused.rows() / 2;
                (fused.slice_rows(0, half)?, fused.slice_rows(half, half)?)
            };
        upload_metal_gated_pair_with_gguf(
            env.ctx,
            env.kernels,
            gate_mat,
            up_mat,
            gu_mode,
            env.preserve_native_gguf,
        )?
    };

    let needs_spike_check =
        env.smart_policy.is_some() && l < 8 && dn_mode_init != DenseQuantMode::Bf16;
    let down = if !needs_spike_check
        && let Some(zc) = try_load_metal_linear_zero_copy(
            env.source,
            &dn_cands,
            env.ctx,
            env.pool,
            dn_mode_init,
            env.preserve_native_gguf,
            None,
        )? {
        zc
    } else {
        let (_, dn_mat) = load_matrix_candidates(env.source, &dn_cands)?;
        let mut dn_mode = dn_mode_init;
        if needs_spike_check && matrix_has_super_weight_spike(&dn_mat, 24.0) {
            dn_mode = DenseQuantMode::Bf16;
        }
        upload_metal_linear_with_gguf(
            env.ctx,
            env.kernels,
            dn_mat,
            dn_mode,
            true,
            env.preserve_native_gguf,
        )?
    };
    *env.max_ffn_cols = (*env.max_ffn_cols).max(down.cols() as usize);
    Ok((gate_up, down))
}

fn load_moe_ffn_metal(
    env: &mut LayerQuantEnv<'_>,
    moe: &MoeConfig,
) -> Result<MetalMoeWeights, RuntimeError> {
    let l = env.layer;
    let ne = moe.num_experts as usize;
    let moe_inter = moe.moe_intermediate_size as usize;
    let (_, router_mat) = load_matrix_candidates(
        env.source,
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
    let router_w = upload_metal_linear_with_gguf(
        env.ctx,
        env.kernels,
        router_mat,
        DenseQuantMode::Bf16,
        false,
        false,
    )?;

    let exp_mode = env.select_ffn_mode("ffn_gate_exps.weight");
    let experts = if let Some(exl3_exp) = try_upload_metal_experts_raw_exl3(
        env.ctx,
        env.source,
        l,
        ne,
        env.hidden,
        moe_inter,
    )? {
        exl3_exp
    } else if env.preserve_native_gguf
        && let Some(gguf_exp) = try_upload_metal_experts_raw_gguf(
            env.ctx,
            Some(env.pool),
            env.source,
            l,
            ne,
            env.hidden,
            moe_inter,
        )?
    {
        gguf_exp
    } else {
        let triples = load_expert_triples_metal(
            env.ctx,
            env.kernels,
            env.source,
            l,
            ne,
            env.hidden,
            moe_inter,
        )?;
        upload_metal_experts(env.ctx, triples, env.hidden, moe_inter, exp_mode)?
    };

    let shared_mats = if let Some((_, sg)) = try_load_matrix_candidates(
        env.source,
        &layer_candidates(
            l,
            &["ffn_gate_shexp.weight"],
            &["mlp.shared_expert.gate_proj.weight"],
        ),
    )? {
        let (_, su) = load_matrix_candidates(
            env.source,
            &layer_candidates(
                l,
                &["ffn_up_shexp.weight"],
                &["mlp.shared_expert.up_proj.weight"],
            ),
        )?;
        let (_, sd) = load_matrix_candidates(
            env.source,
            &layer_candidates(
                l,
                &["ffn_down_shexp.weight"],
                &["mlp.shared_expert.down_proj.weight"],
            ),
        )?;
        Some(("ffn_gate_shexp.weight", "ffn_down_shexp.weight", sg, su, sd))
    } else if !env.cfg.parallel_dense_and_moe
        && let Some((_, sg)) = try_load_matrix_candidates(
            env.source,
            &layer_candidates(l, &["ffn_gate.weight"], &["mlp.gate_proj.weight"]),
        )?
    {
        let (_, su) = load_matrix_candidates(
            env.source,
            &layer_candidates(l, &["ffn_up.weight"], &["mlp.up_proj.weight"]),
        )?;
        let (_, sd) = load_matrix_candidates(
            env.source,
            &layer_candidates(l, &["ffn_down.weight"], &["mlp.down_proj.weight"]),
        )?;
        Some(("ffn_gate.weight", "ffn_down.weight", sg, su, sd))
    } else {
        None
    };
    let (shared_gate_up, shared_down) = match shared_mats {
        Some((sg_name, sd_name, sg, su, sd)) => {
            let sg_mode = env.select_ffn_mode(sg_name);
            let mut sd_mode = env.select_ffn_mode(sd_name);
            if env.smart_policy.is_some()
                && l < 8
                && sd_mode != DenseQuantMode::Bf16
                && matrix_has_super_weight_spike(&sd, 24.0)
            {
                sd_mode = DenseQuantMode::Bf16;
            }
            (
                Some(upload_metal_gated_pair_with_gguf(
                    env.ctx,
                    env.kernels,
                    sg,
                    su,
                    sg_mode,
                    env.preserve_native_gguf,
                )?),
                Some(upload_metal_linear_with_gguf(
                    env.ctx,
                    env.kernels,
                    sd,
                    sd_mode,
                    true,
                    env.preserve_native_gguf,
                )?),
            )
        }
        None => (None, None),
    };

    let router_bias = try_load_f32_candidates(
        env.source,
        &layer_candidates(
            l,
            &["exp_probs_b.bias"],
            &[
                "mlp.gate.e_score_correction_bias",
                "gate.e_score_correction_bias",
            ],
        ),
    )?
    .map(|v| env.ctx.upload_pod(&v))
    .transpose()?;

    let add_one_off = if env.cfg.rms_norm_add_one { 1.0f32 } else { 0.0f32 };
    let router_norm_w = try_load_f32_candidates(
        env.source,
        &layer_candidates(
            l,
            &["ffn_gate_inp.scale"],
            &["router.scale", "mlp.router.scale"],
        ),
    )?
    .map(|mut v| {
        let inv_sqrt_h = 1.0f32 / (env.hidden.max(1) as f32).sqrt();
        for x in &mut v {
            *x = (*x * inv_sqrt_h) - add_one_off;
        }
        env.ctx.upload_pod(&v)
    })
    .transpose()?;

    let expert_out_scale = try_load_f32_candidates(
        env.source,
        &layer_candidates(
            l,
            &["ffn_down_exps.scale"],
            &["experts.per_expert_scale", "mlp.experts.per_expert_scale"],
        ),
    )?
    .map(|v| env.ctx.upload_pod(&v))
    .transpose()?;

    let shared_gate_w = try_load_f32_candidates(
        env.source,
        &layer_candidates(
            l,
            &["ffn_gate_inp_shexp.weight"],
            &["mlp.shared_expert_gate.weight"],
        ),
    )?
    .map(|v| crate::unified::weights::f32_slice_to_bf16_bits(&v))
    .map(|bits| env.ctx.upload_pod(&bits))
    .transpose()?;

    *env.max_ffn_cols = (*env.max_ffn_cols).max(env.hidden).max(moe_inter);

    Ok(MetalMoeWeights {
        num_experts: moe.num_experts,
        top_k: moe.num_experts_per_tok,
        expert_inter: moe.moe_intermediate_size,
        norm_topk_prob: moe.norm_topk_prob,
        sigmoid_router: env.cfg.moe_sigmoid_router,
        routed_scaling_factor: env.cfg.moe_routed_scaling_factor,
        router_w,
        router_bias,
        router_norm_w,
        expert_out_scale,
        experts,
        shared_gate_up,
        shared_down,
        shared_gate_w,
    })
}

fn transpose_head_slices_bf16(
    src: &[u16],
    n_heads: usize,
    src_rows: usize,
    src_cols: usize,
) -> Result<Vec<u16>, RuntimeError> {
    let head_elems = src_rows * src_cols;
    if src.len() != n_heads * head_elems {
        return Err(RuntimeError::InvalidArgument(format!(
            "MLA head slice len {} != {}*{}*{}",
            src.len(),
            n_heads,
            src_rows,
            src_cols
        )));
    }
    let mut dst = Vec::with_capacity(src.len());
    for h in 0..n_heads {
        dst.extend_from_slice(&transpose_bf16_rows_cols(
            &src[h * head_elems..(h + 1) * head_elems],
            src_rows,
            src_cols,
        ));
    }
    Ok(dst)
}

pub fn load_metal_unified_weights(
    source: &dyn TensorSource,
    cfg: &ModelConfig,
    ctx: &MetalContext,
    kernels: &MetalKernels,
    mode: DenseQuantMode,
    preserve_native_gguf: bool,
) -> Result<MetalUnifiedWeights, RuntimeError> {
    load_metal_unified_weights_with_policy(
        source,
        cfg,
        ctx,
        kernels,
        mode,
        preserve_native_gguf,
        None,
    )
}

pub fn load_metal_unified_weights_with_policy(
    source: &dyn TensorSource,
    cfg: &ModelConfig,
    ctx: &MetalContext,
    kernels: &MetalKernels,
    mode: DenseQuantMode,
    preserve_native_gguf: bool,
    smart_policy: Option<&SmartQuantPolicy>,
) -> Result<MetalUnifiedWeights, RuntimeError> {
    let hidden = cfg.hidden_size as usize;
    let num_layers = cfg.layer_kinds.len();
    let shard_pool = MetalShardPool::new();

    let (_, embed_mat_raw) = load_matrix_candidates(
        source,
        &[
            "token_embd.weight".into(),
            "tok_embd.weight".into(),
            "model.embed_tokens.weight".into(),
            "language_model.model.embed_tokens.weight".into(),
            "model.language_model.embed_tokens.weight".into(),
        ],
    )?;
    let embed_mat = materialize_matrix_bf16_if_exl3(ctx, kernels, embed_mat_raw)?;
    let embed_bf16_host = embed_mat.to_bf16();
    let embed_bf16 = ctx.upload_pod(&embed_bf16_host)?;

    let final_norm_vec = load_f32_candidates(
        source,
        &[
            "output_norm.weight".into(),
            "model.norm.weight".into(),
            "language_model.model.norm.weight".into(),
            "model.language_model.norm.weight".into(),
        ],
    )?;
    let final_norm = ctx.upload_pod(&final_norm_vec)?;

    let lm_mode = match smart_policy {
        Some(policy) => resolve_smart_tensor_mode(policy, "lm_head.weight", None, num_layers, mode),
        None => nvfp4_lm_head_mode(mode, num_layers, cfg.vocab_size as usize),
    };
    let lm_head_cands = [
        "output.weight".into(),
        "lm_head.weight".into(),
        "language_model.lm_head.weight".into(),
    ];
    let lm_head = if let Some(zc) = try_load_metal_linear_zero_copy(
        source,
        &lm_head_cands,
        ctx,
        &shard_pool,
        lm_mode,
        preserve_native_gguf,
        None,
    )? {
        zc
    } else {
        match try_load_matrix_candidates(source, &lm_head_cands)? {
            Some((_, mat)) => {
                if (preserve_native_gguf || lm_mode == DenseQuantMode::Bf16)
                    && let DecodedMatrix::RawExl3 {
                        rows,
                        cols,
                        k_bits,
                        cb_id,
                        trellis,
                        suh,
                        svh,
                    } = &mat
                    && validate_exl3_dims(*rows, *cols, *k_bits, *cb_id).is_ok()
                {
                    let trellis_tn =
                        transpose_exl3_trellis_tk_to_tn(trellis, *rows, *cols, *k_bits)?;
                    MetalLinear::Exl3 {
                        trellis: ctx.upload_bytes(&trellis_tn)?,
                        suh: ctx.upload_bytes(suh)?,
                        svh: ctx.upload_bytes(svh)?,
                        rows: *rows as u32,
                        cols: *cols as u32,
                        k_bits: *k_bits,
                        cb_id: *cb_id,
                    }
                } else {
                    upload_metal_linear_with_gguf(
                        ctx,
                        kernels,
                        mat,
                        lm_mode,
                        false,
                        preserve_native_gguf,
                    )?
                }
            }
            None if cfg.tie_word_embeddings
                || (embed_mat.rows() == cfg.vocab_size as usize
                    && embed_mat.cols() == cfg.hidden_size as usize) =>
            {
                upload_bf16_linear(ctx, &embed_bf16_host, embed_mat.rows(), embed_mat.cols(), lm_mode)?
            }
            None => {
                return Err(RuntimeError::MissingTensor(
                    "output.weight | lm_head.weight".into(),
                ));
            }
        }
    };

    let global_rope_freqs = try_load_f32_candidates(
        source,
        &["rope_freqs.weight".into(), "model.rope_freqs.weight".into()],
    )?;

    let mut max_ffn_cols = embed_mat.cols().max(lm_head.cols() as usize);
    let mut kv_layer_idx = 0usize;
    let mut gdn_layer_idx = 0usize;
    let mut layer_kv_slots: Vec<Option<usize>> = Vec::with_capacity(num_layers);
    let mut layer_slot_plan: Vec<(Option<usize>, usize)> = Vec::with_capacity(num_layers);
    for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
        let shared_kv_source_layer = resolve_kv_donor_layer(cfg, l);
        if matches!(kind, LayerKind::GatedDeltaNet { .. }) {
            layer_kv_slots.push(None);
            let idx = gdn_layer_idx;
            gdn_layer_idx += 1;
            layer_slot_plan.push((shared_kv_source_layer, idx));
        } else {
            let idx = shared_kv_source_layer
                .and_then(|d| layer_kv_slots.get(d).copied().flatten())
                .unwrap_or_else(|| {
                    let cur = kv_layer_idx;
                    kv_layer_idx += 1;
                    cur
                });
            layer_kv_slots.push(Some(idx));
            layer_slot_plan.push((shared_kv_source_layer, idx));
        }
    }

    let load_layer = |l: usize| -> Result<(MetalLayerWeights, usize), RuntimeError> {
        let kind = cfg.layer_kinds[l];
        let (shared_kv_source_layer, slot_idx) = layer_slot_plan[l];
        let mut layer_max_ffn_cols = 0usize;

        let attn_norm_v = load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_norm.weight"], &["input_layernorm.weight"]),
        )?;
        let attn_norm = ctx.upload_pod(&attn_norm_v)?;

        let (post_attn_norm, ffn_norm, post_ffn_norm) = if cfg.has_post_attn_norm {
            let post_attn_v = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["post_attention_norm.weight", "attn_post_norm.weight"],
                    &["post_attention_layernorm.weight"],
                ),
            )?;
            let pre_ffn_v = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["ffn_norm.weight", "pre_ffn_norm.weight"],
                    &["pre_feedforward_layernorm.weight"],
                ),
            )?;
            let post_ffn_v = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["post_ffw_norm.weight", "post_ffn_norm.weight"],
                    &["post_feedforward_layernorm.weight"],
                ),
            )?;
            (
                Some(ctx.upload_pod(&post_attn_v)?),
                ctx.upload_pod(&pre_ffn_v)?,
                Some(ctx.upload_pod(&post_ffn_v)?),
            )
        } else {
            let ffn_v = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["ffn_norm.weight", "post_attention_norm.weight"],
                    &["post_attention_layernorm.weight"],
                ),
            )?;
            (None, ctx.upload_pod(&ffn_v)?, None)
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

        let (attn_mode, ffn_mode) = nvfp4_layer_modes(mode, num_layers, l);
        let select_mode = |tensor_name: &str, fallback: DenseQuantMode| -> DenseQuantMode {
            match smart_policy {
                Some(policy) => {
                    resolve_smart_tensor_mode(policy, tensor_name, Some(l), num_layers, mode)
                }
                None => fallback,
            }
        };

        let mixer = if matches!(kind, LayerKind::GatedDeltaNet { .. }) {
            let shape = GdnLayerShape::from_layer_kind(l, kind).ok_or_else(|| {
                RuntimeError::InvalidArgument(format!("layer {l} has invalid GDN layer shape"))
            })?;
            if shape.conv_width != 3 {
                return Err(RuntimeError::InvalidArgument(format!(
                    "layer {l} Metal GDN requires conv_width == 3 (conv_kernel 4), got {}",
                    shape.conv_width
                )));
            }
            if shape.state_dim == 0 || shape.state_dim > 128 {
                return Err(RuntimeError::InvalidArgument(format!(
                    "layer {l} Metal GDN state_dim {} outside 1..=128",
                    shape.state_dim
                )));
            }
            if shape.qk_heads == 0
                || shape.value_heads == 0
                || !shape.value_heads.is_multiple_of(shape.qk_heads)
            {
                return Err(RuntimeError::InvalidArgument(format!(
                    "layer {l} Metal GDN requires positive v_heads divisible by qk_heads (got {} / {})",
                    shape.value_heads, shape.qk_heads
                )));
            }

            let v_dim = shape.value_heads * shape.state_dim;
            let qkv_cands = layer_candidates(
                l,
                &["attn_qkv.weight", "ssm_in.weight"],
                &["linear_attn.in_proj_qkv.weight"],
            );
            let z_cands =
                layer_candidates(l, &["attn_gate.weight"], &["linear_attn.in_proj_z.weight"]);
            let (in_proj_qkv_zc, in_proj_z_zc) = if let (Some(qkv_lin), Some(z_lin)) = (
                try_load_metal_linear_zero_copy(
                    source,
                    &qkv_cands,
                    ctx,
                    &shard_pool,
                    attn_mode,
                    preserve_native_gguf,
                    None,
                )?,
                try_load_metal_linear_zero_copy(
                    source,
                    &z_cands,
                    ctx,
                    &shard_pool,
                    attn_mode,
                    preserve_native_gguf,
                    None,
                )?,
            ) {
                (Some(qkv_lin), Some(z_lin))
            } else {
                (None, None)
            };
            let (qkv_mat_opt, z_mat_opt) = if in_proj_qkv_zc.is_some() && in_proj_z_zc.is_some() {
                (None, None)
            } else if let Some((_, qkv)) = try_load_matrix_candidates(source, &qkv_cands)? {
                let (_, z) = load_matrix_candidates(source, &z_cands)?;
                (Some(qkv), Some(z))
            } else {
                let (_, qkvz_raw) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &[], &["linear_attn.in_proj_qkvz.weight"]),
                )?;
                let qkvz = materialize_matrix_bf16_if_exl3(ctx, kernels, qkvz_raw)?;
                let qkv = qkvz.slice_rows(0, shape.conv_channels)?;
                let z = qkvz.slice_rows(shape.conv_channels, v_dim)?;
                (Some(qkv), Some(z))
            };

            let (b_mat, a_mat) = if let Some((_, ba_raw)) = try_load_matrix_candidates(
                source,
                &layer_candidates(l, &["ssm_ba.weight"], &["linear_attn.in_proj_ba.weight"]),
            )? {
                let ba = materialize_matrix_bf16_if_exl3(ctx, kernels, ba_raw)?;
                (
                    ba.slice_rows(0, shape.value_heads)?,
                    ba.slice_rows(shape.value_heads, shape.value_heads)?,
                )
            } else {
                let (_, b) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["ssm_beta.weight"], &["linear_attn.in_proj_b.weight"]),
                )?;
                let (_, a) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["ssm_alpha.weight"], &["linear_attn.in_proj_a.weight"]),
                )?;
                (b, a)
            };

            let conv1d_w_vec = load_f32_candidates(
                source,
                &layer_candidates(l, &["ssm_conv1d.weight"], &["linear_attn.conv1d.weight"]),
            )?;
            let expected_conv = shape.conv_channels * 4;
            if conv1d_w_vec.len() != expected_conv {
                return Err(RuntimeError::InvalidPlan(format!(
                    "layer {l} ssm_conv1d.weight len {} != expected {}",
                    conv1d_w_vec.len(),
                    expected_conv
                )));
            }

            let a_log_cands = layer_candidates(
                l,
                &["ssm_a"],
                &["linear_attn.a_log", "linear_attn.A_log"],
            );
            let a_log_from_ssm_a = a_log_cands
                .iter()
                .find(|name| source.tensor_meta(name).is_some())
                .is_some_and(|name| name.ends_with("ssm_a"));
            let mut a_log_vec = load_f32_candidates(source, &a_log_cands)?;
            if a_log_vec.len() != shape.value_heads {
                return Err(RuntimeError::InvalidPlan(format!(
                    "layer {l} ssm_a len {} != v_heads {}",
                    a_log_vec.len(),
                    shape.value_heads
                )));
            }
            if a_log_from_ssm_a
                && matches!(cfg.model_type.as_str(), "qwen35" | "qwen35moe")
                && a_log_vec.iter().all(|&v| v < 0.0)
            {
                for v in &mut a_log_vec {
                    *v = (-*v).max(1e-30).ln();
                }
            }

            let dt_bias_vec = load_f32_candidates(
                source,
                &layer_candidates(l, &["ssm_dt.bias"], &["linear_attn.dt_bias"]),
            )?;
            if dt_bias_vec.len() != shape.value_heads {
                return Err(RuntimeError::InvalidPlan(format!(
                    "layer {l} ssm_dt.bias len {} != v_heads {}",
                    dt_bias_vec.len(),
                    shape.value_heads
                )));
            }

            let norm_w_vec = load_f32_candidates(
                source,
                &layer_candidates(l, &["ssm_norm.weight"], &["linear_attn.norm.weight"]),
            )?;
            if norm_w_vec.len() != shape.state_dim {
                return Err(RuntimeError::InvalidPlan(format!(
                    "layer {l} ssm_norm.weight len {} != state_dim {}",
                    norm_w_vec.len(),
                    shape.state_dim
                )));
            }

            let out_cands =
                layer_candidates(l, &["ssm_out.weight"], &["linear_attn.out_proj.weight"]);
            let gate_mode = DenseQuantMode::Bf16;
            let in_proj_qkv = match in_proj_qkv_zc {
                Some(lin) => lin,
                None => upload_metal_linear_with_gguf(
                    ctx,
                    kernels,
                    qkv_mat_opt.expect("qkv loaded above"),
                    attn_mode,
                    true,
                    preserve_native_gguf,
                )?,
            };
            let in_proj_z = match in_proj_z_zc {
                Some(lin) => lin,
                None => upload_metal_linear_with_gguf(
                    ctx,
                    kernels,
                    z_mat_opt.expect("z loaded above"),
                    attn_mode,
                    true,
                    preserve_native_gguf,
                )?,
            };
            let in_proj_a =
                upload_metal_linear_with_gguf(ctx, kernels, a_mat, gate_mode, false, false)?;
            let in_proj_b =
                upload_metal_linear_with_gguf(ctx, kernels, b_mat, gate_mode, false, false)?;
            let out_proj = if let Some(zc) = try_load_metal_linear_zero_copy(
                source,
                &out_cands,
                ctx,
                &shard_pool,
                attn_mode,
                preserve_native_gguf,
                None,
            )? {
                zc
            } else {
                let (_, out_mat) = load_matrix_candidates(source, &out_cands)?;
                upload_metal_linear_with_gguf(
                    ctx,
                    kernels,
                    out_mat,
                    attn_mode,
                    true,
                    preserve_native_gguf,
                )?
            };

            layer_max_ffn_cols = layer_max_ffn_cols
                .max(in_proj_qkv.cols() as usize)
                .max(out_proj.cols() as usize);

            MetalTokenMixerWeights::Gdn(MetalGdnWeights {
                gdn_layer_idx: slot_idx,
                qk_heads: shape.qk_heads as u32,
                v_heads: shape.value_heads as u32,
                head_dim: shape.state_dim as u32,
                conv_channels: shape.conv_channels as u32,
                in_proj_qkv,
                in_proj_z,
                in_proj_a,
                in_proj_b,
                conv1d_w: ctx.upload_pod(&conv1d_w_vec)?,
                a_log: ctx.upload_pod(&a_log_vec)?,
                dt_bias: ctx.upload_pod(&dt_bias_vec)?,
                norm_w: ctx.upload_pod(&norm_w_vec)?,
                out_proj,
            })
        } else if let Some(mla) = &cfg.mla {
            let spec = cfg.layer_attn_spec(l);
            let mut inv_freq = cfg.compute_rope_inv_freq(l);
            if let Some(ref rf) = global_rope_freqs
                && !matches!(kind, LayerKind::SlidingWindowAttention { .. })
                && rf.len() == inv_freq.len()
            {
                for (freq, &factor) in inv_freq.iter_mut().zip(rf.iter()) {
                    *freq = if factor >= 1e20 || factor <= 0.0 || !factor.is_finite() {
                        0.0
                    } else {
                        *freq / factor
                    };
                }
            }
            let inv_freq_dev = ctx.upload_pod(&inv_freq)?;

            let (q_proj, q_a_proj, q_a_norm, q_b_proj) = if mla.q_lora_rank.is_some() {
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
                let qa_mode = select_mode("attn_q_a.weight", attn_mode);
                let qb_mode = select_mode("attn_q_b.weight", attn_mode);
                (
                    None,
                    Some(upload_metal_linear_with_gguf(
                        ctx,
                        kernels,
                        qa_mat,
                        qa_mode,
                        true,
                        preserve_native_gguf,
                    )?),
                    Some(ctx.upload_pod(&qa_norm_v)?),
                    Some(upload_metal_linear_with_gguf(
                        ctx,
                        kernels,
                        qb_mat,
                        qb_mode,
                        true,
                        preserve_native_gguf,
                    )?),
                )
            } else {
                let (_, q_mat) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["attn_q.weight"], &["self_attn.q_proj.weight"]),
                )?;
                let q_mode = select_mode("attn_q.weight", attn_mode);
                (
                    Some(upload_metal_linear_with_gguf(
                        ctx,
                        kernels,
                        q_mat,
                        q_mode,
                        true,
                        preserve_native_gguf,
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
            let kv_a_mode = select_mode("attn_kv_a_mqa.weight", attn_mode);
            let kv_a_proj = upload_metal_linear_with_gguf(
                ctx,
                kernels,
                kv_a_mat,
                kv_a_mode,
                true,
                preserve_native_gguf,
            )?;

            let kv_a_norm_v = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["attn_kv_a_norm.weight"],
                    &["self_attn.kv_a_layernorm.weight"],
                ),
            )?;
            let kv_a_norm = ctx.upload_pod(&kv_a_norm_v)?;

            let n_heads = spec.num_heads as usize;
            let d_nope = mla.qk_nope_head_dim as usize;
            let d_v = mla.v_head_dim as usize;
            let d_kv_lora = mla.kv_lora_rank as usize;
            let (w_uk_bf16, w_uv_bf16) = if let (Some((kb_meta, kb_mat)), Some((_, vb_mat))) = (
                try_load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["attn_k_b.weight"], &["self_attn.k_b_proj.weight"]),
                )?,
                try_load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["attn_v_b.weight"], &["self_attn.v_b_proj.weight"]),
                )?,
            ) {
                let mut uk = kb_mat.to_bf16();
                if kb_meta.ggml_type.is_some()
                    || (kb_mat.cols() == d_nope
                        && kb_mat.rows() == n_heads * d_kv_lora
                        && d_nope != d_kv_lora)
                {
                    uk = transpose_head_slices_bf16(&uk, n_heads, d_kv_lora, d_nope)?;
                }
                let mut uv = vb_mat.to_bf16();
                if vb_mat.cols() == d_v
                    && vb_mat.rows() == n_heads * d_kv_lora
                    && d_v != d_kv_lora
                {
                    uv = transpose_head_slices_bf16(&uv, n_heads, d_kv_lora, d_v)?;
                }
                (uk, uv)
            } else {
                let (_, kv_b_mat) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["attn_kv_b.weight"], &["self_attn.kv_b_proj.weight"]),
                )?;
                let (uk_raw, uv) =
                    split_hf_mla_kv_b_proj_bf16(&kv_b_mat, n_heads, d_nope, d_v, d_kv_lora)?;
                let uk = transpose_head_slices_bf16(&uk_raw, n_heads, d_kv_lora, d_nope)?;
                (uk, uv)
            };
            let w_uk = ctx.upload_pod(&w_uk_bf16)?;
            let w_uv = ctx.upload_pod(&w_uv_bf16)?;

            let (_, o_mat) = load_matrix_candidates(
                source,
                &layer_candidates(l, &["attn_output.weight"], &["self_attn.o_proj.weight"]),
            )?;
            let o_mode = select_mode("attn_output.weight", attn_mode);
            let o_proj = upload_metal_linear_with_gguf(
                ctx,
                kernels,
                o_mat,
                o_mode,
                true,
                preserve_native_gguf,
            )?;

            layer_max_ffn_cols = layer_max_ffn_cols
                .max(kv_a_proj.cols() as usize)
                .max(o_proj.cols() as usize);

            MetalTokenMixerWeights::Mla(MetalMlaWeights {
                kv_layer_idx: slot_idx,
                inv_freq_dev,
                q_proj,
                q_a_proj,
                q_a_norm,
                q_b_proj,
                kv_a_proj,
                kv_a_norm,
                w_uk,
                w_uv,
                o_proj,
            })
        } else {
            let spec = cfg.layer_attn_spec(l);
            let q_dim = (spec.num_heads * spec.head_dim) as usize;
            let kv_dim = (spec.num_kv_heads * spec.head_dim) as usize;

            let mut inv_freq = cfg.compute_rope_inv_freq(l);
            if let Some(ref rf) = global_rope_freqs
                && !matches!(kind, LayerKind::SlidingWindowAttention { .. })
                && rf.len() == inv_freq.len()
            {
                for (freq, &factor) in inv_freq.iter_mut().zip(rf.iter()) {
                    *freq = if factor >= 1e20 || factor <= 0.0 || !factor.is_finite() {
                        0.0
                    } else {
                        *freq / factor
                    };
                }
            }
            let inv_freq_dev = ctx.upload_pod(&inv_freq)?;

            let q_cands = layer_candidates(l, &["attn_q.weight"], &["self_attn.q_proj.weight"]);
            let k_cands = layer_candidates(l, &["attn_k.weight"], &["self_attn.k_proj.weight"]);
            let v_cands = layer_candidates(l, &["attn_v.weight"], &["self_attn.v_proj.weight"]);
            let o_cands =
                layer_candidates(l, &["attn_output.weight"], &["self_attn.o_proj.weight"]);
            let q_mode = select_mode("attn_q.weight", attn_mode);
            let k_mode = select_mode("attn_k.weight", attn_mode);
            let v_mode = select_mode("attn_v.weight", attn_mode);
            let o_mode = select_mode("attn_output.weight", attn_mode);

            let q_sep = if let Some(q_zc) = try_load_metal_linear_zero_copy(
                source,
                &q_cands,
                ctx,
                &shard_pool,
                q_mode,
                preserve_native_gguf,
                Some(q_dim * 2),
            )? {
                Some((q_zc, None))
            } else if let Some((_, q_mat_raw)) = try_load_matrix_candidates(source, &q_cands)? {
                let (q_mat, q_gate_mat) = if q_mat_raw.rows() == q_dim * 2 {
                    if let Some((qh, gh)) = try_split_raw_exl3_interleaved_head_halves(
                        &q_mat_raw,
                        spec.num_heads as usize,
                        spec.head_dim as usize,
                    )? {
                        (qh, Some(gh))
                    } else {
                        let q_mat_mat = materialize_matrix_bf16_if_exl3(ctx, kernels, q_mat_raw)?;
                        let (qh, gh) = q_mat_mat.split_interleaved_head_halves(
                            spec.num_heads as usize,
                            spec.head_dim as usize,
                        )?;
                        (qh, Some(gh))
                    }
                } else {
                    (q_mat_raw, None)
                };
                let qp = upload_metal_linear_with_gguf(
                    ctx,
                    kernels,
                    q_mat,
                    q_mode,
                    true,
                    preserve_native_gguf,
                )?;
                let qgp = q_gate_mat
                    .map(|gm| {
                        upload_metal_linear_with_gguf(
                            ctx,
                            kernels,
                            gm,
                            q_mode,
                            true,
                            preserve_native_gguf,
                        )
                    })
                    .transpose()?;
                Some((qp, qgp))
            } else {
                None
            };
            let (q_proj, q_gate_proj, k_proj, v_proj) = if let Some((q_proj, q_gate_proj)) = q_sep {
                let k_proj = if let Some(k_zc) = try_load_metal_linear_zero_copy(
                    source,
                    &k_cands,
                    ctx,
                    &shard_pool,
                    k_mode,
                    preserve_native_gguf,
                    None,
                )? {
                    k_zc
                } else if shared_kv_source_layer.is_some() {
                    match try_load_matrix_candidates(source, &k_cands)? {
                        Some((_, km)) => upload_metal_linear_with_gguf(
                            ctx,
                            kernels,
                            km,
                            k_mode,
                            true,
                            preserve_native_gguf,
                        )?,
                        None => MetalLinear::Bf16 {
                            w: ctx.upload_pod(&[0u16])?,
                            rows: 0,
                            cols: 0,
                        },
                    }
                } else {
                    let (_, km) = load_matrix_candidates(source, &k_cands)?;
                    upload_metal_linear_with_gguf(
                        ctx,
                        kernels,
                        km,
                        k_mode,
                        true,
                        preserve_native_gguf,
                    )?
                };
                let v_proj = if spec.k_eq_v {
                    None
                } else if let Some(v_zc) = try_load_metal_linear_zero_copy(
                    source,
                    &v_cands,
                    ctx,
                    &shard_pool,
                    v_mode,
                    preserve_native_gguf,
                    None,
                )? {
                    Some(v_zc)
                } else if shared_kv_source_layer.is_some() {
                    try_load_matrix_candidates(source, &v_cands)?
                        .map(|(_, vm)| {
                            upload_metal_linear_with_gguf(
                                ctx,
                                kernels,
                                vm,
                                v_mode,
                                true,
                                preserve_native_gguf,
                            )
                        })
                        .transpose()?
                } else {
                    let (_, vm) = load_matrix_candidates(source, &v_cands)?;
                    Some(upload_metal_linear_with_gguf(
                        ctx,
                        kernels,
                        vm,
                        v_mode,
                        true,
                        preserve_native_gguf,
                    )?)
                };
                (q_proj, q_gate_proj, k_proj, v_proj)
            } else {
                let (_, fused_raw) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["attn_qkv.weight"], &["self_attn.qkv_proj.weight"]),
                )?;
                let fused = materialize_matrix_bf16_if_exl3(ctx, kernels, fused_raw)?;
                let q_rows = if fused.rows() == q_dim * 2 + 2 * kv_dim {
                    q_dim * 2
                } else {
                    q_dim
                };
                let q_mat_raw = fused.slice_rows(0, q_rows)?;
                let km = fused.slice_rows(q_rows, kv_dim)?;
                let vm = if spec.k_eq_v && fused.rows() < q_rows + 2 * kv_dim {
                    None
                } else {
                    Some(fused.slice_rows(q_rows + kv_dim, kv_dim)?)
                };
                let (q_mat, q_gate_mat) = if q_mat_raw.rows() == q_dim * 2 {
                    let (qh, gh) = q_mat_raw.split_interleaved_head_halves(
                        spec.num_heads as usize,
                        spec.head_dim as usize,
                    )?;
                    (qh, Some(gh))
                } else {
                    (q_mat_raw, None)
                };
                let qp = upload_metal_linear_with_gguf(
                    ctx,
                    kernels,
                    q_mat,
                    q_mode,
                    true,
                    preserve_native_gguf,
                )?;
                let qgp = q_gate_mat
                    .map(|gm| {
                        upload_metal_linear_with_gguf(
                            ctx,
                            kernels,
                            gm,
                            q_mode,
                            true,
                            preserve_native_gguf,
                        )
                    })
                    .transpose()?;
                let kp = upload_metal_linear_with_gguf(
                    ctx,
                    kernels,
                    km,
                    k_mode,
                    true,
                    preserve_native_gguf,
                )?;
                let vp = vm
                    .map(|vm| {
                        upload_metal_linear_with_gguf(
                            ctx,
                            kernels,
                            vm,
                            v_mode,
                            true,
                            preserve_native_gguf,
                        )
                    })
                    .transpose()?;
                (qp, qgp, kp, vp)
            };
            let o_proj = if let Some(o_zc) = try_load_metal_linear_zero_copy(
                source,
                &o_cands,
                ctx,
                &shard_pool,
                o_mode,
                preserve_native_gguf,
                None,
            )? {
                o_zc
            } else {
                let (_, o_mat) = load_matrix_candidates(source, &o_cands)?;
                upload_metal_linear_with_gguf(
                    ctx,
                    kernels,
                    o_mat,
                    o_mode,
                    true,
                    preserve_native_gguf,
                )?
            };

            layer_max_ffn_cols = layer_max_ffn_cols
                .max(q_proj.cols() as usize)
                .max(q_gate_proj.as_ref().map_or(0, |g| g.cols() as usize))
                .max(o_proj.cols() as usize);

            let q_bias = try_load_f32_candidates(
                source,
                &layer_candidates(l, &["attn_q.bias"], &["self_attn.q_proj.bias"]),
            )?
            .map(|v| ctx.upload_pod(&v))
            .transpose()?;
            let k_bias = try_load_f32_candidates(
                source,
                &layer_candidates(l, &["attn_k.bias"], &["self_attn.k_proj.bias"]),
            )?
            .map(|v| ctx.upload_pod(&v))
            .transpose()?;
            let v_bias = try_load_f32_candidates(
                source,
                &layer_candidates(l, &["attn_v.bias"], &["self_attn.v_proj.bias"]),
            )?
            .map(|v| ctx.upload_pod(&v))
            .transpose()?;

            let q_norm = try_load_f32_candidates(
                source,
                &layer_candidates(l, &["attn_q_norm.weight"], &["self_attn.q_norm.weight"]),
            )?
            .map(|v| ctx.upload_pod(&v))
            .transpose()?;
            let k_norm = try_load_f32_candidates(
                source,
                &layer_candidates(l, &["attn_k_norm.weight"], &["self_attn.k_norm.weight"]),
            )?
            .map(|v| ctx.upload_pod(&v))
            .transpose()?;

            MetalTokenMixerWeights::Attention {
                kv_layer_idx: slot_idx,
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
            }
        };

        let mut ffn_env = LayerQuantEnv {
            ctx,
            pool: &shard_pool,
            kernels,
            source,
            cfg,
            smart_policy,
            mode,
            ffn_mode,
            preserve_native_gguf,
            layer: l,
            num_layers,
            hidden,
            max_ffn_cols: &mut layer_max_ffn_cols,
        };
        let ffn = if cfg.parallel_dense_and_moe
            && let Some(moe_cfg) = &cfg.moe
        {
            let (gate_up, down) = load_dense_ffn_metal(&mut ffn_env)?;
            let post_ffn_1_v = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["post_ffw_norm_1.weight"],
                    &["post_feedforward_layernorm_1.weight"],
                ),
            )?;
            let pre_ffn_2_v = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["pre_ffw_norm_2.weight"],
                    &["pre_feedforward_layernorm_2.weight"],
                ),
            )?;
            let moe = load_moe_ffn_metal(&mut ffn_env, moe_cfg)?;
            let post_ffn_2_v = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["post_ffw_norm_2.weight"],
                    &["post_feedforward_layernorm_2.weight"],
                ),
            )?;
            MetalFfnWeights::ParallelDenseAndMoe {
                gate_up,
                down,
                post_ffn_norm_1: ctx.upload_pod(&post_ffn_1_v)?,
                pre_ffn_norm_2: ctx.upload_pod(&pre_ffn_2_v)?,
                moe,
                post_ffn_norm_2: ctx.upload_pod(&post_ffn_2_v)?,
            }
        } else if let Some(moe_cfg) = &cfg.moe
            && l >= cfg.leading_dense_layers as usize
        {
            MetalFfnWeights::Moe(load_moe_ffn_metal(&mut ffn_env, moe_cfg)?)
        } else {
            let (gate_up, down) = load_dense_ffn_metal(&mut ffn_env)?;
            MetalFfnWeights::Dense { gate_up, down }
        };

        Ok((
            MetalLayerWeights {
                shared_kv_source_layer,
                attn_norm,
                post_attn_norm,
                ffn_norm,
                post_ffn_norm,
                layer_scalar,
                mixer,
                ffn,
            },
            layer_max_ffn_cols,
        ))
    };

    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .clamp(1, 8)
        .min(num_layers.max(1));
    let mut layers = Vec::with_capacity(num_layers);
    if workers <= 1 || num_layers <= 1 {
        for l in 0..num_layers {
            let (layer, layer_max) = load_layer(l)?;
            max_ffn_cols = max_ffn_cols.max(layer_max);
            layers.push(layer);
        }
    } else {
        let next_layer = std::sync::atomic::AtomicUsize::new(0);
        let first_err: std::sync::Mutex<Option<RuntimeError>> = std::sync::Mutex::new(None);
        let mut per_worker: Vec<Vec<(usize, MetalLayerWeights, usize)>> = Vec::with_capacity(workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                let next_layer = &next_layer;
                let first_err = &first_err;
                let load_layer = &load_layer;
                handles.push(scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        if first_err
                            .lock()
                            .ok()
                            .is_some_and(|guard| guard.is_some())
                        {
                            break;
                        }
                        let l = next_layer.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if l >= num_layers {
                            break;
                        }
                        match load_layer(l) {
                            Ok((layer, layer_max)) => local.push((l, layer, layer_max)),
                            Err(err) => {
                                if let Ok(mut guard) = first_err.lock()
                                    && guard.is_none()
                                {
                                    *guard = Some(err);
                                }
                                break;
                            }
                        }
                    }
                    local
                }));
            }
            for h in handles {
                if let Ok(local) = h.join() {
                    per_worker.push(local);
                }
            }
        });
        if let Some(err) = first_err.into_inner().ok().and_then(|opt| opt) {
            return Err(err);
        }
        let mut ordered: Vec<Option<MetalLayerWeights>> = (0..num_layers).map(|_| None).collect();
        for batch in per_worker {
            for (l, layer, layer_max) in batch {
                max_ffn_cols = max_ffn_cols.max(layer_max);
                ordered[l] = Some(layer);
            }
        }
        for (l, slot) in ordered.into_iter().enumerate() {
            layers.push(slot.ok_or_else(|| {
                RuntimeError::InvalidPlan(format!("parallel Metal weight load missed layer {l}"))
            })?);
        }
    }

    let mut total_bytes = embed_bf16.bytes + final_norm.bytes + lm_head.byte_len();
    for layer in &layers {
        total_bytes += layer.byte_len();
    }

    Ok(MetalUnifiedWeights {
        embed_bf16,
        final_norm,
        lm_head,
        layers,
        total_bytes,
        max_ffn_cols,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use danlu_quant::blocks::UE4M3_LUT;

    #[inline]
    fn host_e4m3_to_f32(b: u8) -> f32 {
        let mag = b & 0x7F;
        if mag == 0x7F {
            return 0.0;
        }
        let exp = ((mag >> 3) & 0xF) as u32;
        let mant = (mag & 7) as u32;
        let abs_v = if exp == 0 {
            (mant as f32) / 512.0
        } else {
            f32::from_bits(((exp + 120) << 23) | (mant << 20))
        };
        if (b & 0x80) != 0 { -abs_v } else { abs_v }
    }

    #[test]
    fn host_fp8_and_nvfp4_quantizers_roundtrip_accurately() {
        let rows = 4usize;
        let cols = 64usize;
        let mut src_f32 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                src_f32[r * cols + c] = (((r * 17 + c * 11) % 41) as f32 - 20.0) * 0.05;
            }
        }
        let src_bf16: Vec<u16> = src_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();

        let (fp8_w, fp8_s) = quantize_bf16_to_fp8_host(&src_bf16, rows, cols);
        for r in 0..rows {
            for c in 0..cols {
                let got = host_e4m3_to_f32(fp8_w[r * cols + c]) * fp8_s[r];
                let expect = bf16::from_bits(src_bf16[r * cols + c]).to_f32();
                assert!((got - expect).abs() < 0.09, "fp8 mismatch at ({r},{c}): {got} vs {expect}");
            }
        }

        for use_had in [false, true] {
            let (packed, scales, s2) = quantize_bf16_to_nvfp4_host(&src_bf16, rows, cols, use_had);
            let half_cols = cols / 2;
            let blk_cols = cols / 16;
            let mut mse = 0.0f64;
            for r in 0..rows {
                for b in 0..blk_cols {
                    let bs = UE4M3_LUT[scales[r * blk_cols + b] as usize] * s2;
                    let mut x = [0.0f32; 16];
                    for j in 0..16 {
                        x[j] = bf16::from_bits(src_bf16[r * cols + b * 16 + j]).to_f32();
                    }
                    if use_had {
                        hadamard16_host_inplace(&mut x);
                    }
                    for pair in 0..8 {
                        let byte = packed[r * half_cols + b * 8 + pair];
                        let q0 = {
                            let nib = byte & 0xF;
                            let mag = E2M1_POSITIVE[(nib & 7) as usize];
                            if (nib & 8) != 0 { -mag } else { mag }
                        } * bs;
                        let q1 = {
                            let nib = byte >> 4;
                            let mag = E2M1_POSITIVE[(nib & 7) as usize];
                            if (nib & 8) != 0 { -mag } else { mag }
                        } * bs;
                        let d0 = (x[pair * 2] - q0) as f64;
                        let d1 = (x[pair * 2 + 1] - q1) as f64;
                        mse += d0 * d0 + d1 * d1;
                    }
                }
            }
            let rms = (mse / ((rows * cols) as f64)).sqrt();
            assert!(rms < 0.08, "nvfp4 use_had={use_had} rms too high: {rms}");
        }
    }

    #[test]
    fn validate_exl3_dims_checks_alignment_bits_and_codebook() {
        validate_exl3_dims(128, 256, 4, 2).unwrap();
        validate_exl3_dims(256, 128, 2, 0).unwrap();
        validate_exl3_dims(128, 128, 8, 1).unwrap();
        assert!(matches!(
            validate_exl3_dims(16, 16, 4, 0).unwrap_err(),
            RuntimeError::InvalidArgument(_)
        ));
        assert!(matches!(
            validate_exl3_dims(128, 256, 1, 0).unwrap_err(),
            RuntimeError::InvalidArgument(_)
        ));
        assert!(matches!(
            validate_exl3_dims(128, 256, 9, 0).unwrap_err(),
            RuntimeError::InvalidArgument(_)
        ));
        assert!(matches!(
            validate_exl3_dims(128, 256, 4, 3).unwrap_err(),
            RuntimeError::InvalidArgument(_)
        ));
    }

    #[test]
    fn metal_smart_quant_and_gemma4_mla_policy_integration() {
        use crate::unified::weights::{
            build_smart_quant_policy, matrix_has_super_weight_spike, resolve_kv_donor_layer,
            resolve_smart_tensor_mode, split_hf_mla_kv_b_proj_bf16,
        };
        use danlu_ir::model::{LayerKind, ModelConfig};

        let mut spike = vec![bf16::from_f32(0.02).to_bits(); 4096];
        spike[255] = bf16::from_f32(48.0).to_bits();
        let spike_mat = DecodedMatrix::Bf16 {
            rows: 64,
            cols: 64,
            bf16: spike,
        };
        assert!(matrix_has_super_weight_spike(&spike_mat, 24.0));

        let policy = build_smart_quant_policy(true, &[2]);
        assert_eq!(
            resolve_smart_tensor_mode(&policy, "blk.10.ffn_gate_inp.weight", Some(10), 32, DenseQuantMode::Nvfp4),
            DenseQuantMode::Bf16
        );
        assert_eq!(
            resolve_smart_tensor_mode(&policy, "blk.5.attn_kv_a_mqa.weight", Some(5), 32, DenseQuantMode::Nvfp4),
            DenseQuantMode::Fp8
        );
        assert_eq!(
            resolve_smart_tensor_mode(&policy, "blk.2.ffn_down.weight", Some(2), 32, DenseQuantMode::Nvfp4),
            DenseQuantMode::Fp8
        );
        assert_eq!(
            resolve_smart_tensor_mode(&policy, "blk.15.ffn_down_exps.weight", Some(15), 32, DenseQuantMode::Nvfp4),
            DenseQuantMode::Nvfp4
        );

        let mut gemma = ModelConfig::qwen4_35b_a3b();
        gemma.num_layers = 4;
        gemma.shared_kv_layers = 2;
        gemma.layer_kinds = vec![
            LayerKind::SlidingWindowAttention { window: 512 },
            LayerKind::FullAttention,
            LayerKind::SlidingWindowAttention { window: 512 },
            LayerKind::FullAttention,
        ];
        assert_eq!(resolve_kv_donor_layer(&gemma, 2), Some(0));
        assert_eq!(resolve_kv_donor_layer(&gemma, 3), Some(1));

        let kv_b_raw: Vec<u16> = (1..=8)
            .map(|v| bf16::from_f32(v as f32).to_bits())
            .collect();
        let kv_b_mat = DecodedMatrix::Bf16 {
            rows: 4,
            cols: 2,
            bf16: kv_b_raw,
        };
        let (uk, uv) = split_hf_mla_kv_b_proj_bf16(&kv_b_mat, 1, 2, 2, 2).unwrap();
        let uk_f: Vec<f32> = uk.iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
        let uv_f: Vec<f32> = uv.iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
        assert_eq!(uk_f, vec![1.0, 3.0, 2.0, 4.0]);
        assert_eq!(uv_f, vec![5.0, 6.0, 7.0, 8.0]);
    }
}

use crate::blocks::{KVALUES_MXFP4, decode_ue4m3, encode_ue4m3};
use crate::checkpoint::QuantError;
use athanor_ir::quant::KvCodecKind;
use half::f16;

/// Per-head KV cache encoder/decoder contract matching `KvCodecKind` byte budgets.
pub trait KvCodec: Send + Sync {
    fn kind(&self) -> KvCodecKind;
    fn encoded_bytes(&self, head_dim: usize) -> Result<usize, QuantError>;
    fn encode_kv_head(&self, k: &[f32], v: &[f32], out: &mut [u8]) -> Result<(), QuantError>;
    fn decode_kv_head(
        &self,
        encoded: &[u8],
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), QuantError>;
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bf16KvCodec;

impl KvCodec for Bf16KvCodec {
    fn kind(&self) -> KvCodecKind {
        KvCodecKind::Bf16
    }

    fn encoded_bytes(&self, head_dim: usize) -> Result<usize, QuantError> {
        if head_dim == 0 {
            return Err(QuantError::InvalidShape("head_dim must be > 0".into()));
        }
        Ok(head_dim * 4)
    }

    fn encode_kv_head(&self, k: &[f32], v: &[f32], out: &mut [u8]) -> Result<(), QuantError> {
        let d = k.len();
        if d == 0 || v.len() != d || out.len() != self.encoded_bytes(d)? {
            return Err(QuantError::InvalidShape("Bf16KvCodec buffer length mismatch".into()));
        }
        for (i, &val) in k.iter().enumerate() {
            out[i * 2..i * 2 + 2].copy_from_slice(&half::bf16::from_f32(val).to_le_bytes());
        }
        let v_off = d * 2;
        for (i, &val) in v.iter().enumerate() {
            out[v_off + i * 2..v_off + i * 2 + 2]
                .copy_from_slice(&half::bf16::from_f32(val).to_le_bytes());
        }
        Ok(())
    }

    fn decode_kv_head(
        &self,
        encoded: &[u8],
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), QuantError> {
        let d = k_out.len();
        if d == 0 || v_out.len() != d || encoded.len() != self.encoded_bytes(d)? {
            return Err(QuantError::InvalidShape("Bf16KvCodec decode length mismatch".into()));
        }
        for (i, dst) in k_out.iter_mut().enumerate() {
            let bits = u16::from_le_bytes(encoded[i * 2..i * 2 + 2].try_into().unwrap());
            *dst = half::bf16::from_bits(bits).to_f32();
        }
        let v_off = d * 2;
        for (i, dst) in v_out.iter_mut().enumerate() {
            let bits =
                u16::from_le_bytes(encoded[v_off + i * 2..v_off + i * 2 + 2].try_into().unwrap());
            *dst = half::bf16::from_bits(bits).to_f32();
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nvfp4Row144KvCodec;

impl KvCodec for Nvfp4Row144KvCodec {
    fn kind(&self) -> KvCodecKind {
        KvCodecKind::Nvfp4Row144
    }

    fn encoded_bytes(&self, head_dim: usize) -> Result<usize, QuantError> {
        if head_dim == 0 || !head_dim.is_multiple_of(16) {
            return Err(QuantError::InvalidShape(
                "Nvfp4Row144KvCodec requires head_dim % 16 == 0".into(),
            ));
        }
        Ok(2 * (head_dim / 2 + head_dim / 16))
    }

    fn encode_kv_head(&self, k: &[f32], v: &[f32], out: &mut [u8]) -> Result<(), QuantError> {
        let d = k.len();
        let total = self.encoded_bytes(d)?;
        if v.len() != d || out.len() != total {
            return Err(QuantError::InvalidShape("Nvfp4Row144KvCodec length mismatch".into()));
        }
        let half_bytes = total / 2;
        encode_nvfp4_row_vec(k, &mut out[..half_bytes]);
        encode_nvfp4_row_vec(v, &mut out[half_bytes..]);
        Ok(())
    }

    fn decode_kv_head(
        &self,
        encoded: &[u8],
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), QuantError> {
        let d = k_out.len();
        let total = self.encoded_bytes(d)?;
        if v_out.len() != d || encoded.len() != total {
            return Err(QuantError::InvalidShape("Nvfp4Row144KvCodec decode mismatch".into()));
        }
        let half_bytes = total / 2;
        decode_nvfp4_row_vec(&encoded[..half_bytes], k_out)?;
        decode_nvfp4_row_vec(&encoded[half_bytes..], v_out)?;
        Ok(())
    }
}

fn encode_nvfp4_row_vec(src: &[f32], dst: &mut [u8]) {
    let n_groups = src.len() / 16;
    let (scales, qs) = dst.split_at_mut(n_groups);
    for (g, sub) in src.as_chunks::<16>().0.iter().enumerate() {
        let amax = sub.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let code = encode_ue4m3(amax / 6.0);
        scales[g] = code;
        let half_scale = decode_ue4m3(code).unwrap_or(0.0) * 0.5;
        for i in 0..8 {
            let mut q0 = 0u8;
            let mut q1 = 0u8;
            if half_scale > 0.0 {
                let mut err0 = f32::MAX;
                let mut err1 = f32::MAX;
                for (idx, &lv) in KVALUES_MXFP4.iter().enumerate() {
                    let val = half_scale * (lv as f32);
                    let e0 = (val - sub[2 * i]).abs();
                    if e0 < err0 {
                        err0 = e0;
                        q0 = idx as u8;
                    }
                    let e1 = (val - sub[2 * i + 1]).abs();
                    if e1 < err1 {
                        err1 = e1;
                        q1 = idx as u8;
                    }
                }
            }
            qs[g * 8 + i] = q0 | (q1 << 4);
        }
    }
}

fn decode_nvfp4_row_vec(src: &[u8], out: &mut [f32]) -> Result<(), QuantError> {
    let n_groups = out.len() / 16;
    let (scales, qs) = src.split_at(n_groups);
    for (g, out_sub) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let half_scale = decode_ue4m3(scales[g])? * 0.5;
        for i in 0..8 {
            let b = qs[g * 8 + i];
            out_sub[2 * i] = half_scale * (KVALUES_MXFP4[(b & 0x0F) as usize] as f32);
            out_sub[2 * i + 1] = half_scale * (KVALUES_MXFP4[(b >> 4) as usize] as f32);
        }
    }
    Ok(())
}

/// 4D quaternion SO(4) block-diagonal rotation codec with optional 1-bit QJL key residual.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsoQuantKvCodec {
    pub k_bits: u8,
    pub v_bits: u8,
    pub use_qjl: bool,
    pub seed: u64,
}

impl IsoQuantKvCodec {
    pub fn new(k_bits: u8, v_bits: u8, use_qjl: bool, seed: u64) -> Result<Self, QuantError> {
        if !(2..=8).contains(&k_bits) || !(2..=8).contains(&v_bits) {
            return Err(QuantError::CodecError(format!(
                "IsoQuantKvCodec bitwidths ({k_bits}, {v_bits}) outside 2..=8"
            )));
        }
        Ok(Self {
            k_bits,
            v_bits,
            use_qjl,
            seed,
        })
    }

    /// Returns the orthogonal 4x4 SO(4) rotation matrix for block `block_idx`.
    pub fn so4_block_matrix(&self, block_idx: usize) -> [[f32; 4]; 4] {
        let (ql, qr) = so4_quaternions(self.seed, block_idx);
        let mut mat = [[0.0f32; 4]; 4];
        for basis in 0..4 {
            let mut e = [0.0f32; 4];
            e[basis] = 1.0;
            let col = so4_rotate_4(ql, qr, e);
            for r in 0..4 {
                mat[r][basis] = col[r];
            }
        }
        mat
    }

    pub fn estimate_qk_dot(&self, q: &[f32], encoded_kv: &[u8]) -> Result<f32, QuantError> {
        let d = q.len();
        let total = self.encoded_bytes(d)?;
        if encoded_kv.len() != total {
            return Err(QuantError::InvalidShape("IsoQuantKvCodec buffer mismatch".into()));
        }
        let k_bytes = (d * self.k_bits as usize).div_ceil(8) + 4;
        let k_slice = &encoded_kv[..k_bytes];

        let mut q_rot = q.to_vec();
        apply_so4_rotation(&mut q_rot, self.seed, false);

        if !self.use_qjl {
            let mut k_rot = vec![0.0f32; d];
            decode_uniform_bits(k_slice, self.k_bits, &mut k_rot);
            return Ok(q_rot.iter().zip(&k_rot).map(|(&a, &b)| a * b).sum());
        }

        let b_main = self.k_bits - 1;
        let abs_max = f16::from_le_bytes(k_slice[0..2].try_into().unwrap()).to_f32();
        let r_norm = f16::from_le_bytes(k_slice[2..4].try_into().unwrap()).to_f32();
        let payload = &k_slice[4..];

        let levels = ((1u32 << b_main) - 1) as f32;
        let step = if levels > 0.0 {
            (2.0 * abs_max) / levels
        } else {
            0.0
        };
        let mut main_dot = 0.0f32;
        for (i, &qv) in q_rot.iter().enumerate() {
            let code = read_bits_lsb(payload, i * b_main as usize, b_main as usize) as f32;
            let k_main = -abs_max + code * step;
            main_dot += qv * k_main;
        }

        let qjl_bit_base = d * b_main as usize;
        let mut proj_dot = 0.0f64;
        let qjl_seed = self.seed ^ 0x517C_C1B7_2722_0A95;
        for j in 0..d {
            let sign_bit = read_bits_lsb(payload, qjl_bit_base + j, 1);
            let s_j = if sign_bit == 1 { 1.0f64 } else { -1.0f64 };
            let mut sq = 0.0f64;
            for (i, &qv) in q_rot.iter().enumerate() {
                sq += gaussian_entry(qjl_seed, j, i) * (qv as f64);
            }
            proj_dot += sq * s_j;
        }

        let corr = (core::f64::consts::FRAC_PI_2.sqrt() / (d as f64)) * (r_norm as f64) * proj_dot;
        Ok(main_dot + corr as f32)
    }
}

impl KvCodec for IsoQuantKvCodec {
    fn kind(&self) -> KvCodecKind {
        if self.use_qjl {
            KvCodecKind::TurboQjl {
                k_bits: self.k_bits,
                v_bits: self.v_bits,
            }
        } else {
            KvCodecKind::IsoRot {
                k_bits: self.k_bits,
                v_bits: self.v_bits,
            }
        }
    }

    fn encoded_bytes(&self, head_dim: usize) -> Result<usize, QuantError> {
        if head_dim == 0 || !head_dim.is_multiple_of(4) {
            return Err(QuantError::InvalidShape(
                "IsoQuantKvCodec requires head_dim % 4 == 0".into(),
            ));
        }
        let k_bytes = (head_dim * self.k_bits as usize).div_ceil(8) + 4;
        let v_bytes = (head_dim * self.v_bits as usize).div_ceil(8) + 4;
        Ok(k_bytes + v_bytes)
    }

    fn encode_kv_head(&self, k: &[f32], v: &[f32], out: &mut [u8]) -> Result<(), QuantError> {
        let d = k.len();
        let total = self.encoded_bytes(d)?;
        if v.len() != d || out.len() != total {
            return Err(QuantError::InvalidShape("IsoQuantKvCodec encode mismatch".into()));
        }
        let k_bytes = (d * self.k_bits as usize).div_ceil(8) + 4;
        let (k_out, v_out) = out.split_at_mut(k_bytes);

        let mut k_rot = k.to_vec();
        let mut v_rot = v.to_vec();
        apply_so4_rotation(&mut k_rot, self.seed, false);
        apply_so4_rotation(&mut v_rot, self.seed, false);

        if self.use_qjl {
            let b_main = self.k_bits - 1;
            let abs_max = k_rot.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let abs_max_q = f16::from_f32(abs_max);
            let abs_max_f = abs_max_q.to_f32();
            let levels = ((1u32 << b_main) - 1) as f32;
            let step = if levels > 0.0 && abs_max_f > 0.0 {
                (2.0 * abs_max_f) / levels
            } else {
                0.0
            };
            let inv_step = if step > 0.0 { 1.0 / step } else { 0.0 };

            let (k_hdr, payload) = k_out.split_at_mut(4);
            payload.fill(0);
            let mut residual = vec![0.0f32; d];
            let mut r_sq = 0.0f64;
            for (i, &kv) in k_rot.iter().enumerate() {
                let q = if inv_step > 0.0 {
                    ((kv + abs_max_f) * inv_step).round().clamp(0.0, levels) as u32
                } else {
                    0
                };
                write_bits_lsb(payload, i * b_main as usize, b_main as usize, q);
                let recon = -abs_max_f + (q as f32) * step;
                let r = kv - recon;
                residual[i] = r;
                r_sq += (r as f64) * (r as f64);
            }
            let r_norm = r_sq.sqrt() as f32;
            k_hdr[0..2].copy_from_slice(&abs_max_q.to_le_bytes());
            k_hdr[2..4].copy_from_slice(&f16::from_f32(r_norm).to_le_bytes());

            let qjl_bit_base = d * b_main as usize;
            let qjl_seed = self.seed ^ 0x517C_C1B7_2722_0A95;
            for j in 0..d {
                let mut proj = 0.0f64;
                for (i, &r) in residual.iter().enumerate() {
                    proj += gaussian_entry(qjl_seed, j, i) * (r as f64);
                }
                let bit = u32::from(proj >= 0.0);
                write_bits_lsb(payload, qjl_bit_base + j, 1, bit);
            }
        } else {
            encode_uniform_bits(&k_rot, self.k_bits, k_out);
        }

        encode_uniform_bits(&v_rot, self.v_bits, v_out);
        Ok(())
    }

    fn decode_kv_head(
        &self,
        encoded: &[u8],
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), QuantError> {
        let d = k_out.len();
        let total = self.encoded_bytes(d)?;
        if v_out.len() != d || encoded.len() != total {
            return Err(QuantError::InvalidShape("IsoQuantKvCodec decode mismatch".into()));
        }
        let k_bytes = (d * self.k_bits as usize).div_ceil(8) + 4;
        let (k_src, v_src) = encoded.split_at(k_bytes);

        if self.use_qjl {
            let b_main = self.k_bits - 1;
            let abs_max = f16::from_le_bytes(k_src[0..2].try_into().unwrap()).to_f32();
            let levels = ((1u32 << b_main) - 1) as f32;
            let step = if levels > 0.0 {
                (2.0 * abs_max) / levels
            } else {
                0.0
            };
            let payload = &k_src[4..];
            for (i, slot) in k_out.iter_mut().enumerate() {
                let code = read_bits_lsb(payload, i * b_main as usize, b_main as usize) as f32;
                *slot = -abs_max + code * step;
            }
        } else {
            decode_uniform_bits(k_src, self.k_bits, k_out);
        }

        decode_uniform_bits(v_src, self.v_bits, v_out);
        apply_so4_rotation(k_out, self.seed, true);
        apply_so4_rotation(v_out, self.seed, true);
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvRingWords {
    pub words: Vec<u64>,
    pub ring_len: usize,
}

impl KvRingWords {
    pub fn new(ring_len: usize) -> Self {
        Self {
            words: vec![0u64; ring_len.div_ceil(64)],
            ring_len,
        }
    }

    pub fn set_all_valid(&mut self) {
        if self.ring_len == 0 {
            self.words.fill(0);
            return;
        }
        let full = self.ring_len / 64;
        for w in &mut self.words[..full] {
            *w = u64::MAX;
        }
        let rem = self.ring_len % 64;
        if rem > 0 {
            self.words[full] = (1u64 << rem) - 1;
        }
    }

    pub fn set_bit(&mut self, pos: usize) {
        if pos < self.ring_len {
            self.words[pos / 64] |= 1u64 << (pos % 64);
        }
    }

    pub fn clear_bit(&mut self, pos: usize) {
        if pos < self.ring_len {
            self.words[pos / 64] &= !(1u64 << (pos % 64));
        }
    }

    pub fn is_valid(&self, pos: usize) -> bool {
        pos < self.ring_len && ((self.words[pos / 64] >> (pos % 64)) & 1) == 1
    }

    pub fn active_count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn invalidate_range(&mut self, start: usize, count: usize) {
        invalidate_ring_bits(&mut self.words, self.ring_len, start, count);
    }
}

/// Clears `[start, start + count)` modulo `ring_len` across 64-bit validity bitmask words.
pub fn invalidate_ring_bits(words: &mut [u64], ring_len: usize, start: usize, count: usize) {
    if ring_len == 0 || count == 0 || words.is_empty() {
        return;
    }
    if count >= ring_len {
        for w in words.iter_mut() {
            *w = 0;
        }
        return;
    }

    let s = start % ring_len;
    let first_span = count.min(ring_len - s);
    clear_contiguous_bits(words, s, s + first_span);
    if first_span < count {
        let wrap_len = count - first_span;
        clear_contiguous_bits(words, 0, wrap_len);
    }
}

fn clear_contiguous_bits(words: &mut [u64], lo: usize, hi: usize) {
    if lo >= hi {
        return;
    }
    let first_word = lo / 64;
    let last_word = (hi - 1) / 64;
    let first_bit = lo % 64;
    let last_bit = (hi - 1) % 64;

    if first_word == last_word {
        let width = last_bit - first_bit + 1;
        let mask = if width == 64 {
            u64::MAX
        } else {
            ((1u64 << width) - 1) << first_bit
        };
        words[first_word] &= !mask;
        return;
    }

    words[first_word] &= !(!0u64 << first_bit);
    for w in &mut words[first_word + 1..last_word] {
        *w = 0;
    }
    let tail_mask = if last_bit == 63 {
        u64::MAX
    } else {
        (1u64 << (last_bit + 1)) - 1
    };
    words[last_word] &= !tail_mask;
}

/// Rotated-frame direct-compressed 2-bit sliding-band KV codec (`HqE8_2b`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HqE8KvCodec {
    pub seed: u64,
}

impl Default for HqE8KvCodec {
    fn default() -> Self {
        Self {
            seed: 0x4851_4538_3242_0001,
        }
    }
}

impl HqE8KvCodec {
    #[allow(clippy::too_many_arguments)]
    pub fn decode_band_to_8bit(
        &self,
        band_encoded: &[u8],
        head_dim: usize,
        ring: &KvRingWords,
        k_q8_out: &mut [i8],
        v_q8_out: &mut [i8],
        k_scales_out: &mut [(f32, f32)],
        v_scales_out: &mut [(f32, f32)],
    ) -> Result<(), QuantError> {
        let stride = self.encoded_bytes(head_dim)?;
        let n_slots = ring.ring_len;
        if band_encoded.len() < n_slots * stride
            || k_q8_out.len() < n_slots * head_dim
            || v_q8_out.len() < n_slots * head_dim
            || k_scales_out.len() < n_slots
            || v_scales_out.len() < n_slots
        {
            return Err(QuantError::InvalidShape(
                "decode_band_to_8bit buffer shorter than ring_len".into(),
            ));
        }

        const LEVELS_I8: [i8; 4] = [-126, -42, 42, 126];
        let half_stride = stride / 2;
        for slot in 0..n_slots {
            let k_dst = &mut k_q8_out[slot * head_dim..(slot + 1) * head_dim];
            let v_dst = &mut v_q8_out[slot * head_dim..(slot + 1) * head_dim];
            if !ring.is_valid(slot) {
                k_dst.fill(0);
                v_dst.fill(0);
                k_scales_out[slot] = (0.0, 0.0);
                v_scales_out[slot] = (0.0, 0.0);
                continue;
            }
            let rec = &band_encoded[slot * stride..(slot + 1) * stride];
            let (k_src, v_src) = rec.split_at(half_stride);
            k_scales_out[slot] = unpack_2b_to_8bit(k_src, k_dst, &LEVELS_I8);
            v_scales_out[slot] = unpack_2b_to_8bit(v_src, v_dst, &LEVELS_I8);
        }
        Ok(())
    }
}

impl KvCodec for HqE8KvCodec {
    fn kind(&self) -> KvCodecKind {
        KvCodecKind::HqE8_2b
    }

    fn encoded_bytes(&self, head_dim: usize) -> Result<usize, QuantError> {
        if head_dim == 0 || !head_dim.is_multiple_of(4) {
            return Err(QuantError::InvalidShape(
                "HqE8KvCodec requires head_dim % 4 == 0".into(),
            ));
        }
        Ok(((head_dim * 2).div_ceil(8) + 8) * 2)
    }

    fn encode_kv_head(&self, k: &[f32], v: &[f32], out: &mut [u8]) -> Result<(), QuantError> {
        let d = k.len();
        let total = self.encoded_bytes(d)?;
        if v.len() != d || out.len() != total {
            return Err(QuantError::InvalidShape("HqE8KvCodec encode mismatch".into()));
        }
        let half = total / 2;
        let (k_out, v_out) = out.split_at_mut(half);

        let mut k_rot = k.to_vec();
        let mut v_rot = v.to_vec();
        apply_so4_rotation(&mut k_rot, self.seed, false);
        apply_so4_rotation(&mut v_rot, self.seed, false);

        encode_2b_f32_hdr(&k_rot, k_out);
        encode_2b_f32_hdr(&v_rot, v_out);
        Ok(())
    }

    fn decode_kv_head(
        &self,
        encoded: &[u8],
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), QuantError> {
        let d = k_out.len();
        let total = self.encoded_bytes(d)?;
        if v_out.len() != d || encoded.len() != total {
            return Err(QuantError::InvalidShape("HqE8KvCodec decode mismatch".into()));
        }
        let half = total / 2;
        let (k_src, v_src) = encoded.split_at(half);
        decode_2b_f32_hdr(k_src, k_out);
        decode_2b_f32_hdr(v_src, v_out);
        apply_so4_rotation(k_out, self.seed, true);
        apply_so4_rotation(v_out, self.seed, true);
        Ok(())
    }
}

fn encode_2b_f32_hdr(src: &[f32], dst: &mut [u8]) {
    let mut min_v = src[0];
    let mut max_v = src[0];
    for &x in src {
        if x < min_v {
            min_v = x;
        }
        if x > max_v {
            max_v = x;
        }
    }
    let step = ((max_v - min_v) / 3.0).max(0.0);
    let inv_step = if step > 0.0 { 1.0 / step } else { 0.0 };
    dst[0..4].copy_from_slice(&min_v.to_le_bytes());
    dst[4..8].copy_from_slice(&step.to_le_bytes());
    let packed = &mut dst[8..];
    packed.fill(0);
    for (i, &x) in src.iter().enumerate() {
        let q = if inv_step > 0.0 {
            ((x - min_v) * inv_step).round().clamp(0.0, 3.0) as u8
        } else {
            0
        };
        packed[i >> 2] |= q << ((i & 3) * 2);
    }
}

fn decode_2b_f32_hdr(src: &[u8], out: &mut [f32]) {
    let min_v = f32::from_le_bytes(src[0..4].try_into().unwrap());
    let step = f32::from_le_bytes(src[4..8].try_into().unwrap());
    let packed = &src[8..];
    for (i, slot) in out.iter_mut().enumerate() {
        let q = (packed[i >> 2] >> ((i & 3) * 2)) & 0x03;
        *slot = min_v + (q as f32) * step;
    }
}

fn unpack_2b_to_8bit(src: &[u8], out: &mut [i8], levels: &[i8; 4]) -> (f32, f32) {
    let min_v = f32::from_le_bytes(src[0..4].try_into().unwrap());
    let step = f32::from_le_bytes(src[4..8].try_into().unwrap());
    let packed = &src[8..];
    for (i, slot) in out.iter_mut().enumerate() {
        let q = ((packed[i >> 2] >> ((i & 3) * 2)) & 0x03) as usize;
        *slot = levels[q];
    }
    (step / 84.0, min_v + 1.5 * step)
}

fn encode_uniform_bits(src: &[f32], bits: u8, dst: &mut [u8]) {
    let mut min_v = src[0];
    let mut max_v = src[0];
    for &x in src {
        if x < min_v {
            min_v = x;
        }
        if x > max_v {
            max_v = x;
        }
    }
    let min_q = f16::from_f32(min_v);
    let min_f = min_q.to_f32();
    let levels = ((1u32 << bits) - 1) as f32;
    let step = ((max_v - min_f) / levels).max(0.0);
    let step_q = f16::from_f32(step);
    let step_f = step_q.to_f32();
    let inv_step = if step_f > 0.0 { 1.0 / step_f } else { 0.0 };

    dst[0..2].copy_from_slice(&min_q.to_le_bytes());
    dst[2..4].copy_from_slice(&step_q.to_le_bytes());
    let payload = &mut dst[4..];
    payload.fill(0);
    for (i, &x) in src.iter().enumerate() {
        let q = if inv_step > 0.0 {
            ((x - min_f) * inv_step).round().clamp(0.0, levels) as u32
        } else {
            0
        };
        write_bits_lsb(payload, i * bits as usize, bits as usize, q);
    }
}

fn decode_uniform_bits(src: &[u8], bits: u8, out: &mut [f32]) {
    let min_v = f16::from_le_bytes(src[0..2].try_into().unwrap()).to_f32();
    let step = f16::from_le_bytes(src[2..4].try_into().unwrap()).to_f32();
    let payload = &src[4..];
    for (i, slot) in out.iter_mut().enumerate() {
        let q = read_bits_lsb(payload, i * bits as usize, bits as usize) as f32;
        *slot = min_v + q * step;
    }
}

fn write_bits_lsb(buf: &mut [u8], bit_pos: usize, width: usize, val: u32) {
    for b in 0..width {
        if (val >> b) & 1 != 0 {
            let idx = (bit_pos + b) >> 3;
            let off = (bit_pos + b) & 7;
            buf[idx] |= 1u8 << off;
        }
    }
}

fn read_bits_lsb(buf: &[u8], bit_pos: usize, width: usize) -> u32 {
    let mut val = 0u32;
    for b in 0..width {
        let idx = (bit_pos + b) >> 3;
        let off = (bit_pos + b) & 7;
        val |= (((buf[idx] >> off) & 1) as u32) << b;
    }
    val
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn gaussian_entry(seed: u64, row: usize, col: usize) -> f64 {
    let h0 = splitmix64(seed ^ ((row as u64) << 32) ^ (col as u64));
    let h1 = splitmix64(h0 ^ 0xA076_1D64_78BD_642F);
    let u1 = (((h0 >> 11) as f64) + 0.5) / ((1u64 << 53) as f64);
    let u2 = ((h1 >> 11) as f64) / ((1u64 << 53) as f64);
    (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
}

fn unit_quat(seed: u64) -> [f64; 4] {
    let g0 = gaussian_entry(seed, 0, 0);
    let g1 = gaussian_entry(seed, 0, 1);
    let g2 = gaussian_entry(seed, 0, 2);
    let g3 = gaussian_entry(seed, 0, 3);
    let norm = (g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3).sqrt();
    if norm == 0.0 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let inv = 1.0 / norm;
    [g0 * inv, g1 * inv, g2 * inv, g3 * inv]
}

fn so4_quaternions(seed: u64, block_idx: usize) -> ([f64; 4], [f64; 4]) {
    let s_l = splitmix64(seed ^ (block_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let s_r = splitmix64(s_l ^ 0xD6E8_FEB8_6659_FD93);
    (unit_quat(s_l), unit_quat(s_r))
}

#[inline]
fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn so4_rotate_4(ql: [f64; 4], qr: [f64; 4], v: [f32; 4]) -> [f32; 4] {
    let qr_conj = [qr[0], -qr[1], -qr[2], -qr[3]];
    let v64 = [v[0] as f64, v[1] as f64, v[2] as f64, v[3] as f64];
    let r = quat_mul(quat_mul(ql, v64), qr_conj);
    [r[0] as f32, r[1] as f32, r[2] as f32, r[3] as f32]
}

fn apply_so4_rotation(vec: &mut [f32], seed: u64, inverse: bool) {
    for (b, chunk) in vec.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let (ql, qr) = so4_quaternions(seed, b);
        let (left, right) = if inverse {
            ([ql[0], -ql[1], -ql[2], -ql[3]], [qr[0], -qr[1], -qr[2], -qr[3]])
        } else {
            (ql, qr)
        };
        let v = [chunk[0], chunk[1], chunk[2], chunk[3]];
        let rot = so4_rotate_4(left, right, v);
        chunk.copy_from_slice(&rot);
    }
}

/// Optimal 8-level (3-bit super-constellation) Gaussian Lloyd-Max centroids for 2-bit TCQ.
const TCQ2_LEVELS: [f32; 8] = [
    -2.1519, -1.3439, -0.756, -0.2451, 0.2451, 0.756, 1.3439, 2.1519,
];

/// Pure-Rust 2/4-bit Viterbi trellis KV codec (`SealKV` / `trellis-kv` pattern).
/// Combines SO(4) pre-rotation, RMS normalization, a 4-state Ungerboeck convolutional trellis
/// over an expanded 2^(bits+1) Gaussian Lloyd-Max constellation, and optimal scale refit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrellisKvCodec {
    pub k_bits: u8,
    pub v_bits: u8,
    pub seed: u64,
}

impl Default for TrellisKvCodec {
    fn default() -> Self {
        Self {
            k_bits: 2,
            v_bits: 2,
            seed: 0x5E4C_4B56_0002_0004,
        }
    }
}

impl TrellisKvCodec {
    pub fn new(bits: u8, seed: u64) -> Result<Self, QuantError> {
        Self::new_asymmetric(bits, bits, seed)
    }

    pub fn new_asymmetric(k_bits: u8, v_bits: u8, seed: u64) -> Result<Self, QuantError> {
        if (k_bits != 2 && k_bits != 4) || (v_bits != 2 && v_bits != 4) {
            return Err(QuantError::CodecError(format!(
                "TrellisKvCodec supports 2 or 4 bits, got ({k_bits}, {v_bits})"
            )));
        }
        Ok(Self {
            k_bits,
            v_bits,
            seed,
        })
    }

    #[inline]
    fn vec_encoded_bytes(head_dim: usize, bits: u8) -> usize {
        4 + (head_dim * bits as usize).div_ceil(8)
    }

    /// Encodes a single K or V head vector using exact Viterbi trellis search.
    pub fn encode_vec(&self, src: &[f32], bits: u8, out: &mut [u8]) -> Result<(), QuantError> {
        if bits != 2 && bits != 4 {
            return Err(QuantError::CodecError(format!(
                "TrellisKvCodec bits must be 2 or 4, got {bits}"
            )));
        }
        let d = src.len();
        if d == 0 || !d.is_multiple_of(4) {
            return Err(QuantError::InvalidShape(
                "TrellisKvCodec requires non-empty head_dim % 4 == 0".into(),
            ));
        }
        let need = Self::vec_encoded_bytes(d, bits);
        if out.len() != need {
            return Err(QuantError::InvalidShape(format!(
                "TrellisKvCodec output len {} != expected {need}",
                out.len()
            )));
        }

        let mut rotated = src.to_vec();
        apply_so4_rotation(&mut rotated, self.seed, false);
        encode_trellis_vec(&rotated, bits, out)
    }

    /// Decodes a single K or V head vector encoded by [`Self::encode_vec`].
    pub fn decode_vec(&self, encoded: &[u8], bits: u8, out: &mut [f32]) -> Result<(), QuantError> {
        if bits != 2 && bits != 4 {
            return Err(QuantError::CodecError(format!(
                "TrellisKvCodec bits must be 2 or 4, got {bits}"
            )));
        }
        let d = out.len();
        if d == 0 || !d.is_multiple_of(4) {
            return Err(QuantError::InvalidShape(
                "TrellisKvCodec requires non-empty head_dim % 4 == 0".into(),
            ));
        }
        let need = Self::vec_encoded_bytes(d, bits);
        if encoded.len() != need {
            return Err(QuantError::InvalidShape(format!(
                "TrellisKvCodec input len {} != expected {need}",
                encoded.len()
            )));
        }
        decode_trellis_vec(encoded, bits, out)?;
        apply_so4_rotation(out, self.seed, true);
        Ok(())
    }
}

impl KvCodec for TrellisKvCodec {
    fn kind(&self) -> KvCodecKind {
        KvCodecKind::IsoRot {
            k_bits: self.k_bits,
            v_bits: self.v_bits,
        }
    }

    fn encoded_bytes(&self, head_dim: usize) -> Result<usize, QuantError> {
        if head_dim == 0 || !head_dim.is_multiple_of(4) {
            return Err(QuantError::InvalidShape(
                "TrellisKvCodec requires head_dim % 4 == 0".into(),
            ));
        }
        Ok(Self::vec_encoded_bytes(head_dim, self.k_bits)
            + Self::vec_encoded_bytes(head_dim, self.v_bits))
    }

    fn encode_kv_head(&self, k: &[f32], v: &[f32], out: &mut [u8]) -> Result<(), QuantError> {
        let d = k.len();
        let total = self.encoded_bytes(d)?;
        if v.len() != d || out.len() != total {
            return Err(QuantError::InvalidShape("TrellisKvCodec encode mismatch".into()));
        }
        let k_len = Self::vec_encoded_bytes(d, self.k_bits);
        let (k_dst, v_dst) = out.split_at_mut(k_len);
        self.encode_vec(k, self.k_bits, k_dst)?;
        self.encode_vec(v, self.v_bits, v_dst)
    }

    fn decode_kv_head(
        &self,
        encoded: &[u8],
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), QuantError> {
        let d = k_out.len();
        let total = self.encoded_bytes(d)?;
        if v_out.len() != d || encoded.len() != total {
            return Err(QuantError::InvalidShape("TrellisKvCodec decode mismatch".into()));
        }
        let k_len = Self::vec_encoded_bytes(d, self.k_bits);
        let (k_src, v_src) = encoded.split_at(k_len);
        self.decode_vec(k_src, self.k_bits, k_out)?;
        self.decode_vec(v_src, self.v_bits, v_out)
    }
}

#[inline]
fn trellis_coset_parity(state: usize) -> usize {
    usize::from(state == 1 || state == 2)
}

fn encode_trellis_vec(src: &[f32], bits: u8, dst: &mut [u8]) -> Result<(), QuantError> {
    let d = src.len();
    let mean_sq = src.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (d as f64);
    let rms = mean_sq.sqrt() as f32;
    if rms <= 1e-12 || !rms.is_finite() {
        dst.fill(0);
        return Ok(());
    }

    let levels: &[f32] = if bits == 2 {
        &TCQ2_LEVELS
    } else {
        &crate::tq::TQ5_CENTROIDS
    };
    let n_q = 1usize << bits;
    let inv_rms = 1.0f32 / rms;

    let mut dp = [0.0f64; 4];
    let mut back = vec![[(0u8, 0u8); 4]; d];
    for t in 0..d {
        let u = src[t] * inv_rms;
        let mut ndp = [f64::INFINITY; 4];
        for (s, &cost_s) in dp.iter().enumerate() {
            if !cost_s.is_finite() {
                continue;
            }
            let parity = trellis_coset_parity(s);
            for q in 0..n_q {
                let ns = ((s << 1) | (q & 1)) & 3;
                let lvl = levels[q * 2 + parity];
                let err = (u - lvl) as f64;
                let cand = cost_s + err * err;
                if cand < ndp[ns] {
                    ndp[ns] = cand;
                    back[t][ns] = (s as u8, q as u8);
                }
            }
        }
        dp = ndp;
    }

    let mut cur_s = 0usize;
    let mut best_cost = dp[0];
    for (s, &c) in dp.iter().enumerate().skip(1) {
        if c < best_cost {
            best_cost = c;
            cur_s = s;
        }
    }

    let mut qs = vec![0u8; d];
    for t in (0..d).rev() {
        let (ps, q) = back[t][cur_s];
        qs[t] = q;
        cur_s = ps as usize;
    }
    let init_s = cur_s as u8;

    let mut s_dec = init_s as usize;
    let mut dot_xy = 0.0f64;
    let mut dot_yy = 0.0f64;
    for (t, &q) in qs.iter().enumerate() {
        let parity = trellis_coset_parity(s_dec);
        let c = levels[(q as usize) * 2 + parity] as f64;
        dot_xy += (src[t] as f64) * c;
        dot_yy += c * c;
        s_dec = ((s_dec << 1) | ((q as usize) & 1)) & 3;
    }
    let refit_scale = if dot_yy > 1e-12 {
        ((dot_xy / dot_yy) as f32).max(0.0)
    } else {
        rms
    };
    let scale_f16 = f16::from_f32(refit_scale);
    dst[0..2].copy_from_slice(&scale_f16.to_le_bytes());
    dst[2] = init_s & 3;
    dst[3] = bits;

    let payload = &mut dst[4..];
    payload.fill(0);
    for (t, &q) in qs.iter().enumerate() {
        write_bits_lsb(payload, t * bits as usize, bits as usize, q as u32);
    }
    Ok(())
}

fn decode_trellis_vec(src: &[u8], bits: u8, out: &mut [f32]) -> Result<(), QuantError> {
    let hdr_bytes: [u8; 2] = src[0..2]
        .try_into()
        .map_err(|_| QuantError::InvalidShape("TrellisKvCodec header truncated".into()))?;
    let scale = f16::from_le_bytes(hdr_bytes).to_f32();
    let mut state = (src[2] & 3) as usize;
    let levels: &[f32] = if bits == 2 {
        &TCQ2_LEVELS
    } else {
        &crate::tq::TQ5_CENTROIDS
    };
    let payload = &src[4..];
    for (t, slot) in out.iter_mut().enumerate() {
        let q = read_bits_lsb(payload, t * bits as usize, bits as usize) as usize;
        let parity = trellis_coset_parity(state);
        *slot = scale * levels[q * 2 + parity];
        state = ((state << 1) | (q & 1)) & 3;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_gaussian(n: usize, seed: u64) -> Vec<f32> {
        (0..n)
            .map(|i| gaussian_entry(seed, i, 7) as f32)
            .collect()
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
        (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
    }

    fn mse(a: &[f32], b: &[f32]) -> f32 {
        let s: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = (x - y) as f64;
                d * d
            })
            .sum();
        (s / a.len() as f64) as f32
    }

    #[test]
    fn trellis_kv_2bit_and_4bit_roundtrip_and_beat_scalar_uniform() {
        let d = 128usize;
        let k = synthetic_gaussian(d, 0x1122_3344_5566_7788);
        let v = synthetic_gaussian(d, 0x8877_6655_4433_2211);

        let c2 = TrellisKvCodec::new(2, 0xA7A0_0002).unwrap();
        let mut buf2 = vec![0u8; c2.encoded_bytes(d).unwrap()];
        assert_eq!(buf2.len(), 2 * (4 + 32));
        c2.encode_kv_head(&k, &v, &mut buf2).unwrap();
        let mut k2 = vec![0.0f32; d];
        let mut v2 = vec![0.0f32; d];
        c2.decode_kv_head(&buf2, &mut k2, &mut v2).unwrap();

        let cos_k2 = cosine_sim(&k, &k2);
        let cos_v2 = cosine_sim(&v, &v2);
        assert!(cos_k2 > 0.93, "2-bit trellis K cosine {cos_k2} too low");
        assert!(cos_v2 > 0.93, "2-bit trellis V cosine {cos_v2} too low");

        let mut scalar_buf = vec![0u8; 8 + d / 4];
        encode_2b_f32_hdr(&k, &mut scalar_buf);
        let mut k_scalar = vec![0.0f32; d];
        decode_2b_f32_hdr(&scalar_buf, &mut k_scalar);
        let mse_tcq2 = mse(&k, &k2);
        let mse_scalar2 = mse(&k, &k_scalar);
        assert!(
            mse_tcq2 < mse_scalar2,
            "2-bit Viterbi MSE {mse_tcq2} should beat scalar uniform MSE {mse_scalar2}"
        );

        let c4 = TrellisKvCodec::new(4, 0xA7A0_0004).unwrap();
        let mut buf4 = vec![0u8; c4.encoded_bytes(d).unwrap()];
        assert_eq!(buf4.len(), 2 * (4 + 64));
        c4.encode_kv_head(&k, &v, &mut buf4).unwrap();
        let mut k4 = vec![0.0f32; d];
        let mut v4 = vec![0.0f32; d];
        c4.decode_kv_head(&buf4, &mut k4, &mut v4).unwrap();
        assert!(
            cosine_sim(&k, &k4) > 0.994,
            "4-bit trellis K cosine {} too low",
            cosine_sim(&k, &k4)
        );
        assert!(
            cosine_sim(&v, &v4) > 0.994,
            "4-bit trellis V cosine {} too low",
            cosine_sim(&v, &v4)
        );
        assert!(mse(&k, &k4) < mse_tcq2);

        let casym = TrellisKvCodec::new_asymmetric(4, 2, 0xBEEF).unwrap();
        let mut basym = vec![0u8; casym.encoded_bytes(d).unwrap()];
        casym.encode_kv_head(&k, &v, &mut basym).unwrap();
        let mut ko = vec![0.0f32; d];
        let mut vo = vec![0.0f32; d];
        casym.decode_kv_head(&basym, &mut ko, &mut vo).unwrap();
        assert!(cosine_sim(&k, &ko) > 0.994);
        assert!(cosine_sim(&v, &vo) > 0.93);
    }
}

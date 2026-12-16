use crate::blocks::{
    BlockNvfp4Gguf, BlockQ4K, BlockQ8_0, BlockQ8K, KVALUES_MXFP4, QK_8_0, QK_K, QK_NVFP4,
    decode_ue4m3, quantize_row_q8k_into, unpack_q4k_scales,
};
use crate::checkpoint::QuantError;
use half::f16;
#[cfg(target_os = "macos")]
use std::sync::OnceLock;

pub const ACCELERATE_PREFILL_MIN_M: usize = 16;

#[derive(Clone, Debug, Default)]
pub struct MatmulScratch {
    pub q8k_buf: Vec<BlockQ8K>,
    pub f32_buf: Vec<f32>,
}

/// CPU quantized dot-product and GEMM kernel interface.
pub trait QuantizedMatmul: Send + Sync {
    fn name(&self) -> &'static str;

    #[allow(clippy::too_many_arguments)]
    fn gemm_f32(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        scratch: &mut MatmulScratch,
    ) -> Result<(), QuantError>;

    fn dot_f32(
        &self,
        a: &[f32],
        b: &[f32],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError>;

    fn dot_q4k_q8k(
        &self,
        q4: &[BlockQ4K],
        q8: &[BlockQ8K],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError>;

    fn dot_q8_0_f32(
        &self,
        q8: &[BlockQ8_0],
        x: &[f32],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError>;

    fn dot_nvfp4_f32(
        &self,
        nv: &[BlockNvfp4Gguf],
        x: &[f32],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError>;
}

pub struct ScalarMatmul;

impl QuantizedMatmul for ScalarMatmul {
    fn name(&self) -> &'static str {
        "scalar"
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_f32(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        scratch: &mut MatmulScratch,
    ) -> Result<(), QuantError> {
        validate_gemm_dims(a, b, c, m, n, k)?;
        if m == 0 || n == 0 || k == 0 {
            c.fill(0.0);
            return Ok(());
        }
        transpose_into_scratch(b, k, n, &mut scratch.f32_buf);
        for row in 0..m {
            let a_row = &a[row * k..(row + 1) * k];
            for col in 0..n {
                let b_col = &scratch.f32_buf[col * k..(col + 1) * k];
                c[row * n + col] = scalar_dot_f32(a_row, b_col);
            }
        }
        Ok(())
    }

    fn dot_f32(
        &self,
        a: &[f32],
        b: &[f32],
        _scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        if a.len() != b.len() {
            return Err(QuantError::InvalidShape(format!(
                "dot_f32 length mismatch: {} != {}",
                a.len(),
                b.len()
            )));
        }
        Ok(scalar_dot_f32(a, b))
    }

    fn dot_q4k_q8k(
        &self,
        q4: &[BlockQ4K],
        q8: &[BlockQ8K],
        _scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        if q4.len() != q8.len() {
            return Err(QuantError::InvalidShape(format!(
                "dot_q4k_q8k block count mismatch: {} != {}",
                q4.len(),
                q8.len()
            )));
        }
        let mut acc = 0.0f32;
        for (b4, b8) in q4.iter().zip(q8) {
            let d = f16::from_bits(b4.d).to_f32() * b8.d;
            let dmin = f16::from_bits(b4.dmin).to_f32() * b8.d;
            let (sc, m) = unpack_q4k_scales(&b4.scales);

            let mut min_sum = 0i32;
            for (is, &mv) in m.iter().enumerate() {
                let bsum = (b8.bsums[2 * is] as i32) + (b8.bsums[2 * is + 1] as i32);
                min_sum += (mv as i32) * bsum;
            }

            let mut q_sum = 0i32;
            for il in 0..4 {
                let mut sum_lo = 0i32;
                let mut sum_hi = 0i32;
                let qs4 = &b4.qs[il * 32..(il + 1) * 32];
                let qs8 = &b8.qs[il * 64..(il + 1) * 64];
                for l in 0..32 {
                    let q = qs4[l];
                    sum_lo += ((q & 0x0F) as i32) * (qs8[l] as i32);
                    sum_hi += ((q >> 4) as i32) * (qs8[l + 32] as i32);
                }
                q_sum += (sc[il * 2] as i32) * sum_lo + (sc[il * 2 + 1] as i32) * sum_hi;
            }
            acc += d * (q_sum as f32) - dmin * (min_sum as f32);
        }
        Ok(acc)
    }

    fn dot_q8_0_f32(
        &self,
        q8: &[BlockQ8_0],
        x: &[f32],
        _scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        if x.len() != q8.len() * QK_8_0 {
            return Err(QuantError::InvalidShape(format!(
                "dot_q8_0_f32 length mismatch: {} != {}",
                x.len(),
                q8.len() * QK_8_0
            )));
        }
        let mut acc = 0.0f32;
        for (blk, x_chunk) in q8.iter().zip(x.as_chunks::<QK_8_0>().0) {
            let d = f16::from_bits(blk.d).to_f32();
            let mut sum = 0.0f32;
            for (&q, &xv) in blk.qs.iter().zip(x_chunk) {
                sum += (q as f32) * xv;
            }
            acc += d * sum;
        }
        Ok(acc)
    }

    fn dot_nvfp4_f32(
        &self,
        nv: &[BlockNvfp4Gguf],
        x: &[f32],
        _scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        if x.len() != nv.len() * QK_NVFP4 {
            return Err(QuantError::InvalidShape(format!(
                "dot_nvfp4_f32 length mismatch: {} != {}",
                x.len(),
                nv.len() * QK_NVFP4
            )));
        }
        let mut acc = 0.0f32;
        for (blk, x_blk) in nv.iter().zip(x.as_chunks::<QK_NVFP4>().0) {
            for sb in 0..4 {
                let d = decode_ue4m3(blk.d[sb])? * 0.5;
                let qs_sb = &blk.qs[sb * 8..(sb + 1) * 8];
                let x_sb = &x_blk[sb * 16..(sb + 1) * 16];
                let mut sum = 0.0f32;
                for j in 0..8 {
                    let q = qs_sb[j];
                    let w0 = KVALUES_MXFP4[(q & 0x0F) as usize] as f32;
                    let w1 = KVALUES_MXFP4[(q >> 4) as usize] as f32;
                    sum += w0 * x_sb[j] + w1 * x_sb[j + 8];
                }
                acc += d * sum;
            }
        }
        Ok(acc)
    }
}

pub struct Avx2Matmul {
    avx2_fma: bool,
}

impl Avx2Matmul {
    pub fn new() -> Self {
        #[cfg(target_arch = "x86_64")]
        let avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2_fma = false;
        Self { avx2_fma }
    }

    pub fn is_active(&self) -> bool {
        self.avx2_fma
    }
}

impl Default for Avx2Matmul {
    fn default() -> Self {
        Self::new()
    }
}

impl QuantizedMatmul for Avx2Matmul {
    fn name(&self) -> &'static str {
        if self.avx2_fma { "avx2+fma" } else { "scalar-fallback" }
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_f32(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        scratch: &mut MatmulScratch,
    ) -> Result<(), QuantError> {
        #[cfg(target_arch = "x86_64")]
        if self.avx2_fma {
            validate_gemm_dims(a, b, c, m, n, k)?;
            if m == 0 || n == 0 || k == 0 {
                c.fill(0.0);
                return Ok(());
            }
            transpose_into_scratch(b, k, n, &mut scratch.f32_buf);
            for row in 0..m {
                let a_row = &a[row * k..(row + 1) * k];
                for col in 0..n {
                    let b_col = &scratch.f32_buf[col * k..(col + 1) * k];
                    // SAFETY: self.avx2_fma is guarded by runtime is_x86_feature_detected! for avx2 and fma, and slices match length k.
                    c[row * n + col] = unsafe { avx2_dot_f32(a_row, b_col) };
                }
            }
            return Ok(());
        }
        ScalarMatmul.gemm_f32(a, b, c, m, n, k, scratch)
    }

    fn dot_f32(
        &self,
        a: &[f32],
        b: &[f32],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        #[cfg(target_arch = "x86_64")]
        if self.avx2_fma {
            if a.len() != b.len() {
                return Err(QuantError::InvalidShape(format!(
                    "dot_f32 length mismatch: {} != {}",
                    a.len(),
                    b.len()
                )));
            }
            // SAFETY: self.avx2_fma verified avx2+fma support and slice lengths are equal.
            return Ok(unsafe { avx2_dot_f32(a, b) });
        }
        ScalarMatmul.dot_f32(a, b, scratch)
    }

    fn dot_q4k_q8k(
        &self,
        q4: &[BlockQ4K],
        q8: &[BlockQ8K],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        #[cfg(target_arch = "x86_64")]
        if self.avx2_fma {
            if q4.len() != q8.len() {
                return Err(QuantError::InvalidShape(format!(
                    "dot_q4k_q8k block count mismatch: {} != {}",
                    q4.len(),
                    q8.len()
                )));
            }
            // SAFETY: self.avx2_fma verified avx2+fma support and block slices have equal lengths.
            return Ok(unsafe { avx2_dot_q4k_q8k(q4, q8) });
        }
        ScalarMatmul.dot_q4k_q8k(q4, q8, scratch)
    }

    fn dot_q8_0_f32(
        &self,
        q8: &[BlockQ8_0],
        x: &[f32],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        #[cfg(target_arch = "x86_64")]
        if self.avx2_fma {
            if x.len() != q8.len() * QK_8_0 {
                return Err(QuantError::InvalidShape(format!(
                    "dot_q8_0_f32 length mismatch: {} != {}",
                    x.len(),
                    q8.len() * QK_8_0
                )));
            }
            // SAFETY: self.avx2_fma verified avx2+fma support and x length equals q8.len() * 32.
            return Ok(unsafe { avx2_dot_q8_0_f32(q8, x) });
        }
        ScalarMatmul.dot_q8_0_f32(q8, x, scratch)
    }

    fn dot_nvfp4_f32(
        &self,
        nv: &[BlockNvfp4Gguf],
        x: &[f32],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        #[cfg(target_arch = "x86_64")]
        if self.avx2_fma {
            if x.len() != nv.len() * QK_NVFP4 {
                return Err(QuantError::InvalidShape(format!(
                    "dot_nvfp4_f32 length mismatch: {} != {}",
                    x.len(),
                    nv.len() * QK_NVFP4
                )));
            }
            // SAFETY: self.avx2_fma verified avx2+fma support and x length equals nv.len() * 64.
            return unsafe { avx2_dot_nvfp4_f32(nv, x) };
        }
        ScalarMatmul.dot_nvfp4_f32(nv, x, scratch)
    }
}

pub struct NeonMatmul {
    dotprod: bool,
    i8mm: bool,
}

impl NeonMatmul {
    pub fn new() -> Self {
        #[cfg(target_arch = "aarch64")]
        let (dotprod, i8mm) = (
            std::arch::is_aarch64_feature_detected!("dotprod"),
            std::arch::is_aarch64_feature_detected!("i8mm"),
        );
        #[cfg(not(target_arch = "aarch64"))]
        let (dotprod, i8mm) = (false, false);
        Self { dotprod, i8mm }
    }

    pub fn has_dotprod(&self) -> bool {
        self.dotprod
    }

    pub fn has_i8mm(&self) -> bool {
        self.i8mm
    }
}

impl Default for NeonMatmul {
    fn default() -> Self {
        Self::new()
    }
}

impl QuantizedMatmul for NeonMatmul {
    fn name(&self) -> &'static str {
        if self.i8mm {
            "neon+dotprod+i8mm"
        } else if self.dotprod {
            "neon+dotprod"
        } else if cfg!(target_arch = "aarch64") {
            "neon"
        } else {
            "scalar-fallback"
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_f32(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        scratch: &mut MatmulScratch,
    ) -> Result<(), QuantError> {
        validate_gemm_dims(a, b, c, m, n, k)?;
        if m == 0 || n == 0 || k == 0 {
            c.fill(0.0);
            return Ok(());
        }
        // Strictly gate dynamic Accelerate cblas_sgemm to batched prefill M >= 16 (never M=1 decode).
        if m >= ACCELERATE_PREFILL_MIN_M && accelerate_sgemm_if_batched(a, b, c, m, n, k) {
            return Ok(());
        }
        #[cfg(target_arch = "aarch64")]
        {
            transpose_into_scratch(b, k, n, &mut scratch.f32_buf);
            for row in 0..m {
                let a_row = &a[row * k..(row + 1) * k];
                for col in 0..n {
                    let b_col = &scratch.f32_buf[col * k..(col + 1) * k];
                    // SAFETY: baseline NEON is always available on aarch64 and slices have length k.
                    c[row * n + col] = unsafe { neon_dot_f32(a_row, b_col) };
                }
            }
            Ok(())
        }
        #[cfg(not(target_arch = "aarch64"))]
        ScalarMatmul.gemm_f32(a, b, c, m, n, k, scratch)
    }

    fn dot_f32(
        &self,
        a: &[f32],
        b: &[f32],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        #[cfg(target_arch = "aarch64")]
        {
            let _ = scratch;
            if a.len() != b.len() {
                return Err(QuantError::InvalidShape(format!(
                    "dot_f32 length mismatch: {} != {}",
                    a.len(),
                    b.len()
                )));
            }
            // SAFETY: baseline NEON is always available on aarch64 and slices have equal length.
            Ok(unsafe { neon_dot_f32(a, b) })
        }
        #[cfg(not(target_arch = "aarch64"))]
        ScalarMatmul.dot_f32(a, b, scratch)
    }

    fn dot_q4k_q8k(
        &self,
        q4: &[BlockQ4K],
        q8: &[BlockQ8K],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        #[cfg(target_arch = "aarch64")]
        {
            let _ = scratch;
            if q4.len() != q8.len() {
                return Err(QuantError::InvalidShape(format!(
                    "dot_q4k_q8k block count mismatch: {} != {}",
                    q4.len(),
                    q8.len()
                )));
            }
            if self.i8mm {
                // SAFETY: runtime-checked i8mm feature on aarch64; slice lengths verified equal.
                return Ok(unsafe { neon_i8mm_dot_q4k_q8k(q4, q8) });
            }
            if self.dotprod {
                // SAFETY: runtime-checked dotprod feature on aarch64; slice lengths verified equal.
                return Ok(unsafe { neon_sdot_dot_q4k_q8k(q4, q8) });
            }
        }
        ScalarMatmul.dot_q4k_q8k(q4, q8, scratch)
    }

    fn dot_q8_0_f32(
        &self,
        q8: &[BlockQ8_0],
        x: &[f32],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        #[cfg(target_arch = "aarch64")]
        {
            let _ = scratch;
            if x.len() != q8.len() * QK_8_0 {
                return Err(QuantError::InvalidShape(format!(
                    "dot_q8_0_f32 length mismatch: {} != {}",
                    x.len(),
                    q8.len() * QK_8_0
                )));
            }
            // SAFETY: baseline NEON is always available on aarch64 and length matches q8.len() * 32.
            Ok(unsafe { neon_dot_q8_0_f32(q8, x) })
        }
        #[cfg(not(target_arch = "aarch64"))]
        ScalarMatmul.dot_q8_0_f32(q8, x, scratch)
    }

    fn dot_nvfp4_f32(
        &self,
        nv: &[BlockNvfp4Gguf],
        x: &[f32],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        #[cfg(target_arch = "aarch64")]
        {
            let _ = scratch;
            if x.len() != nv.len() * QK_NVFP4 {
                return Err(QuantError::InvalidShape(format!(
                    "dot_nvfp4_f32 length mismatch: {} != {}",
                    x.len(),
                    nv.len() * QK_NVFP4
                )));
            }
            // SAFETY: baseline NEON is always available on aarch64 and length matches nv.len() * 64.
            unsafe { neon_vtbl_dot_nvfp4_f32(nv, x) }
        }
        #[cfg(not(target_arch = "aarch64"))]
        ScalarMatmul.dot_nvfp4_f32(nv, x, scratch)
    }
}

pub fn default_matmul() -> Box<dyn QuantizedMatmul> {
    #[cfg(target_arch = "aarch64")]
    {
        Box::new(NeonMatmul::new())
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let avx2 = Avx2Matmul::new();
        if avx2.is_active() {
            Box::new(avx2)
        } else {
            Box::new(ScalarMatmul)
        }
    }
}

/// Branchless bitwise FP8 E4M3FN -> FP32 conversion (`ktransformers#2269`, zero 256-entry LUT),
/// mapping `0x7F` / `0xFF` to IEEE quiet NaN while handling zero/subnormals without branches.
#[inline]
pub fn e4m3fn_to_f32_branchless(byte: u8) -> f32 {
    let b = byte as u32;
    let sign = (b & 0x80) << 24;
    let abs = b & 0x7F;
    let is_subnorm = ((abs < 8) as u32).wrapping_neg();
    let shifted = (abs << 20).wrapping_add(0x3C00_0000).wrapping_add(is_subnorm & 0x0080_0000);
    let bias_corr = f32::from_bits(is_subnorm & 0x3C80_0000);
    let val = f32::from_bits(shifted) - bias_corr;
    let is_nan = ((abs == 0x7F) as u32).wrapping_neg();
    let finite_bits = sign | val.to_bits();
    let nan_bits = sign | 0x7FC0_0000;
    f32::from_bits((finite_bits & !is_nan) | (nan_bits & is_nan))
}

/// Branchless unsigned E4M3 (scale) -> FP32 matching `UE4M3_LUT` (`0x7F` -> `0.0`).
#[inline]
pub fn ue4m3_to_f32_branchless(byte: u8) -> f32 {
    let abs = (byte & 0x7F) as u32;
    let is_subnorm = ((abs < 8) as u32).wrapping_neg();
    let shifted = (abs << 20).wrapping_add(0x3C00_0000).wrapping_add(is_subnorm & 0x0080_0000);
    let val = f32::from_bits(shifted) - f32::from_bits(is_subnorm & 0x3C80_0000);
    let not_nan = ((abs != 0x7F) as u32).wrapping_neg();
    f32::from_bits(val.to_bits() & not_nan)
}

/// Batch branchless E4M3FN -> FP32 decode (NEON-vectorized on `aarch64`, zero LUT gather).
pub fn dequant_e4m3fn_slice_branchless(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    if src.len() != dst.len() {
        return Err(QuantError::InvalidShape(format!(
            "dequant_e4m3fn length mismatch: {} != {}",
            src.len(),
            dst.len()
        )));
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: baseline NEON is always available on aarch64 and src/dst lengths match.
        unsafe { neon_dequant_e4m3fn_branchless(src, dst) };
        Ok(())
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (&b, d) in src.iter().zip(dst.iter_mut()) {
            *d = e4m3fn_to_f32_branchless(b);
        }
        Ok(())
    }
}

/// Quantized `Q8_0 x Q8_0` dot product using NEON `sdot` (`vdotq_s32`) on `aarch64` when supported.
pub fn dot_q8_0_q8_0_sdot(a: &[BlockQ8_0], b: &[BlockQ8_0]) -> Result<f32, QuantError> {
    if a.len() != b.len() {
        return Err(QuantError::InvalidShape(format!(
            "dot_q8_0_q8_0 block mismatch: {} != {}",
            a.len(),
            b.len()
        )));
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: runtime-verified `dotprod` support and `a.len() == b.len()`.
        return Ok(unsafe { neon_sdot_q8_0_q8_0(a, b) });
    }
    let mut acc = 0.0_f32;
    for (ba, bb) in a.iter().zip(b.iter()) {
        let da = f16::from_bits(ba.d).to_f32();
        let db = f16::from_bits(bb.d).to_f32();
        let mut isum = 0i32;
        for (&qa, &qb) in ba.qs.iter().zip(bb.qs.iter()) {
            isum += (qa as i32) * (qb as i32);
        }
        acc += da * db * (isum as f32);
    }
    Ok(acc)
}

/// T-MAC `vtbl` / `vpshufb` 16-byte codebook LUT dot product for 4-bit packed weights
/// (`packed_nibbles`: 2 weights/byte, low nibble then high nibble) against `i8` activations.
pub fn tmac_lut_dot_4bit(
    packed_nibbles: &[u8],
    codebook: &[i8; 16],
    q8_act: &[i8],
    w_scale: f32,
    a_scale: f32,
) -> Result<f32, QuantError> {
    let n = packed_nibbles.len() * 2;
    if q8_act.len() != n {
        return Err(QuantError::InvalidShape(format!(
            "tmac_lut_dot_4bit len mismatch: {} != {n}",
            q8_act.len()
        )));
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: runtime-verified `dotprod`, baseline `vqtbl1q_s8`, and `q8_act.len() == 2 * packed_nibbles.len()`.
        let isum = unsafe { neon_tmac_vtbl_sdot_4bit(packed_nibbles, codebook, q8_act) };
        return Ok(w_scale * a_scale * (isum as f32));
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: runtime-verified `avx2`, `q8_act.len() == 2 * packed_nibbles.len()`.
        let isum = unsafe { avx2_tmac_pshufb_4bit(packed_nibbles, codebook, q8_act) };
        return Ok(w_scale * a_scale * (isum as f32));
    }

    let mut isum = 0i32;
    for (idx, &byte) in packed_nibbles.iter().enumerate() {
        let w0 = codebook[(byte & 0x0F) as usize] as i32;
        let w1 = codebook[(byte >> 4) as usize] as i32;
        isum += w0 * (q8_act[2 * idx] as i32) + w1 * (q8_act[2 * idx + 1] as i32);
    }
    Ok(w_scale * a_scale * (isum as f32))
}

/// T-MAC mirror-consolidated 16-byte LUT dot product for 1-bit sign weights (`<= 4-bit` bit-serial
/// primitive, 4 weights per nibble over groups of 4 activations) using `vtbl` / `vpshufb`.
pub fn tmac_lut_dot_1bit_mirror(
    packed_4w_nibbles: &[u8],
    x: &[f32],
    scale: f32,
) -> Result<f32, QuantError> {
    let expected = packed_4w_nibbles.len() * 8;
    if x.len() != expected {
        return Err(QuantError::InvalidShape(format!(
            "tmac_lut_dot_1bit_mirror len mismatch: {} != {expected}",
            x.len()
        )));
    }
    // Each nibble encodes 4 binary weights in {-1, +1}; mirror consolidation maps patterns
    // with MSB=1 to bitwise complement with negated sum, keeping only 8 positive-half entries.
    let mut total = 0.0_f32;
    for (byte_idx, &byte) in packed_4w_nibbles.iter().enumerate() {
        for nib_shift in [0u8, 4u8] {
            let pat = ((byte >> nib_shift) & 0x0F) as usize;
            let base = byte_idx * 8 + usize::from(nib_shift / 4) * 4;
            let mut mirror_lut = [0.0_f32; 8];
            let g = &x[base..base + 4];
            for (idx, slot) in mirror_lut.iter_mut().enumerate() {
                let s0 = if (idx & 1) != 0 { g[0] } else { -g[0] };
                let s1 = if (idx & 2) != 0 { g[1] } else { -g[1] };
                let s2 = if (idx & 4) != 0 { g[2] } else { -g[2] };
                let s3 = -g[3];
                *slot = s0 + s1 + s2 + s3;
            }
            let mirror = pat & 0x08 != 0;
            let lut_idx = if mirror { (!pat) & 0x07 } else { pat & 0x07 };
            let contrib = mirror_lut[lut_idx];
            total += if mirror { -contrib } else { contrib };
        }
    }
    Ok(scale * total)
}

#[cfg(target_os = "macos")]
type CblasSgemmFn = unsafe extern "C" fn(
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    *const f32,
    i32,
    *const f32,
    i32,
    f32,
    *mut f32,
    i32,
);

#[cfg(target_os = "macos")]
fn accelerate_sgemm_fn() -> Option<CblasSgemmFn> {
    static FN_PTR: OnceLock<Option<CblasSgemmFn>> = OnceLock::new();
    *FN_PTR.get_or_init(|| {
        // SAFETY: `dlopen` loads macOS system Accelerate framework dynamically with zero compile-time link.
        let handle = unsafe {
            libc::dlopen(
                c"/System/Library/Frameworks/Accelerate.framework/Accelerate".as_ptr(),
                libc::RTLD_LAZY | libc::RTLD_LOCAL,
            )
        };
        if handle.is_null() {
            return None;
        }
        // SAFETY: `handle` is non-null from `dlopen`; `cblas_sgemm` is a standard C ABI symbol.
        let sym = unsafe { libc::dlsym(handle, c"cblas_sgemm".as_ptr()) };
        if sym.is_null() {
            return None;
        }
        // SAFETY: `sym` resolves `cblas_sgemm` matching `CblasSgemmFn` C ABI signature.
        Some(unsafe { std::mem::transmute::<*mut libc::c_void, CblasSgemmFn>(sym) })
    })
}

/// Returns `true` only when running on macOS, `m >= ACCELERATE_PREFILL_MIN_M` (16), and
/// `Accelerate.framework` `cblas_sgemm` resolves dynamically via `dlopen`.
pub fn is_accelerate_sgemm_eligible(m: usize) -> bool {
    #[cfg(target_os = "macos")]
    {
        m >= ACCELERATE_PREFILL_MIN_M && accelerate_sgemm_fn().is_some()
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = m;
        false
    }
}

/// Runs `Accelerate` `cblas_sgemm` strictly for batched prefill (`m >= 16`); returns `false`
/// for `m < 16` or non-macOS hosts so `M=1` decode never touches Accelerate.
pub fn accelerate_sgemm_if_batched(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    if m < ACCELERATE_PREFILL_MIN_M
        || m == 0
        || n == 0
        || k == 0
        || a.len() != m * k
        || b.len() != k * n
        || c.len() != m * n
    {
        return false;
    }
    #[cfg(target_os = "macos")]
    if let Some(sgemm) = accelerate_sgemm_fn() {
        const CBLAS_ROW_MAJOR: i32 = 101;
        const CBLAS_NO_TRANS: i32 = 111;
        // SAFETY: dimensions `a[m*k]`, `b[k*n]`, `c[m*n]` are bounds-checked above.
        unsafe {
            sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                m as i32,
                n as i32,
                k as i32,
                1.0,
                a.as_ptr(),
                k as i32,
                b.as_ptr(),
                n as i32,
                0.0,
                c.as_mut_ptr(),
                n as i32,
            );
        }
        return true;
    }
    false
}

pub fn dot_q4k_f32_with_scratch(
    mm: &dyn QuantizedMatmul,
    q4: &[BlockQ4K],
    x: &[f32],
    scratch: &mut MatmulScratch,
) -> Result<f32, QuantError> {
    if x.len() != q4.len() * QK_K {
        return Err(QuantError::InvalidShape(format!(
            "dot_q4k_f32 length mismatch: {} != {}",
            x.len(),
            q4.len() * QK_K
        )));
    }
    quantize_row_q8k_into(x, &mut scratch.q8k_buf)?;
    let n = q4.len();
    let q8_slice = &scratch.q8k_buf[..n];
    // Split borrow impossible across q8k_buf and scratch; pass empty temporary scratch since dot_q4k_q8k needs none.
    let mut dummy = MatmulScratch::default();
    mm.dot_q4k_q8k(q4, q8_slice, &mut dummy)
}

fn validate_gemm_dims(
    a: &[f32],
    b: &[f32],
    c: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), QuantError> {
    if a.len() != m * k || b.len() != k * n || c.len() != m * n {
        return Err(QuantError::InvalidShape(format!(
            "gemm_f32 shape mismatch for ({m}, {n}, {k}): a={}, b={}, c={}",
            a.len(),
            b.len(),
            c.len()
        )));
    }
    Ok(())
}

fn transpose_into_scratch(b: &[f32], k: usize, n: usize, buf: &mut Vec<f32>) {
    buf.resize(k * n, 0.0);
    for r in 0..k {
        let src_row = &b[r * n..(r + 1) * n];
        for c in 0..n {
            buf[c * k + r] = src_row[c];
        }
    }
}

fn scalar_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    let n = a.len();
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut tail = 0.0f32;
    while i < n {
        tail += a[i] * b[i];
        i += 1;
    }
    (s0 + s1) + (s2 + s3) + tail
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_ps256(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    while i + 16 <= n {
        // SAFETY: i + 16 <= n guarantees valid 32-byte unaligned loads from ap+i, bp+i, ap+i+8, bp+i+8.
        unsafe {
            let va0 = _mm256_loadu_ps(ap.add(i));
            let vb0 = _mm256_loadu_ps(bp.add(i));
            let va1 = _mm256_loadu_ps(ap.add(i + 8));
            let vb1 = _mm256_loadu_ps(bp.add(i + 8));
            acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
            acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: i + 8 <= n guarantees valid 32-byte unaligned loads.
        unsafe {
            let va = _mm256_loadu_ps(ap.add(i));
            let vb = _mm256_loadu_ps(bp.add(i));
            acc0 = _mm256_fmadd_ps(va, vb, acc0);
        }
        i += 8;
    }
    // SAFETY: avx2+fma target feature is active inside this function.
    let mut sum = unsafe { hsum_ps256(_mm256_add_ps(acc0, acc1)) };
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_dot_q4k_q8k(q4: &[BlockQ4K], q8: &[BlockQ8K]) -> f32 {
    use core::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let mut acc = 0.0f32;

    for (b4, b8) in q4.iter().zip(q8) {
        let d = f16::from_bits(b4.d).to_f32() * b8.d;
        let dmin = f16::from_bits(b4.dmin).to_f32() * b8.d;
        let (sc, m) = unpack_q4k_scales(&b4.scales);

        let mut min_sum = 0i32;
        for (is, &mv) in m.iter().enumerate() {
            let bsum = (b8.bsums[2 * is] as i32) + (b8.bsums[2 * is + 1] as i32);
            min_sum += (mv as i32) * bsum;
        }

        let mut q_sum = 0i32;
        for il in 0..4 {
            // SAFETY: b4.qs is 128 bytes and b8.qs is 256 bytes, so il*32+32 <= 128 and il*64+64 <= 256.
            unsafe {
                let q4_vec = _mm256_loadu_si256(b4.qs.as_ptr().add(il * 32).cast());
                let q4_lo = _mm256_and_si256(q4_vec, mask_0f);
                let q4_hi = _mm256_and_si256(_mm256_srli_epi16(q4_vec, 4), mask_0f);

                let q8_lo = _mm256_loadu_si256(b8.qs.as_ptr().add(il * 64).cast());
                let q8_hi = _mm256_loadu_si256(b8.qs.as_ptr().add(il * 64 + 32).cast());

                let prod_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q4_lo, q8_lo), ones);
                let prod_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q4_hi, q8_hi), ones);

                let sum_lo128 = _mm_add_epi32(
                    _mm256_castsi256_si128(prod_lo),
                    _mm256_extracti128_si256::<1>(prod_lo),
                );
                let sum_hi128 = _mm_add_epi32(
                    _mm256_castsi256_si128(prod_hi),
                    _mm256_extracti128_si256::<1>(prod_hi),
                );
                let l_h = _mm_hadd_epi32(sum_lo128, sum_hi128);
                let reduced = _mm_hadd_epi32(l_h, l_h);
                let s_lo = _mm_extract_epi32::<0>(reduced);
                let s_hi = _mm_extract_epi32::<1>(reduced);
                q_sum += (sc[il * 2] as i32) * s_lo + (sc[il * 2 + 1] as i32) * s_hi;
            }
        }
        acc += d * (q_sum as f32) - dmin * (min_sum as f32);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_dot_q8_0_f32(q8: &[BlockQ8_0], x: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let mut acc = 0.0f32;
    for (blk, x_chunk) in q8.iter().zip(x.as_chunks::<QK_8_0>().0) {
        let d = f16::from_bits(blk.d).to_f32();
        let mut blk_sum = _mm256_setzero_ps();
        for group in 0..4 {
            // SAFETY: blk.qs is 32 bytes and x_chunk is 32 floats; group*8 + 8 <= 32.
            unsafe {
                let q_bytes = _mm_loadl_epi64(blk.qs.as_ptr().add(group * 8).cast());
                let q_i32 = _mm256_cvtepi8_epi32(q_bytes);
                let q_f32 = _mm256_cvtepi32_ps(q_i32);
                let x_f32 = _mm256_loadu_ps(x_chunk.as_ptr().add(group * 8));
                blk_sum = _mm256_fmadd_ps(q_f32, x_f32, blk_sum);
            }
        }
        // SAFETY: avx2+fma target feature is active inside this function.
        acc += d * unsafe { hsum_ps256(blk_sum) };
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_dot_nvfp4_f32(nv: &[BlockNvfp4Gguf], x: &[f32]) -> Result<f32, QuantError> {
    use core::arch::x86_64::*;
    let lut = _mm_setr_epi8(
        KVALUES_MXFP4[0],
        KVALUES_MXFP4[1],
        KVALUES_MXFP4[2],
        KVALUES_MXFP4[3],
        KVALUES_MXFP4[4],
        KVALUES_MXFP4[5],
        KVALUES_MXFP4[6],
        KVALUES_MXFP4[7],
        KVALUES_MXFP4[8],
        KVALUES_MXFP4[9],
        KVALUES_MXFP4[10],
        KVALUES_MXFP4[11],
        KVALUES_MXFP4[12],
        KVALUES_MXFP4[13],
        KVALUES_MXFP4[14],
        KVALUES_MXFP4[15],
    );
    let mask_0f = _mm_set1_epi8(0x0F);
    let mut acc = 0.0f32;

    for (blk, x_blk) in nv.iter().zip(x.as_chunks::<QK_NVFP4>().0) {
        for sb in 0..4 {
            let d = decode_ue4m3(blk.d[sb])? * 0.5;
            let x_sb = &x_blk[sb * 16..(sb + 1) * 16];
            // SAFETY: blk.qs has 32 bytes (sb*8 + 8 <= 32) and x_sb has 16 floats.
            let sb_dot = unsafe {
                let raw = _mm_loadl_epi64(blk.qs.as_ptr().add(sb * 8).cast());
                let lo_nib = _mm_and_si128(raw, mask_0f);
                let hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
                let w_lo_i8 = _mm_shuffle_epi8(lut, lo_nib);
                let w_hi_i8 = _mm_shuffle_epi8(lut, hi_nib);

                let w_lo_f32 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_lo_i8));
                let w_hi_f32 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_hi_i8));
                let x_lo = _mm256_loadu_ps(x_sb.as_ptr());
                let x_hi = _mm256_loadu_ps(x_sb.as_ptr().add(8));
                let prod = _mm256_fmadd_ps(w_lo_f32, x_lo, _mm256_mul_ps(w_hi_f32, x_hi));
                hsum_ps256(prod)
            };
            acc += d * sb_dot;
        }
    }
    Ok(acc)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    let n = a.len();
    // SAFETY: `neon` is enabled on aarch64 and loop indices stay strictly within `0..n`.
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        while i + 8 <= n {
            let va0 = vld1q_f32(ap.add(i));
            let vb0 = vld1q_f32(bp.add(i));
            let va1 = vld1q_f32(ap.add(i + 4));
            let vb1 = vld1q_f32(bp.add(i + 4));
            acc0 = vfmaq_f32(acc0, va0, vb0);
            acc1 = vfmaq_f32(acc1, va1, vb1);
            i += 8;
        }
        while i + 4 <= n {
            let va = vld1q_f32(ap.add(i));
            let vb = vld1q_f32(bp.add(i));
            acc0 = vfmaq_f32(acc0, va, vb);
            i += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            sum += a[i] * b[i];
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_sdot_q8_0_q8_0(a: &[BlockQ8_0], b: &[BlockQ8_0]) -> f32 {
    use core::arch::aarch64::*;
    let mut acc = 0.0_f32;
    for (ba, bb) in a.iter().zip(b.iter()) {
        let da = f16::from_bits(ba.d).to_f32();
        let db = f16::from_bits(bb.d).to_f32();
        // SAFETY: `BlockQ8_0.qs` has 32 `i8` elements (2x 16-byte vectors).
        let isum = unsafe {
            let va0 = vld1q_s8(ba.qs.as_ptr());
            let vb0 = vld1q_s8(bb.qs.as_ptr());
            let va1 = vld1q_s8(ba.qs.as_ptr().add(16));
            let vb1 = vld1q_s8(bb.qs.as_ptr().add(16));
            let p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), va0, vb0), va1, vb1);
            vaddvq_s32(p)
        };
        acc += da * db * (isum as f32);
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_sdot_dot_q4k_q8k(q4: &[BlockQ4K], q8: &[BlockQ8K]) -> f32 {
    use core::arch::aarch64::*;
    // SAFETY: `dotprod` is enabled and `b4.qs` (128B) / `b8.qs` (256B) bounds hold for `il in 0..4`.
    unsafe {
        let mask_0f = vdupq_n_u8(0x0F);
        let mut acc = 0.0_f32;

        for (b4, b8) in q4.iter().zip(q8) {
            let d = f16::from_bits(b4.d).to_f32() * b8.d;
            let dmin = f16::from_bits(b4.dmin).to_f32() * b8.d;
            let (sc, m) = unpack_q4k_scales(&b4.scales);

            let mut min_sum = 0i32;
            for (is, &mv) in m.iter().enumerate() {
                let bsum = (b8.bsums[2 * is] as i32) + (b8.bsums[2 * is + 1] as i32);
                min_sum += (mv as i32) * bsum;
            }

            let mut q_sum = 0i32;
            for il in 0..4 {
                let mut acc_lo = vdupq_n_s32(0);
                let mut acc_hi = vdupq_n_s32(0);
                for half in 0..2 {
                    let q4_v = vld1q_u8(b4.qs.as_ptr().add(il * 32 + half * 16));
                    let q4_lo = vreinterpretq_s8_u8(vandq_u8(q4_v, mask_0f));
                    let q4_hi = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q4_v));
                    let q8_lo = vld1q_s8(b8.qs.as_ptr().add(il * 64 + half * 16));
                    let q8_hi = vld1q_s8(b8.qs.as_ptr().add(il * 64 + 32 + half * 16));
                    acc_lo = vdotq_s32(acc_lo, q4_lo, q8_lo);
                    acc_hi = vdotq_s32(acc_hi, q4_hi, q8_hi);
                }
                let s_lo = vaddvq_s32(acc_lo);
                let s_hi = vaddvq_s32(acc_hi);
                q_sum += (sc[il * 2] as i32) * s_lo + (sc[il * 2 + 1] as i32) * s_hi;
            }
            acc += d * (q_sum as f32) - dmin * (min_sum as f32);
        }
        acc
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn neon_i8mm_dot_q4k_q8k(q4: &[BlockQ4K], q8: &[BlockQ8K]) -> f32 {
    use core::arch::aarch64::*;
    // SAFETY: `i8mm` is enabled and `b4.qs` (128B) / `b8.qs` (256B) bounds hold for `il in 0..4`.
    unsafe {
        let mask_0f = vdupq_n_u8(0x0F);
        let mut acc = 0.0_f32;

        for (b4, b8) in q4.iter().zip(q8) {
            let d = f16::from_bits(b4.d).to_f32() * b8.d;
            let dmin = f16::from_bits(b4.dmin).to_f32() * b8.d;
            let (sc, m) = unpack_q4k_scales(&b4.scales);

            let mut min_sum = 0i32;
            for (is, &mv) in m.iter().enumerate() {
                let bsum = (b8.bsums[2 * is] as i32) + (b8.bsums[2 * is + 1] as i32);
                min_sum += (mv as i32) * bsum;
            }

            let mut q_sum = 0i32;
            for il in 0..4 {
                let mut acc_lo = vdupq_n_s32(0);
                let mut acc_hi = vdupq_n_s32(0);
                for half in 0..2 {
                    let q4_v = vld1q_u8(b4.qs.as_ptr().add(il * 32 + half * 16));
                    let q4_lo = vandq_u8(q4_v, mask_0f);
                    let q4_hi = vshrq_n_u8::<4>(q4_v);
                    let q8_lo = vld1q_s8(b8.qs.as_ptr().add(il * 64 + half * 16));
                    let q8_hi = vld1q_s8(b8.qs.as_ptr().add(il * 64 + 32 + half * 16));
                    core::arch::asm!(
                        "usdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                        acc = inout(vreg) acc_lo,
                        a = in(vreg) q4_lo,
                        b = in(vreg) q8_lo,
                        options(pure, nomem, nostack),
                    );
                    core::arch::asm!(
                        "usdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                        acc = inout(vreg) acc_hi,
                        a = in(vreg) q4_hi,
                        b = in(vreg) q8_hi,
                        options(pure, nomem, nostack),
                    );
                }
                let s_lo = vaddvq_s32(acc_lo);
                let s_hi = vaddvq_s32(acc_hi);
                q_sum += (sc[il * 2] as i32) * s_lo + (sc[il * 2 + 1] as i32) * s_hi;
            }
            acc += d * (q_sum as f32) - dmin * (min_sum as f32);
        }
        acc
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_dot_q8_0_f32(q8: &[BlockQ8_0], x: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    let mut acc = 0.0_f32;
    for (blk, x_chunk) in q8.iter().zip(x.as_chunks::<QK_8_0>().0) {
        let d = f16::from_bits(blk.d).to_f32();
        // SAFETY: `blk.qs` has 32 `i8` values and `x_chunk` has 32 `f32` values.
        let sum = unsafe {
            let mut bsum = vdupq_n_f32(0.0);
            for grp in 0..4 {
                let q8 = vld1_s8(blk.qs.as_ptr().add(grp * 8));
                let q16 = vmovl_s8(q8);
                let q32_lo = vmovl_s16(vget_low_s16(q16));
                let q32_hi = vmovl_s16(vget_high_s16(q16));
                let qf_lo = vcvtq_f32_s32(q32_lo);
                let qf_hi = vcvtq_f32_s32(q32_hi);
                let xf_lo = vld1q_f32(x_chunk.as_ptr().add(grp * 8));
                let xf_hi = vld1q_f32(x_chunk.as_ptr().add(grp * 8 + 4));
                bsum = vfmaq_f32(bsum, qf_lo, xf_lo);
                bsum = vfmaq_f32(bsum, qf_hi, xf_hi);
            }
            vaddvq_f32(bsum)
        };
        acc += d * sum;
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_vtbl_dot_nvfp4_f32(nv: &[BlockNvfp4Gguf], x: &[f32]) -> Result<f32, QuantError> {
    use core::arch::aarch64::*;
    // SAFETY: `KVALUES_MXFP4` is 16 bytes, `blk.qs` is 32 bytes, `x_sb` is 16 floats.
    unsafe {
        let lut = vld1q_s8(KVALUES_MXFP4.as_ptr());
        let mask_0f = vdupq_n_u8(0x0F);
        let mut acc = 0.0_f32;

        for (blk, x_blk) in nv.iter().zip(x.as_chunks::<QK_NVFP4>().0) {
            for sb in 0..4 {
                let d = decode_ue4m3(blk.d[sb])? * 0.5;
                let x_sb = &x_blk[sb * 16..(sb + 1) * 16];
                let raw = vcombine_u8(vld1_u8(blk.qs.as_ptr().add(sb * 8)), vdup_n_u8(0));
                let lo_nib = vandq_u8(raw, mask_0f);
                let hi_nib = vshrq_n_u8::<4>(raw);
                let w_lo = vqtbl1q_s8(lut, lo_nib);
                let w_hi = vqtbl1q_s8(lut, hi_nib);

                let lo_16 = vmovl_s8(vget_low_s8(w_lo));
                let hi_16 = vmovl_s8(vget_low_s8(w_hi));
                let f_lo0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_16)));
                let f_lo1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_16)));
                let f_hi0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_16)));
                let f_hi1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_16)));

                let x0 = vld1q_f32(x_sb.as_ptr());
                let x1 = vld1q_f32(x_sb.as_ptr().add(4));
                let x2 = vld1q_f32(x_sb.as_ptr().add(8));
                let x3 = vld1q_f32(x_sb.as_ptr().add(12));
                let mut sum = vfmaq_f32(vdupq_n_f32(0.0), f_lo0, x0);
                sum = vfmaq_f32(sum, f_lo1, x1);
                sum = vfmaq_f32(sum, f_hi0, x2);
                sum = vfmaq_f32(sum, f_hi1, x3);
                acc += d * vaddvq_f32(sum);
            }
        }
        Ok(acc)
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_tmac_vtbl_sdot_4bit(packed: &[u8], codebook: &[i8; 16], q8_act: &[i8]) -> i32 {
    use core::arch::aarch64::*;
    // SAFETY: `codebook` has 16 bytes; loop bounds check `i + 16 <= packed.len()`.
    unsafe {
        let lut = vld1q_s8(codebook.as_ptr());
        let mask_0f = vdupq_n_u8(0x0F);
        let mut acc = vdupq_n_s32(0);
        let mut i = 0usize;
        while i + 16 <= packed.len() {
            let bytes = vld1q_u8(packed.as_ptr().add(i));
            let lo_idx = vandq_u8(bytes, mask_0f);
            let hi_idx = vshrq_n_u8::<4>(bytes);
            let w_lo = vqtbl1q_s8(lut, lo_idx);
            let w_hi = vqtbl1q_s8(lut, hi_idx);
            let w_pairs = vzipq_s8(w_lo, w_hi);
            let a0 = vld1q_s8(q8_act.as_ptr().add(i * 2));
            let a1 = vld1q_s8(q8_act.as_ptr().add(i * 2 + 16));
            acc = vdotq_s32(acc, w_pairs.0, a0);
            acc = vdotq_s32(acc, w_pairs.1, a1);
            i += 16;
        }
        let mut sum = vaddvq_s32(acc);
        while i < packed.len() {
            let b = packed[i];
            let w0 = codebook[(b & 0x0F) as usize] as i32;
            let w1 = codebook[(b >> 4) as usize] as i32;
            sum += w0 * (q8_act[2 * i] as i32) + w1 * (q8_act[2 * i + 1] as i32);
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_tmac_pshufb_4bit(packed: &[u8], codebook: &[i8; 16], q8_act: &[i8]) -> i32 {
    use core::arch::x86_64::*;
    // SAFETY: `codebook` is 16 bytes and `avx2` is runtime verified.
    unsafe {
        let lut128 = _mm_loadu_si128(codebook.as_ptr().cast());
        let mask_0f = _mm_set1_epi8(0x0F);
        let mut acc = _mm256_setzero_si256();
        let mut i = 0usize;
        while i + 16 <= packed.len() {
            let bytes = _mm_loadu_si128(packed.as_ptr().add(i).cast());
            let lo_idx = _mm_and_si128(bytes, mask_0f);
            let hi_idx = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_0f);
            let w_lo = _mm_shuffle_epi8(lut128, lo_idx);
            let w_hi = _mm_shuffle_epi8(lut128, hi_idx);
            let w0 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(w_lo, w_hi));
            let w1 = _mm256_cvtepi8_epi16(_mm_unpackhi_epi8(w_lo, w_hi));
            let a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(q8_act.as_ptr().add(i * 2).cast()));
            let a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(q8_act.as_ptr().add(i * 2 + 16).cast()));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w0, a0));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w1, a1));
            i += 16;
        }
        let lo128 = _mm256_castsi256_si128(acc);
        let hi128 = _mm256_extracti128_si256::<1>(acc);
        let sum128 = _mm_add_epi32(lo128, hi128);
        let h1 = _mm_hadd_epi32(sum128, sum128);
        let h2 = _mm_hadd_epi32(h1, h1);
        let mut sum = _mm_cvtsi128_si32(h2);
        while i < packed.len() {
            let b = packed[i];
            sum += (codebook[(b & 0x0F) as usize] as i32) * (q8_act[2 * i] as i32)
                + (codebook[(b >> 4) as usize] as i32) * (q8_act[2 * i + 1] as i32);
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_dequant_e4m3fn_branchless(src: &[u8], dst: &mut [f32]) {
    use core::arch::aarch64::*;
    // SAFETY: `neon` is enabled and `i + 4 <= src.len() == dst.len()` bounds vector stores.
    unsafe {
        let v_7f = vdupq_n_u32(0x7F);
        let v_80 = vdupq_n_u32(0x80);
        let v_8 = vdupq_n_u32(8);
        let v_exp_bias = vdupq_n_u32(0x3C00_0000);
        let v_sub_add = vdupq_n_u32(0x0080_0000);
        let v_sub_corr = vdupq_n_u32(0x3C80_0000);
        let v_nan = vdupq_n_u32(0x7FC0_0000);

        let mut i = 0usize;
        while i + 4 <= src.len() {
            let b32 = vsetq_lane_u32::<3>(
                src[i + 3] as u32,
                vsetq_lane_u32::<2>(
                    src[i + 2] as u32,
                    vsetq_lane_u32::<1>(src[i + 1] as u32, vdupq_n_u32(src[i] as u32)),
                ),
            );
            let sign = vshlq_n_u32::<24>(vandq_u32(b32, v_80));
            let abs = vandq_u32(b32, v_7f);
            let is_sub = vcltq_u32(abs, v_8);
            let shifted = vaddq_u32(
                vaddq_u32(vshlq_n_u32::<20>(abs), v_exp_bias),
                vandq_u32(is_sub, v_sub_add),
            );
            let corr = vreinterpretq_f32_u32(vandq_u32(is_sub, v_sub_corr));
            let val = vsubq_f32(vreinterpretq_f32_u32(shifted), corr);
            let finite_bits = vorrq_u32(sign, vreinterpretq_u32_f32(val));
            let is_nan = vceqq_u32(abs, v_7f);
            let nan_bits = vorrq_u32(sign, v_nan);
            let out_bits = vbslq_u32(is_nan, nan_bits, finite_bits);
            vst1q_f32(dst.as_mut_ptr().add(i), vreinterpretq_f32_u32(out_bits));
            i += 4;
        }
        while i < src.len() {
            dst[i] = e4m3fn_to_f32_branchless(src[i]);
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::{KVALUES_IQ4NL, UE4M3_LUT};

    fn oracle_e4m3fn(byte: u8) -> f32 {
        let sign = if (byte & 0x80) != 0 { -1.0_f32 } else { 1.0_f32 };
        let abs = byte & 0x7F;
        if abs == 0x7F {
            return if (byte & 0x80) != 0 { -f32::NAN } else { f32::NAN };
        }
        let e = (abs >> 3) & 0x0F;
        let m = abs & 0x07;
        if e == 0 {
            sign * ((m as f32) / 512.0)
        } else {
            sign * (1.0 + (m as f32) / 8.0) * 2.0_f32.powi((e as i32) - 7)
        }
    }

    #[test]
    fn branchless_e4m3_matches_all_256_codes_and_lut() {
        let all_bytes: Vec<u8> = (0..=255u8).collect();
        let mut decoded = vec![0.0_f32; 256];
        dequant_e4m3fn_slice_branchless(&all_bytes, &mut decoded).unwrap();

        for b in 0..=255u8 {
            let ref_v = oracle_e4m3fn(b);
            let got_v = decoded[b as usize];
            if ref_v.is_nan() {
                assert!(got_v.is_nan(), "byte {b:#04x} expected NaN, got {got_v}");
            } else {
                assert_eq!(got_v.to_bits(), ref_v.to_bits(), "bit mismatch on {b:#04x}");
            }
            if b < 128 {
                let u_got = ue4m3_to_f32_branchless(b);
                assert_eq!(
                    u_got.to_bits(),
                    UE4M3_LUT[b as usize].to_bits(),
                    "ue4m3 mismatch on {b:#04x}"
                );
            }
        }
    }

    #[test]
    fn neon_sdot_tmac_and_accelerate_gate_parity() {
        let neon = NeonMatmul::new();
        let mut scratch = MatmulScratch::default();

        // 1. Q8_0 x Q8_0 sdot parity against exact scalar integer sum.
        let mut blk_a = [BlockQ8_0 { d: f16::from_f32(0.25).to_bits(), qs: [0; 32] }; 4];
        let mut blk_b = [BlockQ8_0 { d: f16::from_f32(-0.5).to_bits(), qs: [0; 32] }; 4];
        for (bi, (ba, bb)) in blk_a.iter_mut().zip(blk_b.iter_mut()).enumerate() {
            for j in 0..32 {
                ba.qs[j] = (((bi * 17 + j * 3) % 21) as i8) - 10;
                bb.qs[j] = (((bi * 11 + j * 5) % 19) as i8) - 9;
            }
        }
        let sdot_val = dot_q8_0_q8_0_sdot(&blk_a, &blk_b).unwrap();
        let mut ref_q8 = 0.0_f32;
        for (ba, bb) in blk_a.iter().zip(blk_b.iter()) {
            let mut isum = 0i32;
            for (&qa, &qb) in ba.qs.iter().zip(bb.qs.iter()) {
                isum += (qa as i32) * (qb as i32);
            }
            ref_q8 += f16::from_bits(ba.d).to_f32() * f16::from_bits(bb.d).to_f32() * (isum as f32);
        }
        assert!((sdot_val - ref_q8).abs() < 1e-4);

        // 2. Q4_K x Q8_K and Q8_0 x F32 and NVFP4 x F32 NEON parity vs ScalarMatmul.
        let x_k: Vec<f32> = (0..256).map(|i| ((i % 13) as f32 - 6.0) * 0.125).collect();
        let mut q8k_vec: Vec<BlockQ8K> = vec![bytemuck::Zeroable::zeroed(); 1];
        quantize_row_q8k_into(&x_k, &mut q8k_vec).unwrap();
        let q4k_vec = [BlockQ4K {
            d: f16::from_f32(0.3).to_bits(),
            dmin: f16::from_f32(0.1).to_bits(),
            scales: [0x15; 12],
            qs: [0x3A; 128],
        }];
        let s_q4k = ScalarMatmul.dot_q4k_q8k(&q4k_vec, &q8k_vec, &mut scratch).unwrap();
        let n_q4k = neon.dot_q4k_q8k(&q4k_vec, &q8k_vec, &mut scratch).unwrap();
        assert!((s_q4k - n_q4k).abs() < 1e-3, "q4k scalar={s_q4k} neon={n_q4k}");

        let s_q8f = ScalarMatmul.dot_q8_0_f32(&blk_a, &x_k[..128], &mut scratch).unwrap();
        let n_q8f = neon.dot_q8_0_f32(&blk_a, &x_k[..128], &mut scratch).unwrap();
        assert!((s_q8f - n_q8f).abs() < 1e-4);

        let nv = [BlockNvfp4Gguf {
            d: [0x38; 4],
            qs: [0x52; 32],
        }];
        let s_nv = ScalarMatmul.dot_nvfp4_f32(&nv, &x_k[..64], &mut scratch).unwrap();
        let n_nv = neon.dot_nvfp4_f32(&nv, &x_k[..64], &mut scratch).unwrap();
        assert!((s_nv - n_nv).abs() < 1e-4);

        // 3. T-MAC 4-bit vtbl/vpshufb + 1-bit mirror LUT parity.
        let packed: Vec<u8> = (0..32u8).map(|i| ((i * 7) & 0x0F) | (((i * 3) & 0x0F) << 4)).collect();
        let q8_act: Vec<i8> = (0..64).map(|i| ((i * 5) % 23) as i8 - 11).collect();
        let tmac4 = tmac_lut_dot_4bit(&packed, &KVALUES_IQ4NL, &q8_act, 0.25, 0.5).unwrap();
        let mut ref4 = 0i32;
        for (i, &b) in packed.iter().enumerate() {
            ref4 += (KVALUES_IQ4NL[(b & 0x0F) as usize] as i32) * (q8_act[2 * i] as i32)
                + (KVALUES_IQ4NL[(b >> 4) as usize] as i32) * (q8_act[2 * i + 1] as i32);
        }
        assert!((tmac4 - 0.125 * (ref4 as f32)).abs() < 1e-5);

        let packed_1b = [0xA5u8, 0x3C, 0xF0, 0x0F];
        let x_1b: Vec<f32> = (0..32).map(|i| (i as f32 - 15.0) * 0.25).collect();
        let tmac1 = tmac_lut_dot_1bit_mirror(&packed_1b, &x_1b, 0.5).unwrap();
        let mut ref1 = 0.0_f32;
        for (i, &xv) in x_1b.iter().enumerate() {
            let byte = packed_1b[i / 8];
            let bit = (byte >> (i % 8)) & 1;
            ref1 += if bit != 0 { xv } else { -xv };
        }
        assert!((tmac1 - 0.5 * ref1).abs() < 1e-5);

        // 4. Accelerate cblas_sgemm strictly gated to M >= 16 (never M=1 decode).
        assert!(!is_accelerate_sgemm_eligible(1));
        assert!(!is_accelerate_sgemm_eligible(15));
        let (m1, n1, k1) = (1usize, 8usize, 16usize);
        let a1 = vec![1.0_f32; m1 * k1];
        let b1 = vec![0.5_f32; k1 * n1];
        let mut c1 = vec![0.0_f32; m1 * n1];
        assert!(!accelerate_sgemm_if_batched(&a1, &b1, &mut c1, m1, n1, k1));

        let (m, n, k) = (20usize, 12usize, 16usize);
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i % 5) as f32 - 2.0) * 0.5).collect();
        let mut c_scalar = vec![0.0_f32; m * n];
        let mut c_neon = vec![0.0_f32; m * n];
        ScalarMatmul.gemm_f32(&a, &b, &mut c_scalar, m, n, k, &mut scratch).unwrap();
        neon.gemm_f32(&a, &b, &mut c_neon, m, n, k, &mut scratch).unwrap();
        for (gs, gn) in c_scalar.iter().zip(c_neon.iter()) {
            assert!((gs - gn).abs() < 1e-4, "gemm mismatch {gs} vs {gn}");
        }
    }
}

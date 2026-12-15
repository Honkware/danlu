use crate::checkpoint::QuantError;
use half::f16;

pub const TQ_SINK_TOKENS: usize = 4;
pub const TQ_WINDOW_TOKENS: usize = 128;

/// Packed device constant table for TurboQuant GPU kernels:
/// `[0..8]` = `TQ_SIGN_WORDS`, `[8..40]` = `TQ5_CENTROIDS` bits, `[40..104]` = `TQ6_CENTROIDS` bits.
pub fn tq_tables_u32_words() -> [u32; 104] {
    let mut out = [0u32; 104];
    out[..8].copy_from_slice(&TQ_SIGN_WORDS);
    for (i, &c) in TQ5_CENTROIDS.iter().enumerate() {
        out[8 + i] = c.to_bits();
    }
    for (i, &c) in TQ6_CENTROIDS.iter().enumerate() {
        out[40 + i] = c.to_bits();
    }
    out
}

/// Deterministic 256-bit Rademacher sign pattern (+/-1) generated with SplitMix64.
pub const TQ_SIGN_WORDS: [u32; 8] = [
    0x9e37_79b9,
    0xbf58_476d,
    0x94d0_49bb,
    0x517c_c1b7,
    0x85eb_ca6b,
    0xc2b2_ae35,
    0x27d4_eb2f,
    0x1656_67b1,
];

/// Optimal 5-bit (32-level) Lloyd-Max centroids for standard normal coordinates N(0, 1).
pub const TQ5_CENTROIDS: [f32; 32] = [
    -3.24754067,
    -2.67614382,
    -2.30174596,
    -2.01202076,
    -1.77018233,
    -1.55911380,
    -1.36958793,
    -1.19577214,
    -1.03364702,
    -0.88055639,
    -0.73450497,
    -0.59401456,
    -0.45773181,
    -0.32457832,
    -0.19373911,
    -0.06439816,
    0.06439816,
    0.19373911,
    0.32457832,
    0.45773181,
    0.59401456,
    0.73450497,
    0.88055639,
    1.03364702,
    1.19577214,
    1.36958793,
    1.55911380,
    1.77018233,
    2.01202076,
    2.30174596,
    2.67614382,
    3.24754067,
];

/// Optimal 6-bit (64-level) Lloyd-Max centroids for standard normal coordinates N(0, 1).
pub const TQ6_CENTROIDS: [f32; 64] = [
    -3.56859986,
    -3.04392671,
    -2.70596364,
    -2.44902965,
    -2.23854759,
    -2.05871171,
    -1.90083076,
    -1.75938953,
    -1.63103352,
    -1.51335587,
    -1.40450814,
    -1.30328386,
    -1.20874262,
    -1.12007082,
    -1.03659388,
    -0.95748594,
    -0.88221607,
    -0.81036525,
    -0.74167168,
    -0.67585224,
    -0.61264201,
    -0.55175972,
    -0.49307675,
    -0.43644914,
    -0.38146919,
    -0.32786053,
    -0.27535051,
    -0.22393919,
    -0.17321304,
    -0.12303710,
    -0.07341001,
    -0.02433270,
    0.02433270,
    0.07341001,
    0.12303710,
    0.17321304,
    0.22393919,
    0.27535051,
    0.32786053,
    0.38146919,
    0.43644914,
    0.49307675,
    0.55175972,
    0.61264201,
    0.67585224,
    0.74167168,
    0.81036525,
    0.88221607,
    0.95748594,
    1.03659388,
    1.12007082,
    1.20874262,
    1.30328386,
    1.40450814,
    1.51335587,
    1.63103352,
    1.75938953,
    1.90083076,
    2.05871171,
    2.23854759,
    2.44902965,
    2.70596364,
    3.04392671,
    3.56859986,
];

#[inline]
pub fn tq_supported_head_dim(head_dim: usize) -> bool {
    matches!(head_dim, 64 | 128 | 256)
}

#[inline]
pub fn tq_packed_words_per_vec(head_dim: usize, bits: u32) -> Result<usize, QuantError> {
    if !tq_supported_head_dim(head_dim) {
        return Err(QuantError::InvalidShape(format!(
            "TurboQuant supports head_dim in {{64, 128, 256}}, got {head_dim}"
        )));
    }
    if bits != 5 && bits != 6 {
        return Err(QuantError::InvalidShape(format!(
            "TurboQuant supports bits in {{5, 6}}, got {bits}"
        )));
    }
    Ok((head_dim / 32) * (bits as usize))
}

#[inline]
pub fn tq_sign(dim: usize) -> f32 {
    let w = TQ_SIGN_WORDS[(dim >> 5) & 7];
    if ((w >> (dim & 31)) & 1) != 0 {
        -1.0
    } else {
        1.0
    }
}

pub fn fwht_in_place(v: &mut [f32]) {
    let n = v.len();
    debug_assert!(n.is_power_of_two());
    let mut half = 1usize;
    while half < n {
        let step = half << 1;
        for block in (0..n).step_by(step) {
            for off in 0..half {
                let a = v[block + off];
                let b = v[block + off + half];
                v[block + off] = a + b;
                v[block + off + half] = a - b;
            }
        }
        half = step;
    }
}

/// Applies the orthonormal rotation `R(x) = H_D * diag(s) * x / sqrt(D)`.
pub fn tq_rotate_vec(x: &[f32]) -> Vec<f32> {
    let d = x.len();
    let mut y: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, &val)| val * tq_sign(i))
        .collect();
    fwht_in_place(&mut y);
    let scale = 1.0f32 / (d as f32).sqrt();
    for val in &mut y {
        *val *= scale;
    }
    y
}

/// Applies the inverse orthonormal rotation `R^T(y) = diag(s) * H_D * y / sqrt(D)`.
pub fn tq_unrotate_vec(y: &[f32]) -> Vec<f32> {
    let d = y.len();
    let mut x = y.to_vec();
    fwht_in_place(&mut x);
    let scale = 1.0f32 / (d as f32).sqrt();
    for (i, val) in x.iter_mut().enumerate() {
        *val = (*val * scale) * tq_sign(i);
    }
    x
}

pub fn tq_pack_codes(codes: &[u32], bits: u32) -> Result<Vec<u32>, QuantError> {
    let words = tq_packed_words_per_vec(codes.len(), bits)?;
    let mut out = vec![0u32; words];
    let n_groups = codes.len() / 32;
    let b = bits as usize;
    for g in 0..n_groups {
        let base_c = g * 32;
        let base_w = g * b;
        for r in 0..32usize {
            let c = codes[base_c + r];
            out[base_w + (r >> 3)] |= (c & 0xF) << ((r & 7) * 4);
            out[base_w + 4] |= ((c >> 4) & 1) << r;
            if bits == 6 {
                out[base_w + 5] |= ((c >> 5) & 1) << r;
            }
        }
    }
    Ok(out)
}

pub fn tq_unpack_codes(words: &[u32], head_dim: usize, bits: u32) -> Result<Vec<u32>, QuantError> {
    let expected = tq_packed_words_per_vec(head_dim, bits)?;
    if words.len() != expected {
        return Err(QuantError::InvalidShape(format!(
            "expected {expected} packed TurboQuant words, got {}",
            words.len()
        )));
    }
    let mut codes = vec![0u32; head_dim];
    let n_groups = head_dim / 32;
    let b = bits as usize;
    for g in 0..n_groups {
        let base_c = g * 32;
        let base_w = g * b;
        let b4_w = words[base_w + 4];
        let b5_w = if bits == 6 { words[base_w + 5] } else { 0 };
        for r in 0..32usize {
            let lo4 = (words[base_w + (r >> 3)] >> ((r & 7) * 4)) & 0xF;
            let bit4 = (b4_w >> r) & 1;
            let bit5 = (b5_w >> r) & 1;
            codes[base_c + r] = lo4 | (bit4 << 4) | (bit5 << 5);
        }
    }
    Ok(codes)
}

fn nearest_centroid(u: f32, table: &[f32]) -> usize {
    let mut c = 0usize;
    let mut step = table.len() / 2;
    while step > 0 {
        let mid = 0.5 * (table[c + step - 1] + table[c + step]);
        if u > mid {
            c += step;
        }
        step >>= 1;
    }
    c
}

/// Quantizes an already-rotated vector `y = R(x)` into packed bit-planes + norm-corrected `f16` scale.
pub fn tq_quantize_vec(y: &[f32], bits: u32) -> Result<(Vec<u32>, u16), QuantError> {
    let d = y.len();
    let _ = tq_packed_words_per_vec(d, bits)?;
    let norm_sq: f32 = y.iter().map(|&v| v * v).sum();
    let y_norm = norm_sq.sqrt();
    let table: &[f32] = if bits == 5 {
        &TQ5_CENTROIDS
    } else {
        &TQ6_CENTROIDS
    };
    let sqrt_d = (d as f32).sqrt();
    let mut codes = Vec::with_capacity(d);
    let mut mu_sq_sum = 0.0f32;
    for &val in y {
        let u = if y_norm > 1e-12 {
            val * sqrt_d / y_norm
        } else {
            0.0
        };
        let c = nearest_centroid(u, table);
        let mu = table[c];
        mu_sq_sum += mu * mu;
        codes.push(c as u32);
    }
    let scale_f32 = if mu_sq_sum > 1e-12 && y_norm > 1e-12 {
        y_norm / mu_sq_sum.sqrt()
    } else {
        0.0
    };
    let scale_f16 = f16::from_f32(scale_f32);
    let words = tq_pack_codes(&codes, bits)?;
    Ok((words, scale_f16.to_bits()))
}

pub fn tq_dequantize_vec(
    words: &[u32],
    scale_bits: u16,
    head_dim: usize,
    bits: u32,
) -> Result<Vec<f32>, QuantError> {
    let codes = tq_unpack_codes(words, head_dim, bits)?;
    let scale = f16::from_bits(scale_bits).to_f32();
    let table: &[f32] = if bits == 5 {
        &TQ5_CENTROIDS
    } else {
        &TQ6_CENTROIDS
    };
    Ok(codes.into_iter().map(|c| scale * table[c as usize]).collect())
}

/// CPU reference oracle for TurboQuant rotated-domain GQA attention on one query head
/// with sink + recent-window exact rotated vectors and quantized history pool.
#[allow(clippy::too_many_arguments)]
pub fn tq_rotated_attention_oracle(
    q_raw: &[f32],
    k_raw_seq: &[Vec<f32>],
    v_raw_seq: &[Vec<f32>],
    bits: u32,
    sink_tokens: usize,
    window_tokens: usize,
    attn_scale: f32,
) -> Result<Vec<f32>, QuantError> {
    let head_dim = q_raw.len();
    let total_k = k_raw_seq.len();
    if v_raw_seq.len() != total_k {
        return Err(QuantError::InvalidShape("k/v sequence length mismatch".into()));
    }
    let q_rot = tq_rotate_vec(q_raw);
    let win_start = total_k.saturating_sub(window_tokens);

    let mut scores = Vec::with_capacity(total_k);
    let mut v_eff = Vec::with_capacity(total_k);
    let mut max_s = f32::NEG_INFINITY;

    for pos in 0..total_k {
        let k_rot = tq_rotate_vec(&k_raw_seq[pos]);
        let v_rot = tq_rotate_vec(&v_raw_seq[pos]);
        let use_exact = pos < sink_tokens || pos >= win_start;
        let k_used = if use_exact {
            k_rot
        } else {
            let (kw, ks) = tq_quantize_vec(&k_rot, bits)?;
            tq_dequantize_vec(&kw, ks, head_dim, bits)?
        };
        let v_used = if use_exact {
            v_rot
        } else {
            let (vw, vs) = tq_quantize_vec(&v_rot, bits)?;
            tq_dequantize_vec(&vw, vs, head_dim, bits)?
        };
        let dot: f32 = q_rot.iter().zip(k_used.iter()).map(|(&a, &b)| a * b).sum();
        let sc = dot * attn_scale;
        max_s = max_s.max(sc);
        scores.push(sc);
        v_eff.push(v_used);
    }

    let mut exp_s = Vec::with_capacity(total_k);
    let mut denom = 0.0f32;
    for sc in scores {
        let e = (sc - max_s).exp();
        denom += e;
        exp_s.push(e);
    }

    let mut out_rot = vec![0.0f32; head_dim];
    for (pos, &e) in exp_s.iter().enumerate() {
        let p = e / denom;
        for (d, dst) in out_rot.iter_mut().enumerate() {
            *dst += p * v_eff[pos][d];
        }
    }
    Ok(tq_unrotate_vec(&out_rot))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_vec(len: usize, mut seed: u64) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 33) as f32) / ((1u64 << 31) as f32) - 0.5;
            out.push(u * 3.0);
        }
        out
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| x as f64 * y as f64).sum();
        let na: f64 = a.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let nb: f64 = b.iter().map(|&y| (y as f64) * (y as f64)).sum();
        (dot / (na.sqrt() * nb.sqrt() + 1e-12)) as f32
    }

    #[test]
    fn lloyd_max_tables_are_symmetric_and_strictly_increasing() {
        for table in [TQ5_CENTROIDS.as_slice(), TQ6_CENTROIDS.as_slice()] {
            let n = table.len();
            for i in 0..n - 1 {
                assert!(table[i] < table[i + 1], "non-increasing centroid at {i}");
            }
            for i in 0..n / 2 {
                assert!(
                    (table[i] + table[n - 1 - i]).abs() < 1e-6,
                    "asymmetric centroid at {i}"
                );
            }
        }
    }

    #[test]
    fn rotation_and_code_packing_roundtrip_all_supported_dims() {
        for head_dim in [64usize, 128, 256] {
            let x = lcg_vec(head_dim, 77 + head_dim as u64);
            let y = tq_rotate_vec(&x);
            let rt = tq_unrotate_vec(&y);
            let err = x
                .iter()
                .zip(rt.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 1e-5, "head_dim={head_dim} max inverse err {err}");

            for bits in [5u32, 6u32] {
                let n_levels = 1u32 << bits;
                let codes: Vec<u32> = (0..head_dim as u32).map(|i| (i * 7 + 3) % n_levels).collect();
                let words = tq_pack_codes(&codes, bits).unwrap();
                let unpacked = tq_unpack_codes(&words, head_dim, bits).unwrap();
                assert_eq!(codes, unpacked);

                let (qw, qs) = tq_quantize_vec(&y, bits).unwrap();
                let y_hat = tq_dequantize_vec(&qw, qs, head_dim, bits).unwrap();
                let cos = cosine(&y, &y_hat);
                let min_cos = if bits == 5 { 0.997 } else { 0.999 };
                assert!(cos >= min_cos, "head_dim={head_dim} bits={bits} cos={cos}");
                let x_hat = tq_unrotate_vec(&y_hat);
                let n_in: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
                let n_out: f32 = x_hat.iter().map(|v| v * v).sum::<f32>().sqrt();
                assert!(((n_in - n_out) / n_in).abs() < 2e-3);
            }
        }
    }
}

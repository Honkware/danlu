//! Multi-Head Latent Attention (MLA / FlashMLA) compressed latent KV cache and
//! matrix-absorption decode reference/executor for DeepSeek-V2/V3/R1/V3.2 and Kimi-K2.

use athanor_ir::model::MlaConfig;

/// Compressed latent KV cache storing `[c_KV (kv_lora_rank), k_pe (qk_rope_head_dim)]`
/// per token per layer (`56.9x` smaller than expanded 128-head BF16 KV).
#[derive(Clone, Debug)]
pub struct MlaLatentCache {
    pub cfg: MlaConfig,
    pub max_seq_len: usize,
    pub seq_len: usize,
    /// `[max_seq_len, kv_lora_rank + qk_rope_head_dim]` F32 latent vectors.
    pub data: Vec<f32>,
}

impl MlaLatentCache {
    pub fn new(cfg: MlaConfig, max_seq_len: usize) -> Self {
        let stride = cfg.latent_kv_dim() as usize;
        Self {
            cfg,
            max_seq_len,
            seq_len: 0,
            data: vec![0.0f32; max_seq_len * stride],
        }
    }

    pub fn append(&mut self, c_kv: &[f32], k_pe: &[f32]) {
        let r = self.cfg.kv_lora_rank as usize;
        let p = self.cfg.qk_rope_head_dim as usize;
        let stride = r + p;
        if self.seq_len >= self.max_seq_len || c_kv.len() != r || k_pe.len() != p {
            return;
        }
        let off = self.seq_len * stride;
        self.data[off..off + r].copy_from_slice(c_kv);
        self.data[off + r..off + stride].copy_from_slice(k_pe);
        self.seq_len += 1;
    }

    /// Executes exact FlashMLA matrix-absorption decode for one query head:
    /// 1. Absorbs `W_UK` (`[qk_nope_head_dim, kv_lora_rank]`) into `q_nope`: `q_abs = q_nope @ W_UK` (`[kv_lora_rank]`).
    /// 2. Computes attention scores directly in latent space: `score[t] = (dot(q_abs, c_kv[t]) + dot(q_pe, k_pe[t])) * scale`.
    /// 3. Computes weighted sum of latent `c_kv[t]`, then projects `o_latent @ W_UV^T` (`[v_head_dim]`).
    pub fn decode_head_absorbed(
        &self,
        q_nope: &[f32],
        q_pe: &[f32],
        w_uk: &[f32],
        w_uv: &[f32],
        scale: f32,
    ) -> Vec<f32> {
        let r = self.cfg.kv_lora_rank as usize;
        let dn = self.cfg.qk_nope_head_dim as usize;
        let dp = self.cfg.qk_rope_head_dim as usize;
        let dv = self.cfg.v_head_dim as usize;
        let stride = r + dp;

        let mut q_abs = vec![0.0f32; r];
        for d in 0..dn {
            let qv = q_nope[d];
            let row = &w_uk[d * r..(d + 1) * r];
            for l in 0..r {
                q_abs[l] += qv * row[l];
            }
        }

        let mut m_max = f32::NEG_INFINITY;
        let mut l_sum = 0.0f32;
        let mut o_lat = vec![0.0f32; r];
        for t in 0..self.seq_len {
            let row = &self.data[t * stride..(t + 1) * stride];
            let c_kv = &row[..r];
            let k_pe = &row[r..];
            let mut dot = 0.0f32;
            for l in 0..r {
                dot += q_abs[l] * c_kv[l];
            }
            for d in 0..dp {
                dot += q_pe[d] * k_pe[d];
            }
            let s = dot * scale;
            let m_new = m_max.max(s);
            let alpha = (m_max - m_new).exp();
            let beta = (s - m_new).exp();
            for l in 0..r {
                o_lat[l] = o_lat[l] * alpha + beta * c_kv[l];
            }
            l_sum = l_sum * alpha + beta;
            m_max = m_new;
        }
        let inv_l = if l_sum > 0.0 { 1.0 / l_sum } else { 0.0 };
        for v in &mut o_lat {
            *v *= inv_l;
        }

        let mut o_out = vec![0.0f32; dv];
        for v in 0..dv {
            let row = &w_uv[v * r..(v + 1) * r];
            let mut acc = 0.0f32;
            for l in 0..r {
                acc += row[l] * o_lat[l];
            }
            o_out[v] = acc;
        }
        o_out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mla_matrix_absorption_matches_expanded_mha_oracle_within_1e5() {
        let cfg = MlaConfig {
            kv_lora_rank: 16,
            q_lora_rank: Some(16),
            qk_nope_head_dim: 12,
            qk_rope_head_dim: 8,
            v_head_dim: 10,
        };
        let r = cfg.kv_lora_rank as usize;
        let dn = cfg.qk_nope_head_dim as usize;
        let dp = cfg.qk_rope_head_dim as usize;
        let dv = cfg.v_head_dim as usize;
        let seq = 24usize;

        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut rand_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((seed >> 40) as u32) as f32 / ((1u32 << 24) as f32)) * 0.6 - 0.3
        };

        let w_uk: Vec<f32> = (0..dn * r).map(|_| rand_f32()).collect();
        let w_uv: Vec<f32> = (0..dv * r).map(|_| rand_f32()).collect();
        let q_nope: Vec<f32> = (0..dn).map(|_| rand_f32()).collect();
        let q_pe: Vec<f32> = (0..dp).map(|_| rand_f32()).collect();
        let scale = 1.0f32 / ((dn + dp) as f32).sqrt();

        let mut cache = MlaLatentCache::new(cfg, seq);
        let mut expanded_k = Vec::with_capacity(seq);
        let mut expanded_v = Vec::with_capacity(seq);
        for _ in 0..seq {
            let c_kv: Vec<f32> = (0..r).map(|_| rand_f32()).collect();
            let k_pe: Vec<f32> = (0..dp).map(|_| rand_f32()).collect();
            cache.append(&c_kv, &k_pe);

            // Reference expanded K = [W_UK @ c_kv, k_pe], V = W_UV @ c_kv.
            let mut k_full = vec![0.0f32; dn + dp];
            for d in 0..dn {
                k_full[d] = (0..r).map(|l| w_uk[d * r + l] * c_kv[l]).sum();
            }
            k_full[dn..].copy_from_slice(&k_pe);
            let mut v_full = vec![0.0f32; dv];
            for v in 0..dv {
                v_full[v] = (0..r).map(|l| w_uv[v * r + l] * c_kv[l]).sum();
            }
            expanded_k.push(k_full);
            expanded_v.push(v_full);
        }

        let absorbed = cache.decode_head_absorbed(&q_nope, &q_pe, &w_uk, &w_uv, scale);

        let mut q_full = Vec::with_capacity(dn + dp);
        q_full.extend_from_slice(&q_nope);
        q_full.extend_from_slice(&q_pe);
        let scores: Vec<f32> = expanded_k
            .iter()
            .map(|k| q_full.iter().zip(k.iter()).map(|(a, b)| a * b).sum::<f32>() * scale)
            .collect();
        let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        let mut ref_out = vec![0.0f32; dv];
        for t in 0..seq {
            let p = exps[t] / sum_e;
            for v in 0..dv {
                ref_out[v] += p * expanded_v[t][v];
            }
        }

        let max_err = absorbed
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "MLA absorption max_err={max_err}");
    }
}

use crate::engine::RuntimeError;
use athanor_sched::kv_policy::xxhash64;
use athanor_sched::radix::PrefixToken;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VisionProjectorKind {
    Qwen3VlMerger,
    Gemma4V,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionGridConfig {
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub hidden_dim: usize,
    pub out_dim: usize,
    pub projector: VisionProjectorKind,
}

impl VisionGridConfig {
    pub fn merged_hw(&self) -> (usize, usize) {
        match self.projector {
            VisionProjectorKind::Qwen3VlMerger => (self.grid_h.div_ceil(2), self.grid_w.div_ceil(2)),
            VisionProjectorKind::Gemma4V => (self.grid_h.div_ceil(3), self.grid_w.div_ceil(3)),
        }
    }

    pub fn merged_token_count(&self) -> usize {
        let (mh, mw) = self.merged_hw();
        self.grid_t * mh * mw
    }
}

/// Deterministic 256-bit zero-dependency content digest over raw image bytes (4 domain-separated
/// xxHash64 lanes with cross-lane mixing).
pub fn image_content_hash256(image_bytes: &[u8]) -> [u8; 32] {
    const SEEDS: [u64; 4] = [
        0x6A09_E667_F3BC_C908,
        0xBB67_AE85_84CA_A73B,
        0x3C6E_F372_FE94_F82B,
        0xA54F_F53A_5F1D_36F1,
    ];
    let mut lanes = [0u64; 4];
    for (i, &seed) in SEEDS.iter().enumerate() {
        lanes[i] = xxhash64(image_bytes, seed ^ ((image_bytes.len() as u64).wrapping_mul(i as u64 + 1)));
    }
    for round in 0..2 {
        let prev = lanes[(round + 3) & 3];
        lanes[round] = xxhash64(&lanes[round].to_le_bytes(), prev ^ lanes[(round + 1) & 3]);
        lanes[round + 2] = xxhash64(&lanes[round + 2].to_le_bytes(), lanes[round] ^ prev);
    }
    let mut out = [0u8; 32];
    for (i, &val) in lanes.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&val.to_le_bytes());
    }
    out
}

/// Collapses `[u8; 32]` content digest + grid dimensions into the 128-bit `PrefixToken::media_digest`.
pub fn image_media_digest(image_bytes: &[u8], grid: &VisionGridConfig) -> [u64; 2] {
    let d = image_content_hash256(image_bytes);
    let h0 = u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]);
    let h1 = u64::from_le_bytes([d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15]]);
    let h2 = u64::from_le_bytes([d[16], d[17], d[18], d[19], d[20], d[21], d[22], d[23]]);
    let h3 = u64::from_le_bytes([d[24], d[25], d[26], d[27], d[28], d[29], d[30], d[31]]);
    let meta = ((grid.grid_t as u64) << 40)
        ^ ((grid.grid_h as u64) << 20)
        ^ (grid.grid_w as u64)
        ^ match grid.projector {
            VisionProjectorKind::Qwen3VlMerger => 0x5133_564C_0001,
            VisionProjectorKind::Gemma4V => 0x4745_4D34_0002,
        };
    [h0 ^ h2 ^ meta, h1 ^ h3 ^ meta.rotate_left(23)]
}

/// Generates deterministic `PrefixToken`s (pseudo-token IDs + 3D M-RoPE coordinates + content
/// `media_digest`) so identical image inputs hit the radix KV prefix cache across turns.
pub fn build_image_prefix_tokens(
    image_bytes: &[u8],
    grid: &VisionGridConfig,
    base_pseudo_token_id: u32,
) -> Vec<PrefixToken> {
    let media_digest = image_media_digest(image_bytes, grid);
    let (mh, mw) = grid.merged_hw();
    let total = grid.grid_t * mh * mw;
    let mut out = Vec::with_capacity(total);
    let digest_lo = (media_digest[0] as u32) & 0x00FF_FFFF;

    for t in 0..grid.grid_t {
        for r in 0..mh {
            for c in 0..mw {
                let idx = (t * mh + r) * mw + c;
                let pseudo_id = base_pseudo_token_id
                    .wrapping_add(digest_lo)
                    .wrapping_add(idx as u32);
                out.push(PrefixToken {
                    token_id: pseudo_id,
                    mrope_pos: [t as u32, r as u32, c as u32],
                    media_digest: Some(media_digest),
                });
            }
        }
    }
    out
}

/// Qwen3-VL `2x2` spatial merger: groups each `2x2` patch tile into `4 * hidden_dim` features
/// and optionally multiplies by `proj_weight` (`[out_dim, 4 * hidden_dim]`).
pub fn project_qwen3vl_merger(
    patches: &[f32],
    grid_h: usize,
    grid_w: usize,
    hidden_dim: usize,
    proj_weight: Option<&[f32]>,
    out_dim: usize,
) -> Result<Vec<f32>, RuntimeError> {
    if grid_h == 0 || grid_w == 0 || hidden_dim == 0 || out_dim == 0 {
        return Err(RuntimeError::InvalidArgument(
            "vision grid and hidden dims must be > 0".into(),
        ));
    }
    let expected_in = grid_h * grid_w * hidden_dim;
    if patches.len() != expected_in {
        return Err(RuntimeError::InvalidArgument(format!(
            "patches len {} != expected {expected_in}",
            patches.len()
        )));
    }
    let merged_dim = 4 * hidden_dim;
    if let Some(w) = proj_weight
        && w.len() != out_dim * merged_dim
    {
        return Err(RuntimeError::InvalidArgument(format!(
            "qwen3vl proj_weight len {} != expected {}",
            w.len(),
            out_dim * merged_dim
        )));
    }

    let out_h = grid_h.div_ceil(2);
    let out_w = grid_w.div_ceil(2);
    let mut out = vec![0.0_f32; out_h * out_w * out_dim];
    let mut tile_buf = vec![0.0_f32; merged_dim];

    for or in 0..out_h {
        for oc in 0..out_w {
            tile_buf.fill(0.0);
            for dr in 0..2 {
                for dc in 0..2 {
                    let r = or * 2 + dr;
                    let c = oc * 2 + dc;
                    if r < grid_h && c < grid_w {
                        let src_off = (r * grid_w + c) * hidden_dim;
                        let dst_off = (dr * 2 + dc) * hidden_dim;
                        tile_buf[dst_off..dst_off + hidden_dim]
                            .copy_from_slice(&patches[src_off..src_off + hidden_dim]);
                    }
                }
            }
            let dst = &mut out[(or * out_w + oc) * out_dim..(or * out_w + oc + 1) * out_dim];
            if let Some(w) = proj_weight {
                for (o_idx, dst_val) in dst.iter_mut().enumerate() {
                    let row = &w[o_idx * merged_dim..(o_idx + 1) * merged_dim];
                    let mut acc = 0.0_f32;
                    for (&a, &b) in tile_buf.iter().zip(row) {
                        acc += a * b;
                    }
                    *dst_val = acc;
                }
            } else {
                let copy_dim = out_dim.min(merged_dim);
                dst[..copy_dim].copy_from_slice(&tile_buf[..copy_dim]);
            }
        }
    }
    Ok(out)
}

/// Gemma4V `3x3` spatial average pool + optional linear projection (`[out_dim, hidden_dim]`).
pub fn project_gemma4v_pool(
    patches: &[f32],
    grid_h: usize,
    grid_w: usize,
    hidden_dim: usize,
    proj_weight: Option<&[f32]>,
    out_dim: usize,
) -> Result<Vec<f32>, RuntimeError> {
    if grid_h == 0 || grid_w == 0 || hidden_dim == 0 || out_dim == 0 {
        return Err(RuntimeError::InvalidArgument(
            "vision grid and hidden dims must be > 0".into(),
        ));
    }
    let expected_in = grid_h * grid_w * hidden_dim;
    if patches.len() != expected_in {
        return Err(RuntimeError::InvalidArgument(format!(
            "patches len {} != expected {expected_in}",
            patches.len()
        )));
    }
    if let Some(w) = proj_weight
        && w.len() != out_dim * hidden_dim
    {
        return Err(RuntimeError::InvalidArgument(format!(
            "gemma4v proj_weight len {} != expected {}",
            w.len(),
            out_dim * hidden_dim
        )));
    }

    let out_h = grid_h.div_ceil(3);
    let out_w = grid_w.div_ceil(3);
    let mut out = vec![0.0_f32; out_h * out_w * out_dim];
    let mut pooled = vec![0.0_f32; hidden_dim];

    for or in 0..out_h {
        for oc in 0..out_w {
            pooled.fill(0.0);
            let mut count = 0usize;
            for dr in 0..3 {
                let r = or * 3 + dr;
                if r >= grid_h {
                    continue;
                }
                for dc in 0..3 {
                    let c = oc * 3 + dc;
                    if c >= grid_w {
                        continue;
                    }
                    let src_off = (r * grid_w + c) * hidden_dim;
                    for (acc, &v) in pooled.iter_mut().zip(&patches[src_off..src_off + hidden_dim]) {
                        *acc += v;
                    }
                    count += 1;
                }
            }
            if count > 0 {
                let inv = 1.0_f32 / (count as f32);
                for v in &mut pooled {
                    *v *= inv;
                }
            }
            let dst = &mut out[(or * out_w + oc) * out_dim..(or * out_w + oc + 1) * out_dim];
            if let Some(w) = proj_weight {
                for (o_idx, dst_val) in dst.iter_mut().enumerate() {
                    let row = &w[o_idx * hidden_dim..(o_idx + 1) * hidden_dim];
                    let mut acc = 0.0_f32;
                    for (&a, &b) in pooled.iter().zip(row) {
                        acc += a * b;
                    }
                    *dst_val = acc;
                }
            } else {
                let copy_dim = out_dim.min(hidden_dim);
                dst[..copy_dim].copy_from_slice(&pooled[..copy_dim]);
            }
        }
    }
    Ok(out)
}

/// Applies 2D rotary position embeddings (`(h, w)` spatial axes) in either NeoX split-half or
/// interleaved pair layout to `[grid_h * grid_w, num_heads, head_dim]`.
pub fn apply_vision_2d_rope(
    tokens: &mut [f32],
    grid_h: usize,
    grid_w: usize,
    num_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    neox: bool,
) -> Result<(), RuntimeError> {
    if head_dim < 4 || !head_dim.is_multiple_of(4) {
        return Err(RuntimeError::InvalidArgument(format!(
            "2D vision RoPE requires head_dim >= 4 and divisible by 4, got {head_dim}"
        )));
    }
    let expected = grid_h * grid_w * num_heads * head_dim;
    if tokens.len() != expected {
        return Err(RuntimeError::InvalidArgument(format!(
            "vision tokens len {} != expected {expected}",
            tokens.len()
        )));
    }

    let axis_dim = head_dim / 2;
    let axis_pairs = axis_dim / 2;
    let inv_freq: Vec<f32> = (0..axis_pairs)
        .map(|i| 1.0_f32 / rope_theta.powf((2 * i) as f32 / (axis_dim as f32)))
        .collect();

    for r in 0..grid_h {
        for c in 0..grid_w {
            let tok_idx = r * grid_w + c;
            for h in 0..num_heads {
                let base = (tok_idx * num_heads + h) * head_dim;
                let head_slice = &mut tokens[base..base + head_dim];
                let (h_half, w_half) = head_slice.split_at_mut(axis_dim);
                rotate_axis(h_half, r as f32, &inv_freq, neox);
                rotate_axis(w_half, c as f32, &inv_freq, neox);
            }
        }
    }
    Ok(())
}

fn rotate_axis(axis: &mut [f32], pos: f32, inv_freq: &[f32], neox: bool) {
    let pairs = inv_freq.len();
    if neox {
        for (i, &freq) in inv_freq.iter().enumerate() {
            let (s, c) = (pos * freq).sin_cos();
            let x0 = axis[i];
            let x1 = axis[i + pairs];
            axis[i] = x0 * c - x1 * s;
            axis[i + pairs] = x1 * c + x0 * s;
        }
    } else {
        for (i, &freq) in inv_freq.iter().enumerate() {
            let (s, c) = (pos * freq).sin_cos();
            let x0 = axis[2 * i];
            let x1 = axis[2 * i + 1];
            axis[2 * i] = x0 * c - x1 * s;
            axis[2 * i + 1] = x1 * c + x0 * s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use athanor_sched::radix::{KV_PAGE_TOKENS, PhysicalPagePool, RadixState, RetainedPayload};

    #[test]
    fn vision_content_hash_and_radix_prefix_caching_hit() {
        let img_a = vec![0xABu8; 4096];
        let mut img_b = img_a.clone();
        img_b[2048] ^= 0x01;

        let grid = VisionGridConfig {
            grid_t: 1,
            grid_h: 16,
            grid_w: 16,
            hidden_dim: 64,
            out_dim: 64,
            projector: VisionProjectorKind::Qwen3VlMerger,
        };
        assert_eq!(grid.merged_hw(), (8, 8));
        assert_eq!(grid.merged_token_count(), 64);

        let toks_a1 = build_image_prefix_tokens(&img_a, &grid, 1_000_000);
        let toks_a2 = build_image_prefix_tokens(&img_a, &grid, 1_000_000);
        let toks_b = build_image_prefix_tokens(&img_b, &grid, 1_000_000);

        assert_eq!(toks_a1, toks_a2);
        assert_ne!(toks_a1[0].media_digest, toks_b[0].media_digest);
        assert_eq!(toks_a1[9].mrope_pos, [0, 1, 1]);

        let mut pool = PhysicalPagePool::new(8);
        let mut radix = RadixState::new(16, false).unwrap();
        radix
            .insert(&mut pool, &toks_a1, RetainedPayload::KvPagesOnly, false)
            .unwrap();
        assert_eq!(radix.match_prefix(&toks_a2).matched_tokens, KV_PAGE_TOKENS as usize);
        assert_eq!(radix.match_prefix(&toks_b).matched_tokens, 0);
    }

    #[test]
    fn vision_projectors_and_2d_rope_preserve_norms() {
        // 4x4 grid, hidden_dim=2 -> Qwen3VL 2x2 merge gives 2x2 grid of dim 8.
        let patches: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let merged = project_qwen3vl_merger(&patches, 4, 4, 2, None, 8).unwrap();
        assert_eq!(merged.len(), 4 * 8);
        // Tile (0, 0) concatenates (0,0), (0,1), (1,0), (1,1).
        assert_eq!(&merged[..8], &[0.0, 1.0, 2.0, 3.0, 8.0, 9.0, 10.0, 11.0]);

        // 3x3 grid, hidden_dim=2 -> Gemma4V 3x3 pool averages all 9 patches into 1 token.
        let patches_3x3: Vec<f32> = (0..18).map(|i| i as f32).collect();
        let pooled = project_gemma4v_pool(&patches_3x3, 3, 3, 2, None, 2).unwrap();
        assert_eq!(pooled.len(), 2);
        assert!((pooled[0] - 8.0).abs() < 1e-5);
        assert!((pooled[1] - 9.0).abs() < 1e-5);

        // 2D RoPE is an orthogonal rotation: vector norm must stay invariant.
        let mut q = vec![0.5_f32; 2 * 2 * 1 * 8];
        let norm_before: f32 = q.iter().map(|v| v * v).sum();
        apply_vision_2d_rope(&mut q, 2, 2, 1, 8, 10_000.0, true).unwrap();
        let norm_after: f32 = q.iter().map(|v| v * v).sum();
        assert!((norm_before - norm_after).abs() < 1e-4);
    }
}

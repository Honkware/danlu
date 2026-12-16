use std::fmt::Write as _;

use super::MSL_COMMON_HEADER;
use crate::tq::{TQ_SIGN_WORDS, TQ5_CENTROIDS, TQ6_CENTROIDS};

pub fn build_msl_transformer_module() -> String {
    let mut s = String::with_capacity(32768);
    s.push_str(MSL_COMMON_HEADER);
    s.push_str("#include <metal_simdgroup_matrix>\n");
    s.push_str("constant bool FC_CAUSAL [[function_constant(0)]];\n");
    s.push_str("\nconstant uint TQ_SIGN_WORDS[8] = {\n    ");
    for (i, &w) in TQ_SIGN_WORDS.iter().enumerate() {
        let sep = if i + 1 == TQ_SIGN_WORDS.len() { "" } else { ", " };
        let _ = write!(s, "0x{w:08x}u{sep}");
    }
    s.push_str("\n};\n\nconstant float TQ5_CENTROIDS[32] = {\n");
    for (i, &v) in TQ5_CENTROIDS.iter().enumerate() {
        let sep = if i + 1 == TQ5_CENTROIDS.len() { "" } else { "," };
        let nl = if i % 8 == 7 { "\n" } else { " " };
        let _ = write!(s, "{v:.9}f{sep}{nl}");
    }
    s.push_str("};\n\nconstant float TQ6_CENTROIDS[64] = {\n");
    for (i, &v) in TQ6_CENTROIDS.iter().enumerate() {
        let sep = if i + 1 == TQ6_CENTROIDS.len() { "" } else { "," };
        let nl = if i % 8 == 7 { "\n" } else { " " };
        let _ = write!(s, "{v:.9}f{sep}{nl}");
    }
    s.push_str("};\n");
    s.push_str(
        r#"
// Gathers `embed_w[tokens[t]] * scale` into BF16 `out[t, 0..h_dim]`.
// Grid: (ceil(h_dim / 256), t_count, 1), Threadgroup: (256, 1, 1).
kernel void embed_gather_scaled_bf16(
    device const uint* tokens [[buffer(0)]],
    device const ushort* embed_w [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant MslEmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t_idx = gid.y;
    if (d >= p.h_dim || t_idx >= p.t_count) {
        return;
    }
    uint tok = tokens[t_idx];
    float val = (tok < p.vocab_size)
        ? (bf16_to_f32(embed_w[ulong(tok) * ulong(p.h_dim) + ulong(d)]) * p.scale)
        : 0.0f;
    out[ulong(t_idx) * ulong(p.h_dim) + ulong(d)] = f32_to_bf16(val);
}

// Per-token RMSNorm BF16 -> BF16 with optional weight (+ add_one).
// Grid: (t_count, 1, 1), Threadgroup: (256, 1, 1).
kernel void rmsnorm_bf16(
    device const ushort* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant MslNormParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_red[8];
    if (t_idx >= p.t_count) {
        return;
    }
    ulong row_off = ulong(t_idx) * ulong(p.h_dim);
    float sq = 0.0f;
    for (uint d = tid; d < p.h_dim; d += 256u) {
        float xf = bf16_to_f32(x[row_off + ulong(d)]);
        sq += xf * xf;
    }
    float tot = block256_sum(sq, tid, simd_id, lane, sm_red);
    float inv = rsqrt(tot / float(p.h_dim) + p.eps);

    for (uint d = tid; d < p.h_dim; d += 256u) {
        float xf = bf16_to_f32(x[row_off + ulong(d)]);
        float w = (p.has_weight != 0u) ? (weight[d] + p.add_one) : 1.0f;
        out[row_off + ulong(d)] = f32_to_bf16(xf * inv * w);
    }
}

// Fused `residual += delta` (+ optional `layer_scalar`) and optional pre-norm into `out_norm`.
// Grid: (t_count, 1, 1), Threadgroup: (256, 1, 1).
kernel void residual_add_rmsnorm_bf16(
    device ushort* residual [[buffer(0)]],
    device const ushort* delta [[buffer(1)]],
    device const float* next_weight [[buffer(2)]],
    device ushort* out_norm [[buffer(3)]],
    constant MslNormParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_red[8];
    if (t_idx >= p.t_count) {
        return;
    }
    ulong row_off = ulong(t_idx) * ulong(p.h_dim);
    float sq = 0.0f;
    for (uint d = tid; d < p.h_dim; d += 256u) {
        float added = (bf16_to_f32(residual[row_off + ulong(d)]) + bf16_to_f32(delta[row_off + ulong(d)]))
            * p.layer_scalar;
        residual[row_off + ulong(d)] = f32_to_bf16(added);
        sq += added * added;
    }
    if (p.has_next != 0u) {
        float tot = block256_sum(sq, tid, simd_id, lane, sm_red);
        float inv = rsqrt(tot / float(p.h_dim) + p.eps);
        for (uint d = tid; d < p.h_dim; d += 256u) {
            float r = bf16_to_f32(residual[row_off + ulong(d)]);
            float w = (p.has_next_weight != 0u) ? (next_weight[d] + p.add_one) : 1.0f;
            out_norm[row_off + ulong(d)] = f32_to_bf16(r * inv * w);
        }
    }
}

// Gemma2/3/4 post-norm residual + optional next pre-norm:
// `delta_norm = rmsnorm(delta, post_weight)`, `residual = (residual + delta_norm) * layer_scalar`,
// and when `has_next != 0`, `next_out = rmsnorm(residual, next_weight)`.
// Grid: (t_count, 1, 1), Threadgroup: (256, 1, 1).
kernel void post_norm_residual_pre_norm_bf16(
    device ushort* residual [[buffer(0)]],
    device const ushort* delta [[buffer(1)]],
    device const float* post_weight [[buffer(2)]],
    device const float* next_weight [[buffer(3)]],
    device ushort* next_out [[buffer(4)]],
    constant MslNormParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_red[8];
    if (t_idx >= p.t_count) {
        return;
    }
    ulong row_off = ulong(t_idx) * ulong(p.h_dim);

    float sq_d = 0.0f;
    for (uint d = tid; d < p.h_dim; d += 256u) {
        float df = bf16_to_f32(delta[row_off + ulong(d)]);
        sq_d += df * df;
    }
    float tot_d = block256_sum(sq_d, tid, simd_id, lane, sm_red);
    float post_inv = rsqrt(tot_d / float(p.h_dim) + p.eps);

    float sq_r = 0.0f;
    for (uint d = tid; d < p.h_dim; d += 256u) {
        float rf = bf16_to_f32(residual[row_off + ulong(d)]);
        float df = bf16_to_f32(delta[row_off + ulong(d)]);
        float pw = (p.has_weight != 0u) ? (post_weight[d] + p.add_one) : 1.0f;
        float r_new = (rf + df * post_inv * pw) * p.layer_scalar;
        residual[row_off + ulong(d)] = f32_to_bf16(r_new);
        sq_r += r_new * r_new;
    }

    if (p.has_next != 0u) {
        float tot_r = block256_sum(sq_r, tid, simd_id, lane, sm_red);
        float next_inv = rsqrt(tot_r / float(p.h_dim) + p.eps);
        for (uint d = tid; d < p.h_dim; d += 256u) {
            float rf = bf16_to_f32(residual[row_off + ulong(d)]);
            float nw = (p.has_next_weight != 0u) ? (next_weight[d] + p.add_one) : 1.0f;
            next_out[row_off + ulong(d)] = f32_to_bf16(rf * next_inv * nw);
        }
    }
}

inline void qk_norm_rope_paged_kv_append_impl(
    device ushort* q_buf,
    device const ushort* k_in,
    device const ushort* v_in,
    device const float* q_bias,
    device const float* k_bias,
    device const float* v_bias,
    device const float* q_norm_w,
    device const float* k_norm_w,
    device const float* inv_freq,
    device const uint* slot_pt,
    device ushort* k_pool,
    device ushort* v_pool,
    constant MslQkNormRopeParams& p,
    uint rope_pos,
    uint kv_pos,
    threadgroup float* sm_vec,
    threadgroup float* sm_red,
    uint tid,
    uint2 tg_id,
    uint simd_id,
    uint lane
) {
    uint head_slot = tg_id.x;
    uint t_idx = tg_id.y;

    bool is_q = head_slot < p.num_heads;
    bool is_k = (!is_q) && (head_slot < p.num_heads + p.num_kv_heads);
    bool is_v = head_slot >= (p.num_heads + p.num_kv_heads);
    uint local_h = is_q ? head_slot : (is_k ? (head_slot - p.num_heads) : (head_slot - p.num_heads - p.num_kv_heads));

    ulong q_off = ulong(t_idx) * ulong(p.num_heads) + ulong(local_h);
    ulong kv_off = ulong(t_idx) * ulong(p.num_kv_heads) + ulong(local_h);
    bool k_eq_v = (p.flags & 4u) != 0u;

    float sq = 0.0f;
    for (uint d = tid; d < p.head_dim; d += 256u) {
        float val = 0.0f;
        if (is_q) {
            val = bf16_to_f32(q_buf[q_off * ulong(p.head_dim) + ulong(d)]);
            if (p.has_q_bias != 0u) {
                val += q_bias[ulong(local_h) * ulong(p.head_dim) + ulong(d)];
            }
        } else if (is_k || (is_v && k_eq_v)) {
            val = bf16_to_f32(k_in[kv_off * ulong(p.head_dim) + ulong(d)]);
            if (p.has_k_bias != 0u) {
                val += k_bias[ulong(local_h) * ulong(p.head_dim) + ulong(d)];
            }
        } else {
            val = bf16_to_f32(v_in[kv_off * ulong(p.head_dim) + ulong(d)]);
            if (p.has_v_bias != 0u) {
                val += v_bias[ulong(local_h) * ulong(p.head_dim) + ulong(d)];
            }
        }
        sm_vec[d] = val;
        sq += val * val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool apply_norm = (is_q && (p.has_q_norm != 0u))
        || (is_k && (p.has_k_norm != 0u))
        || (is_v && ((p.flags & 2u) != 0u));
    if (apply_norm) {
        float tot = block256_sum(sq, tid, simd_id, lane, sm_red);
        float inv = rsqrt(tot / float(p.head_dim) + p.eps);
        for (uint d = tid; d < p.head_dim; d += 256u) {
            float w = 1.0f;
            if (is_q && (p.has_q_norm != 0u)) {
                w = q_norm_w[d] + p.add_one;
            } else if (is_k && (p.has_k_norm != 0u)) {
                w = k_norm_w[d] + p.add_one;
            }
            sm_vec[d] = sm_vec[d] * inv * w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!is_v) {
        uint half_d = p.head_dim >> 1;
        uint pairs = min(p.rotary_dim >> 1, half_d);
        uint stride_neox = ((p.flags & 8u) != 0u) ? half_d : pairs;
        bool neox = (p.flags & 1u) != 0u;
        for (uint i = tid; i < pairs; i += 256u) {
            float angle = float(rope_pos) * inv_freq[i];
            float sn = sin(angle);
            float cs = cos(angle);
            uint idx0 = neox ? i : (2u * i);
            uint idx1 = neox ? (i + stride_neox) : (2u * i + 1u);
            float x0 = sm_vec[idx0];
            float x1 = sm_vec[idx1];
            sm_vec[idx0] = x0 * cs - x1 * sn;
            sm_vec[idx1] = x0 * sn + x1 * cs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (is_q) {
        ulong dst_base = q_off * ulong(p.head_dim);
        for (uint d = tid; d < p.head_dim; d += 256u) {
            q_buf[dst_base + ulong(d)] = f32_to_bf16(sm_vec[d]);
        }
    } else {
        uint page_idx = kv_pos >> 6;
        uint slot_in_page = kv_pos & 63u;
        uint phys_page = slot_pt[page_idx];
        ulong pool_base = ((ulong(phys_page) * ulong(p.num_kv_heads) + ulong(local_h)) * ulong(64)
            + ulong(slot_in_page)) * ulong(p.head_dim);
        if (is_k) {
            for (uint d = tid; d < p.head_dim; d += 256u) {
                k_pool[pool_base + ulong(d)] = f32_to_bf16(sm_vec[d]);
            }
        } else {
            for (uint d = tid; d < p.head_dim; d += 256u) {
                v_pool[pool_base + ulong(d)] = f32_to_bf16(sm_vec[d]);
            }
        }
    }
}

// Fuses QKV bias + per-head Q/K RMSNorm + weightless V RMSNorm + k_eq_v + NeoX/interleaved/proportional RoPE + paged KV append.
// flags: bit0 = neox_rope, bit1 = v_norm, bit2 = k_eq_v, bit3 = proportional_rope.
// Paged KV layout: [phys_page, num_kv_heads, 64, head_dim] BF16.
// Grid: (num_heads + 2 * num_kv_heads, t_count, 1), Threadgroup: (256, 1, 1).
kernel void qk_norm_rope_paged_kv_append(
    device ushort* q_buf [[buffer(0)]],
    device const ushort* k_in [[buffer(1)]],
    device const ushort* v_in [[buffer(2)]],
    device const float* q_bias [[buffer(3)]],
    device const float* k_bias [[buffer(4)]],
    device const float* v_bias [[buffer(5)]],
    device const float* q_norm_w [[buffer(6)]],
    device const float* k_norm_w [[buffer(7)]],
    device const float* inv_freq [[buffer(8)]],
    device const uint* page_table [[buffer(9)]],
    device ushort* k_pool [[buffer(10)]],
    device ushort* v_pool [[buffer(11)]],
    constant MslQkNormRopeParams& p [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_vec[512];
    threadgroup float sm_red[8];
    if (tg_id.y >= p.t_count || tg_id.x >= (p.num_heads + 2u * p.num_kv_heads)) {
        return;
    }
    uint pos = p.pos_start + tg_id.y;
    qk_norm_rope_paged_kv_append_impl(
        q_buf, k_in, v_in, q_bias, k_bias, v_bias, q_norm_w, k_norm_w, inv_freq,
        page_table, k_pool, v_pool, p, pos, pos,
        sm_vec, sm_red, tid, tg_id, simd_id, lane
    );
}

// Tree-verify QKV bias + Q/K/V RMSNorm + depth-indexed RoPE + paged KV append.
// Writes KV slot `pos_start + node_idx` while rotating with `pos_start + tree_depth[node_idx]`.
// Grid: (num_heads + 2 * num_kv_heads, n_nodes, 1), Threadgroup: (256, 1, 1).
kernel void qk_norm_rope_tree_kv_append(
    device ushort* q_buf [[buffer(0)]],
    device const ushort* k_in [[buffer(1)]],
    device const ushort* v_in [[buffer(2)]],
    device const float* q_bias [[buffer(3)]],
    device const float* k_bias [[buffer(4)]],
    device const float* v_bias [[buffer(5)]],
    device const float* q_norm_w [[buffer(6)]],
    device const float* k_norm_w [[buffer(7)]],
    device const float* inv_freq [[buffer(8)]],
    device const uint* page_table [[buffer(9)]],
    device ushort* k_pool [[buffer(10)]],
    device ushort* v_pool [[buffer(11)]],
    constant MslQkNormRopeParams& p [[buffer(12)]],
    constant MslTreeAttnParams& tree_p [[buffer(13)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_vec[512];
    threadgroup float sm_red[8];
    if (tg_id.y >= p.t_count || tg_id.x >= (p.num_heads + 2u * p.num_kv_heads)) {
        return;
    }
    uint node_idx = tg_id.y;
    uint depth = (tree_p.tree_depth_packed[node_idx >> 2u] >> ((node_idx & 3u) * 8u)) & 0xFFu;
    uint rope_pos = p.pos_start + depth;
    uint kv_pos = p.pos_start + node_idx;
    qk_norm_rope_paged_kv_append_impl(
        q_buf, k_in, v_in, q_bias, k_bias, v_bias, q_norm_w, k_norm_w, inv_freq,
        page_table, k_pool, v_pool, p, rope_pos, kv_pos,
        sm_vec, sm_red, tid, tg_id, simd_id, lane
    );
}

// Batched multi-slot QKV bias + Q/K/V RMSNorm + RoPE + paged KV append (p.pos_start = slot_pt_stride_u32).
// Grid: (num_heads + 2 * num_kv_heads, batch_size, 1), Threadgroup: (256, 1, 1).
kernel void qk_norm_rope_paged_kv_append_batch(
    device ushort* q_buf [[buffer(0)]],
    device const ushort* k_in [[buffer(1)]],
    device const ushort* v_in [[buffer(2)]],
    device const float* q_bias [[buffer(3)]],
    device const float* k_bias [[buffer(4)]],
    device const float* v_bias [[buffer(5)]],
    device const float* q_norm_w [[buffer(6)]],
    device const float* k_norm_w [[buffer(7)]],
    device const float* inv_freq [[buffer(8)]],
    device const uint* page_table [[buffer(9)]],
    device ushort* k_pool [[buffer(10)]],
    device ushort* v_pool [[buffer(11)]],
    device const uint* batch_slots [[buffer(12)]],
    device const uint* batch_pos [[buffer(13)]],
    constant MslQkNormRopeParams& p [[buffer(14)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_vec[512];
    threadgroup float sm_red[8];
    if (tg_id.y >= p.t_count || tg_id.x >= (p.num_heads + 2u * p.num_kv_heads)) {
        return;
    }
    uint slot_id = batch_slots[tg_id.y];
    uint pos = batch_pos[tg_id.y];
    device const uint* slot_pt = page_table + ulong(slot_id) * ulong(p.pos_start);
    qk_norm_rope_paged_kv_append_impl(
        q_buf, k_in, v_in, q_bias, k_bias, v_bias, q_norm_w, k_norm_w, inv_freq,
        slot_pt, k_pool, v_pool, p, pos, pos,
        sm_vec, sm_red, tid, tg_id, simd_id, lane
    );
}

inline void paged_gqa_attn_impl(
    device const ushort* q_buf,
    device const ushort* k_pool,
    device const ushort* v_pool,
    device const uint* slot_pt,
    device ushort* out_buf,
    uint t_count,
    uint num_heads,
    uint num_kv_heads,
    uint head_dim,
    uint pos_start,
    uint sliding_window,
    float scale,
    float softcap,
    uint q_pos,
    bool is_tree,
    uint tree_mask_q,
    uint tree_depth_q,
    threadgroup float* sm_q,
    threadgroup float* sm_m,
    threadgroup float* sm_l,
    threadgroup float* sm_o,
    uint tid,
    uint2 tg_id,
    uint simd_id,
    uint lane
) {
    uint qh = tg_id.x;
    uint t_idx = tg_id.y;

    uint gqa_group = num_heads / max(num_kv_heads, 1u);
    uint kvh = qh / max(gqa_group, 1u);
    ulong q_base = (ulong(t_idx) * ulong(num_heads) + ulong(qh)) * ulong(head_dim);

    for (uint d = tid; d < head_dim; d += 256u) {
        sm_q[d] = bf16_to_f32(q_buf[q_base + ulong(d)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k_end = is_tree ? (pos_start + t_count) : (q_pos + 1u);
    uint win_end = is_tree ? (pos_start + tree_depth_q + 1u) : k_end;
    uint k_start = (sliding_window > 0u && win_end > sliding_window)
        ? (win_end - sliding_window)
        : 0u;
    uint n_chunks = (head_dim + 31u) >> 5;

    float m_loc = NEG_INF_SENTINEL;
    float l_loc = 0.0f;
    float o_loc[16];
    for (uint c = 0u; c < 16u; ++c) {
        o_loc[c] = 0.0f;
    }

    for (uint k_pos = k_start + simd_id; k_pos < k_end; k_pos += 8u) {
        if (is_tree && k_pos >= pos_start) {
            uint tree_j = k_pos - pos_start;
            if (tree_j >= 16u || ((tree_mask_q >> tree_j) & 1u) == 0u) {
                continue;
            }
        }
        uint page_idx = k_pos >> 6;
        uint slot = k_pos & 63u;
        uint phys = slot_pt[page_idx];
        ulong kv_base = ((ulong(phys) * ulong(num_kv_heads) + ulong(kvh)) * ulong(64)
            + ulong(slot)) * ulong(head_dim);

        float dot = 0.0f;
        for (uint c = 0u; c < n_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < head_dim) {
                dot += sm_q[d] * bf16_to_f32(k_pool[kv_base + ulong(d)]);
            }
        }
        float score = simd_sum(dot) * scale;
        if (softcap > 0.0f) {
            score = softcap * tanh_clamped_f32(score / softcap);
        }

        float new_m = max(m_loc, score);
        float alpha = (l_loc > 0.0f) ? exp(m_loc - new_m) : 0.0f;
        float w = exp(score - new_m);
        m_loc = new_m;
        l_loc = l_loc * alpha + w;
        for (uint c = 0u; c < n_chunks; ++c) {
            uint d = c * 32u + lane;
            float vv = (d < head_dim) ? bf16_to_f32(v_pool[kv_base + ulong(d)]) : 0.0f;
            o_loc[c] = o_loc[c] * alpha + w * vv;
        }
    }

    if (lane == 0u) {
        sm_m[simd_id] = m_loc;
        sm_l[simd_id] = l_loc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_glob = NEG_INF_SENTINEL;
    for (uint st = 0u; st < 8u; ++st) {
        if (sm_l[st] > 0.0f) {
            m_glob = max(m_glob, sm_m[st]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale_s = (l_loc > 0.0f) ? exp(m_loc - m_glob) : 0.0f;
    if (lane == 0u) {
        sm_l[simd_id] = l_loc * scale_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float l_glob = 0.0f;
    for (uint st = 0u; st < 8u; ++st) {
        l_glob += sm_l[st];
    }
    float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;

    for (uint c = 0u; c < n_chunks; ++c) {
        sm_o[simd_id * 32u + lane] = o_loc[c] * scale_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            uint d = c * 32u + lane;
            if (d < head_dim) {
                float tot_o = 0.0f;
                for (uint st = 0u; st < 8u; ++st) {
                    tot_o += sm_o[st * 32u + lane];
                }
                out_buf[q_base + ulong(d)] = f32_to_bf16(tot_o * inv_l);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Single-token decode paged GQA with online softmax, sliding window, and optional softcap.
// Grid: (num_heads, 1, 1), Threadgroup: (256, 1, 1).
kernel void paged_gqa_flash_decode(
    device const ushort* q_buf [[buffer(0)]],
    device const ushort* k_pool [[buffer(1)]],
    device const ushort* v_pool [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device ushort* out_buf [[buffer(4)]],
    constant MslAttnParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_q[512];
    threadgroup float sm_m[8];
    threadgroup float sm_l[8];
    threadgroup float sm_o[256];
    if (tg_id.x >= p.num_heads || tg_id.y >= p.t_count) {
        return;
    }
    uint q_pos = p.pos_start + tg_id.y;
    paged_gqa_attn_impl(
        q_buf, k_pool, v_pool, page_table, out_buf,
        p.t_count, p.num_heads, p.num_kv_heads, p.head_dim, p.pos_start, p.sliding_window, p.scale, p.softcap,
        q_pos, false, 0u, 0u,
        sm_q, sm_m, sm_l, sm_o,
        tid, tg_id, simd_id, lane
    );
}

// Causal batched prefill paged GQA with online softmax, sliding window, and optional softcap.
// Grid: (num_heads, t_count, 1), Threadgroup: (256, 1, 1).
kernel void paged_gqa_prefill_causal(
    device const ushort* q_buf [[buffer(0)]],
    device const ushort* k_pool [[buffer(1)]],
    device const ushort* v_pool [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device ushort* out_buf [[buffer(4)]],
    constant MslAttnParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_q[512];
    threadgroup float sm_m[8];
    threadgroup float sm_l[8];
    threadgroup float sm_o[256];
    if (tg_id.x >= p.num_heads || tg_id.y >= p.t_count) {
        return;
    }
    uint q_pos = p.pos_start + tg_id.y;
    paged_gqa_attn_impl(
        q_buf, k_pool, v_pool, page_table, out_buf,
        p.t_count, p.num_heads, p.num_kv_heads, p.head_dim, p.pos_start, p.sliding_window, p.scale, p.softcap,
        q_pos, false, 0u, 0u,
        sm_q, sm_m, sm_l, sm_o,
        tid, tg_id, simd_id, lane
    );
}

// Multi-slot batched decode paged GQA (p.pos_start = slot_pt_stride_u32).
// Grid: (num_heads, batch_size, 1), Threadgroup: (256, 1, 1).
kernel void paged_gqa_flash_decode_batch(
    device const ushort* q_buf [[buffer(0)]],
    device const ushort* k_pool [[buffer(1)]],
    device const ushort* v_pool [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device ushort* out_buf [[buffer(4)]],
    device const uint* batch_slots [[buffer(5)]],
    device const uint* batch_pos [[buffer(6)]],
    constant MslAttnParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_q[512];
    threadgroup float sm_m[8];
    threadgroup float sm_l[8];
    threadgroup float sm_o[256];
    if (tg_id.x >= p.num_heads || tg_id.y >= p.t_count) {
        return;
    }
    uint slot_id = batch_slots[tg_id.y];
    uint q_pos = batch_pos[tg_id.y];
    device const uint* slot_pt = page_table + ulong(slot_id) * ulong(p.pos_start);
    paged_gqa_attn_impl(
        q_buf, k_pool, v_pool, slot_pt, out_buf,
        p.t_count, p.num_heads, p.num_kv_heads, p.head_dim, p.pos_start, p.sliding_window, p.scale, p.softcap,
        q_pos, false, 0u, 0u,
        sm_q, sm_m, sm_l, sm_o,
        tid, tg_id, simd_id, lane
    );
}

// Tree-masked paged GQA verification for <= 16 speculative tree nodes in one pass.
// Grid: (num_heads, n_nodes, 1), Threadgroup: (256, 1, 1).
kernel void paged_gqa_tree_verify(
    device const ushort* q_buf [[buffer(0)]],
    device const ushort* k_pool [[buffer(1)]],
    device const ushort* v_pool [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device ushort* out_buf [[buffer(4)]],
    constant MslTreeAttnParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_q[512];
    threadgroup float sm_m[8];
    threadgroup float sm_l[8];
    threadgroup float sm_o[256];
    if (tg_id.x >= p.num_heads || tg_id.y >= p.t_count) {
        return;
    }
    uint n = tg_id.y;
    uint tree_mask_q = (p.tree_mask_packed[n >> 1u] >> ((n & 1u) * 16u)) & 0xFFFFu;
    uint tree_depth_q = (p.tree_depth_packed[n >> 2u] >> ((n & 3u) * 8u)) & 0xFFu;
    paged_gqa_attn_impl(
        q_buf, k_pool, v_pool, page_table, out_buf,
        p.t_count, p.num_heads, p.num_kv_heads, p.head_dim, p.pos_start, p.sliding_window, p.scale, p.softcap,
        p.pos_start + tree_depth_q, true, tree_mask_q, tree_depth_q,
        sm_q, sm_m, sm_l, sm_o,
        tid, tg_id, simd_id, lane
    );
}

// Applies in-place softcap `logits[i] = softcap * tanh(logits[i] / softcap)` when softcap > 0.
// Grid: (ceil(n / 256), 1, 1), Threadgroup: (256, 1, 1).
kernel void logit_softcap_f32(
    device float* logits [[buffer(0)]],
    constant MslSoftcapParams& p [[buffer(1)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.n || p.softcap <= 0.0f) {
        return;
    }
    logits[idx] = p.softcap * tanh_clamped_f32(logits[idx] / p.softcap);
}

// Elementwise output gating in-place: y[i] = f32_to_bf16(bf16_to_f32(y[i]) * sigmoid(bf16_to_f32(gate[i]))).
// Grid: (ceil(n / 256), 1, 1), Threadgroup: (256, 1, 1).
kernel void mul_sigmoid_inplace_bf16(
    device ushort* y [[buffer(0)]],
    device const ushort* gate [[buffer(1)]],
    constant MslSoftcapParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.n) {
        return;
    }
    float v = bf16_to_f32(y[idx]);
    float g = sigmoid_clamped_f32(bf16_to_f32(gate[idx]));
    y[idx] = f32_to_bf16(v * g);
}

// Blockwise 16-element orthogonal Walsh-Hadamard transform over BF16 activations (n divisible by 16).
// Grid: (ceil((n / 16) / 256), 1, 1), Threadgroup: (256, 1, 1).
kernel void hadamard16_bf16(
    device const ushort* x_in [[buffer(0)]],
    device ushort* x_out [[buffer(1)]],
    constant MslSoftcapParams& p [[buffer(2)]],
    uint blk [[thread_position_in_grid]]
) {
    uint base_el = blk * 16u;
    if (base_el + 15u >= p.n) {
        return;
    }
    device const ushort4* in4 = reinterpret_cast<device const ushort4*>(x_in + base_el);
    device ushort4* out4 = reinterpret_cast<device ushort4*>(x_out + base_el);
    float xv[16];
    float4 a0 = bf16x4_to_f32x4(in4[0]);
    float4 a1 = bf16x4_to_f32x4(in4[1]);
    float4 a2 = bf16x4_to_f32x4(in4[2]);
    float4 a3 = bf16x4_to_f32x4(in4[3]);
    xv[0] = a0.x; xv[1] = a0.y; xv[2] = a0.z; xv[3] = a0.w;
    xv[4] = a1.x; xv[5] = a1.y; xv[6] = a1.z; xv[7] = a1.w;
    xv[8] = a2.x; xv[9] = a2.y; xv[10] = a2.z; xv[11] = a2.w;
    xv[12] = a3.x; xv[13] = a3.y; xv[14] = a3.z; xv[15] = a3.w;
    hadamard16_inplace(xv);
    out4[0] = ushort4(f32_to_bf16(xv[0]), f32_to_bf16(xv[1]), f32_to_bf16(xv[2]), f32_to_bf16(xv[3]));
    out4[1] = ushort4(f32_to_bf16(xv[4]), f32_to_bf16(xv[5]), f32_to_bf16(xv[6]), f32_to_bf16(xv[7]));
    out4[2] = ushort4(f32_to_bf16(xv[8]), f32_to_bf16(xv[9]), f32_to_bf16(xv[10]), f32_to_bf16(xv[11]));
    out4[3] = ushort4(f32_to_bf16(xv[12]), f32_to_bf16(xv[13]), f32_to_bf16(xv[14]), f32_to_bf16(xv[15]));
}

inline float tq_sign_f32(uint dim) {
    uint w = TQ_SIGN_WORDS[(dim >> 5u) & 7u];
    return (((w >> (dim & 31u)) & 1u) != 0u) ? -1.0f : 1.0f;
}

inline void tq_fwht_256(threadgroup float* vec, uint tid, uint head_dim) {
    uint half_lim = head_dim >> 1u;
    for (uint half_s = 1u; half_s < head_dim; half_s <<= 1u) {
        if (tid < half_lim) {
            uint pair_block = tid / half_s;
            uint pair_off = tid & (half_s - 1u);
            uint i0 = (pair_block * (half_s << 1u)) + pair_off;
            uint i1 = i0 + half_s;
            float a = vec[i0];
            float b = vec[i1];
            vec[i0] = a + b;
            vec[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void qk_norm_rope_tq_kv_append_impl(
    device ushort* q_buf,
    device const ushort* k_in,
    device const ushort* v_in,
    device const float* q_bias,
    device const float* k_bias,
    device const float* v_bias,
    device const float* q_norm_w,
    device const float* k_norm_w,
    device const float* inv_freq,
    device const uint* slot_pt,
    device uint* k_pool,
    device uint* v_pool,
    device ushort* k_scales,
    device ushort* v_scales,
    device ushort* ov_k,
    device ushort* ov_v,
    device uint* ov_tags,
    constant MslQkNormRopeTqParams& p,
    uint pos,
    uint slot_id,
    threadgroup float* sm_vec,
    threadgroup float* sm_red,
    uint tid,
    uint2 tg_id,
    uint simd_id,
    uint lane
) {
    uint head_slot = tg_id.x;
    uint t_idx = tg_id.y;

    bool is_q = head_slot < p.num_heads;
    bool is_k = (!is_q) && (head_slot < p.num_heads + p.num_kv_heads);
    bool is_v = head_slot >= (p.num_heads + p.num_kv_heads);
    uint local_h = is_q ? head_slot : (is_k ? (head_slot - p.num_heads) : (head_slot - p.num_heads - p.num_kv_heads));

    ulong q_off = ulong(t_idx) * ulong(p.num_heads) + ulong(local_h);
    ulong kv_off = ulong(t_idx) * ulong(p.num_kv_heads) + ulong(local_h);
    bool k_eq_v = (p.flags & 4u) != 0u;

    float sq = 0.0f;
    if (tid < p.head_dim) {
        float val = 0.0f;
        if (is_q) {
            val = bf16_to_f32(q_buf[q_off * ulong(p.head_dim) + ulong(tid)]);
            if (p.has_q_bias != 0u) {
                val += q_bias[ulong(local_h) * ulong(p.head_dim) + ulong(tid)];
            }
        } else if (is_k || (is_v && k_eq_v)) {
            val = bf16_to_f32(k_in[kv_off * ulong(p.head_dim) + ulong(tid)]);
            if (p.has_k_bias != 0u) {
                val += k_bias[ulong(local_h) * ulong(p.head_dim) + ulong(tid)];
            }
        } else {
            val = bf16_to_f32(v_in[kv_off * ulong(p.head_dim) + ulong(tid)]);
            if (p.has_v_bias != 0u) {
                val += v_bias[ulong(local_h) * ulong(p.head_dim) + ulong(tid)];
            }
        }
        sm_vec[tid] = val;
        sq = val * val;
    } else {
        sm_vec[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool apply_norm = (is_q && (p.has_q_norm != 0u))
        || (is_k && (p.has_k_norm != 0u))
        || (is_v && ((p.flags & 2u) != 0u));
    if (apply_norm) {
        float tot = block256_sum(sq, tid, simd_id, lane, sm_red);
        float inv = rsqrt(tot / float(p.head_dim) + p.eps);
        if (tid < p.head_dim) {
            float w = 1.0f;
            if (is_q && (p.has_q_norm != 0u)) {
                w = q_norm_w[tid] + p.add_one;
            } else if (is_k && (p.has_k_norm != 0u)) {
                w = k_norm_w[tid] + p.add_one;
            }
            sm_vec[tid] = sm_vec[tid] * inv * w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!is_v) {
        uint half_d = p.head_dim >> 1u;
        uint pairs = min(p.rotary_dim >> 1u, half_d);
        uint stride_neox = ((p.flags & 8u) != 0u) ? half_d : pairs;
        bool neox = (p.flags & 1u) != 0u;
        if (tid < pairs) {
            float angle = float(pos) * inv_freq[tid];
            float sn = sin(angle);
            float cs = cos(angle);
            uint idx0 = neox ? tid : (2u * tid);
            uint idx1 = neox ? (tid + stride_neox) : (2u * tid + 1u);
            float x0 = sm_vec[idx0];
            float x1 = sm_vec[idx1];
            sm_vec[idx0] = x0 * cs - x1 * sn;
            sm_vec[idx1] = x0 * sn + x1 * cs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Apply orthonormal rotation R(x) = H_D(diag(s) * x) / sqrt(D).
    if (tid < p.head_dim) {
        sm_vec[tid] *= tq_sign_f32(tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tq_fwht_256(sm_vec, tid, p.head_dim);

    float inv_sqrt_d = rsqrt(float(p.head_dim));
    float y_rot = (tid < p.head_dim) ? (sm_vec[tid] * inv_sqrt_d) : 0.0f;

    if (is_q) {
        if (tid < p.head_dim) {
            q_buf[q_off * ulong(p.head_dim) + ulong(tid)] = f32_to_bf16(y_rot);
        }
        return;
    }

    // Store exact rotated vector into sink (pos < 4) or 128-token ring overlay.
    uint ov_slot = (pos < 4u) ? pos : (4u + (pos & 127u));
    ulong ov_head_idx = ((ulong(slot_id) * 132ul + ulong(ov_slot)) * ulong(p.num_kv_heads) + ulong(local_h));
    ulong ov_elem_base = ov_head_idx * ulong(p.head_dim);
    device ushort* ov_dst = is_k ? ov_k : ov_v;
    if (tid < p.head_dim) {
        ov_dst[ov_elem_base + ulong(tid)] = as_type<ushort>(half(y_rot));
    }
    if (tid == 0u) {
        ov_tags[ov_head_idx * 2ul + ulong(is_v ? 1u : 0u)] = pos;
    }

    // Norm-corrected Lloyd-Max TurboQuant quantization into paged bit-planes.
    float norm_sq = block256_sum(y_rot * y_rot, tid, simd_id, lane, sm_red);
    float y_norm = sqrt(norm_sq);
    uint code = 0u;
    float mu = 0.0f;
    if (tid < p.head_dim) {
        float u = (y_norm > 1e-12f) ? (y_rot * sqrt(float(p.head_dim)) / y_norm) : 0.0f;
        if (p.tq_bits == 5u) {
            for (uint step = 16u; step > 0u; step >>= 1u) {
                if (u > 0.5f * (TQ5_CENTROIDS[code + step - 1u] + TQ5_CENTROIDS[code + step])) {
                    code += step;
                }
            }
            mu = TQ5_CENTROIDS[code];
        } else {
            for (uint step = 32u; step > 0u; step >>= 1u) {
                if (u > 0.5f * (TQ6_CENTROIDS[code + step - 1u] + TQ6_CENTROIDS[code + step])) {
                    code += step;
                }
            }
            mu = TQ6_CENTROIDS[code];
        }
    }
    float mu_sq = block256_sum(mu * mu, tid, simd_id, lane, sm_red);

    uint page_idx = pos >> 6;
    uint slot_in_page = pos & 63u;
    uint phys_page = slot_pt[page_idx];
    ulong vec_idx = ((ulong(phys_page) * ulong(p.num_kv_heads) + ulong(local_h)) << 6u) + ulong(slot_in_page);

    device uint* pool_dst = is_k ? k_pool : v_pool;
    device ushort* scale_dst = is_k ? k_scales : v_scales;
    if (tid == 0u) {
        float sc = (mu_sq > 1e-12f && y_norm > 1e-12f) ? (y_norm * rsqrt(mu_sq)) : 0.0f;
        scale_dst[vec_idx] = as_type<ushort>(half(sc));
    }

    if (tid < p.head_dim) {
        uint g = tid >> 5u;
        uint n_groups = p.head_dim >> 5u;
        ulong blk_base = (vec_idx * ulong(n_groups) + ulong(g)) * ulong(p.tq_bits);

        uint lo4_w = (code & 0xFu) << ((lane & 7u) * 4u);
        lo4_w |= simd_shuffle_xor(lo4_w, ushort(1u));
        lo4_w |= simd_shuffle_xor(lo4_w, ushort(2u));
        lo4_w |= simd_shuffle_xor(lo4_w, ushort(4u));
        if ((lane & 7u) == 0u) {
            pool_dst[blk_base + ulong(lane >> 3u)] = lo4_w;
        }

        uint b4_w = ((code >> 4u) & 1u) << lane;
        for (uint m = 1u; m <= 16u; m <<= 1u) {
            b4_w |= simd_shuffle_xor(b4_w, ushort(m));
        }
        if (lane == 0u) {
            pool_dst[blk_base + 4ul] = b4_w;
        }
        if (p.tq_bits == 6u) {
            uint b5_w = ((code >> 5u) & 1u) << lane;
            for (uint m = 1u; m <= 16u; m <<= 1u) {
                b5_w |= simd_shuffle_xor(b5_w, ushort(m));
            }
            if (lane == 0u) {
                pool_dst[blk_base + 5ul] = b5_w;
            }
        }
    }
}

// TurboQuant QK-norm + RoPE + orthonormal rotation R + paged bit-plane KV append + 4-sink/128-win overlay.
// Grid: (num_heads + 2 * num_kv_heads, t_count, 1), Threadgroup: (256, 1, 1).
kernel void qk_norm_rope_tq_kv_append(
    device ushort* q_buf [[buffer(0)]],
    device const ushort* k_in [[buffer(1)]],
    device const ushort* v_in [[buffer(2)]],
    device const float* q_bias [[buffer(3)]],
    device const float* k_bias [[buffer(4)]],
    device const float* v_bias [[buffer(5)]],
    device const float* q_norm_w [[buffer(6)]],
    device const float* k_norm_w [[buffer(7)]],
    device const float* inv_freq [[buffer(8)]],
    device const uint* page_table [[buffer(9)]],
    device uint* k_pool [[buffer(10)]],
    device uint* v_pool [[buffer(11)]],
    device ushort* k_scales [[buffer(12)]],
    device ushort* v_scales [[buffer(13)]],
    device ushort* ov_k [[buffer(14)]],
    device ushort* ov_v [[buffer(15)]],
    device uint* ov_tags [[buffer(16)]],
    constant MslQkNormRopeTqParams& p [[buffer(17)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_vec[256];
    threadgroup float sm_red[8];
    if (tg_id.y >= p.t_count || tg_id.x >= (p.num_heads + 2u * p.num_kv_heads) || p.head_dim > 256u) {
        return;
    }
    uint pos = p.pos_start + tg_id.y;
    qk_norm_rope_tq_kv_append_impl(
        q_buf, k_in, v_in, q_bias, k_bias, v_bias, q_norm_w, k_norm_w, inv_freq,
        page_table, k_pool, v_pool, k_scales, v_scales, ov_k, ov_v, ov_tags,
        p, pos, p.slot_id,
        sm_vec, sm_red, tid, tg_id, simd_id, lane
    );
}

// Batched multi-slot TurboQuant QK-norm + RoPE + paged KV append (p.pos_start = slot_pt_stride_u32).
// Grid: (num_heads + 2 * num_kv_heads, batch_size, 1), Threadgroup: (256, 1, 1).
kernel void qk_norm_rope_tq_kv_append_batch(
    device ushort* q_buf [[buffer(0)]],
    device const ushort* k_in [[buffer(1)]],
    device const ushort* v_in [[buffer(2)]],
    device const float* q_bias [[buffer(3)]],
    device const float* k_bias [[buffer(4)]],
    device const float* v_bias [[buffer(5)]],
    device const float* q_norm_w [[buffer(6)]],
    device const float* k_norm_w [[buffer(7)]],
    device const float* inv_freq [[buffer(8)]],
    device const uint* page_table [[buffer(9)]],
    device uint* k_pool [[buffer(10)]],
    device uint* v_pool [[buffer(11)]],
    device ushort* k_scales [[buffer(12)]],
    device ushort* v_scales [[buffer(13)]],
    device ushort* ov_k [[buffer(14)]],
    device ushort* ov_v [[buffer(15)]],
    device uint* ov_tags [[buffer(16)]],
    device const uint* batch_slots [[buffer(17)]],
    device const uint* batch_pos [[buffer(18)]],
    constant MslQkNormRopeTqParams& p [[buffer(19)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_vec[256];
    threadgroup float sm_red[8];
    if (tg_id.y >= p.t_count || tg_id.x >= (p.num_heads + 2u * p.num_kv_heads) || p.head_dim > 256u) {
        return;
    }
    uint slot_id = batch_slots[tg_id.y];
    uint pos = batch_pos[tg_id.y];
    device const uint* slot_pt = page_table + ulong(slot_id) * ulong(p.pos_start);
    qk_norm_rope_tq_kv_append_impl(
        q_buf, k_in, v_in, q_bias, k_bias, v_bias, q_norm_w, k_norm_w, inv_freq,
        slot_pt, k_pool, v_pool, k_scales, v_scales, ov_k, ov_v, ov_tags,
        p, pos, slot_id,
        sm_vec, sm_red, tid, tg_id, simd_id, lane
    );
}

inline void paged_gqa_tq_attn_impl(
    device const ushort* q_buf,
    device const uint* k_pool,
    device const uint* v_pool,
    device const ushort* k_scales,
    device const ushort* v_scales,
    device const uint* slot_pt,
    device const ushort* ov_k,
    device const ushort* ov_v,
    device const uint* ov_tags,
    device ushort* out_buf,
    constant MslTqAttnParams& p,
    uint q_pos,
    uint slot_id,
    threadgroup float* sm_q,
    threadgroup float* sm_m,
    threadgroup float* sm_l,
    threadgroup float* sm_o,
    uint tid,
    uint2 tg_id,
    uint simd_id,
    uint lane
) {
    uint qh = tg_id.x;
    uint t_idx = tg_id.y;

    uint gqa_group = p.num_heads / max(p.num_kv_heads, 1u);
    uint kvh = qh / max(gqa_group, 1u);
    ulong q_base = (ulong(t_idx) * ulong(p.num_heads) + ulong(qh)) * ulong(p.head_dim);

    if (tid < p.head_dim) {
        sm_q[tid] = bf16_to_f32(q_buf[q_base + ulong(tid)]);
    } else {
        sm_q[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k_end = q_pos + 1u;
    uint k_start = (p.sliding_window > 0u && k_end > p.sliding_window)
        ? (k_end - p.sliding_window)
        : 0u;
    uint n_chunks = p.head_dim >> 5u;

    float m_loc = NEG_INF_SENTINEL;
    float l_loc = 0.0f;
    float o_loc[8];
    for (uint c = 0u; c < 8u; ++c) {
        o_loc[c] = 0.0f;
    }

    for (uint k_pos = k_start + simd_id; k_pos < k_end; k_pos += 8u) {
        uint page_idx = k_pos >> 6;
        uint slot = k_pos & 63u;
        uint phys = slot_pt[page_idx];
        ulong vec_idx = ((ulong(phys) * ulong(p.num_kv_heads) + ulong(kvh)) << 6u) + ulong(slot);

        uint ov_slot = (k_pos < 4u) ? k_pos : (4u + (k_pos & 127u));
        ulong ov_head_idx = ((ulong(slot_id) * 132ul + ulong(ov_slot)) * ulong(p.num_kv_heads) + ulong(kvh));
        bool use_ov_k = (ov_tags[ov_head_idx * 2ul] == k_pos);
        bool use_ov_v = (ov_tags[ov_head_idx * 2ul + 1ul] == k_pos);

        float dot = 0.0f;
        if (use_ov_k) {
            ulong ov_elem_base = ov_head_idx * ulong(p.head_dim);
            for (uint c = 0u; c < n_chunks; ++c) {
                uint d = c * 32u + lane;
                dot += sm_q[d] * float(as_type<half>(ov_k[ov_elem_base + ulong(d)]));
            }
        } else {
            float k_sc = float(as_type<half>(k_scales[vec_idx]));
            for (uint c = 0u; c < n_chunks; ++c) {
                ulong blk_base = (vec_idx * ulong(n_chunks) + ulong(c)) * ulong(p.tq_bits);
                uint w_in = (lane < p.tq_bits) ? k_pool[blk_base + ulong(lane)] : 0u;
                uint w_lo = simd_shuffle(w_in, ushort(lane >> 3u));
                uint w4 = simd_shuffle(w_in, ushort(4u));
                uint w5 = (p.tq_bits == 6u) ? simd_shuffle(w_in, ushort(5u)) : 0u;
                uint code = ((w_lo >> ((lane & 7u) * 4u)) & 0xFu)
                    | (((w4 >> lane) & 1u) << 4u)
                    | (((w5 >> lane) & 1u) << 5u);
                float kv = k_sc * ((p.tq_bits == 5u) ? TQ5_CENTROIDS[code] : TQ6_CENTROIDS[code]);
                dot += sm_q[c * 32u + lane] * kv;
            }
        }
        float score = simd_sum(dot) * p.scale;
        if (p.softcap > 0.0f) {
            score = p.softcap * tanh_clamped_f32(score / p.softcap);
        }

        float new_m = max(m_loc, score);
        float alpha = (l_loc > 0.0f) ? exp(m_loc - new_m) : 0.0f;
        float w = exp(score - new_m);
        m_loc = new_m;
        l_loc = l_loc * alpha + w;

        if (use_ov_v) {
            ulong ov_elem_base = ov_head_idx * ulong(p.head_dim);
            for (uint c = 0u; c < n_chunks; ++c) {
                uint d = c * 32u + lane;
                float vv = float(as_type<half>(ov_v[ov_elem_base + ulong(d)]));
                o_loc[c] = o_loc[c] * alpha + w * vv;
            }
        } else {
            float v_sc = float(as_type<half>(v_scales[vec_idx]));
            for (uint c = 0u; c < n_chunks; ++c) {
                ulong blk_base = (vec_idx * ulong(n_chunks) + ulong(c)) * ulong(p.tq_bits);
                uint w_in = (lane < p.tq_bits) ? v_pool[blk_base + ulong(lane)] : 0u;
                uint w_lo = simd_shuffle(w_in, ushort(lane >> 3u));
                uint w4 = simd_shuffle(w_in, ushort(4u));
                uint w5 = (p.tq_bits == 6u) ? simd_shuffle(w_in, ushort(5u)) : 0u;
                uint code = ((w_lo >> ((lane & 7u) * 4u)) & 0xFu)
                    | (((w4 >> lane) & 1u) << 4u)
                    | (((w5 >> lane) & 1u) << 5u);
                float vv = v_sc * ((p.tq_bits == 5u) ? TQ5_CENTROIDS[code] : TQ6_CENTROIDS[code]);
                o_loc[c] = o_loc[c] * alpha + w * vv;
            }
        }
    }

    if (lane == 0u) {
        sm_m[simd_id] = m_loc;
        sm_l[simd_id] = l_loc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_glob = NEG_INF_SENTINEL;
    for (uint st = 0u; st < 8u; ++st) {
        if (sm_l[st] > 0.0f) {
            m_glob = max(m_glob, sm_m[st]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale_s = (l_loc > 0.0f) ? exp(m_loc - m_glob) : 0.0f;
    if (lane == 0u) {
        sm_l[simd_id] = l_loc * scale_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float l_glob = 0.0f;
    for (uint st = 0u; st < 8u; ++st) {
        l_glob += sm_l[st];
    }
    float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;

    for (uint c = 0u; c < n_chunks; ++c) {
        sm_o[simd_id * 32u + lane] = o_loc[c] * scale_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            uint d = c * 32u + lane;
            float tot_o = 0.0f;
            for (uint st = 0u; st < 8u; ++st) {
                tot_o += sm_o[st * 32u + lane];
            }
            sm_q[d] = tot_o * inv_l;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Unrotate output R^T(o_rot) = diag(s) * H_D(o_rot) / sqrt(D).
    tq_fwht_256(sm_q, tid, p.head_dim);
    if (tid < p.head_dim) {
        float inv_sqrt_d = rsqrt(float(p.head_dim));
        float out_v = sm_q[tid] * inv_sqrt_d * tq_sign_f32(tid);
        out_buf[q_base + ulong(tid)] = f32_to_bf16(out_v);
    }
}

kernel void paged_gqa_tq_decode(
    device const ushort* q_buf [[buffer(0)]],
    device const uint* k_pool [[buffer(1)]],
    device const uint* v_pool [[buffer(2)]],
    device const ushort* k_scales [[buffer(3)]],
    device const ushort* v_scales [[buffer(4)]],
    device const uint* page_table [[buffer(5)]],
    device const ushort* ov_k [[buffer(6)]],
    device const ushort* ov_v [[buffer(7)]],
    device const uint* ov_tags [[buffer(8)]],
    device ushort* out_buf [[buffer(9)]],
    constant MslTqAttnParams& p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_q[256];
    threadgroup float sm_m[8];
    threadgroup float sm_l[8];
    threadgroup float sm_o[256];
    if (tg_id.x >= p.num_heads || tg_id.y >= p.t_count || p.head_dim > 256u) {
        return;
    }
    uint q_pos = p.pos_start + tg_id.y;
    paged_gqa_tq_attn_impl(
        q_buf, k_pool, v_pool, k_scales, v_scales, page_table,
        ov_k, ov_v, ov_tags, out_buf, p, q_pos, p.slot_id,
        sm_q, sm_m, sm_l, sm_o,
        tid, tg_id, simd_id, lane
    );
}

kernel void paged_gqa_tq_prefill(
    device const ushort* q_buf [[buffer(0)]],
    device const uint* k_pool [[buffer(1)]],
    device const uint* v_pool [[buffer(2)]],
    device const ushort* k_scales [[buffer(3)]],
    device const ushort* v_scales [[buffer(4)]],
    device const uint* page_table [[buffer(5)]],
    device const ushort* ov_k [[buffer(6)]],
    device const ushort* ov_v [[buffer(7)]],
    device const uint* ov_tags [[buffer(8)]],
    device ushort* out_buf [[buffer(9)]],
    constant MslTqAttnParams& p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_q[256];
    threadgroup float sm_m[8];
    threadgroup float sm_l[8];
    threadgroup float sm_o[256];
    if (tg_id.x >= p.num_heads || tg_id.y >= p.t_count || p.head_dim > 256u) {
        return;
    }
    uint q_pos = p.pos_start + tg_id.y;
    paged_gqa_tq_attn_impl(
        q_buf, k_pool, v_pool, k_scales, v_scales, page_table,
        ov_k, ov_v, ov_tags, out_buf, p, q_pos, p.slot_id,
        sm_q, sm_m, sm_l, sm_o,
        tid, tg_id, simd_id, lane
    );
}

// Multi-slot batched decode paged GQA over TurboQuant KV (p.pos_start = slot_pt_stride_u32).
// Grid: (num_heads, batch_size, 1), Threadgroup: (256, 1, 1).
kernel void paged_gqa_tq_decode_batch(
    device const ushort* q_buf [[buffer(0)]],
    device const uint* k_pool [[buffer(1)]],
    device const uint* v_pool [[buffer(2)]],
    device const ushort* k_scales [[buffer(3)]],
    device const ushort* v_scales [[buffer(4)]],
    device const uint* page_table [[buffer(5)]],
    device const ushort* ov_k [[buffer(6)]],
    device const ushort* ov_v [[buffer(7)]],
    device const uint* ov_tags [[buffer(8)]],
    device ushort* out_buf [[buffer(9)]],
    device const uint* batch_slots [[buffer(10)]],
    device const uint* batch_pos [[buffer(11)]],
    constant MslTqAttnParams& p [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_q[256];
    threadgroup float sm_m[8];
    threadgroup float sm_l[8];
    threadgroup float sm_o[256];
    if (tg_id.x >= p.num_heads || tg_id.y >= p.t_count || p.head_dim > 256u) {
        return;
    }
    uint slot_id = batch_slots[tg_id.y];
    uint q_pos = batch_pos[tg_id.y];
    device const uint* slot_pt = page_table + ulong(slot_id) * ulong(p.pos_start);
    paged_gqa_tq_attn_impl(
        q_buf, k_pool, v_pool, k_scales, v_scales, slot_pt,
        ov_k, ov_v, ov_tags, out_buf, p, q_pos, slot_id,
        sm_q, sm_m, sm_l, sm_o,
        tid, tg_id, simd_id, lane
    );
}

// Two-pass split-K vector SDPA stage 1 for long-context decode (kL >= 1024).
// Grid: (num_heads, n_splits, t_count), Threadgroup: (256, 1, 1).
kernel void sdpa_vector_2pass_stage1(
    device const ushort* q_buf [[buffer(0)]],
    device const ushort* k_pool [[buffer(1)]],
    device const ushort* v_pool [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device float* part_o [[buffer(4)]],
    device float* part_m [[buffer(5)]],
    device float* part_l [[buffer(6)]],
    constant MslSdpa2PassParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_q[512];
    threadgroup float sm_m[8];
    threadgroup float sm_l[8];
    threadgroup float sm_o[256];

    uint qh = tg_id.x;
    uint sp = tg_id.y;
    uint t_idx = tg_id.z;
    if (qh >= p.num_heads || sp >= p.n_splits || t_idx >= p.t_count) {
        return;
    }

    uint gqa_group = p.num_heads / max(p.num_kv_heads, 1u);
    uint kvh = qh / max(gqa_group, 1u);
    ulong q_base = (ulong(t_idx) * ulong(p.num_heads) + ulong(qh)) * ulong(p.head_dim);
    for (uint d = tid; d < p.head_dim; d += 256u) {
        sm_q[d] = bf16_to_f32(q_buf[q_base + ulong(d)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint q_pos = p.pos_start + t_idx;
    uint k_end = q_pos + 1u;
    uint k_start = (p.sliding_window > 0u && k_end > p.sliding_window)
        ? (k_end - p.sliding_window)
        : 0u;
    uint k_len = (k_end > k_start) ? (k_end - k_start) : 0u;
    uint per_split = (k_len + p.n_splits - 1u) / max(p.n_splits, 1u);
    uint s_lo = k_start + min(sp * per_split, k_len);
    uint s_hi = k_start + min((sp + 1u) * per_split, k_len);

    uint n_chunks = (p.head_dim + 31u) >> 5;
    float m_loc = NEG_INF_SENTINEL;
    float l_loc = 0.0f;
    float o_loc[16];
    for (uint c = 0u; c < 16u; ++c) {
        o_loc[c] = 0.0f;
    }

    for (uint k_pos = s_lo + simd_id; k_pos < s_hi; k_pos += 8u) {
        uint page_idx = k_pos >> 6;
        uint slot = k_pos & 63u;
        uint phys = page_table[page_idx];
        ulong kv_base = ((ulong(phys) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(64)
            + ulong(slot)) * ulong(p.head_dim);

        float dot = 0.0f;
        for (uint c = 0u; c < n_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < p.head_dim) {
                dot = fma(sm_q[d], bf16_to_f32(k_pool[kv_base + ulong(d)]), dot);
            }
        }
        float score = simd_sum(dot) * p.scale;
        if (p.softcap > 0.0f) {
            score = p.softcap * tanh_clamped_f32(score / p.softcap);
        }
        if (isfinite(score)) {
            float new_m = max(m_loc, score);
            float alpha = (l_loc > 0.0f) ? exp(m_loc - new_m) : 0.0f;
            float w = exp(score - new_m);
            m_loc = new_m;
            l_loc = l_loc * alpha + w;
            for (uint c = 0u; c < n_chunks; ++c) {
                uint d = c * 32u + lane;
                float vv = (d < p.head_dim) ? bf16_to_f32(v_pool[kv_base + ulong(d)]) : 0.0f;
                o_loc[c] = o_loc[c] * alpha + w * vv;
            }
        }
    }

    if (lane == 0u) {
        sm_m[simd_id] = m_loc;
        sm_l[simd_id] = l_loc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_glob = NEG_INF_SENTINEL;
    for (uint st = 0u; st < 8u; ++st) {
        if (sm_l[st] > 0.0f) {
            m_glob = max(m_glob, sm_m[st]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale_s = (l_loc > 0.0f) ? exp(m_loc - m_glob) : 0.0f;
    if (lane == 0u) {
        sm_l[simd_id] = l_loc * scale_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float l_glob = 0.0f;
    for (uint st = 0u; st < 8u; ++st) {
        l_glob += sm_l[st];
    }

    ulong ml_idx = ((ulong(t_idx) * ulong(p.num_heads) + ulong(qh)) * ulong(p.n_splits) + ulong(sp));
    if (tid == 0u) {
        part_m[ml_idx] = (l_glob > 0.0f) ? m_glob : NEG_INF_SENTINEL;
        part_l[ml_idx] = l_glob;
    }
    float inv_l = (l_glob > 0.0f && isfinite(l_glob)) ? (1.0f / l_glob) : 0.0f;
    ulong o_base = ml_idx * ulong(p.head_dim);
    for (uint c = 0u; c < n_chunks; ++c) {
        sm_o[simd_id * 32u + lane] = o_loc[c] * scale_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            uint d = c * 32u + lane;
            if (d < p.head_dim) {
                float tot_o = 0.0f;
                for (uint st = 0u; st < 8u; ++st) {
                    tot_o += sm_o[st * 32u + lane];
                }
                part_o[o_base + ulong(d)] = tot_o * inv_l;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Two-pass split-K vector SDPA stage 2 reduction across n_splits.
// Grid: (num_heads, t_count, 1), Threadgroup: (256, 1, 1).
kernel void sdpa_vector_2pass_reduce(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device ushort* out_buf [[buffer(3)]],
    constant MslSdpa2PassParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_m[8];
    threadgroup float sm_l[8];

    uint qh = tg_id.x;
    uint t_idx = tg_id.y;
    if (qh >= p.num_heads || t_idx >= p.t_count) {
        return;
    }

    ulong ml_base = (ulong(t_idx) * ulong(p.num_heads) + ulong(qh)) * ulong(p.n_splits);
    float loc_m = NEG_INF_SENTINEL;
    for (uint sp = tid; sp < p.n_splits; sp += 256u) {
        float lv = part_l[ml_base + ulong(sp)];
        if (lv > 0.0f) {
            loc_m = max(loc_m, part_m[ml_base + ulong(sp)]);
        }
    }
    float wmax = simd_max(loc_m);
    if (lane == 0u) {
        sm_m[simd_id] = wmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_glob = (tid < 8u) ? sm_m[tid] : NEG_INF_SENTINEL;
    if (simd_id == 0u) {
        m_glob = simd_max(m_glob);
        if (tid == 0u) {
            sm_m[0] = m_glob;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m_glob = sm_m[0];

    float loc_l = 0.0f;
    for (uint sp = tid; sp < p.n_splits; sp += 256u) {
        float lv = part_l[ml_base + ulong(sp)];
        if (lv > 0.0f && isfinite(m_glob)) {
            loc_l += lv * exp(part_m[ml_base + ulong(sp)] - m_glob);
        }
    }
    float l_glob = block256_sum(loc_l, tid, simd_id, lane, sm_l);
    float inv_l = (l_glob > 0.0f && isfinite(l_glob)) ? (1.0f / l_glob) : 0.0f;

    ulong out_base = (ulong(t_idx) * ulong(p.num_heads) + ulong(qh)) * ulong(p.head_dim);
    for (uint d = tid; d < p.head_dim; d += 256u) {
        float acc = 0.0f;
        for (uint sp = 0u; sp < p.n_splits; ++sp) {
            float lv = part_l[ml_base + ulong(sp)];
            if (lv > 0.0f && isfinite(m_glob)) {
                float w = lv * exp(part_m[ml_base + ulong(sp)] - m_glob);
                ulong o_idx = (ml_base + ulong(sp)) * ulong(p.head_dim) + ulong(d);
                acc += w * part_o[o_idx];
            }
        }
        out_buf[out_base + ulong(d)] = f32_to_bf16(acc * inv_l);
    }
}

// Steel-style tiled FlashPrefill for paged GQA (head_dim = 64/128/256, <= 24 KB TG, +16 B row padding).
// Uses function_constant(0) FC_CAUSAL for causal K-block skipping.
// Grid: (num_heads, ceil(t_count / BQ), 1) where BQ=(head_dim>128 ? 16 : 32), Threadgroup: (128, 1, 1).
kernel void paged_gqa_steel_prefill(
    device const ushort* q_buf [[buffer(0)]],
    device const ushort* k_pool [[buffer(1)]],
    device const ushort* v_pool [[buffer(2)]],
    device const uint* slot_pt [[buffer(3)]],
    device ushort* out_buf [[buffer(4)]],
    constant MslAttnParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // 6016 * 4 = 24,064 B <= 24 KB threadgroup budget across D=64/128/256.
    threadgroup uint tg_mem[6016];

    uint qh = tg_id.x;
    if (qh >= p.num_heads || p.t_count == 0u || p.head_dim > 256u) {
        return;
    }

    bool wide_d = p.head_dim > 128u;
    uint bq = wide_d ? 16u : 32u;
    uint bk = wide_d ? 16u : 32u;
    uint q0 = tg_id.y * bq;
    if (q0 >= p.t_count) {
        return;
    }
    uint q_n = min(bq, p.t_count - q0);

    uint gqa_group = p.num_heads / max(p.num_kv_heads, 1u);
    uint kvh = qh / max(gqa_group, 1u);
    uint stride_d = p.head_dim + 8u;
    uint stride_k = bk + 8u;

    threadgroup half* tg_q = reinterpret_cast<threadgroup half*>(tg_mem);
    // Offset 8,704 B (2,176 uints) leaves room for max Q (32 * 136 * 2 = 8,704 B or 16 * 264 * 2 = 8,448 B).
    threadgroup half* tg_kv = reinterpret_cast<threadgroup half*>(tg_mem + 2176u);
    // Offset 18,944 B (4,736 uints) leaves 5,120 B for S (32 * 40 floats or 16 * 24 floats).
    threadgroup float* tg_s = reinterpret_cast<threadgroup float*>(tg_mem + 4736u);
    threadgroup half* tg_p = reinterpret_cast<threadgroup half*>(tg_s);

    // Cooperative load of Q tile [bq, head_dim] into tg_q with +8 half padding.
    uint q_elems = bq * p.head_dim;
    for (uint idx = tid; idx < q_elems; idx += 128u) {
        uint qr = idx / p.head_dim;
        uint d = idx - qr * p.head_dim;
        half qv = half(0.0f);
        if (qr < q_n) {
            ulong q_off = (ulong(q0 + qr) * ulong(p.num_heads) + ulong(qh)) * ulong(p.head_dim) + ulong(d);
            qv = half(clamp(bf16_to_f32(q_buf[q_off]), -65504.0f, 65504.0f));
        }
        tg_q[qr * stride_d + d] = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_q = wide_d ? ((simd_id >> 1u) * 8u) : (simd_id * 8u);
    uint sg_d_base = wide_d ? ((simd_id & 1u) * 128u) : 0u;
    uint sg_d_cols = wide_d ? 128u : p.head_dim;
    uint n_d_tiles = sg_d_cols >> 3u;
    uint n_k_tiles = bk >> 3u;

    simdgroup_matrix<float, 8, 8> o_acc[16];
    for (uint dt = 0u; dt < 16u; ++dt) {
        o_acc[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m_row[8];
    float l_row[8];
    for (uint qr = 0u; qr < 8u; ++qr) {
        m_row[qr] = NEG_INF_SENTINEL;
        l_row[qr] = 0.0f;
    }

    uint q_block_min_pos = p.pos_start + q0;
    uint q_block_max_pos = p.pos_start + q0 + q_n - 1u;
    uint k_end_all = p.pos_start + q0 + q_n;
    uint k_start_all = (p.sliding_window > 0u && (q_block_min_pos + 1u) > p.sliding_window)
        ? (q_block_min_pos + 1u - p.sliding_window)
        : 0u;
    uint k0_begin = (k_start_all / bk) * bk;
    uint k0_limit = FC_CAUSAL ? min(k_end_all, q_block_max_pos + 1u) : k_end_all;

    for (uint k0 = k0_begin; k0 < k0_limit; k0 += bk) {
        uint k_valid = min(bk, k_end_all - k0);
        // Load K^T [head_dim, bk] into tg_kv[d * stride_k + kr].
        uint k_elems = p.head_dim * bk;
        for (uint idx = tid; idx < k_elems; idx += 128u) {
            uint d = idx / bk;
            uint kr = idx - d * bk;
            half kv = half(0.0f);
            if (kr < k_valid) {
                uint k_pos = k0 + kr;
                uint page_idx = k_pos >> 6u;
                uint slot = k_pos & 63u;
                uint phys = slot_pt[page_idx];
                ulong kv_base = ((ulong(phys) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(64)
                    + ulong(slot)) * ulong(p.head_dim);
                kv = half(clamp(bf16_to_f32(k_pool[kv_base + ulong(d)]), -65504.0f, 65504.0f));
            }
            tg_kv[d * stride_k + kr] = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute S = Q_sg * K^T ([8, head_dim] * [head_dim, bk]).
        simdgroup_matrix<float, 8, 8> s_acc[4];
        for (uint kt = 0u; kt < 4u; ++kt) {
            s_acc[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint dd = 0u; dd < p.head_dim; dd += 8u) {
            simdgroup_matrix<half, 8, 8> aq;
            simdgroup_load(aq, tg_q + sg_q * stride_d + dd, stride_d);
            for (uint kt = 0u; kt < n_k_tiles; ++kt) {
                simdgroup_matrix<half, 8, 8> bk_m;
                simdgroup_load(bk_m, tg_kv + dd * stride_k + (kt << 3u), stride_k);
                simdgroup_multiply_accumulate(s_acc[kt], aq, bk_m, s_acc[kt]);
            }
        }
        if (!wide_d || (simd_id & 1u) == 0u) {
            for (uint kt = 0u; kt < n_k_tiles; ++kt) {
                simdgroup_store(s_acc[kt], tg_s + sg_q * stride_k + (kt << 3u), stride_k);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across lanes 0..bk-1; read tg_s before overwriting tg_p.
        float sc_reg[8];
        for (uint qr = 0u; qr < 8u; ++qr) {
            sc_reg[qr] = (lane < bk) ? tg_s[(sg_q + qr) * stride_k + lane] : NEG_INF_SENTINEL;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float alpha_row[8];
        bool any_rescale = false;
        for (uint qr = 0u; qr < 8u; ++qr) {
            uint q_local = sg_q + qr;
            uint q_pos = p.pos_start + q0 + q_local;
            uint k_pos = k0 + lane;
            uint k_min_pos = (p.sliding_window > 0u && (q_pos + 1u) > p.sliding_window)
                ? (q_pos + 1u - p.sliding_window)
                : 0u;
            bool valid_k = (q_local < q_n)
                && (lane < k_valid)
                && (k_pos >= k_min_pos)
                && (!FC_CAUSAL || k_pos <= q_pos);
            float sc = valid_k ? (sc_reg[qr] * p.scale) : NEG_INF_SENTINEL;
            if (valid_k && p.softcap > 0.0f) {
                sc = p.softcap * tanh_clamped_f32(sc / p.softcap);
            }
            float row_max = simd_max(sc);
            float new_m = max(m_row[qr], row_max);
            float alpha = (l_row[qr] > 0.0f && isfinite(m_row[qr])) ? exp(m_row[qr] - new_m) : 0.0f;
            float w_k = (valid_k && isfinite(new_m)) ? exp(sc - new_m) : 0.0f;
            float row_sum = simd_sum(w_k);
            alpha_row[qr] = alpha;
            if (alpha != 1.0f && l_row[qr] > 0.0f) {
                any_rescale = true;
            }
            m_row[qr] = new_m;
            l_row[qr] = l_row[qr] * alpha + row_sum;
            if (lane < bk && (!wide_d || (simd_id & 1u) == 0u)) {
                tg_p[q_local * stride_k + lane] = half(clamp(w_k, -65504.0f, 65504.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V [bk, head_dim] into tg_kv[kr * stride_d + d].
        for (uint idx = tid; idx < k_elems; idx += 128u) {
            uint kr = idx / p.head_dim;
            uint d = idx - kr * p.head_dim;
            half vv = half(0.0f);
            if (kr < k_valid) {
                uint k_pos = k0 + kr;
                uint page_idx = k_pos >> 6u;
                uint slot = k_pos & 63u;
                uint phys = slot_pt[page_idx];
                ulong kv_base = ((ulong(phys) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(64)
                    + ulong(slot)) * ulong(p.head_dim);
                vv = half(clamp(bf16_to_f32(v_pool[kv_base + ulong(d)]), -65504.0f, 65504.0f));
            }
            tg_kv[kr * stride_d + d] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale existing O accumulators in 32-col slices through tg_mem + 32-row staging, then O += P * V.
        // Note: tg_s (5120 B) holds up to 1280 floats >= 32 * 32 = 1024 floats (or 16 * 64 = 1024 floats).
        //Wait: tg_p (bq * stride_k halfs) occupies at most 32*40*2 = 2560 B at the start of tg_s;
        //for wide_d=false, use tg_q[32*32] temporarily? No! tg_q is needed for future K tiles!
        //Instead, rescale O BEFORE overwriting tg_s? No, tg_p is only 2560 B (640 uints) at tg_mem+4736,
        //and for wide_d=false there are 1280-640=640 floats left (8*32 per simdgroup? 4*8*16 = 512 floats!).
        //Even simpler: rescale 16 cols (2 tiles) at a time = bq * 16 = 512 floats (2048 B) at tg_mem+5376!
        //Wait: 4736 + 640 (tg_p) + 512 (o_tmp) = 5888 <= 6016! Fits cleanly with ZERO overwrite of tg_q or tg_p!
        if (any_rescale) {
            threadgroup float* tg_o_tmp = reinterpret_cast<threadgroup float*>(tg_mem + 5376u);
            for (uint dt = 0u; dt < n_d_tiles; dt += 2u) {
                uint tile_w = min(2u, n_d_tiles - dt);
                uint slot_row = wide_d ? (simd_id * 8u) : (simd_id * 8u);
                if (!wide_d) {
                    simdgroup_store(o_acc[dt], tg_o_tmp + slot_row * 16u, 16);
                    if (tile_w > 1u) {
                        simdgroup_store(o_acc[dt + 1u], tg_o_tmp + slot_row * 16u + 8u, 16);
                    }
                    if (lane < 16u) {
                        for (uint qr = 0u; qr < 8u; ++qr) {
                            tg_o_tmp[(slot_row + qr) * 16u + lane] *= alpha_row[qr];
                        }
                    }
                    simdgroup_load(o_acc[dt], tg_o_tmp + slot_row * 16u, 16);
                    if (tile_w > 1u) {
                        simdgroup_load(o_acc[dt + 1u], tg_o_tmp + slot_row * 16u + 8u, 16);
                    }
                } else {
                    // For wide_d (bq=16, bk=16), tg_p only takes 16*24*2 = 768 B (192 uints),
                    // so tg_mem + 4928 has 1088 uints >= 4 * 8 * 16 = 512 floats!
                    threadgroup float* tg_o_w = reinterpret_cast<threadgroup float*>(tg_mem + 4928u);
                    simdgroup_store(o_acc[dt], tg_o_w + simd_id * 128u, 16);
                    if (tile_w > 1u) {
                        simdgroup_store(o_acc[dt + 1u], tg_o_w + simd_id * 128u + 8u, 16);
                    }
                    if (lane < 16u) {
                        for (uint qr = 0u; qr < 8u; ++qr) {
                            tg_o_w[simd_id * 128u + qr * 16u + lane] *= alpha_row[qr];
                        }
                    }
                    simdgroup_load(o_acc[dt], tg_o_w + simd_id * 128u, 16);
                    if (tile_w > 1u) {
                        simdgroup_load(o_acc[dt + 1u], tg_o_w + simd_id * 128u + 8u, 16);
                    }
                }
            }
        }

        for (uint kt = 0u; kt < n_k_tiles; ++kt) {
            simdgroup_matrix<half, 8, 8> ap;
            simdgroup_load(ap, tg_p + sg_q * stride_k + (kt << 3u), stride_k);
            for (uint dt = 0u; dt < n_d_tiles; ++dt) {
                simdgroup_matrix<half, 8, 8> bv;
                simdgroup_load(bv, tg_kv + (kt << 3u) * stride_d + sg_d_base + (dt << 3u), stride_d);
                simdgroup_multiply_accumulate(o_acc[dt], ap, bv, o_acc[dt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize by inv_l and write BF16 output via tg_q staging buffer.
    threadgroup float* tg_out_f = reinterpret_cast<threadgroup float*>(tg_mem);
    if (!wide_d) {
        // Store 32 rows x 64 cols at a time using tg_mem[0..2048] (8 KB).
        for (uint d_chunk = 0u; d_chunk < p.head_dim; d_chunk += 64u) {
            uint dt0 = d_chunk >> 3u;
            uint dt_lim = min(8u, n_d_tiles - dt0);
            for (uint dt = 0u; dt < dt_lim; ++dt) {
                simdgroup_store(o_acc[dt0 + dt], tg_out_f + sg_q * 64u + (dt << 3u), 64);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint qr = 0u; qr < 8u; ++qr) {
                uint q_local = sg_q + qr;
                if (q_local < q_n) {
                    float inv_l = (l_row[qr] > 0.0f && isfinite(l_row[qr])) ? (1.0f / l_row[qr]) : 0.0f;
                    ulong out_row = (ulong(q0 + q_local) * ulong(p.num_heads) + ulong(qh)) * ulong(p.head_dim);
                    for (uint d = lane; d < 64u && (d_chunk + d) < p.head_dim; d += 32u) {
                        out_buf[out_row + ulong(d_chunk + d)] =
                            f32_to_bf16(tg_out_f[q_local * 64u + d] * inv_l);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        // wide_d (bq=16, head_dim<=256): each simdgroup owns 8x128 (4*8*128*4 = 16,384 B <= 24,064 B).
        for (uint dt = 0u; dt < n_d_tiles; ++dt) {
            simdgroup_store(o_acc[dt], tg_out_f + sg_q * p.head_dim + sg_d_base + (dt << 3u), p.head_dim);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint qr = 0u; qr < 8u; ++qr) {
            uint q_local = sg_q + qr;
            if (q_local < q_n) {
                float inv_l = (l_row[qr] > 0.0f && isfinite(l_row[qr])) ? (1.0f / l_row[qr]) : 0.0f;
                ulong out_row = (ulong(q0 + q_local) * ulong(p.num_heads) + ulong(qh)) * ulong(p.head_dim);
                for (uint d = lane; d < 128u && (sg_d_base + d) < p.head_dim; d += 32u) {
                    out_buf[out_row + ulong(sg_d_base + d)] =
                        f32_to_bf16(tg_out_f[q_local * p.head_dim + sg_d_base + d] * inv_l);
                }
            }
        }
    }
}
"#,
    );
    s
}

pub fn build_msl_moe_lmhead_module() -> String {
    let mut s = String::with_capacity(32768);
    s.push_str(MSL_COMMON_HEADER);
    s.push_str(
        r#"
inline float block256_max_f32(
    float val,
    uint tid,
    uint simd_id,
    uint lane,
    threadgroup float sm[8]
) {
    float wmax = simd_max(val);
    if (lane == 0u) {
        sm[simd_id] = wmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (tid < 8u) ? sm[tid] : NEG_INF_SENTINEL;
    if (simd_id == 0u) {
        total = simd_max(total);
        if (tid == 0u) {
            sm[0] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = sm[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

inline uint block256_max_u32(
    uint val,
    uint tid,
    uint simd_id,
    uint lane,
    threadgroup uint sm[8]
) {
    uint wmax = simd_max(val);
    if (lane == 0u) {
        sm[simd_id] = wmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = (tid < 8u) ? sm[tid] : 0u;
    if (simd_id == 0u) {
        total = simd_max(total);
        if (tid == 0u) {
            sm[0] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out = sm[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

inline uint block256_min_u32(
    uint val,
    uint tid,
    uint simd_id,
    uint lane,
    threadgroup uint sm[8]
) {
    uint wmin = simd_min(val);
    if (lane == 0u) {
        sm[simd_id] = wmin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = (tid < 8u) ? sm[tid] : 0xFFFFFFFFu;
    if (simd_id == 0u) {
        total = simd_min(total);
        if (tid == 0u) {
            sm[0] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out = sm[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

// Softmax router + top-K selection (tie-break on smaller ID) + optional shared expert gate.
// Grid: (t_count, 1, 1), Threadgroup: (256, 1, 1). Supports num_experts <= 512.
kernel void moe_route_and_shared_gate(
    device const float* logits [[buffer(0)]],
    device const ushort* x [[buffer(1)]],
    device const ushort* shared_gate_w [[buffer(2)]],
    device uint* out_ids [[buffer(3)]],
    device float* out_weights [[buffer(4)]],
    device float* out_shared_scale [[buffer(5)]],
    constant MslMoeRouteParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_probs[512];
    threadgroup uint sm_used[512];
    threadgroup float sm_f[8];
    threadgroup uint sm_u[8];

    if (t_idx >= p.t_count) {
        return;
    }

    uint ne = min(p.num_experts, 512u);
    ulong l_base = ulong(t_idx) * ulong(p.num_experts);

    float loc_max = NEG_INF_SENTINEL;
    for (uint e = tid; e < ne; e += 256u) {
        float lv = logits[l_base + ulong(e)];
        sm_probs[e] = lv;
        sm_used[e] = 0u;
        loc_max = max(loc_max, lv);
    }
    float gmax = block256_max_f32(loc_max, tid, simd_id, lane, sm_f);

    float loc_sum = 0.0f;
    for (uint e = tid; e < ne; e += 256u) {
        float ex = exp(sm_probs[e] - gmax);
        sm_probs[e] = ex;
        loc_sum += ex;
    }
    float gsum = block256_sum(loc_sum, tid, simd_id, lane, sm_f);
    float inv_sum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    for (uint e = tid; e < ne; e += 256u) {
        sm_probs[e] *= inv_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.has_shared_gate != 0u) {
        ulong x_base = ulong(t_idx) * ulong(p.h_dim);
        float d_dot = 0.0f;
        for (uint d = tid; d < p.h_dim; d += 256u) {
            d_dot += bf16_to_f32(x[x_base + ulong(d)]) * bf16_to_f32(shared_gate_w[d]);
        }
        float tot_sg = block256_sum(d_dot, tid, simd_id, lane, sm_f);
        if (tid == 0u) {
            out_shared_scale[t_idx] = sigmoid_clamped_f32(tot_sg);
        }
    } else if (tid == 0u) {
        out_shared_scale[t_idx] = 1.0f;
    }

    float sel_sum = 0.0f;
    ulong out_base = ulong(t_idx) * ulong(p.top_k);
    for (uint k_i = 0u; k_i < p.top_k; ++k_i) {
        float best_p = NEG_INF_SENTINEL;
        uint best_e = 0xFFFFFFFFu;
        for (uint e = tid; e < ne; e += 256u) {
            if (sm_used[e] == 0u) {
                float pv = sm_probs[e];
                if (best_e == 0xFFFFFFFFu || pv > best_p) {
                    best_p = pv;
                    best_e = e;
                }
            }
        }
        float win_p = block256_max_f32(best_p, tid, simd_id, lane, sm_f);
        uint cand_id = (best_e != 0xFFFFFFFFu && best_p == win_p) ? best_e : 0xFFFFFFFFu;
        uint win_e = block256_min_u32(cand_id, tid, simd_id, lane, sm_u);
        if (tid == 0u && win_e < ne) {
            sm_used[win_e] = 1u;
            out_ids[out_base + ulong(k_i)] = win_e;
            out_weights[out_base + ulong(k_i)] = win_p;
            sel_sum += win_p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u && p.norm_topk_prob != 0u) {
        float denom = max(sel_sum, 1e-12f);
        for (uint k_i = 0u; k_i < p.top_k; ++k_i) {
            out_weights[out_base + ulong(k_i)] /= denom;
        }
    }
}

// Groups (token, topk_slot) pairs by expert_id on GPU for grouped multi-token GGUF MoE.
// Uses MslMoeRouteParams { t_count, num_experts, top_k, ... }.
// Writes active expert_ids[0..n_act], prefix pair_offsets[0..=max_buckets] (trailing empty
// buckets have p_start == p_end so grouped kernels early-exit without weight reads),
// and flat slot indices pair_slots[0..total_slots].
// Grid: (1, 1, 1), Threadgroup: (256, 1, 1). Supports num_experts <= 512.
kernel void moe_group_active_experts(
    device const uint* topk_ids [[buffer(0)]],
    device uint* expert_ids [[buffer(1)]],
    device uint* pair_offsets [[buffer(2)]],
    device uint* pair_slots [[buffer(3)]],
    constant MslMoeRouteParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];
    threadgroup uint active_rank[512];

    uint n_exp = min(p.num_experts, 512u);
    uint total_slots = p.t_count * p.top_k;
    uint max_buckets = min(total_slots, n_exp);

    for (uint e = tid; e < n_exp; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < total_slots; s += 256u) {
        uint e = topk_ids[s];
        if (e < n_exp) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint n_act = 0u;
        uint offset = 0u;
        for (uint e = 0u; e < n_exp; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            if (c > 0u && n_act < max_buckets) {
                expert_ids[n_act] = e;
                pair_offsets[n_act] = offset;
                active_rank[e] = n_act;
                atomic_store_explicit(&cursors[n_act], offset, memory_order_relaxed);
                offset += c;
                n_act++;
            } else {
                active_rank[e] = 0xffffffffu;
            }
        }
        for (uint k = n_act; k <= max_buckets; ++k) {
            if (k < max_buckets) {
                expert_ids[k] = 0u;
            }
            pair_offsets[k] = offset;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < total_slots; s += 256u) {
        uint e = topk_ids[s];
        if (e < n_exp) {
            uint b = active_rank[e];
            if (b < max_buckets) {
                uint pos = atomic_fetch_add_explicit(&cursors[b], 1u, memory_order_relaxed);
                pair_slots[pos] = s;
            }
        }
    }
}

// Sigmoid/softmax router with optional expert score bias (`exp_probs_b.bias`),
// top-K selection (tie-break on smaller ID), routed scaling factor, and shared expert gate.
// Grid: (t_count, 1, 1), Threadgroup: (256, 1, 1). Supports num_experts <= 512.
kernel void moe_route_sigmoid_and_shared_gate(
    device const float* logits [[buffer(0)]],
    device const ushort* x [[buffer(1)]],
    device const ushort* shared_gate_w [[buffer(2)]],
    device const float* router_bias [[buffer(3)]],
    device uint* out_ids [[buffer(4)]],
    device float* out_weights [[buffer(5)]],
    device float* out_shared_scale [[buffer(6)]],
    constant MslMoeRouteParams& p [[buffer(7)]],
    constant float& routed_scaling_factor [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    constant uint& use_sigmoid [[buffer(10)]],
    device const float* expert_out_scale [[buffer(11)]],
    constant uint& has_expert_out_scale [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_probs[512];
    threadgroup float sm_choice[512];
    threadgroup uint sm_used[512];
    threadgroup float sm_f[8];
    threadgroup uint sm_u[8];

    if (t_idx >= p.t_count) {
        return;
    }

    uint ne = min(p.num_experts, 512u);
    ulong l_base = ulong(t_idx) * ulong(p.num_experts);

    if (use_sigmoid != 0u) {
        for (uint e = tid; e < ne; e += 256u) {
            float pv = sigmoid_clamped_f32(logits[l_base + ulong(e)]);
            sm_probs[e] = pv;
            sm_choice[e] = (has_bias != 0u) ? (pv + router_bias[e]) : pv;
            sm_used[e] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        float loc_max = NEG_INF_SENTINEL;
        for (uint e = tid; e < ne; e += 256u) {
            float lv = logits[l_base + ulong(e)];
            sm_probs[e] = lv;
            sm_used[e] = 0u;
            loc_max = max(loc_max, lv);
        }
        float gmax = block256_max_f32(loc_max, tid, simd_id, lane, sm_f);

        float loc_sum = 0.0f;
        for (uint e = tid; e < ne; e += 256u) {
            float ex = exp(sm_probs[e] - gmax);
            sm_probs[e] = ex;
            loc_sum += ex;
        }
        float gsum = block256_sum(loc_sum, tid, simd_id, lane, sm_f);
        float inv_sum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        for (uint e = tid; e < ne; e += 256u) {
            float pv = sm_probs[e] * inv_sum;
            sm_probs[e] = pv;
            sm_choice[e] = (has_bias != 0u) ? (pv + router_bias[e]) : pv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.has_shared_gate != 0u) {
        ulong x_base = ulong(t_idx) * ulong(p.h_dim);
        float d_dot = 0.0f;
        for (uint d = tid; d < p.h_dim; d += 256u) {
            d_dot += bf16_to_f32(x[x_base + ulong(d)]) * bf16_to_f32(shared_gate_w[d]);
        }
        float tot_sg = block256_sum(d_dot, tid, simd_id, lane, sm_f);
        if (tid == 0u) {
            out_shared_scale[t_idx] = sigmoid_clamped_f32(tot_sg);
        }
    } else if (tid == 0u) {
        out_shared_scale[t_idx] = 1.0f;
    }

    float sel_sum = 0.0f;
    ulong out_base = ulong(t_idx) * ulong(p.top_k);
    for (uint k_i = 0u; k_i < p.top_k; ++k_i) {
        float best_p = NEG_INF_SENTINEL;
        uint best_e = 0xFFFFFFFFu;
        for (uint e = tid; e < ne; e += 256u) {
            if (sm_used[e] == 0u) {
                float cv = sm_choice[e];
                if (best_e == 0xFFFFFFFFu || cv > best_p) {
                    best_p = cv;
                    best_e = e;
                }
            }
        }
        float win_c = block256_max_f32(best_p, tid, simd_id, lane, sm_f);
        uint cand_id = (best_e != 0xFFFFFFFFu && best_p == win_c) ? best_e : 0xFFFFFFFFu;
        uint win_e = block256_min_u32(cand_id, tid, simd_id, lane, sm_u);
        if (tid == 0u && win_e < ne) {
            sm_used[win_e] = 1u;
            float raw_w = sm_probs[win_e];
            out_ids[out_base + ulong(k_i)] = win_e;
            out_weights[out_base + ulong(k_i)] = raw_w;
            sel_sum += raw_w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float denom = (p.norm_topk_prob != 0u) ? max(sel_sum, 1e-20f) : 1.0f;
        float scale = routed_scaling_factor / denom;
        for (uint k_i = 0u; k_i < p.top_k; ++k_i) {
            float w = out_weights[out_base + ulong(k_i)] * scale;
            if (has_expert_out_scale != 0u) {
                uint eid = out_ids[out_base + ulong(k_i)];
                if (eid < ne) {
                    w *= expert_out_scale[eid];
                }
            }
            out_weights[out_base + ulong(k_i)] = w;
        }
    }
}

// MoE gate+up activation kernel (BF16), handles arbitrary t_count >= 1 and top_k.
// Grid: (ceil(inter_dim / 8), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_up_act_bf16(
    device const ushort* x [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const ushort* gate_up_w [[buffer(2)]],
    device ushort* out_h [[buffer(3)]],
    constant MslMoeFfnParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {
        return;
    }
    uint t_idx = tk_slot / p.top_k;
    uint eid = topk_ids[tk_slot];
    uint row = tg_id.x * 8u + simd_id;
    bool active = row < p.inter_dim;

    ulong x_base = ulong(t_idx) * ulong(p.h_dim);
    ulong exp_base = ulong(eid) * ulong(2u * p.inter_dim) * ulong(p.h_dim);
    ulong gw_base = exp_base + ulong(row) * ulong(p.h_dim);
    ulong uw_base = exp_base + ulong(row + p.inter_dim) * ulong(p.h_dim);

    float cg = 0.0f;
    float cu = 0.0f;
    for (uint k0 = 0u; k0 < p.h_dim; k0 += 1024u) {
        uint tile = min(1024u, p.h_dim - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(x[x_base + ulong(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint k = lane; k < tile; k += 32u) {
                float xv = sx[k];
                cg += bf16_to_f32(gate_up_w[gw_base + ulong(k0 + k)]) * xv;
                cu += bf16_to_f32(gate_up_w[uw_base + ulong(k0 + k)]) * xv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        float sg = simd_sum(cg);
        float su = simd_sum(cu);
        if (lane == 0u) {
            out_h[ulong(tk_slot) * ulong(p.inter_dim) + ulong(row)] =
                f32_to_bf16(moe_act_select(sg, p.act_kind) * su);
        }
    }
}

// MoE gate+up activation kernel (FP8 with per-row float scales).
// Grid: (ceil(inter_dim / 8), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_up_act_fp8(
    device const ushort* x [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const uchar* gate_up_w [[buffer(2)]],
    device const float* gate_up_scales [[buffer(3)]],
    device ushort* out_h [[buffer(4)]],
    constant MslMoeFfnParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {
        return;
    }
    uint t_idx = tk_slot / p.top_k;
    uint eid = topk_ids[tk_slot];
    uint row = tg_id.x * 8u + simd_id;
    bool active = row < p.inter_dim;

    ulong x_base = ulong(t_idx) * ulong(p.h_dim);
    ulong gr = ulong(eid) * ulong(2u * p.inter_dim) + ulong(row);
    ulong ur = gr + ulong(p.inter_dim);
    ulong gw_base = gr * ulong(p.h_dim);
    ulong uw_base = ur * ulong(p.h_dim);

    float cg = 0.0f;
    float cu = 0.0f;
    for (uint k0 = 0u; k0 < p.h_dim; k0 += 1024u) {
        uint tile = min(1024u, p.h_dim - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(x[x_base + ulong(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint k = lane; k < tile; k += 32u) {
                float xv = sx[k];
                cg += e4m3_to_f32(gate_up_w[gw_base + ulong(k0 + k)]) * xv;
                cu += e4m3_to_f32(gate_up_w[uw_base + ulong(k0 + k)]) * xv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        float sg = simd_sum(cg) * gate_up_scales[gr];
        float su = simd_sum(cu) * gate_up_scales[ur];
        if (lane == 0u) {
            out_h[ulong(tk_slot) * ulong(p.inter_dim) + ulong(row)] =
                f32_to_bf16(moe_act_select(sg, p.act_kind) * su);
        }
    }
}

// MoE gate+up activation kernel (NVFP4 without Hadamard, matching PTX MoE experts).
// Grid: (ceil(inter_dim / 8), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_up_act_nvfp4(
    device const ushort* x [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const uchar* gate_up_packed [[buffer(2)]],
    device const uchar* gate_up_scales [[buffer(3)]],
    device const float* gate_scale2 [[buffer(4)]],
    device const float* up_scale2 [[buffer(5)]],
    device ushort* out_h [[buffer(6)]],
    constant MslMoeFfnParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {
        return;
    }
    uint t_idx = tk_slot / p.top_k;
    uint eid = topk_ids[tk_slot];
    uint row = tg_id.x * 8u + simd_id;
    bool active = row < p.inter_dim;

    uint half_cols = p.h_dim >> 1;
    uint blk_cols = p.h_dim >> 4;
    ulong x_base = ulong(t_idx) * ulong(p.h_dim);
    ulong gr = ulong(eid) * ulong(2u * p.inter_dim) + ulong(row);
    ulong ur = gr + ulong(p.inter_dim);
    ulong gw_base = gr * ulong(half_cols);
    ulong uw_base = ur * ulong(half_cols);
    ulong gs_base = gr * ulong(blk_cols);
    ulong us_base = ur * ulong(blk_cols);

    float cg = 0.0f;
    float cu = 0.0f;
    for (uint k0 = 0u; k0 < p.h_dim; k0 += 1024u) {
        uint tile = min(1024u, p.h_dim - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(x[x_base + ulong(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            uint n_blks = tile >> 4;
            uint blk0 = k0 >> 4;
            device const uint2* wp_g = reinterpret_cast<device const uint2*>(gate_up_packed + gw_base);
            device const uint2* wp_u = reinterpret_cast<device const uint2*>(gate_up_packed + uw_base);
            threadgroup const float4* sx4 = reinterpret_cast<threadgroup const float4*>(sx);
            for (uint b = lane; b < n_blks; b += 32u) {
                uint gb = blk0 + b;
                threadgroup const float4* sb = sx4 + (b << 2);
                float4 fx0 = sb[0], fx1 = sb[1], fx2 = sb[2], fx3 = sb[3];
                cg += dot_nvfp4_blk_f32x4(wp_g[gb], gate_up_scales[gs_base + ulong(gb)], fx0, fx1, fx2, fx3);
                cu += dot_nvfp4_blk_f32x4(wp_u[gb], gate_up_scales[us_base + ulong(gb)], fx0, fx1, fx2, fx3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        float sg = simd_sum(cg) * gate_scale2[eid];
        float su = simd_sum(cu) * up_scale2[eid];
        if (lane == 0u) {
            out_h[ulong(tk_slot) * ulong(p.inter_dim) + ulong(row)] =
                f32_to_bf16(moe_act_select(sg, p.act_kind) * su);
        }
    }
}

// MoE down combine (BF16) -> y_accum[t * top_k + k_slot, h_dim] (f32).
// Grid: (ceil(h_dim / 8), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_down_combine_bf16(
    device const ushort* moe_h [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device const ushort* down_w [[buffer(3)]],
    device float* y_accum [[buffer(4)]],
    constant MslMoeFfnParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {
        return;
    }
    uint eid = topk_ids[tk_slot];
    float rw = topk_weights[tk_slot];
    uint row = tg_id.x * 8u + simd_id;
    bool active = row < p.h_dim;

    ulong h_base = ulong(tk_slot) * ulong(p.inter_dim);
    ulong dr = ulong(eid) * ulong(p.h_dim) + ulong(row);
    ulong dw_base = dr * ulong(p.inter_dim);

    float acc = 0.0f;
    for (uint k0 = 0u; k0 < p.inter_dim; k0 += 1024u) {
        uint tile = min(1024u, p.inter_dim - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(moe_h[h_base + ulong(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint k = lane; k < tile; k += 32u) {
                acc += bf16_to_f32(down_w[dw_base + ulong(k0 + k)]) * sx[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        float tot = simd_sum(acc) * rw;
        if (lane == 0u) {
            y_accum[ulong(tk_slot) * ulong(p.h_dim) + ulong(row)] = tot;
        }
    }
}

// MoE down combine (FP8 with per-row float scales).
// Grid: (ceil(h_dim / 8), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_down_combine_fp8(
    device const ushort* moe_h [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device const uchar* down_w [[buffer(3)]],
    device const float* down_scales [[buffer(4)]],
    device float* y_accum [[buffer(5)]],
    constant MslMoeFfnParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {
        return;
    }
    uint eid = topk_ids[tk_slot];
    float rw = topk_weights[tk_slot];
    uint row = tg_id.x * 8u + simd_id;
    bool active = row < p.h_dim;

    ulong h_base = ulong(tk_slot) * ulong(p.inter_dim);
    ulong dr = ulong(eid) * ulong(p.h_dim) + ulong(row);
    ulong dw_base = dr * ulong(p.inter_dim);

    float acc = 0.0f;
    for (uint k0 = 0u; k0 < p.inter_dim; k0 += 1024u) {
        uint tile = min(1024u, p.inter_dim - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(moe_h[h_base + ulong(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint k = lane; k < tile; k += 32u) {
                acc += e4m3_to_f32(down_w[dw_base + ulong(k0 + k)]) * sx[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        float tot = simd_sum(acc) * (down_scales[dr] * rw);
        if (lane == 0u) {
            y_accum[ulong(tk_slot) * ulong(p.h_dim) + ulong(row)] = tot;
        }
    }
}

// MoE down combine (NVFP4 without Hadamard, matching PTX MoE experts).
// Grid: (ceil(h_dim / 8), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_down_combine_nvfp4(
    device const ushort* moe_h [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device const uchar* down_packed [[buffer(3)]],
    device const uchar* down_scales [[buffer(4)]],
    device const float* down_scale2 [[buffer(5)]],
    device float* y_accum [[buffer(6)]],
    constant MslMoeFfnParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {
        return;
    }
    uint eid = topk_ids[tk_slot];
    float rw = topk_weights[tk_slot];
    uint row = tg_id.x * 8u + simd_id;
    bool active = row < p.h_dim;

    uint half_cols = p.inter_dim >> 1;
    uint blk_cols = p.inter_dim >> 4;
    ulong h_base = ulong(tk_slot) * ulong(p.inter_dim);
    ulong dr = ulong(eid) * ulong(p.h_dim) + ulong(row);
    ulong dw_base = dr * ulong(half_cols);
    ulong ds_base = dr * ulong(blk_cols);

    float acc = 0.0f;
    for (uint k0 = 0u; k0 < p.inter_dim; k0 += 1024u) {
        uint tile = min(1024u, p.inter_dim - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(moe_h[h_base + ulong(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            uint n_blks = tile >> 4;
            uint blk0 = k0 >> 4;
            device const uint2* wp_d = reinterpret_cast<device const uint2*>(down_packed + dw_base);
            threadgroup const float4* sx4 = reinterpret_cast<threadgroup const float4*>(sx);
            for (uint b = lane; b < n_blks; b += 32u) {
                uint gb = blk0 + b;
                acc += dot_nvfp4_blk_tg(wp_d[gb], down_scales[ds_base + ulong(gb)], sx4 + (b << 2));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        float tot = simd_sum(acc) * (down_scale2[eid] * rw);
        if (lane == 0u) {
            y_accum[ulong(tk_slot) * ulong(p.h_dim) + ulong(row)] = tot;
        }
    }
}

// Deterministic reduction of routed MoE outputs + optional shared expert output into BF16.
// Grid: (ceil(h_dim / 256), t_count, 1), Threadgroup: (256, 1, 1).
kernel void moe_reduce_bf16(
    device const float* y_accum [[buffer(0)]],
    device const ushort* shared_y [[buffer(1)]],
    device const float* shared_scale [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    constant MslMoeReduceParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t_idx = gid.y;
    if (d >= p.h_dim || t_idx >= p.t_count) {
        return;
    }
    float acc = 0.0f;
    ulong base_slot = ulong(t_idx) * ulong(p.top_k);
    for (uint kk = 0u; kk < p.top_k; ++kk) {
        acc += y_accum[(base_slot + ulong(kk)) * ulong(p.h_dim) + ulong(d)];
    }
    ulong t_off = ulong(t_idx) * ulong(p.h_dim) + ulong(d);
    if (p.has_shared_y != 0u) {
        float sg = (p.has_shared_scale != 0u) ? shared_scale[t_idx] : 1.0f;
        acc += sg * bf16_to_f32(shared_y[t_off]);
    }
    out_bf16[t_off] = f32_to_bf16(acc);
}

// Half-tile MoE gate+up activation (BF16, NR1H=16: 2 rows per simdgroup, 16 rows/TG).
// Grid: (ceil(inter_dim / 16), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_up_act_bf16_nr16(
    device const ushort* x [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const ushort* gate_up_w [[buffer(2)]],
    device ushort* out_h [[buffer(3)]],
    constant MslMoeFfnParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {
        return;
    }
    uint t_idx = tk_slot / p.top_k;
    uint eid = topk_ids[tk_slot];
    uint r0 = tg_id.x * 16u + (simd_id << 1u);
    uint r1 = r0 + 1u;
    bool act0 = r0 < p.inter_dim;
    bool act1 = r1 < p.inter_dim;

    ulong x_base = ulong(t_idx) * ulong(p.h_dim);
    ulong exp_base = ulong(eid) * ulong(2u * p.inter_dim) * ulong(p.h_dim);
    ulong gw0 = exp_base + ulong(r0) * ulong(p.h_dim);
    ulong uw0 = exp_base + ulong(r0 + p.inter_dim) * ulong(p.h_dim);
    ulong gw1 = exp_base + ulong(r1) * ulong(p.h_dim);
    ulong uw1 = exp_base + ulong(r1 + p.inter_dim) * ulong(p.h_dim);

    float cg0 = 0.0f, cu0 = 0.0f, cg1 = 0.0f, cu1 = 0.0f;
    for (uint k0 = 0u; k0 < p.h_dim; k0 += 1024u) {
        uint tile = min(1024u, p.h_dim - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(x[x_base + ulong(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < tile; k += 32u) {
            float xv = sx[k];
            if (act0) {
                cg0 += bf16_to_f32(gate_up_w[gw0 + ulong(k0 + k)]) * xv;
                cu0 += bf16_to_f32(gate_up_w[uw0 + ulong(k0 + k)]) * xv;
            }
            if (act1) {
                cg1 += bf16_to_f32(gate_up_w[gw1 + ulong(k0 + k)]) * xv;
                cu1 += bf16_to_f32(gate_up_w[uw1 + ulong(k0 + k)]) * xv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (act0) {
        float sg = simd_sum(cg0);
        float su = simd_sum(cu0);
        if (lane == 0u) {
            out_h[ulong(tk_slot) * ulong(p.inter_dim) + ulong(r0)] =
                f32_to_bf16(moe_act_select(sg, p.act_kind) * su);
        }
    }
    if (act1) {
        float sg = simd_sum(cg1);
        float su = simd_sum(cu1);
        if (lane == 0u) {
            out_h[ulong(tk_slot) * ulong(p.inter_dim) + ulong(r1)] =
                f32_to_bf16(moe_act_select(sg, p.act_kind) * su);
        }
    }
}

// Half-tile MoE gate+up activation (FP8, NR1H=16).
// Grid: (ceil(inter_dim / 16), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_up_act_fp8_nr16(
    device const ushort* x [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const uchar* gate_up_w [[buffer(2)]],
    device const float* gate_up_scales [[buffer(3)]],
    device ushort* out_h [[buffer(4)]],
    constant MslMoeFfnParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {
        return;
    }
    uint t_idx = tk_slot / p.top_k;
    uint eid = topk_ids[tk_slot];
    uint r0 = tg_id.x * 16u + (simd_id << 1u);
    uint r1 = r0 + 1u;
    bool act0 = r0 < p.inter_dim;
    bool act1 = r1 < p.inter_dim;

    ulong x_base = ulong(t_idx) * ulong(p.h_dim);
    ulong gr0 = ulong(eid) * ulong(2u * p.inter_dim) + ulong(r0);
    ulong ur0 = gr0 + ulong(p.inter_dim);
    ulong gr1 = ulong(eid) * ulong(2u * p.inter_dim) + ulong(r1);
    ulong ur1 = gr1 + ulong(p.inter_dim);

    float cg0 = 0.0f, cu0 = 0.0f, cg1 = 0.0f, cu1 = 0.0f;
    for (uint k0 = 0u; k0 < p.h_dim; k0 += 1024u) {
        uint tile = min(1024u, p.h_dim - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(x[x_base + ulong(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < tile; k += 32u) {
            float xv = sx[k];
            if (act0) {
                cg0 += e4m3_to_f32(gate_up_w[gr0 * ulong(p.h_dim) + ulong(k0 + k)]) * xv;
                cu0 += e4m3_to_f32(gate_up_w[ur0 * ulong(p.h_dim) + ulong(k0 + k)]) * xv;
            }
            if (act1) {
                cg1 += e4m3_to_f32(gate_up_w[gr1 * ulong(p.h_dim) + ulong(k0 + k)]) * xv;
                cu1 += e4m3_to_f32(gate_up_w[ur1 * ulong(p.h_dim) + ulong(k0 + k)]) * xv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (act0) {
        float sg = simd_sum(cg0) * gate_up_scales[gr0];
        float su = simd_sum(cu0) * gate_up_scales[ur0];
        if (lane == 0u) {
            out_h[ulong(tk_slot) * ulong(p.inter_dim) + ulong(r0)] =
                f32_to_bf16(moe_act_select(sg, p.act_kind) * su);
        }
    }
    if (act1) {
        float sg = simd_sum(cg1) * gate_up_scales[gr1];
        float su = simd_sum(cu1) * gate_up_scales[ur1];
        if (lane == 0u) {
            out_h[ulong(tk_slot) * ulong(p.inter_dim) + ulong(r1)] =
                f32_to_bf16(moe_act_select(sg, p.act_kind) * su);
        }
    }
}

// Half-tile MoE gate+up activation (NVFP4, NR1H=16).
// Grid: (ceil(inter_dim / 16), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_up_act_nvfp4_nr16(
    device const ushort* x [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const uchar* gate_up_packed [[buffer(2)]],
    device const uchar* gate_up_scales [[buffer(3)]],
    device const float* gate_scale2 [[buffer(4)]],
    device const float* up_scale2 [[buffer(5)]],
    device ushort* out_h [[buffer(6)]],
    constant MslMoeFfnParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {
        return;
    }
    uint t_idx = tk_slot / p.top_k;
    uint eid = topk_ids[tk_slot];
    uint r0 = tg_id.x * 16u + (simd_id << 1u);
    uint r1 = r0 + 1u;
    bool act0 = r0 < p.inter_dim;
    bool act1 = r1 < p.inter_dim;

    uint half_cols = p.h_dim >> 1;
    uint blk_cols = p.h_dim >> 4;
    ulong x_base = ulong(t_idx) * ulong(p.h_dim);
    ulong gr0 = ulong(eid) * ulong(2u * p.inter_dim) + ulong(r0);
    ulong ur0 = gr0 + ulong(p.inter_dim);
    ulong gr1 = ulong(eid) * ulong(2u * p.inter_dim) + ulong(r1);
    ulong ur1 = gr1 + ulong(p.inter_dim);

    float cg0 = 0.0f, cu0 = 0.0f, cg1 = 0.0f, cu1 = 0.0f;
    for (uint k0 = 0u; k0 < p.h_dim; k0 += 1024u) {
        uint tile = min(1024u, p.h_dim - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(x[x_base + ulong(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_blks = tile >> 4;
        uint blk0 = k0 >> 4;
        threadgroup const float4* sx4 = reinterpret_cast<threadgroup const float4*>(sx);
        device const uint2* wp_g0 = reinterpret_cast<device const uint2*>(gate_up_packed + gr0 * ulong(half_cols));
        device const uint2* wp_u0 = reinterpret_cast<device const uint2*>(gate_up_packed + ur0 * ulong(half_cols));
        device const uint2* wp_g1 = reinterpret_cast<device const uint2*>(gate_up_packed + gr1 * ulong(half_cols));
        device const uint2* wp_u1 = reinterpret_cast<device const uint2*>(gate_up_packed + ur1 * ulong(half_cols));
        for (uint b = lane; b < n_blks; b += 32u) {
            uint gb = blk0 + b;
            threadgroup const float4* sb = sx4 + (b << 2);
            float4 fx0 = sb[0], fx1 = sb[1], fx2 = sb[2], fx3 = sb[3];
            if (act0) {
                cg0 += dot_nvfp4_blk_f32x4(wp_g0[gb], gate_up_scales[gr0 * ulong(blk_cols) + ulong(gb)], fx0, fx1, fx2, fx3);
                cu0 += dot_nvfp4_blk_f32x4(wp_u0[gb], gate_up_scales[ur0 * ulong(blk_cols) + ulong(gb)], fx0, fx1, fx2, fx3);
            }
            if (act1) {
                cg1 += dot_nvfp4_blk_f32x4(wp_g1[gb], gate_up_scales[gr1 * ulong(blk_cols) + ulong(gb)], fx0, fx1, fx2, fx3);
                cu1 += dot_nvfp4_blk_f32x4(wp_u1[gb], gate_up_scales[ur1 * ulong(blk_cols) + ulong(gb)], fx0, fx1, fx2, fx3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (act0) {
        float sg = simd_sum(cg0) * gate_scale2[eid];
        float su = simd_sum(cu0) * up_scale2[eid];
        if (lane == 0u) {
            out_h[ulong(tk_slot) * ulong(p.inter_dim) + ulong(r0)] =
                f32_to_bf16(moe_act_select(sg, p.act_kind) * su);
        }
    }
    if (act1) {
        float sg = simd_sum(cg1) * gate_scale2[eid];
        float su = simd_sum(cu1) * up_scale2[eid];
        if (lane == 0u) {
            out_h[ulong(tk_slot) * ulong(p.inter_dim) + ulong(r1)] =
                f32_to_bf16(moe_act_select(sg, p.act_kind) * su);
        }
    }
}

// Half-tile MoE down combine (BF16, NR1H=16).
// Grid: (ceil(h_dim / 16), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_down_combine_bf16_nr16(
    device const ushort* moe_h [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device const ushort* down_w [[buffer(3)]],
    device float* y_accum [[buffer(4)]],
    constant MslMoeFfnParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {
        return;
    }
    uint eid = topk_ids[tk_slot];
    float rw = topk_weights[tk_slot];
    uint r0 = tg_id.x * 16u + (simd_id << 1u);
    uint r1 = r0 + 1u;
    bool act0 = r0 < p.h_dim;
    bool act1 = r1 < p.h_dim;

    ulong h_base = ulong(tk_slot) * ulong(p.inter_dim);
    ulong dw0 = (ulong(eid) * ulong(p.h_dim) + ulong(r0)) * ulong(p.inter_dim);
    ulong dw1 = (ulong(eid) * ulong(p.h_dim) + ulong(r1)) * ulong(p.inter_dim);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k0 = 0u; k0 < p.inter_dim; k0 += 1024u) {
        uint tile = min(1024u, p.inter_dim - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(moe_h[h_base + ulong(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < tile; k += 32u) {
            float xv = sx[k];
            if (act0) {
                acc0 += bf16_to_f32(down_w[dw0 + ulong(k0 + k)]) * xv;
            }
            if (act1) {
                acc1 += bf16_to_f32(down_w[dw1 + ulong(k0 + k)]) * xv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (act0) {
        float tot = simd_sum(acc0) * rw;
        if (lane == 0u) {
            y_accum[ulong(tk_slot) * ulong(p.h_dim) + ulong(r0)] = tot;
        }
    }
    if (act1) {
        float tot = simd_sum(acc1) * rw;
        if (lane == 0u) {
            y_accum[ulong(tk_slot) * ulong(p.h_dim) + ulong(r1)] = tot;
        }
    }
}

// Half-tile MoE down combine (FP8, NR1H=16).
// Grid: (ceil(h_dim / 16), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_down_combine_fp8_nr16(
    device const ushort* moe_h [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device const uchar* down_w [[buffer(3)]],
    device const float* down_scales [[buffer(4)]],
    device float* y_accum [[buffer(5)]],
    constant MslMoeFfnParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {
        return;
    }
    uint eid = topk_ids[tk_slot];
    float rw = topk_weights[tk_slot];
    uint r0 = tg_id.x * 16u + (simd_id << 1u);
    uint r1 = r0 + 1u;
    bool act0 = r0 < p.h_dim;
    bool act1 = r1 < p.h_dim;

    ulong h_base = ulong(tk_slot) * ulong(p.inter_dim);
    ulong dr0 = ulong(eid) * ulong(p.h_dim) + ulong(r0);
    ulong dr1 = ulong(eid) * ulong(p.h_dim) + ulong(r1);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k0 = 0u; k0 < p.inter_dim; k0 += 1024u) {
        uint tile = min(1024u, p.inter_dim - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(moe_h[h_base + ulong(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < tile; k += 32u) {
            float xv = sx[k];
            if (act0) {
                acc0 += e4m3_to_f32(down_w[dr0 * ulong(p.inter_dim) + ulong(k0 + k)]) * xv;
            }
            if (act1) {
                acc1 += e4m3_to_f32(down_w[dr1 * ulong(p.inter_dim) + ulong(k0 + k)]) * xv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (act0) {
        float tot = simd_sum(acc0) * (down_scales[dr0] * rw);
        if (lane == 0u) {
            y_accum[ulong(tk_slot) * ulong(p.h_dim) + ulong(r0)] = tot;
        }
    }
    if (act1) {
        float tot = simd_sum(acc1) * (down_scales[dr1] * rw);
        if (lane == 0u) {
            y_accum[ulong(tk_slot) * ulong(p.h_dim) + ulong(r1)] = tot;
        }
    }
}

// Half-tile MoE down combine (NVFP4, NR1H=16).
// Grid: (ceil(h_dim / 16), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_down_combine_nvfp4_nr16(
    device const ushort* moe_h [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device const uchar* down_packed [[buffer(3)]],
    device const uchar* down_scales [[buffer(4)]],
    device const float* down_scale2 [[buffer(5)]],
    device float* y_accum [[buffer(6)]],
    constant MslMoeFfnParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {
        return;
    }
    uint eid = topk_ids[tk_slot];
    float rw = topk_weights[tk_slot];
    uint r0 = tg_id.x * 16u + (simd_id << 1u);
    uint r1 = r0 + 1u;
    bool act0 = r0 < p.h_dim;
    bool act1 = r1 < p.h_dim;

    uint half_cols = p.inter_dim >> 1;
    uint blk_cols = p.inter_dim >> 4;
    ulong h_base = ulong(tk_slot) * ulong(p.inter_dim);
    ulong dr0 = ulong(eid) * ulong(p.h_dim) + ulong(r0);
    ulong dr1 = ulong(eid) * ulong(p.h_dim) + ulong(r1);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k0 = 0u; k0 < p.inter_dim; k0 += 1024u) {
        uint tile = min(1024u, p.inter_dim - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(moe_h[h_base + ulong(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_blks = tile >> 4;
        uint blk0 = k0 >> 4;
        device const uint2* wp_d0 = reinterpret_cast<device const uint2*>(down_packed + dr0 * ulong(half_cols));
        device const uint2* wp_d1 = reinterpret_cast<device const uint2*>(down_packed + dr1 * ulong(half_cols));
        threadgroup const float4* sx4 = reinterpret_cast<threadgroup const float4*>(sx);
        for (uint b = lane; b < n_blks; b += 32u) {
            uint gb = blk0 + b;
            if (act0) {
                acc0 += dot_nvfp4_blk_tg(wp_d0[gb], down_scales[dr0 * ulong(blk_cols) + ulong(gb)], sx4 + (b << 2));
            }
            if (act1) {
                acc1 += dot_nvfp4_blk_tg(wp_d1[gb], down_scales[dr1 * ulong(blk_cols) + ulong(gb)], sx4 + (b << 2));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (act0) {
        float tot = simd_sum(acc0) * (down_scale2[eid] * rw);
        if (lane == 0u) {
            y_accum[ulong(tk_slot) * ulong(p.h_dim) + ulong(r0)] = tot;
        }
    }
    if (act1) {
        float tot = simd_sum(acc1) * (down_scale2[eid] * rw);
        if (lane == 0u) {
            y_accum[ulong(tk_slot) * ulong(p.h_dim) + ulong(r1)] = tot;
        }
    }
}

// LM head full logits (BF16). Applies optional softcap when p.softcap > 0.
// Grid: (ceil(vocab / 8), t_count, 1), Threadgroup: (256, 1, 1).
kernel void lm_head_logits_bf16(
    device const ushort* h [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device float* out_logits [[buffer(2)]],
    constant MslLmHeadParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 8u + simd_id;
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count || row >= p.vocab) {
        return;
    }
    ulong h_base = ulong(t_idx) * ulong(p.h_dim);
    ulong w_base = ulong(row) * ulong(p.h_dim);

    float acc = dot_bf16_row_vec(h + h_base, w + w_base, p.h_dim, lane);
    float score = simd_sum(acc);
    if (p.softcap > 0.0f) {
        score = p.softcap * tanh_clamped_f32(score / p.softcap);
    }
    if (lane == 0u) {
        out_logits[ulong(t_idx) * ulong(p.vocab) + ulong(row)] = score;
    }
}

// LM head full logits (FP8 with per-row scales).
// Grid: (ceil(vocab / 8), t_count, 1), Threadgroup: (256, 1, 1).
kernel void lm_head_logits_fp8(
    device const ushort* h [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* out_logits [[buffer(3)]],
    constant MslLmHeadParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 8u + simd_id;
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count || row >= p.vocab) {
        return;
    }
    ulong h_base = ulong(t_idx) * ulong(p.h_dim);
    ulong w_base = ulong(row) * ulong(p.h_dim);

    float acc = dot_fp8_row_vec(h + h_base, w + w_base, p.h_dim, lane);
    float score = simd_sum(acc) * w_scales[row];
    if (p.softcap > 0.0f) {
        score = p.softcap * tanh_clamped_f32(score / p.softcap);
    }
    if (lane == 0u) {
        out_logits[ulong(t_idx) * ulong(p.vocab) + ulong(row)] = score;
    }
}

// LM head full logits (NVFP4 with optional Hadamard + scalar tensor_scale).
// Grid: (ceil(vocab / 8), t_count, 1), Threadgroup: (256, 1, 1).
kernel void lm_head_logits_nvfp4(
    device const ushort* h [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const uchar* w_scales [[buffer(2)]],
    device float* out_logits [[buffer(3)]],
    constant MslLmHeadParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 8u + simd_id;
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count || row >= p.vocab) {
        return;
    }
    uint half_cols = p.h_dim >> 1;
    uint blk_cols = p.h_dim >> 4;
    ulong h_base = ulong(t_idx) * ulong(p.h_dim);
    ulong w_base = ulong(row) * ulong(half_cols);
    ulong s_base = ulong(row) * ulong(blk_cols);

    device const uint2* wp = reinterpret_cast<device const uint2*>(w_packed + w_base);
    device const ushort4* x4 = reinterpret_cast<device const ushort4*>(h + h_base);
    float acc = 0.0f;
    if (p.use_hadamard == 0u) {
        for (uint gb = lane; gb < blk_cols; gb += 32u) {
            acc += dot_nvfp4_blk_global(wp[gb], w_scales[s_base + gb], x4 + (gb << 2));
        }
    } else {
        for (uint gb = lane; gb < blk_cols; gb += 32u) {
            device const ushort4* xt = x4 + (gb << 2);
            float4 a0 = bf16x4_to_f32x4(xt[0]);
            float4 a1 = bf16x4_to_f32x4(xt[1]);
            float4 a2 = bf16x4_to_f32x4(xt[2]);
            float4 a3 = bf16x4_to_f32x4(xt[3]);
            float xv[16] = {
                a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w
            };
            hadamard16_inplace(xv);
            acc += dot_nvfp4_blk_f32x4(
                wp[gb],
                w_scales[s_base + gb],
                float4(xv[0], xv[1], xv[2], xv[3]),
                float4(xv[4], xv[5], xv[6], xv[7]),
                float4(xv[8], xv[9], xv[10], xv[11]),
                float4(xv[12], xv[13], xv[14], xv[15])
            );
        }
    }
    float score = simd_sum(acc) * p.tensor_scale;
    if (p.softcap > 0.0f) {
        score = p.softcap * tanh_clamped_f32(score / p.softcap);
    }
    if (lane == 0u) {
        out_logits[ulong(t_idx) * ulong(p.vocab) + ulong(row)] = score;
    }
}

inline void topk16_insert(
    thread float best_s[16],
    thread uint best_i[16],
    float score,
    uint row_id
) {
    uint worst_idx = 0u;
    float worst_s = best_s[0];
    uint worst_id = best_i[0];
    for (uint m = 1u; m < 16u; ++m) {
        bool worse = (best_i[m] == 0xFFFFFFFFu && worst_id != 0xFFFFFFFFu)
            || (best_s[m] < worst_s)
            || (best_s[m] == worst_s && best_i[m] > worst_id);
        if (worse) {
            worst_idx = m;
            worst_s = best_s[m];
            worst_id = best_i[m];
        }
    }
    bool better = (worst_id == 0xFFFFFFFFu)
        || (score > worst_s)
        || (score == worst_s && row_id < worst_id);
    if (better) {
        best_s[worst_idx] = score;
        best_i[worst_idx] = row_id;
    }
}

inline void topk16_insert_tg(
    threadgroup float* best_s,
    threadgroup uint* best_i,
    float score,
    uint row_id
) {
    uint worst_idx = 0u;
    float worst_s = best_s[0];
    uint worst_id = best_i[0];
    for (uint m = 1u; m < 16u; ++m) {
        bool worse = (best_i[m] == 0xFFFFFFFFu && worst_id != 0xFFFFFFFFu)
            || (best_s[m] < worst_s)
            || (best_s[m] == worst_s && best_i[m] > worst_id);
        if (worse) {
            worst_idx = m;
            worst_s = best_s[m];
            worst_id = best_i[m];
        }
    }
    bool better = (worst_id == 0xFFFFFFFFu)
        || (score > worst_s)
        || (score == worst_s && row_id < worst_id);
    if (better) {
        best_s[worst_idx] = score;
        best_i[worst_idx] = row_id;
    }
}

inline void emit_partition_top16(
    thread float best_s[16],
    thread uint best_i[16],
    device float* part_scores,
    device uint* part_ids,
    constant MslLmHeadParams& p,
    threadgroup float* sm_scores,
    threadgroup uint* sm_ids,
    threadgroup float* sm_f,
    threadgroup uint* sm_u,
    uint tid,
    uint part_id,
    uint t_idx,
    uint simd_id,
    uint lane
) {
    if (lane == 0u) {
        for (uint m = 0u; m < 16u; ++m) {
            sm_scores[simd_id * 16u + m] = best_s[m];
            sm_ids[simd_id * 16u + m] = best_i[m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong out_base = (ulong(t_idx) * ulong(p.n_parts) + ulong(part_id)) * ulong(16);
    for (uint m = 0u; m < 16u; ++m) {
        float loc_s = (tid < 128u && sm_ids[tid] != 0xFFFFFFFFu) ? sm_scores[tid] : NEG_INF_SENTINEL;
        float gmax = block256_max_f32(loc_s, tid, simd_id, lane, sm_f);
        uint cand_id = (tid < 128u && sm_ids[tid] != 0xFFFFFFFFu && loc_s == gmax)
            ? sm_ids[tid]
            : 0xFFFFFFFFu;
        uint win_id = block256_min_u32(cand_id, tid, simd_id, lane, sm_u);
        if (tid < 128u && sm_ids[tid] == win_id && win_id != 0xFFFFFFFFu) {
            sm_ids[tid] = 0xFFFFFFFFu;
            sm_scores[tid] = NEG_INF_SENTINEL;
        }
        if (tid == 0u) {
            part_scores[out_base + ulong(m)] = (win_id != 0xFFFFFFFFu) ? gmax : NEG_INF_SENTINEL;
            part_ids[out_base + ulong(m)] = win_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void emit_tile_top16(
    threadgroup float* sm_best_s,
    threadgroup uint* sm_best_i,
    device float* part_scores,
    device uint* part_ids,
    constant MslLmHeadParams& p,
    threadgroup float* sm_scores,
    threadgroup uint* sm_ids,
    threadgroup float* sm_f,
    threadgroup uint* sm_u,
    uint tid,
    uint part_id,
    uint t0,
    uint t_n,
    uint simd_id,
    uint lane
) {
    for (uint ti = 0u; ti < t_n; ++ti) {
        float best_s[16];
        uint best_i[16];
        uint base = ti * 128u + simd_id * 16u;
        for (uint m = 0u; m < 16u; ++m) {
            best_s[m] = (lane == 0u) ? sm_best_s[base + m] : NEG_INF_SENTINEL;
            best_i[m] = (lane == 0u) ? sm_best_i[base + m] : 0xFFFFFFFFu;
        }
        emit_partition_top16(
            best_s, best_i, part_scores, part_ids, p,
            sm_scores, sm_ids, sm_f, sm_u,
            tid, part_id, t0 + ti, simd_id, lane
        );
    }
}

// LM head stage 1 top-16 per partition (BF16). Grid: (n_parts, ceil(t_count / 8), 1), TG: (256, 1, 1).
kernel void lm_head_topk_stage1_bf16(
    device const ushort* h [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device float* part_scores [[buffer(2)]],
    device uint* part_ids [[buffer(3)]],
    constant MslLmHeadParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_scores[128];
    threadgroup uint sm_ids[128];
    threadgroup float sm_f[8];
    threadgroup uint sm_u[8];
    threadgroup float sm_best_s[8 * 8 * 16];
    threadgroup uint sm_best_i[8 * 8 * 16];

    uint part_id = tg_id.x;
    uint t0 = tg_id.y * 8u;
    uint t_n = (t0 < p.t_count) ? min(8u, p.t_count - t0) : 0u;
    if (t_n == 0u || part_id >= p.n_parts) {
        return;
    }

    uint row_stride = p.n_parts * 8u;
    uint max_rounds = (p.vocab + row_stride - 1u) / max(row_stride, 1u);

    if (t_n == 1u) {
        float best_s[16];
        uint best_i[16];
        for (uint m = 0u; m < 16u; ++m) {
            best_s[m] = NEG_INF_SENTINEL;
            best_i[m] = 0xFFFFFFFFu;
        }
        ulong h_base = ulong(t0) * ulong(p.h_dim);
        for (uint round = 0u; round < max_rounds; ++round) {
            uint row = (round * p.n_parts + part_id) * 8u + simd_id;
            if (row < p.vocab) {
                float acc = dot_bf16_row_vec(h + h_base, w + ulong(row) * ulong(p.h_dim), p.h_dim, lane);
                float sc = simd_sum(acc);
                if (lane == 0u) {
                    topk16_insert(best_s, best_i, sc, row);
                }
            }
        }
        emit_partition_top16(
            best_s, best_i, part_scores, part_ids, p,
            sm_scores, sm_ids, sm_f, sm_u,
            tid, part_id, t0, simd_id, lane
        );
        return;
    }

    for (uint idx = tid; idx < t_n * 128u; idx += 256u) {
        sm_best_s[idx] = NEG_INF_SENTINEL;
        sm_best_i[idx] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool vec4 = (p.h_dim & 3u) == 0u;
    uint n4 = p.h_dim >> 2;
    device const ushort4* h4 = reinterpret_cast<device const ushort4*>(h + ulong(t0) * ulong(p.h_dim));

    for (uint round = 0u; round < max_rounds; ++round) {
        uint row = (round * p.n_parts + part_id) * 8u + simd_id;
        if (row < p.vocab) {
            float acc[8];
            for (uint ti = 0u; ti < t_n; ++ti) {
                acc[ti] = 0.0f;
            }
            ulong w_base = ulong(row) * ulong(p.h_dim);
            if (vec4) {
                device const ushort4* w4 = reinterpret_cast<device const ushort4*>(w + w_base);
                for (uint k4 = lane; k4 < n4; k4 += 32u) {
                    float4 fw = bf16x4_to_f32x4(w4[k4]);
                    for (uint ti = 0u; ti < t_n; ++ti) {
                        float4 fx = bf16x4_to_f32x4(h4[ulong(ti) * ulong(n4) + ulong(k4)]);
                        acc[ti] += dot(fw, fx);
                    }
                }
            } else {
                for (uint k = lane; k < p.h_dim; k += 32u) {
                    float fw = bf16_to_f32(w[w_base + ulong(k)]);
                    for (uint ti = 0u; ti < t_n; ++ti) {
                        float fx = bf16_to_f32(h[ulong(t0 + ti) * ulong(p.h_dim) + ulong(k)]);
                        acc[ti] = fma(fw, fx, acc[ti]);
                    }
                }
            }
            for (uint ti = 0u; ti < t_n; ++ti) {
                float sc = simd_sum(acc[ti]);
                if (lane == 0u) {
                    topk16_insert_tg(
                        sm_best_s + ti * 128u + simd_id * 16u,
                        sm_best_i + ti * 128u + simd_id * 16u,
                        sc,
                        row
                    );
                }
            }
        }
    }

    emit_tile_top16(
        sm_best_s, sm_best_i, part_scores, part_ids, p,
        sm_scores, sm_ids, sm_f, sm_u,
        tid, part_id, t0, t_n, simd_id, lane
    );
}

// LM head stage 1 top-16 per partition (FP8). Grid: (n_parts, ceil(t_count / 8), 1), TG: (256, 1, 1).
kernel void lm_head_topk_stage1_fp8(
    device const ushort* h [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* part_scores [[buffer(3)]],
    device uint* part_ids [[buffer(4)]],
    constant MslLmHeadParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_scores[128];
    threadgroup uint sm_ids[128];
    threadgroup float sm_f[8];
    threadgroup uint sm_u[8];
    threadgroup float sm_best_s[8 * 8 * 16];
    threadgroup uint sm_best_i[8 * 8 * 16];

    uint part_id = tg_id.x;
    uint t0 = tg_id.y * 8u;
    uint t_n = (t0 < p.t_count) ? min(8u, p.t_count - t0) : 0u;
    if (t_n == 0u || part_id >= p.n_parts) {
        return;
    }

    uint row_stride = p.n_parts * 8u;
    uint max_rounds = (p.vocab + row_stride - 1u) / max(row_stride, 1u);

    if (t_n == 1u) {
        float best_s[16];
        uint best_i[16];
        for (uint m = 0u; m < 16u; ++m) {
            best_s[m] = NEG_INF_SENTINEL;
            best_i[m] = 0xFFFFFFFFu;
        }
        ulong h_base = ulong(t0) * ulong(p.h_dim);
        for (uint round = 0u; round < max_rounds; ++round) {
            uint row = (round * p.n_parts + part_id) * 8u + simd_id;
            if (row < p.vocab) {
                float acc = dot_fp8_row_vec(h + h_base, w + ulong(row) * ulong(p.h_dim), p.h_dim, lane);
                float sc = simd_sum(acc) * w_scales[row];
                if (lane == 0u) {
                    topk16_insert(best_s, best_i, sc, row);
                }
            }
        }
        emit_partition_top16(
            best_s, best_i, part_scores, part_ids, p,
            sm_scores, sm_ids, sm_f, sm_u,
            tid, part_id, t0, simd_id, lane
        );
        return;
    }

    for (uint idx = tid; idx < t_n * 128u; idx += 256u) {
        sm_best_s[idx] = NEG_INF_SENTINEL;
        sm_best_i[idx] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool vec8 = (p.h_dim & 7u) == 0u;
    bool vec4 = (p.h_dim & 3u) == 0u;
    uint n8 = p.h_dim >> 3;
    uint n4 = p.h_dim >> 2;
    device const ushort4* h4 = reinterpret_cast<device const ushort4*>(h + ulong(t0) * ulong(p.h_dim));

    for (uint round = 0u; round < max_rounds; ++round) {
        uint row = (round * p.n_parts + part_id) * 8u + simd_id;
        if (row < p.vocab) {
            float acc[8];
            for (uint ti = 0u; ti < t_n; ++ti) {
                acc[ti] = 0.0f;
            }
            ulong w_base = ulong(row) * ulong(p.h_dim);
            if (vec8) {
                device const uint2* w8 = reinterpret_cast<device const uint2*>(w + w_base);
                for (uint k8 = lane; k8 < n8; k8 += 32u) {
                    uint2 pw = w8[k8];
                    float4 fw0 = e4m3x4_to_f32x4(pw.x);
                    float4 fw1 = e4m3x4_to_f32x4(pw.y);
                    uint xk = k8 << 1;
                    for (uint ti = 0u; ti < t_n; ++ti) {
                        ulong h_off4 = ulong(ti) * ulong(n4) + ulong(xk);
                        float4 fx0 = bf16x4_to_f32x4(h4[h_off4]);
                        float4 fx1 = bf16x4_to_f32x4(h4[h_off4 + 1u]);
                        acc[ti] += dot(fw0, fx0) + dot(fw1, fx1);
                    }
                }
            } else if (vec4) {
                device const uint* w4 = reinterpret_cast<device const uint*>(w + w_base);
                for (uint k4 = lane; k4 < n4; k4 += 32u) {
                    float4 fw = e4m3x4_to_f32x4(w4[k4]);
                    for (uint ti = 0u; ti < t_n; ++ti) {
                        float4 fx = bf16x4_to_f32x4(h4[ulong(ti) * ulong(n4) + ulong(k4)]);
                        acc[ti] += dot(fw, fx);
                    }
                }
            } else {
                for (uint k = lane; k < p.h_dim; k += 32u) {
                    float fw = e4m3_to_f32(w[w_base + ulong(k)]);
                    for (uint ti = 0u; ti < t_n; ++ti) {
                        float fx = bf16_to_f32(h[ulong(t0 + ti) * ulong(p.h_dim) + ulong(k)]);
                        acc[ti] = fma(fw, fx, acc[ti]);
                    }
                }
            }
            float w_sc = w_scales[row];
            for (uint ti = 0u; ti < t_n; ++ti) {
                float sc = simd_sum(acc[ti]) * w_sc;
                if (lane == 0u) {
                    topk16_insert_tg(
                        sm_best_s + ti * 128u + simd_id * 16u,
                        sm_best_i + ti * 128u + simd_id * 16u,
                        sc,
                        row
                    );
                }
            }
        }
    }

    emit_tile_top16(
        sm_best_s, sm_best_i, part_scores, part_ids, p,
        sm_scores, sm_ids, sm_f, sm_u,
        tid, part_id, t0, t_n, simd_id, lane
    );
}

// LM head stage 1 top-16 per partition (NVFP4). Grid: (n_parts, ceil(t_count / 8), 1), TG: (256, 1, 1).
kernel void lm_head_topk_stage1_nvfp4(
    device const ushort* h [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const uchar* w_scales [[buffer(2)]],
    device float* part_scores [[buffer(3)]],
    device uint* part_ids [[buffer(4)]],
    constant MslLmHeadParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_scores[128];
    threadgroup uint sm_ids[128];
    threadgroup float sm_f[8];
    threadgroup uint sm_u[8];
    threadgroup float sm_best_s[8 * 8 * 16];
    threadgroup uint sm_best_i[8 * 8 * 16];

    uint part_id = tg_id.x;
    uint t0 = tg_id.y * 8u;
    uint t_n = (t0 < p.t_count) ? min(8u, p.t_count - t0) : 0u;
    if (t_n == 0u || part_id >= p.n_parts) {
        return;
    }

    uint half_cols = p.h_dim >> 1;
    uint blk_cols = p.h_dim >> 4;
    uint row_stride = p.n_parts * 8u;
    uint max_rounds = (p.vocab + row_stride - 1u) / max(row_stride, 1u);

    if (t_n == 1u) {
        float best_s[16];
        uint best_i[16];
        for (uint m = 0u; m < 16u; ++m) {
            best_s[m] = NEG_INF_SENTINEL;
            best_i[m] = 0xFFFFFFFFu;
        }
        ulong h_base = ulong(t0) * ulong(p.h_dim);
        device const ushort4* x4_base = reinterpret_cast<device const ushort4*>(h + h_base);
        for (uint round = 0u; round < max_rounds; ++round) {
            uint row = (round * p.n_parts + part_id) * 8u + simd_id;
            if (row < p.vocab) {
                ulong w_base = ulong(row) * ulong(half_cols);
                ulong s_base = ulong(row) * ulong(blk_cols);
                device const uint2* wp = reinterpret_cast<device const uint2*>(w_packed + w_base);
                float acc = 0.0f;
                if (p.use_hadamard == 0u) {
                    for (uint gb = lane; gb < blk_cols; gb += 32u) {
                        acc += dot_nvfp4_blk_global(wp[gb], w_scales[s_base + gb], x4_base + (gb << 2));
                    }
                } else {
                    for (uint gb = lane; gb < blk_cols; gb += 32u) {
                        device const ushort4* xt = x4_base + (gb << 2);
                        float4 a0 = bf16x4_to_f32x4(xt[0]);
                        float4 a1 = bf16x4_to_f32x4(xt[1]);
                        float4 a2 = bf16x4_to_f32x4(xt[2]);
                        float4 a3 = bf16x4_to_f32x4(xt[3]);
                        float xv[16] = {
                            a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                            a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w
                        };
                        hadamard16_inplace(xv);
                        acc += dot_nvfp4_blk_f32x4(
                            wp[gb],
                            w_scales[s_base + gb],
                            float4(xv[0], xv[1], xv[2], xv[3]),
                            float4(xv[4], xv[5], xv[6], xv[7]),
                            float4(xv[8], xv[9], xv[10], xv[11]),
                            float4(xv[12], xv[13], xv[14], xv[15])
                        );
                    }
                }
                float sc = simd_sum(acc) * p.tensor_scale;
                if (lane == 0u) {
                    topk16_insert(best_s, best_i, sc, row);
                }
            }
        }
        emit_partition_top16(
            best_s, best_i, part_scores, part_ids, p,
            sm_scores, sm_ids, sm_f, sm_u,
            tid, part_id, t0, simd_id, lane
        );
        return;
    }

    for (uint idx = tid; idx < t_n * 128u; idx += 256u) {
        sm_best_s[idx] = NEG_INF_SENTINEL;
        sm_best_i[idx] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint h_stride4 = blk_cols << 2;
    device const ushort4* h4 = reinterpret_cast<device const ushort4*>(h + ulong(t0) * ulong(p.h_dim));

    for (uint round = 0u; round < max_rounds; ++round) {
        uint row = (round * p.n_parts + part_id) * 8u + simd_id;
        if (row < p.vocab) {
            float acc[8];
            for (uint ti = 0u; ti < t_n; ++ti) {
                acc[ti] = 0.0f;
            }
            ulong w_base = ulong(row) * ulong(half_cols);
            ulong s_base = ulong(row) * ulong(blk_cols);
            device const uint2* wp = reinterpret_cast<device const uint2*>(w_packed + w_base);
            for (uint gb = lane; gb < blk_cols; gb += 32u) {
                uint2 blk = wp[gb];
                float bs = UE4M3_LUT_2P14[w_scales[s_base + gb] & 0x7Fu];
                uint w0 = blk.x;
                float2 w04_l = float2(as_type<half2>(((w0 & 0x00080008u) << 12u) | ((w0 & 0x00070007u) << 9u))) * bs;
                float2 w15_l = float2(as_type<half2>(((w0 & 0x00800080u) << 8u)  | ((w0 & 0x00700070u) << 5u))) * bs;
                float2 w26_l = float2(as_type<half2>(((w0 & 0x08000800u) << 4u)  | ((w0 & 0x07000700u) << 1u))) * bs;
                float2 w37_l = float2(as_type<half2>((w0 & 0x80008000u)          | ((w0 & 0x70007000u) >> 3u))) * bs;
                uint w1 = blk.y;
                float2 w04_h = float2(as_type<half2>(((w1 & 0x00080008u) << 12u) | ((w1 & 0x00070007u) << 9u))) * bs;
                float2 w15_h = float2(as_type<half2>(((w1 & 0x00800080u) << 8u)  | ((w1 & 0x00700070u) << 5u))) * bs;
                float2 w26_h = float2(as_type<half2>(((w1 & 0x08000800u) << 4u)  | ((w1 & 0x07000700u) << 1u))) * bs;
                float2 w37_h = float2(as_type<half2>((w1 & 0x80008000u)          | ((w1 & 0x70007000u) >> 3u))) * bs;
                float wf[16] = {
                    w04_l.x, w15_l.x, w26_l.x, w37_l.x,
                    w04_l.y, w15_l.y, w26_l.y, w37_l.y,
                    w04_h.x, w15_h.x, w26_h.x, w37_h.x,
                    w04_h.y, w15_h.y, w26_h.y, w37_h.y
                };
                if (p.use_hadamard != 0u) {
                    hadamard16_inplace(wf);
                }
                float4 wf0 = float4(wf[0], wf[1], wf[2], wf[3]);
                float4 wf1 = float4(wf[4], wf[5], wf[6], wf[7]);
                float4 wf2 = float4(wf[8], wf[9], wf[10], wf[11]);
                float4 wf3 = float4(wf[12], wf[13], wf[14], wf[15]);
                for (uint ti = 0u; ti < t_n; ++ti) {
                    device const ushort4* xt = h4 + ulong(ti) * ulong(h_stride4) + ulong(gb << 2);
                    acc[ti] += dot(wf0, bf16x4_to_f32x4(xt[0]))
                             + dot(wf1, bf16x4_to_f32x4(xt[1]))
                             + dot(wf2, bf16x4_to_f32x4(xt[2]))
                             + dot(wf3, bf16x4_to_f32x4(xt[3]));
                }
            }
            for (uint ti = 0u; ti < t_n; ++ti) {
                float sc = simd_sum(acc[ti]) * p.tensor_scale;
                if (lane == 0u) {
                    topk16_insert_tg(
                        sm_best_s + ti * 128u + simd_id * 16u,
                        sm_best_i + ti * 128u + simd_id * 16u,
                        sc,
                        row
                    );
                }
            }
        }
    }

    emit_tile_top16(
        sm_best_s, sm_best_i, part_scores, part_ids, p,
        sm_scores, sm_ids, sm_f, sm_u,
        tid, part_id, t0, t_n, simd_id, lane
    );
}

// LM head stage 2 reduction over n_parts * 16 candidates -> top k_top descending (tie-break smaller ID).
// Grid: (t_count, 1, 1), Threadgroup: (256, 1, 1). Supports n_parts <= 256 cleanly within 64 B TG mem.
kernel void lm_head_topk_reduce(
    device const float* part_scores [[buffer(0)]],
    device const uint* part_ids [[buffer(1)]],
    device float* out_scores [[buffer(2)]],
    device uint* out_ids [[buffer(3)]],
    constant MslLmHeadParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_f[8];
    threadgroup uint sm_u[8];
    if (t_idx >= p.t_count) {
        return;
    }

    uint total = min(p.n_parts * 16u, 8192u);
    ulong in_base = ulong(t_idx) * ulong(p.n_parts) * ulong(16);

    float ls[32];
    uint li[32];
    for (uint s = 0u; s < 32u; ++s) {
        uint slot = tid + s * 256u;
        if (slot < total) {
            uint tok = part_ids[in_base + ulong(slot)];
            ls[s] = (tok != 0xFFFFFFFFu) ? part_scores[in_base + ulong(slot)] : NEG_INF_SENTINEL;
            li[s] = tok;
        } else {
            ls[s] = NEG_INF_SENTINEL;
            li[s] = 0xFFFFFFFFu;
        }
    }

    ulong out_base = ulong(t_idx) * ulong(p.k_top);
    for (uint m = 0u; m < p.k_top; ++m) {
        float loc_s = NEG_INF_SENTINEL;
        uint loc_id = 0xFFFFFFFFu;
        for (uint s = 0u; s < 32u; ++s) {
            if (li[s] != 0xFFFFFFFFu) {
                if (loc_id == 0xFFFFFFFFu || ls[s] > loc_s || (ls[s] == loc_s && li[s] < loc_id)) {
                    loc_s = ls[s];
                    loc_id = li[s];
                }
            }
        }
        float gmax = block256_max_f32(loc_s, tid, simd_id, lane, sm_f);
        uint cand_id = (loc_id != 0xFFFFFFFFu && loc_s == gmax) ? loc_id : 0xFFFFFFFFu;
        uint win_id = block256_min_u32(cand_id, tid, simd_id, lane, sm_u);
        if (win_id != 0xFFFFFFFFu) {
            for (uint s = 0u; s < 32u; ++s) {
                if (li[s] == win_id) {
                    li[s] = 0xFFFFFFFFu;
                    ls[s] = NEG_INF_SENTINEL;
                }
            }
        }
        if (tid == 0u) {
            float fin_s = gmax;
            if (win_id != 0xFFFFFFFFu && p.softcap > 0.0f) {
                fin_s = p.softcap * tanh_clamped_f32(fin_s / p.softcap);
            }
            out_scores[out_base + ulong(m)] = (win_id != 0xFFFFFFFFu) ? fin_s : NEG_INF_SENTINEL;
            out_ids[out_base + ulong(m)] = win_id;
        }
    }
}

// GPU lossless speculative rejection verification across <= 16 tree nodes (zero full-vocab CPU copy).
// Supports exact temp=0 greedy argmax (inv_temp <= 0) and exact temp>0 Leviathan rejection +
// normalized residual `max(0, p - q)` inverse-CDF sampling (sparse single-draft or full draft_logits).
// Grid: (n_nodes, 1, 1), Threadgroup: (256, 1, 1).
kernel void spec_verify_reject_sample(
    device const float* target_logits [[buffer(0)]],
    device const float* draft_logits [[buffer(1)]],
    device const uint* draft_toks [[buffer(2)]],
    device const float* draft_probs [[buffer(3)]],
    device const float* u_accept [[buffer(4)]],
    device const float* u_sample [[buffer(5)]],
    device uint* out_accepted [[buffer(6)]],
    device uint* out_tokens [[buffer(7)]],
    constant MslSpecVerifyParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_f[8];
    threadgroup uint sm_u[8];
    threadgroup float sm_scan[8];
    threadgroup float sm_tile_sum;
    threadgroup uint sm_acc;

    if (t_idx >= p.n_nodes || p.vocab == 0u) {
        return;
    }

    ulong base = ulong(t_idx) * ulong(p.vocab);
    uint d_tok = draft_toks[t_idx];

    if (p.inv_temp <= 0.0f) {
        float loc_s = NEG_INF_SENTINEL;
        uint loc_id = 0xFFFFFFFFu;
        for (uint v = tid; v < p.vocab; v += 256u) {
            float lv = target_logits[base + ulong(v)];
            if (loc_id == 0xFFFFFFFFu || lv > loc_s) {
                loc_s = lv;
                loc_id = v;
            }
        }
        float gmax = block256_max_f32(loc_s, tid, simd_id, lane, sm_f);
        uint cand = (loc_id != 0xFFFFFFFFu && loc_s == gmax) ? loc_id : 0xFFFFFFFFu;
        uint win_id = block256_min_u32(cand, tid, simd_id, lane, sm_u);
        if (tid == 0u) {
            uint tok = (win_id != 0xFFFFFFFFu) ? win_id : 0u;
            out_accepted[t_idx] = (tok == d_tok) ? 1u : 0u;
            out_tokens[t_idx] = tok;
        }
        return;
    }

    float loc_mp = NEG_INF_SENTINEL;
    float loc_mq = NEG_INF_SENTINEL;
    for (uint v = tid; v < p.vocab; v += 256u) {
        loc_mp = max(loc_mp, target_logits[base + ulong(v)] * p.inv_temp);
        if (p.has_full_draft != 0u) {
            loc_mq = max(loc_mq, draft_logits[base + ulong(v)] * p.inv_temp);
        }
    }
    float m_p = block256_max_f32(loc_mp, tid, simd_id, lane, sm_f);
    float m_q = (p.has_full_draft != 0u) ? block256_max_f32(loc_mq, tid, simd_id, lane, sm_f) : 0.0f;

    float loc_zp = 0.0f;
    float loc_zq = 0.0f;
    for (uint v = tid; v < p.vocab; v += 256u) {
        loc_zp += exp(target_logits[base + ulong(v)] * p.inv_temp - m_p);
        if (p.has_full_draft != 0u) {
            loc_zq += exp(draft_logits[base + ulong(v)] * p.inv_temp - m_q);
        }
    }
    float z_p = block256_sum(loc_zp, tid, simd_id, lane, sm_f);
    float inv_zp = (z_p > 0.0f && isfinite(z_p)) ? (1.0f / z_p) : 0.0f;
    float inv_zq = 0.0f;
    if (p.has_full_draft != 0u) {
        float z_q = block256_sum(loc_zq, tid, simd_id, lane, sm_f);
        inv_zq = (z_q > 0.0f && isfinite(z_q)) ? (1.0f / z_q) : 0.0f;
    }

    if (tid == 0u) {
        float p_d = (d_tok < p.vocab)
            ? exp(target_logits[base + ulong(d_tok)] * p.inv_temp - m_p) * inv_zp
            : 0.0f;
        float q_d = (p.has_full_draft != 0u)
            ? ((d_tok < p.vocab) ? exp(draft_logits[base + ulong(d_tok)] * p.inv_temp - m_q) * inv_zq : 0.0f)
            : draft_probs[t_idx];
        sm_acc = (d_tok < p.vocab && u_accept[t_idx] * q_d <= p_d) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sm_acc != 0u) {
        if (tid == 0u) {
            out_accepted[t_idx] = 1u;
            out_tokens[t_idx] = d_tok;
        }
        return;
    }

    float q_single = draft_probs[t_idx];
    float loc_res = 0.0f;
    for (uint v = tid; v < p.vocab; v += 256u) {
        float pv = exp(target_logits[base + ulong(v)] * p.inv_temp - m_p) * inv_zp;
        float qv = (p.has_full_draft != 0u)
            ? (exp(draft_logits[base + ulong(v)] * p.inv_temp - m_q) * inv_zq)
            : ((v == d_tok) ? q_single : 0.0f);
        loc_res += max(0.0f, pv - qv);
    }
    float z_res = block256_sum(loc_res, tid, simd_id, lane, sm_f);
    bool use_p_fallback = !(z_res > 1e-20f && isfinite(z_res));
    float inv_res = use_p_fallback ? 1.0f : (1.0f / z_res);

    float target_u = clamp(u_sample[t_idx], 0.0f, 0.99999994f);
    float running_cdf = 0.0f;
    uint last_nz = 0u;

    for (uint v0 = 0u; v0 < p.vocab; v0 += 256u) {
        uint v = v0 + tid;
        float rv = 0.0f;
        if (v < p.vocab) {
            float pv = exp(target_logits[base + ulong(v)] * p.inv_temp - m_p) * inv_zp;
            if (use_p_fallback) {
                rv = pv;
            } else {
                float qv = (p.has_full_draft != 0u)
                    ? (exp(draft_logits[base + ulong(v)] * p.inv_temp - m_q) * inv_zq)
                    : ((v == d_tok) ? q_single : 0.0f);
                rv = max(0.0f, pv - qv) * inv_res;
            }
        }
        uint nz_cand = (v < p.vocab && rv > 0.0f) ? (v + 1u) : 0u;
        uint nz_max = block256_max_u32(nz_cand, tid, simd_id, lane, sm_u);
        if (nz_max > 0u) {
            last_nz = nz_max - 1u;
        }

        float p_simd = simd_prefix_inclusive_sum(rv);
        if (lane == 31u) {
            sm_f[simd_id] = p_simd;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float sg_tot = (lane < 8u) ? sm_f[lane] : 0.0f;
            float sg_inc = simd_prefix_inclusive_sum(sg_tot);
            if (lane < 8u) {
                sm_scan[lane] = sg_inc - sg_tot;
                if (lane == 7u) {
                    sm_tile_sum = sg_inc;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tile_sum = sm_tile_sum;
        float prefix_val = p_simd + sm_scan[simd_id];
        if (running_cdf + tile_sum >= target_u) {
            uint hit_cand = (v < p.vocab && rv > 0.0f && (running_cdf + prefix_val) >= target_u)
                ? v
                : 0xFFFFFFFFu;
            uint win = block256_min_u32(hit_cand, tid, simd_id, lane, sm_u);
            if (win != 0xFFFFFFFFu) {
                if (tid == 0u) {
                    out_accepted[t_idx] = 0u;
                    out_tokens[t_idx] = win;
                }
                return;
            }
        }
        running_cdf += tile_sum;
    }

    if (tid == 0u) {
        out_accepted[t_idx] = 0u;
        out_tokens[t_idx] = last_nz;
    }
}
"#,
    );
    s
}

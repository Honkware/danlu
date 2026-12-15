use super::MSL_COMMON_HEADER;

pub fn build_msl_qwen4_module() -> String {
    let mut s = String::with_capacity(48 * 1024);
    s.push_str(MSL_COMMON_HEADER);
    s.push_str(
        r#"
struct MslQwen4EmbedParams {
    uint t_count;
    uint h_dim;
    uint s_streams;
    uint vocab_size;
};

struct MslQwen4GrNormParams {
    uint t_count;
    uint h_dim;
    uint s_streams;
    uint w_stride;
    float eps;
    float add_one;
};

struct MslQwen4GrDownParams {
    uint t_count;
    uint sh_dim;
    uint lowrank;
    uint s_streams;
    uint with_inject;
    uint _pad0;
};

struct MslQwen4GrUpParams {
    uint t_count;
    uint h_dim;
    uint lowrank;
    uint s_streams;
};

struct MslQwen4GrInjectParams {
    uint t_count;
    uint h_dim;
    uint s_streams;
    uint top_k;
};

struct MslQwen4PleDequantParams {
    uint total_elems;
    float weight_scale;
};

struct MslQwen4PleGateParams {
    uint t_count;
    uint h_dim;
    uint s_streams;
    float eps;
};

struct MslQwen4PleConvParams {
    uint t_count;
    uint sh_dim;
    uint write_state;
    uint _pad0;
};

struct MslQwen4GdnConvParams {
    uint t_count;
    uint d_tot;
    uint write_in_place;
    uint _pad0;
};

struct MslQwen4GdnFrontendParams {
    uint t_count;
    uint qk_heads;
    uint v_heads;
    uint head_dim;
    uint write_in_place;
    uint _pad0;
};

struct MslQwen4GdnRecParams {
    uint t_count;
    uint qk_heads;
    uint v_heads;
    uint head_dim;
    uint write_in_place;
    uint tiled_heads;
};

struct MslQwen4GdnOutNormParams {
    uint t_count;
    uint v_heads;
    uint head_dim;
    float eps;
};

struct MslQwen4QsaPrepParams {
    uint t_count;
    uint start_pos;
    uint n_q;
    uint n_kv;
    uint n_idx;
    uint head_dim;
    uint idx_head_dim;
    uint rotary_dim;
    uint kv_is_int8;
    float eps;
};

struct MslQwen4QsaIdxParams {
    uint t_count;
    uint start_pos;
    uint n_idx;
    uint idx_head_dim;
    uint rotary_dim;
    uint max_blocks;
    uint budget_blocks;
    float eps;
};

struct MslQwen4QsaTopkParams {
    uint t_count;
    uint start_pos;
    uint max_blocks;
    uint budget_blocks;
};

struct MslQwen4QsaAttnParams {
    uint t_count;
    uint start_pos;
    uint n_q;
    uint n_kv;
    uint head_dim;
    uint num_splits;
    uint kv_is_int8;
    uint budget_blocks;
    float attn_scale;
    uint _pad0;
};

struct MslQwen4QsaMergeParams {
    uint t_count;
    uint n_q;
    uint head_dim;
    uint num_splits;
};

struct MslQwen4TreeGdnParams {
    int parent_idx[16];
    uint commit_nodes[16];
    uint t_count;
    uint d_tot;
    uint qk_heads;
    uint v_heads;
    uint head_dim;
    uint commit_len;
    uint tiled_heads;
    uint ring_cap;
    uint ring_head;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct MslQwen4TreePleConvParams {
    int parent_idx[16];
    uint commit_nodes[16];
    uint t_count;
    uint sh_dim;
    uint commit_len;
    uint _pad0;
};

struct MslQwen4TreeQsaPrepParams {
    uint tree_depth[16];
    uint t_count;
    uint start_pos;
    uint n_q;
    uint n_kv;
    uint n_idx;
    uint head_dim;
    uint idx_head_dim;
    uint rotary_dim;
    uint kv_is_int8;
    float eps;
    uint _pad0;
    uint _pad1;
};

struct MslQwen4TreeQsaAttnParams {
    uint tree_mask[16];
    uint t_count;
    uint start_pos;
    uint n_q;
    uint n_kv;
    uint head_dim;
    uint num_splits;
    uint kv_is_int8;
    uint budget_blocks;
    float attn_scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct MslQwen4TreeQsaCompactParams {
    uint commit_nodes[16];
    uint start_pos;
    uint commit_len;
    uint n_kv;
    uint head_dim;
    uint idx_head_dim;
    uint kv_is_int8;
    uint _pad0;
    uint _pad1;
};

struct MslQwen4MtpPrepParams {
    uint t_count;
    uint h_dim;
    uint s_streams;
    float eps;
    float add_one;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct MslQwen4TapScatterParams {
    uint t_count;
    uint h_dim;
    uint n_taps;
    uint tap_idx;
};

inline ushort4 f32x4_to_bf16x4(float4 v) {
    return ushort4(
        f32_to_bf16(v.x),
        f32_to_bf16(v.y),
        f32_to_bf16(v.z),
        f32_to_bf16(v.w)
    );
}

// Replicates token embedding across s_streams residual streams: R[t, s, d] = embed[tok_t, d].
// Grid: (ceil(h_dim / 256), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_embed_gather_4stream(
    device const uint* tok_ids [[buffer(0)]],
    device const ushort* embed [[buffer(1)]],
    device ushort* out_r [[buffer(2)]],
    constant MslQwen4EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t_idx = gid.y;
    if (d >= p.h_dim || t_idx >= p.t_count) {
        return;
    }
    uint tok = min(tok_ids[t_idx], p.vocab_size - 1u);
    ushort val = embed[ulong(tok) * ulong(p.h_dim) + ulong(d)];
    ulong base_t = ulong(t_idx) * ulong(p.s_streams) * ulong(p.h_dim);
    for (uint s = 0u; s < p.s_streams; ++s) {
        out_r[base_t + ulong(s) * ulong(p.h_dim) + ulong(d)] = val;
    }
}

// Grouped RMSNorm over R[t, s, 0..h_dim] -> xn[t, s, 0..h_dim].
// Grid: (t_count * s_streams, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gr_norm_grouped(
    device const ushort* r [[buffer(0)]],
    device const float* hc_norm [[buffer(1)]],
    device ushort* out_xn [[buffer(2)]],
    constant MslQwen4GrNormParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint ts_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    if (ts_idx >= p.t_count * p.s_streams) {
        return;
    }
    uint s_idx = ts_idx % p.s_streams;
    ulong r_base = ulong(ts_idx) * ulong(p.h_dim);
    ulong w_base = ulong(s_idx) * ulong(p.w_stride);

    float sq = 0.0f;
    if ((p.h_dim & 3u) == 0u) {
        uint n4 = p.h_dim >> 2;
        device const ushort4* r4 = reinterpret_cast<device const ushort4*>(r + r_base);
        device const float4* w4 = reinterpret_cast<device const float4*>(hc_norm + w_base);
        device ushort4* out4 = reinterpret_cast<device ushort4*>(out_xn + r_base);
        for (uint d4 = tid; d4 < n4; d4 += 256u) {
            float4 v = bf16x4_to_f32x4(r4[d4]);
            sq += dot(v, v);
        }
        float total_sq = block256_sum(sq, tid, simd_id, lane, sm);
        float inv = rsqrt(total_sq / float(p.h_dim) + p.eps);
        float4 v_inv = float4(inv);
        float4 v_one = float4(p.add_one);
        for (uint d4 = tid; d4 < n4; d4 += 256u) {
            float4 v = bf16x4_to_f32x4(r4[d4]);
            float4 w = w4[d4] + v_one;
            out4[d4] = f32x4_to_bf16x4(v * v_inv * w);
        }
        return;
    }
    for (uint d = tid; d < p.h_dim; d += 256u) {
        float v = bf16_to_f32(r[r_base + ulong(d)]);
        sq += v * v;
    }
    float total_sq = block256_sum(sq, tid, simd_id, lane, sm);
    float inv = rsqrt(total_sq / float(p.h_dim) + p.eps);

    for (uint d = tid; d < p.h_dim; d += 256u) {
        float v = bf16_to_f32(r[r_base + ulong(d)]);
        float w = hc_norm[w_base + ulong(d)] + p.add_one;
        out_xn[r_base + ulong(d)] = f32_to_bf16(v * inv * w);
    }
}

// Vectorized HyperConn down-projection + SiLU + inject gate (8 rows/TG, BF16).
// Grid: (ceil(tot_rows / 8), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gr_down_silu_inject_bf16_vec(
    device const ushort* xn [[buffer(0)]],
    device const ushort* down_w [[buffer(1)]],
    device const ushort* inj_w [[buffer(2)]],
    device ushort* out_r [[buffer(3)]],
    device float* out_inj [[buffer(4)]],
    constant MslQwen4GrDownParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 8u + simd_id;
    uint t_idx = tg_id.y;
    uint tot_rows = p.lowrank + ((p.with_inject != 0u) ? p.s_streams : 0u);
    if (t_idx >= p.t_count || row >= tot_rows) {
        return;
    }
    bool is_inj = row >= p.lowrank;
    uint sub_row = is_inj ? (row - p.lowrank) : row;
    ulong x_base = ulong(t_idx) * ulong(p.sh_dim);
    ulong w_base = ulong(sub_row) * ulong(p.sh_dim);
    float acc = dot_bf16_row_vec(
        xn + x_base,
        is_inj ? (inj_w + w_base) : (down_w + w_base),
        p.sh_dim,
        lane
    );
    float total = simd_sum(acc);
    if (lane == 0u) {
        float scaled = total / float(p.s_streams);
        if (is_inj) {
            out_inj[ulong(t_idx) * ulong(p.s_streams) + ulong(sub_row)] =
                2.0f * sigmoid_clamped_f32(scaled);
        } else {
            out_r[ulong(t_idx) * ulong(p.lowrank) + ulong(row)] =
                f32_to_bf16(silu_f32(scaled));
        }
    }
}

// Vectorized HyperConn down-projection + SiLU (FP8) + BF16 inject gate (8 rows/TG).
// Grid: (ceil(tot_rows / 8), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gr_down_silu_inject_fp8_vec(
    device const ushort* xn [[buffer(0)]],
    device const uchar* down_w [[buffer(1)]],
    device const float* down_scales [[buffer(2)]],
    device const ushort* inj_w [[buffer(3)]],
    device ushort* out_r [[buffer(4)]],
    device float* out_inj [[buffer(5)]],
    constant MslQwen4GrDownParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 8u + simd_id;
    uint t_idx = tg_id.y;
    uint tot_rows = p.lowrank + ((p.with_inject != 0u) ? p.s_streams : 0u);
    if (t_idx >= p.t_count || row >= tot_rows) {
        return;
    }
    bool is_inj = row >= p.lowrank;
    uint sub_row = is_inj ? (row - p.lowrank) : row;
    ulong x_base = ulong(t_idx) * ulong(p.sh_dim);
    ulong w_base = ulong(sub_row) * ulong(p.sh_dim);
    float acc = is_inj
        ? dot_bf16_row_vec(xn + x_base, inj_w + w_base, p.sh_dim, lane)
        : dot_fp8_row_vec(xn + x_base, down_w + w_base, p.sh_dim, lane);
    float total = simd_sum(acc);
    if (lane == 0u) {
        if (is_inj) {
            float scaled = total / float(p.s_streams);
            out_inj[ulong(t_idx) * ulong(p.s_streams) + ulong(sub_row)] =
                2.0f * sigmoid_clamped_f32(scaled);
        } else {
            float scaled = (total * down_scales[row]) / float(p.s_streams);
            out_r[ulong(t_idx) * ulong(p.lowrank) + ulong(row)] =
                f32_to_bf16(silu_f32(scaled));
        }
    }
}

// HyperConn down-projection + SiLU + optional stream-inject sigmoid gate (BF16).
// Grid: (lowrank + (with_inject != 0 ? s_streams : 0), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gr_down_silu_inject_bf16(
    device const ushort* xn [[buffer(0)]],
    device const ushort* down_w [[buffer(1)]],
    device const ushort* inj_w [[buffer(2)]],
    device ushort* out_r [[buffer(3)]],
    device float* out_inj [[buffer(4)]],
    constant MslQwen4GrDownParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    uint row = tg_id.x;
    uint t_idx = tg_id.y;
    uint tot_rows = p.lowrank + ((p.with_inject != 0u) ? p.s_streams : 0u);
    if (t_idx >= p.t_count || row >= tot_rows) {
        return;
    }

    bool is_inj = row >= p.lowrank;
    uint sub_row = is_inj ? (row - p.lowrank) : row;
    ulong x_base = ulong(t_idx) * ulong(p.sh_dim);
    ulong w_base = ulong(sub_row) * ulong(p.sh_dim);

    float acc = 0.0f;
    for (uint d = tid; d < p.sh_dim; d += 256u) {
        float xv = bf16_to_f32(xn[x_base + ulong(d)]);
        float wv = is_inj
            ? bf16_to_f32(inj_w[w_base + ulong(d)])
            : bf16_to_f32(down_w[w_base + ulong(d)]);
        acc += xv * wv;
    }
    float total = block256_sum(acc, tid, simd_id, lane, sm);
    if (tid == 0u) {
        float scaled = total / float(p.s_streams);
        if (is_inj) {
            out_inj[ulong(t_idx) * ulong(p.s_streams) + ulong(sub_row)] =
                2.0f * sigmoid_clamped_f32(scaled);
        } else {
            out_r[ulong(t_idx) * ulong(p.lowrank) + ulong(row)] =
                f32_to_bf16(silu_f32(scaled));
        }
    }
}

// HyperConn down-projection + SiLU (FP8 down_w) + optional BF16 stream-inject sigmoid gate.
// Grid: (lowrank + (with_inject != 0 ? s_streams : 0), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gr_down_silu_inject_fp8(
    device const ushort* xn [[buffer(0)]],
    device const uchar* down_w [[buffer(1)]],
    device const float* down_scales [[buffer(2)]],
    device const ushort* inj_w [[buffer(3)]],
    device ushort* out_r [[buffer(4)]],
    device float* out_inj [[buffer(5)]],
    constant MslQwen4GrDownParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    uint row = tg_id.x;
    uint t_idx = tg_id.y;
    uint tot_rows = p.lowrank + ((p.with_inject != 0u) ? p.s_streams : 0u);
    if (t_idx >= p.t_count || row >= tot_rows) {
        return;
    }

    bool is_inj = row >= p.lowrank;
    uint sub_row = is_inj ? (row - p.lowrank) : row;
    ulong x_base = ulong(t_idx) * ulong(p.sh_dim);
    ulong w_base = ulong(sub_row) * ulong(p.sh_dim);

    float acc = 0.0f;
    for (uint d = tid; d < p.sh_dim; d += 256u) {
        float xv = bf16_to_f32(xn[x_base + ulong(d)]);
        float wv = is_inj
            ? bf16_to_f32(inj_w[w_base + ulong(d)])
            : e4m3_to_f32(down_w[w_base + ulong(d)]);
        acc += xv * wv;
    }
    float total = block256_sum(acc, tid, simd_id, lane, sm);
    if (tid == 0u) {
        if (is_inj) {
            float scaled = total / float(p.s_streams);
            out_inj[ulong(t_idx) * ulong(p.s_streams) + ulong(sub_row)] =
                2.0f * sigmoid_clamped_f32(scaled);
        } else {
            float scaled = (total * down_scales[row]) / float(p.s_streams);
            out_r[ulong(t_idx) * ulong(p.lowrank) + ulong(row)] =
                f32_to_bf16(silu_f32(scaled));
        }
    }
}

// HyperConn up-projection + 4-stream gated collapse (BF16).
// up_perm layout: [h_dim * s_streams, lowrank] indexed as (d * s_streams + s) * lowrank + lr.
// Grid: (ceil(h_dim / 8), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gr_up_mix_reduce_bf16(
    device const ushort* xn [[buffer(0)]],
    device const ushort* r_lat [[buffer(1)]],
    device const ushort* up_perm [[buffer(2)]],
    device ushort* out_x [[buffer(3)]],
    constant MslQwen4GrUpParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_r[256];
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count) {
        return;
    }
    uint lr_cap = min(p.lowrank, 256u);
    ulong r_base = ulong(t_idx) * ulong(p.lowrank);
    for (uint lr = tid; lr < lr_cap; lr += 256u) {
        s_r[lr] = bf16_to_f32(r_lat[r_base + ulong(lr)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tg_id.x * 8u + simd_id;
    if (d < p.h_dim) {
        float sum = 0.0f;
        ulong t_x_base = ulong(t_idx) * ulong(p.s_streams) * ulong(p.h_dim);
        for (uint s = 0u; s < p.s_streams; ++s) {
            ulong row_idx = ulong(d) * ulong(p.s_streams) + ulong(s);
            ulong w_base = row_idx * ulong(p.lowrank);
            float dot = 0.0f;
            for (uint lr = lane; lr < lr_cap; lr += 32u) {
                dot += s_r[lr] * bf16_to_f32(up_perm[w_base + ulong(lr)]);
            }
            float wdot = simd_sum(dot);
            float gate = sigmoid_clamped_f32(wdot);
            float xv = bf16_to_f32(xn[t_x_base + ulong(s) * ulong(p.h_dim) + ulong(d)]);
            sum += gate * xv;
        }
        if (lane == 0u) {
            out_x[ulong(t_idx) * ulong(p.h_dim) + ulong(d)] =
                f32_to_bf16(sum / float(p.s_streams));
        }
    }
}

// HyperConn up-projection + 4-stream gated collapse (FP8 up_perm).
// Grid: (ceil(h_dim / 8), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gr_up_mix_reduce_fp8(
    device const ushort* xn [[buffer(0)]],
    device const ushort* r_lat [[buffer(1)]],
    device const uchar* up_perm [[buffer(2)]],
    device const float* up_scales [[buffer(3)]],
    device ushort* out_x [[buffer(4)]],
    constant MslQwen4GrUpParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_r[256];
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count) {
        return;
    }
    uint lr_cap = min(p.lowrank, 256u);
    ulong r_base = ulong(t_idx) * ulong(p.lowrank);
    for (uint lr = tid; lr < lr_cap; lr += 256u) {
        s_r[lr] = bf16_to_f32(r_lat[r_base + ulong(lr)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tg_id.x * 8u + simd_id;
    if (d < p.h_dim) {
        float sum = 0.0f;
        ulong t_x_base = ulong(t_idx) * ulong(p.s_streams) * ulong(p.h_dim);
        for (uint s = 0u; s < p.s_streams; ++s) {
            ulong row_idx = ulong(d) * ulong(p.s_streams) + ulong(s);
            ulong w_base = row_idx * ulong(p.lowrank);
            float dot = 0.0f;
            for (uint lr = lane; lr < lr_cap; lr += 32u) {
                dot += s_r[lr] * e4m3_to_f32(up_perm[w_base + ulong(lr)]);
            }
            float wdot = simd_sum(dot) * up_scales[row_idx];
            float gate = sigmoid_clamped_f32(wdot);
            float xv = bf16_to_f32(xn[t_x_base + ulong(s) * ulong(p.h_dim) + ulong(d)]);
            sum += gate * xv;
        }
        if (lane == 0u) {
            out_x[ulong(t_idx) * ulong(p.h_dim) + ulong(d)] =
                f32_to_bf16(sum / float(p.s_streams));
        }
    }
}

// Injects branch_y[t, d] into R[t, s, d] weighted by gr_inj[t, s].
// Grid: (ceil(h_dim / 256), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gr_residual_inject(
    device ushort* r [[buffer(0)]],
    device const ushort* branch_y [[buffer(1)]],
    device const float* gr_inj [[buffer(2)]],
    constant MslQwen4GrInjectParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t_idx = gid.y;
    if (d >= p.h_dim || t_idx >= p.t_count) {
        return;
    }
    float yv = bf16_to_f32(branch_y[ulong(t_idx) * ulong(p.h_dim) + ulong(d)]);
    ulong r_t_base = ulong(t_idx) * ulong(p.s_streams) * ulong(p.h_dim);
    ulong g_base = ulong(t_idx) * ulong(p.s_streams);
    for (uint s = 0u; s < p.s_streams; ++s) {
        ulong r_idx = r_t_base + ulong(s) * ulong(p.h_dim) + ulong(d);
        float r_old = bf16_to_f32(r[r_idx]);
        r[r_idx] = f32_to_bf16(r_old + gr_inj[g_base + ulong(s)] * yv);
    }
}

// Reduces routed MoE y_accum[t, 0..top_k, d] + shared_scale[t] * shared_y[t, d] and injects into R.
// Grid: (ceil(h_dim / 256), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_moe_shared_gr_finalize(
    device ushort* r [[buffer(0)]],
    device const float* y_accum [[buffer(1)]],
    device const ushort* shared_y [[buffer(2)]],
    device const float* shared_scale [[buffer(3)]],
    device const float* gr_inj [[buffer(4)]],
    constant MslQwen4GrInjectParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t_idx = gid.y;
    if (d >= p.h_dim || t_idx >= p.t_count) {
        return;
    }
    float acc = 0.0f;
    ulong base_slot = ulong(t_idx) * ulong(p.top_k);
    for (uint k = 0u; k < p.top_k; ++k) {
        acc += y_accum[(base_slot + ulong(k)) * ulong(p.h_dim) + ulong(d)];
    }
    ulong t_off = ulong(t_idx) * ulong(p.h_dim) + ulong(d);
    acc += shared_scale[t_idx] * bf16_to_f32(shared_y[t_off]);

    ulong r_t_base = ulong(t_idx) * ulong(p.s_streams) * ulong(p.h_dim);
    ulong g_base = ulong(t_idx) * ulong(p.s_streams);
    for (uint s = 0u; s < p.s_streams; ++s) {
        ulong r_idx = r_t_base + ulong(s) * ulong(p.h_dim) + ulong(d);
        float r_old = bf16_to_f32(r[r_idx]);
        r[r_idx] = f32_to_bf16(r_old + gr_inj[g_base + ulong(s)] * acc);
    }
}

// Dequantizes gathered PLE FP8 bytes to BF16 using global weight_scale.
// Grid: (ceil(total_elems / 256), 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_ple_dequant_fp8(
    device const uchar* in_fp8 [[buffer(0)]],
    device ushort* out_bf16 [[buffer(1)]],
    constant MslQwen4PleDequantParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.total_elems) {
        return;
    }
    out_bf16[gid] = f32_to_bf16(e4m3_to_f32(in_fp8[gid]) * p.weight_scale);
}

// Per-stream PLE gated value u[t, s, d] and normalized conv input c[t, s, d].
// Grid: (t_count * s_streams, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_ple_gate_gv_conv_norm(
    device const ushort* r [[buffer(0)]],
    device const ushort* k_proj [[buffer(1)]],
    device const ushort* v_proj [[buffer(2)]],
    device const float* norm_k_p1 [[buffer(3)]],
    device const float* norm_q_p1 [[buffer(4)]],
    device const float* norm_c_p1 [[buffer(5)]],
    device ushort* out_u [[buffer(6)]],
    device ushort* out_c [[buffer(7)]],
    constant MslQwen4PleGateParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint ts_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    if (ts_idx >= p.t_count * p.s_streams) {
        return;
    }
    uint t_idx = ts_idx / p.s_streams;
    uint s_idx = ts_idx - t_idx * p.s_streams;
    ulong ts_base = ulong(ts_idx) * ulong(p.h_dim);
    ulong s_base = ulong(s_idx) * ulong(p.h_dim);
    ulong v_base = ulong(t_idx) * ulong(p.h_dim);

    float ksq = 0.0f;
    float qsq = 0.0f;
    float kq = 0.0f;
    for (uint d = tid; d < p.h_dim; d += 256u) {
        float kv = bf16_to_f32(k_proj[ts_base + ulong(d)]);
        float qv = bf16_to_f32(r[ts_base + ulong(d)]);
        ksq += kv * kv;
        qsq += qv * qv;
        kq += kv * norm_k_p1[s_base + ulong(d)] * qv * norm_q_p1[s_base + ulong(d)];
    }
    float tot_ksq = block256_sum(ksq, tid, simd_id, lane, sm);
    float tot_qsq = block256_sum(qsq, tid, simd_id, lane, sm);
    float tot_kq = block256_sum(kq, tid, simd_id, lane, sm);

    float inv_k = rsqrt(tot_ksq / float(p.h_dim) + p.eps);
    float inv_q = rsqrt(tot_qsq / float(p.h_dim) + p.eps);
    float dot = tot_kq * inv_k * inv_q * rsqrt(float(p.h_dim));
    float g_abs = sqrt(max(fabs(dot), 1e-6f));
    float g_s = (dot >= 0.0f) ? g_abs : -g_abs;
    float sig = sigmoid_clamped_f32(g_s);

    float usq = 0.0f;
    for (uint d = tid; d < p.h_dim; d += 256u) {
        float u_v = sig * bf16_to_f32(v_proj[v_base + ulong(d)]);
        usq += u_v * u_v;
        out_u[ts_base + ulong(d)] = f32_to_bf16(u_v);
    }
    float tot_usq = block256_sum(usq, tid, simd_id, lane, sm);
    float inv_u = rsqrt(tot_usq / float(p.h_dim) + p.eps);

    for (uint d = tid; d < p.h_dim; d += 256u) {
        float u_v = sig * bf16_to_f32(v_proj[v_base + ulong(d)]);
        float c_v = u_v * inv_u * norm_c_p1[s_base + ulong(d)];
        out_c[ts_base + ulong(d)] = f32_to_bf16(c_v);
    }
}

// PLE dilated causal depthwise conv (dilation 3, kernel 4 over 9-frame ring) + residual inject into R.
// Grid: (ceil(sh_dim / 256), 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_ple_dilated_conv_inject(
    device ushort* r [[buffer(0)]],
    device const ushort* u_in [[buffer(1)]],
    device const ushort* c_in [[buffer(2)]],
    device const float* conv_w [[buffer(3)]],
    device ushort* conv_state [[buffer(4)]],
    constant MslQwen4PleConvParams& p [[buffer(5)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.sh_dim) {
        return;
    }
    ulong w_off = ulong(d) * 4ul;
    float w0 = conv_w[w_off];
    float w1 = conv_w[w_off + 1ul];
    float w2 = conv_w[w_off + 2ul];
    float w3 = conv_w[w_off + 3ul];

    float h[9];
    for (uint f = 0u; f < 9u; ++f) {
        h[f] = bf16_to_f32(conv_state[ulong(f) * ulong(p.sh_dim) + ulong(d)]);
    }

    for (uint t = 0u; t < p.t_count; ++t) {
        ulong idx = ulong(t) * ulong(p.sh_dim) + ulong(d);
        float c_cur = bf16_to_f32(c_in[idx]);
        float conv = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * c_cur;
        float r_new = bf16_to_f32(r[idx]) + bf16_to_f32(u_in[idx]) + silu_f32(conv);
        r[idx] = f32_to_bf16(r_new);
        for (uint f = 0u; f < 8u; ++f) {
            h[f] = h[f + 1u];
        }
        h[8] = c_cur;
    }

    if (p.write_state != 0u) {
        for (uint f = 0u; f < 9u; ++f) {
            conv_state[ulong(f) * ulong(p.sh_dim) + ulong(d)] = f32_to_bf16(h[f]);
        }
    }
}

// GDN depthwise causal conv1d (kernel 4) + SiLU in-place over qkv[t, d].
// Grid: (ceil(d_tot / 256), 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gdn_conv4_silu(
    device ushort* qkv [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device ushort* conv_state [[buffer(2)]],
    constant MslQwen4GdnConvParams& p [[buffer(3)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.d_tot) {
        return;
    }
    ulong w_off = ulong(d) * 4ul;
    float w0 = conv_w[w_off];
    float w1 = conv_w[w_off + 1ul];
    float w2 = conv_w[w_off + 2ul];
    float w3 = conv_w[w_off + 3ul];

    float h0 = bf16_to_f32(conv_state[d]);
    float h1 = bf16_to_f32(conv_state[ulong(p.d_tot) + ulong(d)]);
    float h2 = bf16_to_f32(conv_state[2ul * ulong(p.d_tot) + ulong(d)]);

    for (uint t = 0u; t < p.t_count; ++t) {
        ulong td = ulong(t) * ulong(p.d_tot) + ulong(d);
        float cur = bf16_to_f32(qkv[td]);
        float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
        qkv[td] = f32_to_bf16(silu_f32(conv));
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }

    if (p.write_in_place != 0u) {
        conv_state[d] = f32_to_bf16(h0);
        conv_state[ulong(p.d_tot) + ulong(d)] = f32_to_bf16(h1);
        conv_state[2ul * ulong(p.d_tot) + ulong(d)] = f32_to_bf16(h2);
    }
}

// GDN fused gating + FP32 delta-rule recurrence with coalesced [v_heads, dv, dk] state layout.
// Zero threadgroup memory: 1 simdgroup of 32 lanes per (vh, dv) holds S[vh, dv, 0..head_dim] in registers.
// Grid: (v_heads, head_dim, 1), Threadgroup: (32, 1, 1).
kernel void qwen4_gdn_recurrent_fp32(
    device const ushort* qkv [[buffer(0)]],
    device const ushort* a_in [[buffer(1)]],
    device const ushort* b_in [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device float* state [[buffer(5)]],
    device ushort* out_y [[buffer(6)]],
    constant MslQwen4GdnRecParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint vh = tg_id.x;
    uint dv = tg_id.y;
    if (vh >= p.v_heads || dv >= p.head_dim) {
        return;
    }

    uint ratio = max(p.v_heads / max(p.qk_heads, 1u), 1u);
    uint qkh = (p.tiled_heads != 0u) ? (vh % max(p.qk_heads, 1u)) : (vh / ratio);
    uint d_tot = (2u * p.qk_heads + p.v_heads) * p.head_dim;
    uint q_off = qkh * p.head_dim;
    uint k_off = p.qk_heads * p.head_dim + qkh * p.head_dim;
    uint v_off = 2u * p.qk_heads * p.head_dim + vh * p.head_dim + dv;

    ulong st_row = (ulong(vh) * ulong(p.head_dim) + ulong(dv)) * ulong(p.head_dim);
    float s_reg[4];
    for (uint c = 0u; c < 4u; ++c) {
        uint dk = lane + c * 32u;
        s_reg[c] = (dk < p.head_dim) ? state[st_row + ulong(dk)] : 0.0f;
    }

    float q_scale = rsqrt(float(p.head_dim));
    float dt_b = dt_bias[vh];
    float neg_exp_a = -exp(clamp(a_log[vh], -40.0f, 40.0f));

    for (uint t = 0u; t < p.t_count; ++t) {
        float a_v = bf16_to_f32(a_in[ulong(t) * ulong(p.v_heads) + ulong(vh)]) + dt_b;
        float sp = (a_v > 20.0f) ? a_v : log(1.0f + exp(max(a_v, -80.0f)));
        float decay = exp(max(neg_exp_a * sp, -80.0f));
        float b_v = bf16_to_f32(b_in[ulong(t) * ulong(p.v_heads) + ulong(vh)]);
        float beta = sigmoid_clamped_f32(b_v);

        ulong t_base = ulong(t) * ulong(d_tot);
        float q_loc[4];
        float k_loc[4];
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            uint dk = lane + c * 32u;
            if (dk < p.head_dim) {
                float qv = bf16_to_f32(qkv[t_base + ulong(q_off + dk)]);
                float kv = bf16_to_f32(qkv[t_base + ulong(k_off + dk)]);
                q_loc[c] = qv;
                k_loc[c] = kv;
                q_sq += qv * qv;
                k_sq += kv * kv;
            } else {
                q_loc[c] = 0.0f;
                k_loc[c] = 0.0f;
            }
        }
        float tot_qsq = simd_sum(q_sq);
        float tot_ksq = simd_sum(k_sq);
        float inv_q = rsqrt(tot_qsq + 1e-6f) * q_scale;
        float inv_k = rsqrt(tot_ksq + 1e-6f);

        float sk_loc = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            q_loc[c] *= inv_q;
            k_loc[c] *= inv_k;
            s_reg[c] *= decay;
            sk_loc += s_reg[c] * k_loc[c];
        }
        float sk = simd_sum(sk_loc);
        float v_val = bf16_to_f32(qkv[t_base + ulong(v_off)]);
        float delta = (v_val - sk) * beta;

        float o_loc = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            s_reg[c] += k_loc[c] * delta;
            o_loc += s_reg[c] * q_loc[c];
        }
        float o = simd_sum(o_loc);
        if (lane == 0u) {
            out_y[(ulong(t) * ulong(p.v_heads) + ulong(vh)) * ulong(p.head_dim) + ulong(dv)] =
                f32_to_bf16(o);
        }
    }

    if (p.write_in_place != 0u) {
        for (uint c = 0u; c < 4u; ++c) {
            uint dk = lane + c * 32u;
            if (dk < p.head_dim) {
                state[st_row + ulong(dk)] = s_reg[c];
            }
        }
    }
}

// Fused GDN front-end: depthwise conv4 + state shift + SiLU + per-head L2 norm on Q (scaled) & K +
// gating decay `exp(-exp(A_log) * softplus(a + dt_bias))` and `beta = sigmoid(b)`.
// Grid: (2 * qk_heads + v_heads, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gdn_fused_frontend_bf16(
    device ushort* qkv [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device ushort* conv_state [[buffer(2)]],
    device const ushort* a_in [[buffer(3)]],
    device const ushort* b_in [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device const float* a_log [[buffer(6)]],
    device float* out_decay [[buffer(7)]],
    device float* out_beta [[buffer(8)]],
    constant MslQwen4GdnFrontendParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint h [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    uint two_qk = 2u * p.qk_heads;
    uint tot_h = two_qk + p.v_heads;
    if (h >= tot_h || p.head_dim > 256u) {
        return;
    }

    bool is_q = h < p.qk_heads;
    bool is_qk = h < two_qk;
    uint vh = is_qk ? 0u : (h - two_qk);
    uint d_tot = tot_h * p.head_dim;
    uint d = h * p.head_dim + tid;
    bool act = tid < p.head_dim;

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
    if (act) {
        ulong w_off = ulong(d) * 4ul;
        w0 = conv_w[w_off];
        w1 = conv_w[w_off + 1ul];
        w2 = conv_w[w_off + 2ul];
        w3 = conv_w[w_off + 3ul];
        h0 = bf16_to_f32(conv_state[d]);
        h1 = bf16_to_f32(conv_state[ulong(d_tot) + ulong(d)]);
        h2 = bf16_to_f32(conv_state[2ul * ulong(d_tot) + ulong(d)]);
    }

    float q_mult = is_q ? rsqrt(float(p.head_dim)) : 1.0f;
    float dt_b = (!is_qk && tid == 0u) ? dt_bias[vh] : 0.0f;
    float neg_exp_a = (!is_qk && tid == 0u) ? (-exp(clamp(a_log[vh], -40.0f, 40.0f))) : 0.0f;

    for (uint t = 0u; t < p.t_count; ++t) {
        ulong td = ulong(t) * ulong(d_tot) + ulong(d);
        float v = 0.0f;
        if (act) {
            float cur = bf16_to_f32(qkv[td]);
            float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
            v = silu_f32(conv);
            h0 = h1;
            h1 = h2;
            h2 = cur;
        }
        if (is_qk) {
            float tot_sq = block256_sum(v * v, tid, simd_id, lane, sm);
            v *= rsqrt(tot_sq + 1e-6f) * q_mult;
        } else if (tid == 0u) {
            ulong tv = ulong(t) * ulong(p.v_heads) + ulong(vh);
            float a_v = bf16_to_f32(a_in[tv]) + dt_b;
            float sp = (a_v > 20.0f) ? a_v : log(1.0f + exp(max(a_v, -80.0f)));
            out_decay[tv] = exp(max(neg_exp_a * sp, -80.0f));
            out_beta[tv] = sigmoid_clamped_f32(bf16_to_f32(b_in[tv]));
        }
        if (act) {
            qkv[td] = f32_to_bf16(v);
        }
    }

    if (p.write_in_place != 0u && act) {
        conv_state[d] = f32_to_bf16(h0);
        conv_state[ulong(d_tot) + ulong(d)] = f32_to_bf16(h1);
        conv_state[2ul * ulong(d_tot) + ulong(d)] = f32_to_bf16(h2);
    }
}

// Fast FP32 delta-rule recurrence consuming pre-normalized Q/K and precomputed decay/beta.
// Grid: (v_heads, head_dim, 1), Threadgroup: (32, 1, 1).
kernel void qwen4_gdn_recurrent_fp32_prenorm(
    device const ushort* qkv [[buffer(0)]],
    device const float* decay_in [[buffer(1)]],
    device const float* beta_in [[buffer(2)]],
    device float* state [[buffer(3)]],
    device ushort* out_y [[buffer(4)]],
    constant MslQwen4GdnRecParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint vh = tg_id.x;
    uint dv = tg_id.y;
    if (vh >= p.v_heads || dv >= p.head_dim) {
        return;
    }

    uint ratio = max(p.v_heads / max(p.qk_heads, 1u), 1u);
    uint qkh = (p.tiled_heads != 0u) ? (vh % max(p.qk_heads, 1u)) : (vh / ratio);
    uint d_tot = (2u * p.qk_heads + p.v_heads) * p.head_dim;
    uint q_off = qkh * p.head_dim;
    uint k_off = p.qk_heads * p.head_dim + qkh * p.head_dim;
    uint v_off = 2u * p.qk_heads * p.head_dim + vh * p.head_dim + dv;

    ulong st_row = (ulong(vh) * ulong(p.head_dim) + ulong(dv)) * ulong(p.head_dim);
    float s_reg[4];
    for (uint c = 0u; c < 4u; ++c) {
        uint dk = lane + c * 32u;
        s_reg[c] = (dk < p.head_dim) ? state[st_row + ulong(dk)] : 0.0f;
    }

    for (uint t = 0u; t < p.t_count; ++t) {
        ulong tv = ulong(t) * ulong(p.v_heads) + ulong(vh);
        float decay = decay_in[tv];
        float beta = beta_in[tv];

        ulong t_base = ulong(t) * ulong(d_tot);
        float q_loc[4];
        float k_loc[4];
        float sk_loc = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            uint dk = lane + c * 32u;
            if (dk < p.head_dim) {
                q_loc[c] = bf16_to_f32(qkv[t_base + ulong(q_off + dk)]);
                k_loc[c] = bf16_to_f32(qkv[t_base + ulong(k_off + dk)]);
                s_reg[c] *= decay;
                sk_loc += s_reg[c] * k_loc[c];
            } else {
                q_loc[c] = 0.0f;
                k_loc[c] = 0.0f;
            }
        }
        float sk = simd_sum(sk_loc);
        float v_val = bf16_to_f32(qkv[t_base + ulong(v_off)]);
        float delta = (v_val - sk) * beta;

        float o_loc = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            s_reg[c] += k_loc[c] * delta;
            o_loc += s_reg[c] * q_loc[c];
        }
        float o = simd_sum(o_loc);
        if (lane == 0u) {
            out_y[tv * ulong(p.head_dim) + ulong(dv)] = f32_to_bf16(o);
        }
    }

    if (p.write_in_place != 0u) {
        for (uint c = 0u; c < 4u; ++c) {
            uint dk = lane + c * 32u;
            if (dk < p.head_dim) {
                state[st_row + ulong(dk)] = s_reg[c];
            }
        }
    }
}

inline void qwen4_gdn_out_norm_impl(
    device const ushort* y_in,
    device const ushort* z_in,
    device const float* norm_w,
    device ushort* out_y,
    constant MslQwen4GdnOutNormParams& p,
    uint tid,
    uint tv_idx,
    uint simd_id,
    uint lane,
    threadgroup float* sm,
    bool use_silu
) {
    if (tv_idx >= p.t_count * p.v_heads) {
        return;
    }
    ulong base = ulong(tv_idx) * ulong(p.head_dim);
    float sq = 0.0f;
    for (uint d = tid; d < p.head_dim; d += 256u) {
        float yv = bf16_to_f32(y_in[base + ulong(d)]);
        sq += yv * yv;
    }
    float total_sq = block256_sum(sq, tid, simd_id, lane, sm);
    float inv = rsqrt(total_sq / float(p.head_dim) + p.eps);

    for (uint d = tid; d < p.head_dim; d += 256u) {
        float yv = bf16_to_f32(y_in[base + ulong(d)]);
        float zv = bf16_to_f32(z_in[base + ulong(d)]);
        float gate = use_silu ? silu_f32(zv) : sigmoid_clamped_f32(zv);
        float res = yv * inv * norm_w[d] * gate;
        out_y[base + ulong(d)] = f32_to_bf16(res);
    }
}

// GDN per-head RMSNorm (no +1.0 offset) gated by sigmoid(z) (Qwen4).
// Grid: (t_count * v_heads, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gdn_out_norm_sigmoid(
    device const ushort* y_in [[buffer(0)]],
    device const ushort* z_in [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device ushort* out_y [[buffer(3)]],
    constant MslQwen4GdnOutNormParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tv_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    qwen4_gdn_out_norm_impl(y_in, z_in, norm_w, out_y, p, tid, tv_idx, simd_id, lane, sm, false);
}

// GDN per-head RMSNorm (no +1.0 offset) gated by silu(z) (Qwen3.5/3.6/3.8).
// Grid: (t_count * v_heads, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gdn_out_norm_silu(
    device const ushort* y_in [[buffer(0)]],
    device const ushort* z_in [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device ushort* out_y [[buffer(3)]],
    constant MslQwen4GdnOutNormParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tv_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    qwen4_gdn_out_norm_impl(y_in, z_in, norm_w, out_y, p, tid, tv_idx, simd_id, lane, sm, true);
}

// ReplaySSM W=16 TreeWY speculative verification kernel for GDN (<= 11 KB threadgroup).
// Reads initial FP32 state non-destructively, computes chunked WY delta-rule outputs for T <= 16,
// and records normalized Q/K, V, decay, and beta into circular ReplaySSM ring slots.
// Grid: (v_heads, ceil(head_dim / 4), 1), Threadgroup: (32, 4, 1).
kernel void qwen4_gdn_tree_wy_verify_fp32(
    device const ushort* qkv [[buffer(0)]],
    device const ushort* a_in [[buffer(1)]],
    device const ushort* b_in [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device const float* state [[buffer(5)]],
    device ushort* out_y [[buffer(6)]],
    device ushort* ring_qkv [[buffer(7)]],
    device float* ring_decay [[buffer(8)]],
    device float* ring_beta [[buffer(9)]],
    constant MslQwen4GdnRingVerifyParams& p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup ushort shm_q[16u * 128u];
    threadgroup ushort shm_k[16u * 128u];
    threadgroup float kk_mat[16u * 16u];
    threadgroup float qk_mat[16u * 16u];
    threadgroup float decay_tg[16u];
    threadgroup float beta_tg[16u];

    uint vh = tg_id.x;
    uint dv = tg_id.y * 4u + simd_id;
    uint t_n = min(p.t_count, 16u);
    if (vh >= p.v_heads || p.head_dim > 128u || t_n == 0u) {
        return;
    }

    uint ratio = max(p.v_heads / max(p.qk_heads, 1u), 1u);
    uint qkh = (p.tiled_heads != 0u) ? (vh % max(p.qk_heads, 1u)) : (vh / ratio);
    uint q_off = qkh * p.head_dim;
    uint k_off = p.qk_heads * p.head_dim + qkh * p.head_dim;
    uint v_off = 2u * p.qk_heads * p.head_dim + vh * p.head_dim + dv;
    bool qk_ring_writer = (tg_id.y == 0u) && ((p.tiled_heads != 0u) ? (vh < p.qk_heads) : ((vh % ratio) == 0u));

    if (tid < t_n) {
        float dt_b = dt_bias[vh];
        float neg_exp_a = -exp(clamp(a_log[vh], -40.0f, 40.0f));
        float a_v = bf16_to_f32(a_in[ulong(tid) * ulong(p.v_heads) + ulong(vh)]) + dt_b;
        float sp = (a_v > 20.0f) ? a_v : log(1.0f + exp(max(a_v, -80.0f)));
        float dec = exp(max(neg_exp_a * sp, -80.0f));
        float b_v = bf16_to_f32(b_in[ulong(tid) * ulong(p.v_heads) + ulong(vh)]);
        float bet = sigmoid_clamped_f32(b_v);
        decay_tg[tid] = dec;
        beta_tg[tid] = bet;
        if (tg_id.y == 0u) {
            uint slot = (p.ring_head + tid) % max(p.ring_cap, 1u);
            ring_decay[ulong(slot) * ulong(p.v_heads) + ulong(vh)] = dec;
            ring_beta[ulong(slot) * ulong(p.v_heads) + ulong(vh)] = bet;
        }
    }

    float q_scale = rsqrt(float(p.head_dim));
    for (uint t = simd_id; t < t_n; t += 4u) {
        ulong t_base = ulong(t) * ulong(p.d_tot);
        uint slot = (p.ring_head + t) % max(p.ring_cap, 1u);
        ulong slot_base = ulong(slot) * ulong(p.d_tot);
        float q_loc[4];
        float k_loc[4];
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            uint dk = lane + c * 32u;
            if (dk < p.head_dim) {
                float qv = bf16_to_f32(qkv[t_base + ulong(q_off + dk)]);
                float kv = bf16_to_f32(qkv[t_base + ulong(k_off + dk)]);
                q_loc[c] = qv;
                k_loc[c] = kv;
                q_sq += qv * qv;
                k_sq += kv * kv;
            } else {
                q_loc[c] = 0.0f;
                k_loc[c] = 0.0f;
            }
        }
        float inv_q = rsqrt(simd_sum(q_sq) + 1e-6f) * q_scale;
        float inv_k = rsqrt(simd_sum(k_sq) + 1e-6f);
        for (uint c = 0u; c < 4u; ++c) {
            uint dk = lane + c * 32u;
            if (dk < p.head_dim) {
                ushort qb = f32_to_bf16(q_loc[c] * inv_q);
                ushort kb = f32_to_bf16(k_loc[c] * inv_k);
                shm_q[t * 128u + dk] = qb;
                shm_k[t * 128u + dk] = kb;
                if (qk_ring_writer) {
                    ring_qkv[slot_base + ulong(q_off + dk)] = qb;
                    ring_qkv[slot_base + ulong(k_off + dk)] = kb;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_pairs = t_n * t_n;
    for (uint pair = simd_id; pair < n_pairs; pair += 4u) {
        uint t = pair / t_n;
        uint i = pair % t_n;
        if (i <= t) {
            float d_kk = 0.0f;
            float d_qk = 0.0f;
            for (uint c = 0u; c < 4u; ++c) {
                uint dk = lane + c * 32u;
                if (dk < p.head_dim) {
                    float ki = bf16_to_f32(shm_k[i * 128u + dk]);
                    float kt = bf16_to_f32(shm_k[t * 128u + dk]);
                    float qt = bf16_to_f32(shm_q[t * 128u + dk]);
                    d_kk += kt * ki;
                    d_qk += qt * ki;
                }
            }
            float s_kk = simd_sum(d_kk);
            float s_qk = simd_sum(d_qk);
            if (lane == 0u) {
                kk_mat[t * 16u + i] = s_kk;
                qk_mat[t * 16u + i] = s_qk;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (dv >= p.head_dim) {
        return;
    }

    ulong st_row = (ulong(vh) * ulong(p.head_dim) + ulong(dv)) * ulong(p.head_dim);
    float s_reg[4];
    for (uint c = 0u; c < 4u; ++c) {
        uint dk = lane + c * 32u;
        s_reg[c] = (dk < p.head_dim) ? state[st_row + ulong(dk)] : 0.0f;
    }

    float s0_k[16];
    float s0_q[16];
    for (uint t = 0u; t < t_n; ++t) {
        float sk = 0.0f;
        float sq = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            uint dk = lane + c * 32u;
            if (dk < p.head_dim) {
                sk += s_reg[c] * bf16_to_f32(shm_k[t * 128u + dk]);
                sq += s_reg[c] * bf16_to_f32(shm_q[t * 128u + dk]);
            }
        }
        s0_k[t] = simd_sum(sk);
        s0_q[t] = simd_sum(sq);
    }

    if (lane == 0u) {
        float deltas[16];
        float g_acc = 1.0f;
        for (uint t = 0u; t < t_n; ++t) {
            g_acc *= decay_tg[t];
            float sk_t = g_acc * s0_k[t];
            float p_ti = 1.0f;
            for (int i = int(t) - 1; i >= 0; --i) {
                p_ti *= decay_tg[uint(i) + 1u];
                sk_t += p_ti * deltas[uint(i)] * kk_mat[t * 16u + uint(i)];
            }
            ulong t_base = ulong(t) * ulong(p.d_tot);
            ushort vb = qkv[t_base + ulong(v_off)];
            uint slot = (p.ring_head + t) % max(p.ring_cap, 1u);
            ring_qkv[ulong(slot) * ulong(p.d_tot) + ulong(v_off)] = vb;

            float v_val = bf16_to_f32(vb);
            float d_t = (v_val - sk_t) * beta_tg[t];
            deltas[t] = d_t;

            float o_t = g_acc * s0_q[t] + qk_mat[t * 16u + t] * d_t;
            float q_ti = 1.0f;
            for (int i = int(t) - 1; i >= 0; --i) {
                q_ti *= decay_tg[uint(i) + 1u];
                o_t += q_ti * deltas[uint(i)] * qk_mat[t * 16u + uint(i)];
            }
            out_y[(ulong(t) * ulong(p.v_heads) + ulong(vh)) * ulong(p.head_dim) + ulong(dv)] =
                f32_to_bf16(o_t);
        }
    }
}

// ReplaySSM W=16 GPU state commit kernel: advances s_state in-place for `commit_steps`
// accepted tokens directly from the circular ring buffers (zero host snapshot or rollback).
// Grid: (v_heads, head_dim, 1), Threadgroup: (32, 1, 1).
kernel void qwen4_gdn_ring_commit_fp32(
    device const ushort* ring_qkv [[buffer(0)]],
    device const float* ring_decay [[buffer(1)]],
    device const float* ring_beta [[buffer(2)]],
    device float* state [[buffer(3)]],
    constant MslQwen4GdnRingCommitParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint vh = tg_id.x;
    uint dv = tg_id.y;
    if (vh >= p.v_heads || dv >= p.head_dim || p.commit_steps == 0u) {
        return;
    }

    uint ratio = max(p.v_heads / max(p.qk_heads, 1u), 1u);
    uint qkh = (p.tiled_heads != 0u) ? (vh % max(p.qk_heads, 1u)) : (vh / ratio);
    uint k_off = p.qk_heads * p.head_dim + qkh * p.head_dim;
    uint v_off = 2u * p.qk_heads * p.head_dim + vh * p.head_dim + dv;

    ulong st_row = (ulong(vh) * ulong(p.head_dim) + ulong(dv)) * ulong(p.head_dim);
    float s_reg[4];
    for (uint c = 0u; c < 4u; ++c) {
        uint dk = lane + c * 32u;
        s_reg[c] = (dk < p.head_dim) ? state[st_row + ulong(dk)] : 0.0f;
    }

    uint cap = max(p.ring_cap, 1u);
    for (uint s = 0u; s < p.commit_steps; ++s) {
        uint slot = (p.ring_head + s) % cap;
        ulong sv = ulong(slot) * ulong(p.v_heads) + ulong(vh);
        float decay = ring_decay[sv];
        float beta = ring_beta[sv];

        ulong s_base = ulong(slot) * ulong(p.d_tot);
        float k_loc[4];
        float sk_loc = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            uint dk = lane + c * 32u;
            if (dk < p.head_dim) {
                k_loc[c] = bf16_to_f32(ring_qkv[s_base + ulong(k_off + dk)]);
                s_reg[c] *= decay;
                sk_loc += s_reg[c] * k_loc[c];
            } else {
                k_loc[c] = 0.0f;
            }
        }
        float sk = simd_sum(sk_loc);
        float v_val = bf16_to_f32(ring_qkv[s_base + ulong(v_off)]);
        float delta = (v_val - sk) * beta;
        for (uint c = 0u; c < 4u; ++c) {
            s_reg[c] += k_loc[c] * delta;
        }
    }

    for (uint c = 0u; c < 4u; ++c) {
        uint dk = lane + c * 32u;
        if (dk < p.head_dim) {
            state[st_row + ulong(dk)] = s_reg[c];
        }
    }
}

// ReplaySSM W=16 GPU conv1d state commit kernel: shifts conv_state[3, d_tot] by `commit_steps`
// raw pre-conv token vectors from ring_qkv_raw.
// Grid: (ceil(d_tot / 256), 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gdn_conv_ring_commit_bf16(
    device const ushort* ring_qkv_raw [[buffer(0)]],
    device ushort* conv_state [[buffer(1)]],
    constant MslQwen4GdnRingCommitParams& p [[buffer(2)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.d_tot || p.commit_steps == 0u) {
        return;
    }
    ushort h0 = conv_state[d];
    ushort h1 = conv_state[ulong(p.d_tot) + ulong(d)];
    ushort h2 = conv_state[2ul * ulong(p.d_tot) + ulong(d)];
    uint cap = max(p.ring_cap, 1u);
    for (uint s = 0u; s < p.commit_steps; ++s) {
        uint slot = (p.ring_head + s) % cap;
        ushort cur = ring_qkv_raw[ulong(slot) * ulong(p.d_tot) + ulong(d)];
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
    conv_state[d] = h0;
    conv_state[ulong(p.d_tot) + ulong(d)] = h1;
    conv_state[2ul * ulong(p.d_tot) + ulong(d)] = h2;
}

// ReplaySSM W=16 verify-mode conv1d + SiLU: records raw pre-conv qkv into ring_qkv_raw
// and overwrites qkv with silu(conv) without mutating conv_state.
// Grid: (ceil(d_tot / 256), 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gdn_conv_verify_bf16(
    device ushort* qkv [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device const ushort* conv_state [[buffer(2)]],
    device ushort* ring_qkv_raw [[buffer(3)]],
    constant MslQwen4GdnRingVerifyParams& p [[buffer(4)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.d_tot || p.t_count == 0u) {
        return;
    }
    ulong w_off = ulong(d) * 4ul;
    float w0 = conv_w[w_off];
    float w1 = conv_w[w_off + 1ul];
    float w2 = conv_w[w_off + 2ul];
    float w3 = conv_w[w_off + 3ul];

    float h0 = bf16_to_f32(conv_state[d]);
    float h1 = bf16_to_f32(conv_state[ulong(p.d_tot) + ulong(d)]);
    float h2 = bf16_to_f32(conv_state[2ul * ulong(p.d_tot) + ulong(d)]);
    uint cap = max(p.ring_cap, 1u);

    for (uint t = 0u; t < p.t_count; ++t) {
        ulong td = ulong(t) * ulong(p.d_tot) + ulong(d);
        ushort raw_bits = qkv[td];
        uint slot = (p.ring_head + t) % cap;
        ring_qkv_raw[ulong(slot) * ulong(p.d_tot) + ulong(d)] = raw_bits;
        float cur = bf16_to_f32(raw_bits);
        float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
        qkv[td] = f32_to_bf16(silu_f32(conv));
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
}

inline void qsa_cta_norm_and_neox_rope(
    float val,
    float nw,
    float eps,
    uint tid,
    uint simd_id,
    uint lane,
    uint pos,
    uint dim,
    uint rotary_dim,
    device const float* rope_inv_freq,
    threadgroup float* sv,
    threadgroup float* sm
) {
    float sq = (tid < dim) ? (val * val) : 0.0f;
    float total_sq = block256_sum(sq, tid, simd_id, lane, sm);
    float inv = rsqrt(total_sq / float(dim) + eps);
    if (tid < dim) {
        sv[tid] = val * inv * nw;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rot = rotary_dim >> 1;
    if (tid < half_rot) {
        float x0 = sv[tid];
        float x1 = sv[tid + half_rot];
        float ang = float(pos) * rope_inv_freq[tid];
        float cs = cos(ang);
        float sn = sin(ang);
        sv[tid] = x0 * cs - x1 * sn;
        sv[tid + half_rot] = x1 * cs + x0 * sn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline float block256_max_f32(
    float val,
    uint tid,
    uint simd_id,
    uint lane,
    threadgroup float* sm
) {
    float vmax = simd_max(val);
    if (lane == 0u) {
        sm[simd_id] = vmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bm = sm[0];
        for (uint i = 1u; i < 8u; ++i) {
            bm = max(bm, sm[i]);
        }
        sm[0] = bm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sm[0];
}

inline void qsa_store_kv_head(
    float val,
    uint pos,
    uint head,
    uint n_kv,
    uint head_dim,
    uint kv_is_int8,
    uint tid,
    uint simd_id,
    uint lane,
    threadgroup float* sm,
    device uchar* kv_buf,
    device float* kv_scale
) {
    ulong head_idx = ulong(pos) * ulong(n_kv) + ulong(head);
    ulong el = head_idx * ulong(head_dim) + ulong(tid);
    if (kv_is_int8 == 0u) {
        if (tid < head_dim) {
            device ushort* kv_bf16 = reinterpret_cast<device ushort*>(kv_buf);
            kv_bf16[el] = f32_to_bf16(val);
        }
        return;
    }
    float av = (tid < head_dim) ? fabs(val) : 0.0f;
    float mmax = block256_max_f32(av, tid, simd_id, lane, sm);
    float scale = max(mmax / 127.0f, 1e-7f);
    if (tid == 0u) {
        kv_scale[head_idx] = scale;
    }
    if (tid < head_dim) {
        device char* kv_i8 = reinterpret_cast<device char*>(kv_buf);
        float qf = clamp(rint(val / scale), -127.0f, 127.0f);
        kv_i8[el] = char(int(qf));
    }
}

// QSA QK norm, partial NeoX RoPE, KV cache append (BF16 or INT8), indexer Q prep, and raw IK copy.
// Grid: (n_q + 2 * n_kv + n_idx + 1, t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_qsa_qk_norm_rope_kv_append(
    device const ushort* q_gate [[buffer(0)]],
    device const ushort* k_in [[buffer(1)]],
    device const ushort* v_in [[buffer(2)]],
    device const ushort* iqk_in [[buffer(3)]],
    device const float* q_norm [[buffer(4)]],
    device const float* k_norm [[buffer(5)]],
    device const float* iq_norm [[buffer(6)]],
    device const float* rope_inv_freq [[buffer(7)]],
    device ushort* out_q [[buffer(8)]],
    device ushort* out_gate [[buffer(9)]],
    device uchar* kv_cache_k [[buffer(10)]],
    device uchar* kv_cache_v [[buffer(11)]],
    device float* kv_scale_k [[buffer(12)]],
    device float* kv_scale_v [[buffer(13)]],
    device ushort* out_iq [[buffer(14)]],
    device ushort* raw_ik_cache [[buffer(15)]],
    constant MslQwen4QsaPrepParams& p [[buffer(16)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sv[256];
    threadgroup float sm[8];

    uint blk = tg_id.x;
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count) {
        return;
    }
    uint pos = p.start_pos + t_idx;
    uint cut_q = p.n_q;
    uint cut_k = cut_q + p.n_kv;
    uint cut_v = cut_k + p.n_kv;
    uint cut_iq = cut_v + p.n_idx;

    if (blk < cut_q) {
        float qf = 0.0f;
        float qn = 0.0f;
        ulong o_idx = (ulong(t_idx) * ulong(p.n_q) + ulong(blk)) * ulong(p.head_dim) + ulong(tid);
        if (tid < p.head_dim) {
            ulong base_in = (ulong(t_idx) * ulong(p.n_q) + ulong(blk)) * ulong(p.head_dim * 2u);
            ushort qr = q_gate[base_in + ulong(tid)];
            ushort gr = q_gate[base_in + ulong(p.head_dim + tid)];
            out_gate[o_idx] = gr;
            qf = bf16_to_f32(qr);
            qn = q_norm[tid];
        }
        qsa_cta_norm_and_neox_rope(
            qf, qn, p.eps,
            tid, simd_id, lane, pos, p.head_dim, p.rotary_dim, rope_inv_freq, sv, sm
        );
        if (tid < p.head_dim) {
            out_q[o_idx] = f32_to_bf16(sv[tid]);
        }
        return;
    }

    if (blk < cut_k) {
        uint kh = blk - cut_q;
        float kf = 0.0f;
        float kn = 0.0f;
        if (tid < p.head_dim) {
            ulong in_idx = (ulong(t_idx) * ulong(p.n_kv) + ulong(kh)) * ulong(p.head_dim) + ulong(tid);
            kf = bf16_to_f32(k_in[in_idx]);
            kn = k_norm[tid];
        }
        qsa_cta_norm_and_neox_rope(
            kf, kn, p.eps,
            tid, simd_id, lane, pos, p.head_dim, p.rotary_dim, rope_inv_freq, sv, sm
        );
        float kval = (tid < p.head_dim) ? sv[tid] : 0.0f;
        qsa_store_kv_head(
            kval, pos, kh, p.n_kv, p.head_dim, p.kv_is_int8,
            tid, simd_id, lane, sm, kv_cache_k, kv_scale_k
        );
        return;
    }

    if (blk < cut_v) {
        uint vh = blk - cut_k;
        float vf = 0.0f;
        if (tid < p.head_dim) {
            ulong in_idx = (ulong(t_idx) * ulong(p.n_kv) + ulong(vh)) * ulong(p.head_dim) + ulong(tid);
            vf = bf16_to_f32(v_in[in_idx]);
        }
        qsa_store_kv_head(
            vf, pos, vh, p.n_kv, p.head_dim, p.kv_is_int8,
            tid, simd_id, lane, sm, kv_cache_v, kv_scale_v
        );
        return;
    }

    if (blk < cut_iq) {
        uint ih = blk - cut_v;
        uint stride_iqk = (p.n_idx + 1u) * p.idx_head_dim;
        float iv = 0.0f;
        float nw = 0.0f;
        if (tid < p.idx_head_dim) {
            ulong row_in = ulong(t_idx) * ulong(stride_iqk) + ulong(ih) * ulong(p.idx_head_dim) + ulong(tid);
            iv = bf16_to_f32(iqk_in[row_in]);
            nw = iq_norm[tid];
        }
        qsa_cta_norm_and_neox_rope(
            iv, nw, p.eps,
            tid, simd_id, lane, pos, p.idx_head_dim, p.rotary_dim, rope_inv_freq, sv, sm
        );
        if (tid < p.idx_head_dim) {
            ulong o_idx = (ulong(t_idx) * ulong(p.n_idx) + ulong(ih)) * ulong(p.idx_head_dim) + ulong(tid);
            out_iq[o_idx] = f32_to_bf16(sv[tid]);
        }
        return;
    }

    if (blk == cut_iq && tid < p.idx_head_dim) {
        uint stride_iqk = (p.n_idx + 1u) * p.idx_head_dim;
        ulong src_i = ulong(t_idx) * ulong(stride_iqk) + ulong(p.n_idx) * ulong(p.idx_head_dim) + ulong(tid);
        ulong dst_i = ulong(pos) * ulong(p.idx_head_dim) + ulong(tid);
        raw_ik_cache[dst_i] = iqk_in[src_i];
    }
}

// Updates pooled_k[b] for newly closed 4-token blocks and scores all blocks when num_blocks > budget_blocks.
// Grid: (ceil(max(num_blocks_end, 1) / 4), t_count, 1), Threadgroup: (128, 1, 1).
kernel void qwen4_qsa_indexer_update_and_score(
    device const ushort* raw_ik [[buffer(0)]],
    device const float* k_ln_p1 [[buffer(1)]],
    device const float* rope_inv_freq [[buffer(2)]],
    device ushort* pooled_k [[buffer(3)]],
    device const ushort* iq [[buffer(4)]],
    device float* out_scores [[buffer(5)]],
    constant MslQwen4QsaIdxParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sp[4 * 128];
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count) {
        return;
    }
    uint end_len = p.start_pos + t_idx + 1u;
    uint num_blocks = end_len >> 2;
    uint b = tg_id.x * 4u + simd_id;
    if (b >= num_blocks) {
        return;
    }

    uint prev_blocks = p.start_pos >> 2;
    uint b_pos = b << 2;
    uint w_off = simd_id * 128u;
    uint half_rot = p.rotary_dim >> 1;

    if (b >= prev_blocks) {
        float mean4[4];
        float sq = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            uint d = lane + c * 32u;
            float acc = 0.0f;
            if (d < p.idx_head_dim) {
                for (uint sub = 0u; sub < 4u; ++sub) {
                    acc += bf16_to_f32(raw_ik[ulong(b_pos + sub) * ulong(p.idx_head_dim) + ulong(d)]);
                }
                acc *= 0.25f;
            }
            mean4[c] = acc;
            sq += acc * acc;
        }
        float tot_sq = simd_sum(sq);
        float inv = rsqrt(tot_sq / float(p.idx_head_dim) + p.eps);
        for (uint c = 0u; c < 4u; ++c) {
            uint d = lane + c * 32u;
            if (d < p.idx_head_dim) {
                sp[w_off + d] = mean4[c] * inv * k_ln_p1[d];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < half_rot) {
            float x0 = sp[w_off + lane];
            float x1 = sp[w_off + lane + half_rot];
            float ang = float(b_pos) * rope_inv_freq[lane];
            float cs = cos(ang);
            float sn = sin(ang);
            sp[w_off + lane] = x0 * cs - x1 * sn;
            sp[w_off + lane + half_rot] = x1 * cs + x0 * sn;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0u; c < 4u; ++c) {
            uint d = lane + c * 32u;
            if (d < p.idx_head_dim) {
                pooled_k[ulong(b) * ulong(p.idx_head_dim) + ulong(d)] = f32_to_bf16(sp[w_off + d]);
            }
        }
    }

    if (num_blocks <= p.budget_blocks) {
        return;
    }

    float k_chunk[4];
    for (uint c = 0u; c < 4u; ++c) {
        uint d = lane + c * 32u;
        k_chunk[c] = (d < p.idx_head_dim)
            ? bf16_to_f32(pooled_k[ulong(b) * ulong(p.idx_head_dim) + ulong(d)])
            : 0.0f;
    }

    float score = 0.0f;
    for (uint h = 0u; h < p.n_idx; ++h) {
        ulong q_base = (ulong(t_idx) * ulong(p.n_idx) + ulong(h)) * ulong(p.idx_head_dim);
        float dot = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            uint d = lane + c * 32u;
            if (d < p.idx_head_dim) {
                dot += bf16_to_f32(iq[q_base + ulong(d)]) * k_chunk[c];
            }
        }
        float wdot = simd_sum(dot);
        score += max(wdot, 0.0f);
    }
    score *= 0.088388348f;
    if (lane == 0u) {
        out_scores[ulong(t_idx) * ulong(p.max_blocks) + ulong(b)] = (score <= 0.0f) ? 0.0f : score;
    }
}

// Deterministic O(N) radix top-budget_blocks selection (smaller block index breaks ties).
// Grid: (t_count, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_qsa_indexer_top512(
    device const float* scores [[buffer(0)]],
    device uint* out_sel [[buffer(1)]],
    device uint* out_count [[buffer(2)]],
    constant MslQwen4QsaTopkParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]]
) {
    threadgroup atomic_uint bins[16];
    threadgroup uint prefix_rem[2];
    threadgroup atomic_uint write_cnt;

    if (t_idx >= p.t_count) {
        return;
    }
    uint end_len = p.start_pos + t_idx + 1u;
    uint num_blocks = end_len >> 2;
    ulong sel_base = ulong(t_idx) * ulong(p.budget_blocks);

    if (num_blocks <= p.budget_blocks) {
        if (tid == 0u) {
            out_count[t_idx] = num_blocks;
        }
        for (uint b = tid; b < num_blocks; b += 256u) {
            out_sel[sel_base + ulong(b)] = b;
        }
        return;
    }

    ulong sc_base = ulong(t_idx) * ulong(p.max_blocks);
    uint prefix_val = 0u;
    uint rem_k = p.budget_blocks;

    for (int shift = 28; shift >= 0; shift -= 4) {
        if (tid < 16u) {
            atomic_store_explicit(&bins[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint u_shift = uint(shift);
        uint upper_shift = u_shift + 4u;
        for (uint b = tid; b < num_blocks; b += 256u) {
            uint key = as_type<uint>(scores[sc_base + ulong(b)]);
            bool match = (shift == 28) ? true : ((key >> upper_shift) == prefix_val);
            if (match) {
                uint nib = (key >> u_shift) & 15u;
                atomic_fetch_add_explicit(&bins[nib], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint cur_rem = rem_k;
            uint win_nb = 0u;
            for (int nb = 15; nb >= 0; --nb) {
                uint bcnt = atomic_load_explicit(&bins[uint(nb)], memory_order_relaxed);
                if (cur_rem > bcnt && nb > 0) {
                    cur_rem -= bcnt;
                } else {
                    win_nb = uint(nb);
                    break;
                }
            }
            prefix_rem[0] = (prefix_val << 4) | win_nb;
            prefix_rem[1] = cur_rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix_val = prefix_rem[0];
        rem_k = prefix_rem[1];
    }

    uint thresh = prefix_val;
    if (tid == 0u) {
        atomic_store_explicit(&write_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < num_blocks; b += 256u) {
        uint key = as_type<uint>(scores[sc_base + ulong(b)]);
        if (key > thresh) {
            uint slot = atomic_fetch_add_explicit(&write_cnt, 1u, memory_order_relaxed);
            if (slot < p.budget_blocks) {
                out_sel[sel_base + ulong(slot)] = b;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint cur_cnt = atomic_load_explicit(&write_cnt, memory_order_relaxed);
        for (uint b = 0u; b < num_blocks && cur_cnt < p.budget_blocks; ++b) {
            uint key = as_type<uint>(scores[sc_base + ulong(b)]);
            if (key == thresh) {
                out_sel[sel_base + ulong(cur_cnt)] = b;
                cur_cnt += 1u;
            }
        }
        out_count[t_idx] = p.budget_blocks;
    }
}

// Split-K QSA sparse GQA attention: 256 threads per head_dim across (split, q_head, t_idx).
// Grid: (num_splits, n_q, t_count), Threadgroup: (256, 1, 1).
kernel void qwen4_qsa_attention_splitk(
    device const ushort* q [[buffer(0)]],
    device const uchar* kv_k [[buffer(1)]],
    device const uchar* kv_v [[buffer(2)]],
    device const float* kv_scale_k [[buffer(3)]],
    device const float* kv_scale_v [[buffer(4)]],
    device const uint* sel_blocks [[buffer(5)]],
    device const uint* sel_counts [[buffer(6)]],
    device float* out_o [[buffer(7)]],
    device float* out_m [[buffer(8)]],
    device float* out_l [[buffer(9)]],
    constant MslQwen4QsaAttnParams& p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    threadgroup float s_dot;

    uint split = tg_id.x;
    uint qh = tg_id.y;
    uint t_idx = tg_id.z;
    if (t_idx >= p.t_count || qh >= p.n_q || split >= p.num_splits) {
        return;
    }

    uint seq_len = p.start_pos + t_idx + 1u;
    uint total_blocks = seq_len >> 2;
    uint tail_start = total_blocks << 2;
    uint tail_len = seq_len - tail_start;
    uint q_per_kv = max(p.n_q / max(p.n_kv, 1u), 1u);
    uint kvh = qh / q_per_kv;

    bool d_active = tid < p.head_dim;
    ulong q_off = (ulong(t_idx) * ulong(p.n_q) + ulong(qh)) * ulong(p.head_dim) + ulong(tid);
    float q_f = d_active ? bf16_to_f32(q[q_off]) : 0.0f;

    bool is_sparse = total_blocks > p.budget_blocks;
    uint sel_cnt = is_sparse ? sel_counts[t_idx] : total_blocks;
    uint block_tokens = sel_cnt << 2;
    uint n_vis = block_tokens + tail_len;
    ulong sel_row = ulong(t_idx) * ulong(p.budget_blocks);

    float m_cur = NEG_INF_SENTINEL;
    float l_cur = 0.0f;
    float o_acc = 0.0f;

    for (uint vis = split; vis < n_vis; vis += p.num_splits) {
        uint kv_pos;
        if (vis >= block_tokens) {
            kv_pos = tail_start + (vis - block_tokens);
        } else {
            uint blk_i = vis >> 2;
            uint sub_i = vis & 3u;
            uint phys_blk = is_sparse ? sel_blocks[sel_row + ulong(blk_i)] : blk_i;
            kv_pos = (phys_blk << 2) + sub_i;
        }

        ulong kv_head_idx = ulong(kv_pos) * ulong(p.n_kv) + ulong(kvh);
        ulong kv_el = kv_head_idx * ulong(p.head_dim) + ulong(tid);
        float k_f = 0.0f;
        float v_f = 0.0f;
        if (d_active) {
            if (p.kv_is_int8 != 0u) {
                device const char* k_i8 = reinterpret_cast<device const char*>(kv_k);
                device const char* v_i8 = reinterpret_cast<device const char*>(kv_v);
                k_f = float(int(k_i8[kv_el])) * kv_scale_k[kv_head_idx];
                v_f = float(int(v_i8[kv_el])) * kv_scale_v[kv_head_idx];
            } else {
                device const ushort* k_bf = reinterpret_cast<device const ushort*>(kv_k);
                device const ushort* v_bf = reinterpret_cast<device const ushort*>(kv_v);
                k_f = bf16_to_f32(k_bf[kv_el]);
                v_f = bf16_to_f32(v_bf[kv_el]);
            }
        }

        float tot_dot = block256_sum(q_f * k_f, tid, simd_id, lane, sm);
        if (tid == 0u) {
            s_dot = tot_dot * p.attn_scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s = s_dot;
        float m_next = max(m_cur, s);
        float alpha = (l_cur > 0.0f) ? exp(max(m_cur - m_next, -80.0f)) : 0.0f;
        float beta = exp(max(s - m_next, -80.0f));
        l_cur = l_cur * alpha + beta;
        o_acc = o_acc * alpha + beta * v_f;
        m_cur = m_next;
    }

    ulong split_slot = (ulong(t_idx) * ulong(p.n_q) + ulong(qh)) * ulong(p.num_splits) + ulong(split);
    if (d_active) {
        out_o[split_slot * ulong(p.head_dim) + ulong(tid)] = o_acc;
    }
    if (tid == 0u) {
        out_m[split_slot] = m_cur;
        out_l[split_slot] = l_cur;
    }
}

// Merges Split-K QSA partials across num_splits and applies sigmoid output gate.
// Grid: (n_q, t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_qsa_attention_merge_sigmoid(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device const ushort* gate [[buffer(3)]],
    device ushort* out_y [[buffer(4)]],
    constant MslQwen4QsaMergeParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    uint qh = tg_id.x;
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count || qh >= p.n_q || tid >= p.head_dim) {
        return;
    }
    ulong base_slot = (ulong(t_idx) * ulong(p.n_q) + ulong(qh)) * ulong(p.num_splits);

    float g_m = NEG_INF_SENTINEL;
    for (uint s = 0u; s < p.num_splits; ++s) {
        ulong ss = base_slot + ulong(s);
        if (part_l[ss] > 0.0f) {
            g_m = max(g_m, part_m[ss]);
        }
    }

    float sum_l = 0.0f;
    float sum_o = 0.0f;
    for (uint s = 0u; s < p.num_splits; ++s) {
        ulong ss = base_slot + ulong(s);
        float lv = part_l[ss];
        if (lv > 0.0f) {
            float w = exp(max(part_m[ss] - g_m, -80.0f));
            sum_l += lv * w;
            sum_o += part_o[ss * ulong(p.head_dim) + ulong(tid)] * w;
        }
    }

    float y = sum_o / max(sum_l, 1e-12f);
    ulong yg_idx = (ulong(t_idx) * ulong(p.n_q) + ulong(qh)) * ulong(p.head_dim) + ulong(tid);
    float g_val = bf16_to_f32(gate[yg_idx]);
    out_y[yg_idx] = f32_to_bf16(y * sigmoid_clamped_f32(g_val));
}

// Vectorized HyperConn up-projection + 4-stream gated collapse (BF16).
// Grid: (ceil(h_dim / 8), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gr_up_mix_reduce_bf16_vec(
    device const ushort* xn [[buffer(0)]],
    device const ushort* r_lat [[buffer(1)]],
    device const ushort* up_perm [[buffer(2)]],
    device ushort* out_x [[buffer(3)]],
    constant MslQwen4GrUpParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_r[256];
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count) {
        return;
    }
    uint lr_cap = min(p.lowrank, 256u);
    ulong r_base = ulong(t_idx) * ulong(p.lowrank);
    for (uint lr = tid; lr < lr_cap; lr += 256u) {
        s_r[lr] = bf16_to_f32(r_lat[r_base + ulong(lr)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tg_id.x * 8u + simd_id;
    if (d < p.h_dim) {
        float sum = 0.0f;
        ulong t_x_base = ulong(t_idx) * ulong(p.s_streams) * ulong(p.h_dim);
        bool vec4_ok = (lr_cap & 3u) == 0u && (p.lowrank & 3u) == 0u;
        threadgroup const float4* sr4 = reinterpret_cast<threadgroup const float4*>(s_r);
        uint n4 = lr_cap >> 2;
        for (uint s = 0u; s < p.s_streams; ++s) {
            ulong row_idx = ulong(d) * ulong(p.s_streams) + ulong(s);
            ulong w_base = row_idx * ulong(p.lowrank);
            float dot_acc = 0.0f;
            if (vec4_ok) {
                device const ushort4* w4 = reinterpret_cast<device const ushort4*>(up_perm + w_base);
                float4 acc4 = float4(0.0f);
                for (uint k4 = lane; k4 < n4; k4 += 32u) {
                    acc4 = fma(sr4[k4], bf16x4_to_f32x4(w4[k4]), acc4);
                }
                dot_acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
            } else {
                for (uint lr = lane; lr < lr_cap; lr += 32u) {
                    dot_acc += s_r[lr] * bf16_to_f32(up_perm[w_base + ulong(lr)]);
                }
            }
            float wdot = simd_sum(dot_acc);
            float gate = sigmoid_clamped_f32(wdot);
            float xv = bf16_to_f32(xn[t_x_base + ulong(s) * ulong(p.h_dim) + ulong(d)]);
            sum += gate * xv;
        }
        if (lane == 0u) {
            out_x[ulong(t_idx) * ulong(p.h_dim) + ulong(d)] =
                f32_to_bf16(sum / float(p.s_streams));
        }
    }
}

// Vectorized HyperConn up-projection + 4-stream gated collapse (FP8).
// Grid: (ceil(h_dim / 8), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gr_up_mix_reduce_fp8_vec(
    device const ushort* xn [[buffer(0)]],
    device const ushort* r_lat [[buffer(1)]],
    device const uchar* up_perm [[buffer(2)]],
    device const float* up_scales [[buffer(3)]],
    device ushort* out_x [[buffer(4)]],
    constant MslQwen4GrUpParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_r[256];
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count) {
        return;
    }
    uint lr_cap = min(p.lowrank, 256u);
    ulong r_base = ulong(t_idx) * ulong(p.lowrank);
    for (uint lr = tid; lr < lr_cap; lr += 256u) {
        s_r[lr] = bf16_to_f32(r_lat[r_base + ulong(lr)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tg_id.x * 8u + simd_id;
    if (d < p.h_dim) {
        float sum = 0.0f;
        ulong t_x_base = ulong(t_idx) * ulong(p.s_streams) * ulong(p.h_dim);
        bool vec8_ok = (lr_cap & 7u) == 0u && (p.lowrank & 7u) == 0u;
        threadgroup const float4* sr4 = reinterpret_cast<threadgroup const float4*>(s_r);
        uint n8 = lr_cap >> 3;
        for (uint s = 0u; s < p.s_streams; ++s) {
            ulong row_idx = ulong(d) * ulong(p.s_streams) + ulong(s);
            ulong w_base = row_idx * ulong(p.lowrank);
            float dot_acc = 0.0f;
            if (vec8_ok) {
                device const uint2* w8 = reinterpret_cast<device const uint2*>(up_perm + w_base);
                float4 acc4 = float4(0.0f);
                for (uint k8 = lane; k8 < n8; k8 += 32u) {
                    uint2 pw = w8[k8];
                    uint rk = k8 << 1;
                    acc4 = fma(sr4[rk], e4m3x4_to_f32x4(pw.x), acc4);
                    acc4 = fma(sr4[rk + 1u], e4m3x4_to_f32x4(pw.y), acc4);
                }
                dot_acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
            } else {
                for (uint lr = lane; lr < lr_cap; lr += 32u) {
                    dot_acc += s_r[lr] * e4m3_to_f32(up_perm[w_base + ulong(lr)]);
                }
            }
            float wdot = simd_sum(dot_acc) * up_scales[row_idx];
            float gate = sigmoid_clamped_f32(wdot);
            float xv = bf16_to_f32(xn[t_x_base + ulong(s) * ulong(p.h_dim) + ulong(d)]);
            sum += gate * xv;
        }
        if (lane == 0u) {
            out_x[ulong(t_idx) * ulong(p.h_dim) + ulong(d)] =
                f32_to_bf16(sum / float(p.s_streams));
        }
    }
}

// Coalesced float4 GDN recurrence consuming pre-normalized Q/K and precomputed decay/beta.
// 4 dv rows per TG share Q/K across 4 simdgroups (head_dim <= 128, head_dim % 4 == 0).
// Grid: (v_heads, ceil(head_dim / 4), 1), Threadgroup: (32, 4, 1).
kernel void qwen4_gdn_recurrent_fp32_prenorm_vec4(
    device const ushort* qkv [[buffer(0)]],
    device const float* decay_in [[buffer(1)]],
    device const float* beta_in [[buffer(2)]],
    device float* state [[buffer(3)]],
    device ushort* out_y [[buffer(4)]],
    constant MslQwen4GdnRecParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint vh = tg_id.x;
    uint dv = tg_id.y * 4u + simd_id;
    if (vh >= p.v_heads || dv >= p.head_dim || p.head_dim > 128u || (p.head_dim & 3u) != 0u) {
        return;
    }

    uint ratio = max(p.v_heads / max(p.qk_heads, 1u), 1u);
    uint qkh = (p.tiled_heads != 0u) ? (vh % max(p.qk_heads, 1u)) : (vh / ratio);
    uint d_tot = (2u * p.qk_heads + p.v_heads) * p.head_dim;
    uint q_off = qkh * p.head_dim;
    uint k_off = p.qk_heads * p.head_dim + qkh * p.head_dim;
    uint v_off = 2u * p.qk_heads * p.head_dim + vh * p.head_dim + dv;
    uint n4 = p.head_dim >> 2;

    device float4* state4 = reinterpret_cast<device float4*>(state);
    ulong st_row4 = (ulong(vh) * ulong(p.head_dim) + ulong(dv)) * ulong(n4);
    float4 s_reg = (lane < n4) ? state4[st_row4 + ulong(lane)] : float4(0.0f);

    for (uint t = 0u; t < p.t_count; ++t) {
        ulong tv = ulong(t) * ulong(p.v_heads) + ulong(vh);
        float decay = decay_in[tv];
        float beta = beta_in[tv];
        ulong t_base = ulong(t) * ulong(d_tot);

        float4 q_loc = float4(0.0f);
        float4 k_loc = float4(0.0f);
        if (lane < n4) {
            device const ushort4* q4 = reinterpret_cast<device const ushort4*>(qkv + t_base + ulong(q_off));
            device const ushort4* k4 = reinterpret_cast<device const ushort4*>(qkv + t_base + ulong(k_off));
            q_loc = bf16x4_to_f32x4(q4[lane]);
            k_loc = bf16x4_to_f32x4(k4[lane]);
        }
        s_reg *= decay;
        float sk = simd_sum(dot(s_reg, k_loc));
        float v_val = bf16_to_f32(qkv[t_base + ulong(v_off)]);
        float delta = (v_val - sk) * beta;
        s_reg = fma(k_loc, float4(delta), s_reg);
        float o = simd_sum(dot(s_reg, q_loc));
        if (lane == 0u) {
            out_y[tv * ulong(p.head_dim) + ulong(dv)] = f32_to_bf16(o);
        }
    }

    if (p.write_in_place != 0u && lane < n4) {
        state4[st_row4 + ulong(lane)] = s_reg;
    }
}

// Tree-mode verify conv1d + SiLU over T <= 16 nodes using parent_idx[16] (-1 = committed conv_state).
// Saves raw pre-conv qkv into ring_qkv_raw[t] without mutating conv_state.
// Grid: (ceil(d_tot / 256), 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gdn_tree_conv_verify_bf16(
    device ushort* qkv [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device const ushort* conv_state [[buffer(2)]],
    device ushort* ring_qkv_raw [[buffer(3)]],
    constant MslQwen4TreeGdnParams& p [[buffer(4)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.d_tot || p.t_count == 0u) {
        return;
    }
    uint t_n = min(p.t_count, 16u);
    ulong w_off = ulong(d) * 4ul;
    float w0 = conv_w[w_off];
    float w1 = conv_w[w_off + 1ul];
    float w2 = conv_w[w_off + 2ul];
    float w3 = conv_w[w_off + 3ul];

    float base_h0 = bf16_to_f32(conv_state[d]);
    float base_h1 = bf16_to_f32(conv_state[ulong(p.d_tot) + ulong(d)]);
    float base_h2 = bf16_to_f32(conv_state[2ul * ulong(p.d_tot) + ulong(d)]);

    float raw_node[16];
    uint cap = max(p.ring_cap, 1u);
    for (uint t = 0u; t < t_n; ++t) {
        ulong td = ulong(t) * ulong(p.d_tot) + ulong(d);
        ushort raw_bits = qkv[td];
        uint slot = (p.ring_head + t) % cap;
        ring_qkv_raw[ulong(slot) * ulong(p.d_tot) + ulong(d)] = raw_bits;
        raw_node[t] = bf16_to_f32(raw_bits);
    }

    for (uint t = 0u; t < t_n; ++t) {
        float hist[3];
        int cur_p = p.parent_idx[t];
        int rem_base = 0;
        for (int step = 2; step >= 0; --step) {
            if (cur_p >= 0 && uint(cur_p) < t) {
                hist[uint(step)] = raw_node[uint(cur_p)];
                cur_p = p.parent_idx[uint(cur_p)];
            } else {
                rem_base = step + 1;
                break;
            }
        }
        if (rem_base == 3) {
            hist[0] = base_h0;
            hist[1] = base_h1;
            hist[2] = base_h2;
        } else if (rem_base == 2) {
            hist[0] = base_h1;
            hist[1] = base_h2;
        } else if (rem_base == 1) {
            hist[0] = base_h2;
        }
        float conv = w0 * hist[0] + w1 * hist[1] + w2 * hist[2] + w3 * raw_node[t];
        qkv[ulong(t) * ulong(p.d_tot) + ulong(d)] = f32_to_bf16(silu_f32(conv));
    }
}

// Tree-mode non-destructive GDN delta-rule verification over T <= 16 tree nodes (`parent_idx[16]`).
// Normalizes Q/K, writes decay/beta/qkv into ring buffers, computes exact ancestor-path WY outputs.
// Grid: (v_heads, ceil(head_dim / 4), 1), Threadgroup: (32, 4, 1).
kernel void qwen4_gdn_tree_verify_fp32(
    device const ushort* qkv [[buffer(0)]],
    device const ushort* a_in [[buffer(1)]],
    device const ushort* b_in [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device const float* state [[buffer(5)]],
    device ushort* out_y [[buffer(6)]],
    device ushort* ring_qkv [[buffer(7)]],
    device float* ring_decay [[buffer(8)]],
    device float* ring_beta [[buffer(9)]],
    constant MslQwen4TreeGdnParams& p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup ushort shm_q[16u * 128u];
    threadgroup ushort shm_k[16u * 128u];
    threadgroup float kk_mat[16u * 16u];
    threadgroup float qk_mat[16u * 16u];
    threadgroup float decay_tg[16u];
    threadgroup float beta_tg[16u];

    uint vh = tg_id.x;
    uint dv = tg_id.y * 4u + simd_id;
    uint t_n = min(p.t_count, 16u);
    if (vh >= p.v_heads || p.head_dim > 128u || t_n == 0u) {
        return;
    }

    uint ratio = max(p.v_heads / max(p.qk_heads, 1u), 1u);
    uint qkh = (p.tiled_heads != 0u) ? (vh % max(p.qk_heads, 1u)) : (vh / ratio);
    uint q_off = qkh * p.head_dim;
    uint k_off = p.qk_heads * p.head_dim + qkh * p.head_dim;
    uint v_off = 2u * p.qk_heads * p.head_dim + vh * p.head_dim + dv;
    bool qk_ring_writer = (tg_id.y == 0u) && ((p.tiled_heads != 0u) ? (vh < p.qk_heads) : ((vh % ratio) == 0u));

    if (tid < t_n) {
        float dt_b = dt_bias[vh];
        float neg_exp_a = -exp(clamp(a_log[vh], -40.0f, 40.0f));
        float a_v = bf16_to_f32(a_in[ulong(tid) * ulong(p.v_heads) + ulong(vh)]) + dt_b;
        float sp = (a_v > 20.0f) ? a_v : log(1.0f + exp(max(a_v, -80.0f)));
        float dec = exp(max(neg_exp_a * sp, -80.0f));
        float b_v = bf16_to_f32(b_in[ulong(tid) * ulong(p.v_heads) + ulong(vh)]);
        float bet = sigmoid_clamped_f32(b_v);
        decay_tg[tid] = dec;
        beta_tg[tid] = bet;
        if (tg_id.y == 0u) {
            uint slot = (p.ring_head + tid) % max(p.ring_cap, 1u);
            ring_decay[ulong(slot) * ulong(p.v_heads) + ulong(vh)] = dec;
            ring_beta[ulong(slot) * ulong(p.v_heads) + ulong(vh)] = bet;
        }
    }

    float q_scale = rsqrt(float(p.head_dim));
    for (uint t = simd_id; t < t_n; t += 4u) {
        ulong t_base = ulong(t) * ulong(p.d_tot);
        uint slot = (p.ring_head + t) % max(p.ring_cap, 1u);
        ulong slot_base = ulong(slot) * ulong(p.d_tot);
        float q_loc[4];
        float k_loc[4];
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            uint dk = lane + c * 32u;
            if (dk < p.head_dim) {
                float qv = bf16_to_f32(qkv[t_base + ulong(q_off + dk)]);
                float kv = bf16_to_f32(qkv[t_base + ulong(k_off + dk)]);
                q_loc[c] = qv;
                k_loc[c] = kv;
                q_sq += qv * qv;
                k_sq += kv * kv;
            } else {
                q_loc[c] = 0.0f;
                k_loc[c] = 0.0f;
            }
        }
        float inv_q = rsqrt(simd_sum(q_sq) + 1e-6f) * q_scale;
        float inv_k = rsqrt(simd_sum(k_sq) + 1e-6f);
        for (uint c = 0u; c < 4u; ++c) {
            uint dk = lane + c * 32u;
            if (dk < p.head_dim) {
                ushort qb = f32_to_bf16(q_loc[c] * inv_q);
                ushort kb = f32_to_bf16(k_loc[c] * inv_k);
                shm_q[t * 128u + dk] = qb;
                shm_k[t * 128u + dk] = kb;
                if (qk_ring_writer) {
                    ring_qkv[slot_base + ulong(q_off + dk)] = qb;
                    ring_qkv[slot_base + ulong(k_off + dk)] = kb;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_pairs = t_n * t_n;
    for (uint pair = simd_id; pair < n_pairs; pair += 4u) {
        uint t = pair / t_n;
        uint i = pair % t_n;
        if (i <= t) {
            float d_kk = 0.0f;
            float d_qk = 0.0f;
            for (uint c = 0u; c < 4u; ++c) {
                uint dk = lane + c * 32u;
                if (dk < p.head_dim) {
                    float ki = bf16_to_f32(shm_k[i * 128u + dk]);
                    float kt = bf16_to_f32(shm_k[t * 128u + dk]);
                    float qt = bf16_to_f32(shm_q[t * 128u + dk]);
                    d_kk += kt * ki;
                    d_qk += qt * ki;
                }
            }
            float s_kk = simd_sum(d_kk);
            float s_qk = simd_sum(d_qk);
            if (lane == 0u) {
                kk_mat[t * 16u + i] = s_kk;
                qk_mat[t * 16u + i] = s_qk;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (dv >= p.head_dim) {
        return;
    }

    ulong st_row = (ulong(vh) * ulong(p.head_dim) + ulong(dv)) * ulong(p.head_dim);
    float s_reg[4];
    for (uint c = 0u; c < 4u; ++c) {
        uint dk = lane + c * 32u;
        s_reg[c] = (dk < p.head_dim) ? state[st_row + ulong(dk)] : 0.0f;
    }

    float s0_k[16];
    float s0_q[16];
    for (uint t = 0u; t < t_n; ++t) {
        float sk = 0.0f;
        float sq = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            uint dk = lane + c * 32u;
            if (dk < p.head_dim) {
                sk += s_reg[c] * bf16_to_f32(shm_k[t * 128u + dk]);
                sq += s_reg[c] * bf16_to_f32(shm_q[t * 128u + dk]);
            }
        }
        s0_k[t] = simd_sum(sk);
        s0_q[t] = simd_sum(sq);
    }

    if (lane == 0u) {
        float deltas[16];
        for (uint t = 0u; t < t_n; ++t) {
            uint anc[16];
            uint n_anc = 0u;
            int cur_p = p.parent_idx[t];
            while (cur_p >= 0 && uint(cur_p) < t && n_anc < 16u) {
                anc[n_anc] = uint(cur_p);
                n_anc += 1u;
                cur_p = p.parent_idx[uint(cur_p)];
            }

            float g_acc = decay_tg[t];
            float p_acc = decay_tg[t];
            float sk_t = 0.0f;
            float o_acc = 0.0f;
            for (uint r = 0u; r < n_anc; ++r) {
                uint a_idx = anc[r];
                sk_t += p_acc * deltas[a_idx] * kk_mat[t * 16u + a_idx];
                o_acc += p_acc * deltas[a_idx] * qk_mat[t * 16u + a_idx];
                g_acc *= decay_tg[a_idx];
                p_acc *= decay_tg[a_idx];
            }
            sk_t += g_acc * s0_k[t];

            ulong t_base = ulong(t) * ulong(p.d_tot);
            ushort vb = qkv[t_base + ulong(v_off)];
            uint slot = (p.ring_head + t) % max(p.ring_cap, 1u);
            ring_qkv[ulong(slot) * ulong(p.d_tot) + ulong(v_off)] = vb;

            float v_val = bf16_to_f32(vb);
            float d_t = (v_val - sk_t) * beta_tg[t];
            deltas[t] = d_t;

            float o_t = g_acc * s0_q[t] + qk_mat[t * 16u + t] * d_t + o_acc;
            out_y[(ulong(t) * ulong(p.v_heads) + ulong(vh)) * ulong(p.head_dim) + ulong(dv)] =
                f32_to_bf16(o_t);
        }
    }
}

// Tree-mode GPU state commit kernel: advances s_state in-place along `commit_nodes[0..commit_len]`.
// Grid: (v_heads, ceil(head_dim / 4), 1), Threadgroup: (32, 4, 1).
kernel void qwen4_gdn_tree_commit_fp32(
    device const ushort* ring_qkv [[buffer(0)]],
    device const float* ring_decay [[buffer(1)]],
    device const float* ring_beta [[buffer(2)]],
    device float* state [[buffer(3)]],
    constant MslQwen4TreeGdnParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint vh = tg_id.x;
    uint dv = tg_id.y * 4u + simd_id;
    uint c_len = min(p.commit_len, 16u);
    if (vh >= p.v_heads || dv >= p.head_dim || c_len == 0u || p.head_dim > 128u || (p.head_dim & 3u) != 0u) {
        return;
    }

    uint ratio = max(p.v_heads / max(p.qk_heads, 1u), 1u);
    uint qkh = (p.tiled_heads != 0u) ? (vh % max(p.qk_heads, 1u)) : (vh / ratio);
    uint k_off = p.qk_heads * p.head_dim + qkh * p.head_dim;
    uint v_off = 2u * p.qk_heads * p.head_dim + vh * p.head_dim + dv;
    uint n4 = p.head_dim >> 2;

    device float4* state4 = reinterpret_cast<device float4*>(state);
    ulong st_row4 = (ulong(vh) * ulong(p.head_dim) + ulong(dv)) * ulong(n4);
    float4 s_reg = (lane < n4) ? state4[st_row4 + ulong(lane)] : float4(0.0f);

    uint cap = max(p.ring_cap, 1u);
    for (uint s = 0u; s < c_len; ++s) {
        uint node = p.commit_nodes[s];
        uint slot = (p.ring_head + node) % cap;
        ulong sv = ulong(slot) * ulong(p.v_heads) + ulong(vh);
        float decay = ring_decay[sv];
        float beta = ring_beta[sv];
        ulong s_base = ulong(slot) * ulong(p.d_tot);
        float4 k_loc = float4(0.0f);
        if (lane < n4) {
            device const ushort4* k4 = reinterpret_cast<device const ushort4*>(ring_qkv + s_base + ulong(k_off));
            k_loc = bf16x4_to_f32x4(k4[lane]);
        }
        s_reg *= decay;
        float sk = simd_sum(dot(s_reg, k_loc));
        float v_val = bf16_to_f32(ring_qkv[s_base + ulong(v_off)]);
        float delta = (v_val - sk) * beta;
        s_reg = fma(k_loc, float4(delta), s_reg);
    }

    if (lane < n4) {
        state4[st_row4 + ulong(lane)] = s_reg;
    }
}

// Tree-mode GPU conv1d commit: shifts conv_state[3, d_tot] along `commit_nodes[0..commit_len]`.
// Grid: (ceil(d_tot / 256), 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gdn_tree_conv_commit_bf16(
    device const ushort* ring_qkv_raw [[buffer(0)]],
    device ushort* conv_state [[buffer(1)]],
    constant MslQwen4TreeGdnParams& p [[buffer(2)]],
    uint d [[thread_position_in_grid]]
) {
    uint c_len = min(p.commit_len, 16u);
    if (d >= p.d_tot || c_len == 0u) {
        return;
    }
    ushort h0 = conv_state[d];
    ushort h1 = conv_state[ulong(p.d_tot) + ulong(d)];
    ushort h2 = conv_state[2ul * ulong(p.d_tot) + ulong(d)];
    uint cap = max(p.ring_cap, 1u);
    for (uint s = 0u; s < c_len; ++s) {
        uint slot = (p.ring_head + p.commit_nodes[s]) % cap;
        ushort cur = ring_qkv_raw[ulong(slot) * ulong(p.d_tot) + ulong(d)];
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
    conv_state[d] = h0;
    conv_state[ulong(p.d_tot) + ulong(d)] = h1;
    conv_state[2ul * ulong(p.d_tot) + ulong(d)] = h2;
}

// Tree-mode PLE dilated depthwise conv (dilation 3, kernel 4 over 9-frame ring) without mutating conv_state.
// Grid: (ceil(sh_dim / 256), 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_ple_tree_dilated_conv_inject(
    device ushort* r [[buffer(0)]],
    device const ushort* u_in [[buffer(1)]],
    device const ushort* c_in [[buffer(2)]],
    device const float* conv_w [[buffer(3)]],
    device const ushort* conv_state [[buffer(4)]],
    device ushort* out_c_ring [[buffer(5)]],
    constant MslQwen4TreePleConvParams& p [[buffer(6)]],
    uint d [[thread_position_in_grid]]
) {
    uint t_n = min(p.t_count, 16u);
    if (d >= p.sh_dim || t_n == 0u) {
        return;
    }
    ulong w_off = ulong(d) * 4ul;
    float w0 = conv_w[w_off];
    float w1 = conv_w[w_off + 1ul];
    float w2 = conv_w[w_off + 2ul];
    float w3 = conv_w[w_off + 3ul];

    float base_h[9];
    for (uint f = 0u; f < 9u; ++f) {
        base_h[f] = bf16_to_f32(conv_state[ulong(f) * ulong(p.sh_dim) + ulong(d)]);
    }

    float c_node[16];
    for (uint t = 0u; t < t_n; ++t) {
        ulong idx = ulong(t) * ulong(p.sh_dim) + ulong(d);
        ushort cb = c_in[idx];
        out_c_ring[idx] = cb;
        c_node[t] = bf16_to_f32(cb);
    }

    for (uint t = 0u; t < t_n; ++t) {
        float prev9[9];
        int cur_p = p.parent_idx[t];
        int rem_base = 0;
        for (int step = 8; step >= 0; --step) {
            if (cur_p >= 0 && uint(cur_p) < t) {
                prev9[uint(step)] = c_node[uint(cur_p)];
                cur_p = p.parent_idx[uint(cur_p)];
            } else {
                rem_base = step + 1;
                break;
            }
        }
        for (int k = 0; k < rem_base; ++k) {
            int src_f = 9 - rem_base + k;
            prev9[uint(k)] = base_h[uint(src_f)];
        }
        ulong idx = ulong(t) * ulong(p.sh_dim) + ulong(d);
        float conv = w0 * prev9[0] + w1 * prev9[3] + w2 * prev9[6] + w3 * c_node[t];
        float r_new = bf16_to_f32(r[idx]) + bf16_to_f32(u_in[idx]) + silu_f32(conv);
        r[idx] = f32_to_bf16(r_new);
    }
}

// Tree-mode PLE dilated conv ring commit along `commit_nodes[0..commit_len]`.
// Grid: (ceil(sh_dim / 256), 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_ple_tree_conv_commit(
    device const ushort* c_ring [[buffer(0)]],
    device ushort* conv_state [[buffer(1)]],
    constant MslQwen4TreePleConvParams& p [[buffer(2)]],
    uint d [[thread_position_in_grid]]
) {
    uint c_len = min(p.commit_len, 16u);
    if (d >= p.sh_dim || c_len == 0u) {
        return;
    }
    ushort h[9];
    for (uint f = 0u; f < 9u; ++f) {
        h[f] = conv_state[ulong(f) * ulong(p.sh_dim) + ulong(d)];
    }
    for (uint s = 0u; s < c_len; ++s) {
        uint node = p.commit_nodes[s];
        for (uint f = 0u; f < 8u; ++f) {
            h[f] = h[f + 1u];
        }
        h[8] = c_ring[ulong(node) * ulong(p.sh_dim) + ulong(d)];
    }
    for (uint f = 0u; f < 9u; ++f) {
        conv_state[ulong(f) * ulong(p.sh_dim) + ulong(d)] = h[f];
    }
}

// Tree-mode QSA prep: applies NeoX RoPE at `start_pos + tree_depth[t_idx]` while storing KV at `start_pos + t_idx`.
// Grid: (n_q + 2 * n_kv + n_idx + 1, t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_qsa_tree_qk_norm_rope_kv_append(
    device const ushort* q_gate [[buffer(0)]],
    device const ushort* k_in [[buffer(1)]],
    device const ushort* v_in [[buffer(2)]],
    device const ushort* iqk_in [[buffer(3)]],
    device const float* q_norm [[buffer(4)]],
    device const float* k_norm [[buffer(5)]],
    device const float* iq_norm [[buffer(6)]],
    device const float* rope_inv_freq [[buffer(7)]],
    device ushort* out_q [[buffer(8)]],
    device ushort* out_gate [[buffer(9)]],
    device uchar* kv_cache_k [[buffer(10)]],
    device uchar* kv_cache_v [[buffer(11)]],
    device float* kv_scale_k [[buffer(12)]],
    device float* kv_scale_v [[buffer(13)]],
    device ushort* out_iq [[buffer(14)]],
    device ushort* raw_ik_cache [[buffer(15)]],
    constant MslQwen4TreeQsaPrepParams& p [[buffer(16)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sv[256];
    threadgroup float sm[8];

    uint blk = tg_id.x;
    uint t_idx = tg_id.y;
    if (t_idx >= min(p.t_count, 16u)) {
        return;
    }
    uint rope_pos = p.start_pos + p.tree_depth[t_idx];
    uint kv_slot = p.start_pos + t_idx;
    uint cut_q = p.n_q;
    uint cut_k = cut_q + p.n_kv;
    uint cut_v = cut_k + p.n_kv;
    uint cut_iq = cut_v + p.n_idx;

    if (blk < cut_q) {
        float qf = 0.0f;
        float qn = 0.0f;
        ulong o_idx = (ulong(t_idx) * ulong(p.n_q) + ulong(blk)) * ulong(p.head_dim) + ulong(tid);
        if (tid < p.head_dim) {
            ulong base_in = (ulong(t_idx) * ulong(p.n_q) + ulong(blk)) * ulong(p.head_dim * 2u);
            ushort qr = q_gate[base_in + ulong(tid)];
            ushort gr = q_gate[base_in + ulong(p.head_dim + tid)];
            out_gate[o_idx] = gr;
            qf = bf16_to_f32(qr);
            qn = q_norm[tid];
        }
        qsa_cta_norm_and_neox_rope(
            qf, qn, p.eps,
            tid, simd_id, lane, rope_pos, p.head_dim, p.rotary_dim, rope_inv_freq, sv, sm
        );
        if (tid < p.head_dim) {
            out_q[o_idx] = f32_to_bf16(sv[tid]);
        }
        return;
    }

    if (blk < cut_k) {
        uint kh = blk - cut_q;
        float kf = 0.0f;
        float kn = 0.0f;
        if (tid < p.head_dim) {
            ulong in_idx = (ulong(t_idx) * ulong(p.n_kv) + ulong(kh)) * ulong(p.head_dim) + ulong(tid);
            kf = bf16_to_f32(k_in[in_idx]);
            kn = k_norm[tid];
        }
        qsa_cta_norm_and_neox_rope(
            kf, kn, p.eps,
            tid, simd_id, lane, rope_pos, p.head_dim, p.rotary_dim, rope_inv_freq, sv, sm
        );
        float kval = (tid < p.head_dim) ? sv[tid] : 0.0f;
        qsa_store_kv_head(
            kval, kv_slot, kh, p.n_kv, p.head_dim, p.kv_is_int8,
            tid, simd_id, lane, sm, kv_cache_k, kv_scale_k
        );
        return;
    }

    if (blk < cut_v) {
        uint vh = blk - cut_k;
        float vf = 0.0f;
        if (tid < p.head_dim) {
            ulong in_idx = (ulong(t_idx) * ulong(p.n_kv) + ulong(vh)) * ulong(p.head_dim) + ulong(tid);
            vf = bf16_to_f32(v_in[in_idx]);
        }
        qsa_store_kv_head(
            vf, kv_slot, vh, p.n_kv, p.head_dim, p.kv_is_int8,
            tid, simd_id, lane, sm, kv_cache_v, kv_scale_v
        );
        return;
    }

    if (blk < cut_iq) {
        uint ih = blk - cut_v;
        uint stride_iqk = (p.n_idx + 1u) * p.idx_head_dim;
        float iv = 0.0f;
        float nw = 0.0f;
        if (tid < p.idx_head_dim) {
            ulong row_in = ulong(t_idx) * ulong(stride_iqk) + ulong(ih) * ulong(p.idx_head_dim) + ulong(tid);
            iv = bf16_to_f32(iqk_in[row_in]);
            nw = iq_norm[tid];
        }
        qsa_cta_norm_and_neox_rope(
            iv, nw, p.eps,
            tid, simd_id, lane, rope_pos, p.idx_head_dim, p.rotary_dim, rope_inv_freq, sv, sm
        );
        if (tid < p.idx_head_dim) {
            ulong o_idx = (ulong(t_idx) * ulong(p.n_idx) + ulong(ih)) * ulong(p.idx_head_dim) + ulong(tid);
            out_iq[o_idx] = f32_to_bf16(sv[tid]);
        }
        return;
    }

    if (blk == cut_iq && tid < p.idx_head_dim) {
        uint stride_iqk = (p.n_idx + 1u) * p.idx_head_dim;
        ulong src_i = ulong(t_idx) * ulong(stride_iqk) + ulong(p.n_idx) * ulong(p.idx_head_dim) + ulong(tid);
        ulong dst_i = ulong(kv_slot) * ulong(p.idx_head_dim) + ulong(tid);
        raw_ik_cache[dst_i] = iqk_in[src_i];
    }
}

// Tree-mode QSA prefix indexer scoring over committed blocks [0 .. start_pos / 4].
// Grid: (ceil(max(start_pos >> 2, 1) / 4), t_count, 1), Threadgroup: (128, 1, 1).
kernel void qwen4_qsa_tree_indexer_score(
    device const ushort* pooled_k [[buffer(0)]],
    device const ushort* iq [[buffer(1)]],
    device float* out_scores [[buffer(2)]],
    constant MslQwen4QsaIdxParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t_idx = tg_id.y;
    uint num_blocks = p.start_pos >> 2;
    uint b = tg_id.x * 4u + simd_id;
    if (t_idx >= p.t_count || b >= num_blocks || num_blocks <= p.budget_blocks) {
        return;
    }
    float k_chunk[4];
    for (uint c = 0u; c < 4u; ++c) {
        uint d = lane + c * 32u;
        k_chunk[c] = (d < p.idx_head_dim)
            ? bf16_to_f32(pooled_k[ulong(b) * ulong(p.idx_head_dim) + ulong(d)])
            : 0.0f;
    }
    float score = 0.0f;
    for (uint h = 0u; h < p.n_idx; ++h) {
        ulong q_base = (ulong(t_idx) * ulong(p.n_idx) + ulong(h)) * ulong(p.idx_head_dim);
        float dot_v = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            uint d = lane + c * 32u;
            if (d < p.idx_head_dim) {
                dot_v += bf16_to_f32(iq[q_base + ulong(d)]) * k_chunk[c];
            }
        }
        score += max(simd_sum(dot_v), 0.0f);
    }
    score *= 0.088388348f;
    if (lane == 0u) {
        out_scores[ulong(t_idx) * ulong(p.max_blocks) + ulong(b)] = (score <= 0.0f) ? 0.0f : score;
    }
}

// Tree-mode QSA top-budget_blocks selection over committed prefix blocks [0 .. start_pos / 4].
// Grid: (t_count, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_qsa_tree_indexer_top512(
    device const float* scores [[buffer(0)]],
    device uint* out_sel [[buffer(1)]],
    device uint* out_count [[buffer(2)]],
    constant MslQwen4QsaTopkParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]]
) {
    threadgroup atomic_uint bins[16];
    threadgroup uint prefix_rem[2];
    threadgroup atomic_uint write_cnt;

    if (t_idx >= p.t_count) {
        return;
    }
    uint num_blocks = p.start_pos >> 2;
    ulong sel_base = ulong(t_idx) * ulong(p.budget_blocks);
    if (num_blocks <= p.budget_blocks) {
        if (tid == 0u) {
            out_count[t_idx] = num_blocks;
        }
        for (uint b = tid; b < num_blocks; b += 256u) {
            out_sel[sel_base + ulong(b)] = b;
        }
        return;
    }

    ulong sc_base = ulong(t_idx) * ulong(p.max_blocks);
    uint prefix_val = 0u;
    uint rem_k = p.budget_blocks;
    for (int shift = 28; shift >= 0; shift -= 4) {
        if (tid < 16u) {
            atomic_store_explicit(&bins[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint u_shift = uint(shift);
        uint upper_shift = u_shift + 4u;
        for (uint b = tid; b < num_blocks; b += 256u) {
            uint key = as_type<uint>(scores[sc_base + ulong(b)]);
            bool match = (shift == 28) ? true : ((key >> upper_shift) == prefix_val);
            if (match) {
                uint nib = (key >> u_shift) & 15u;
                atomic_fetch_add_explicit(&bins[nib], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint cur_rem = rem_k;
            uint win_nb = 0u;
            for (int nb = 15; nb >= 0; --nb) {
                uint bcnt = atomic_load_explicit(&bins[uint(nb)], memory_order_relaxed);
                if (cur_rem > bcnt && nb > 0) {
                    cur_rem -= bcnt;
                } else {
                    win_nb = uint(nb);
                    break;
                }
            }
            prefix_rem[0] = (prefix_val << 4) | win_nb;
            prefix_rem[1] = cur_rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix_val = prefix_rem[0];
        rem_k = prefix_rem[1];
    }

    uint thresh = prefix_val;
    if (tid == 0u) {
        atomic_store_explicit(&write_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < num_blocks; b += 256u) {
        uint key = as_type<uint>(scores[sc_base + ulong(b)]);
        if (key > thresh) {
            uint slot = atomic_fetch_add_explicit(&write_cnt, 1u, memory_order_relaxed);
            if (slot < p.budget_blocks) {
                out_sel[sel_base + ulong(slot)] = b;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint cur_cnt = atomic_load_explicit(&write_cnt, memory_order_relaxed);
        for (uint b = 0u; b < num_blocks && cur_cnt < p.budget_blocks; ++b) {
            uint key = as_type<uint>(scores[sc_base + ulong(b)]);
            if (key == thresh) {
                out_sel[sel_base + ulong(cur_cnt)] = b;
                cur_cnt += 1u;
            }
        }
        out_count[t_idx] = p.budget_blocks;
    }
}

// Tree-mode Split-K QSA sparse GQA attention: attends committed prefix [0..start_pos] plus
// ancestor-masked candidate tree nodes [start_pos .. start_pos + t_count] via tree_mask[16].
// Grid: (num_splits, n_q, t_count), Threadgroup: (256, 1, 1).
kernel void qwen4_qsa_attention_tree_splitk(
    device const ushort* q [[buffer(0)]],
    device const uchar* kv_k [[buffer(1)]],
    device const uchar* kv_v [[buffer(2)]],
    device const float* kv_scale_k [[buffer(3)]],
    device const float* kv_scale_v [[buffer(4)]],
    device const uint* sel_blocks [[buffer(5)]],
    device const uint* sel_counts [[buffer(6)]],
    device float* out_o [[buffer(7)]],
    device float* out_m [[buffer(8)]],
    device float* out_l [[buffer(9)]],
    constant MslQwen4TreeQsaAttnParams& p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    threadgroup float s_dot;

    uint split = tg_id.x;
    uint qh = tg_id.y;
    uint t_idx = tg_id.z;
    uint t_n = min(p.t_count, 16u);
    if (t_idx >= t_n || qh >= p.n_q || split >= p.num_splits) {
        return;
    }

    uint prefix_blocks = p.start_pos >> 2;
    uint tail_start = prefix_blocks << 2;
    uint prefix_tail = p.start_pos - tail_start;
    uint q_per_kv = max(p.n_q / max(p.n_kv, 1u), 1u);
    uint kvh = qh / q_per_kv;

    bool d_active = tid < p.head_dim;
    ulong q_off = (ulong(t_idx) * ulong(p.n_q) + ulong(qh)) * ulong(p.head_dim) + ulong(tid);
    float q_f = d_active ? bf16_to_f32(q[q_off]) : 0.0f;

    bool is_sparse = prefix_blocks > p.budget_blocks;
    uint sel_cnt = is_sparse ? sel_counts[t_idx] : prefix_blocks;
    uint block_tokens = sel_cnt << 2;
    uint n_prefix_vis = block_tokens + prefix_tail;
    uint n_total_vis = n_prefix_vis + t_n;
    ulong sel_row = ulong(t_idx) * ulong(p.budget_blocks);
    uint t_mask = p.tree_mask[t_idx];

    float m_cur = NEG_INF_SENTINEL;
    float l_cur = 0.0f;
    float o_acc = 0.0f;

    for (uint vis = split; vis < n_total_vis; vis += p.num_splits) {
        uint kv_pos;
        if (vis >= n_prefix_vis) {
            uint rel = vis - n_prefix_vis;
            if (((t_mask >> rel) & 1u) == 0u) {
                continue;
            }
            kv_pos = p.start_pos + rel;
        } else if (vis >= block_tokens) {
            kv_pos = tail_start + (vis - block_tokens);
        } else {
            uint blk_i = vis >> 2;
            uint sub_i = vis & 3u;
            uint phys_blk = is_sparse ? sel_blocks[sel_row + ulong(blk_i)] : blk_i;
            kv_pos = (phys_blk << 2) + sub_i;
        }

        ulong kv_head_idx = ulong(kv_pos) * ulong(p.n_kv) + ulong(kvh);
        ulong kv_el = kv_head_idx * ulong(p.head_dim) + ulong(tid);
        float k_f = 0.0f;
        float v_f = 0.0f;
        if (d_active) {
            if (p.kv_is_int8 != 0u) {
                device const char* k_i8 = reinterpret_cast<device const char*>(kv_k);
                device const char* v_i8 = reinterpret_cast<device const char*>(kv_v);
                k_f = float(int(k_i8[kv_el])) * kv_scale_k[kv_head_idx];
                v_f = float(int(v_i8[kv_el])) * kv_scale_v[kv_head_idx];
            } else {
                device const ushort* k_bf = reinterpret_cast<device const ushort*>(kv_k);
                device const ushort* v_bf = reinterpret_cast<device const ushort*>(kv_v);
                k_f = bf16_to_f32(k_bf[kv_el]);
                v_f = bf16_to_f32(v_bf[kv_el]);
            }
        }

        float tot_dot = block256_sum(q_f * k_f, tid, simd_id, lane, sm);
        if (tid == 0u) {
            s_dot = tot_dot * p.attn_scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s = s_dot;
        float m_next = max(m_cur, s);
        float alpha = (l_cur > 0.0f) ? exp(max(m_cur - m_next, -80.0f)) : 0.0f;
        float beta = exp(max(s - m_next, -80.0f));
        l_cur = l_cur * alpha + beta;
        o_acc = o_acc * alpha + beta * v_f;
        m_cur = m_next;
    }

    ulong split_slot = (ulong(t_idx) * ulong(p.n_q) + ulong(qh)) * ulong(p.num_splits) + ulong(split);
    if (d_active) {
        out_o[split_slot * ulong(p.head_dim) + ulong(tid)] = o_acc;
    }
    if (tid == 0u) {
        out_m[split_slot] = m_cur;
        out_l[split_slot] = l_cur;
    }
}

// Compacts winning branch KV slots `start_pos + commit_nodes[0..commit_len]` down to `start_pos + 0..commit_len`.
// Requires topological order `commit_nodes[s] >= s` so sequential in-place copy never overwrites unread data.
// Grid: (1, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_qsa_kv_tree_compact(
    device uchar* kv_k [[buffer(0)]],
    device uchar* kv_v [[buffer(1)]],
    device float* kv_scale_k [[buffer(2)]],
    device float* kv_scale_v [[buffer(3)]],
    device ushort* raw_ik [[buffer(4)]],
    constant MslQwen4TreeQsaCompactParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint c_len = min(p.commit_len, 16u);
    if (c_len == 0u) {
        return;
    }
    for (uint s = 0u; s < c_len; ++s) {
        uint src_pos = p.start_pos + p.commit_nodes[s];
        uint dst_pos = p.start_pos + s;
        if (src_pos != dst_pos) {
            for (uint kh = 0u; kh < p.n_kv; ++kh) {
                ulong src_hi = ulong(src_pos) * ulong(p.n_kv) + ulong(kh);
                ulong dst_hi = ulong(dst_pos) * ulong(p.n_kv) + ulong(kh);
                if (tid == 0u && p.kv_is_int8 != 0u) {
                    kv_scale_k[dst_hi] = kv_scale_k[src_hi];
                    kv_scale_v[dst_hi] = kv_scale_v[src_hi];
                }
                for (uint d = tid; d < p.head_dim; d += 256u) {
                    ulong src_el = src_hi * ulong(p.head_dim) + ulong(d);
                    ulong dst_el = dst_hi * ulong(p.head_dim) + ulong(d);
                    if (p.kv_is_int8 != 0u) {
                        kv_k[dst_el] = kv_k[src_el];
                        kv_v[dst_el] = kv_v[src_el];
                    } else {
                        device ushort* kb = reinterpret_cast<device ushort*>(kv_k);
                        device ushort* vb = reinterpret_cast<device ushort*>(kv_v);
                        kb[dst_el] = kb[src_el];
                        vb[dst_el] = vb[src_el];
                    }
                }
            }
            for (uint d = tid; d < p.idx_head_dim; d += 256u) {
                ulong src_ik = ulong(src_pos) * ulong(p.idx_head_dim) + ulong(d);
                ulong dst_ik = ulong(dst_pos) * ulong(p.idx_head_dim) + ulong(d);
                raw_ik[dst_ik] = raw_ik[src_ik];
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// MTP input prep: RMSNorm embedding (`enorm`) + grouped RMSNorm across `s_streams` target residual streams (`hnorm`)
// collapsed via stream mean into `[2 * h_dim]` concatenated `[e_norm, h_norm]` (matching `eh_proj` & `[fc_emb, fc_hid]`).
// Grid: (t_count, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_mtp_norm_collapse_bf16(
    device const uint* tok_ids [[buffer(0)]],
    device const ushort* embed [[buffer(1)]],
    device const ushort* r_hidden [[buffer(2)]],
    device const float* enorm [[buffer(3)]],
    device const float* hnorm [[buffer(4)]],
    device ushort* out_eh [[buffer(5)]],
    constant MslQwen4MtpPrepParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    if (t_idx >= p.t_count) {
        return;
    }
    uint tok = tok_ids[t_idx];
    ulong emb_base = ulong(tok) * ulong(p.h_dim);
    ulong out_base = ulong(t_idx) * ulong(2u * p.h_dim);

    float e_sq = 0.0f;
    for (uint d = tid; d < p.h_dim; d += 256u) {
        float ev = bf16_to_f32(embed[emb_base + ulong(d)]);
        e_sq += ev * ev;
    }
    float inv_e = rsqrt(block256_sum(e_sq, tid, simd_id, lane, sm) / float(p.h_dim) + p.eps);
    for (uint d = tid; d < p.h_dim; d += 256u) {
        float ev = bf16_to_f32(embed[emb_base + ulong(d)]);
        out_eh[out_base + ulong(d)] = f32_to_bf16(ev * inv_e * (enorm[d] + p.add_one));
    }

    ulong r_t_base = ulong(t_idx) * ulong(p.s_streams) * ulong(p.h_dim);
    float inv_s[8];
    uint s_cap = min(p.s_streams, 8u);
    for (uint s = 0u; s < s_cap; ++s) {
        ulong s_off = r_t_base + ulong(s) * ulong(p.h_dim);
        float sq = 0.0f;
        for (uint d = tid; d < p.h_dim; d += 256u) {
            float v = bf16_to_f32(r_hidden[s_off + ulong(d)]);
            sq += v * v;
        }
        inv_s[s] = rsqrt(block256_sum(sq, tid, simd_id, lane, sm) / float(p.h_dim) + p.eps);
    }
    float inv_streams = 1.0f / float(max(s_cap, 1u));
    for (uint d = tid; d < p.h_dim; d += 256u) {
        float h_sum = 0.0f;
        for (uint s = 0u; s < s_cap; ++s) {
            ulong s_off = r_t_base + ulong(s) * ulong(p.h_dim);
            ulong w_off = ulong(s) * ulong(p.h_dim) + ulong(d);
            float v = bf16_to_f32(r_hidden[s_off + ulong(d)]);
            h_sum += v * inv_s[s] * (hnorm[w_off] + p.add_one);
        }
        out_eh[out_base + ulong(p.h_dim) + ulong(d)] = f32_to_bf16(h_sum * inv_streams);
    }
}

// Scatter layer attention-input tap [t_count, h_dim] into DFlash2 taps layout [t_count, n_taps, h_dim].
// Grid: (ceil(h_dim / 256), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_tap_scatter_bf16(
    device const ushort* x [[buffer(0)]],
    device ushort* taps_out [[buffer(1)]],
    constant MslQwen4TapScatterParams& p [[buffer(2)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint t = gid.y;
    uint d = gid.x * 256u + tid;
    if (t >= p.t_count || d >= p.h_dim) {
        return;
    }
    ulong dst = (ulong(t) * ulong(p.n_taps) + ulong(p.tap_idx)) * ulong(p.h_dim) + ulong(d);
    taps_out[dst] = x[ulong(t) * ulong(p.h_dim) + ulong(d)];
}

// High-occupancy T=1 HyperConn down-projection + SiLU + optional inject (BF16).
// Uses 4 simdgroups (128 threads) per output row so 260 rows launch 130 TGs across all cores.
// Grid: (ceil((lowrank + (with_inject ? s_streams : 0)) / 2), t_count, 1), TG: (256, 1, 1).
kernel void qwen4_gr_down_silu_inject_bf16_t1(
    device const ushort* xn [[buffer(0)]],
    device const ushort* down_w [[buffer(1)]],
    device const ushort* inj_w [[buffer(2)]],
    device ushort* out_r [[buffer(3)]],
    device float* out_inj [[buffer(4)]],
    constant MslQwen4GrDownParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    uint row_slot = tid >> 7;
    uint sub_simd = simd_id & 3u;
    uint row = tg_id.x * 2u + row_slot;
    uint t_idx = tg_id.y;
    uint tot_rows = p.lowrank + ((p.with_inject != 0u) ? p.s_streams : 0u);
    bool active = (t_idx < p.t_count) && (row < tot_rows);

    float acc = 0.0f;
    bool is_inj = row >= p.lowrank;
    uint sub_row = is_inj ? (row - p.lowrank) : row;
    if (active) {
        ulong x_base = ulong(t_idx) * ulong(p.sh_dim);
        ulong w_base = ulong(sub_row) * ulong(p.sh_dim);
        device const ushort* w_ptr = (is_inj ? inj_w : down_w) + w_base;
        uint my_lane = (sub_simd << 5) + lane;
        if ((p.sh_dim & 3u) == 0u) {
            device const ushort4* x4 = reinterpret_cast<device const ushort4*>(xn + x_base);
            device const ushort4* w4 = reinterpret_cast<device const ushort4*>(w_ptr);
            uint n4 = p.sh_dim >> 2;
            float4 acc4 = float4(0.0f);
            for (uint k4 = my_lane; k4 < n4; k4 += 128u) {
                acc4 = fma(bf16x4_to_f32x4(x4[k4]), bf16x4_to_f32x4(w4[k4]), acc4);
            }
            acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
        } else {
            for (uint d = my_lane; d < p.sh_dim; d += 128u) {
                acc += bf16_to_f32(xn[x_base + ulong(d)]) * bf16_to_f32(w_ptr[d]);
            }
        }
    }
    float psum = active ? simd_sum(acc) : 0.0f;
    if (lane == 0u) {
        sm[simd_id] = psum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active && sub_simd == 0u && lane == 0u) {
        uint sb = row_slot << 2;
        float total = sm[sb] + sm[sb + 1u] + sm[sb + 2u] + sm[sb + 3u];
        float scaled = total / float(p.s_streams);
        if (is_inj) {
            out_inj[ulong(t_idx) * ulong(p.s_streams) + ulong(sub_row)] =
                2.0f * sigmoid_clamped_f32(scaled);
        } else {
            out_r[ulong(t_idx) * ulong(p.lowrank) + ulong(row)] =
                f32_to_bf16(silu_f32(scaled));
        }
    }
}

// High-occupancy T=1 HyperConn down-projection + SiLU (FP8) + optional BF16 inject.
// Grid: (ceil((lowrank + (with_inject ? s_streams : 0)) / 2), t_count, 1), TG: (256, 1, 1).
kernel void qwen4_gr_down_silu_inject_fp8_t1(
    device const ushort* xn [[buffer(0)]],
    device const uchar* down_w [[buffer(1)]],
    device const float* down_scales [[buffer(2)]],
    device const ushort* inj_w [[buffer(3)]],
    device ushort* out_r [[buffer(4)]],
    device float* out_inj [[buffer(5)]],
    constant MslQwen4GrDownParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    uint row_slot = tid >> 7;
    uint sub_simd = simd_id & 3u;
    uint row = tg_id.x * 2u + row_slot;
    uint t_idx = tg_id.y;
    uint tot_rows = p.lowrank + ((p.with_inject != 0u) ? p.s_streams : 0u);
    bool active = (t_idx < p.t_count) && (row < tot_rows);

    float acc = 0.0f;
    bool is_inj = row >= p.lowrank;
    uint sub_row = is_inj ? (row - p.lowrank) : row;
    if (active) {
        ulong x_base = ulong(t_idx) * ulong(p.sh_dim);
        ulong w_base = ulong(sub_row) * ulong(p.sh_dim);
        uint my_lane = (sub_simd << 5) + lane;
        if (is_inj) {
            if ((p.sh_dim & 3u) == 0u) {
                device const ushort4* x4 = reinterpret_cast<device const ushort4*>(xn + x_base);
                device const ushort4* w4 = reinterpret_cast<device const ushort4*>(inj_w + w_base);
                uint n4 = p.sh_dim >> 2;
                float4 acc4 = float4(0.0f);
                for (uint k4 = my_lane; k4 < n4; k4 += 128u) {
                    acc4 = fma(bf16x4_to_f32x4(x4[k4]), bf16x4_to_f32x4(w4[k4]), acc4);
                }
                acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
            } else {
                for (uint d = my_lane; d < p.sh_dim; d += 128u) {
                    acc += bf16_to_f32(xn[x_base + ulong(d)]) * bf16_to_f32(inj_w[w_base + ulong(d)]);
                }
            }
        } else if ((p.sh_dim & 7u) == 0u) {
            device const ushort4* x4 = reinterpret_cast<device const ushort4*>(xn + x_base);
            device const uint2* w8 = reinterpret_cast<device const uint2*>(down_w + w_base);
            uint n8 = p.sh_dim >> 3;
            float4 acc4 = float4(0.0f);
            for (uint k8 = my_lane; k8 < n8; k8 += 128u) {
                uint2 pw = w8[k8];
                uint xk = k8 << 1;
                acc4 = fma(bf16x4_to_f32x4(x4[xk]), e4m3x4_to_f32x4(pw.x), acc4);
                acc4 = fma(bf16x4_to_f32x4(x4[xk + 1u]), e4m3x4_to_f32x4(pw.y), acc4);
            }
            acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
        } else {
            for (uint d = my_lane; d < p.sh_dim; d += 128u) {
                acc += bf16_to_f32(xn[x_base + ulong(d)]) * e4m3_to_f32(down_w[w_base + ulong(d)]);
            }
        }
    }
    float psum = active ? simd_sum(acc) : 0.0f;
    if (lane == 0u) {
        sm[simd_id] = psum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active && sub_simd == 0u && lane == 0u) {
        uint sb = row_slot << 2;
        float total = sm[sb] + sm[sb + 1u] + sm[sb + 2u] + sm[sb + 3u];
        if (is_inj) {
            float scaled = total / float(p.s_streams);
            out_inj[ulong(t_idx) * ulong(p.s_streams) + ulong(sub_row)] =
                2.0f * sigmoid_clamped_f32(scaled);
        } else {
            float scaled = (total * down_scales[row]) / float(p.s_streams);
            out_r[ulong(t_idx) * ulong(p.lowrank) + ulong(row)] =
                f32_to_bf16(silu_f32(scaled));
        }
    }
}

// Weight-shared multi-token HyperConn down-projection + SiLU + optional inject (BF16, T <= 16).
// Reads down_w/inj_w once across all p.t_count tokens instead of t_count times.
// Grid: (ceil((lowrank + (with_inject ? s_streams : 0)) / 2), 1, 1), TG: (256, 1, 1).
kernel void qwen4_gr_down_silu_inject_bf16_multi(
    device const ushort* xn [[buffer(0)]],
    device const ushort* down_w [[buffer(1)]],
    device const ushort* inj_w [[buffer(2)]],
    device ushort* out_r [[buffer(3)]],
    device float* out_inj [[buffer(4)]],
    constant MslQwen4GrDownParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    uint t_cnt = min(p.t_count, 16u);
    if (t_cnt == 0u) {
        return;
    }
    uint row_slot = tid >> 7;
    uint sub_simd = simd_id & 3u;
    uint row = tg_x * 2u + row_slot;
    uint tot_rows = p.lowrank + ((p.with_inject != 0u) ? p.s_streams : 0u);
    bool active = row < tot_rows;
    bool is_inj = row >= p.lowrank;
    uint sub_row = is_inj ? (row - p.lowrank) : row;

    float acc[16];
    for (uint t = 0u; t < 16u; ++t) {
        acc[t] = 0.0f;
    }
    if (active) {
        ulong w_base = ulong(sub_row) * ulong(p.sh_dim);
        device const ushort* w_ptr = (is_inj ? inj_w : down_w) + w_base;
        uint my_lane = (sub_simd << 5) + lane;
        if ((p.sh_dim & 3u) == 0u) {
            device const ushort4* w4 = reinterpret_cast<device const ushort4*>(w_ptr);
            uint n4 = p.sh_dim >> 2;
            for (uint k4 = my_lane; k4 < n4; k4 += 128u) {
                float4 fw = bf16x4_to_f32x4(w4[k4]);
                for (uint t = 0u; t < t_cnt; ++t) {
                    device const ushort4* xt4 =
                        reinterpret_cast<device const ushort4*>(xn + ulong(t) * ulong(p.sh_dim));
                    float4 fx = bf16x4_to_f32x4(xt4[k4]);
                    acc[t] += dot(fx, fw);
                }
            }
        } else {
            for (uint d = my_lane; d < p.sh_dim; d += 128u) {
                float fw = bf16_to_f32(w_ptr[d]);
                for (uint t = 0u; t < t_cnt; ++t) {
                    acc[t] += bf16_to_f32(xn[ulong(t) * ulong(p.sh_dim) + ulong(d)]) * fw;
                }
            }
        }
    }

    for (uint t = 0u; t < t_cnt; ++t) {
        float psum = active ? simd_sum(acc[t]) : 0.0f;
        if (lane == 0u) {
            sm[simd_id] = psum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active && sub_simd == 0u && lane == 0u) {
            uint sb = row_slot << 2;
            float total = sm[sb] + sm[sb + 1u] + sm[sb + 2u] + sm[sb + 3u];
            float scaled = total / float(p.s_streams);
            if (is_inj) {
                out_inj[ulong(t) * ulong(p.s_streams) + ulong(sub_row)] =
                    2.0f * sigmoid_clamped_f32(scaled);
            } else {
                out_r[ulong(t) * ulong(p.lowrank) + ulong(row)] =
                    f32_to_bf16(silu_f32(scaled));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Weight-shared multi-token HyperConn down-projection + SiLU (FP8) + optional BF16 inject (T <= 16).
// Grid: (ceil((lowrank + (with_inject ? s_streams : 0)) / 2), 1, 1), TG: (256, 1, 1).
kernel void qwen4_gr_down_silu_inject_fp8_multi(
    device const ushort* xn [[buffer(0)]],
    device const uchar* down_w [[buffer(1)]],
    device const float* down_scales [[buffer(2)]],
    device const ushort* inj_w [[buffer(3)]],
    device ushort* out_r [[buffer(4)]],
    device float* out_inj [[buffer(5)]],
    constant MslQwen4GrDownParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    uint t_cnt = min(p.t_count, 16u);
    if (t_cnt == 0u) {
        return;
    }
    uint row_slot = tid >> 7;
    uint sub_simd = simd_id & 3u;
    uint row = tg_x * 2u + row_slot;
    uint tot_rows = p.lowrank + ((p.with_inject != 0u) ? p.s_streams : 0u);
    bool active = row < tot_rows;
    bool is_inj = row >= p.lowrank;
    uint sub_row = is_inj ? (row - p.lowrank) : row;

    float acc[16];
    for (uint t = 0u; t < 16u; ++t) {
        acc[t] = 0.0f;
    }
    if (active) {
        ulong w_base = ulong(sub_row) * ulong(p.sh_dim);
        uint my_lane = (sub_simd << 5) + lane;
        if (is_inj) {
            if ((p.sh_dim & 3u) == 0u) {
                device const ushort4* w4 = reinterpret_cast<device const ushort4*>(inj_w + w_base);
                uint n4 = p.sh_dim >> 2;
                for (uint k4 = my_lane; k4 < n4; k4 += 128u) {
                    float4 fw = bf16x4_to_f32x4(w4[k4]);
                    for (uint t = 0u; t < t_cnt; ++t) {
                        device const ushort4* xt4 =
                            reinterpret_cast<device const ushort4*>(xn + ulong(t) * ulong(p.sh_dim));
                        float4 fx = bf16x4_to_f32x4(xt4[k4]);
                        acc[t] += dot(fx, fw);
                    }
                }
            } else {
                for (uint d = my_lane; d < p.sh_dim; d += 128u) {
                    float fw = bf16_to_f32(inj_w[w_base + ulong(d)]);
                    for (uint t = 0u; t < t_cnt; ++t) {
                        acc[t] += bf16_to_f32(xn[ulong(t) * ulong(p.sh_dim) + ulong(d)]) * fw;
                    }
                }
            }
        } else if ((p.sh_dim & 7u) == 0u) {
            device const uint2* w8 = reinterpret_cast<device const uint2*>(down_w + w_base);
            uint n8 = p.sh_dim >> 3;
            for (uint k8 = my_lane; k8 < n8; k8 += 128u) {
                uint2 pw = w8[k8];
                float4 fw0 = e4m3x4_to_f32x4(pw.x);
                float4 fw1 = e4m3x4_to_f32x4(pw.y);
                uint xk = k8 << 1;
                for (uint t = 0u; t < t_cnt; ++t) {
                    device const ushort4* xt4 =
                        reinterpret_cast<device const ushort4*>(xn + ulong(t) * ulong(p.sh_dim));
                    acc[t] += dot(bf16x4_to_f32x4(xt4[xk]), fw0)
                            + dot(bf16x4_to_f32x4(xt4[xk + 1u]), fw1);
                }
            }
        } else {
            for (uint d = my_lane; d < p.sh_dim; d += 128u) {
                float fw = e4m3_to_f32(down_w[w_base + ulong(d)]);
                for (uint t = 0u; t < t_cnt; ++t) {
                    acc[t] += bf16_to_f32(xn[ulong(t) * ulong(p.sh_dim) + ulong(d)]) * fw;
                }
            }
        }
    }

    float sc = (!is_inj && active) ? down_scales[row] : 1.0f;
    for (uint t = 0u; t < t_cnt; ++t) {
        float psum = active ? simd_sum(acc[t]) : 0.0f;
        if (lane == 0u) {
            sm[simd_id] = psum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active && sub_simd == 0u && lane == 0u) {
            uint sb = row_slot << 2;
            float total = sm[sb] + sm[sb + 1u] + sm[sb + 2u] + sm[sb + 3u];
            if (is_inj) {
                float scaled = total / float(p.s_streams);
                out_inj[ulong(t) * ulong(p.s_streams) + ulong(sub_row)] =
                    2.0f * sigmoid_clamped_f32(scaled);
            } else {
                float scaled = (total * sc) / float(p.s_streams);
                out_r[ulong(t) * ulong(p.lowrank) + ulong(row)] =
                    f32_to_bf16(silu_f32(scaled));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Weight-shared multi-token HyperConn up-projection + stream collapse (BF16, T <= 16).
// Grid: (ceil(h_dim / 8), 1, 1), TG: (256, 1, 1).
kernel void qwen4_gr_up_mix_reduce_bf16_multi(
    device const ushort* xn [[buffer(0)]],
    device const ushort* r_lat [[buffer(1)]],
    device const ushort* up_perm [[buffer(2)]],
    device ushort* out_x [[buffer(3)]],
    constant MslQwen4GrUpParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_r[4096];
    uint t_cnt = min(p.t_count, 16u);
    if (t_cnt == 0u) {
        return;
    }
    uint lr_cap = min(p.lowrank, 256u);
    for (uint t = 0u; t < t_cnt; ++t) {
        ulong r_base = ulong(t) * ulong(p.lowrank);
        for (uint lr = tid; lr < lr_cap; lr += 256u) {
            s_r[t * 256u + lr] = bf16_to_f32(r_lat[r_base + ulong(lr)]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tg_x * 8u + simd_id;
    if (d >= p.h_dim) {
        return;
    }
    float sum[16];
    for (uint t = 0u; t < 16u; ++t) {
        sum[t] = 0.0f;
    }
    bool vec4_ok = (lr_cap & 3u) == 0u && (p.lowrank & 3u) == 0u;
    uint n4 = lr_cap >> 2;
    for (uint s = 0u; s < p.s_streams; ++s) {
        ulong row_idx = ulong(d) * ulong(p.s_streams) + ulong(s);
        ulong w_base = row_idx * ulong(p.lowrank);
        float dot_acc[16];
        for (uint t = 0u; t < 16u; ++t) {
            dot_acc[t] = 0.0f;
        }
        if (vec4_ok) {
            device const ushort4* w4 = reinterpret_cast<device const ushort4*>(up_perm + w_base);
            for (uint k4 = lane; k4 < n4; k4 += 32u) {
                float4 fw = bf16x4_to_f32x4(w4[k4]);
                for (uint t = 0u; t < t_cnt; ++t) {
                    threadgroup const float4* sr4 =
                        reinterpret_cast<threadgroup const float4*>(s_r + t * 256u);
                    dot_acc[t] += dot(sr4[k4], fw);
                }
            }
        } else {
            for (uint lr = lane; lr < lr_cap; lr += 32u) {
                float fw = bf16_to_f32(up_perm[w_base + ulong(lr)]);
                for (uint t = 0u; t < t_cnt; ++t) {
                    dot_acc[t] += s_r[t * 256u + lr] * fw;
                }
            }
        }
        for (uint t = 0u; t < t_cnt; ++t) {
            float wdot = simd_sum(dot_acc[t]);
            float gate = sigmoid_clamped_f32(wdot);
            float xv = bf16_to_f32(xn[(ulong(t) * ulong(p.s_streams) + ulong(s)) * ulong(p.h_dim) + ulong(d)]);
            sum[t] += gate * xv;
        }
    }
    if (lane == 0u) {
        for (uint t = 0u; t < t_cnt; ++t) {
            out_x[ulong(t) * ulong(p.h_dim) + ulong(d)] = f32_to_bf16(sum[t] / float(p.s_streams));
        }
    }
}

// Weight-shared multi-token HyperConn up-projection + stream collapse (FP8, T <= 16).
// Grid: (ceil(h_dim / 8), 1, 1), TG: (256, 1, 1).
kernel void qwen4_gr_up_mix_reduce_fp8_multi(
    device const ushort* xn [[buffer(0)]],
    device const ushort* r_lat [[buffer(1)]],
    device const uchar* up_perm [[buffer(2)]],
    device const float* up_scales [[buffer(3)]],
    device ushort* out_x [[buffer(4)]],
    constant MslQwen4GrUpParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_r[4096];
    uint t_cnt = min(p.t_count, 16u);
    if (t_cnt == 0u) {
        return;
    }
    uint lr_cap = min(p.lowrank, 256u);
    for (uint t = 0u; t < t_cnt; ++t) {
        ulong r_base = ulong(t) * ulong(p.lowrank);
        for (uint lr = tid; lr < lr_cap; lr += 256u) {
            s_r[t * 256u + lr] = bf16_to_f32(r_lat[r_base + ulong(lr)]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tg_x * 8u + simd_id;
    if (d >= p.h_dim) {
        return;
    }
    float sum[16];
    for (uint t = 0u; t < 16u; ++t) {
        sum[t] = 0.0f;
    }
    bool vec8_ok = (lr_cap & 7u) == 0u && (p.lowrank & 7u) == 0u;
    uint n8 = lr_cap >> 3;
    for (uint s = 0u; s < p.s_streams; ++s) {
        ulong row_idx = ulong(d) * ulong(p.s_streams) + ulong(s);
        ulong w_base = row_idx * ulong(p.lowrank);
        float sc = up_scales[row_idx];
        float dot_acc[16];
        for (uint t = 0u; t < 16u; ++t) {
            dot_acc[t] = 0.0f;
        }
        if (vec8_ok) {
            device const uint2* w8 = reinterpret_cast<device const uint2*>(up_perm + w_base);
            for (uint k8 = lane; k8 < n8; k8 += 32u) {
                uint2 pw = w8[k8];
                float4 fw0 = e4m3x4_to_f32x4(pw.x);
                float4 fw1 = e4m3x4_to_f32x4(pw.y);
                uint rk = k8 << 1;
                for (uint t = 0u; t < t_cnt; ++t) {
                    threadgroup const float4* sr4 =
                        reinterpret_cast<threadgroup const float4*>(s_r + t * 256u);
                    dot_acc[t] += dot(sr4[rk], fw0) + dot(sr4[rk + 1u], fw1);
                }
            }
        } else {
            for (uint lr = lane; lr < lr_cap; lr += 32u) {
                float fw = e4m3_to_f32(up_perm[w_base + ulong(lr)]);
                for (uint t = 0u; t < t_cnt; ++t) {
                    dot_acc[t] += s_r[t * 256u + lr] * fw;
                }
            }
        }
        for (uint t = 0u; t < t_cnt; ++t) {
            float wdot = simd_sum(dot_acc[t]) * sc;
            float gate = sigmoid_clamped_f32(wdot);
            float xv = bf16_to_f32(xn[(ulong(t) * ulong(p.s_streams) + ulong(s)) * ulong(p.h_dim) + ulong(d)]);
            sum[t] += gate * xv;
        }
    }
    if (lane == 0u) {
        for (uint t = 0u; t < t_cnt; ++t) {
            out_x[ulong(t) * ulong(p.h_dim) + ulong(d)] = f32_to_bf16(sum[t] / float(p.s_streams));
        }
    }
}

struct MslQwen4Nvfp4GroupedMoeParams {
    uint num_active_experts;
    uint t_count;
    uint top_k;
    uint h_dim;
    uint inter_dim;
    uint act_kind;
};

// Grouped NVFP4 MoE gate+up+activation reading each active expert row once across up to 4 pairs.
// Grid: (ceil(inter_dim / 8), num_active_experts, 1), TG: (256, 1, 1).
kernel void qwen4_moe_up_act_nvfp4_grouped(
    device const ushort* x [[buffer(0)]],
    device const uint* expert_ids [[buffer(1)]],
    device const uint* pair_offsets [[buffer(2)]],
    device const uint* pair_slots [[buffer(3)]],
    device const uchar* gate_up_packed [[buffer(4)]],
    device const uchar* gate_up_scales [[buffer(5)]],
    device const float* gate_scale2 [[buffer(6)]],
    device const float* up_scale2 [[buffer(7)]],
    device ushort* out_h [[buffer(8)]],
    constant MslQwen4Nvfp4GroupedMoeParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[2048];
    uint b_idx = tg_id.y;
    if (b_idx >= p.num_active_experts) {
        return;
    }
    uint p_start = pair_offsets[b_idx];
    uint p_end = pair_offsets[b_idx + 1u];
    if (p_start >= p_end) {
        return;
    }
    uint eid = expert_ids[b_idx];
    uint row = tg_id.x * 8u + simd_id;
    bool active = row < p.inter_dim;

    uint half_cols = p.h_dim >> 1;
    uint blk_cols = p.h_dim >> 4;
    ulong gr = ulong(eid) * ulong(2u * p.inter_dim) + ulong(row);
    ulong ur = gr + ulong(p.inter_dim);
    ulong gw_base = gr * ulong(half_cols);
    ulong uw_base = ur * ulong(half_cols);
    ulong gs_base = gr * ulong(blk_cols);
    ulong us_base = ur * ulong(blk_cols);
    float g2 = gate_scale2[eid];
    float u2 = up_scale2[eid];

    for (uint p0 = p_start; p0 < p_end; p0 += 4u) {
        uint n_p = min(4u, p_end - p0);
        float cg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float cu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k0 = 0u; k0 < p.h_dim; k0 += 512u) {
            uint tile = min(512u, p.h_dim - k0);
            for (uint idx = tid; idx < n_p * tile; idx += 256u) {
                uint pp = idx / tile;
                uint kk = idx - pp * tile;
                uint slot = pair_slots[p0 + pp];
                uint t_idx = slot / p.top_k;
                sx[(pp << 9) + kk] = bf16_to_f32(x[ulong(t_idx) * ulong(p.h_dim) + ulong(k0 + kk)]);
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
                    uint2 wpg = wp_g[gb];
                    uint2 wpu = wp_u[gb];
                    uchar scg = gate_up_scales[gs_base + ulong(gb)];
                    uchar scu = gate_up_scales[us_base + ulong(gb)];
                    uint bx4 = b << 2;
                    for (uint pp = 0u; pp < n_p; ++pp) {
                        threadgroup const float4* sb = sx4 + (pp << 7) + bx4;
                        float4 fx0 = sb[0], fx1 = sb[1], fx2 = sb[2], fx3 = sb[3];
                        cg[pp] += dot_nvfp4_blk_f32x4(wpg, scg, fx0, fx1, fx2, fx3);
                        cu[pp] += dot_nvfp4_blk_f32x4(wpu, scu, fx0, fx1, fx2, fx3);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (active) {
            for (uint pp = 0u; pp < n_p; ++pp) {
                float sg = simd_sum(cg[pp]) * g2;
                float su = simd_sum(cu[pp]) * u2;
                if (lane == 0u) {
                    uint slot = pair_slots[p0 + pp];
                    out_h[ulong(slot) * ulong(p.inter_dim) + ulong(row)] =
                        f32_to_bf16(moe_act_select(sg, p.act_kind) * su);
                }
            }
        }
    }
}

// Grouped NVFP4 MoE down combine (16 rows/TG) -> y_accum[slot, h_dim] (f32).
// Grid: (ceil(h_dim / 16), num_active_experts, 1), TG: (256, 1, 1).
kernel void qwen4_moe_down_combine_nvfp4_grouped(
    device const ushort* moe_h [[buffer(0)]],
    device const uint* expert_ids [[buffer(1)]],
    device const uint* pair_offsets [[buffer(2)]],
    device const uint* pair_slots [[buffer(3)]],
    device const float* topk_weights [[buffer(4)]],
    device const uchar* down_packed [[buffer(5)]],
    device const uchar* down_scales [[buffer(6)]],
    device const float* down_scale2 [[buffer(7)]],
    device float* y_accum [[buffer(8)]],
    constant MslQwen4Nvfp4GroupedMoeParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[2048];
    uint b_idx = tg_id.y;
    if (b_idx >= p.num_active_experts) {
        return;
    }
    uint p_start = pair_offsets[b_idx];
    uint p_end = pair_offsets[b_idx + 1u];
    if (p_start >= p_end) {
        return;
    }
    uint eid = expert_ids[b_idx];
    uint r0 = tg_id.x * 16u + (simd_id << 1u);
    uint r1 = r0 + 1u;
    bool act0 = r0 < p.h_dim;
    bool act1 = r1 < p.h_dim;

    uint half_cols = p.inter_dim >> 1;
    uint blk_cols = p.inter_dim >> 4;
    ulong dr0 = ulong(eid) * ulong(p.h_dim) + ulong(r0);
    ulong dr1 = dr0 + 1u;
    ulong dw0 = dr0 * ulong(half_cols);
    ulong dw1 = dr1 * ulong(half_cols);
    ulong ds0 = dr0 * ulong(blk_cols);
    ulong ds1 = dr1 * ulong(blk_cols);
    float d2 = down_scale2[eid];

    for (uint p0 = p_start; p0 < p_end; p0 += 4u) {
        uint n_p = min(4u, p_end - p0);
        float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k0 = 0u; k0 < p.inter_dim; k0 += 512u) {
            uint tile = min(512u, p.inter_dim - k0);
            for (uint idx = tid; idx < n_p * tile; idx += 256u) {
                uint pp = idx / tile;
                uint kk = idx - pp * tile;
                uint slot = pair_slots[p0 + pp];
                sx[(pp << 9) + kk] = bf16_to_f32(moe_h[ulong(slot) * ulong(p.inter_dim) + ulong(k0 + kk)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (act0) {
                uint n_blks = tile >> 4;
                uint blk0 = k0 >> 4;
                device const uint2* wp0 = reinterpret_cast<device const uint2*>(down_packed + dw0);
                device const uint2* wp1 = act1 ? reinterpret_cast<device const uint2*>(down_packed + dw1) : wp0;
                threadgroup const float4* sx4 = reinterpret_cast<threadgroup const float4*>(sx);
                for (uint b = lane; b < n_blks; b += 32u) {
                    uint gb = blk0 + b;
                    uint2 w0 = wp0[gb];
                    uchar s0 = down_scales[ds0 + ulong(gb)];
                    uint2 w1 = act1 ? wp1[gb] : uint2(0u);
                    uchar s1 = act1 ? down_scales[ds1 + ulong(gb)] : 0u;
                    uint bx4 = b << 2;
                    for (uint pp = 0u; pp < n_p; ++pp) {
                        threadgroup const float4* sb = sx4 + (pp << 7) + bx4;
                        float4 fx0 = sb[0], fx1 = sb[1], fx2 = sb[2], fx3 = sb[3];
                        c0[pp] += dot_nvfp4_blk_f32x4(w0, s0, fx0, fx1, fx2, fx3);
                        if (act1) {
                            c1[pp] += dot_nvfp4_blk_f32x4(w1, s1, fx0, fx1, fx2, fx3);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (act0) {
            for (uint pp = 0u; pp < n_p; ++pp) {
                float tot0 = simd_sum(c0[pp]);
                float tot1 = act1 ? simd_sum(c1[pp]) : 0.0f;
                if (lane == 0u) {
                    uint slot = pair_slots[p0 + pp];
                    float scale = d2 * topk_weights[slot];
                    y_accum[ulong(slot) * ulong(p.h_dim) + ulong(r0)] = tot0 * scale;
                    if (act1) {
                        y_accum[ulong(slot) * ulong(p.h_dim) + ulong(r1)] = tot1 * scale;
                    }
                }
            }
        }
    }
}

struct MslQwen4DflashEmbedParams {
    uint blk;
    uint h_dim;
    uint anchor_token;
    uint mask_token_id;
    uint vocab_size;
    uint _pad0;
};

struct MslQwen4DflashDynConvParams {
    uint blk;
    uint h_dim;
    uint group_size;
    uint side;
    uint has_acc;
    uint _pad0;
};

struct MslQwen4DflashQkNormRopeParams {
    uint t_count;
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint pos_base;
    uint dst_kv_offset;
    float rms_eps;
    uint has_q;
    uint has_q_bias;
    uint has_k_bias;
    uint has_v_bias;
    uint has_q_norm;
    uint has_k_norm;
    uint _pad0;
};

struct MslQwen4DflashSwaAttnParams {
    uint ctx_len;
    uint blk;
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint window;
    uint is_causal;
    uint _pad0;
};

struct MslQwen4DflashResAddParams {
    uint n_elems;
    uint _pad0;
};

// Assemble DFlash2 block input [anchor_token, mask_token_id, ..., mask_token_id] into BF16 + FP32 residual.
// Grid: (ceil(h_dim / 256), blk, 1), TG: (256, 1, 1).
kernel void qwen4_dflash_embed_assemble_bf16(
    device const ushort* embed_bf16 [[buffer(0)]],
    device ushort* out_bf16 [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant MslQwen4DflashEmbedParams& p [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint t = gid.y;
    uint d = gid.x * 256u + tid;
    if (t >= p.blk || d >= p.h_dim || p.vocab_size == 0u) {
        return;
    }
    uint raw_tok = (t == 0u) ? p.anchor_token : p.mask_token_id;
    uint tok = min(raw_tok, p.vocab_size - 1u);
    ushort b = embed_bf16[ulong(tok) * ulong(p.h_dim) + ulong(d)];
    ulong dst = ulong(t) * ulong(p.h_dim) + ulong(d);
    out_bf16[dst] = b;
    out_f32[dst] = bf16_to_f32(b);
}

// Grouped dynamic 2-tap causal convolution for DFlash2 pre-attention/pre-MLP (side=0) and post-branch (side=1).
// Grid: (ceil(h_dim / 256), blk, 1), TG: (256, 1, 1).
kernel void qwen4_dflash_grouped_dyn_conv_bf16(
    device const ushort* x [[buffer(0)]],
    device const ushort* delta [[buffer(1)]],
    device const ushort* base_k [[buffer(2)]],
    device const ushort* acc [[buffer(3)]],
    device ushort* out_bf16 [[buffer(4)]],
    constant MslQwen4DflashDynConvParams& p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint t = gid.y;
    uint d = gid.x * 256u + tid;
    if (t >= p.blk || d >= p.h_dim) {
        return;
    }
    uint gs = max(p.group_size, 1u);
    uint num_groups = max(p.h_dim / gs, 1u);
    uint g = min(d / gs, num_groups - 1u);
    uint s = p.side;
    ulong b_off0 = ulong(s * 2u) * ulong(p.h_dim) + ulong(d);
    ulong b_off1 = ulong(s * 2u + 1u) * ulong(p.h_dim) + ulong(d);
    ulong d_off0 = ulong(t) * ulong(4u * num_groups) + ulong(s * 2u * num_groups + g);
    ulong d_off1 = ulong(t) * ulong(4u * num_groups) + ulong((s * 2u + 1u) * num_groups + g);
    float c0 = bf16_to_f32(base_k[b_off0]) + bf16_to_f32(delta[d_off0]);
    float c1 = bf16_to_f32(base_k[b_off1]) + bf16_to_f32(delta[d_off1]);
    ulong dst = ulong(t) * ulong(p.h_dim) + ulong(d);
    float x0 = bf16_to_f32(x[dst]);
    float x1 = (t > 0u) ? bf16_to_f32(x[ulong(t - 1u) * ulong(p.h_dim) + ulong(d)]) : 0.0f;
    float base_acc = (p.has_acc != 0u) ? bf16_to_f32(acc[dst]) : 0.0f;
    out_bf16[dst] = f32_to_bf16(base_acc + c0 * x0 + c1 * x1);
}

// In-place Q/K bias + per-head RMSNorm + NeoX RoPE and V bias + scatter into KV buffer for DFlash2.
// Supports head_dim <= 256 cleanly via shared scratch.
// Grid: ((has_q ? n_q_heads : 0) + 2 * n_kv_heads, t_count, 1), TG: (256, 1, 1).
kernel void qwen4_dflash_qk_norm_rope_kv_bf16(
    device ushort* q_io [[buffer(0)]],
    device const ushort* k_in [[buffer(1)]],
    device const ushort* v_in [[buffer(2)]],
    device ushort* k_out [[buffer(3)]],
    device ushort* v_out [[buffer(4)]],
    device const float* q_bias [[buffer(5)]],
    device const float* k_bias [[buffer(6)]],
    device const float* v_bias [[buffer(7)]],
    device const float* q_norm [[buffer(8)]],
    device const float* k_norm [[buffer(9)]],
    device const float* inv_freq [[buffer(10)]],
    constant MslQwen4DflashQkNormRopeParams& p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    threadgroup float sh[256];
    uint t = tg_id.y;
    if (t >= p.t_count || p.head_dim > 256u) {
        return;
    }
    uint q_heads = (p.has_q != 0u) ? p.n_q_heads : 0u;
    uint kv_heads = p.n_kv_heads;
    uint h_slot = tg_id.x;
    if (h_slot >= q_heads + 2u * kv_heads) {
        return;
    }
    bool active = tid < p.head_dim;

    if (h_slot >= q_heads + kv_heads) {
        uint kvh = h_slot - (q_heads + kv_heads);
        if (active) {
            uint v_dim = kv_heads * p.head_dim;
            uint h_off = kvh * p.head_dim + tid;
            float val = bf16_to_f32(v_in[ulong(t) * ulong(v_dim) + ulong(h_off)]);
            if (p.has_v_bias != 0u) {
                val += v_bias[h_off];
            }
            v_out[ulong(p.dst_kv_offset + t) * ulong(v_dim) + ulong(h_off)] = f32_to_bf16(val);
        }
        return;
    }

    bool is_q = h_slot < q_heads;
    uint head = is_q ? h_slot : (h_slot - q_heads);
    uint tot_heads = is_q ? q_heads : kv_heads;
    uint dim = tot_heads * p.head_dim;
    uint h_off = head * p.head_dim + tid;

    float val = 0.0f;
    if (active) {
        ulong src_idx = ulong(t) * ulong(dim) + ulong(h_off);
        val = bf16_to_f32(is_q ? q_io[src_idx] : k_in[src_idx]);
        if (is_q && p.has_q_bias != 0u) {
            val += q_bias[h_off];
        } else if (!is_q && p.has_k_bias != 0u) {
            val += k_bias[h_off];
        }
    }

    bool use_norm = is_q ? (p.has_q_norm != 0u) : (p.has_k_norm != 0u);
    if (use_norm) {
        float sq = active ? (val * val) : 0.0f;
        float inv = rsqrt(block256_sum(sq, tid, simd_id, lane, sm) / float(p.head_dim) + p.rms_eps);
        if (active) {
            float w = is_q ? q_norm[tid] : k_norm[tid];
            val *= inv * w;
        }
    }

    if (active) {
        sh[tid] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_dim = p.head_dim >> 1;
    if (tid < half_dim) {
        float angle = float(p.pos_base + t) * inv_freq[tid];
        float c = cos(angle);
        float s = sin(angle);
        float x0 = sh[tid];
        float x1 = sh[tid + half_dim];
        ulong dst_t = is_q ? ulong(t) : ulong(p.dst_kv_offset + t);
        ulong dst0 = dst_t * ulong(dim) + ulong(head * p.head_dim + tid);
        ulong dst1 = dst0 + ulong(half_dim);
        ushort r0 = f32_to_bf16(x0 * c - x1 * s);
        ushort r1 = f32_to_bf16(x0 * s + x1 * c);
        if (is_q) {
            q_io[dst0] = r0;
            q_io[dst1] = r1;
        } else {
            k_out[dst0] = r0;
            k_out[dst1] = r1;
        }
    }
}

// DFlash2 sliding-window GQA block attention over [ctx_k/v (0..ctx_len), blk_k/v (0..blk)].
// Grid: (n_q_heads, blk, 1), TG: (256, 1, 1).
kernel void qwen4_dflash_block_swa_attn_bf16(
    device const ushort* q [[buffer(0)]],
    device const ushort* ctx_k [[buffer(1)]],
    device const ushort* ctx_v [[buffer(2)]],
    device const ushort* blk_k [[buffer(3)]],
    device const ushort* blk_v [[buffer(4)]],
    device ushort* out [[buffer(5)]],
    constant MslQwen4DflashSwaAttnParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    threadgroup float s_score;
    uint qh = tg_id.x;
    uint t = tg_id.y;
    if (qh >= p.n_q_heads || t >= p.blk) {
        return;
    }
    uint q_per_kv = max(p.n_q_heads / max(p.n_kv_heads, 1u), 1u);
    uint kvh = qh / q_per_kv;
    bool d_active = tid < p.head_dim;
    ulong q_off = (ulong(t) * ulong(p.n_q_heads) + ulong(qh)) * ulong(p.head_dim) + ulong(tid);
    float q_f = d_active ? bf16_to_f32(q[q_off]) : 0.0f;
    float scale = rsqrt(float(p.head_dim));

    uint q_abs = p.ctx_len + t;
    uint max_kv_idx = (p.is_causal != 0u) ? q_abs : (p.ctx_len + p.blk - 1u);
    uint min_kv_idx = (p.window > 0u && q_abs > p.window) ? (q_abs - p.window) : 0u;

    float m_cur = NEG_INF_SENTINEL;
    float l_cur = 0.0f;
    float o_acc = 0.0f;

    for (uint kv_t = min_kv_idx; kv_t <= max_kv_idx; ++kv_t) {
        bool in_ctx = kv_t < p.ctx_len;
        uint local_t = in_ctx ? kv_t : (kv_t - p.ctx_len);
        ulong kv_el = (ulong(local_t) * ulong(p.n_kv_heads) + ulong(kvh)) * ulong(p.head_dim) + ulong(tid);
        float k_f = 0.0f;
        float v_f = 0.0f;
        if (d_active) {
            k_f = bf16_to_f32(in_ctx ? ctx_k[kv_el] : blk_k[kv_el]);
            v_f = bf16_to_f32(in_ctx ? ctx_v[kv_el] : blk_v[kv_el]);
        }
        float dot_val = block256_sum(q_f * k_f, tid, simd_id, lane, sm) * scale;
        if (tid == 0u) {
            s_score = dot_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float score = s_score;
        float m_new = max(m_cur, score);
        float alpha = (kv_t == min_kv_idx) ? 0.0f : exp(m_cur - m_new);
        float p_w = exp(score - m_new);
        o_acc = o_acc * alpha + p_w * v_f;
        l_cur = l_cur * alpha + p_w;
        m_cur = m_new;
    }

    if (d_active) {
        float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        out[q_off] = f32_to_bf16(o_acc * inv_l);
    }
}

// Residual update maintaining exact FP32 residual stream + BF16 mirror for RMSNorm.
// Grid: (ceil(n_elems / 256), 1, 1), TG: (256, 1, 1).
kernel void qwen4_dflash_res_add_bf16(
    device float* io_f32 [[buffer(0)]],
    device ushort* out_bf16 [[buffer(1)]],
    device const ushort* add_bf16 [[buffer(2)]],
    constant MslQwen4DflashResAddParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n_elems) {
        return;
    }
    float v = io_f32[gid] + bf16_to_f32(add_bf16[gid]);
    io_f32[gid] = v;
    out_bf16[gid] = f32_to_bf16(v);
}
"#,
    );
    s
}

use std::fmt::Write as _;

use bytemuck::{Pod, Zeroable};

use super::MSL_COMMON_HEADER;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Zeroable, Pod)]
pub struct MslGgufGroupedMoeParams {
    pub num_active_experts: u32,
    pub t_count: u32,
    pub top_k: u32,
    pub h_dim: u32,
    pub inter_dim: u32,
    pub act_kind: u32,
}

pub fn build_msl_gguf_native_module() -> String {
    let mut s = String::with_capacity(48 * 1024);
    s.push_str(MSL_COMMON_HEADER);
    s.push_str("#include <metal_simdgroup_matrix>\n");
    s.push_str(
        r#"
struct MslGgufGroupedMoeParams {
    uint num_active_experts;
    uint t_count;
    uint top_k;
    uint h_dim;
    uint inter_dim;
    uint act_kind;
};

constant float IQ4NL_LUT_F32[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f
};

inline half clamp_f32_to_half(float v) {
    return half(clamp(v, -65504.0f, 65504.0f));
}

inline void q4k_unpack_scale_min(
    uint sc0,
    uint sc1,
    uint sc2,
    uint j,
    thread float& sc_f,
    thread float& m_f
) {
    uint k_idx = j & 3u;
    uint sh8 = k_idx << 3u;
    uint b0 = sc0 >> sh8;
    uint b1 = sc1 >> sh8;
    uint b2 = sc2 >> sh8;
    uint sc_u;
    uint m_u;
    if (j < 4u) {
        sc_u = b0 & 63u;
        m_u = b1 & 63u;
    } else {
        sc_u = (b2 & 15u) | (((b0 >> 6u) & 3u) << 4u);
        m_u = ((b2 >> 4u) & 15u) | (((b1 >> 6u) & 3u) << 4u);
    }
    sc_f = float(sc_u);
    m_f = float(m_u);
}

inline float q4k_dot_row(
    device const ushort* x_row,
    device const uchar* w_row,
    uint n_blk,
    uint lane
) {
    uint il = lane >> 3u;
    uint sub_l = lane & 7u;
    uint is_lo = il << 1u;
    uint is_hi = is_lo + 1u;
    uint qs_off = 16u + (lane << 2u);
    uint x_off_lo = (il << 6u) + (sub_l << 2u);
    uint x_off_hi = x_off_lo + 32u;

    float acc = 0.0f;
    for (uint blk = 0u; blk < n_blk; ++blk) {
        device const uchar* bp = w_row + ulong(blk) * 144ul;
        float d = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bp))));
        float dmin = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bp + 2u))));
        uint sc0 = *(reinterpret_cast<device const uint*>(bp + 4u));
        uint sc1 = *(reinterpret_cast<device const uint*>(bp + 8u));
        uint sc2 = *(reinterpret_cast<device const uint*>(bp + 12u));

        float sc_lo, m_lo, sc_hi, m_hi;
        q4k_unpack_scale_min(sc0, sc1, sc2, is_lo, sc_lo, m_lo);
        q4k_unpack_scale_min(sc0, sc1, sc2, is_hi, sc_hi, m_hi);

        float d1 = d * sc_lo;
        float dm1 = dmin * m_lo;
        float d2 = d * sc_hi;
        float dm2 = dmin * m_hi;

        uint qs_w = *(reinterpret_cast<device const uint*>(bp + qs_off));
        uint x_base = blk << 8u;
        float4 x_lo = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_lo)));
        float4 x_hi = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_hi)));

        float qdot1 = float(qs_w & 0xFu) * x_lo.x
            + float((qs_w >> 8u) & 0xFu) * x_lo.y
            + float((qs_w >> 16u) & 0xFu) * x_lo.z
            + float((qs_w >> 24u) & 0xFu) * x_lo.w;
        float xsum1 = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);

        float qdot2 = float((qs_w >> 4u) & 0xFu) * x_hi.x
            + float((qs_w >> 12u) & 0xFu) * x_hi.y
            + float((qs_w >> 20u) & 0xFu) * x_hi.z
            + float((qs_w >> 28u) & 0xFu) * x_hi.w;
        float xsum2 = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);

        acc += (d1 * qdot1 - dm1 * xsum1) + (d2 * qdot2 - dm2 * xsum2);
    }
    return simd_sum(acc);
}

inline float iq4xs_dot_row(
    device const ushort* x_row,
    device const uchar* w_row,
    uint n_blk,
    uint lane
) {
    uint ib = lane >> 2u;
    uint sub_l = lane & 3u;
    uint ib_sh4 = ib << 2u;
    uint ib_sh2 = ib << 1u;
    uint qs_off = 8u + (lane << 2u);
    uint x_off_lo = (ib << 5u) + (sub_l << 2u);
    uint x_off_hi = x_off_lo + 16u;

    float acc = 0.0f;
    for (uint blk = 0u; blk < n_blk; ++blk) {
        device const uchar* bp = w_row + ulong(blk) * 136ul;
        float d = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bp))));
        uint scales_h = uint(*(reinterpret_cast<device const ushort*>(bp + 2u)));
        uint scales_l = *(reinterpret_cast<device const uint*>(bp + 4u));
        uint ls = ((scales_l >> ib_sh4) & 0xFu) | (((scales_h >> ib_sh2) & 0x3u) << 4u);
        float dl = d * float(int(ls) - 32);

        uint qs_w = *(reinterpret_cast<device const uint*>(bp + qs_off));
        uint x_base = blk << 8u;
        float4 x_lo = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_lo)));
        float4 x_hi = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_hi)));

        float s_lo = IQ4NL_LUT_F32[qs_w & 0xFu] * x_lo.x
            + IQ4NL_LUT_F32[(qs_w >> 8u) & 0xFu] * x_lo.y
            + IQ4NL_LUT_F32[(qs_w >> 16u) & 0xFu] * x_lo.z
            + IQ4NL_LUT_F32[(qs_w >> 24u) & 0xFu] * x_lo.w;
        float s_hi = IQ4NL_LUT_F32[(qs_w >> 4u) & 0xFu] * x_hi.x
            + IQ4NL_LUT_F32[(qs_w >> 12u) & 0xFu] * x_hi.y
            + IQ4NL_LUT_F32[(qs_w >> 20u) & 0xFu] * x_hi.z
            + IQ4NL_LUT_F32[(qs_w >> 28u) & 0xFu] * x_hi.w;

        acc = fma(dl, s_lo + s_hi, acc);
    }
    return simd_sum(acc);
}

inline void q4k_dot_row_pair(
    device const ushort* x_row,
    device const uchar* wg_row,
    device const uchar* wu_row,
    uint n_blk,
    uint lane,
    thread float& out_g,
    thread float& out_u
) {
    uint il = lane >> 3u;
    uint sub_l = lane & 7u;
    uint is_lo = il << 1u;
    uint is_hi = is_lo + 1u;
    uint qs_off = 16u + (lane << 2u);
    uint x_off_lo = (il << 6u) + (sub_l << 2u);
    uint x_off_hi = x_off_lo + 32u;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint blk = 0u; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 144ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;

        uint x_base = blk << 8u;
        float4 x_lo = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_lo)));
        float4 x_hi = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_hi)));
        float xsum1 = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);
        float xsum2 = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);

        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        float dming = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg + 2u))));
        uint sc0g = *(reinterpret_cast<device const uint*>(bg + 4u));
        uint sc1g = *(reinterpret_cast<device const uint*>(bg + 8u));
        uint sc2g = *(reinterpret_cast<device const uint*>(bg + 12u));
        float sc_log, m_log, sc_hig, m_hig;
        q4k_unpack_scale_min(sc0g, sc1g, sc2g, is_lo, sc_log, m_log);
        q4k_unpack_scale_min(sc0g, sc1g, sc2g, is_hi, sc_hig, m_hig);
        uint qsg = *(reinterpret_cast<device const uint*>(bg + qs_off));
        float qdot1g = float(qsg & 0xFu) * x_lo.x
            + float((qsg >> 8u) & 0xFu) * x_lo.y
            + float((qsg >> 16u) & 0xFu) * x_lo.z
            + float((qsg >> 24u) & 0xFu) * x_lo.w;
        float qdot2g = float((qsg >> 4u) & 0xFu) * x_hi.x
            + float((qsg >> 12u) & 0xFu) * x_hi.y
            + float((qsg >> 20u) & 0xFu) * x_hi.z
            + float((qsg >> 28u) & 0xFu) * x_hi.w;
        acc_g += (dg * sc_log * qdot1g - dming * m_log * xsum1)
            + (dg * sc_hig * qdot2g - dming * m_hig * xsum2);

        float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
        float dminu = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu + 2u))));
        uint sc0u = *(reinterpret_cast<device const uint*>(bu + 4u));
        uint sc1u = *(reinterpret_cast<device const uint*>(bu + 8u));
        uint sc2u = *(reinterpret_cast<device const uint*>(bu + 12u));
        float sc_lou, m_lou, sc_hiu, m_hiu;
        q4k_unpack_scale_min(sc0u, sc1u, sc2u, is_lo, sc_lou, m_lou);
        q4k_unpack_scale_min(sc0u, sc1u, sc2u, is_hi, sc_hiu, m_hiu);
        uint qsu = *(reinterpret_cast<device const uint*>(bu + qs_off));
        float qdot1u = float(qsu & 0xFu) * x_lo.x
            + float((qsu >> 8u) & 0xFu) * x_lo.y
            + float((qsu >> 16u) & 0xFu) * x_lo.z
            + float((qsu >> 24u) & 0xFu) * x_lo.w;
        float qdot2u = float((qsu >> 4u) & 0xFu) * x_hi.x
            + float((qsu >> 12u) & 0xFu) * x_hi.y
            + float((qsu >> 20u) & 0xFu) * x_hi.z
            + float((qsu >> 28u) & 0xFu) * x_hi.w;
        acc_u += (du * sc_lou * qdot1u - dminu * m_lou * xsum1)
            + (du * sc_hiu * qdot2u - dminu * m_hiu * xsum2);
    }
    out_g = simd_sum(acc_g);
    out_u = simd_sum(acc_u);
}

inline void iq4xs_dot_row_pair(
    device const ushort* x_row,
    device const uchar* wg_row,
    device const uchar* wu_row,
    uint n_blk,
    uint lane,
    thread float& out_g,
    thread float& out_u
) {
    uint ib = lane >> 2u;
    uint sub_l = lane & 3u;
    uint ib_sh4 = ib << 2u;
    uint ib_sh2 = ib << 1u;
    uint qs_off = 8u + (lane << 2u);
    uint x_off_lo = (ib << 5u) + (sub_l << 2u);
    uint x_off_hi = x_off_lo + 16u;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint blk = 0u; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 136ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;

        uint x_base = blk << 8u;
        float4 x_lo = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_lo)));
        float4 x_hi = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_hi)));

        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        uint shg = uint(*(reinterpret_cast<device const ushort*>(bg + 2u)));
        uint slg = *(reinterpret_cast<device const uint*>(bg + 4u));
        uint lsg = ((slg >> ib_sh4) & 0xFu) | (((shg >> ib_sh2) & 0x3u) << 4u);
        float dlg = dg * float(int(lsg) - 32);
        uint qsg = *(reinterpret_cast<device const uint*>(bg + qs_off));
        float s_log = IQ4NL_LUT_F32[qsg & 0xFu] * x_lo.x
            + IQ4NL_LUT_F32[(qsg >> 8u) & 0xFu] * x_lo.y
            + IQ4NL_LUT_F32[(qsg >> 16u) & 0xFu] * x_lo.z
            + IQ4NL_LUT_F32[(qsg >> 24u) & 0xFu] * x_lo.w;
        float s_hig = IQ4NL_LUT_F32[(qsg >> 4u) & 0xFu] * x_hi.x
            + IQ4NL_LUT_F32[(qsg >> 12u) & 0xFu] * x_hi.y
            + IQ4NL_LUT_F32[(qsg >> 20u) & 0xFu] * x_hi.z
            + IQ4NL_LUT_F32[(qsg >> 28u) & 0xFu] * x_hi.w;
        acc_g = fma(dlg, s_log + s_hig, acc_g);

        float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
        uint shu = uint(*(reinterpret_cast<device const ushort*>(bu + 2u)));
        uint slu = *(reinterpret_cast<device const uint*>(bu + 4u));
        uint lsu = ((slu >> ib_sh4) & 0xFu) | (((shu >> ib_sh2) & 0x3u) << 4u);
        float dlu = du * float(int(lsu) - 32);
        uint qsu = *(reinterpret_cast<device const uint*>(bu + qs_off));
        float s_lou = IQ4NL_LUT_F32[qsu & 0xFu] * x_lo.x
            + IQ4NL_LUT_F32[(qsu >> 8u) & 0xFu] * x_lo.y
            + IQ4NL_LUT_F32[(qsu >> 16u) & 0xFu] * x_lo.z
            + IQ4NL_LUT_F32[(qsu >> 24u) & 0xFu] * x_lo.w;
        float s_hiu = IQ4NL_LUT_F32[(qsu >> 4u) & 0xFu] * x_hi.x
            + IQ4NL_LUT_F32[(qsu >> 12u) & 0xFu] * x_hi.y
            + IQ4NL_LUT_F32[(qsu >> 20u) & 0xFu] * x_hi.z
            + IQ4NL_LUT_F32[(qsu >> 28u) & 0xFu] * x_hi.w;
        acc_u = fma(dlu, s_lou + s_hiu, acc_u);
    }
    out_g = simd_sum(acc_g);
    out_u = simd_sum(acc_u);
}

inline void write_gguf_native_out(
    uint epilogue,
    ulong out_idx,
    float acc,
    float acc_up,
    device ushort* out_bf16,
    device float* out_f32
) {
    if (epilogue == 0u) {
        out_bf16[out_idx] = f32_to_bf16(acc);
    } else if (epilogue == 1u) {
        out_f32[out_idx] = acc;
    } else if (epilogue == 2u) {
        out_bf16[out_idx] = f32_to_bf16(silu_f32(acc) * acc_up);
    } else {
        out_bf16[out_idx] = f32_to_bf16(gelu_tanh_f32(acc) * acc_up);
    }
}

// Native GGUF Q4_K T=1 decode GEMV (144 B / 256 wt).
// Grid: (ceil(rows / 4), 1, 1), Threadgroup: (128, 1, 1).
kernel void gemv_q4k_t1_bf16(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q4k [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_x * 4u + simd_id;
    if (row >= p.rows || p.t_count == 0u) {
        return;
    }
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 144ul;
    device const uchar* w_row = w_q4k + ulong(row) * row_stride;
    if (p.epilogue < 2u) {
        float total = q4k_dot_row(x, w_row, n_blk, lane);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), total, 0.0f, out_bf16, out_f32);
        }
    } else {
        device const uchar* wu_row = (p.use_hadamard != 0u)
            ? (w_up + ulong(row) * row_stride)
            : (w_row + ulong(p.rows) * row_stride);
        float g_val = 0.0f;
        float u_val = 0.0f;
        q4k_dot_row_pair(x, w_row, wu_row, n_blk, lane, g_val, u_val);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), g_val, u_val, out_bf16, out_f32);
        }
    }
}


// Native GGUF Q4_K 8-token weight-reusing linear (2 <= t < 16 or non-MMA fallback).
// Grid: (ceil(rows / 4), ceil(t_count / 8), 1), Threadgroup: (128, 1, 1).
kernel void linear_q4k_bf16(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q4k [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 4u + simd_id;
    uint t0 = tg_id.y * 8u;
    if (row >= p.rows || t0 >= p.t_count) {
        return;
    }
    uint nt = min(8u, p.t_count - t0);
    bool gated = p.epilogue >= 2u;
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 144ul;
    device const uchar* wg_row = w_q4k + ulong(row) * row_stride;
    device const uchar* wu_row = (p.use_hadamard != 0u)
        ? (w_up + ulong(row) * row_stride)
        : (wg_row + ulong(p.rows) * row_stride);

    uint il = lane >> 3u;
    uint sub_l = lane & 7u;
    uint is_lo = il << 1u;
    uint is_hi = is_lo + 1u;
    uint qs_off = 16u + (lane << 2u);
    uint x_off_lo = (il << 6u) + (sub_l << 2u);
    uint x_off_hi = x_off_lo + 32u;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint blk = 0u; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 144ul;
        device const uchar* bg = wg_row + b_off;
        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        float dming = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg + 2u))));
        uint sc0g = *(reinterpret_cast<device const uint*>(bg + 4u));
        uint sc1g = *(reinterpret_cast<device const uint*>(bg + 8u));
        uint sc2g = *(reinterpret_cast<device const uint*>(bg + 12u));
        float sc_log, m_log, sc_hig, m_hig;
        q4k_unpack_scale_min(sc0g, sc1g, sc2g, is_lo, sc_log, m_log);
        q4k_unpack_scale_min(sc0g, sc1g, sc2g, is_hi, sc_hig, m_hig);
        float d1g = dg * sc_log;
        float dm1g = dming * m_log;
        float d2g = dg * sc_hig;
        float dm2g = dming * m_hig;
        uint qsg = *(reinterpret_cast<device const uint*>(bg + qs_off));
        float4 wg_lo = float4(
            float(qsg & 0xFu),
            float((qsg >> 8u) & 0xFu),
            float((qsg >> 16u) & 0xFu),
            float((qsg >> 24u) & 0xFu)
        );
        float4 wg_hi = float4(
            float((qsg >> 4u) & 0xFu),
            float((qsg >> 12u) & 0xFu),
            float((qsg >> 20u) & 0xFu),
            float((qsg >> 28u) & 0xFu)
        );

        float d1u = 0.0f, dm1u = 0.0f, d2u = 0.0f, dm2u = 0.0f;
        float4 wu_lo = float4(0.0f);
        float4 wu_hi = float4(0.0f);
        if (gated) {
            device const uchar* bu = wu_row + b_off;
            float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
            float dminu = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu + 2u))));
            uint sc0u = *(reinterpret_cast<device const uint*>(bu + 4u));
            uint sc1u = *(reinterpret_cast<device const uint*>(bu + 8u));
            uint sc2u = *(reinterpret_cast<device const uint*>(bu + 12u));
            float sc_lou, m_lou, sc_hiu, m_hiu;
            q4k_unpack_scale_min(sc0u, sc1u, sc2u, is_lo, sc_lou, m_lou);
            q4k_unpack_scale_min(sc0u, sc1u, sc2u, is_hi, sc_hiu, m_hiu);
            d1u = du * sc_lou;
            dm1u = dminu * m_lou;
            d2u = du * sc_hiu;
            dm2u = dminu * m_hiu;
            uint qsu = *(reinterpret_cast<device const uint*>(bu + qs_off));
            wu_lo = float4(
                float(qsu & 0xFu),
                float((qsu >> 8u) & 0xFu),
                float((qsu >> 16u) & 0xFu),
                float((qsu >> 24u) & 0xFu)
            );
            wu_hi = float4(
                float((qsu >> 4u) & 0xFu),
                float((qsu >> 12u) & 0xFu),
                float((qsu >> 20u) & 0xFu),
                float((qsu >> 28u) & 0xFu)
            );
        }

        uint x_base = blk << 8u;
        for (uint ti = 0u; ti < nt; ++ti) {
            device const ushort* xr = x + ulong(t0 + ti) * ulong(p.cols) + ulong(x_base);
            float4 x_lo = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(xr + x_off_lo)));
            float4 x_hi = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(xr + x_off_hi)));
            float xsum1 = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);
            float xsum2 = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);

            float qdot1g = wg_lo.x * x_lo.x + wg_lo.y * x_lo.y + wg_lo.z * x_lo.z + wg_lo.w * x_lo.w;
            float qdot2g = wg_hi.x * x_hi.x + wg_hi.y * x_hi.y + wg_hi.z * x_hi.z + wg_hi.w * x_hi.w;
            acc_g[ti] += (d1g * qdot1g - dm1g * xsum1) + (d2g * qdot2g - dm2g * xsum2);

            if (gated) {
                float qdot1u = wu_lo.x * x_lo.x + wu_lo.y * x_lo.y + wu_lo.z * x_lo.z + wu_lo.w * x_lo.w;
                float qdot2u = wu_hi.x * x_hi.x + wu_hi.y * x_hi.y + wu_hi.z * x_hi.z + wu_hi.w * x_hi.w;
                acc_u[ti] += (d1u * qdot1u - dm1u * xsum1) + (d2u * qdot2u - dm2u * xsum2);
            }
        }
    }

    for (uint ti = 0u; ti < nt; ++ti) {
        float g_val = simd_sum(acc_g[ti]);
        float u_val = gated ? simd_sum(acc_u[ti]) : 0.0f;
        if (lane == 0u) {
            write_gguf_native_out(
                p.epilogue,
                ulong(t0 + ti) * ulong(p.rows) + ulong(row),
                g_val,
                u_val,
                out_bf16,
                out_f32
            );
        }
    }
}

// Native GGUF IQ4_XS T=1 decode GEMV (136 B / 256 wt).
// Grid: (ceil(rows / 4), 1, 1), Threadgroup: (128, 1, 1).
kernel void gemv_iq4xs_t1_bf16(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_iq4xs [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_x * 4u + simd_id;
    if (row >= p.rows || p.t_count == 0u) {
        return;
    }
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 136ul;
    device const uchar* w_row = w_iq4xs + ulong(row) * row_stride;
    if (p.epilogue < 2u) {
        float total = iq4xs_dot_row(x, w_row, n_blk, lane);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), total, 0.0f, out_bf16, out_f32);
        }
    } else {
        device const uchar* wu_row = (p.use_hadamard != 0u)
            ? (w_up + ulong(row) * row_stride)
            : (w_row + ulong(p.rows) * row_stride);
        float g_val = 0.0f;
        float u_val = 0.0f;
        iq4xs_dot_row_pair(x, w_row, wu_row, n_blk, lane, g_val, u_val);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), g_val, u_val, out_bf16, out_f32);
        }
    }
}


// Native GGUF IQ4_XS 8-token weight-reusing linear (2 <= t < 16 or non-MMA fallback).
// Grid: (ceil(rows / 4), ceil(t_count / 8), 1), Threadgroup: (128, 1, 1).
kernel void linear_iq4xs_bf16(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_iq4xs [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 4u + simd_id;
    uint t0 = tg_id.y * 8u;
    if (row >= p.rows || t0 >= p.t_count) {
        return;
    }
    uint nt = min(8u, p.t_count - t0);
    bool gated = p.epilogue >= 2u;
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 136ul;
    device const uchar* wg_row = w_iq4xs + ulong(row) * row_stride;
    device const uchar* wu_row = (p.use_hadamard != 0u)
        ? (w_up + ulong(row) * row_stride)
        : (wg_row + ulong(p.rows) * row_stride);

    uint ib = lane >> 2u;
    uint sub_l = lane & 3u;
    uint ib_sh4 = ib << 2u;
    uint ib_sh2 = ib << 1u;
    uint qs_off = 8u + (lane << 2u);
    uint x_off_lo = (ib << 5u) + (sub_l << 2u);
    uint x_off_hi = x_off_lo + 16u;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint blk = 0u; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 136ul;
        device const uchar* bg = wg_row + b_off;
        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        uint shg = uint(*(reinterpret_cast<device const ushort*>(bg + 2u)));
        uint slg = *(reinterpret_cast<device const uint*>(bg + 4u));
        uint lsg = ((slg >> ib_sh4) & 0xFu) | (((shg >> ib_sh2) & 0x3u) << 4u);
        float dlg = dg * float(int(lsg) - 32);
        uint qsg = *(reinterpret_cast<device const uint*>(bg + qs_off));
        float4 wg_lo = float4(
            IQ4NL_LUT_F32[qsg & 0xFu],
            IQ4NL_LUT_F32[(qsg >> 8u) & 0xFu],
            IQ4NL_LUT_F32[(qsg >> 16u) & 0xFu],
            IQ4NL_LUT_F32[(qsg >> 24u) & 0xFu]
        );
        float4 wg_hi = float4(
            IQ4NL_LUT_F32[(qsg >> 4u) & 0xFu],
            IQ4NL_LUT_F32[(qsg >> 12u) & 0xFu],
            IQ4NL_LUT_F32[(qsg >> 20u) & 0xFu],
            IQ4NL_LUT_F32[(qsg >> 28u) & 0xFu]
        );

        float dlu = 0.0f;
        float4 wu_lo = float4(0.0f);
        float4 wu_hi = float4(0.0f);
        if (gated) {
            device const uchar* bu = wu_row + b_off;
            float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
            uint shu = uint(*(reinterpret_cast<device const ushort*>(bu + 2u)));
            uint slu = *(reinterpret_cast<device const uint*>(bu + 4u));
            uint lsu = ((slu >> ib_sh4) & 0xFu) | (((shu >> ib_sh2) & 0x3u) << 4u);
            dlu = du * float(int(lsu) - 32);
            uint qsu = *(reinterpret_cast<device const uint*>(bu + qs_off));
            wu_lo = float4(
                IQ4NL_LUT_F32[qsu & 0xFu],
                IQ4NL_LUT_F32[(qsu >> 8u) & 0xFu],
                IQ4NL_LUT_F32[(qsu >> 16u) & 0xFu],
                IQ4NL_LUT_F32[(qsu >> 24u) & 0xFu]
            );
            wu_hi = float4(
                IQ4NL_LUT_F32[(qsu >> 4u) & 0xFu],
                IQ4NL_LUT_F32[(qsu >> 12u) & 0xFu],
                IQ4NL_LUT_F32[(qsu >> 20u) & 0xFu],
                IQ4NL_LUT_F32[(qsu >> 28u) & 0xFu]
            );
        }

        uint x_base = blk << 8u;
        for (uint ti = 0u; ti < nt; ++ti) {
            device const ushort* xr = x + ulong(t0 + ti) * ulong(p.cols) + ulong(x_base);
            float4 x_lo = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(xr + x_off_lo)));
            float4 x_hi = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(xr + x_off_hi)));

            float s_log = wg_lo.x * x_lo.x + wg_lo.y * x_lo.y + wg_lo.z * x_lo.z + wg_lo.w * x_lo.w;
            float s_hig = wg_hi.x * x_hi.x + wg_hi.y * x_hi.y + wg_hi.z * x_hi.z + wg_hi.w * x_hi.w;
            acc_g[ti] = fma(dlg, s_log + s_hig, acc_g[ti]);

            if (gated) {
                float s_lou = wu_lo.x * x_lo.x + wu_lo.y * x_lo.y + wu_lo.z * x_lo.z + wu_lo.w * x_lo.w;
                float s_hiu = wu_hi.x * x_hi.x + wu_hi.y * x_hi.y + wu_hi.z * x_hi.z + wu_hi.w * x_hi.w;
                acc_u[ti] = fma(dlu, s_lou + s_hiu, acc_u[ti]);
            }
        }
    }

    for (uint ti = 0u; ti < nt; ++ti) {
        float g_val = simd_sum(acc_g[ti]);
        float u_val = gated ? simd_sum(acc_u[ti]) : 0.0f;
        if (lane == 0u) {
            write_gguf_native_out(
                p.epilogue,
                ulong(t0 + ti) * ulong(p.rows) + ulong(row),
                g_val,
                u_val,
                out_bf16,
                out_f32
            );
        }
    }
}

inline void gguf_load_x_tile64(
    device const ushort* x_row,
    bool valid_t,
    uint x_k0,
    uint ti,
    uint qi,
    threadgroup half* tg_x
) {
    uint dst_off = (ti << 6u) + (qi << 4u);
    if (valid_t) {
        device const ushort4* x4 = reinterpret_cast<device const ushort4*>(x_row + x_k0 + (qi << 4u));
        float4 f0 = bf16x4_to_f32x4(x4[0]);
        float4 f1 = bf16x4_to_f32x4(x4[1]);
        float4 f2 = bf16x4_to_f32x4(x4[2]);
        float4 f3 = bf16x4_to_f32x4(x4[3]);
        tg_x[dst_off + 0u] = clamp_f32_to_half(f0.x);
        tg_x[dst_off + 1u] = clamp_f32_to_half(f0.y);
        tg_x[dst_off + 2u] = clamp_f32_to_half(f0.z);
        tg_x[dst_off + 3u] = clamp_f32_to_half(f0.w);
        tg_x[dst_off + 4u] = clamp_f32_to_half(f1.x);
        tg_x[dst_off + 5u] = clamp_f32_to_half(f1.y);
        tg_x[dst_off + 6u] = clamp_f32_to_half(f1.z);
        tg_x[dst_off + 7u] = clamp_f32_to_half(f1.w);
        tg_x[dst_off + 8u] = clamp_f32_to_half(f2.x);
        tg_x[dst_off + 9u] = clamp_f32_to_half(f2.y);
        tg_x[dst_off + 10u] = clamp_f32_to_half(f2.z);
        tg_x[dst_off + 11u] = clamp_f32_to_half(f2.w);
        tg_x[dst_off + 12u] = clamp_f32_to_half(f3.x);
        tg_x[dst_off + 13u] = clamp_f32_to_half(f3.y);
        tg_x[dst_off + 14u] = clamp_f32_to_half(f3.z);
        tg_x[dst_off + 15u] = clamp_f32_to_half(f3.w);
    } else {
        for (uint j = 0u; j < 16u; ++j) {
            tg_x[dst_off + j] = half(0.0f);
        }
    }
}

inline void q4k_decode_tile64(
    device const uchar* bp,
    bool valid_r,
    float d,
    float dmin,
    uint sc0,
    uint sc1,
    uint sc2,
    uint il,
    uint ri,
    uint qi,
    threadgroup half* tg_w
) {
    uint k_lo = qi << 3u;
    if (valid_r) {
        float sc_lo, m_lo, sc_hi, m_hi;
        q4k_unpack_scale_min(sc0, sc1, sc2, il << 1u, sc_lo, m_lo);
        q4k_unpack_scale_min(sc0, sc1, sc2, (il << 1u) + 1u, sc_hi, m_hi);
        float d1 = d * sc_lo;
        float dm1 = dmin * m_lo;
        float d2 = d * sc_hi;
        float dm2 = dmin * m_hi;

        uint2 qw = *(reinterpret_cast<device const uint2*>(bp + 16u + (il << 5u) + k_lo));
        uint w0 = qw.x;
        uint w1 = qw.y;
        for (uint b = 0u; b < 4u; ++b) {
            uint b0 = (w0 >> (b << 3u)) & 0xFFu;
            uint b1 = (w1 >> (b << 3u)) & 0xFFu;
            tg_w[((k_lo + b) << 5u) + ri] = clamp_f32_to_half(fma(d1, float(b0 & 0xFu), -dm1));
            tg_w[((k_lo + 32u + b) << 5u) + ri] = clamp_f32_to_half(fma(d2, float(b0 >> 4u), -dm2));
            tg_w[((k_lo + 4u + b) << 5u) + ri] = clamp_f32_to_half(fma(d1, float(b1 & 0xFu), -dm1));
            tg_w[((k_lo + 36u + b) << 5u) + ri] = clamp_f32_to_half(fma(d2, float(b1 >> 4u), -dm2));
        }
    } else {
        for (uint j = 0u; j < 8u; ++j) {
            tg_w[((k_lo + j) << 5u) + ri] = half(0.0f);
            tg_w[((k_lo + 32u + j) << 5u) + ri] = half(0.0f);
        }
    }
}

inline void iq4xs_decode_tile64(
    device const uchar* bp,
    bool valid_r,
    float d,
    uint sh,
    uint sl,
    uint il,
    uint ri,
    uint qi,
    threadgroup half* tg_w
) {
    uint sb_half = qi >> 1u;
    uint ib = (il << 1u) + sb_half;
    uint q8 = (qi & 1u) << 3u;
    uint k_base = (sb_half << 5u) + q8;
    if (valid_r) {
        uint ls = ((sl >> (ib << 2u)) & 0xFu) | (((sh >> (ib << 1u)) & 0x3u) << 4u);
        float dl = d * float(int(ls) - 32);

        uint2 qw = *(reinterpret_cast<device const uint2*>(bp + 8u + (ib << 4u) + q8));
        uint w0 = qw.x;
        uint w1 = qw.y;
        for (uint b = 0u; b < 4u; ++b) {
            uint b0 = (w0 >> (b << 3u)) & 0xFFu;
            uint b1 = (w1 >> (b << 3u)) & 0xFFu;
            tg_w[((k_base + b) << 5u) + ri] = clamp_f32_to_half(dl * IQ4NL_LUT_F32[b0 & 0xFu]);
            tg_w[((k_base + 16u + b) << 5u) + ri] = clamp_f32_to_half(dl * IQ4NL_LUT_F32[b0 >> 4u]);
            tg_w[((k_base + 4u + b) << 5u) + ri] = clamp_f32_to_half(dl * IQ4NL_LUT_F32[b1 & 0xFu]);
            tg_w[((k_base + 20u + b) << 5u) + ri] = clamp_f32_to_half(dl * IQ4NL_LUT_F32[b1 >> 4u]);
        }
    } else {
        for (uint j = 0u; j < 8u; ++j) {
            tg_w[((k_base + j) << 5u) + ri] = half(0.0f);
            tg_w[((k_base + 16u + j) << 5u) + ri] = half(0.0f);
        }
    }
}

// Native GGUF Q4_K simdgroup_matrix 8x8 prefill GEMM (t_count >= 16): BM=32, BN=32, BK=64 (8 KB TG tile).
// Grid: (ceil(rows / 32), ceil(t_count / 32), 1), Threadgroup: (128, 1, 1).
kernel void gemm_mma_q4k(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q4k [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_a[1024];
    threadgroup float tg_b[1024];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_a);
    threadgroup half* tg_w = reinterpret_cast<threadgroup half*>(tg_b);

    uint r0 = tg_id.x * 32u;
    uint t0 = tg_id.y * 32u;
    if (r0 >= p.rows || t0 >= p.t_count) {
        return;
    }

    bool gated = p.epilogue >= 2u;
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 144ul;

    uint ti = tid >> 2u;
    uint qi = tid & 3u;
    uint gt = t0 + ti;
    uint gr = r0 + ti;
    bool valid_t = gt < p.t_count;
    bool valid_r = gr < p.rows;
    device const ushort* x_row = valid_t ? (x + ulong(gt) * ulong(p.cols)) : x;
    device const uchar* wg_row = valid_r ? (w_q4k + ulong(gr) * row_stride) : w_q4k;
    device const uchar* wu_row = valid_r
        ? ((p.use_hadamard != 0u) ? (w_up + ulong(gr) * row_stride) : (wg_row + ulong(p.rows) * row_stride))
        : w_q4k;

    uint sg_t = (simd_id >> 1u) * 16u;
    uint sg_r = (simd_id & 1u) * 16u;

    simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 144ul;
        device const uchar* bg = wg_row + b_off;
        float dg = 0.0f, dming = 0.0f;
        uint sc0g = 0u, sc1g = 0u, sc2g = 0u;
        if (valid_r) {
            dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
            dming = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg + 2u))));
            sc0g = *(reinterpret_cast<device const uint*>(bg + 4u));
            sc1g = *(reinterpret_cast<device const uint*>(bg + 8u));
            sc2g = *(reinterpret_cast<device const uint*>(bg + 12u));
        }

        device const uchar* bu = wu_row + b_off;
        float du = 0.0f, dminu = 0.0f;
        uint sc0u = 0u, sc1u = 0u, sc2u = 0u;
        if (gated && valid_r) {
            du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
            dminu = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu + 2u))));
            sc0u = *(reinterpret_cast<device const uint*>(bu + 4u));
            sc1u = *(reinterpret_cast<device const uint*>(bu + 8u));
            sc2u = *(reinterpret_cast<device const uint*>(bu + 12u));
        }

        for (uint il = 0u; il < 4u; ++il) {
            uint x_k0 = (blk << 8u) + (il << 6u);
            gguf_load_x_tile64(x_row, valid_t, x_k0, ti, qi, tg_x);
            q4k_decode_tile64(bg, valid_r, dg, dming, sc0g, sc1g, sc2g, il, ti, qi, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
                simdgroup_load(a0, tg_x + (sg_t << 6u) + kk, 64);
                simdgroup_load(a1, tg_x + ((sg_t + 8u) << 6u) + kk, 64);
                simdgroup_load(b0, tg_w + (kk << 5u) + sg_r, 32);
                simdgroup_load(b1, tg_w + (kk << 5u) + sg_r + 8u, 32);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (gated) {
                q4k_decode_tile64(bu, valid_r, du, dminu, sc0u, sc1u, sc2u, il, ti, qi, tg_w);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
                    simdgroup_load(a0, tg_x + (sg_t << 6u) + kk, 64);
                    simdgroup_load(a1, tg_x + ((sg_t + 8u) << 6u) + kk, 64);
                    simdgroup_load(b0, tg_w + (kk << 5u) + sg_r, 32);
                    simdgroup_load(b1, tg_w + (kk << 5u) + sg_r + 8u, 32);
                    simdgroup_multiply_accumulate(u00, a0, b0, u00);
                    simdgroup_multiply_accumulate(u01, a0, b1, u01);
                    simdgroup_multiply_accumulate(u10, a1, b0, u10);
                    simdgroup_multiply_accumulate(u11, a1, b1, u11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    simdgroup_store(c00, tg_a + (sg_t << 5u) + sg_r, 32);
    simdgroup_store(c01, tg_a + (sg_t << 5u) + sg_r + 8u, 32);
    simdgroup_store(c10, tg_a + ((sg_t + 8u) << 5u) + sg_r, 32);
    simdgroup_store(c11, tg_a + ((sg_t + 8u) << 5u) + sg_r + 8u, 32);
    if (gated) {
        simdgroup_store(u00, tg_b + (sg_t << 5u) + sg_r, 32);
        simdgroup_store(u01, tg_b + (sg_t << 5u) + sg_r + 8u, 32);
        simdgroup_store(u10, tg_b + ((sg_t + 8u) << 5u) + sg_r, 32);
        simdgroup_store(u11, tg_b + ((sg_t + 8u) << 5u) + sg_r + 8u, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < 8u; ++i) {
        uint idx = tid + i * 128u;
        uint oti = idx >> 5u;
        uint ori = idx & 31u;
        uint ogt = t0 + oti;
        uint ogr = r0 + ori;
        if (ogt < p.t_count && ogr < p.rows) {
            ulong out_idx = ulong(ogt) * ulong(p.rows) + ulong(ogr);
            float g_val = tg_a[idx];
            float u_val = gated ? tg_b[idx] : 0.0f;
            write_gguf_native_out(p.epilogue, out_idx, g_val, u_val, out_bf16, out_f32);
        }
    }
}

// Native GGUF IQ4_XS simdgroup_matrix 8x8 prefill GEMM (t_count >= 16): BM=32, BN=32, BK=64 (8 KB TG tile).
// Grid: (ceil(rows / 32), ceil(t_count / 32), 1), Threadgroup: (128, 1, 1).
kernel void gemm_mma_iq4xs(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_iq4xs [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_a[1024];
    threadgroup float tg_b[1024];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_a);
    threadgroup half* tg_w = reinterpret_cast<threadgroup half*>(tg_b);

    uint r0 = tg_id.x * 32u;
    uint t0 = tg_id.y * 32u;
    if (r0 >= p.rows || t0 >= p.t_count) {
        return;
    }

    bool gated = p.epilogue >= 2u;
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 136ul;

    uint ti = tid >> 2u;
    uint qi = tid & 3u;
    uint gt = t0 + ti;
    uint gr = r0 + ti;
    bool valid_t = gt < p.t_count;
    bool valid_r = gr < p.rows;
    device const ushort* x_row = valid_t ? (x + ulong(gt) * ulong(p.cols)) : x;
    device const uchar* wg_row = valid_r ? (w_iq4xs + ulong(gr) * row_stride) : w_iq4xs;
    device const uchar* wu_row = valid_r
        ? ((p.use_hadamard != 0u) ? (w_up + ulong(gr) * row_stride) : (wg_row + ulong(p.rows) * row_stride))
        : w_iq4xs;

    uint sg_t = (simd_id >> 1u) * 16u;
    uint sg_r = (simd_id & 1u) * 16u;

    simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 136ul;
        device const uchar* bg = wg_row + b_off;
        float dg = 0.0f;
        uint shg = 0u, slg = 0u;
        if (valid_r) {
            dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
            shg = uint(*(reinterpret_cast<device const ushort*>(bg + 2u)));
            slg = *(reinterpret_cast<device const uint*>(bg + 4u));
        }

        device const uchar* bu = wu_row + b_off;
        float du = 0.0f;
        uint shu = 0u, slu = 0u;
        if (gated && valid_r) {
            du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
            shu = uint(*(reinterpret_cast<device const ushort*>(bu + 2u)));
            slu = *(reinterpret_cast<device const uint*>(bu + 4u));
        }

        for (uint il = 0u; il < 4u; ++il) {
            uint x_k0 = (blk << 8u) + (il << 6u);
            gguf_load_x_tile64(x_row, valid_t, x_k0, ti, qi, tg_x);
            iq4xs_decode_tile64(bg, valid_r, dg, shg, slg, il, ti, qi, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
                simdgroup_load(a0, tg_x + (sg_t << 6u) + kk, 64);
                simdgroup_load(a1, tg_x + ((sg_t + 8u) << 6u) + kk, 64);
                simdgroup_load(b0, tg_w + (kk << 5u) + sg_r, 32);
                simdgroup_load(b1, tg_w + (kk << 5u) + sg_r + 8u, 32);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (gated) {
                iq4xs_decode_tile64(bu, valid_r, du, shu, slu, il, ti, qi, tg_w);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
                    simdgroup_load(a0, tg_x + (sg_t << 6u) + kk, 64);
                    simdgroup_load(a1, tg_x + ((sg_t + 8u) << 6u) + kk, 64);
                    simdgroup_load(b0, tg_w + (kk << 5u) + sg_r, 32);
                    simdgroup_load(b1, tg_w + (kk << 5u) + sg_r + 8u, 32);
                    simdgroup_multiply_accumulate(u00, a0, b0, u00);
                    simdgroup_multiply_accumulate(u01, a0, b1, u01);
                    simdgroup_multiply_accumulate(u10, a1, b0, u10);
                    simdgroup_multiply_accumulate(u11, a1, b1, u11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    simdgroup_store(c00, tg_a + (sg_t << 5u) + sg_r, 32);
    simdgroup_store(c01, tg_a + (sg_t << 5u) + sg_r + 8u, 32);
    simdgroup_store(c10, tg_a + ((sg_t + 8u) << 5u) + sg_r, 32);
    simdgroup_store(c11, tg_a + ((sg_t + 8u) << 5u) + sg_r + 8u, 32);
    if (gated) {
        simdgroup_store(u00, tg_b + (sg_t << 5u) + sg_r, 32);
        simdgroup_store(u01, tg_b + (sg_t << 5u) + sg_r + 8u, 32);
        simdgroup_store(u10, tg_b + ((sg_t + 8u) << 5u) + sg_r, 32);
        simdgroup_store(u11, tg_b + ((sg_t + 8u) << 5u) + sg_r + 8u, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < 8u; ++i) {
        uint idx = tid + i * 128u;
        uint oti = idx >> 5u;
        uint ori = idx & 31u;
        uint ogt = t0 + oti;
        uint ogr = r0 + ori;
        if (ogt < p.t_count && ogr < p.rows) {
            ulong out_idx = ulong(ogt) * ulong(p.rows) + ulong(ogr);
            float g_val = tg_a[idx];
            float u_val = gated ? tg_b[idx] : 0.0f;
            write_gguf_native_out(p.epilogue, out_idx, g_val, u_val, out_bf16, out_f32);
        }
    }
}

inline void gguf_mma_step64(
    threadgroup const half* tg_x,
    threadgroup const half* tg_w,
    uint sg_t,
    uint sg_r,
    thread simdgroup_matrix<float, 8, 8>& c00,
    thread simdgroup_matrix<float, 8, 8>& c01,
    thread simdgroup_matrix<float, 8, 8>& c10,
    thread simdgroup_matrix<float, 8, 8>& c11
) {
    for (uint kk = 0u; kk < 64u; kk += 8u) {
        simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
        simdgroup_load(a0, tg_x + (sg_t << 6u) + kk, 64);
        simdgroup_load(a1, tg_x + ((sg_t + 8u) << 6u) + kk, 64);
        simdgroup_load(b0, tg_w + (kk << 5u) + sg_r, 32);
        simdgroup_load(b1, tg_w + (kk << 5u) + sg_r + 8u, 32);
        simdgroup_multiply_accumulate(c00, a0, b0, c00);
        simdgroup_multiply_accumulate(c01, a0, b1, c01);
        simdgroup_multiply_accumulate(c10, a1, b0, c10);
        simdgroup_multiply_accumulate(c11, a1, b1, c11);
    }
}

inline void gguf_mma_store_epilogue(
    simdgroup_matrix<float, 8, 8> c00,
    simdgroup_matrix<float, 8, 8> c01,
    simdgroup_matrix<float, 8, 8> c10,
    simdgroup_matrix<float, 8, 8> c11,
    simdgroup_matrix<float, 8, 8> u00,
    simdgroup_matrix<float, 8, 8> u01,
    simdgroup_matrix<float, 8, 8> u10,
    simdgroup_matrix<float, 8, 8> u11,
    bool gated,
    uint tid,
    uint sg_t,
    uint sg_r,
    uint r0,
    uint t0,
    constant MslLinearParams& p,
    threadgroup float* tg_a,
    threadgroup float* tg_b,
    device ushort* out_bf16,
    device float* out_f32
) {
    simdgroup_store(c00, tg_a + (sg_t << 5u) + sg_r, 32);
    simdgroup_store(c01, tg_a + (sg_t << 5u) + sg_r + 8u, 32);
    simdgroup_store(c10, tg_a + ((sg_t + 8u) << 5u) + sg_r, 32);
    simdgroup_store(c11, tg_a + ((sg_t + 8u) << 5u) + sg_r + 8u, 32);
    if (gated) {
        simdgroup_store(u00, tg_b + (sg_t << 5u) + sg_r, 32);
        simdgroup_store(u01, tg_b + (sg_t << 5u) + sg_r + 8u, 32);
        simdgroup_store(u10, tg_b + ((sg_t + 8u) << 5u) + sg_r, 32);
        simdgroup_store(u11, tg_b + ((sg_t + 8u) << 5u) + sg_r + 8u, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < 8u; ++i) {
        uint idx = tid + i * 128u;
        uint oti = idx >> 5u;
        uint ori = idx & 31u;
        uint ogt = t0 + oti;
        uint ogr = r0 + ori;
        if (ogt < p.t_count && ogr < p.rows) {
            ulong out_idx = ulong(ogt) * ulong(p.rows) + ulong(ogr);
            float g_val = tg_a[idx];
            float u_val = gated ? tg_b[idx] : 0.0f;
            write_gguf_native_out(p.epilogue, out_idx, g_val, u_val, out_bf16, out_f32);
        }
    }
}

inline void q5k_unpack4(
    uint qs_w,
    uint qh_w,
    uint sh1,
    thread float4& out_lo,
    thread float4& out_hi
) {
    uint sh2 = sh1 + 1u;
    out_lo = float4(
        float((qs_w & 0xFu) | (((qh_w >> sh1) & 1u) << 4u)),
        float(((qs_w >> 8u) & 0xFu) | (((qh_w >> (8u + sh1)) & 1u) << 4u)),
        float(((qs_w >> 16u) & 0xFu) | (((qh_w >> (16u + sh1)) & 1u) << 4u)),
        float(((qs_w >> 24u) & 0xFu) | (((qh_w >> (24u + sh1)) & 1u) << 4u))
    );
    out_hi = float4(
        float(((qs_w >> 4u) & 0xFu) | (((qh_w >> sh2) & 1u) << 4u)),
        float(((qs_w >> 12u) & 0xFu) | (((qh_w >> (8u + sh2)) & 1u) << 4u)),
        float(((qs_w >> 20u) & 0xFu) | (((qh_w >> (16u + sh2)) & 1u) << 4u)),
        float(((qs_w >> 28u) & 0xFu) | (((qh_w >> (24u + sh2)) & 1u) << 4u))
    );
}

inline float q5k_dot_row(
    device const ushort* x_row,
    device const uchar* w_row,
    uint n_blk,
    uint lane
) {
    uint il = lane >> 3u;
    uint sub_l = lane & 7u;
    uint is_lo = il << 1u;
    uint is_hi = is_lo + 1u;
    uint sh1 = il << 1u;
    uint qh_off = 16u + (sub_l << 2u);
    uint qs_off = 48u + (lane << 2u);
    uint x_off_lo = (il << 6u) + (sub_l << 2u);
    uint x_off_hi = x_off_lo + 32u;

    float acc = 0.0f;
    for (uint blk = 0u; blk < n_blk; ++blk) {
        device const uchar* bp = w_row + ulong(blk) * 176ul;
        float d = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bp))));
        float dmin = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bp + 2u))));
        uint sc0 = *(reinterpret_cast<device const uint*>(bp + 4u));
        uint sc1 = *(reinterpret_cast<device const uint*>(bp + 8u));
        uint sc2 = *(reinterpret_cast<device const uint*>(bp + 12u));

        float sc_lo, m_lo, sc_hi, m_hi;
        q4k_unpack_scale_min(sc0, sc1, sc2, is_lo, sc_lo, m_lo);
        q4k_unpack_scale_min(sc0, sc1, sc2, is_hi, sc_hi, m_hi);

        float d1 = d * sc_lo;
        float dm1 = dmin * m_lo;
        float d2 = d * sc_hi;
        float dm2 = dmin * m_hi;

        uint qh_w = *(reinterpret_cast<device const uint*>(bp + qh_off));
        uint qs_w = *(reinterpret_cast<device const uint*>(bp + qs_off));
        float4 w_lo, w_hi;
        q5k_unpack4(qs_w, qh_w, sh1, w_lo, w_hi);

        uint x_base = blk << 8u;
        float4 x_lo = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_lo)));
        float4 x_hi = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_hi)));

        float qdot1 = w_lo.x * x_lo.x + w_lo.y * x_lo.y + w_lo.z * x_lo.z + w_lo.w * x_lo.w;
        float xsum1 = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);
        float qdot2 = w_hi.x * x_hi.x + w_hi.y * x_hi.y + w_hi.z * x_hi.z + w_hi.w * x_hi.w;
        float xsum2 = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);

        acc += (d1 * qdot1 - dm1 * xsum1) + (d2 * qdot2 - dm2 * xsum2);
    }
    return simd_sum(acc);
}

inline void q5k_dot_row_pair(
    device const ushort* x_row,
    device const uchar* wg_row,
    device const uchar* wu_row,
    uint n_blk,
    uint lane,
    thread float& out_g,
    thread float& out_u
) {
    uint il = lane >> 3u;
    uint sub_l = lane & 7u;
    uint is_lo = il << 1u;
    uint is_hi = is_lo + 1u;
    uint sh1 = il << 1u;
    uint qh_off = 16u + (sub_l << 2u);
    uint qs_off = 48u + (lane << 2u);
    uint x_off_lo = (il << 6u) + (sub_l << 2u);
    uint x_off_hi = x_off_lo + 32u;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint blk = 0u; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 176ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;

        uint x_base = blk << 8u;
        float4 x_lo = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_lo)));
        float4 x_hi = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_hi)));
        float xsum1 = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);
        float xsum2 = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);

        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        float dming = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg + 2u))));
        uint sc0g = *(reinterpret_cast<device const uint*>(bg + 4u));
        uint sc1g = *(reinterpret_cast<device const uint*>(bg + 8u));
        uint sc2g = *(reinterpret_cast<device const uint*>(bg + 12u));
        float sc_log, m_log, sc_hig, m_hig;
        q4k_unpack_scale_min(sc0g, sc1g, sc2g, is_lo, sc_log, m_log);
        q4k_unpack_scale_min(sc0g, sc1g, sc2g, is_hi, sc_hig, m_hig);
        float d1g = dg * sc_log;
        float dm1g = dming * m_log;
        float d2g = dg * sc_hig;
        float dm2g = dming * m_hig;
        uint qhg = *(reinterpret_cast<device const uint*>(bg + qh_off));
        uint qsg = *(reinterpret_cast<device const uint*>(bg + qs_off));
        float4 wg_lo, wg_hi;
        q5k_unpack4(qsg, qhg, sh1, wg_lo, wg_hi);
        float qdot1g = wg_lo.x * x_lo.x + wg_lo.y * x_lo.y + wg_lo.z * x_lo.z + wg_lo.w * x_lo.w;
        float qdot2g = wg_hi.x * x_hi.x + wg_hi.y * x_hi.y + wg_hi.z * x_hi.z + wg_hi.w * x_hi.w;
        acc_g += (d1g * qdot1g - dm1g * xsum1) + (d2g * qdot2g - dm2g * xsum2);

        float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
        float dminu = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu + 2u))));
        uint sc0u = *(reinterpret_cast<device const uint*>(bu + 4u));
        uint sc1u = *(reinterpret_cast<device const uint*>(bu + 8u));
        uint sc2u = *(reinterpret_cast<device const uint*>(bu + 12u));
        float sc_lou, m_lou, sc_hiu, m_hiu;
        q4k_unpack_scale_min(sc0u, sc1u, sc2u, is_lo, sc_lou, m_lou);
        q4k_unpack_scale_min(sc0u, sc1u, sc2u, is_hi, sc_hiu, m_hiu);
        float d1u = du * sc_lou;
        float dm1u = dminu * m_lou;
        float d2u = du * sc_hiu;
        float dm2u = dminu * m_hiu;
        uint qhu = *(reinterpret_cast<device const uint*>(bu + qh_off));
        uint qsu = *(reinterpret_cast<device const uint*>(bu + qs_off));
        float4 wu_lo, wu_hi;
        q5k_unpack4(qsu, qhu, sh1, wu_lo, wu_hi);
        float qdot1u = wu_lo.x * x_lo.x + wu_lo.y * x_lo.y + wu_lo.z * x_lo.z + wu_lo.w * x_lo.w;
        float qdot2u = wu_hi.x * x_hi.x + wu_hi.y * x_hi.y + wu_hi.z * x_hi.z + wu_hi.w * x_hi.w;
        acc_u += (d1u * qdot1u - dm1u * xsum1) + (d2u * qdot2u - dm2u * xsum2);
    }
    out_g = simd_sum(acc_g);
    out_u = simd_sum(acc_u);
}

// Native GGUF Q5_K T=1 decode GEMV (176 B / 256 wt).
// Grid: (ceil(rows / 4), 1, 1), Threadgroup: (128, 1, 1).
kernel void gemv_q5k_t1_bf16(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q5k [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_x * 4u + simd_id;
    if (row >= p.rows || p.t_count == 0u) {
        return;
    }
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 176ul;
    device const uchar* w_row = w_q5k + ulong(row) * row_stride;
    if (p.epilogue < 2u) {
        float total = q5k_dot_row(x, w_row, n_blk, lane);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), total, 0.0f, out_bf16, out_f32);
        }
    } else {
        device const uchar* wu_row = (p.use_hadamard != 0u)
            ? (w_up + ulong(row) * row_stride)
            : (w_row + ulong(p.rows) * row_stride);
        float g_val = 0.0f;
        float u_val = 0.0f;
        q5k_dot_row_pair(x, w_row, wu_row, n_blk, lane, g_val, u_val);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), g_val, u_val, out_bf16, out_f32);
        }
    }
}


// Native GGUF Q5_K 8-token weight-reusing linear (2 <= t < 16 or non-MMA fallback).
// Grid: (ceil(rows / 4), ceil(t_count / 8), 1), Threadgroup: (128, 1, 1).
kernel void linear_q5k_bf16(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q5k [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 4u + simd_id;
    uint t0 = tg_id.y * 8u;
    if (row >= p.rows || t0 >= p.t_count) {
        return;
    }
    uint nt = min(8u, p.t_count - t0);
    bool gated = p.epilogue >= 2u;
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 176ul;
    device const uchar* wg_row = w_q5k + ulong(row) * row_stride;
    device const uchar* wu_row = (p.use_hadamard != 0u)
        ? (w_up + ulong(row) * row_stride)
        : (wg_row + ulong(p.rows) * row_stride);

    uint il = lane >> 3u;
    uint sub_l = lane & 7u;
    uint is_lo = il << 1u;
    uint is_hi = is_lo + 1u;
    uint sh1 = il << 1u;
    uint qh_off = 16u + (sub_l << 2u);
    uint qs_off = 48u + (lane << 2u);
    uint x_off_lo = (il << 6u) + (sub_l << 2u);
    uint x_off_hi = x_off_lo + 32u;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint blk = 0u; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 176ul;
        device const uchar* bg = wg_row + b_off;
        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        float dming = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg + 2u))));
        uint sc0g = *(reinterpret_cast<device const uint*>(bg + 4u));
        uint sc1g = *(reinterpret_cast<device const uint*>(bg + 8u));
        uint sc2g = *(reinterpret_cast<device const uint*>(bg + 12u));
        float sc_log, m_log, sc_hig, m_hig;
        q4k_unpack_scale_min(sc0g, sc1g, sc2g, is_lo, sc_log, m_log);
        q4k_unpack_scale_min(sc0g, sc1g, sc2g, is_hi, sc_hig, m_hig);
        float d1g = dg * sc_log;
        float dm1g = dming * m_log;
        float d2g = dg * sc_hig;
        float dm2g = dming * m_hig;
        uint qhg = *(reinterpret_cast<device const uint*>(bg + qh_off));
        uint qsg = *(reinterpret_cast<device const uint*>(bg + qs_off));
        float4 wg_lo, wg_hi;
        q5k_unpack4(qsg, qhg, sh1, wg_lo, wg_hi);

        float d1u = 0.0f, dm1u = 0.0f, d2u = 0.0f, dm2u = 0.0f;
        float4 wu_lo = float4(0.0f);
        float4 wu_hi = float4(0.0f);
        if (gated) {
            device const uchar* bu = wu_row + b_off;
            float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
            float dminu = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu + 2u))));
            uint sc0u = *(reinterpret_cast<device const uint*>(bu + 4u));
            uint sc1u = *(reinterpret_cast<device const uint*>(bu + 8u));
            uint sc2u = *(reinterpret_cast<device const uint*>(bu + 12u));
            float sc_lou, m_lou, sc_hiu, m_hiu;
            q4k_unpack_scale_min(sc0u, sc1u, sc2u, is_lo, sc_lou, m_lou);
            q4k_unpack_scale_min(sc0u, sc1u, sc2u, is_hi, sc_hiu, m_hiu);
            d1u = du * sc_lou;
            dm1u = dminu * m_lou;
            d2u = du * sc_hiu;
            dm2u = dminu * m_hiu;
            uint qhu = *(reinterpret_cast<device const uint*>(bu + qh_off));
            uint qsu = *(reinterpret_cast<device const uint*>(bu + qs_off));
            q5k_unpack4(qsu, qhu, sh1, wu_lo, wu_hi);
        }

        uint x_base = blk << 8u;
        for (uint ti = 0u; ti < nt; ++ti) {
            device const ushort* xr = x + ulong(t0 + ti) * ulong(p.cols) + ulong(x_base);
            float4 x_lo = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(xr + x_off_lo)));
            float4 x_hi = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(xr + x_off_hi)));
            float xsum1 = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);
            float xsum2 = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);

            float qdot1g = wg_lo.x * x_lo.x + wg_lo.y * x_lo.y + wg_lo.z * x_lo.z + wg_lo.w * x_lo.w;
            float qdot2g = wg_hi.x * x_hi.x + wg_hi.y * x_hi.y + wg_hi.z * x_hi.z + wg_hi.w * x_hi.w;
            acc_g[ti] += (d1g * qdot1g - dm1g * xsum1) + (d2g * qdot2g - dm2g * xsum2);

            if (gated) {
                float qdot1u = wu_lo.x * x_lo.x + wu_lo.y * x_lo.y + wu_lo.z * x_lo.z + wu_lo.w * x_lo.w;
                float qdot2u = wu_hi.x * x_hi.x + wu_hi.y * x_hi.y + wu_hi.z * x_hi.z + wu_hi.w * x_hi.w;
                acc_u[ti] += (d1u * qdot1u - dm1u * xsum1) + (d2u * qdot2u - dm2u * xsum2);
            }
        }
    }

    for (uint ti = 0u; ti < nt; ++ti) {
        float g_val = simd_sum(acc_g[ti]);
        float u_val = gated ? simd_sum(acc_u[ti]) : 0.0f;
        if (lane == 0u) {
            write_gguf_native_out(
                p.epilogue,
                ulong(t0 + ti) * ulong(p.rows) + ulong(row),
                g_val,
                u_val,
                out_bf16,
                out_f32
            );
        }
    }
}

inline void q5k_decode_tile64(
    device const uchar* bp,
    bool valid_r,
    float d,
    float dmin,
    uint sc0,
    uint sc1,
    uint sc2,
    uint il,
    uint ri,
    uint qi,
    threadgroup half* tg_w
) {
    uint k_lo = qi << 3u;
    if (valid_r) {
        float sc_lo, m_lo, sc_hi, m_hi;
        q4k_unpack_scale_min(sc0, sc1, sc2, il << 1u, sc_lo, m_lo);
        q4k_unpack_scale_min(sc0, sc1, sc2, (il << 1u) + 1u, sc_hi, m_hi);
        float d1 = d * sc_lo;
        float dm1 = dmin * m_lo;
        float d2 = d * sc_hi;
        float dm2 = dmin * m_hi;

        uint sh1 = il << 1u;
        uint sh2 = sh1 + 1u;
        uint2 qhw = *(reinterpret_cast<device const uint2*>(bp + 16u + k_lo));
        uint2 qw = *(reinterpret_cast<device const uint2*>(bp + 48u + (il << 5u) + k_lo));
        for (uint b = 0u; b < 4u; ++b) {
            uint shb = b << 3u;
            uint b0 = (qw.x >> shb) & 0xFFu;
            uint h0 = (qhw.x >> shb) & 0xFFu;
            uint b1 = (qw.y >> shb) & 0xFFu;
            uint h1 = (qhw.y >> shb) & 0xFFu;
            uint q1_0 = (b0 & 0xFu) | (((h0 >> sh1) & 1u) << 4u);
            uint q2_0 = (b0 >> 4u) | (((h0 >> sh2) & 1u) << 4u);
            uint q1_1 = (b1 & 0xFu) | (((h1 >> sh1) & 1u) << 4u);
            uint q2_1 = (b1 >> 4u) | (((h1 >> sh2) & 1u) << 4u);
            tg_w[((k_lo + b) << 5u) + ri] = clamp_f32_to_half(fma(d1, float(q1_0), -dm1));
            tg_w[((k_lo + 32u + b) << 5u) + ri] = clamp_f32_to_half(fma(d2, float(q2_0), -dm2));
            tg_w[((k_lo + 4u + b) << 5u) + ri] = clamp_f32_to_half(fma(d1, float(q1_1), -dm1));
            tg_w[((k_lo + 36u + b) << 5u) + ri] = clamp_f32_to_half(fma(d2, float(q2_1), -dm2));
        }
    } else {
        for (uint j = 0u; j < 8u; ++j) {
            tg_w[((k_lo + j) << 5u) + ri] = half(0.0f);
            tg_w[((k_lo + 32u + j) << 5u) + ri] = half(0.0f);
        }
    }
}

// Native GGUF Q5_K simdgroup_matrix 8x8 prefill GEMM (t_count >= 16): BM=32, BN=32, BK=64 (8 KB TG tile).
// Grid: (ceil(rows / 32), ceil(t_count / 32), 1), Threadgroup: (128, 1, 1).
kernel void gemm_mma_q5k(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q5k [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_a[1024];
    threadgroup float tg_b[1024];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_a);
    threadgroup half* tg_w = reinterpret_cast<threadgroup half*>(tg_b);

    uint r0 = tg_id.x * 32u;
    uint t0 = tg_id.y * 32u;
    if (r0 >= p.rows || t0 >= p.t_count) {
        return;
    }

    bool gated = p.epilogue >= 2u;
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 176ul;

    uint ti = tid >> 2u;
    uint qi = tid & 3u;
    uint gt = t0 + ti;
    uint gr = r0 + ti;
    bool valid_t = gt < p.t_count;
    bool valid_r = gr < p.rows;
    device const ushort* x_row = valid_t ? (x + ulong(gt) * ulong(p.cols)) : x;
    device const uchar* wg_row = valid_r ? (w_q5k + ulong(gr) * row_stride) : w_q5k;
    device const uchar* wu_row = valid_r
        ? ((p.use_hadamard != 0u) ? (w_up + ulong(gr) * row_stride) : (wg_row + ulong(p.rows) * row_stride))
        : w_q5k;

    uint sg_t = (simd_id >> 1u) * 16u;
    uint sg_r = (simd_id & 1u) * 16u;

    simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 176ul;
        device const uchar* bg = wg_row + b_off;
        float dg = 0.0f, dming = 0.0f;
        uint sc0g = 0u, sc1g = 0u, sc2g = 0u;
        if (valid_r) {
            dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
            dming = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg + 2u))));
            sc0g = *(reinterpret_cast<device const uint*>(bg + 4u));
            sc1g = *(reinterpret_cast<device const uint*>(bg + 8u));
            sc2g = *(reinterpret_cast<device const uint*>(bg + 12u));
        }

        device const uchar* bu = wu_row + b_off;
        float du = 0.0f, dminu = 0.0f;
        uint sc0u = 0u, sc1u = 0u, sc2u = 0u;
        if (gated && valid_r) {
            du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
            dminu = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu + 2u))));
            sc0u = *(reinterpret_cast<device const uint*>(bu + 4u));
            sc1u = *(reinterpret_cast<device const uint*>(bu + 8u));
            sc2u = *(reinterpret_cast<device const uint*>(bu + 12u));
        }

        for (uint il = 0u; il < 4u; ++il) {
            uint x_k0 = (blk << 8u) + (il << 6u);
            gguf_load_x_tile64(x_row, valid_t, x_k0, ti, qi, tg_x);
            q5k_decode_tile64(bg, valid_r, dg, dming, sc0g, sc1g, sc2g, il, ti, qi, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gguf_mma_step64(tg_x, tg_w, sg_t, sg_r, c00, c01, c10, c11);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (gated) {
                q5k_decode_tile64(bu, valid_r, du, dminu, sc0u, sc1u, sc2u, il, ti, qi, tg_w);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                gguf_mma_step64(tg_x, tg_w, sg_t, sg_r, u00, u01, u10, u11);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    gguf_mma_store_epilogue(
        c00, c01, c10, c11, u00, u01, u10, u11,
        gated, tid, sg_t, sg_r, r0, t0, p, tg_a, tg_b, out_bf16, out_f32
    );
}

inline void q6k_unpack4(
    device const uchar* bp,
    uint ql_off,
    uint qh_off,
    uint qh_sh_a,
    uint qh_sh_b,
    thread float4& out_a,
    thread float4& out_b
) {
    uint ql0 = uint(*(reinterpret_cast<device const ushort*>(bp + ql_off)));
    uint ql1 = uint(*(reinterpret_cast<device const ushort*>(bp + ql_off + 2u)));
    uint qh0 = uint(*(reinterpret_cast<device const ushort*>(bp + qh_off)));
    uint qh1 = uint(*(reinterpret_cast<device const ushort*>(bp + qh_off + 2u)));
    uint b0 = ql0 & 0xFFu;
    uint b1 = ql0 >> 8u;
    uint b2 = ql1 & 0xFFu;
    uint b3 = ql1 >> 8u;
    uint h0 = qh0 & 0xFFu;
    uint h1 = qh0 >> 8u;
    uint h2 = qh1 & 0xFFu;
    uint h3 = qh1 >> 8u;
    out_a = float4(
        float(int((b0 & 0xFu) | (((h0 >> qh_sh_a) & 3u) << 4u)) - 32),
        float(int((b1 & 0xFu) | (((h1 >> qh_sh_a) & 3u) << 4u)) - 32),
        float(int((b2 & 0xFu) | (((h2 >> qh_sh_a) & 3u) << 4u)) - 32),
        float(int((b3 & 0xFu) | (((h3 >> qh_sh_a) & 3u) << 4u)) - 32)
    );
    out_b = float4(
        float(int((b0 >> 4u) | (((h0 >> qh_sh_b) & 3u) << 4u)) - 32),
        float(int((b1 >> 4u) | (((h1 >> qh_sh_b) & 3u) << 4u)) - 32),
        float(int((b2 >> 4u) | (((h2 >> qh_sh_b) & 3u) << 4u)) - 32),
        float(int((b3 >> 4u) | (((h3 >> qh_sh_b) & 3u) << 4u)) - 32)
    );
}

inline float q6k_dot_row(
    device const ushort* x_row,
    device const uchar* w_row,
    uint n_blk,
    uint lane
) {
    uint n = lane >> 4u;
    uint hi32 = (lane >> 3u) & 1u;
    uint l4 = lane & 7u;
    uint l0 = l4 << 2u;
    uint is = l4 >> 2u;
    uint ql_off = (n << 6u) + (hi32 << 5u) + l0;
    uint qh_off = 128u + (n << 5u) + l0;
    uint qh_sh_a = hi32 << 1u;
    uint qh_sh_b = qh_sh_a + 4u;
    uint sc_base = 192u + (n << 3u) + is + (hi32 << 1u);
    uint x_off_a = (n << 7u) + (hi32 << 5u) + l0;
    uint x_off_b = x_off_a + 64u;

    float acc = 0.0f;
    for (uint blk = 0u; blk < n_blk; ++blk) {
        device const uchar* bp = w_row + ulong(blk) * 210ul;
        float d = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bp + 208u))));
        float sc_a = float(int(*(reinterpret_cast<device const char*>(bp + sc_base))));
        float sc_b = float(int(*(reinterpret_cast<device const char*>(bp + sc_base + 4u))));
        float da = d * sc_a;
        float db = d * sc_b;

        float4 w_a, w_b;
        q6k_unpack4(bp, ql_off, qh_off, qh_sh_a, qh_sh_b, w_a, w_b);

        uint x_base = blk << 8u;
        float4 x_a = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_a)));
        float4 x_b = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_b)));

        float s_a = w_a.x * x_a.x + w_a.y * x_a.y + w_a.z * x_a.z + w_a.w * x_a.w;
        float s_b = w_b.x * x_b.x + w_b.y * x_b.y + w_b.z * x_b.z + w_b.w * x_b.w;
        acc += da * s_a + db * s_b;
    }
    return simd_sum(acc);
}

inline void q6k_dot_row_pair(
    device const ushort* x_row,
    device const uchar* wg_row,
    device const uchar* wu_row,
    uint n_blk,
    uint lane,
    thread float& out_g,
    thread float& out_u
) {
    uint n = lane >> 4u;
    uint hi32 = (lane >> 3u) & 1u;
    uint l4 = lane & 7u;
    uint l0 = l4 << 2u;
    uint is = l4 >> 2u;
    uint ql_off = (n << 6u) + (hi32 << 5u) + l0;
    uint qh_off = 128u + (n << 5u) + l0;
    uint qh_sh_a = hi32 << 1u;
    uint qh_sh_b = qh_sh_a + 4u;
    uint sc_base = 192u + (n << 3u) + is + (hi32 << 1u);
    uint x_off_a = (n << 7u) + (hi32 << 5u) + l0;
    uint x_off_b = x_off_a + 64u;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint blk = 0u; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 210ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;

        uint x_base = blk << 8u;
        float4 x_a = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_a)));
        float4 x_b = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_b)));

        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg + 208u))));
        float dag = dg * float(int(*(reinterpret_cast<device const char*>(bg + sc_base))));
        float dbg = dg * float(int(*(reinterpret_cast<device const char*>(bg + sc_base + 4u))));
        float4 wg_a, wg_b;
        q6k_unpack4(bg, ql_off, qh_off, qh_sh_a, qh_sh_b, wg_a, wg_b);
        float s_ag = wg_a.x * x_a.x + wg_a.y * x_a.y + wg_a.z * x_a.z + wg_a.w * x_a.w;
        float s_bg = wg_b.x * x_b.x + wg_b.y * x_b.y + wg_b.z * x_b.z + wg_b.w * x_b.w;
        acc_g += dag * s_ag + dbg * s_bg;

        float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu + 208u))));
        float dau = du * float(int(*(reinterpret_cast<device const char*>(bu + sc_base))));
        float dbu = du * float(int(*(reinterpret_cast<device const char*>(bu + sc_base + 4u))));
        float4 wu_a, wu_b;
        q6k_unpack4(bu, ql_off, qh_off, qh_sh_a, qh_sh_b, wu_a, wu_b);
        float s_au = wu_a.x * x_a.x + wu_a.y * x_a.y + wu_a.z * x_a.z + wu_a.w * x_a.w;
        float s_bu = wu_b.x * x_b.x + wu_b.y * x_b.y + wu_b.z * x_b.z + wu_b.w * x_b.w;
        acc_u += dau * s_au + dbu * s_bu;
    }
    out_g = simd_sum(acc_g);
    out_u = simd_sum(acc_u);
}

// Native GGUF Q6_K T=1 decode GEMV (210 B / 256 wt).
// Grid: (ceil(rows / 4), 1, 1), Threadgroup: (128, 1, 1).
kernel void gemv_q6k_t1_bf16(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q6k [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_x * 4u + simd_id;
    if (row >= p.rows || p.t_count == 0u) {
        return;
    }
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 210ul;
    device const uchar* w_row = w_q6k + ulong(row) * row_stride;
    if (p.epilogue < 2u) {
        float total = q6k_dot_row(x, w_row, n_blk, lane);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), total, 0.0f, out_bf16, out_f32);
        }
    } else {
        device const uchar* wu_row = (p.use_hadamard != 0u)
            ? (w_up + ulong(row) * row_stride)
            : (w_row + ulong(p.rows) * row_stride);
        float g_val = 0.0f;
        float u_val = 0.0f;
        q6k_dot_row_pair(x, w_row, wu_row, n_blk, lane, g_val, u_val);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), g_val, u_val, out_bf16, out_f32);
        }
    }
}


// Native GGUF Q6_K 8-token weight-reusing linear (2 <= t < 16 or non-MMA fallback).
// Grid: (ceil(rows / 4), ceil(t_count / 8), 1), Threadgroup: (128, 1, 1).
kernel void linear_q6k_bf16(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q6k [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 4u + simd_id;
    uint t0 = tg_id.y * 8u;
    if (row >= p.rows || t0 >= p.t_count) {
        return;
    }
    uint nt = min(8u, p.t_count - t0);
    bool gated = p.epilogue >= 2u;
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 210ul;
    device const uchar* wg_row = w_q6k + ulong(row) * row_stride;
    device const uchar* wu_row = (p.use_hadamard != 0u)
        ? (w_up + ulong(row) * row_stride)
        : (wg_row + ulong(p.rows) * row_stride);

    uint n = lane >> 4u;
    uint hi32 = (lane >> 3u) & 1u;
    uint l4 = lane & 7u;
    uint l0 = l4 << 2u;
    uint is = l4 >> 2u;
    uint ql_off = (n << 6u) + (hi32 << 5u) + l0;
    uint qh_off = 128u + (n << 5u) + l0;
    uint qh_sh_a = hi32 << 1u;
    uint qh_sh_b = qh_sh_a + 4u;
    uint sc_base = 192u + (n << 3u) + is + (hi32 << 1u);
    uint x_off_a = (n << 7u) + (hi32 << 5u) + l0;
    uint x_off_b = x_off_a + 64u;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint blk = 0u; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 210ul;
        device const uchar* bg = wg_row + b_off;
        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg + 208u))));
        float dag = dg * float(int(*(reinterpret_cast<device const char*>(bg + sc_base))));
        float dbg = dg * float(int(*(reinterpret_cast<device const char*>(bg + sc_base + 4u))));
        float4 wg_a, wg_b;
        q6k_unpack4(bg, ql_off, qh_off, qh_sh_a, qh_sh_b, wg_a, wg_b);

        float dau = 0.0f, dbu = 0.0f;
        float4 wu_a = float4(0.0f);
        float4 wu_b = float4(0.0f);
        if (gated) {
            device const uchar* bu = wu_row + b_off;
            float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu + 208u))));
            dau = du * float(int(*(reinterpret_cast<device const char*>(bu + sc_base))));
            dbu = du * float(int(*(reinterpret_cast<device const char*>(bu + sc_base + 4u))));
            q6k_unpack4(bu, ql_off, qh_off, qh_sh_a, qh_sh_b, wu_a, wu_b);
        }

        uint x_base = blk << 8u;
        for (uint ti = 0u; ti < nt; ++ti) {
            device const ushort* xr = x + ulong(t0 + ti) * ulong(p.cols) + ulong(x_base);
            float4 x_a = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(xr + x_off_a)));
            float4 x_b = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(xr + x_off_b)));

            float s_ag = wg_a.x * x_a.x + wg_a.y * x_a.y + wg_a.z * x_a.z + wg_a.w * x_a.w;
            float s_bg = wg_b.x * x_b.x + wg_b.y * x_b.y + wg_b.z * x_b.z + wg_b.w * x_b.w;
            acc_g[ti] += dag * s_ag + dbg * s_bg;

            if (gated) {
                float s_au = wu_a.x * x_a.x + wu_a.y * x_a.y + wu_a.z * x_a.z + wu_a.w * x_a.w;
                float s_bu = wu_b.x * x_b.x + wu_b.y * x_b.y + wu_b.z * x_b.z + wu_b.w * x_b.w;
                acc_u[ti] += dau * s_au + dbu * s_bu;
            }
        }
    }

    for (uint ti = 0u; ti < nt; ++ti) {
        float g_val = simd_sum(acc_g[ti]);
        float u_val = gated ? simd_sum(acc_u[ti]) : 0.0f;
        if (lane == 0u) {
            write_gguf_native_out(
                p.epilogue,
                ulong(t0 + ti) * ulong(p.rows) + ulong(row),
                g_val,
                u_val,
                out_bf16,
                out_f32
            );
        }
    }
}

inline void q6k_decode_tile64(
    device const uchar* bp,
    bool valid_r,
    float d,
    uint il,
    uint ri,
    uint qi,
    threadgroup half* tg_w
) {
    uint hi32 = qi >> 1u;
    uint is = qi & 1u;
    uint l_base = is << 4u;
    uint k_base = (hi32 << 5u) + l_base;
    if (valid_r) {
        uint n = il >> 1u;
        uint use_q34 = il & 1u;
        uint sc_idx = (n << 3u) + (use_q34 << 2u) + (hi32 << 1u) + is;
        float dl = d * float(int(*(reinterpret_cast<device const char*>(bp + 192u + sc_idx))));
        uint ql_off = (n << 6u) + (hi32 << 5u) + l_base;
        uint qh_off = 128u + (n << 5u) + l_base;
        uint ql_shift = use_q34 << 2u;
        uint qh_shift = (use_q34 << 2u) + (hi32 << 1u);
        for (uint j = 0u; j < 8u; ++j) {
            uint ql_p = uint(*(reinterpret_cast<device const ushort*>(bp + ql_off + (j << 1u))));
            uint qh_p = uint(*(reinterpret_cast<device const ushort*>(bp + qh_off + (j << 1u))));
            int q0 = int(((ql_p >> ql_shift) & 0xFu) | (((qh_p >> qh_shift) & 3u) << 4u)) - 32;
            int q1 = int(((ql_p >> (8u + ql_shift)) & 0xFu) | (((qh_p >> (8u + qh_shift)) & 3u) << 4u)) - 32;
            tg_w[((k_base + (j << 1u)) << 5u) + ri] = clamp_f32_to_half(dl * float(q0));
            tg_w[((k_base + (j << 1u) + 1u) << 5u) + ri] = clamp_f32_to_half(dl * float(q1));
        }
    } else {
        for (uint j = 0u; j < 16u; ++j) {
            tg_w[((k_base + j) << 5u) + ri] = half(0.0f);
        }
    }
}

// Native GGUF Q6_K simdgroup_matrix 8x8 prefill GEMM (t_count >= 16): BM=32, BN=32, BK=64 (8 KB TG tile).
// Grid: (ceil(rows / 32), ceil(t_count / 32), 1), Threadgroup: (128, 1, 1).
kernel void gemm_mma_q6k(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q6k [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_a[1024];
    threadgroup float tg_b[1024];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_a);
    threadgroup half* tg_w = reinterpret_cast<threadgroup half*>(tg_b);

    uint r0 = tg_id.x * 32u;
    uint t0 = tg_id.y * 32u;
    if (r0 >= p.rows || t0 >= p.t_count) {
        return;
    }

    bool gated = p.epilogue >= 2u;
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 210ul;

    uint ti = tid >> 2u;
    uint qi = tid & 3u;
    uint gt = t0 + ti;
    uint gr = r0 + ti;
    bool valid_t = gt < p.t_count;
    bool valid_r = gr < p.rows;
    device const ushort* x_row = valid_t ? (x + ulong(gt) * ulong(p.cols)) : x;
    device const uchar* wg_row = valid_r ? (w_q6k + ulong(gr) * row_stride) : w_q6k;
    device const uchar* wu_row = valid_r
        ? ((p.use_hadamard != 0u) ? (w_up + ulong(gr) * row_stride) : (wg_row + ulong(p.rows) * row_stride))
        : w_q6k;

    uint sg_t = (simd_id >> 1u) * 16u;
    uint sg_r = (simd_id & 1u) * 16u;

    simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 210ul;
        device const uchar* bg = wg_row + b_off;
        float dg = 0.0f;
        if (valid_r) {
            dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg + 208u))));
        }

        device const uchar* bu = wu_row + b_off;
        float du = 0.0f;
        if (gated && valid_r) {
            du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu + 208u))));
        }

        for (uint il = 0u; il < 4u; ++il) {
            uint x_k0 = (blk << 8u) + (il << 6u);
            gguf_load_x_tile64(x_row, valid_t, x_k0, ti, qi, tg_x);
            q6k_decode_tile64(bg, valid_r, dg, il, ti, qi, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gguf_mma_step64(tg_x, tg_w, sg_t, sg_r, c00, c01, c10, c11);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (gated) {
                q6k_decode_tile64(bu, valid_r, du, il, ti, qi, tg_w);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                gguf_mma_step64(tg_x, tg_w, sg_t, sg_r, u00, u01, u10, u11);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    gguf_mma_store_epilogue(
        c00, c01, c10, c11, u00, u01, u10, u11,
        gated, tid, sg_t, sg_r, r0, t0, p, tg_a, tg_b, out_bf16, out_f32
    );
}

inline float q8_0_dot_row(
    device const ushort* x_row,
    device const uchar* w_row,
    uint n_blk,
    uint lane
) {
    uint sub_b = lane >> 3u;
    uint el = (lane & 7u) << 2u;
    uint n4 = n_blk & ~3u;
    float acc = 0.0f;
    for (uint b0 = 0u; b0 < n4; b0 += 4u) {
        uint blk = b0 + sub_b;
        device const uchar* bp = w_row + ulong(blk) * 34ul;
        float d = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bp))));
        packed_char4 qw = *(reinterpret_cast<device const packed_char4*>(bp + 2u + el));
        float4 xv = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + (blk << 5u) + el)));
        acc = fma(d, dot(float4(float(qw.x), float(qw.y), float(qw.z), float(qw.w)), xv), acc);
    }
    for (uint blk = n4; blk < n_blk; ++blk) {
        device const uchar* bp = w_row + ulong(blk) * 34ul;
        float d = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bp))));
        int q = int(*(reinterpret_cast<device const char*>(bp + 2u + lane)));
        float xv = bf16_to_f32(x_row[(blk << 5u) + lane]);
        acc = fma(d * float(q), xv, acc);
    }
    return simd_sum(acc);
}

inline void q8_0_dot_row_pair(
    device const ushort* x_row,
    device const uchar* wg_row,
    device const uchar* wu_row,
    uint n_blk,
    uint lane,
    thread float& out_g,
    thread float& out_u
) {
    uint sub_b = lane >> 3u;
    uint el = (lane & 7u) << 2u;
    uint n4 = n_blk & ~3u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint b0 = 0u; b0 < n4; b0 += 4u) {
        uint blk = b0 + sub_b;
        ulong b_off = ulong(blk) * 34ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;
        float4 xv = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + (blk << 5u) + el)));
        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        packed_char4 qg = *(reinterpret_cast<device const packed_char4*>(bg + 2u + el));
        acc_g = fma(dg, dot(float4(float(qg.x), float(qg.y), float(qg.z), float(qg.w)), xv), acc_g);
        float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
        packed_char4 qu = *(reinterpret_cast<device const packed_char4*>(bu + 2u + el));
        acc_u = fma(du, dot(float4(float(qu.x), float(qu.y), float(qu.z), float(qu.w)), xv), acc_u);
    }
    for (uint blk = n4; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 34ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;
        float xv = bf16_to_f32(x_row[(blk << 5u) + lane]);
        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        int qg = int(*(reinterpret_cast<device const char*>(bg + 2u + lane)));
        acc_g = fma(dg * float(qg), xv, acc_g);
        float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
        int qu = int(*(reinterpret_cast<device const char*>(bu + 2u + lane)));
        acc_u = fma(du * float(qu), xv, acc_u);
    }
    out_g = simd_sum(acc_g);
    out_u = simd_sum(acc_u);
}

// Native GGUF Q8_0 T=1 decode GEMV (34 B / 32 wt, any cols % 32 == 0).
// Grid: (ceil(rows / 4), 1, 1), Threadgroup: (128, 1, 1).
kernel void gemv_q8_0_t1_bf16(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q8 [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_x * 4u + simd_id;
    if (row >= p.rows || p.t_count == 0u) {
        return;
    }
    uint n_blk = p.cols >> 5u;
    ulong row_stride = ulong(n_blk) * 34ul;
    device const uchar* w_row = w_q8 + ulong(row) * row_stride;
    if (p.epilogue < 2u) {
        float total = q8_0_dot_row(x, w_row, n_blk, lane);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), total, 0.0f, out_bf16, out_f32);
        }
    } else {
        device const uchar* wu_row = (p.use_hadamard != 0u)
            ? (w_up + ulong(row) * row_stride)
            : (w_row + ulong(p.rows) * row_stride);
        float g_val = 0.0f;
        float u_val = 0.0f;
        q8_0_dot_row_pair(x, w_row, wu_row, n_blk, lane, g_val, u_val);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), g_val, u_val, out_bf16, out_f32);
        }
    }
}


// Native GGUF Q8_0 8-token weight-reusing linear (any cols % 32 == 0, bit-exact token-0 vs t=1).
// Grid: (ceil(rows / 4), ceil(t_count / 8), 1), Threadgroup: (128, 1, 1).
kernel void linear_q8_0_bf16(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q8 [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 4u + simd_id;
    uint t0 = tg_id.y * 8u;
    if (row >= p.rows || t0 >= p.t_count) {
        return;
    }
    uint nt = min(8u, p.t_count - t0);
    bool gated = p.epilogue >= 2u;
    uint n_blk = p.cols >> 5u;
    ulong row_stride = ulong(n_blk) * 34ul;
    device const uchar* wg_row = w_q8 + ulong(row) * row_stride;
    device const uchar* wu_row = (p.use_hadamard != 0u)
        ? (w_up + ulong(row) * row_stride)
        : (wg_row + ulong(p.rows) * row_stride);

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint blk = 0u; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 34ul;
        device const uchar* bg = wg_row + b_off;
        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        int qg = int(*(reinterpret_cast<device const char*>(bg + 2u + lane)));
        float wg_val = dg * float(qg);

        float wu_val = 0.0f;
        if (gated) {
            device const uchar* bu = wu_row + b_off;
            float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
            int qu = int(*(reinterpret_cast<device const char*>(bu + 2u + lane)));
            wu_val = du * float(qu);
        }

        uint x_off = (blk << 5u) + lane;
        for (uint ti = 0u; ti < nt; ++ti) {
            float xv = bf16_to_f32(x[ulong(t0 + ti) * ulong(p.cols) + ulong(x_off)]);
            acc_g[ti] = fma(wg_val, xv, acc_g[ti]);
            if (gated) {
                acc_u[ti] = fma(wu_val, xv, acc_u[ti]);
            }
        }
    }

    for (uint ti = 0u; ti < nt; ++ti) {
        float g_val = simd_sum(acc_g[ti]);
        float u_val = gated ? simd_sum(acc_u[ti]) : 0.0f;
        if (lane == 0u) {
            write_gguf_native_out(
                p.epilogue,
                ulong(t0 + ti) * ulong(p.rows) + ulong(row),
                g_val,
                u_val,
                out_bf16,
                out_f32
            );
        }
    }
}

inline void q8_0_decode_tile64(
    device const uchar* bp_pair,
    bool valid_r,
    uint ri,
    uint qi,
    threadgroup half* tg_w
) {
    uint sub_blk = qi >> 1u;
    uint q16 = (qi & 1u) << 4u;
    uint k_base = (sub_blk << 5u) + q16;
    if (valid_r) {
        device const uchar* bp = bp_pair + ulong(sub_blk) * 34ul;
        float d = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bp))));
        device const char* qs = reinterpret_cast<device const char*>(bp + 2u + q16);
        for (uint j = 0u; j < 16u; ++j) {
            tg_w[((k_base + j) << 5u) + ri] = clamp_f32_to_half(d * float(int(qs[j])));
        }
    } else {
        for (uint j = 0u; j < 16u; ++j) {
            tg_w[((k_base + j) << 5u) + ri] = half(0.0f);
        }
    }
}

// Native GGUF Q8_0 simdgroup_matrix 8x8 prefill GEMM (t_count >= 16, cols % 64 == 0): BM=32, BN=32, BK=64.
// Grid: (ceil(rows / 32), ceil(t_count / 32), 1), Threadgroup: (128, 1, 1).
kernel void gemm_mma_q8_0(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q8 [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_a[1024];
    threadgroup float tg_b[1024];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_a);
    threadgroup half* tg_w = reinterpret_cast<threadgroup half*>(tg_b);

    uint r0 = tg_id.x * 32u;
    uint t0 = tg_id.y * 32u;
    if (r0 >= p.rows || t0 >= p.t_count) {
        return;
    }

    bool gated = p.epilogue >= 2u;
    uint n_blk = p.cols >> 5u;
    ulong row_stride = ulong(n_blk) * 34ul;

    uint ti = tid >> 2u;
    uint qi = tid & 3u;
    uint gt = t0 + ti;
    uint gr = r0 + ti;
    bool valid_t = gt < p.t_count;
    bool valid_r = gr < p.rows;
    device const ushort* x_row = valid_t ? (x + ulong(gt) * ulong(p.cols)) : x;
    device const uchar* wg_row = valid_r ? (w_q8 + ulong(gr) * row_stride) : w_q8;
    device const uchar* wu_row = valid_r
        ? ((p.use_hadamard != 0u) ? (w_up + ulong(gr) * row_stride) : (wg_row + ulong(p.rows) * row_stride))
        : w_q8;

    uint sg_t = (simd_id >> 1u) * 16u;
    uint sg_r = (simd_id & 1u) * 16u;

    simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk + 1u < n_blk; blk += 2u) {
        ulong b_off = ulong(blk) * 34ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;
        uint x_k0 = blk << 5u;

        gguf_load_x_tile64(x_row, valid_t, x_k0, ti, qi, tg_x);
        q8_0_decode_tile64(bg, valid_r, ti, qi, tg_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gguf_mma_step64(tg_x, tg_w, sg_t, sg_r, c00, c01, c10, c11);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gated) {
            q8_0_decode_tile64(bu, valid_r, ti, qi, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gguf_mma_step64(tg_x, tg_w, sg_t, sg_r, u00, u01, u10, u11);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    gguf_mma_store_epilogue(
        c00, c01, c10, c11, u00, u01, u10, u11,
        gated, tid, sg_t, sg_r, r0, t0, p, tg_a, tg_b, out_bf16, out_f32
    );
}

inline float iq4nl_dot_row(
    device const ushort* x_row,
    device const uchar* w_row,
    uint n_blk,
    uint lane
) {
    uint sub_b = lane >> 2u;
    uint el4 = (lane & 3u) << 2u;
    uint n8 = n_blk & ~7u;
    float acc = 0.0f;
    for (uint b0 = 0u; b0 < n8; b0 += 8u) {
        uint blk = b0 + sub_b;
        device const uchar* bp = w_row + ulong(blk) * 18ul;
        float d = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bp))));
        packed_uchar4 q4 = *(reinterpret_cast<device const packed_uchar4*>(bp + 2u + el4));
        uint xb = (blk << 5u) + el4;
        float4 x_lo = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + xb)));
        float4 x_hi = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + xb + 16u)));
        float s_lo = IQ4NL_LUT_F32[q4.x & 0xFu] * x_lo.x
            + IQ4NL_LUT_F32[q4.y & 0xFu] * x_lo.y
            + IQ4NL_LUT_F32[q4.z & 0xFu] * x_lo.z
            + IQ4NL_LUT_F32[q4.w & 0xFu] * x_lo.w;
        float s_hi = IQ4NL_LUT_F32[q4.x >> 4u] * x_hi.x
            + IQ4NL_LUT_F32[q4.y >> 4u] * x_hi.y
            + IQ4NL_LUT_F32[q4.z >> 4u] * x_hi.z
            + IQ4NL_LUT_F32[q4.w >> 4u] * x_hi.w;
        acc = fma(d, s_lo + s_hi, acc);
    }
    uint el = lane & 15u;
    uint is_hi = lane >> 4u;
    for (uint blk = n8; blk < n_blk; ++blk) {
        device const uchar* bp = w_row + ulong(blk) * 18ul;
        float d = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bp))));
        uchar q_b = bp[2u + el];
        uint nib = (is_hi == 0u) ? (uint(q_b) & 0xFu) : (uint(q_b) >> 4u);
        float xv = bf16_to_f32(x_row[(blk << 5u) + lane]);
        acc = fma(d * IQ4NL_LUT_F32[nib], xv, acc);
    }
    return simd_sum(acc);
}

inline void iq4nl_dot_row_pair(
    device const ushort* x_row,
    device const uchar* wg_row,
    device const uchar* wu_row,
    uint n_blk,
    uint lane,
    thread float& out_g,
    thread float& out_u
) {
    uint sub_b = lane >> 2u;
    uint el4 = (lane & 3u) << 2u;
    uint n8 = n_blk & ~7u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint b0 = 0u; b0 < n8; b0 += 8u) {
        uint blk = b0 + sub_b;
        ulong b_off = ulong(blk) * 18ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;
        uint xb = (blk << 5u) + el4;
        float4 x_lo = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + xb)));
        float4 x_hi = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + xb + 16u)));

        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        packed_uchar4 q4g = *(reinterpret_cast<device const packed_uchar4*>(bg + 2u + el4));
        float s_log = IQ4NL_LUT_F32[q4g.x & 0xFu] * x_lo.x
            + IQ4NL_LUT_F32[q4g.y & 0xFu] * x_lo.y
            + IQ4NL_LUT_F32[q4g.z & 0xFu] * x_lo.z
            + IQ4NL_LUT_F32[q4g.w & 0xFu] * x_lo.w;
        float s_hig = IQ4NL_LUT_F32[q4g.x >> 4u] * x_hi.x
            + IQ4NL_LUT_F32[q4g.y >> 4u] * x_hi.y
            + IQ4NL_LUT_F32[q4g.z >> 4u] * x_hi.z
            + IQ4NL_LUT_F32[q4g.w >> 4u] * x_hi.w;
        acc_g = fma(dg, s_log + s_hig, acc_g);

        float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
        packed_uchar4 q4u = *(reinterpret_cast<device const packed_uchar4*>(bu + 2u + el4));
        float s_lou = IQ4NL_LUT_F32[q4u.x & 0xFu] * x_lo.x
            + IQ4NL_LUT_F32[q4u.y & 0xFu] * x_lo.y
            + IQ4NL_LUT_F32[q4u.z & 0xFu] * x_lo.z
            + IQ4NL_LUT_F32[q4u.w & 0xFu] * x_lo.w;
        float s_hiu = IQ4NL_LUT_F32[q4u.x >> 4u] * x_hi.x
            + IQ4NL_LUT_F32[q4u.y >> 4u] * x_hi.y
            + IQ4NL_LUT_F32[q4u.z >> 4u] * x_hi.z
            + IQ4NL_LUT_F32[q4u.w >> 4u] * x_hi.w;
        acc_u = fma(du, s_lou + s_hiu, acc_u);
    }
    uint el = lane & 15u;
    uint is_hi = lane >> 4u;
    for (uint blk = n8; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 18ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;
        float xv = bf16_to_f32(x_row[(blk << 5u) + lane]);
        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        uchar qbg = bg[2u + el];
        uint nibg = (is_hi == 0u) ? (uint(qbg) & 0xFu) : (uint(qbg) >> 4u);
        acc_g = fma(dg * IQ4NL_LUT_F32[nibg], xv, acc_g);
        float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
        uchar qbu = bu[2u + el];
        uint nibu = (is_hi == 0u) ? (uint(qbu) & 0xFu) : (uint(qbu) >> 4u);
        acc_u = fma(du * IQ4NL_LUT_F32[nibu], xv, acc_u);
    }
    out_g = simd_sum(acc_g);
    out_u = simd_sum(acc_u);
}

// Native GGUF IQ4_NL T=1 decode GEMV (18 B / 32 wt, any cols % 32 == 0).
// Grid: (ceil(rows / 4), 1, 1), Threadgroup: (128, 1, 1).
kernel void gemv_iq4nl_t1_bf16(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_iq4nl [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_x * 4u + simd_id;
    if (row >= p.rows || p.t_count == 0u) {
        return;
    }
    uint n_blk = p.cols >> 5u;
    ulong row_stride = ulong(n_blk) * 18ul;
    device const uchar* w_row = w_iq4nl + ulong(row) * row_stride;
    if (p.epilogue < 2u) {
        float total = iq4nl_dot_row(x, w_row, n_blk, lane);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), total, 0.0f, out_bf16, out_f32);
        }
    } else {
        device const uchar* wu_row = (p.use_hadamard != 0u)
            ? (w_up + ulong(row) * row_stride)
            : (w_row + ulong(p.rows) * row_stride);
        float g_val = 0.0f;
        float u_val = 0.0f;
        iq4nl_dot_row_pair(x, w_row, wu_row, n_blk, lane, g_val, u_val);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), g_val, u_val, out_bf16, out_f32);
        }
    }
}


// Native GGUF IQ4_NL 8-token weight-reusing linear (bit-exact token-0 vs t=1).
// Grid: (ceil(rows / 4), ceil(t_count / 8), 1), Threadgroup: (128, 1, 1).
kernel void linear_iq4nl_bf16(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_iq4nl [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 4u + simd_id;
    uint t0 = tg_id.y * 8u;
    if (row >= p.rows || t0 >= p.t_count) {
        return;
    }
    uint nt = min(8u, p.t_count - t0);
    bool gated = p.epilogue >= 2u;
    uint n_blk = p.cols >> 5u;
    ulong row_stride = ulong(n_blk) * 18ul;
    device const uchar* wg_row = w_iq4nl + ulong(row) * row_stride;
    device const uchar* wu_row = (p.use_hadamard != 0u)
        ? (w_up + ulong(row) * row_stride)
        : (wg_row + ulong(p.rows) * row_stride);

    uint el = lane & 15u;
    uint is_hi = lane >> 4u;
    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint blk = 0u; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 18ul;
        device const uchar* bg = wg_row + b_off;
        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        uchar qbg = bg[2u + el];
        uint nibg = (is_hi == 0u) ? (uint(qbg) & 0xFu) : (uint(qbg) >> 4u);
        float wg_val = dg * IQ4NL_LUT_F32[nibg];

        float wu_val = 0.0f;
        if (gated) {
            device const uchar* bu = wu_row + b_off;
            float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
            uchar qbu = bu[2u + el];
            uint nibu = (is_hi == 0u) ? (uint(qbu) & 0xFu) : (uint(qbu) >> 4u);
            wu_val = du * IQ4NL_LUT_F32[nibu];
        }

        uint x_off = (blk << 5u) + lane;
        for (uint ti = 0u; ti < nt; ++ti) {
            float xv = bf16_to_f32(x[ulong(t0 + ti) * ulong(p.cols) + ulong(x_off)]);
            acc_g[ti] = fma(wg_val, xv, acc_g[ti]);
            if (gated) {
                acc_u[ti] = fma(wu_val, xv, acc_u[ti]);
            }
        }
    }

    for (uint ti = 0u; ti < nt; ++ti) {
        float g_val = simd_sum(acc_g[ti]);
        float u_val = gated ? simd_sum(acc_u[ti]) : 0.0f;
        if (lane == 0u) {
            write_gguf_native_out(
                p.epilogue,
                ulong(t0 + ti) * ulong(p.rows) + ulong(row),
                g_val,
                u_val,
                out_bf16,
                out_f32
            );
        }
    }
}

inline void iq4nl_decode_tile64(
    device const uchar* bp_pair,
    bool valid_r,
    uint ri,
    uint qi,
    threadgroup half* tg_w
) {
    uint sub_blk = qi >> 1u;
    uint is_hi = qi & 1u;
    uint k_base = (sub_blk << 5u) + (is_hi << 4u);
    if (valid_r) {
        device const uchar* bp = bp_pair + ulong(sub_blk) * 18ul;
        float d = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bp))));
        for (uint g = 0u; g < 16u; g += 4u) {
            packed_uchar4 q4 = *(reinterpret_cast<device const packed_uchar4*>(bp + 2u + g));
            uint n0 = (is_hi == 0u) ? (uint(q4.x) & 0xFu) : (uint(q4.x) >> 4u);
            uint n1 = (is_hi == 0u) ? (uint(q4.y) & 0xFu) : (uint(q4.y) >> 4u);
            uint n2 = (is_hi == 0u) ? (uint(q4.z) & 0xFu) : (uint(q4.z) >> 4u);
            uint n3 = (is_hi == 0u) ? (uint(q4.w) & 0xFu) : (uint(q4.w) >> 4u);
            tg_w[((k_base + g + 0u) << 5u) + ri] = clamp_f32_to_half(d * IQ4NL_LUT_F32[n0]);
            tg_w[((k_base + g + 1u) << 5u) + ri] = clamp_f32_to_half(d * IQ4NL_LUT_F32[n1]);
            tg_w[((k_base + g + 2u) << 5u) + ri] = clamp_f32_to_half(d * IQ4NL_LUT_F32[n2]);
            tg_w[((k_base + g + 3u) << 5u) + ri] = clamp_f32_to_half(d * IQ4NL_LUT_F32[n3]);
        }
    } else {
        for (uint j = 0u; j < 16u; ++j) {
            tg_w[((k_base + j) << 5u) + ri] = half(0.0f);
        }
    }
}

// Native GGUF IQ4_NL simdgroup_matrix 8x8 prefill GEMM (t_count >= 16, cols % 64 == 0): BM=32, BN=32, BK=64.
// Grid: (ceil(rows / 32), ceil(t_count / 32), 1), Threadgroup: (128, 1, 1).
kernel void gemm_mma_iq4nl(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_iq4nl [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_a[1024];
    threadgroup float tg_b[1024];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_a);
    threadgroup half* tg_w = reinterpret_cast<threadgroup half*>(tg_b);

    uint r0 = tg_id.x * 32u;
    uint t0 = tg_id.y * 32u;
    if (r0 >= p.rows || t0 >= p.t_count) {
        return;
    }

    bool gated = p.epilogue >= 2u;
    uint n_blk = p.cols >> 5u;
    ulong row_stride = ulong(n_blk) * 18ul;

    uint ti = tid >> 2u;
    uint qi = tid & 3u;
    uint gt = t0 + ti;
    uint gr = r0 + ti;
    bool valid_t = gt < p.t_count;
    bool valid_r = gr < p.rows;
    device const ushort* x_row = valid_t ? (x + ulong(gt) * ulong(p.cols)) : x;
    device const uchar* wg_row = valid_r ? (w_iq4nl + ulong(gr) * row_stride) : w_iq4nl;
    device const uchar* wu_row = valid_r
        ? ((p.use_hadamard != 0u) ? (w_up + ulong(gr) * row_stride) : (wg_row + ulong(p.rows) * row_stride))
        : w_iq4nl;

    uint sg_t = (simd_id >> 1u) * 16u;
    uint sg_r = (simd_id & 1u) * 16u;

    simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk + 1u < n_blk; blk += 2u) {
        ulong b_off = ulong(blk) * 18ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;
        uint x_k0 = blk << 5u;

        gguf_load_x_tile64(x_row, valid_t, x_k0, ti, qi, tg_x);
        iq4nl_decode_tile64(bg, valid_r, ti, qi, tg_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gguf_mma_step64(tg_x, tg_w, sg_t, sg_r, c00, c01, c10, c11);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gated) {
            iq4nl_decode_tile64(bu, valid_r, ti, qi, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gguf_mma_step64(tg_x, tg_w, sg_t, sg_r, u00, u01, u10, u11);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    gguf_mma_store_epilogue(
        c00, c01, c10, c11, u00, u01, u10, u11,
        gated, tid, sg_t, sg_r, r0, t0, p, tg_a, tg_b, out_bf16, out_f32
    );
}

inline void gguf_mma_few_step64(
    threadgroup const half* tg_x,
    threadgroup const half* tg_w,
    bool two_row_tiles,
    uint sg_t,
    uint sg_r,
    thread simdgroup_matrix<float, 8, 8>& c00,
    thread simdgroup_matrix<float, 8, 8>& c01
) {
    for (uint kk = 0u; kk < 64u; kk += 8u) {
        simdgroup_matrix<half, 8, 8> a0, b0;
        simdgroup_load(a0, tg_x + (sg_t << 6u) + kk, 64);
        simdgroup_load(b0, tg_w + (kk << 5u) + sg_r, 32);
        simdgroup_multiply_accumulate(c00, a0, b0, c00);
        if (two_row_tiles) {
            simdgroup_matrix<half, 8, 8> b1;
            simdgroup_load(b1, tg_w + (kk << 5u) + sg_r + 8u, 32);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
        }
    }
}

inline void gguf_mma_few_store(
    simdgroup_matrix<float, 8, 8> c00,
    simdgroup_matrix<float, 8, 8> c01,
    simdgroup_matrix<float, 8, 8> u00,
    simdgroup_matrix<float, 8, 8> u01,
    bool two_row_tiles,
    bool gated,
    uint tid,
    uint sg_t,
    uint sg_r,
    uint r0,
    uint t_n,
    uint k_splits,
    uint split_z,
    constant MslLinearParams& p,
    threadgroup float* tg_a,
    threadgroup float* tg_b,
    device ushort* out_bf16,
    device float* out_f32
) {
    simdgroup_store(c00, tg_a + (sg_t << 5u) + sg_r, 32);
    if (two_row_tiles) {
        simdgroup_store(c01, tg_a + (sg_t << 5u) + sg_r + 8u, 32);
    }
    if (gated) {
        simdgroup_store(u00, tg_b + (sg_t << 5u) + sg_r, 32);
        if (two_row_tiles) {
            simdgroup_store(u01, tg_b + (sg_t << 5u) + sg_r + 8u, 32);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_out = t_n * 32u;
    for (uint idx = tid; idx < total_out; idx += 128u) {
        uint ti = idx >> 5u;
        uint ri = idx & 31u;
        uint gr = r0 + ri;
        if (gr < p.rows) {
            float g_val = tg_a[idx];
            if (k_splits > 1u) {
                ulong p_idx = (ulong(split_z) * ulong(p.t_count) + ulong(ti)) * ulong(p.rows) + ulong(gr);
                out_f32[p_idx] = g_val;
            } else {
                ulong out_idx = ulong(ti) * ulong(p.rows) + ulong(gr);
                float u_val = gated ? tg_b[idx] : 0.0f;
                write_gguf_native_out(p.epilogue, out_idx, g_val, u_val, out_bf16, out_f32);
            }
        }
    }
}

// Lane-direct few-row simdgroup_matrix MMA for Q4_K (T=2..15) with dynamic Split-K (p._pad0).
// Grid: (ceil(rows / 32), 1, max(p._pad0, 1)), Threadgroup: (128, 1, 1).
kernel void gemm_mma_few_q4k(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q4k [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_a[1024];
    threadgroup float tg_b[1024];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_a);
    threadgroup half* tg_w = reinterpret_cast<threadgroup half*>(tg_b);

    uint r0 = tg_id.x * 32u;
    uint t_n = min(p.t_count, 16u);
    if (r0 >= p.rows || t_n == 0u) {
        return;
    }

    uint k_splits = max(p._pad0, 1u);
    bool two_row_tiles = t_n > 8u;
    bool gated = (k_splits == 1u) && (p.epilogue >= 2u);
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 144ul;
    uint blk_per_split = (n_blk + k_splits - 1u) / k_splits;
    uint blk_start = min(tg_id.z * blk_per_split, n_blk);
    uint blk_end = min((tg_id.z + 1u) * blk_per_split, n_blk);

    uint ti = tid >> 2u;
    uint qi = tid & 3u;
    bool valid_t = ti < t_n;
    bool valid_r = (r0 + ti) < p.rows;
    device const ushort* x_row = valid_t ? (x + ulong(ti) * ulong(p.cols)) : x;
    device const uchar* wg_row = valid_r ? (w_q4k + ulong(r0 + ti) * row_stride) : w_q4k;
    device const uchar* wu_row = valid_r
        ? ((p.use_hadamard != 0u) ? (w_up + ulong(r0 + ti) * row_stride) : (wg_row + ulong(p.rows) * row_stride))
        : w_q4k;

    uint sg_t = two_row_tiles ? ((simd_id >> 1u) * 8u) : 0u;
    uint sg_r = two_row_tiles ? ((simd_id & 1u) * 16u) : (simd_id * 8u);

    simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = blk_start; blk < blk_end; ++blk) {
        ulong b_off = ulong(blk) * 144ul;
        device const uchar* bg = wg_row + b_off;
        float dg = 0.0f, dming = 0.0f;
        uint sc0g = 0u, sc1g = 0u, sc2g = 0u;
        if (valid_r) {
            dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
            dming = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg + 2u))));
            sc0g = *(reinterpret_cast<device const uint*>(bg + 4u));
            sc1g = *(reinterpret_cast<device const uint*>(bg + 8u));
            sc2g = *(reinterpret_cast<device const uint*>(bg + 12u));
        }

        device const uchar* bu = wu_row + b_off;
        float du = 0.0f, dminu = 0.0f;
        uint sc0u = 0u, sc1u = 0u, sc2u = 0u;
        if (gated && valid_r) {
            du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
            dminu = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu + 2u))));
            sc0u = *(reinterpret_cast<device const uint*>(bu + 4u));
            sc1u = *(reinterpret_cast<device const uint*>(bu + 8u));
            sc2u = *(reinterpret_cast<device const uint*>(bu + 12u));
        }

        for (uint il = 0u; il < 4u; ++il) {
            uint x_k0 = (blk << 8u) + (il << 6u);
            if (ti < 16u) {
                gguf_load_x_tile64(x_row, valid_t, x_k0, ti, qi, tg_x);
            }
            q4k_decode_tile64(bg, valid_r, dg, dming, sc0g, sc1g, sc2g, il, ti, qi, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gguf_mma_few_step64(tg_x, tg_w, two_row_tiles, sg_t, sg_r, c00, c01);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (gated) {
                q4k_decode_tile64(bu, valid_r, du, dminu, sc0u, sc1u, sc2u, il, ti, qi, tg_w);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                gguf_mma_few_step64(tg_x, tg_w, two_row_tiles, sg_t, sg_r, u00, u01);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    gguf_mma_few_store(
        c00, c01, u00, u01, two_row_tiles, gated,
        tid, sg_t, sg_r, r0, t_n, k_splits, tg_id.z,
        p, tg_a, tg_b, out_bf16, out_f32
    );
}

// Lane-direct few-row simdgroup_matrix MMA for Q5_K (T=2..15) with dynamic Split-K (p._pad0).
// Grid: (ceil(rows / 32), 1, max(p._pad0, 1)), Threadgroup: (128, 1, 1).
kernel void gemm_mma_few_q5k(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q5k [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_a[1024];
    threadgroup float tg_b[1024];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_a);
    threadgroup half* tg_w = reinterpret_cast<threadgroup half*>(tg_b);

    uint r0 = tg_id.x * 32u;
    uint t_n = min(p.t_count, 16u);
    if (r0 >= p.rows || t_n == 0u) {
        return;
    }

    uint k_splits = max(p._pad0, 1u);
    bool two_row_tiles = t_n > 8u;
    bool gated = (k_splits == 1u) && (p.epilogue >= 2u);
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 176ul;
    uint blk_per_split = (n_blk + k_splits - 1u) / k_splits;
    uint blk_start = min(tg_id.z * blk_per_split, n_blk);
    uint blk_end = min((tg_id.z + 1u) * blk_per_split, n_blk);

    uint ti = tid >> 2u;
    uint qi = tid & 3u;
    bool valid_t = ti < t_n;
    bool valid_r = (r0 + ti) < p.rows;
    device const ushort* x_row = valid_t ? (x + ulong(ti) * ulong(p.cols)) : x;
    device const uchar* wg_row = valid_r ? (w_q5k + ulong(r0 + ti) * row_stride) : w_q5k;
    device const uchar* wu_row = valid_r
        ? ((p.use_hadamard != 0u) ? (w_up + ulong(r0 + ti) * row_stride) : (wg_row + ulong(p.rows) * row_stride))
        : w_q5k;

    uint sg_t = two_row_tiles ? ((simd_id >> 1u) * 8u) : 0u;
    uint sg_r = two_row_tiles ? ((simd_id & 1u) * 16u) : (simd_id * 8u);

    simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = blk_start; blk < blk_end; ++blk) {
        ulong b_off = ulong(blk) * 176ul;
        device const uchar* bg = wg_row + b_off;
        float dg = 0.0f, dming = 0.0f;
        uint sc0g = 0u, sc1g = 0u, sc2g = 0u;
        if (valid_r) {
            dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
            dming = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg + 2u))));
            sc0g = *(reinterpret_cast<device const uint*>(bg + 4u));
            sc1g = *(reinterpret_cast<device const uint*>(bg + 8u));
            sc2g = *(reinterpret_cast<device const uint*>(bg + 12u));
        }

        device const uchar* bu = wu_row + b_off;
        float du = 0.0f, dminu = 0.0f;
        uint sc0u = 0u, sc1u = 0u, sc2u = 0u;
        if (gated && valid_r) {
            du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
            dminu = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu + 2u))));
            sc0u = *(reinterpret_cast<device const uint*>(bu + 4u));
            sc1u = *(reinterpret_cast<device const uint*>(bu + 8u));
            sc2u = *(reinterpret_cast<device const uint*>(bu + 12u));
        }

        for (uint il = 0u; il < 4u; ++il) {
            uint x_k0 = (blk << 8u) + (il << 6u);
            if (ti < 16u) {
                gguf_load_x_tile64(x_row, valid_t, x_k0, ti, qi, tg_x);
            }
            q5k_decode_tile64(bg, valid_r, dg, dming, sc0g, sc1g, sc2g, il, ti, qi, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gguf_mma_few_step64(tg_x, tg_w, two_row_tiles, sg_t, sg_r, c00, c01);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (gated) {
                q5k_decode_tile64(bu, valid_r, du, dminu, sc0u, sc1u, sc2u, il, ti, qi, tg_w);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                gguf_mma_few_step64(tg_x, tg_w, two_row_tiles, sg_t, sg_r, u00, u01);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    gguf_mma_few_store(
        c00, c01, u00, u01, two_row_tiles, gated,
        tid, sg_t, sg_r, r0, t_n, k_splits, tg_id.z,
        p, tg_a, tg_b, out_bf16, out_f32
    );
}

// Lane-direct few-row simdgroup_matrix MMA for Q6_K (T=2..15) with dynamic Split-K (p._pad0).
// Grid: (ceil(rows / 32), 1, max(p._pad0, 1)), Threadgroup: (128, 1, 1).
kernel void gemm_mma_few_q6k(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q6k [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_a[1024];
    threadgroup float tg_b[1024];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_a);
    threadgroup half* tg_w = reinterpret_cast<threadgroup half*>(tg_b);

    uint r0 = tg_id.x * 32u;
    uint t_n = min(p.t_count, 16u);
    if (r0 >= p.rows || t_n == 0u) {
        return;
    }

    uint k_splits = max(p._pad0, 1u);
    bool two_row_tiles = t_n > 8u;
    bool gated = (k_splits == 1u) && (p.epilogue >= 2u);
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 210ul;
    uint blk_per_split = (n_blk + k_splits - 1u) / k_splits;
    uint blk_start = min(tg_id.z * blk_per_split, n_blk);
    uint blk_end = min((tg_id.z + 1u) * blk_per_split, n_blk);

    uint ti = tid >> 2u;
    uint qi = tid & 3u;
    bool valid_t = ti < t_n;
    bool valid_r = (r0 + ti) < p.rows;
    device const ushort* x_row = valid_t ? (x + ulong(ti) * ulong(p.cols)) : x;
    device const uchar* wg_row = valid_r ? (w_q6k + ulong(r0 + ti) * row_stride) : w_q6k;
    device const uchar* wu_row = valid_r
        ? ((p.use_hadamard != 0u) ? (w_up + ulong(r0 + ti) * row_stride) : (wg_row + ulong(p.rows) * row_stride))
        : w_q6k;

    uint sg_t = two_row_tiles ? ((simd_id >> 1u) * 8u) : 0u;
    uint sg_r = two_row_tiles ? ((simd_id & 1u) * 16u) : (simd_id * 8u);

    simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = blk_start; blk < blk_end; ++blk) {
        ulong b_off = ulong(blk) * 210ul;
        device const uchar* bg = wg_row + b_off;
        float dg = 0.0f;
        if (valid_r) {
            dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg + 208u))));
        }
        device const uchar* bu = wu_row + b_off;
        float du = 0.0f;
        if (gated && valid_r) {
            du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu + 208u))));
        }

        for (uint il = 0u; il < 4u; ++il) {
            uint x_k0 = (blk << 8u) + (il << 6u);
            if (ti < 16u) {
                gguf_load_x_tile64(x_row, valid_t, x_k0, ti, qi, tg_x);
            }
            q6k_decode_tile64(bg, valid_r, dg, il, ti, qi, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gguf_mma_few_step64(tg_x, tg_w, two_row_tiles, sg_t, sg_r, c00, c01);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (gated) {
                q6k_decode_tile64(bu, valid_r, du, il, ti, qi, tg_w);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                gguf_mma_few_step64(tg_x, tg_w, two_row_tiles, sg_t, sg_r, u00, u01);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    gguf_mma_few_store(
        c00, c01, u00, u01, two_row_tiles, gated,
        tid, sg_t, sg_r, r0, t_n, k_splits, tg_id.z,
        p, tg_a, tg_b, out_bf16, out_f32
    );
}

// Lane-direct few-row simdgroup_matrix MMA for Q8_0 (T=2..15) with dynamic Split-K (p._pad0).
// Grid: (ceil(rows / 32), 1, max(p._pad0, 1)), Threadgroup: (128, 1, 1).
kernel void gemm_mma_few_q8_0(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q8 [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_a[1024];
    threadgroup float tg_b[1024];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_a);
    threadgroup half* tg_w = reinterpret_cast<threadgroup half*>(tg_b);

    uint r0 = tg_id.x * 32u;
    uint t_n = min(p.t_count, 16u);
    if (r0 >= p.rows || t_n == 0u) {
        return;
    }

    uint k_splits = max(p._pad0, 1u);
    bool two_row_tiles = t_n > 8u;
    bool gated = (k_splits == 1u) && (p.epilogue >= 2u);
    uint n_blk = p.cols >> 5u;
    uint n_pairs = n_blk >> 1u;
    ulong row_stride = ulong(n_blk) * 34ul;
    uint pairs_per_split = (n_pairs + k_splits - 1u) / k_splits;
    uint pair_start = min(tg_id.z * pairs_per_split, n_pairs);
    uint pair_end = min((tg_id.z + 1u) * pairs_per_split, n_pairs);

    uint ti = tid >> 2u;
    uint qi = tid & 3u;
    bool valid_t = ti < t_n;
    bool valid_r = (r0 + ti) < p.rows;
    device const ushort* x_row = valid_t ? (x + ulong(ti) * ulong(p.cols)) : x;
    device const uchar* wg_row = valid_r ? (w_q8 + ulong(r0 + ti) * row_stride) : w_q8;
    device const uchar* wu_row = valid_r
        ? ((p.use_hadamard != 0u) ? (w_up + ulong(r0 + ti) * row_stride) : (wg_row + ulong(p.rows) * row_stride))
        : w_q8;

    uint sg_t = two_row_tiles ? ((simd_id >> 1u) * 8u) : 0u;
    uint sg_r = two_row_tiles ? ((simd_id & 1u) * 16u) : (simd_id * 8u);

    simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint pair = pair_start; pair < pair_end; ++pair) {
        uint blk = pair << 1u;
        ulong b_off = ulong(blk) * 34ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;
        uint x_k0 = blk << 5u;

        if (ti < 16u) {
            gguf_load_x_tile64(x_row, valid_t, x_k0, ti, qi, tg_x);
        }
        q8_0_decode_tile64(bg, valid_r, ti, qi, tg_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gguf_mma_few_step64(tg_x, tg_w, two_row_tiles, sg_t, sg_r, c00, c01);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gated) {
            q8_0_decode_tile64(bu, valid_r, ti, qi, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gguf_mma_few_step64(tg_x, tg_w, two_row_tiles, sg_t, sg_r, u00, u01);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    gguf_mma_few_store(
        c00, c01, u00, u01, two_row_tiles, gated,
        tid, sg_t, sg_r, r0, t_n, k_splits, tg_id.z,
        p, tg_a, tg_b, out_bf16, out_f32
    );
}

// Lane-direct few-row simdgroup_matrix MMA for IQ4_XS (T=2..16) with dynamic Split-K (p._pad0).
// Grid: (ceil(rows / 32), 1, max(p._pad0, 1)), Threadgroup: (128, 1, 1).
kernel void gemm_mma_few_iq4xs(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_iq4xs [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_a[1024];
    threadgroup float tg_b[1024];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_a);
    threadgroup half* tg_w = reinterpret_cast<threadgroup half*>(tg_b);

    uint r0 = tg_id.x * 32u;
    uint t_n = min(p.t_count, 16u);
    if (r0 >= p.rows || t_n == 0u) {
        return;
    }

    uint k_splits = max(p._pad0, 1u);
    bool two_row_tiles = t_n > 8u;
    bool gated = (k_splits == 1u) && (p.epilogue >= 2u);
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 136ul;
    uint blk_per_split = (n_blk + k_splits - 1u) / k_splits;
    uint blk_start = min(tg_id.z * blk_per_split, n_blk);
    uint blk_end = min((tg_id.z + 1u) * blk_per_split, n_blk);

    uint ti = tid >> 2u;
    uint qi = tid & 3u;
    bool valid_t = ti < t_n;
    bool valid_r = (r0 + ti) < p.rows;
    device const ushort* x_row = valid_t ? (x + ulong(ti) * ulong(p.cols)) : x;
    device const uchar* wg_row = valid_r ? (w_iq4xs + ulong(r0 + ti) * row_stride) : w_iq4xs;
    device const uchar* wu_row = valid_r
        ? ((p.use_hadamard != 0u) ? (w_up + ulong(r0 + ti) * row_stride) : (wg_row + ulong(p.rows) * row_stride))
        : w_iq4xs;

    uint sg_t = two_row_tiles ? ((simd_id >> 1u) * 8u) : 0u;
    uint sg_r = two_row_tiles ? ((simd_id & 1u) * 16u) : (simd_id * 8u);

    simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint x_lim = two_row_tiles ? 16u : 8u;
    for (uint blk = blk_start; blk < blk_end; ++blk) {
        ulong b_off = ulong(blk) * 136ul;
        device const uchar* bg = wg_row + b_off;
        float dg = 0.0f;
        uint shg = 0u, slg = 0u;
        if (valid_r) {
            dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
            shg = uint(*(reinterpret_cast<device const ushort*>(bg + 2u)));
            slg = *(reinterpret_cast<device const uint*>(bg + 4u));
        }

        device const uchar* bu = wu_row + b_off;
        float du = 0.0f;
        uint shu = 0u, slu = 0u;
        if (gated && valid_r) {
            du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
            shu = uint(*(reinterpret_cast<device const ushort*>(bu + 2u)));
            slu = *(reinterpret_cast<device const uint*>(bu + 4u));
        }

        for (uint il = 0u; il < 4u; ++il) {
            uint x_k0 = (blk << 8u) + (il << 6u);
            if (ti < x_lim) {
                gguf_load_x_tile64(x_row, valid_t, x_k0, ti, qi, tg_x);
            }
            iq4xs_decode_tile64(bg, valid_r, dg, shg, slg, il, ti, qi, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gguf_mma_few_step64(tg_x, tg_w, two_row_tiles, sg_t, sg_r, c00, c01);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (gated) {
                iq4xs_decode_tile64(bu, valid_r, du, shu, slu, il, ti, qi, tg_w);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                gguf_mma_few_step64(tg_x, tg_w, two_row_tiles, sg_t, sg_r, u00, u01);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    gguf_mma_few_store(
        c00, c01, u00, u01, two_row_tiles, gated,
        tid, sg_t, sg_r, r0, t_n, k_splits, tg_id.z,
        p, tg_a, tg_b, out_bf16, out_f32
    );
}

// Lane-direct few-row simdgroup_matrix MMA for IQ4_NL (T=2..16) with dynamic Split-K (p._pad0).
// Grid: (ceil(rows / 32), 1, max(p._pad0, 1)), Threadgroup: (128, 1, 1).
kernel void gemm_mma_few_iq4nl(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_iq4nl [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_a[1024];
    threadgroup float tg_b[1024];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_a);
    threadgroup half* tg_w = reinterpret_cast<threadgroup half*>(tg_b);

    uint r0 = tg_id.x * 32u;
    uint t_n = min(p.t_count, 16u);
    if (r0 >= p.rows || t_n == 0u) {
        return;
    }

    uint k_splits = max(p._pad0, 1u);
    bool two_row_tiles = t_n > 8u;
    bool gated = (k_splits == 1u) && (p.epilogue >= 2u);
    uint n_blk = p.cols >> 5u;
    uint n_pairs = n_blk >> 1u;
    ulong row_stride = ulong(n_blk) * 18ul;
    uint pairs_per_split = (n_pairs + k_splits - 1u) / k_splits;
    uint pair_start = min(tg_id.z * pairs_per_split, n_pairs);
    uint pair_end = min((tg_id.z + 1u) * pairs_per_split, n_pairs);

    uint ti = tid >> 2u;
    uint qi = tid & 3u;
    bool valid_t = ti < t_n;
    bool valid_r = (r0 + ti) < p.rows;
    device const ushort* x_row = valid_t ? (x + ulong(ti) * ulong(p.cols)) : x;
    device const uchar* wg_row = valid_r ? (w_iq4nl + ulong(r0 + ti) * row_stride) : w_iq4nl;
    device const uchar* wu_row = valid_r
        ? ((p.use_hadamard != 0u) ? (w_up + ulong(r0 + ti) * row_stride) : (wg_row + ulong(p.rows) * row_stride))
        : w_iq4nl;

    uint sg_t = two_row_tiles ? ((simd_id >> 1u) * 8u) : 0u;
    uint sg_r = two_row_tiles ? ((simd_id & 1u) * 16u) : (simd_id * 8u);

    simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint x_lim = two_row_tiles ? 16u : 8u;
    for (uint pair = pair_start; pair < pair_end; ++pair) {
        uint blk = pair << 1u;
        ulong b_off = ulong(blk) * 18ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;
        uint x_k0 = blk << 5u;

        if (ti < x_lim) {
            gguf_load_x_tile64(x_row, valid_t, x_k0, ti, qi, tg_x);
        }
        iq4nl_decode_tile64(bg, valid_r, ti, qi, tg_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gguf_mma_few_step64(tg_x, tg_w, two_row_tiles, sg_t, sg_r, c00, c01);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gated) {
            iq4nl_decode_tile64(bu, valid_r, ti, qi, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gguf_mma_few_step64(tg_x, tg_w, two_row_tiles, sg_t, sg_r, u00, u01);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    gguf_mma_few_store(
        c00, c01, u00, u01, two_row_tiles, gated,
        tid, sg_t, sg_r, r0, t_n, k_splits, tg_id.z,
        p, tg_a, tg_b, out_bf16, out_f32
    );
}

// ---- Multi-row vectorized T=1 GEMVs (4 rows/simdgroup linear = 16 rows/TG, 2 pairs/simdgroup gated = 8 rows/TG) ----
// Q4_K / Q5_K / Q6_K / Q8_0 grid: linear=(ceil(rows / 16), 1, 1), gated=(ceil(rows / 8), 1, 1), TG=(128, 1, 1).
// IQ4_XS / IQ4_NL grid: linear=(ceil(rows / 8), 1, 1), gated=(ceil(rows / 4), 1, 1), TG=(128, 1, 1).

inline float q4k_block_dot(
    device const uchar* bp,
    uint is_lo,
    uint is_hi,
    uint qs_off,
    float4 x_lo,
    float4 x_hi,
    float xsum1,
    float xsum2
) {
    uint4 hdr = *(reinterpret_cast<device const uint4*>(bp));
    half2 dd = as_type<half2>(hdr.x);
    float d = float(dd.x);
    float dm = float(dd.y);
    float sl, ml, sh, mh;
    q4k_unpack_scale_min(hdr.y, hdr.z, hdr.w, is_lo, sl, ml);
    q4k_unpack_scale_min(hdr.y, hdr.z, hdr.w, is_hi, sh, mh);
    uint q = *(reinterpret_cast<device const uint*>(bp + qs_off));
    float qd1 = float(q & 0xFu) * x_lo.x + float((q >> 8u) & 0xFu) * x_lo.y
        + float((q >> 16u) & 0xFu) * x_lo.z + float((q >> 24u) & 0xFu) * x_lo.w;
    float qd2 = float((q >> 4u) & 0xFu) * x_hi.x + float((q >> 12u) & 0xFu) * x_hi.y
        + float((q >> 20u) & 0xFu) * x_hi.z + float((q >> 28u) & 0xFu) * x_hi.w;
    return (d * sl * qd1 - dm * ml * xsum1) + (d * sh * qd2 - dm * mh * xsum2);
}

inline void q4k_dot_row_quad(
    device const ushort* x_row,
    device const uchar* w0_row,
    device const uchar* w1_row,
    device const uchar* w2_row,
    device const uchar* w3_row,
    uint n_blk,
    uint lane,
    thread float& out0,
    thread float& out1,
    thread float& out2,
    thread float& out3
) {
    uint il = lane >> 3u;
    uint sub_l = lane & 7u;
    uint is_lo = il << 1u;
    uint is_hi = is_lo + 1u;
    uint qs_off = 16u + (lane << 2u);
    uint x_off_lo = (il << 6u) + (sub_l << 2u);
    uint x_off_hi = x_off_lo + 32u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint blk = 0u; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 144ul;
        uint x_base = blk << 8u;
        float4 x_lo = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_lo)));
        float4 x_hi = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_hi)));
        float xsum1 = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);
        float xsum2 = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);

        a0 += q4k_block_dot(w0_row + b_off, is_lo, is_hi, qs_off, x_lo, x_hi, xsum1, xsum2);
        a1 += q4k_block_dot(w1_row + b_off, is_lo, is_hi, qs_off, x_lo, x_hi, xsum1, xsum2);
        a2 += q4k_block_dot(w2_row + b_off, is_lo, is_hi, qs_off, x_lo, x_hi, xsum1, xsum2);
        a3 += q4k_block_dot(w3_row + b_off, is_lo, is_hi, qs_off, x_lo, x_hi, xsum1, xsum2);
    }
    out0 = simd_sum(a0);
    out1 = simd_sum(a1);
    out2 = simd_sum(a2);
    out3 = simd_sum(a3);
}

inline float q5k_block_dot(
    device const uchar* bp,
    uint is_lo,
    uint is_hi,
    uint sh1,
    uint qh_off,
    uint qs_off,
    float4 x_lo,
    float4 x_hi,
    float xsum1,
    float xsum2
) {
    uint4 hdr = *(reinterpret_cast<device const uint4*>(bp));
    half2 dd = as_type<half2>(hdr.x);
    float d = float(dd.x);
    float dm = float(dd.y);
    float sl, ml, sh, mh;
    q4k_unpack_scale_min(hdr.y, hdr.z, hdr.w, is_lo, sl, ml);
    q4k_unpack_scale_min(hdr.y, hdr.z, hdr.w, is_hi, sh, mh);
    uint qh = *(reinterpret_cast<device const uint*>(bp + qh_off));
    uint qs = *(reinterpret_cast<device const uint*>(bp + qs_off));
    float4 w_lo, w_hi;
    q5k_unpack4(qs, qh, sh1, w_lo, w_hi);
    float qd1 = dot(w_lo, x_lo);
    float qd2 = dot(w_hi, x_hi);
    return (d * sl * qd1 - dm * ml * xsum1) + (d * sh * qd2 - dm * mh * xsum2);
}

inline void q5k_dot_row_quad(
    device const ushort* x_row,
    device const uchar* w0_row,
    device const uchar* w1_row,
    device const uchar* w2_row,
    device const uchar* w3_row,
    uint n_blk,
    uint lane,
    thread float& out0,
    thread float& out1,
    thread float& out2,
    thread float& out3
) {
    uint il = lane >> 3u;
    uint sub_l = lane & 7u;
    uint is_lo = il << 1u;
    uint is_hi = is_lo + 1u;
    uint sh1 = il << 1u;
    uint qh_off = 16u + (sub_l << 2u);
    uint qs_off = 48u + (lane << 2u);
    uint x_off_lo = (il << 6u) + (sub_l << 2u);
    uint x_off_hi = x_off_lo + 32u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint blk = 0u; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 176ul;
        uint x_base = blk << 8u;
        float4 x_lo = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_lo)));
        float4 x_hi = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_hi)));
        float xsum1 = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);
        float xsum2 = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);

        a0 += q5k_block_dot(w0_row + b_off, is_lo, is_hi, sh1, qh_off, qs_off, x_lo, x_hi, xsum1, xsum2);
        a1 += q5k_block_dot(w1_row + b_off, is_lo, is_hi, sh1, qh_off, qs_off, x_lo, x_hi, xsum1, xsum2);
        a2 += q5k_block_dot(w2_row + b_off, is_lo, is_hi, sh1, qh_off, qs_off, x_lo, x_hi, xsum1, xsum2);
        a3 += q5k_block_dot(w3_row + b_off, is_lo, is_hi, sh1, qh_off, qs_off, x_lo, x_hi, xsum1, xsum2);
    }
    out0 = simd_sum(a0);
    out1 = simd_sum(a1);
    out2 = simd_sum(a2);
    out3 = simd_sum(a3);
}

inline float q6k_block_dot(
    device const uchar* bp,
    uint ql_off,
    uint qh_off,
    uint qh_sh_a,
    uint qh_sh_b,
    uint sc_base,
    float4 x_a,
    float4 x_b
) {
    float d = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bp + 208u))));
    float da = d * float(int(*(reinterpret_cast<device const char*>(bp + sc_base))));
    float db = d * float(int(*(reinterpret_cast<device const char*>(bp + sc_base + 4u))));
    float4 w_a, w_b;
    q6k_unpack4(bp, ql_off, qh_off, qh_sh_a, qh_sh_b, w_a, w_b);
    return da * dot(w_a, x_a) + db * dot(w_b, x_b);
}

inline void q6k_dot_row_quad(
    device const ushort* x_row,
    device const uchar* w0_row,
    device const uchar* w1_row,
    device const uchar* w2_row,
    device const uchar* w3_row,
    uint n_blk,
    uint lane,
    thread float& out0,
    thread float& out1,
    thread float& out2,
    thread float& out3
) {
    uint n = lane >> 4u;
    uint hi32 = (lane >> 3u) & 1u;
    uint l4 = lane & 7u;
    uint l0 = l4 << 2u;
    uint is = l4 >> 2u;
    uint ql_off = (n << 6u) + (hi32 << 5u) + l0;
    uint qh_off = 128u + (n << 5u) + l0;
    uint qh_sh_a = hi32 << 1u;
    uint qh_sh_b = qh_sh_a + 4u;
    uint sc_base = 192u + (n << 3u) + is + (hi32 << 1u);
    uint x_off_a = (n << 7u) + (hi32 << 5u) + l0;
    uint x_off_b = x_off_a + 64u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint blk = 0u; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 210ul;
        uint x_base = blk << 8u;
        float4 x_a = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_a)));
        float4 x_b = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_b)));

        a0 += q6k_block_dot(w0_row + b_off, ql_off, qh_off, qh_sh_a, qh_sh_b, sc_base, x_a, x_b);
        a1 += q6k_block_dot(w1_row + b_off, ql_off, qh_off, qh_sh_a, qh_sh_b, sc_base, x_a, x_b);
        a2 += q6k_block_dot(w2_row + b_off, ql_off, qh_off, qh_sh_a, qh_sh_b, sc_base, x_a, x_b);
        a3 += q6k_block_dot(w3_row + b_off, ql_off, qh_off, qh_sh_a, qh_sh_b, sc_base, x_a, x_b);
    }
    out0 = simd_sum(a0);
    out1 = simd_sum(a1);
    out2 = simd_sum(a2);
    out3 = simd_sum(a3);
}

inline void q8_0_dot_row_quad(
    device const ushort* x_row,
    device const uchar* w0_row,
    device const uchar* w1_row,
    device const uchar* w2_row,
    device const uchar* w3_row,
    uint n_blk,
    uint lane,
    thread float& out0,
    thread float& out1,
    thread float& out2,
    thread float& out3
) {
    uint sub_b = lane >> 3u;
    uint el = (lane & 7u) << 2u;
    uint n4 = n_blk & ~3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b0 = 0u; b0 < n4; b0 += 4u) {
        uint blk = b0 + sub_b;
        ulong b_off = ulong(blk) * 34ul;
        float4 xv = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + (blk << 5u) + el)));

        device const uchar* p0 = w0_row + b_off;
        float d0 = float(as_type<half>(*(reinterpret_cast<device const ushort*>(p0))));
        packed_char4 q0 = *(reinterpret_cast<device const packed_char4*>(p0 + 2u + el));
        a0 = fma(d0, dot(float4(float(q0.x), float(q0.y), float(q0.z), float(q0.w)), xv), a0);

        device const uchar* p1 = w1_row + b_off;
        float d1 = float(as_type<half>(*(reinterpret_cast<device const ushort*>(p1))));
        packed_char4 q1 = *(reinterpret_cast<device const packed_char4*>(p1 + 2u + el));
        a1 = fma(d1, dot(float4(float(q1.x), float(q1.y), float(q1.z), float(q1.w)), xv), a1);

        device const uchar* p2 = w2_row + b_off;
        float d2 = float(as_type<half>(*(reinterpret_cast<device const ushort*>(p2))));
        packed_char4 q2 = *(reinterpret_cast<device const packed_char4*>(p2 + 2u + el));
        a2 = fma(d2, dot(float4(float(q2.x), float(q2.y), float(q2.z), float(q2.w)), xv), a2);

        device const uchar* p3 = w3_row + b_off;
        float d3 = float(as_type<half>(*(reinterpret_cast<device const ushort*>(p3))));
        packed_char4 q3 = *(reinterpret_cast<device const packed_char4*>(p3 + 2u + el));
        a3 = fma(d3, dot(float4(float(q3.x), float(q3.y), float(q3.z), float(q3.w)), xv), a3);
    }
    for (uint blk = n4; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 34ul;
        float xv = bf16_to_f32(x_row[(blk << 5u) + lane]);

        device const uchar* p0 = w0_row + b_off;
        a0 = fma(float(as_type<half>(*(reinterpret_cast<device const ushort*>(p0))))
            * float(int(*(reinterpret_cast<device const char*>(p0 + 2u + lane)))), xv, a0);

        device const uchar* p1 = w1_row + b_off;
        a1 = fma(float(as_type<half>(*(reinterpret_cast<device const ushort*>(p1))))
            * float(int(*(reinterpret_cast<device const char*>(p1 + 2u + lane)))), xv, a1);

        device const uchar* p2 = w2_row + b_off;
        a2 = fma(float(as_type<half>(*(reinterpret_cast<device const ushort*>(p2))))
            * float(int(*(reinterpret_cast<device const char*>(p2 + 2u + lane)))), xv, a2);

        device const uchar* p3 = w3_row + b_off;
        a3 = fma(float(as_type<half>(*(reinterpret_cast<device const ushort*>(p3))))
            * float(int(*(reinterpret_cast<device const char*>(p3 + 2u + lane)))), xv, a3);
    }
    out0 = simd_sum(a0);
    out1 = simd_sum(a1);
    out2 = simd_sum(a2);
    out3 = simd_sum(a3);
}

kernel void gemv_q4k_vec(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q4k [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (p.t_count == 0u) {
        return;
    }
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 144ul;
    if (p.epilogue < 2u) {
        uint r0 = (tg_x * 4u + simd_id) * 4u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        bool has2 = (r0 + 2u) < p.rows;
        bool has3 = (r0 + 3u) < p.rows;
        device const uchar* w0 = w_q4k + ulong(r0) * row_stride;
        device const uchar* w1 = has1 ? (w0 + row_stride) : w0;
        device const uchar* w2 = has2 ? (w0 + 2ul * row_stride) : w0;
        device const uchar* w3 = has3 ? (w0 + 3ul * row_stride) : w0;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        q4k_dot_row_quad(x, w0, w1, w2, w3, n_blk, lane, v0, v1, v2, v3);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(r0), v0, 0.0f, out_bf16, out_f32);
            if (has1) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 1u), v1, 0.0f, out_bf16, out_f32);
            }
            if (has2) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 2u), v2, 0.0f, out_bf16, out_f32);
            }
            if (has3) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 3u), v3, 0.0f, out_bf16, out_f32);
            }
        }
    } else {
        uint r0 = (tg_x * 4u + simd_id) * 2u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        device const uchar* wg0 = w_q4k + ulong(r0) * row_stride;
        device const uchar* wg1 = has1 ? (wg0 + row_stride) : wg0;
        device const uchar* wu0 = (p.use_hadamard != 0u)
            ? (w_up + ulong(r0) * row_stride)
            : (wg0 + ulong(p.rows) * row_stride);
        device const uchar* wu1 = has1 ? (wu0 + row_stride) : wu0;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        q4k_dot_row_quad(x, wg0, wu0, wg1, wu1, n_blk, lane, g0, u0, g1, u1);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(r0), g0, u0, out_bf16, out_f32);
            if (has1) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 1u), g1, u1, out_bf16, out_f32);
            }
        }
    }
}


kernel void gemv_q5k_vec(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q5k [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (p.t_count == 0u) {
        return;
    }
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 176ul;
    if (p.epilogue < 2u) {
        uint r0 = (tg_x * 4u + simd_id) * 4u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        bool has2 = (r0 + 2u) < p.rows;
        bool has3 = (r0 + 3u) < p.rows;
        device const uchar* w0 = w_q5k + ulong(r0) * row_stride;
        device const uchar* w1 = has1 ? (w0 + row_stride) : w0;
        device const uchar* w2 = has2 ? (w0 + 2ul * row_stride) : w0;
        device const uchar* w3 = has3 ? (w0 + 3ul * row_stride) : w0;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        q5k_dot_row_quad(x, w0, w1, w2, w3, n_blk, lane, v0, v1, v2, v3);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(r0), v0, 0.0f, out_bf16, out_f32);
            if (has1) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 1u), v1, 0.0f, out_bf16, out_f32);
            }
            if (has2) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 2u), v2, 0.0f, out_bf16, out_f32);
            }
            if (has3) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 3u), v3, 0.0f, out_bf16, out_f32);
            }
        }
    } else {
        uint r0 = (tg_x * 4u + simd_id) * 2u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        device const uchar* wg0 = w_q5k + ulong(r0) * row_stride;
        device const uchar* wg1 = has1 ? (wg0 + row_stride) : wg0;
        device const uchar* wu0 = (p.use_hadamard != 0u)
            ? (w_up + ulong(r0) * row_stride)
            : (wg0 + ulong(p.rows) * row_stride);
        device const uchar* wu1 = has1 ? (wu0 + row_stride) : wu0;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        q5k_dot_row_quad(x, wg0, wu0, wg1, wu1, n_blk, lane, g0, u0, g1, u1);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(r0), g0, u0, out_bf16, out_f32);
            if (has1) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 1u), g1, u1, out_bf16, out_f32);
            }
        }
    }
}


kernel void gemv_q6k_vec(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q6k [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (p.t_count == 0u) {
        return;
    }
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 210ul;
    if (p.epilogue < 2u) {
        uint r0 = (tg_x * 4u + simd_id) * 4u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        bool has2 = (r0 + 2u) < p.rows;
        bool has3 = (r0 + 3u) < p.rows;
        device const uchar* w0 = w_q6k + ulong(r0) * row_stride;
        device const uchar* w1 = has1 ? (w0 + row_stride) : w0;
        device const uchar* w2 = has2 ? (w0 + 2ul * row_stride) : w0;
        device const uchar* w3 = has3 ? (w0 + 3ul * row_stride) : w0;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        q6k_dot_row_quad(x, w0, w1, w2, w3, n_blk, lane, v0, v1, v2, v3);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(r0), v0, 0.0f, out_bf16, out_f32);
            if (has1) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 1u), v1, 0.0f, out_bf16, out_f32);
            }
            if (has2) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 2u), v2, 0.0f, out_bf16, out_f32);
            }
            if (has3) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 3u), v3, 0.0f, out_bf16, out_f32);
            }
        }
    } else {
        uint r0 = (tg_x * 4u + simd_id) * 2u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        device const uchar* wg0 = w_q6k + ulong(r0) * row_stride;
        device const uchar* wg1 = has1 ? (wg0 + row_stride) : wg0;
        device const uchar* wu0 = (p.use_hadamard != 0u)
            ? (w_up + ulong(r0) * row_stride)
            : (wg0 + ulong(p.rows) * row_stride);
        device const uchar* wu1 = has1 ? (wu0 + row_stride) : wu0;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        q6k_dot_row_quad(x, wg0, wu0, wg1, wu1, n_blk, lane, g0, u0, g1, u1);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(r0), g0, u0, out_bf16, out_f32);
            if (has1) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 1u), g1, u1, out_bf16, out_f32);
            }
        }
    }
}


kernel void gemv_q8_0_vec(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q8 [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (p.t_count == 0u) {
        return;
    }
    uint n_blk = p.cols >> 5u;
    ulong row_stride = ulong(n_blk) * 34ul;
    if (p.epilogue < 2u) {
        uint r0 = (tg_x * 4u + simd_id) * 4u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        bool has2 = (r0 + 2u) < p.rows;
        bool has3 = (r0 + 3u) < p.rows;
        device const uchar* w0 = w_q8 + ulong(r0) * row_stride;
        device const uchar* w1 = has1 ? (w0 + row_stride) : w0;
        device const uchar* w2 = has2 ? (w0 + 2ul * row_stride) : w0;
        device const uchar* w3 = has3 ? (w0 + 3ul * row_stride) : w0;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        q8_0_dot_row_quad(x, w0, w1, w2, w3, n_blk, lane, v0, v1, v2, v3);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(r0), v0, 0.0f, out_bf16, out_f32);
            if (has1) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 1u), v1, 0.0f, out_bf16, out_f32);
            }
            if (has2) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 2u), v2, 0.0f, out_bf16, out_f32);
            }
            if (has3) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 3u), v3, 0.0f, out_bf16, out_f32);
            }
        }
    } else {
        uint r0 = (tg_x * 4u + simd_id) * 2u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        device const uchar* wg0 = w_q8 + ulong(r0) * row_stride;
        device const uchar* wg1 = has1 ? (wg0 + row_stride) : wg0;
        device const uchar* wu0 = (p.use_hadamard != 0u)
            ? (w_up + ulong(r0) * row_stride)
            : (wg0 + ulong(p.rows) * row_stride);
        device const uchar* wu1 = has1 ? (wu0 + row_stride) : wu0;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        q8_0_dot_row_quad(x, wg0, wu0, wg1, wu1, n_blk, lane, g0, u0, g1, u1);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(r0), g0, u0, out_bf16, out_f32);
            if (has1) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 1u), g1, u1, out_bf16, out_f32);
            }
        }
    }
}


kernel void gemv_iq4xs_vec(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_iq4xs [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (p.t_count == 0u) {
        return;
    }
    uint n_blk = p.cols >> 8u;
    ulong row_stride = ulong(n_blk) * 136ul;
    if (p.epilogue < 2u) {
        uint r0 = (tg_x * 4u + simd_id) * 2u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        device const uchar* w0 = w_iq4xs + ulong(r0) * row_stride;
        device const uchar* w1 = has1 ? (w0 + row_stride) : w0;
        float v0 = 0.0f, v1 = 0.0f;
        iq4xs_dot_row_pair(x, w0, w1, n_blk, lane, v0, v1);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(r0), v0, 0.0f, out_bf16, out_f32);
            if (has1) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 1u), v1, 0.0f, out_bf16, out_f32);
            }
        }
    } else {
        uint row = tg_x * 4u + simd_id;
        if (row >= p.rows) {
            return;
        }
        device const uchar* wg = w_iq4xs + ulong(row) * row_stride;
        device const uchar* wu = (p.use_hadamard != 0u)
            ? (w_up + ulong(row) * row_stride)
            : (wg + ulong(p.rows) * row_stride);
        float g_val = 0.0f, u_val = 0.0f;
        iq4xs_dot_row_pair(x, wg, wu, n_blk, lane, g_val, u_val);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), g_val, u_val, out_bf16, out_f32);
        }
    }
}


kernel void gemv_iq4nl_vec(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_iq4nl [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (p.t_count == 0u) {
        return;
    }
    uint n_blk = p.cols >> 5u;
    ulong row_stride = ulong(n_blk) * 18ul;
    if (p.epilogue < 2u) {
        uint r0 = (tg_x * 4u + simd_id) * 2u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        device const uchar* w0 = w_iq4nl + ulong(r0) * row_stride;
        device const uchar* w1 = has1 ? (w0 + row_stride) : w0;
        float v0 = 0.0f, v1 = 0.0f;
        iq4nl_dot_row_pair(x, w0, w1, n_blk, lane, v0, v1);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(r0), v0, 0.0f, out_bf16, out_f32);
            if (has1) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 1u), v1, 0.0f, out_bf16, out_f32);
            }
        }
    } else {
        uint row = tg_x * 4u + simd_id;
        if (row >= p.rows) {
            return;
        }
        device const uchar* wg = w_iq4nl + ulong(row) * row_stride;
        device const uchar* wu = (p.use_hadamard != 0u)
            ? (w_up + ulong(row) * row_stride)
            : (wg + ulong(p.rows) * row_stride);
        float g_val = 0.0f, u_val = 0.0f;
        iq4nl_dot_row_pair(x, wg, wu, n_blk, lane, g_val, u_val);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), g_val, u_val, out_bf16, out_f32);
        }
    }
}


// ---- Native GGUF MoE shared threadgroup-activation tile helpers (sx[1024]) ----

// Exact FP32 multi-token Q8_0 GEMV/GEMM (arbitrary t_count >= 1, dynamic Split-K via p._pad0).
// Reads each Q8_0 weight block once and accumulates up to 16 tokens in FP32 registers,
// eliminating half rounding/clipping drift while keeping Grid=(ceil(rows/32), 1, ks) compatible
// with gemm_mma_few_q8_0 for T<=16 (and Grid.y=ceil(t_count/16) for T>16).
kernel void gemv_q8_0_multi(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q8 [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    device const uchar* w_up [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r0 = tg_id.x * 32u;
    uint t_base = tg_id.y * 16u;
    if (r0 >= p.rows || t_base >= p.t_count) {
        return;
    }

    uint t_n = min(16u, p.t_count - t_base);
    uint k_splits = max(p._pad0, 1u);
    bool gated = (k_splits == 1u) && (p.epilogue >= 2u);
    uint n_blk = p.cols >> 5u;
    ulong row_stride = ulong(n_blk) * 34ul;
    uint blk_per_split = (n_blk + k_splits - 1u) / k_splits;
    uint blk_start = min(tg_id.z * blk_per_split, n_blk);
    uint blk_end = min((tg_id.z + 1u) * blk_per_split, n_blk);
    uint n4 = blk_start + ((blk_end - blk_start) & ~3u);
    uint sub_b = lane >> 3u;
    uint el = (lane & 7u) << 2u;

    if (!gated) {
        if (t_n <= 8u) {
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint ra = r0 + pass * 8u + (simd_id << 1u);
                if (ra >= p.rows) {
                    break;
                }
                uint rb = ra + 1u;
                bool has_b = rb < p.rows;
                device const uchar* wa = w_q8 + ulong(ra) * row_stride;
                device const uchar* wb = has_b ? (wa + row_stride) : wa;
                float acc_a[8];
                float acc_b[8];
                for (uint ti = 0u; ti < 8u; ++ti) {
                    acc_a[ti] = 0.0f;
                    acc_b[ti] = 0.0f;
                }
                for (uint b0 = blk_start; b0 < n4; b0 += 4u) {
                    uint blk = b0 + sub_b;
                    uint x_off = (blk << 5u) + el;
                    ulong boff = ulong(blk) * 34ul;
                    device const uchar* bpa = wa + boff;
                    float da = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bpa))));
                    packed_char4 qwa = *(reinterpret_cast<device const packed_char4*>(bpa + 2u + el));
                    float4 wfa = float4(float(qwa.x), float(qwa.y), float(qwa.z), float(qwa.w)) * da;

                    float4 wfb = float4(0.0f);
                    if (has_b) {
                        device const uchar* bpb = wb + boff;
                        float db = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bpb))));
                        packed_char4 qwb = *(reinterpret_cast<device const packed_char4*>(bpb + 2u + el));
                        wfb = float4(float(qwb.x), float(qwb.y), float(qwb.z), float(qwb.w)) * db;
                    }
                    for (uint ti = 0u; ti < t_n; ++ti) {
                        float4 xv = bf16x4_to_f32x4(
                            *(reinterpret_cast<device const ushort4*>(
                                x + ulong(t_base + ti) * ulong(p.cols) + ulong(x_off)
                            ))
                        );
                        acc_a[ti] += dot(wfa, xv);
                        if (has_b) {
                            acc_b[ti] += dot(wfb, xv);
                        }
                    }
                }
                for (uint blk = n4; blk < blk_end; ++blk) {
                    uint x_off = (blk << 5u) + lane;
                    ulong boff = ulong(blk) * 34ul;
                    device const uchar* bpa = wa + boff;
                    float wfa = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bpa))))
                        * float(*(reinterpret_cast<device const char*>(bpa + 2u + lane)));
                    float wfb = 0.0f;
                    if (has_b) {
                        device const uchar* bpb = wb + boff;
                        wfb = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bpb))))
                            * float(*(reinterpret_cast<device const char*>(bpb + 2u + lane)));
                    }
                    for (uint ti = 0u; ti < t_n; ++ti) {
                        float xv = bf16_to_f32(x[ulong(t_base + ti) * ulong(p.cols) + ulong(x_off)]);
                        acc_a[ti] = fma(wfa, xv, acc_a[ti]);
                        if (has_b) {
                            acc_b[ti] = fma(wfb, xv, acc_b[ti]);
                        }
                    }
                }
                for (uint ti = 0u; ti < t_n; ++ti) {
                    float sa = simd_sum(acc_a[ti]);
                    float sb = has_b ? simd_sum(acc_b[ti]) : 0.0f;
                    if (lane == 0u) {
                        uint gt = t_base + ti;
                        if (k_splits > 1u) {
                            ulong base_p = (ulong(tg_id.z) * ulong(p.t_count) + ulong(gt)) * ulong(p.rows);
                            out_f32[base_p + ulong(ra)] = sa;
                            if (has_b) {
                                out_f32[base_p + ulong(rb)] = sb;
                            }
                        } else {
                            ulong base_o = ulong(gt) * ulong(p.rows);
                            write_gguf_native_out(p.epilogue, base_o + ulong(ra), sa, 0.0f, out_bf16, out_f32);
                            if (has_b) {
                                write_gguf_native_out(p.epilogue, base_o + ulong(rb), sb, 0.0f, out_bf16, out_f32);
                            }
                        }
                    }
                }
            }
        } else {
            for (uint pass = 0u; pass < 8u; ++pass) {
                uint gr = r0 + pass * 4u + simd_id;
                if (gr >= p.rows) {
                    break;
                }
                device const uchar* w_row = w_q8 + ulong(gr) * row_stride;
                float acc[16];
                for (uint ti = 0u; ti < 16u; ++ti) {
                    acc[ti] = 0.0f;
                }
                for (uint b0 = blk_start; b0 < n4; b0 += 4u) {
                    uint blk = b0 + sub_b;
                    uint x_off = (blk << 5u) + el;
                    device const uchar* bp = w_row + ulong(blk) * 34ul;
                    float d = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bp))));
                    packed_char4 qw = *(reinterpret_cast<device const packed_char4*>(bp + 2u + el));
                    float4 wf = float4(float(qw.x), float(qw.y), float(qw.z), float(qw.w)) * d;
                    for (uint ti = 0u; ti < t_n; ++ti) {
                        float4 xv = bf16x4_to_f32x4(
                            *(reinterpret_cast<device const ushort4*>(
                                x + ulong(t_base + ti) * ulong(p.cols) + ulong(x_off)
                            ))
                        );
                        acc[ti] += dot(wf, xv);
                    }
                }
                for (uint blk = n4; blk < blk_end; ++blk) {
                    uint x_off = (blk << 5u) + lane;
                    device const uchar* bp = w_row + ulong(blk) * 34ul;
                    float wf = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bp))))
                        * float(*(reinterpret_cast<device const char*>(bp + 2u + lane)));
                    for (uint ti = 0u; ti < t_n; ++ti) {
                        float xv = bf16_to_f32(x[ulong(t_base + ti) * ulong(p.cols) + ulong(x_off)]);
                        acc[ti] = fma(wf, xv, acc[ti]);
                    }
                }
                for (uint ti = 0u; ti < t_n; ++ti) {
                    float sum = simd_sum(acc[ti]);
                    if (lane == 0u) {
                        uint gt = t_base + ti;
                        if (k_splits > 1u) {
                            ulong p_idx = (ulong(tg_id.z) * ulong(p.t_count) + ulong(gt)) * ulong(p.rows) + ulong(gr);
                            out_f32[p_idx] = sum;
                        } else {
                            ulong out_idx = ulong(gt) * ulong(p.rows) + ulong(gr);
                            write_gguf_native_out(p.epilogue, out_idx, sum, 0.0f, out_bf16, out_f32);
                        }
                    }
                }
            }
        }
    } else {
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint gr = r0 + pass * 4u + simd_id;
            if (gr >= p.rows) {
                break;
            }
            device const uchar* wg = w_q8 + ulong(gr) * row_stride;
            device const uchar* wu = (p.use_hadamard != 0u)
                ? (w_up + ulong(gr) * row_stride)
                : (wg + ulong(p.rows) * row_stride);
            for (uint t_sub = 0u; t_sub < t_n; t_sub += 8u) {
                uint nt = min(8u, t_n - t_sub);
                float ag[8];
                float au[8];
                for (uint ti = 0u; ti < 8u; ++ti) {
                    ag[ti] = 0.0f;
                    au[ti] = 0.0f;
                }
                for (uint b0 = blk_start; b0 < n4; b0 += 4u) {
                    uint blk = b0 + sub_b;
                    uint x_off = (blk << 5u) + el;
                    ulong boff = ulong(blk) * 34ul;
                    device const uchar* bg = wg + boff;
                    device const uchar* bu = wu + boff;
                    float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
                    packed_char4 qg = *(reinterpret_cast<device const packed_char4*>(bg + 2u + el));
                    float4 wfg = float4(float(qg.x), float(qg.y), float(qg.z), float(qg.w)) * dg;
                    float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
                    packed_char4 qu = *(reinterpret_cast<device const packed_char4*>(bu + 2u + el));
                    float4 wfu = float4(float(qu.x), float(qu.y), float(qu.z), float(qu.w)) * du;
                    for (uint ti = 0u; ti < nt; ++ti) {
                        float4 xv = bf16x4_to_f32x4(
                            *(reinterpret_cast<device const ushort4*>(
                                x + ulong(t_base + t_sub + ti) * ulong(p.cols) + ulong(x_off)
                            ))
                        );
                        ag[ti] += dot(wfg, xv);
                        au[ti] += dot(wfu, xv);
                    }
                }
                for (uint blk = n4; blk < blk_end; ++blk) {
                    uint x_off = (blk << 5u) + lane;
                    ulong boff = ulong(blk) * 34ul;
                    device const uchar* bg = wg + boff;
                    device const uchar* bu = wu + boff;
                    float wfg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))))
                        * float(*(reinterpret_cast<device const char*>(bg + 2u + lane)));
                    float wfu = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))))
                        * float(*(reinterpret_cast<device const char*>(bu + 2u + lane)));
                    for (uint ti = 0u; ti < nt; ++ti) {
                        float xv = bf16_to_f32(x[ulong(t_base + t_sub + ti) * ulong(p.cols) + ulong(x_off)]);
                        ag[ti] = fma(wfg, xv, ag[ti]);
                        au[ti] = fma(wfu, xv, au[ti]);
                    }
                }
                for (uint ti = 0u; ti < nt; ++ti) {
                    float sg = simd_sum(ag[ti]);
                    float su = simd_sum(au[ti]);
                    if (lane == 0u) {
                        ulong out_idx = ulong(t_base + t_sub + ti) * ulong(p.rows) + ulong(gr);
                        write_gguf_native_out(p.epilogue, out_idx, sg, su, out_bf16, out_f32);
                    }
                }
            }
        }
    }
}

inline void gguf_moe_stage_bf16_tile(
    device const ushort* src,
    ulong base_off,
    uint k0,
    uint tile,
    uint tid,
    threadgroup float* sx
) {
    uint tile4 = tile >> 2u;
    for (uint k4 = tid; k4 < tile4; k4 += 256u) {
        uint k = k4 << 2u;
        *(reinterpret_cast<threadgroup float4*>(&sx[k])) = bf16x4_to_f32x4(
            *(reinterpret_cast<device const ushort4*>(src + base_off + ulong(k0 + k)))
        );
    }
    uint tail = tile & 3u;
    if (tail != 0u && tid < tail) {
        uint k = (tile4 << 2u) + tid;
        sx[k] = bf16_to_f32(src[base_off + ulong(k0 + k)]);
    }
}

inline void q4k_dot_pair_tg(
    threadgroup const float* sx,
    uint k0,
    uint tile,
    device const uchar* wg_row,
    device const uchar* wu_row,
    uint lane,
    thread float& acc_g,
    thread float& acc_u
) {
    uint il = lane >> 3u;
    uint sub_l = lane & 7u;
    uint is_lo = il << 1u;
    uint is_hi = is_lo + 1u;
    uint qs_off = 16u + (lane << 2u);
    uint x_off_lo = (il << 6u) + (sub_l << 2u);
    uint x_off_hi = x_off_lo + 32u;
    uint b0 = k0 >> 8u;
    uint b_end = (k0 + tile) >> 8u;
    for (uint blk = b0; blk < b_end; ++blk) {
        ulong b_off = ulong(blk) * 144ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;
        uint sx_base = (blk - b0) << 8u;
        float4 x_lo = *(reinterpret_cast<threadgroup const float4*>(sx + sx_base + x_off_lo));
        float4 x_hi = *(reinterpret_cast<threadgroup const float4*>(sx + sx_base + x_off_hi));
        float xsum1 = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);
        float xsum2 = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);

        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        float dming = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg + 2u))));
        uint sc0g = *(reinterpret_cast<device const uint*>(bg + 4u));
        uint sc1g = *(reinterpret_cast<device const uint*>(bg + 8u));
        uint sc2g = *(reinterpret_cast<device const uint*>(bg + 12u));
        float slg, mlg, shg, mhg;
        q4k_unpack_scale_min(sc0g, sc1g, sc2g, is_lo, slg, mlg);
        q4k_unpack_scale_min(sc0g, sc1g, sc2g, is_hi, shg, mhg);
        uint qsg = *(reinterpret_cast<device const uint*>(bg + qs_off));
        float qd1g = float(qsg & 0xFu) * x_lo.x + float((qsg >> 8u) & 0xFu) * x_lo.y
            + float((qsg >> 16u) & 0xFu) * x_lo.z + float((qsg >> 24u) & 0xFu) * x_lo.w;
        float qd2g = float((qsg >> 4u) & 0xFu) * x_hi.x + float((qsg >> 12u) & 0xFu) * x_hi.y
            + float((qsg >> 20u) & 0xFu) * x_hi.z + float((qsg >> 28u) & 0xFu) * x_hi.w;
        acc_g += (dg * slg * qd1g - dming * mlg * xsum1) + (dg * shg * qd2g - dming * mhg * xsum2);

        float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
        float dminu = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu + 2u))));
        uint sc0u = *(reinterpret_cast<device const uint*>(bu + 4u));
        uint sc1u = *(reinterpret_cast<device const uint*>(bu + 8u));
        uint sc2u = *(reinterpret_cast<device const uint*>(bu + 12u));
        float slu, mlu, shu, mhu;
        q4k_unpack_scale_min(sc0u, sc1u, sc2u, is_lo, slu, mlu);
        q4k_unpack_scale_min(sc0u, sc1u, sc2u, is_hi, shu, mhu);
        uint qsu = *(reinterpret_cast<device const uint*>(bu + qs_off));
        float qd1u = float(qsu & 0xFu) * x_lo.x + float((qsu >> 8u) & 0xFu) * x_lo.y
            + float((qsu >> 16u) & 0xFu) * x_lo.z + float((qsu >> 24u) & 0xFu) * x_lo.w;
        float qd2u = float((qsu >> 4u) & 0xFu) * x_hi.x + float((qsu >> 12u) & 0xFu) * x_hi.y
            + float((qsu >> 20u) & 0xFu) * x_hi.z + float((qsu >> 28u) & 0xFu) * x_hi.w;
        acc_u += (du * slu * qd1u - dminu * mlu * xsum1) + (du * shu * qd2u - dminu * mhu * xsum2);
    }
}

inline void q5k_dot_pair_tg(
    threadgroup const float* sx,
    uint k0,
    uint tile,
    device const uchar* wg_row,
    device const uchar* wu_row,
    uint lane,
    thread float& acc_g,
    thread float& acc_u
) {
    uint il = lane >> 3u;
    uint sub_l = lane & 7u;
    uint is_lo = il << 1u;
    uint is_hi = is_lo + 1u;
    uint sh1 = il << 1u;
    uint qh_off = 16u + (sub_l << 2u);
    uint qs_off = 48u + (lane << 2u);
    uint x_off_lo = (il << 6u) + (sub_l << 2u);
    uint x_off_hi = x_off_lo + 32u;
    uint b0 = k0 >> 8u;
    uint b_end = (k0 + tile) >> 8u;
    for (uint blk = b0; blk < b_end; ++blk) {
        ulong b_off = ulong(blk) * 176ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;
        uint sx_base = (blk - b0) << 8u;
        float4 x_lo = *(reinterpret_cast<threadgroup const float4*>(sx + sx_base + x_off_lo));
        float4 x_hi = *(reinterpret_cast<threadgroup const float4*>(sx + sx_base + x_off_hi));
        float xsum1 = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);
        float xsum2 = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);

        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        float dming = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg + 2u))));
        uint sc0g = *(reinterpret_cast<device const uint*>(bg + 4u));
        uint sc1g = *(reinterpret_cast<device const uint*>(bg + 8u));
        uint sc2g = *(reinterpret_cast<device const uint*>(bg + 12u));
        float slg, mlg, shg, mhg;
        q4k_unpack_scale_min(sc0g, sc1g, sc2g, is_lo, slg, mlg);
        q4k_unpack_scale_min(sc0g, sc1g, sc2g, is_hi, shg, mhg);
        uint qhg = *(reinterpret_cast<device const uint*>(bg + qh_off));
        uint qsg = *(reinterpret_cast<device const uint*>(bg + qs_off));
        float4 wg_lo, wg_hi;
        q5k_unpack4(qsg, qhg, sh1, wg_lo, wg_hi);
        acc_g += (dg * slg * dot(wg_lo, x_lo) - dming * mlg * xsum1)
            + (dg * shg * dot(wg_hi, x_hi) - dming * mhg * xsum2);

        float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
        float dminu = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu + 2u))));
        uint sc0u = *(reinterpret_cast<device const uint*>(bu + 4u));
        uint sc1u = *(reinterpret_cast<device const uint*>(bu + 8u));
        uint sc2u = *(reinterpret_cast<device const uint*>(bu + 12u));
        float slu, mlu, shu, mhu;
        q4k_unpack_scale_min(sc0u, sc1u, sc2u, is_lo, slu, mlu);
        q4k_unpack_scale_min(sc0u, sc1u, sc2u, is_hi, shu, mhu);
        uint qhu = *(reinterpret_cast<device const uint*>(bu + qh_off));
        uint qsu = *(reinterpret_cast<device const uint*>(bu + qs_off));
        float4 wu_lo, wu_hi;
        q5k_unpack4(qsu, qhu, sh1, wu_lo, wu_hi);
        acc_u += (du * slu * dot(wu_lo, x_lo) - dminu * mlu * xsum1)
            + (du * shu * dot(wu_hi, x_hi) - dminu * mhu * xsum2);
    }
}

inline void q6k_dot_pair_tg(
    threadgroup const float* sx,
    uint k0,
    uint tile,
    device const uchar* wg_row,
    device const uchar* wu_row,
    uint lane,
    thread float& acc_g,
    thread float& acc_u
) {
    uint n = lane >> 4u;
    uint hi32 = (lane >> 3u) & 1u;
    uint l4 = lane & 7u;
    uint l0 = l4 << 2u;
    uint is = l4 >> 2u;
    uint ql_off = (n << 6u) + (hi32 << 5u) + l0;
    uint qh_off = 128u + (n << 5u) + l0;
    uint qh_sh_a = hi32 << 1u;
    uint qh_sh_b = qh_sh_a + 4u;
    uint sc_base = 192u + (n << 3u) + is + (hi32 << 1u);
    uint x_off_a = (n << 7u) + (hi32 << 5u) + l0;
    uint x_off_b = x_off_a + 64u;
    uint b0 = k0 >> 8u;
    uint b_end = (k0 + tile) >> 8u;
    for (uint blk = b0; blk < b_end; ++blk) {
        ulong b_off = ulong(blk) * 210ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;
        uint sx_base = (blk - b0) << 8u;
        float4 x_a = *(reinterpret_cast<threadgroup const float4*>(sx + sx_base + x_off_a));
        float4 x_b = *(reinterpret_cast<threadgroup const float4*>(sx + sx_base + x_off_b));

        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg + 208u))));
        float dag = dg * float(int(*(reinterpret_cast<device const char*>(bg + sc_base))));
        float dbg = dg * float(int(*(reinterpret_cast<device const char*>(bg + sc_base + 4u))));
        float4 wg_a, wg_b;
        q6k_unpack4(bg, ql_off, qh_off, qh_sh_a, qh_sh_b, wg_a, wg_b);
        acc_g += dag * dot(wg_a, x_a) + dbg * dot(wg_b, x_b);

        float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu + 208u))));
        float dau = du * float(int(*(reinterpret_cast<device const char*>(bu + sc_base))));
        float dbu = du * float(int(*(reinterpret_cast<device const char*>(bu + sc_base + 4u))));
        float4 wu_a, wu_b;
        q6k_unpack4(bu, ql_off, qh_off, qh_sh_a, qh_sh_b, wu_a, wu_b);
        acc_u += dau * dot(wu_a, x_a) + dbu * dot(wu_b, x_b);
    }
}

inline void q8_0_dot_pair_tg(
    threadgroup const float* sx,
    uint k0,
    uint tile,
    device const uchar* wg_row,
    device const uchar* wu_row,
    uint lane,
    thread float& acc_g,
    thread float& acc_u
) {
    uint sub_b = lane >> 3u;
    uint el = (lane & 7u) << 2u;
    uint b_start = k0 >> 5u;
    uint b_end = (k0 + tile) >> 5u;
    uint n4 = b_start + ((b_end - b_start) & ~3u);
    for (uint b0 = b_start; b0 < n4; b0 += 4u) {
        uint blk = b0 + sub_b;
        ulong b_off = ulong(blk) * 34ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;
        float4 xv = *(reinterpret_cast<threadgroup const float4*>(sx + ((blk - b_start) << 5u) + el));
        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        packed_char4 qg = *(reinterpret_cast<device const packed_char4*>(bg + 2u + el));
        acc_g = fma(dg, dot(float4(float(qg.x), float(qg.y), float(qg.z), float(qg.w)), xv), acc_g);
        float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
        packed_char4 qu = *(reinterpret_cast<device const packed_char4*>(bu + 2u + el));
        acc_u = fma(du, dot(float4(float(qu.x), float(qu.y), float(qu.z), float(qu.w)), xv), acc_u);
    }
    for (uint blk = n4; blk < b_end; ++blk) {
        ulong b_off = ulong(blk) * 34ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;
        float xv = sx[((blk - b_start) << 5u) + lane];
        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        int qg = int(*(reinterpret_cast<device const char*>(bg + 2u + lane)));
        acc_g = fma(dg * float(qg), xv, acc_g);
        float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
        int qu = int(*(reinterpret_cast<device const char*>(bu + 2u + lane)));
        acc_u = fma(du * float(qu), xv, acc_u);
    }
}

inline void iq4xs_dot_pair_tg(
    threadgroup const float* sx,
    uint k0,
    uint tile,
    device const uchar* wg_row,
    device const uchar* wu_row,
    uint lane,
    thread float& acc_g,
    thread float& acc_u
) {
    uint ib = lane >> 2u;
    uint sub_l = lane & 3u;
    uint ib_sh4 = ib << 2u;
    uint ib_sh2 = ib << 1u;
    uint qs_off = 8u + (lane << 2u);
    uint x_off_lo = (ib << 5u) + (sub_l << 2u);
    uint x_off_hi = x_off_lo + 16u;
    uint b0 = k0 >> 8u;
    uint b_end = (k0 + tile) >> 8u;
    for (uint blk = b0; blk < b_end; ++blk) {
        ulong b_off = ulong(blk) * 136ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;
        uint sx_base = (blk - b0) << 8u;
        float4 x_lo = *(reinterpret_cast<threadgroup const float4*>(sx + sx_base + x_off_lo));
        float4 x_hi = *(reinterpret_cast<threadgroup const float4*>(sx + sx_base + x_off_hi));

        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        uint shg = uint(*(reinterpret_cast<device const ushort*>(bg + 2u)));
        uint slg = *(reinterpret_cast<device const uint*>(bg + 4u));
        uint lsg = ((slg >> ib_sh4) & 0xFu) | (((shg >> ib_sh2) & 0x3u) << 4u);
        float dlg = dg * float(int(lsg) - 32);
        uint qsg = *(reinterpret_cast<device const uint*>(bg + qs_off));
        float s_log = IQ4NL_LUT_F32[qsg & 0xFu] * x_lo.x + IQ4NL_LUT_F32[(qsg >> 8u) & 0xFu] * x_lo.y
            + IQ4NL_LUT_F32[(qsg >> 16u) & 0xFu] * x_lo.z + IQ4NL_LUT_F32[(qsg >> 24u) & 0xFu] * x_lo.w;
        float s_hig = IQ4NL_LUT_F32[(qsg >> 4u) & 0xFu] * x_hi.x + IQ4NL_LUT_F32[(qsg >> 12u) & 0xFu] * x_hi.y
            + IQ4NL_LUT_F32[(qsg >> 20u) & 0xFu] * x_hi.z + IQ4NL_LUT_F32[(qsg >> 28u) & 0xFu] * x_hi.w;
        acc_g = fma(dlg, s_log + s_hig, acc_g);

        float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
        uint shu = uint(*(reinterpret_cast<device const ushort*>(bu + 2u)));
        uint slu = *(reinterpret_cast<device const uint*>(bu + 4u));
        uint lsu = ((slu >> ib_sh4) & 0xFu) | (((shu >> ib_sh2) & 0x3u) << 4u);
        float dlu = du * float(int(lsu) - 32);
        uint qsu = *(reinterpret_cast<device const uint*>(bu + qs_off));
        float s_lou = IQ4NL_LUT_F32[qsu & 0xFu] * x_lo.x + IQ4NL_LUT_F32[(qsu >> 8u) & 0xFu] * x_lo.y
            + IQ4NL_LUT_F32[(qsu >> 16u) & 0xFu] * x_lo.z + IQ4NL_LUT_F32[(qsu >> 24u) & 0xFu] * x_lo.w;
        float s_hiu = IQ4NL_LUT_F32[(qsu >> 4u) & 0xFu] * x_hi.x + IQ4NL_LUT_F32[(qsu >> 12u) & 0xFu] * x_hi.y
            + IQ4NL_LUT_F32[(qsu >> 20u) & 0xFu] * x_hi.z + IQ4NL_LUT_F32[(qsu >> 28u) & 0xFu] * x_hi.w;
        acc_u = fma(dlu, s_lou + s_hiu, acc_u);
    }
}

inline void iq4nl_dot_pair_tg(
    threadgroup const float* sx,
    uint k0,
    uint tile,
    device const uchar* wg_row,
    device const uchar* wu_row,
    uint lane,
    thread float& acc_g,
    thread float& acc_u
) {
    uint sub_b = lane >> 2u;
    uint el4 = (lane & 3u) << 2u;
    uint b_start = k0 >> 5u;
    uint b_end = (k0 + tile) >> 5u;
    uint n8 = b_start + ((b_end - b_start) & ~7u);
    for (uint b0 = b_start; b0 < n8; b0 += 8u) {
        uint blk = b0 + sub_b;
        ulong b_off = ulong(blk) * 18ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;
        uint xb = ((blk - b_start) << 5u) + el4;
        float4 x_lo = *(reinterpret_cast<threadgroup const float4*>(sx + xb));
        float4 x_hi = *(reinterpret_cast<threadgroup const float4*>(sx + xb + 16u));

        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        packed_uchar4 q4g = *(reinterpret_cast<device const packed_uchar4*>(bg + 2u + el4));
        float s_log = IQ4NL_LUT_F32[q4g.x & 0xFu] * x_lo.x + IQ4NL_LUT_F32[q4g.y & 0xFu] * x_lo.y
            + IQ4NL_LUT_F32[q4g.z & 0xFu] * x_lo.z + IQ4NL_LUT_F32[q4g.w & 0xFu] * x_lo.w;
        float s_hig = IQ4NL_LUT_F32[q4g.x >> 4u] * x_hi.x + IQ4NL_LUT_F32[q4g.y >> 4u] * x_hi.y
            + IQ4NL_LUT_F32[q4g.z >> 4u] * x_hi.z + IQ4NL_LUT_F32[q4g.w >> 4u] * x_hi.w;
        acc_g = fma(dg, s_log + s_hig, acc_g);

        float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
        packed_uchar4 q4u = *(reinterpret_cast<device const packed_uchar4*>(bu + 2u + el4));
        float s_lou = IQ4NL_LUT_F32[q4u.x & 0xFu] * x_lo.x + IQ4NL_LUT_F32[q4u.y & 0xFu] * x_lo.y
            + IQ4NL_LUT_F32[q4u.z & 0xFu] * x_lo.z + IQ4NL_LUT_F32[q4u.w & 0xFu] * x_lo.w;
        float s_hiu = IQ4NL_LUT_F32[q4u.x >> 4u] * x_hi.x + IQ4NL_LUT_F32[q4u.y >> 4u] * x_hi.y
            + IQ4NL_LUT_F32[q4u.z >> 4u] * x_hi.z + IQ4NL_LUT_F32[q4u.w >> 4u] * x_hi.w;
        acc_u = fma(du, s_lou + s_hiu, acc_u);
    }
    uint el = lane & 15u;
    uint is_hi = lane >> 4u;
    for (uint blk = n8; blk < b_end; ++blk) {
        ulong b_off = ulong(blk) * 18ul;
        device const uchar* bg = wg_row + b_off;
        device const uchar* bu = wu_row + b_off;
        float xv = sx[((blk - b_start) << 5u) + lane];
        float dg = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bg))));
        uchar qbg = bg[2u + el];
        uint nibg = (is_hi == 0u) ? (uint(qbg) & 0xFu) : (uint(qbg) >> 4u);
        acc_g = fma(dg * IQ4NL_LUT_F32[nibg], xv, acc_g);
        float du = float(as_type<half>(*(reinterpret_cast<device const ushort*>(bu))));
        uchar qbu = bu[2u + el];
        uint nibu = (is_hi == 0u) ? (uint(qbu) & 0xFu) : (uint(qbu) >> 4u);
        acc_u = fma(du * IQ4NL_LUT_F32[nibu], xv, acc_u);
    }
}

inline void gguf_moe_stage_grouped_bf16_tile(
    device const ushort* src,
    thread const ulong* bases,
    uint np,
    uint k0,
    uint tile,
    uint tid,
    threadgroup float* sx
) {
    uint tile4 = tile >> 2u;
    uint total4 = np * tile4;
    if (tile == 256u) {
        for (uint idx = tid; idx < total4; idx += 256u) {
            uint m = idx >> 6u;
            uint k = (idx & 63u) << 2u;
            *(reinterpret_cast<threadgroup float4*>(&sx[(m << 8u) + k])) = bf16x4_to_f32x4(
                *(reinterpret_cast<device const ushort4*>(src + bases[m] + ulong(k0 + k)))
            );
        }
    } else {
        for (uint idx = tid; idx < total4; idx += 256u) {
            uint m = idx / tile4;
            uint k = (idx % tile4) << 2u;
            *(reinterpret_cast<threadgroup float4*>(&sx[(m << 8u) + k])) = bf16x4_to_f32x4(
                *(reinterpret_cast<device const ushort4*>(src + bases[m] + ulong(k0 + k)))
            );
        }
        uint tail = tile & 3u;
        if (tail != 0u && tid < np * tail) {
            uint m = tid / tail;
            uint k = (tile4 << 2u) + (tid % tail);
            sx[(m << 8u) + k] = bf16_to_f32(src[bases[m] + ulong(k0 + k)]);
        }
    }
}

inline void decode_w256_q4k(
    device const uchar* row_ptr,
    uint k0,
    uint lane,
    thread uint& x_off_lo,
    thread uint& x_off_hi,
    thread float4& w_lo,
    thread float4& w_hi
) {
    uint il = lane >> 3u;
    uint sub_l = lane & 7u;
    uint is_lo = il << 1u;
    uint is_hi = is_lo + 1u;
    x_off_lo = (il << 6u) + (sub_l << 2u);
    x_off_hi = x_off_lo + 32u;
    device const uchar* b = row_ptr + ulong(k0 >> 8u) * 144ul;
    float d = float(as_type<half>(*(reinterpret_cast<device const ushort*>(b))));
    float dmin = float(as_type<half>(*(reinterpret_cast<device const ushort*>(b + 2u))));
    uint sc0 = *(reinterpret_cast<device const uint*>(b + 4u));
    uint sc1 = *(reinterpret_cast<device const uint*>(b + 8u));
    uint sc2 = *(reinterpret_cast<device const uint*>(b + 12u));
    float sl, ml, sh, mh;
    q4k_unpack_scale_min(sc0, sc1, sc2, is_lo, sl, ml);
    q4k_unpack_scale_min(sc0, sc1, sc2, is_hi, sh, mh);
    uint qs = *(reinterpret_cast<device const uint*>(b + 16u + (lane << 2u)));
    w_lo = float4(
        float(qs & 0xFu),
        float((qs >> 8u) & 0xFu),
        float((qs >> 16u) & 0xFu),
        float((qs >> 24u) & 0xFu)
    ) * (d * sl) - (dmin * ml);
    w_hi = float4(
        float((qs >> 4u) & 0xFu),
        float((qs >> 12u) & 0xFu),
        float((qs >> 20u) & 0xFu),
        float((qs >> 28u) & 0xFu)
    ) * (d * sh) - (dmin * mh);
}

inline void decode_w256_q5k(
    device const uchar* row_ptr,
    uint k0,
    uint lane,
    thread uint& x_off_lo,
    thread uint& x_off_hi,
    thread float4& w_lo,
    thread float4& w_hi
) {
    uint il = lane >> 3u;
    uint sub_l = lane & 7u;
    uint is_lo = il << 1u;
    uint is_hi = is_lo + 1u;
    uint sh1 = il << 1u;
    x_off_lo = (il << 6u) + (sub_l << 2u);
    x_off_hi = x_off_lo + 32u;
    device const uchar* b = row_ptr + ulong(k0 >> 8u) * 176ul;
    float d = float(as_type<half>(*(reinterpret_cast<device const ushort*>(b))));
    float dmin = float(as_type<half>(*(reinterpret_cast<device const ushort*>(b + 2u))));
    uint sc0 = *(reinterpret_cast<device const uint*>(b + 4u));
    uint sc1 = *(reinterpret_cast<device const uint*>(b + 8u));
    uint sc2 = *(reinterpret_cast<device const uint*>(b + 12u));
    float sl, ml, sh, mh;
    q4k_unpack_scale_min(sc0, sc1, sc2, is_lo, sl, ml);
    q4k_unpack_scale_min(sc0, sc1, sc2, is_hi, sh, mh);
    uint qh = *(reinterpret_cast<device const uint*>(b + 16u + (sub_l << 2u)));
    uint qs = *(reinterpret_cast<device const uint*>(b + 48u + (lane << 2u)));
    float4 q_lo, q_hi;
    q5k_unpack4(qs, qh, sh1, q_lo, q_hi);
    w_lo = q_lo * (d * sl) - (dmin * ml);
    w_hi = q_hi * (d * sh) - (dmin * mh);
}

inline void decode_w256_q6k(
    device const uchar* row_ptr,
    uint k0,
    uint lane,
    thread uint& x_off_lo,
    thread uint& x_off_hi,
    thread float4& w_lo,
    thread float4& w_hi
) {
    uint n = lane >> 4u;
    uint hi32 = (lane >> 3u) & 1u;
    uint l4 = lane & 7u;
    uint l0 = l4 << 2u;
    uint is = l4 >> 2u;
    uint ql_off = (n << 6u) + (hi32 << 5u) + l0;
    uint qh_off = 128u + (n << 5u) + l0;
    uint qh_sh_a = hi32 << 1u;
    uint qh_sh_b = qh_sh_a + 4u;
    uint sc_base = 192u + (n << 3u) + is + (hi32 << 1u);
    x_off_lo = (n << 7u) + (hi32 << 5u) + l0;
    x_off_hi = x_off_lo + 64u;
    device const uchar* b = row_ptr + ulong(k0 >> 8u) * 210ul;
    float d = float(as_type<half>(*(reinterpret_cast<device const ushort*>(b + 208u))));
    float da = d * float(int(*(reinterpret_cast<device const char*>(b + sc_base))));
    float db = d * float(int(*(reinterpret_cast<device const char*>(b + sc_base + 4u))));
    float4 qa, qb;
    q6k_unpack4(b, ql_off, qh_off, qh_sh_a, qh_sh_b, qa, qb);
    w_lo = qa * da;
    w_hi = qb * db;
}

inline void decode_w256_iq4xs(
    device const uchar* row_ptr,
    uint k0,
    uint lane,
    thread uint& x_off_lo,
    thread uint& x_off_hi,
    thread float4& w_lo,
    thread float4& w_hi
) {
    uint ib = lane >> 2u;
    uint sub_l = lane & 3u;
    x_off_lo = (ib << 5u) + (sub_l << 2u);
    x_off_hi = x_off_lo + 16u;
    device const uchar* b = row_ptr + ulong(k0 >> 8u) * 136ul;
    float d = float(as_type<half>(*(reinterpret_cast<device const ushort*>(b))));
    uint sh = uint(*(reinterpret_cast<device const ushort*>(b + 2u)));
    uint sl = *(reinterpret_cast<device const uint*>(b + 4u));
    uint ls = ((sl >> (ib << 2u)) & 0xFu) | (((sh >> (ib << 1u)) & 0x3u) << 4u);
    float dl = d * float(int(ls) - 32);
    uint qs = *(reinterpret_cast<device const uint*>(b + 8u + (lane << 2u)));
    w_lo = float4(
        IQ4NL_LUT_F32[qs & 0xFu],
        IQ4NL_LUT_F32[(qs >> 8u) & 0xFu],
        IQ4NL_LUT_F32[(qs >> 16u) & 0xFu],
        IQ4NL_LUT_F32[(qs >> 24u) & 0xFu]
    ) * dl;
    w_hi = float4(
        IQ4NL_LUT_F32[(qs >> 4u) & 0xFu],
        IQ4NL_LUT_F32[(qs >> 12u) & 0xFu],
        IQ4NL_LUT_F32[(qs >> 20u) & 0xFu],
        IQ4NL_LUT_F32[(qs >> 28u) & 0xFu]
    ) * dl;
}

inline void decode_w256_q8_0(
    device const uchar* row_ptr,
    uint k0,
    uint lane,
    thread uint& x_off_lo,
    thread uint& x_off_hi,
    thread float4& w_lo,
    thread float4& w_hi
) {
    uint sub_b = lane >> 3u;
    uint el = (lane & 7u) << 2u;
    x_off_lo = (sub_b << 5u) + el;
    x_off_hi = 128u + x_off_lo;
    uint b_idx = (k0 >> 5u) + sub_b;
    device const uchar* b0 = row_ptr + ulong(b_idx) * 34ul;
    device const uchar* b1 = b0 + 136ul;
    float d0 = float(as_type<half>(*(reinterpret_cast<device const ushort*>(b0))));
    packed_char4 q0 = *(reinterpret_cast<device const packed_char4*>(b0 + 2u + el));
    w_lo = float4(float(q0.x), float(q0.y), float(q0.z), float(q0.w)) * d0;
    float d1 = float(as_type<half>(*(reinterpret_cast<device const ushort*>(b1))));
    packed_char4 q1 = *(reinterpret_cast<device const packed_char4*>(b1 + 2u + el));
    w_hi = float4(float(q1.x), float(q1.y), float(q1.z), float(q1.w)) * d1;
}

inline void decode_w256_iq4nl(
    device const uchar* row_ptr,
    uint k0,
    uint lane,
    thread uint& x_off_lo,
    thread uint& x_off_hi,
    thread float4& w_lo,
    thread float4& w_hi
) {
    uint sub_b = lane >> 2u;
    uint el4 = (lane & 3u) << 2u;
    x_off_lo = (sub_b << 5u) + el4;
    x_off_hi = x_off_lo + 16u;
    device const uchar* b = row_ptr + ulong((k0 >> 5u) + sub_b) * 18ul;
    float d = float(as_type<half>(*(reinterpret_cast<device const ushort*>(b))));
    packed_uchar4 q4 = *(reinterpret_cast<device const packed_uchar4*>(b + 2u + el4));
    w_lo = float4(
        IQ4NL_LUT_F32[q4.x & 0xFu],
        IQ4NL_LUT_F32[q4.y & 0xFu],
        IQ4NL_LUT_F32[q4.z & 0xFu],
        IQ4NL_LUT_F32[q4.w & 0xFu]
    ) * d;
    w_hi = float4(
        IQ4NL_LUT_F32[q4.x >> 4u],
        IQ4NL_LUT_F32[q4.y >> 4u],
        IQ4NL_LUT_F32[q4.z >> 4u],
        IQ4NL_LUT_F32[q4.w >> 4u]
    ) * d;
}
"#,
    );
    for (fmt, blk_shift, blk_bytes, dot_fn, dec_fn) in [
        ("q4k", 8u32, 144u64, "q4k_dot_pair_tg", "decode_w256_q4k"),
        ("q5k", 8u32, 176u64, "q5k_dot_pair_tg", "decode_w256_q5k"),
        ("q6k", 8u32, 210u64, "q6k_dot_pair_tg", "decode_w256_q6k"),
        ("q8_0", 5u32, 34u64, "q8_0_dot_pair_tg", "decode_w256_q8_0"),
        ("iq4xs", 8u32, 136u64, "iq4xs_dot_pair_tg", "decode_w256_iq4xs"),
        ("iq4nl", 5u32, 18u64, "iq4nl_dot_pair_tg", "decode_w256_iq4nl"),
    ] {
        write!(
            s,
            r#"
// Native GGUF MoE gate+up+act ({fmt}), contiguous gate+up per expert.
// Grid: (ceil(inter_dim / 8), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_up_act_{fmt}(
    device const ushort* x [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const uchar* gate_up_w [[buffer(2)]],
    device ushort* out_h [[buffer(3)]],
    constant MslMoeFfnParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {{
        return;
    }}
    uint t_idx = tk_slot / p.top_k;
    uint eid = topk_ids[tk_slot];
    uint row = tg_id.x * 8u + simd_id;
    bool active = row < p.inter_dim;

    ulong x_base = ulong(t_idx) * ulong(p.h_dim);
    ulong row_stride = ulong(p.h_dim >> {blk_shift}u) * {blk_bytes}ul;
    ulong exp_base = ulong(eid) * ulong(2u * p.inter_dim) * row_stride;
    device const uchar* wg_row = gate_up_w + exp_base + ulong(row) * row_stride;
    device const uchar* wu_row = wg_row + ulong(p.inter_dim) * row_stride;

    float cg = 0.0f;
    float cu = 0.0f;
    for (uint k0 = 0u; k0 < p.h_dim; k0 += 1024u) {{
        uint tile = min(1024u, p.h_dim - k0);
        gguf_moe_stage_bf16_tile(x, x_base, k0, tile, tid, sx);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {{
            {dot_fn}(sx, k0, tile, wg_row, wu_row, lane, cg, cu);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    cg = simd_sum(cg);
    cu = simd_sum(cu);
    if (active && lane == 0u) {{
        out_h[ulong(tk_slot) * ulong(p.inter_dim) + ulong(row)] = f32_to_bf16(
            moe_act_select(cg, p.act_kind) * cu
        );
    }}
}}

// Native GGUF MoE down_proj + topk_weights combine ({fmt}), 2 rows/simdgroup = 16 rows/TG.
// Grid: (ceil(h_dim / 16), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_down_combine_{fmt}(
    device const ushort* moe_h [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device const uchar* down_w [[buffer(3)]],
    device float* y_accum [[buffer(4)]],
    constant MslMoeFfnParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {{
        return;
    }}
    uint eid = topk_ids[tk_slot];
    float rw = topk_weights[tk_slot];
    uint r0 = tg_id.x * 16u + (simd_id << 1u);
    uint r1 = r0 + 1u;
    bool act0 = r0 < p.h_dim;
    bool act1 = r1 < p.h_dim;

    ulong h_base = ulong(tk_slot) * ulong(p.inter_dim);
    ulong row_stride = ulong(p.inter_dim >> {blk_shift}u) * {blk_bytes}ul;
    ulong exp_base = ulong(eid) * ulong(p.h_dim) * row_stride;
    device const uchar* w0_row = down_w + exp_base + ulong(r0) * row_stride;
    device const uchar* w1_row = act1 ? (w0_row + row_stride) : w0_row;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint k0 = 0u; k0 < p.inter_dim; k0 += 1024u) {{
        uint tile = min(1024u, p.inter_dim - k0);
        gguf_moe_stage_bf16_tile(moe_h, h_base, k0, tile, tid, sx);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (act0) {{
            {dot_fn}(sx, k0, tile, w0_row, w1_row, lane, acc0, acc1);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {{
        ulong out_base = ulong(tk_slot) * ulong(p.h_dim);
        if (act0) {{
            y_accum[out_base + ulong(r0)] = acc0 * rw;
        }}
        if (act1) {{
            y_accum[out_base + ulong(r1)] = acc1 * rw;
        }}
    }}
}}

// Grouped multi-token GGUF MoE gate+up+act ({fmt}), reading each unique expert weight once
// for up to 8 (token, topk_slot) pairs per chunk (handles arbitrary group sizes).
// pair_slots[i] encodes flat slot = t_idx * top_k + k_slot; writes out_h[slot * inter_dim + r].
// Grid: (ceil(inter_dim / 8), num_active_experts, 1), Threadgroup: (256, 1, 1).
kernel void moe_up_act_{fmt}_grouped(
    device const ushort* x [[buffer(0)]],
    device const uint* expert_ids [[buffer(1)]],
    device const uint* pair_offsets [[buffer(2)]],
    device const uint* pair_slots [[buffer(3)]],
    device const uchar* gate_up_w [[buffer(4)]],
    device ushort* out_h [[buffer(5)]],
    constant MslGgufGroupedMoeParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sx[2048];
    uint e_idx = tg_id.y;
    uint r = tg_id.x * 8u + simd_id;
    if (e_idx >= p.num_active_experts) {{
        return;
    }}
    bool active_r = r < p.inter_dim;
    uint p_start = pair_offsets[e_idx];
    uint p_end = pair_offsets[e_idx + 1u];
    uint eid = expert_ids[e_idx];

    ulong row_stride = ulong(p.h_dim >> {blk_shift}u) * {blk_bytes}ul;
    ulong exp_base = ulong(eid) * ulong(p.inter_dim * 2u) * row_stride;
    device const uchar* wg_row = gate_up_w + exp_base + ulong(r) * row_stride;
    device const uchar* wu_row = wg_row + ulong(p.inter_dim) * row_stride;

    for (uint p0 = p_start; p0 < p_end; p0 += 8u) {{
        uint np = min(8u, p_end - p0);
        uint slots_loc[8];
        ulong src_bases[8];
        float ag[8];
        float au[8];
        for (uint m = 0u; m < np; ++m) {{
            uint slot = pair_slots[p0 + m];
            slots_loc[m] = slot;
            src_bases[m] = ulong(slot / p.top_k) * ulong(p.h_dim);
            ag[m] = 0.0f;
            au[m] = 0.0f;
        }}
        for (uint k0 = 0u; k0 < p.h_dim; k0 += 256u) {{
            uint tile = min(256u, p.h_dim - k0);
            gguf_moe_stage_grouped_bf16_tile(x, src_bases, np, k0, tile, tid, sx);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active_r) {{
                if (tile == 256u) {{
                    uint x_off_lo, x_off_hi;
                    float4 wg_lo, wg_hi, wu_lo, wu_hi;
                    {dec_fn}(wg_row, k0, lane, x_off_lo, x_off_hi, wg_lo, wg_hi);
                    for (uint m = 0u; m < np; ++m) {{
                        threadgroup const float* sxm = sx + (m << 8u);
                        float4 x_lo = *(reinterpret_cast<threadgroup const float4*>(sxm + x_off_lo));
                        float4 x_hi = *(reinterpret_cast<threadgroup const float4*>(sxm + x_off_hi));
                        ag[m] += dot(wg_lo, x_lo) + dot(wg_hi, x_hi);
                    }}
                    {dec_fn}(wu_row, k0, lane, x_off_lo, x_off_hi, wu_lo, wu_hi);
                    for (uint m = 0u; m < np; ++m) {{
                        threadgroup const float* sxm = sx + (m << 8u);
                        float4 x_lo = *(reinterpret_cast<threadgroup const float4*>(sxm + x_off_lo));
                        float4 x_hi = *(reinterpret_cast<threadgroup const float4*>(sxm + x_off_hi));
                        au[m] += dot(wu_lo, x_lo) + dot(wu_hi, x_hi);
                    }}
                }} else {{
                    for (uint m = 0u; m < np; ++m) {{
                        {dot_fn}(sx + (m << 8u), k0, tile, wg_row, wu_row, lane, ag[m], au[m]);
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        if (active_r) {{
            for (uint m = 0u; m < np; ++m) {{
                float g = simd_sum(ag[m]);
                float u = simd_sum(au[m]);
                if (lane == 0u) {{
                    out_h[ulong(slots_loc[m]) * ulong(p.inter_dim) + ulong(r)] =
                        f32_to_bf16(moe_act_select(g, p.act_kind) * u);
                }}
            }}
        }}
    }}
}}

// Grouped multi-token GGUF MoE down projection + weight multiply ({fmt}), reading each active
// expert weight once per chunk of up to 8 (token, topk_slot) pairs and writing y_accum[slot, r].
// Grid: (ceil(h_dim / 16), num_active_experts, 1), Threadgroup: (256, 1, 1).
kernel void moe_down_combine_{fmt}_grouped(
    device const ushort* moe_h [[buffer(0)]],
    device const uint* expert_ids [[buffer(1)]],
    device const uint* pair_offsets [[buffer(2)]],
    device const uint* pair_slots [[buffer(3)]],
    device const float* topk_weights [[buffer(4)]],
    device const uchar* down_w [[buffer(5)]],
    device float* y_accum [[buffer(6)]],
    constant MslGgufGroupedMoeParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sx[2048];
    uint e_idx = tg_id.y;
    if (e_idx >= p.num_active_experts) {{
        return;
    }}
    uint p_start = pair_offsets[e_idx];
    uint p_end = pair_offsets[e_idx + 1u];
    uint eid = expert_ids[e_idx];

    uint r0 = tg_id.x * 16u + (simd_id << 1u);
    uint r1 = r0 + 1u;
    bool act0 = r0 < p.h_dim;
    bool act1 = r1 < p.h_dim;

    ulong row_stride = ulong(p.inter_dim >> {blk_shift}u) * {blk_bytes}ul;
    ulong exp_base = ulong(eid) * ulong(p.h_dim) * row_stride;
    device const uchar* w0_row = down_w + exp_base + ulong(r0) * row_stride;
    device const uchar* w1_row = act1 ? (w0_row + row_stride) : w0_row;

    for (uint p0 = p_start; p0 < p_end; p0 += 8u) {{
        uint np = min(8u, p_end - p0);
        uint slots_loc[8];
        ulong src_bases[8];
        float rws[8];
        float acc0[8];
        float acc1[8];
        for (uint m = 0u; m < np; ++m) {{
            uint slot = pair_slots[p0 + m];
            slots_loc[m] = slot;
            src_bases[m] = ulong(slot) * ulong(p.inter_dim);
            rws[m] = topk_weights[slot];
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }}
        for (uint k0 = 0u; k0 < p.inter_dim; k0 += 256u) {{
            uint tile = min(256u, p.inter_dim - k0);
            gguf_moe_stage_grouped_bf16_tile(moe_h, src_bases, np, k0, tile, tid, sx);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (act0) {{
                if (tile == 256u) {{
                    uint x_off_lo, x_off_hi;
                    float4 w0_lo, w0_hi, w1_lo, w1_hi;
                    {dec_fn}(w0_row, k0, lane, x_off_lo, x_off_hi, w0_lo, w0_hi);
                    for (uint m = 0u; m < np; ++m) {{
                        threadgroup const float* sxm = sx + (m << 8u);
                        float4 x_lo = *(reinterpret_cast<threadgroup const float4*>(sxm + x_off_lo));
                        float4 x_hi = *(reinterpret_cast<threadgroup const float4*>(sxm + x_off_hi));
                        acc0[m] += dot(w0_lo, x_lo) + dot(w0_hi, x_hi);
                    }}
                    if (act1) {{
                        {dec_fn}(w1_row, k0, lane, x_off_lo, x_off_hi, w1_lo, w1_hi);
                        for (uint m = 0u; m < np; ++m) {{
                            threadgroup const float* sxm = sx + (m << 8u);
                            float4 x_lo = *(reinterpret_cast<threadgroup const float4*>(sxm + x_off_lo));
                            float4 x_hi = *(reinterpret_cast<threadgroup const float4*>(sxm + x_off_hi));
                            acc1[m] += dot(w1_lo, x_lo) + dot(w1_hi, x_hi);
                        }}
                    }}
                }} else {{
                    for (uint m = 0u; m < np; ++m) {{
                        {dot_fn}(sx + (m << 8u), k0, tile, w0_row, w1_row, lane, acc0[m], acc1[m]);
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        if (act0) {{
            for (uint m = 0u; m < np; ++m) {{
                float s0 = simd_sum(acc0[m]);
                float s1 = act1 ? simd_sum(acc1[m]) : 0.0f;
                if (lane == 0u) {{
                    ulong out_base = ulong(slots_loc[m]) * ulong(p.h_dim);
                    y_accum[out_base + ulong(r0)] = s0 * rws[m];
                    if (act1) {{
                        y_accum[out_base + ulong(r1)] = s1 * rws[m];
                    }}
                }}
            }}
        }}
    }}
}}
"#
        )
        .expect("format gguf_native moe kernel");
    }
    s.push_str(
        r#"
static inline uint mlx_read_q(
    device const uchar* w_row,
    uint col,
    uint bits,
    uint mask,
    uint row_bytes
) {
    if (bits == 4u) {
        uchar b = w_row[col >> 1u];
        return (col & 1u) ? uint(b >> 4u) : uint(b & 0x0Fu);
    }
    if (bits == 8u) {
        return uint(w_row[col]);
    }
    uint bit_pos = col * bits;
    uint byte_idx = bit_pos >> 3u;
    uint bit_off = bit_pos & 7u;
    uint b0 = uint(w_row[byte_idx]);
    uint b1 = (byte_idx + 1u < row_bytes) ? uint(w_row[byte_idx + 1u]) : 0u;
    return ((b0 | (b1 << 8u)) >> bit_off) & mask;
}

static inline void mlx_unpack_bits_gs(
    constant MslLinearParams& p,
    thread uint& bits,
    thread uint& group_size
) {
    bits = p.use_hadamard & 0xFFu;
    group_size = (p.use_hadamard >= 256u) ? (p.use_hadamard >> 8u) : p._pad0;
}

static inline float mlx_dot16_b4(
    device const uchar* w_row,
    uint c,
    float4 x0,
    float4 x1,
    float4 x2,
    float4 x3
) {
    uint2 qw = *(reinterpret_cast<device const uint2*>(w_row + (c >> 1u)));
    uint lo = qw.x;
    uint hi = qw.y;
    float4 q0 = float4(float(lo & 0xFu), float((lo >> 4u) & 0xFu), float((lo >> 8u) & 0xFu), float((lo >> 12u) & 0xFu));
    float4 q1 = float4(float((lo >> 16u) & 0xFu), float((lo >> 20u) & 0xFu), float((lo >> 24u) & 0xFu), float(lo >> 28u));
    float4 q2 = float4(float(hi & 0xFu), float((hi >> 4u) & 0xFu), float((hi >> 8u) & 0xFu), float((hi >> 12u) & 0xFu));
    float4 q3 = float4(float((hi >> 16u) & 0xFu), float((hi >> 20u) & 0xFu), float((hi >> 24u) & 0xFu), float(hi >> 28u));
    return (dot(q0, x0) + dot(q1, x1)) + (dot(q2, x2) + dot(q3, x3));
}

static inline float mlx_dot16_b6(
    device const uchar* w_row,
    uint c,
    float4 x0,
    float4 x1,
    float4 x2,
    float4 x3
) {
    device const uint* wp = reinterpret_cast<device const uint*>(w_row + ((c * 3u) >> 2u));
    uint u0 = wp[0];
    uint u1 = wp[1];
    uint u2 = wp[2];
    float4 q0 = float4(
        float(u0 & 0x3Fu),
        float((u0 >> 6u) & 0x3Fu),
        float((u0 >> 12u) & 0x3Fu),
        float((u0 >> 18u) & 0x3Fu)
    );
    float4 q1 = float4(
        float((u0 >> 24u) & 0x3Fu),
        float((u0 >> 30u) | ((u1 & 0x0Fu) << 2u)),
        float((u1 >> 4u) & 0x3Fu),
        float((u1 >> 10u) & 0x3Fu)
    );
    float4 q2 = float4(
        float((u1 >> 16u) & 0x3Fu),
        float((u1 >> 22u) & 0x3Fu),
        float((u1 >> 28u) | ((u2 & 0x03u) << 4u)),
        float((u2 >> 2u) & 0x3Fu)
    );
    float4 q3 = float4(
        float((u2 >> 8u) & 0x3Fu),
        float((u2 >> 14u) & 0x3Fu),
        float((u2 >> 20u) & 0x3Fu),
        float((u2 >> 26u) & 0x3Fu)
    );
    return (dot(q0, x0) + dot(q1, x1)) + (dot(q2, x2) + dot(q3, x3));
}

static inline float mlx_dot16_b8(
    device const uchar* w_row,
    uint c,
    float4 x0,
    float4 x1,
    float4 x2,
    float4 x3
) {
    device const uint2* wp = reinterpret_cast<device const uint2*>(w_row + c);
    uint2 a = wp[0];
    uint2 b = wp[1];
    float4 q0 = float4(float(a.x & 0xFFu), float((a.x >> 8u) & 0xFFu), float((a.x >> 16u) & 0xFFu), float(a.x >> 24u));
    float4 q1 = float4(float(a.y & 0xFFu), float((a.y >> 8u) & 0xFFu), float((a.y >> 16u) & 0xFFu), float(a.y >> 24u));
    float4 q2 = float4(float(b.x & 0xFFu), float((b.x >> 8u) & 0xFFu), float((b.x >> 16u) & 0xFFu), float(b.x >> 24u));
    float4 q3 = float4(float(b.y & 0xFFu), float((b.y >> 8u) & 0xFFu), float((b.y >> 16u) & 0xFFu), float(b.y >> 24u));
    return (dot(q0, x0) + dot(q1, x1)) + (dot(q2, x2) + dot(q3, x3));
}

static inline float mlx_dot16_b2(
    device const uchar* w_row,
    uint c,
    float4 x0,
    float4 x1,
    float4 x2,
    float4 x3
) {
    uint qw = *(reinterpret_cast<device const uint*>(w_row + (c >> 2u)));
    float4 q0 = float4(float(qw & 3u), float((qw >> 2u) & 3u), float((qw >> 4u) & 3u), float((qw >> 6u) & 3u));
    float4 q1 = float4(float((qw >> 8u) & 3u), float((qw >> 10u) & 3u), float((qw >> 12u) & 3u), float((qw >> 14u) & 3u));
    float4 q2 = float4(float((qw >> 16u) & 3u), float((qw >> 18u) & 3u), float((qw >> 20u) & 3u), float((qw >> 22u) & 3u));
    float4 q3 = float4(float((qw >> 24u) & 3u), float((qw >> 26u) & 3u), float((qw >> 28u) & 3u), float(qw >> 30u));
    return (dot(q0, x0) + dot(q1, x1)) + (dot(q2, x2) + dot(q3, x3));
}

static inline float mlx_dot16_b3(
    device const uchar* w_row,
    uint c,
    float4 x0,
    float4 x1,
    float4 x2,
    float4 x3
) {
    device const ushort* wp = reinterpret_cast<device const ushort*>(w_row + ((c * 3u) >> 3u));
    uint lo = uint(wp[0]) | (uint(wp[1]) << 16u);
    uint hi = uint(wp[2]);
    float4 q0 = float4(float(lo & 7u), float((lo >> 3u) & 7u), float((lo >> 6u) & 7u), float((lo >> 9u) & 7u));
    float4 q1 = float4(float((lo >> 12u) & 7u), float((lo >> 15u) & 7u), float((lo >> 18u) & 7u), float((lo >> 21u) & 7u));
    float4 q2 = float4(
        float((lo >> 24u) & 7u),
        float((lo >> 27u) & 7u),
        float((lo >> 30u) | ((hi & 1u) << 2u)),
        float((hi >> 1u) & 7u)
    );
    float4 q3 = float4(
        float((hi >> 4u) & 7u),
        float((hi >> 7u) & 7u),
        float((hi >> 10u) & 7u),
        float((hi >> 13u) & 7u)
    );
    return (dot(q0, x0) + dot(q1, x1)) + (dot(q2, x2) + dot(q3, x3));
}

static inline void mlx_affine_dot_row_quad(
    device const ushort* x,
    device const uchar* w0,
    device const ushort* s0_row,
    device const ushort* b0_row,
    device const uchar* w1,
    device const ushort* s1_row,
    device const ushort* b1_row,
    device const uchar* w2,
    device const ushort* s2_row,
    device const ushort* b2_row,
    device const uchar* w3,
    device const ushort* s3_row,
    device const ushort* b3_row,
    uint cols,
    uint bits,
    uint group_size,
    uint lane,
    thread float& out0,
    thread float& out1,
    thread float& out2,
    thread float& out3
) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint gs_shift = (group_size == 128u) ? 7u : ((group_size == 64u) ? 6u : 5u);
    if (bits == 4u) {
        for (uint k_base = 0u; k_base < cols; k_base += 512u) {
            uint c = k_base + (lane << 4u);
            if (c < cols) {
                uint g = c >> gs_shift;
                device const ushort4* xp = reinterpret_cast<device const ushort4*>(x + c);
                float4 x0 = bf16x4_to_f32x4(xp[0]);
                float4 x1 = bf16x4_to_f32x4(xp[1]);
                float4 x2 = bf16x4_to_f32x4(xp[2]);
                float4 x3 = bf16x4_to_f32x4(xp[3]);
                float4 xs = (x0 + x1) + (x2 + x3);
                float sum_x = (xs.x + xs.y) + (xs.z + xs.w);
                a0 = fma(bf16_to_f32(s0_row[g]), mlx_dot16_b4(w0, c, x0, x1, x2, x3), fma(bf16_to_f32(b0_row[g]), sum_x, a0));
                a1 = fma(bf16_to_f32(s1_row[g]), mlx_dot16_b4(w1, c, x0, x1, x2, x3), fma(bf16_to_f32(b1_row[g]), sum_x, a1));
                a2 = fma(bf16_to_f32(s2_row[g]), mlx_dot16_b4(w2, c, x0, x1, x2, x3), fma(bf16_to_f32(b2_row[g]), sum_x, a2));
                a3 = fma(bf16_to_f32(s3_row[g]), mlx_dot16_b4(w3, c, x0, x1, x2, x3), fma(bf16_to_f32(b3_row[g]), sum_x, a3));
            }
        }
    } else if (bits == 6u) {
        for (uint k_base = 0u; k_base < cols; k_base += 512u) {
            uint c = k_base + (lane << 4u);
            if (c < cols) {
                uint g = c >> gs_shift;
                device const ushort4* xp = reinterpret_cast<device const ushort4*>(x + c);
                float4 x0 = bf16x4_to_f32x4(xp[0]);
                float4 x1 = bf16x4_to_f32x4(xp[1]);
                float4 x2 = bf16x4_to_f32x4(xp[2]);
                float4 x3 = bf16x4_to_f32x4(xp[3]);
                float4 xs = (x0 + x1) + (x2 + x3);
                float sum_x = (xs.x + xs.y) + (xs.z + xs.w);
                a0 = fma(bf16_to_f32(s0_row[g]), mlx_dot16_b6(w0, c, x0, x1, x2, x3), fma(bf16_to_f32(b0_row[g]), sum_x, a0));
                a1 = fma(bf16_to_f32(s1_row[g]), mlx_dot16_b6(w1, c, x0, x1, x2, x3), fma(bf16_to_f32(b1_row[g]), sum_x, a1));
                a2 = fma(bf16_to_f32(s2_row[g]), mlx_dot16_b6(w2, c, x0, x1, x2, x3), fma(bf16_to_f32(b2_row[g]), sum_x, a2));
                a3 = fma(bf16_to_f32(s3_row[g]), mlx_dot16_b6(w3, c, x0, x1, x2, x3), fma(bf16_to_f32(b3_row[g]), sum_x, a3));
            }
        }
    } else if (bits == 8u) {
        for (uint k_base = 0u; k_base < cols; k_base += 512u) {
            uint c = k_base + (lane << 4u);
            if (c < cols) {
                uint g = c >> gs_shift;
                device const ushort4* xp = reinterpret_cast<device const ushort4*>(x + c);
                float4 x0 = bf16x4_to_f32x4(xp[0]);
                float4 x1 = bf16x4_to_f32x4(xp[1]);
                float4 x2 = bf16x4_to_f32x4(xp[2]);
                float4 x3 = bf16x4_to_f32x4(xp[3]);
                float4 xs = (x0 + x1) + (x2 + x3);
                float sum_x = (xs.x + xs.y) + (xs.z + xs.w);
                a0 = fma(bf16_to_f32(s0_row[g]), mlx_dot16_b8(w0, c, x0, x1, x2, x3), fma(bf16_to_f32(b0_row[g]), sum_x, a0));
                a1 = fma(bf16_to_f32(s1_row[g]), mlx_dot16_b8(w1, c, x0, x1, x2, x3), fma(bf16_to_f32(b1_row[g]), sum_x, a1));
                a2 = fma(bf16_to_f32(s2_row[g]), mlx_dot16_b8(w2, c, x0, x1, x2, x3), fma(bf16_to_f32(b2_row[g]), sum_x, a2));
                a3 = fma(bf16_to_f32(s3_row[g]), mlx_dot16_b8(w3, c, x0, x1, x2, x3), fma(bf16_to_f32(b3_row[g]), sum_x, a3));
            }
        }
    } else if (bits == 2u) {
        for (uint k_base = 0u; k_base < cols; k_base += 512u) {
            uint c = k_base + (lane << 4u);
            if (c < cols) {
                uint g = c >> gs_shift;
                device const ushort4* xp = reinterpret_cast<device const ushort4*>(x + c);
                float4 x0 = bf16x4_to_f32x4(xp[0]);
                float4 x1 = bf16x4_to_f32x4(xp[1]);
                float4 x2 = bf16x4_to_f32x4(xp[2]);
                float4 x3 = bf16x4_to_f32x4(xp[3]);
                float4 xs = (x0 + x1) + (x2 + x3);
                float sum_x = (xs.x + xs.y) + (xs.z + xs.w);
                a0 = fma(bf16_to_f32(s0_row[g]), mlx_dot16_b2(w0, c, x0, x1, x2, x3), fma(bf16_to_f32(b0_row[g]), sum_x, a0));
                a1 = fma(bf16_to_f32(s1_row[g]), mlx_dot16_b2(w1, c, x0, x1, x2, x3), fma(bf16_to_f32(b1_row[g]), sum_x, a1));
                a2 = fma(bf16_to_f32(s2_row[g]), mlx_dot16_b2(w2, c, x0, x1, x2, x3), fma(bf16_to_f32(b2_row[g]), sum_x, a2));
                a3 = fma(bf16_to_f32(s3_row[g]), mlx_dot16_b2(w3, c, x0, x1, x2, x3), fma(bf16_to_f32(b3_row[g]), sum_x, a3));
            }
        }
    } else {
        for (uint k_base = 0u; k_base < cols; k_base += 512u) {
            uint c = k_base + (lane << 4u);
            if (c < cols) {
                uint g = c >> gs_shift;
                device const ushort4* xp = reinterpret_cast<device const ushort4*>(x + c);
                float4 x0 = bf16x4_to_f32x4(xp[0]);
                float4 x1 = bf16x4_to_f32x4(xp[1]);
                float4 x2 = bf16x4_to_f32x4(xp[2]);
                float4 x3 = bf16x4_to_f32x4(xp[3]);
                float4 xs = (x0 + x1) + (x2 + x3);
                float sum_x = (xs.x + xs.y) + (xs.z + xs.w);
                a0 = fma(bf16_to_f32(s0_row[g]), mlx_dot16_b3(w0, c, x0, x1, x2, x3), fma(bf16_to_f32(b0_row[g]), sum_x, a0));
                a1 = fma(bf16_to_f32(s1_row[g]), mlx_dot16_b3(w1, c, x0, x1, x2, x3), fma(bf16_to_f32(b1_row[g]), sum_x, a1));
                a2 = fma(bf16_to_f32(s2_row[g]), mlx_dot16_b3(w2, c, x0, x1, x2, x3), fma(bf16_to_f32(b2_row[g]), sum_x, a2));
                a3 = fma(bf16_to_f32(s3_row[g]), mlx_dot16_b3(w3, c, x0, x1, x2, x3), fma(bf16_to_f32(b3_row[g]), sum_x, a3));
            }
        }
    }
    out0 = simd_sum(a0);
    out1 = simd_sum(a1);
    out2 = simd_sum(a2);
    out3 = simd_sum(a3);
}

// Native MLX affine 4-row wide-load decode GEMV (T=1).
// p.use_hadamard carries bits | (group_size << 8).
// Ungated grid: (ceil(rows / 16), 1, 1); gated grid: (ceil(rows / 8), 1, 1); TG: (128, 1, 1).
kernel void gemv_mlx_affine_vec(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device const uchar* w_up [[buffer(4)]],
    device const ushort* scales_up [[buffer(5)]],
    device const ushort* biases_up [[buffer(6)]],
    device ushort* out_bf16 [[buffer(7)]],
    device float* out_f32 [[buffer(8)]],
    constant MslLinearParams& p [[buffer(9)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (p.t_count == 0u) {
        return;
    }
    uint bits, group_size;
    mlx_unpack_bits_gs(p, bits, group_size);
    ulong row_bytes = (ulong(p.cols) * ulong(bits)) >> 3ul;
    ulong num_groups = ulong(p.cols / group_size);
    if (p.epilogue < 2u) {
        uint r0 = (tg_x * 4u + simd_id) * 4u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        bool has2 = (r0 + 2u) < p.rows;
        bool has3 = (r0 + 3u) < p.rows;
        device const uchar* w0 = w_packed + ulong(r0) * row_bytes;
        device const ushort* s0 = scales + ulong(r0) * num_groups;
        device const ushort* b0 = biases + ulong(r0) * num_groups;
        device const uchar* w1 = has1 ? (w0 + row_bytes) : w0;
        device const ushort* s1 = has1 ? (s0 + num_groups) : s0;
        device const ushort* b1 = has1 ? (b0 + num_groups) : b0;
        device const uchar* w2 = has2 ? (w0 + 2ul * row_bytes) : w0;
        device const ushort* s2 = has2 ? (s0 + 2ul * num_groups) : s0;
        device const ushort* b2 = has2 ? (b0 + 2ul * num_groups) : b0;
        device const uchar* w3 = has3 ? (w0 + 3ul * row_bytes) : w0;
        device const ushort* s3 = has3 ? (s0 + 3ul * num_groups) : s0;
        device const ushort* b3 = has3 ? (b0 + 3ul * num_groups) : b0;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        mlx_affine_dot_row_quad(
            x, w0, s0, b0, w1, s1, b1, w2, s2, b2, w3, s3, b3,
            p.cols, bits, group_size, lane, v0, v1, v2, v3
        );
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(r0), v0, 0.0f, out_bf16, out_f32);
            if (has1) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 1u), v1, 0.0f, out_bf16, out_f32);
            }
            if (has2) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 2u), v2, 0.0f, out_bf16, out_f32);
            }
            if (has3) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 3u), v3, 0.0f, out_bf16, out_f32);
            }
        }
    } else {
        uint r0 = (tg_x * 4u + simd_id) * 2u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        device const uchar* wg0 = w_packed + ulong(r0) * row_bytes;
        device const ushort* sg0 = scales + ulong(r0) * num_groups;
        device const ushort* bg0 = biases + ulong(r0) * num_groups;
        device const uchar* wg1 = has1 ? (wg0 + row_bytes) : wg0;
        device const ushort* sg1 = has1 ? (sg0 + num_groups) : sg0;
        device const ushort* bg1 = has1 ? (bg0 + num_groups) : bg0;
        device const uchar* wu0 = w_up + ulong(r0) * row_bytes;
        device const ushort* su0 = scales_up + ulong(r0) * num_groups;
        device const ushort* bu0 = biases_up + ulong(r0) * num_groups;
        device const uchar* wu1 = has1 ? (wu0 + row_bytes) : wu0;
        device const ushort* su1 = has1 ? (su0 + num_groups) : su0;
        device const ushort* bu1 = has1 ? (bu0 + num_groups) : bu0;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        mlx_affine_dot_row_quad(
            x, wg0, sg0, bg0, wu0, su0, bu0, wg1, sg1, bg1, wu1, su1, bu1,
            p.cols, bits, group_size, lane, g0, u0, g1, u1
        );
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(r0), g0, u0, out_bf16, out_f32);
            if (has1) {
                write_gguf_native_out(p.epilogue, ulong(r0 + 1u), g1, u1, out_bf16, out_f32);
            }
        }
    }
}

inline void mlx_affine_decode_tile64(
    device const uchar* w_row,
    device const ushort* s_row,
    device const ushort* b_row,
    bool valid_r,
    uint k0,
    uint bits,
    uint gs_shift,
    uint ri,
    uint qi,
    threadgroup half* tg_w
) {
    uint k_base = qi << 4u;
    if (!valid_r) {
        for (uint j = 0u; j < 16u; ++j) {
            tg_w[((k_base + j) << 5u) + ri] = half(0.0f);
        }
        return;
    }
    uint c = k0 + k_base;
    uint g = c >> gs_shift;
    float sc = bf16_to_f32(s_row[g]);
    float bi = bf16_to_f32(b_row[g]);
    if (bits == 4u) {
        uint2 qw = *(reinterpret_cast<device const uint2*>(w_row + (c >> 1u)));
        uint lo = qw.x;
        uint hi = qw.y;
        for (uint j = 0u; j < 8u; ++j) {
            uint sh = j << 2u;
            tg_w[((k_base + j) << 5u) + ri] = clamp_f32_to_half(fma(float((lo >> sh) & 0xFu), sc, bi));
            tg_w[((k_base + 8u + j) << 5u) + ri] = clamp_f32_to_half(fma(float((hi >> sh) & 0xFu), sc, bi));
        }
    } else if (bits == 6u) {
        device const uint* wp = reinterpret_cast<device const uint*>(w_row + ((c * 3u) >> 2u));
        uint u0 = wp[0];
        uint u1 = wp[1];
        uint u2 = wp[2];
        uint q[16] = {
            u0 & 0x3Fu,
            (u0 >> 6u) & 0x3Fu,
            (u0 >> 12u) & 0x3Fu,
            (u0 >> 18u) & 0x3Fu,
            (u0 >> 24u) & 0x3Fu,
            (u0 >> 30u) | ((u1 & 0x0Fu) << 2u),
            (u1 >> 4u) & 0x3Fu,
            (u1 >> 10u) & 0x3Fu,
            (u1 >> 16u) & 0x3Fu,
            (u1 >> 22u) & 0x3Fu,
            (u1 >> 28u) | ((u2 & 0x03u) << 4u),
            (u2 >> 2u) & 0x3Fu,
            (u2 >> 8u) & 0x3Fu,
            (u2 >> 14u) & 0x3Fu,
            (u2 >> 20u) & 0x3Fu,
            (u2 >> 26u) & 0x3Fu
        };
        for (uint j = 0u; j < 16u; ++j) {
            tg_w[((k_base + j) << 5u) + ri] = clamp_f32_to_half(fma(float(q[j]), sc, bi));
        }
    } else if (bits == 8u) {
        device const uint2* wp = reinterpret_cast<device const uint2*>(w_row + c);
        uint wv[4] = { wp[0].x, wp[0].y, wp[1].x, wp[1].y };
        for (uint p4 = 0u; p4 < 4u; ++p4) {
            uint w = wv[p4];
            uint b0 = k_base + (p4 << 2u);
            tg_w[(b0 << 5u) + ri] = clamp_f32_to_half(fma(float(w & 0xFFu), sc, bi));
            tg_w[((b0 + 1u) << 5u) + ri] = clamp_f32_to_half(fma(float((w >> 8u) & 0xFFu), sc, bi));
            tg_w[((b0 + 2u) << 5u) + ri] = clamp_f32_to_half(fma(float((w >> 16u) & 0xFFu), sc, bi));
            tg_w[((b0 + 3u) << 5u) + ri] = clamp_f32_to_half(fma(float(w >> 24u), sc, bi));
        }
    } else if (bits == 2u) {
        uint qw = *(reinterpret_cast<device const uint*>(w_row + (c >> 2u)));
        for (uint j = 0u; j < 16u; ++j) {
            tg_w[((k_base + j) << 5u) + ri] = clamp_f32_to_half(fma(float((qw >> (j << 1u)) & 3u), sc, bi));
        }
    } else {
        device const ushort* wp = reinterpret_cast<device const ushort*>(w_row + ((c * 3u) >> 3u));
        uint lo = uint(wp[0]) | (uint(wp[1]) << 16u);
        uint hi = uint(wp[2]);
        for (uint j = 0u; j < 10u; ++j) {
            tg_w[((k_base + j) << 5u) + ri] = clamp_f32_to_half(fma(float((lo >> (j * 3u)) & 7u), sc, bi));
        }
        tg_w[((k_base + 10u) << 5u) + ri] = clamp_f32_to_half(fma(float((lo >> 30u) | ((hi & 1u) << 2u)), sc, bi));
        for (uint j = 0u; j < 5u; ++j) {
            tg_w[((k_base + 11u + j) << 5u) + ri] = clamp_f32_to_half(fma(float((hi >> (1u + j * 3u)) & 7u), sc, bi));
        }
    }
}

// Native MLX affine simdgroup_matrix 8x8 prefill GEMM (t_count >= 16, cols % 64 == 0): BM=32, BN=32, BK=64.
// p.use_hadamard carries bits | (group_size << 8).
// Grid: (ceil(rows / 32), ceil(t_count / 32), 1), Threadgroup: (128, 1, 1).
kernel void gemm_mma_mlx_affine(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device const uchar* w_up [[buffer(4)]],
    device const ushort* scales_up [[buffer(5)]],
    device const ushort* biases_up [[buffer(6)]],
    device ushort* out_bf16 [[buffer(7)]],
    device float* out_f32 [[buffer(8)]],
    constant MslLinearParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_a[1024];
    threadgroup float tg_b[1024];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_a);
    threadgroup half* tg_w = reinterpret_cast<threadgroup half*>(tg_b);

    uint r0 = tg_id.x * 32u;
    uint t0 = tg_id.y * 32u;
    if (r0 >= p.rows || t0 >= p.t_count) {
        return;
    }

    bool gated = p.epilogue >= 2u;
    uint bits, group_size;
    mlx_unpack_bits_gs(p, bits, group_size);
    uint gs_shift = (group_size == 128u) ? 7u : ((group_size == 64u) ? 6u : 5u);
    ulong row_bytes = (ulong(p.cols) * ulong(bits)) >> 3ul;
    ulong num_groups = ulong(p.cols >> gs_shift);

    uint ti = tid >> 2u;
    uint qi = tid & 3u;
    uint gt = t0 + ti;
    uint gr = r0 + ti;
    bool valid_t = gt < p.t_count;
    bool valid_r = gr < p.rows;
    device const ushort* x_row = valid_t ? (x + ulong(gt) * ulong(p.cols)) : x;
    device const uchar* wg_row = valid_r ? (w_packed + ulong(gr) * row_bytes) : w_packed;
    device const ushort* sg_row = valid_r ? (scales + ulong(gr) * num_groups) : scales;
    device const ushort* bg_row = valid_r ? (biases + ulong(gr) * num_groups) : biases;
    device const uchar* wu_row = valid_r ? (w_up + ulong(gr) * row_bytes) : w_up;
    device const ushort* su_row = valid_r ? (scales_up + ulong(gr) * num_groups) : scales_up;
    device const ushort* bu_row = valid_r ? (biases_up + ulong(gr) * num_groups) : biases_up;

    uint sg_t = (simd_id >> 1u) * 16u;
    uint sg_r = (simd_id & 1u) * 16u;

    simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.cols; k0 += 64u) {
        gguf_load_x_tile64(x_row, valid_t, k0, ti, qi, tg_x);
        mlx_affine_decode_tile64(wg_row, sg_row, bg_row, valid_r, k0, bits, gs_shift, ti, qi, tg_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gguf_mma_step64(tg_x, tg_w, sg_t, sg_r, c00, c01, c10, c11);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gated) {
            mlx_affine_decode_tile64(wu_row, su_row, bu_row, valid_r, k0, bits, gs_shift, ti, qi, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gguf_mma_step64(tg_x, tg_w, sg_t, sg_r, u00, u01, u10, u11);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    gguf_mma_store_epilogue(
        c00, c01, c10, c11, u00, u01, u10, u11,
        gated, tid, sg_t, sg_r, r0, t0, p, tg_a, tg_b, out_bf16, out_f32
    );
}

// Native MLX affine few-row simdgroup_matrix MMA (T=2..15, cols % 64 == 0) with dynamic Split-K (p._pad0).
// p.use_hadamard carries bits | (group_size << 8); p._pad0 carries k_splits (1..8).
// Grid: (ceil(rows / 32), 1, max(p._pad0, 1)), Threadgroup: (128, 1, 1).
kernel void gemm_mma_few_mlx_affine(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device const uchar* w_up [[buffer(4)]],
    device const ushort* scales_up [[buffer(5)]],
    device const ushort* biases_up [[buffer(6)]],
    device ushort* out_bf16 [[buffer(7)]],
    device float* out_f32 [[buffer(8)]],
    constant MslLinearParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_a[1024];
    threadgroup float tg_b[1024];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_a);
    threadgroup half* tg_w = reinterpret_cast<threadgroup half*>(tg_b);

    uint r0 = tg_id.x * 32u;
    uint t_n = min(p.t_count, 16u);
    if (r0 >= p.rows || t_n == 0u) {
        return;
    }

    uint k_splits = max(p._pad0, 1u);
    bool two_row_tiles = t_n > 8u;
    bool gated = (k_splits == 1u) && (p.epilogue >= 2u);
    uint bits = p.use_hadamard & 0xFFu;
    uint group_size = p.use_hadamard >> 8u;
    uint gs_shift = (group_size == 128u) ? 7u : ((group_size == 64u) ? 6u : 5u);
    ulong row_bytes = (ulong(p.cols) * ulong(bits)) >> 3ul;
    ulong num_groups = ulong(p.cols >> gs_shift);

    uint n_tiles = p.cols >> 6u;
    uint tiles_per_split = (n_tiles + k_splits - 1u) / k_splits;
    uint tile_start = min(tg_id.z * tiles_per_split, n_tiles);
    uint tile_end = min((tg_id.z + 1u) * tiles_per_split, n_tiles);

    uint ti = tid >> 2u;
    uint qi = tid & 3u;
    bool valid_t = ti < t_n;
    bool valid_r = (r0 + ti) < p.rows;
    device const ushort* x_row = valid_t ? (x + ulong(ti) * ulong(p.cols)) : x;
    device const uchar* wg_row = valid_r ? (w_packed + ulong(r0 + ti) * row_bytes) : w_packed;
    device const ushort* sg_row = valid_r ? (scales + ulong(r0 + ti) * num_groups) : scales;
    device const ushort* bg_row = valid_r ? (biases + ulong(r0 + ti) * num_groups) : biases;
    device const uchar* wu_row = valid_r ? (w_up + ulong(r0 + ti) * row_bytes) : w_up;
    device const ushort* su_row = valid_r ? (scales_up + ulong(r0 + ti) * num_groups) : scales_up;
    device const ushort* bu_row = valid_r ? (biases_up + ulong(r0 + ti) * num_groups) : biases_up;

    uint sg_t = two_row_tiles ? ((simd_id >> 1u) * 8u) : 0u;
    uint sg_r = two_row_tiles ? ((simd_id & 1u) * 16u) : (simd_id * 8u);

    simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint x_lim = two_row_tiles ? 16u : 8u;
    for (uint tile = tile_start; tile < tile_end; ++tile) {
        uint k0 = tile << 6u;
        if (ti < x_lim) {
            gguf_load_x_tile64(x_row, valid_t, k0, ti, qi, tg_x);
        }
        mlx_affine_decode_tile64(wg_row, sg_row, bg_row, valid_r, k0, bits, gs_shift, ti, qi, tg_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gguf_mma_few_step64(tg_x, tg_w, two_row_tiles, sg_t, sg_r, c00, c01);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gated) {
            mlx_affine_decode_tile64(wu_row, su_row, bu_row, valid_r, k0, bits, gs_shift, ti, qi, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gguf_mma_few_step64(tg_x, tg_w, two_row_tiles, sg_t, sg_r, u00, u01);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    gguf_mma_few_store(
        c00, c01, u00, u01, two_row_tiles, gated,
        tid, sg_t, sg_r, r0, t_n, k_splits, tg_id.z,
        p, tg_a, tg_b, out_bf16, out_f32
    );
}

// Native MLX affine multi-token linear/gated fallback (any cols % group_size == 0).
// p.use_hadamard carries bits | (group_size << 8).
// Grid: (ceil(rows / 4), ceil(t_count / 16), 1), Threadgroup: (128, 1, 1).
kernel void linear_mlx_affine_bf16(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device const uchar* w_up [[buffer(4)]],
    device const ushort* scales_up [[buffer(5)]],
    device const ushort* biases_up [[buffer(6)]],
    device ushort* out_bf16 [[buffer(7)]],
    device float* out_f32 [[buffer(8)]],
    constant MslLinearParams& p [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 4u + simd_id;
    uint t0 = tg_id.y * 16u;
    if (row >= p.rows || t0 >= p.t_count) {
        return;
    }
    uint nt = min(16u, p.t_count - t0);
    bool gated = p.epilogue >= 2u;
    uint bits, group_size;
    mlx_unpack_bits_gs(p, bits, group_size);
    uint num_groups = p.cols / group_size;
    uint row_bytes_u32 = (p.cols * bits) >> 3u;
    ulong row_bytes = ulong(row_bytes_u32);
    uint mask = (1u << bits) - 1u;

    device const uchar* wg = w_packed + ulong(row) * row_bytes;
    device const ushort* sg_row = scales + ulong(row) * ulong(num_groups);
    device const ushort* bg_row = biases + ulong(row) * ulong(num_groups);
    device const uchar* wu = w_up + ulong(row) * row_bytes;
    device const ushort* su_row = scales_up + ulong(row) * ulong(num_groups);
    device const ushort* bu_row = biases_up + ulong(row) * ulong(num_groups);

    float acc_g[16];
    float acc_u[16];
    for (uint ti = 0u; ti < 16u; ++ti) {
        acc_g[ti] = 0.0f;
        acc_u[ti] = 0.0f;
    }

    if ((bits == 4u || bits == 6u || bits == 8u) && group_size >= 64u) {
        uint sub_iters = group_size >> 6u;
        uint lane_b = (lane * 3u) >> 1u;
        bool lane_odd = (lane & 1u) != 0u;
        for (uint g = 0u; g < num_groups; ++g) {
            float sc_g = bf16_to_f32(sg_row[g]);
            float bi_g = bf16_to_f32(bg_row[g]);
            float sc_u = gated ? bf16_to_f32(su_row[g]) : 0.0f;
            float bi_u = gated ? bf16_to_f32(bu_row[g]) : 0.0f;
            uint g_base = g * group_size;
            for (uint sub = 0u; sub < sub_iters; ++sub) {
                uint chunk_c = g_base + (sub << 6u);
                uint c = chunk_c + (lane << 1u);
                uint qga, qgb, qua = 0u, qub = 0u;
                if (bits == 4u) {
                    uchar pg = wg[c >> 1u];
                    qga = uint(pg & 0x0Fu);
                    qgb = uint(pg >> 4u);
                    if (gated) {
                        uchar pu = wu[c >> 1u];
                        qua = uint(pu & 0x0Fu);
                        qub = uint(pu >> 4u);
                    }
                } else if (bits == 6u) {
                    uint boff = ((chunk_c * 3u) >> 2u) + lane_b;
                    uint a0 = uint(wg[boff]);
                    uint a1 = uint(wg[boff + 1u]);
                    if (lane_odd) {
                        qga = (a0 >> 4u) | ((a1 & 0x03u) << 4u);
                        qgb = a1 >> 2u;
                    } else {
                        qga = a0 & 0x3Fu;
                        qgb = (a0 >> 6u) | ((a1 & 0x0Fu) << 2u);
                    }
                    if (gated) {
                        uint c0 = uint(wu[boff]);
                        uint c1 = uint(wu[boff + 1u]);
                        if (lane_odd) {
                            qua = (c0 >> 4u) | ((c1 & 0x03u) << 4u);
                            qub = c1 >> 2u;
                        } else {
                            qua = c0 & 0x3Fu;
                            qub = (c0 >> 6u) | ((c1 & 0x0Fu) << 2u);
                        }
                    }
                } else {
                    uchar2 pg = *(reinterpret_cast<device const uchar2*>(wg + c));
                    qga = uint(pg.x);
                    qgb = uint(pg.y);
                    if (gated) {
                        uchar2 pu = *(reinterpret_cast<device const uchar2*>(wu + c));
                        qua = uint(pu.x);
                        qub = uint(pu.y);
                    }
                }
                float wga = fma(float(qga), sc_g, bi_g);
                float wgb = fma(float(qgb), sc_g, bi_g);
                float wua = gated ? fma(float(qua), sc_u, bi_u) : 0.0f;
                float wub = gated ? fma(float(qub), sc_u, bi_u) : 0.0f;
                for (uint ti = 0u; ti < nt; ++ti) {
                    ushort2 x2 = *(reinterpret_cast<device const ushort2*>(
                        x + ulong(t0 + ti) * ulong(p.cols) + ulong(c)
                    ));
                    float x0 = bf16_to_f32(x2.x);
                    float x1 = bf16_to_f32(x2.y);
                    acc_g[ti] = fma(wga, x0, fma(wgb, x1, acc_g[ti]));
                    if (gated) {
                        acc_u[ti] = fma(wua, x0, fma(wub, x1, acc_u[ti]));
                    }
                }
            }
        }
    } else {
        uint sub_iters = group_size >> 5u;
        for (uint g = 0u; g < num_groups; ++g) {
            float sc_g = bf16_to_f32(sg_row[g]);
            float bi_g = bf16_to_f32(bg_row[g]);
            float sc_u = gated ? bf16_to_f32(su_row[g]) : 0.0f;
            float bi_u = gated ? bf16_to_f32(bu_row[g]) : 0.0f;
            uint g_base = g * group_size;
            for (uint sub = 0u; sub < sub_iters; ++sub) {
                uint c = g_base + (sub << 5u) + lane;
                float wg_val = fma(float(mlx_read_q(wg, c, bits, mask, row_bytes_u32)), sc_g, bi_g);
                float wu_val = gated
                    ? fma(float(mlx_read_q(wu, c, bits, mask, row_bytes_u32)), sc_u, bi_u)
                    : 0.0f;
                for (uint ti = 0u; ti < nt; ++ti) {
                    float xv = bf16_to_f32(x[ulong(t0 + ti) * ulong(p.cols) + ulong(c)]);
                    acc_g[ti] = fma(wg_val, xv, acc_g[ti]);
                    if (gated) {
                        acc_u[ti] = fma(wu_val, xv, acc_u[ti]);
                    }
                }
            }
        }
    }

    for (uint ti = 0u; ti < nt; ++ti) {
        float g_val = simd_sum(acc_g[ti]);
        float u_val = gated ? simd_sum(acc_u[ti]) : 0.0f;
        if (lane == 0u) {
            write_gguf_native_out(
                p.epilogue,
                ulong(t0 + ti) * ulong(p.rows) + ulong(row),
                g_val,
                u_val,
                out_bf16,
                out_f32
            );
        }
    }
}
"#,
    );
    s
}

#[cfg(test)]
mod tests {
    use super::{MslGgufGroupedMoeParams, build_msl_gguf_native_module};
    use crate::blocks::{
        BlockIq4Nl, BlockIq4Xs, BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8_0, QuantFormat,
    };
    use crate::metal_driver::{MetalContext, MtlSize, probe_metal_device};
    use crate::msl::{MslLinearParams, MslMoeFfnParams};

    #[test]
    fn gguf_native_moe_vec_and_few_kernels_compile_and_match_cpu() {
        let src = build_msl_gguf_native_module();
        assert!(src.contains("kernel void gemv_q8_0_multi("));
        for fmt in ["q4k", "q5k", "q6k", "q8_0", "iq4xs", "iq4nl"] {
            assert!(src.contains(&format!("kernel void moe_up_act_{fmt}(")));
            assert!(src.contains(&format!("kernel void moe_down_combine_{fmt}(")));
            assert!(src.contains(&format!("kernel void moe_up_act_{fmt}_grouped(")));
            assert!(src.contains(&format!("kernel void moe_down_combine_{fmt}_grouped(")));
            assert!(src.contains(&format!("kernel void gemv_{fmt}_vec(")));
            assert!(src.contains(&format!("kernel void gemm_mma_few_{fmt}(")));
        }

        if probe_metal_device(0).is_none() {
            return;
        }
        let ctx = MetalContext::open(0).expect("open metal");
        let lib = ctx.compile_library(&src).expect("compile gguf_native msl");

        let inter_dim = 64usize;
        let h_dim = 256usize;
        let num_experts = 2usize;
        let top_k = 1usize;
        let x_bf16: Vec<u16> = (0..h_dim)
            .map(|i| half::bf16::from_f32((((i * 19 + 3) % 17) as f32 - 8.0) * 0.08).to_bits())
            .collect();
        let x_f32: Vec<f32> = x_bf16
            .iter()
            .map(|&b| half::bf16::from_bits(b).to_f32())
            .collect();

        let make_block_bytes = |n_bytes: usize, salt: usize| -> Vec<u8> {
            let mut out = vec![0u8; n_bytes];
            for (idx, byte) in out.iter_mut().enumerate() {
                *byte = ((idx * 31 + salt * 13 + 7) & 0xFF) as u8;
            }
            out
        };

        // Validate Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ4_NL for gemv_*_vec + moe_up_act_* + moe_down_combine_*.
        #[derive(Clone, Copy)]
        enum Kind {
            Q4K,
            Q5K,
            Q6K,
            Q8_0,
            Iq4Xs,
            Iq4Nl,
        }
        let dequant_slice = |k: Kind, sl: &[u8], deq: &mut [f32]| {
            match k {
                Kind::Q4K => bytemuck::from_bytes::<BlockQ4K>(sl).dequantize_block(deq),
                Kind::Q5K => bytemuck::from_bytes::<BlockQ5K>(sl).dequantize_block(deq),
                Kind::Q6K => bytemuck::from_bytes::<BlockQ6K>(sl).dequantize_block(deq),
                Kind::Q8_0 => bytemuck::from_bytes::<BlockQ8_0>(sl).dequantize_block(deq),
                Kind::Iq4Xs => bytemuck::from_bytes::<BlockIq4Xs>(sl).dequantize_block(deq),
                Kind::Iq4Nl => bytemuck::from_bytes::<BlockIq4Nl>(sl).dequantize_block(deq),
            }
            .expect("dequantize_block");
        };
        for (name, kind, blk_elems, blk_bytes) in [
            ("q4k", Kind::Q4K, 256usize, std::mem::size_of::<BlockQ4K>()),
            ("q5k", Kind::Q5K, 256usize, std::mem::size_of::<BlockQ5K>()),
            ("q6k", Kind::Q6K, 256usize, std::mem::size_of::<BlockQ6K>()),
            ("q8_0", Kind::Q8_0, 32usize, std::mem::size_of::<BlockQ8_0>()),
            ("iq4xs", Kind::Iq4Xs, 256usize, std::mem::size_of::<BlockIq4Xs>()),
            ("iq4nl", Kind::Iq4Nl, 32usize, std::mem::size_of::<BlockIq4Nl>()),
        ] {
            let n_blk_h = h_dim / blk_elems;
            let row_stride_h = n_blk_h * blk_bytes;
            let rows_vec = 19usize;
            let mut w_vec_bytes = Vec::with_capacity(rows_vec * row_stride_h);
            for r in 0..rows_vec {
                for b in 0..n_blk_h {
                    let mut raw = make_block_bytes(blk_bytes, r * 17 + b + 1);
                    let d_bits = half::f16::from_f32(0.05).to_bits().to_le_bytes();
                    match kind {
                        Kind::Q4K | Kind::Q5K => {
                            raw[0..2].copy_from_slice(&d_bits);
                            raw[2..4].copy_from_slice(&d_bits);
                        }
                        Kind::Q6K => raw[208..210].copy_from_slice(&d_bits),
                        Kind::Q8_0 | Kind::Iq4Xs | Kind::Iq4Nl => {
                            raw[0..2].copy_from_slice(&d_bits);
                        }
                    }
                    w_vec_bytes.extend_from_slice(&raw);
                }
            }

            let mut ref_vec = vec![0.0f32; rows_vec];
            for (r, ref_slot) in ref_vec.iter_mut().enumerate().take(rows_vec) {
                let mut acc = 0.0f32;
                let mut deq = vec![0.0f32; blk_elems];
                for b in 0..n_blk_h {
                    let off = r * row_stride_h + b * blk_bytes;
                    let sl = &w_vec_bytes[off..off + blk_bytes];
                    dequant_slice(kind, sl, &mut deq);
                    for j in 0..blk_elems {
                        acc += deq[j] * x_f32[b * blk_elems + j];
                    }
                }
                *ref_slot = acc;
            }

            let x_dev = ctx.upload_pod(&x_bf16).unwrap();
            let w_dev = ctx.upload_bytes(&w_vec_bytes).unwrap();
            let out_bf16 = ctx.alloc_zeroed(rows_vec * 2).unwrap();
            let out_f32 = ctx.alloc_zeroed(rows_vec * 4).unwrap();
            let lp = MslLinearParams {
                t_count: 1,
                rows: rows_vec as u32,
                cols: h_dim as u32,
                epilogue: 0,
                use_hadamard: 0,
                _pad0: 0,
            };
            let pso_vec = lib.pipeline(&format!("gemv_{name}_vec")).unwrap();
            let rpt_lin = match kind {
                Kind::Q4K | Kind::Q5K | Kind::Q6K | Kind::Q8_0 => 16usize,
                Kind::Iq4Xs | Kind::Iq4Nl => 8usize,
            };
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                enc.set_pipeline(&pso_vec);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &w_dev, 0);
                enc.set_buffer(2, &out_bf16, 0);
                enc.set_buffer(3, &out_f32, 0);
                enc.set_bytes(4, &lp);
                enc.set_buffer(5, &w_dev, 0);
                enc.dispatch_threadgroups(MtlSize::grid_1d(rows_vec.div_ceil(rpt_lin)), MtlSize::grid_1d(128));
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
            let mut got_u16 = vec![0u16; rows_vec];
            out_bf16.read_pod(0, &mut got_u16).unwrap();
            for r in 0..rows_vec {
                let got = half::bf16::from_bits(got_u16[r]).to_f32();
                let exp_bf16 = half::bf16::from_f32(ref_vec[r]).to_f32();
                let tol = exp_bf16.abs() * 0.01 + 0.02;
                let err = (got - exp_bf16).abs();
                assert!(err <= tol, "gemv_{name}_vec row {r}: got={got} exp_bf16={exp_bf16} ref={}", ref_vec[r]);
            }

            // Also verify separate-buffer gated (use_hadamard = 1) parity for gemv_*_vec.
            let mut w_up_bytes = Vec::with_capacity(rows_vec * row_stride_h);
            for r in 0..rows_vec {
                for b in 0..n_blk_h {
                    let mut raw = make_block_bytes(blk_bytes, r * 29 + b + 3);
                    let d_bits = half::f16::from_f32(0.04).to_bits().to_le_bytes();
                    match kind {
                        Kind::Q4K | Kind::Q5K => {
                            raw[0..2].copy_from_slice(&d_bits);
                            raw[2..4].copy_from_slice(&d_bits);
                        }
                        Kind::Q6K => raw[208..210].copy_from_slice(&d_bits),
                        Kind::Q8_0 | Kind::Iq4Xs | Kind::Iq4Nl => {
                            raw[0..2].copy_from_slice(&d_bits);
                        }
                    }
                    w_up_bytes.extend_from_slice(&raw);
                }
            }
            let w_up_dev = ctx.upload_bytes(&w_up_bytes).unwrap();
            let out_gate_bf16 = ctx.alloc_zeroed(rows_vec * 2).unwrap();
            let lp_gate = MslLinearParams {
                t_count: 1,
                rows: rows_vec as u32,
                cols: h_dim as u32,
                epilogue: 2,
                use_hadamard: 1,
                _pad0: 0,
            };
            let rpt_gate = match kind {
                Kind::Q4K | Kind::Q5K | Kind::Q6K | Kind::Q8_0 => 8usize,
                Kind::Iq4Xs | Kind::Iq4Nl => 4usize,
            };
            let mut cmd_g = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd_g.compute_encoder().unwrap();
                enc.set_pipeline(&pso_vec);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &w_dev, 0);
                enc.set_buffer(2, &out_gate_bf16, 0);
                enc.set_buffer(3, &out_f32, 0);
                enc.set_bytes(4, &lp_gate);
                enc.set_buffer(5, &w_up_dev, 0);
                enc.dispatch_threadgroups(MtlSize::grid_1d(rows_vec.div_ceil(rpt_gate)), MtlSize::grid_1d(128));
                enc.end();
            }
            cmd_g.commit_and_wait().unwrap();
            let mut got_gate_u16 = vec![0u16; rows_vec];
            out_gate_bf16.read_pod(0, &mut got_gate_u16).unwrap();
            for r in 0..rows_vec {
                let mut acc_u = 0.0f32;
                let mut deq = vec![0.0f32; blk_elems];
                for b in 0..n_blk_h {
                    let off = r * row_stride_h + b * blk_bytes;
                    dequant_slice(kind, &w_up_bytes[off..off + blk_bytes], &mut deq);
                    for j in 0..blk_elems {
                        acc_u += deq[j] * x_f32[b * blk_elems + j];
                    }
                }
                let g_ref = ref_vec[r];
                let ref_silu = (g_ref / (1.0 + (-g_ref).exp())) * acc_u;
                let exp_bf16 = half::bf16::from_f32(ref_silu).to_f32();
                let got = half::bf16::from_bits(got_gate_u16[r]).to_f32();
                let tol = exp_bf16.abs() * 0.015 + 0.05;
                assert!((got - exp_bf16).abs() <= tol, "gemv_{name}_vec split-gated row {r}: got={got} exp={exp_bf16}");
            }

            // MoE up+act parity (`inter_dim = 16`, `h_dim = 256`, `top_k = 1`, `num_experts = 2`, `eid = 1`).
            let moe_inter = if blk_elems == 32 { 64usize } else { 16usize };
            let mut gu_bytes = Vec::with_capacity(num_experts * 2 * moe_inter * row_stride_h);
            for idx in 0..(num_experts * 2 * moe_inter * n_blk_h) {
                let mut raw = make_block_bytes(blk_bytes, idx + 51);
                let d_bits = half::f16::from_f32(0.04).to_bits().to_le_bytes();
                match kind {
                    Kind::Q4K | Kind::Q5K => {
                        raw[0..2].copy_from_slice(&d_bits);
                        raw[2..4].copy_from_slice(&d_bits);
                    }
                    Kind::Q6K => raw[208..210].copy_from_slice(&d_bits),
                    Kind::Q8_0 | Kind::Iq4Xs | Kind::Iq4Nl => raw[0..2].copy_from_slice(&d_bits),
                }
                gu_bytes.extend_from_slice(&raw);
            }
            let topk_ids = [1u32];
            let topk_w = [0.75f32];
            let ids_dev = ctx.upload_pod(&topk_ids).unwrap();
            let wt_dev = ctx.upload_pod(&topk_w).unwrap();
            let gu_dev = ctx.upload_bytes(&gu_bytes).unwrap();
            let moe_h_dev = ctx.alloc_zeroed(moe_inter * 2).unwrap();
            let mp = MslMoeFfnParams {
                t_count: 1,
                top_k: top_k as u32,
                h_dim: h_dim as u32,
                inter_dim: moe_inter as u32,
                act_kind: 0,
                _pad0: 0,
            };
            let up_pso = lib.pipeline(&format!("moe_up_act_{name}")).unwrap();
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                enc.set_pipeline(&up_pso);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &ids_dev, 0);
                enc.set_buffer(2, &gu_dev, 0);
                enc.set_buffer(3, &moe_h_dev, 0);
                enc.set_bytes(4, &mp);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(moe_inter.div_ceil(8), 1),
                    MtlSize::grid_1d(256),
                );
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
            let mut got_h = vec![0u16; moe_inter];
            moe_h_dev.read_pod(0, &mut got_h).unwrap();
            let mut deq = vec![0.0f32; blk_elems];
            let exp1_off = 2 * moe_inter * row_stride_h;
            for (r, &got_bits) in got_h.iter().enumerate().take(moe_inter) {
                let mut cg = 0.0f32;
                let mut cu = 0.0f32;
                for b in 0..n_blk_h {
                    let g_off = exp1_off + r * row_stride_h + b * blk_bytes;
                    let u_off = exp1_off + (moe_inter + r) * row_stride_h + b * blk_bytes;
                    for (acc, sl) in [(&mut cg, &gu_bytes[g_off..g_off + blk_bytes]), (&mut cu, &gu_bytes[u_off..u_off + blk_bytes])] {
                        dequant_slice(kind, sl, &mut deq);
                        for j in 0..blk_elems {
                            *acc += deq[j] * x_f32[b * blk_elems + j];
                        }
                    }
                }
                let ref_val = (cg / (1.0 + (-cg).exp())) * cu;
                let exp_bf16 = half::bf16::from_f32(ref_val).to_f32();
                let got_val = half::bf16::from_bits(got_bits).to_f32();
                let tol = exp_bf16.abs() * 0.01 + 0.05;
                assert!((got_val - exp_bf16).abs() <= tol, "moe_up_act_{name} row {r}: got={got_val} exp_bf16={exp_bf16} ref={ref_val}");
            }

            // MoE down_combine parity (`inter_dim` = `h_dim` for 256-superblock formats, or 64 for Q8_0/IQ4_NL).
            let dn_inter = if blk_elems == 32 { inter_dim } else { h_dim };
            let n_blk_dn = dn_inter / blk_elems;
            let row_stride_dn = n_blk_dn * blk_bytes;
            let out_h_dim = 19usize;
            let mut dn_bytes = Vec::with_capacity(num_experts * out_h_dim * row_stride_dn);
            for idx in 0..(num_experts * out_h_dim * n_blk_dn) {
                let mut raw = make_block_bytes(blk_bytes, idx + 97);
                let d_bits = half::f16::from_f32(0.04).to_bits().to_le_bytes();
                match kind {
                    Kind::Q4K | Kind::Q5K => {
                        raw[0..2].copy_from_slice(&d_bits);
                        raw[2..4].copy_from_slice(&d_bits);
                    }
                    Kind::Q6K => raw[208..210].copy_from_slice(&d_bits),
                    Kind::Q8_0 | Kind::Iq4Xs | Kind::Iq4Nl => raw[0..2].copy_from_slice(&d_bits),
                }
                dn_bytes.extend_from_slice(&raw);
            }
            let dn_dev = ctx.upload_bytes(&dn_bytes).unwrap();
            let y_acc_dev = ctx.alloc_zeroed(out_h_dim * 4).unwrap();
            let mp_dn = MslMoeFfnParams {
                t_count: 1,
                top_k: top_k as u32,
                h_dim: out_h_dim as u32,
                inter_dim: dn_inter as u32,
                act_kind: 0,
                _pad0: 0,
            };
            let dn_pso = lib.pipeline(&format!("moe_down_combine_{name}")).unwrap();
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                enc.set_pipeline(&dn_pso);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &ids_dev, 0);
                enc.set_buffer(2, &wt_dev, 0);
                enc.set_buffer(3, &dn_dev, 0);
                enc.set_buffer(4, &y_acc_dev, 0);
                enc.set_bytes(5, &mp_dn);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(out_h_dim.div_ceil(16), 1),
                    MtlSize::grid_1d(256),
                );
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
            let mut got_y = vec![0.0f32; out_h_dim];
            y_acc_dev.read_pod(0, &mut got_y).unwrap();
            let dn_exp1_off = out_h_dim * row_stride_dn;
            for (r, &got_val) in got_y.iter().enumerate().take(out_h_dim) {
                let mut acc = 0.0f32;
                for b in 0..n_blk_dn {
                    let off = dn_exp1_off + r * row_stride_dn + b * blk_bytes;
                    let sl = &dn_bytes[off..off + blk_bytes];
                    dequant_slice(kind, sl, &mut deq);
                    for j in 0..blk_elems {
                        acc += deq[j] * x_f32[b * blk_elems + j];
                    }
                }
                let ref_val = acc * 0.75f32;
                let tol = ref_val.abs() * 0.005 + 0.15;
                assert!((got_val - ref_val).abs() <= tol, "moe_down_combine_{name} row {r}: got={got_val} ref={ref_val}");
            }
        }

        // Validate gemv_q8_0_multi FP32 parity against gemv_q8_0_vec across T=1, 2, 4, 8, 16.
        let q8_rows = 48usize;
        let q8_cols = 256usize;
        let q8_n_blk = q8_cols / 32;
        let q8_row_stride = q8_n_blk * std::mem::size_of::<BlockQ8_0>();
        let mut q8_bytes = Vec::with_capacity(2 * q8_rows * q8_row_stride);
        for idx in 0..(2 * q8_rows * q8_n_blk) {
            let mut raw = make_block_bytes(std::mem::size_of::<BlockQ8_0>(), idx + 31);
            let d_bits = half::f16::from_f32(0.03 + (idx % 5) as f32 * 0.01).to_bits().to_le_bytes();
            raw[0..2].copy_from_slice(&d_bits);
            q8_bytes.extend_from_slice(&raw);
        }
        let x_multi_bf16: Vec<u16> = (0..(16 * q8_cols))
            .map(|i| half::bf16::from_f32((((i * 23 + 5) % 19) as f32 - 9.0) * 0.07).to_bits())
            .collect();
        let xm_dev = ctx.upload_pod(&x_multi_bf16).unwrap();
        let wq8_dev = ctx.upload_bytes(&q8_bytes).unwrap();
        let q8_ref_f32 = ctx.alloc_zeroed(16 * q8_rows * 4).unwrap();
        let q8_mul_f32 = ctx.alloc_zeroed(16 * q8_rows * 4).unwrap();
        let q8_dummy_bf16 = ctx.alloc_zeroed(16 * q8_rows * 2).unwrap();
        let pso_q8_vec = lib.pipeline("gemv_q8_0_vec").unwrap();
        let pso_q8_mul = lib.pipeline("gemv_q8_0_multi").unwrap();
        for t_cnt in [1usize, 2, 4, 8, 16] {
            let p_mul = MslLinearParams {
                t_count: t_cnt as u32,
                rows: q8_rows as u32,
                cols: q8_cols as u32,
                epilogue: 1,
                use_hadamard: 0,
                _pad0: 1,
            };
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                for t in 0..t_cnt {
                    let p_v = MslLinearParams { t_count: 1, ..p_mul };
                    enc.set_pipeline(&pso_q8_vec);
                    enc.set_buffer(0, &xm_dev, t * q8_cols * 2);
                    enc.set_buffer(1, &wq8_dev, 0);
                    enc.set_buffer(2, &q8_dummy_bf16, 0);
                    enc.set_buffer(3, &q8_ref_f32, t * q8_rows * 4);
                    enc.set_bytes(4, &p_v);
                    enc.set_buffer(5, &wq8_dev, 0);
                    enc.dispatch_threadgroups(MtlSize::grid_1d(q8_rows.div_ceil(16)), MtlSize::grid_1d(128));
                }
                enc.set_pipeline(&pso_q8_mul);
                enc.set_buffer(0, &xm_dev, 0);
                enc.set_buffer(1, &wq8_dev, 0);
                enc.set_buffer(2, &q8_dummy_bf16, 0);
                enc.set_buffer(3, &q8_mul_f32, 0);
                enc.set_bytes(4, &p_mul);
                enc.set_buffer(5, &wq8_dev, 0);
                enc.dispatch_threadgroups(
                    MtlSize::grid_3d(q8_rows.div_ceil(32), t_cnt.div_ceil(16), 1),
                    MtlSize::grid_1d(128),
                );
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
            let mut ref_out = vec![0.0f32; t_cnt * q8_rows];
            let mut mul_out = vec![0.0f32; t_cnt * q8_rows];
            q8_ref_f32.read_pod(0, &mut ref_out).unwrap();
            q8_mul_f32.read_pod(0, &mut mul_out).unwrap();
            for i in 0..ref_out.len() {
                let d = (ref_out[i] - mul_out[i]).abs();
                assert!(d < 1e-4, "gemv_q8_0_multi T={t_cnt} idx={i}: ref={} mul={} d={d}", ref_out[i], mul_out[i]);
            }
        }
        // Validate gemv_q8_0_multi Split-K (ks=2 at T=4) and gated (epilogue=2 at T=10).
        let p_sk2 = MslLinearParams {
            t_count: 4,
            rows: q8_rows as u32,
            cols: q8_cols as u32,
            epilogue: 1,
            use_hadamard: 0,
            _pad0: 2,
        };
        let p_gated = MslLinearParams {
            t_count: 10,
            rows: q8_rows as u32,
            cols: q8_cols as u32,
            epilogue: 2,
            use_hadamard: 0,
            _pad0: 1,
        };
        let q8_sk2_f32 = ctx.alloc_zeroed(2 * 4 * q8_rows * 4).unwrap();
        let q8_gate_ref_bf16 = ctx.alloc_zeroed(10 * q8_rows * 2).unwrap();
        let mut cmd_extra = ctx.command_buffer().unwrap();
        {
            let mut enc = cmd_extra.compute_encoder().unwrap();
            enc.set_pipeline(&pso_q8_mul);
            enc.set_buffer(0, &xm_dev, 0);
            enc.set_buffer(1, &wq8_dev, 0);
            enc.set_buffer(2, &q8_dummy_bf16, 0);
            enc.set_buffer(3, &q8_sk2_f32, 0);
            enc.set_bytes(4, &p_sk2);
            enc.set_buffer(5, &wq8_dev, 0);
            enc.dispatch_threadgroups(MtlSize::grid_3d(q8_rows.div_ceil(32), 1, 2), MtlSize::grid_1d(128));

            for t in 0..10 {
                let p_v = MslLinearParams { t_count: 1, ..p_gated };
                enc.set_pipeline(&pso_q8_vec);
                enc.set_buffer(0, &xm_dev, t * q8_cols * 2);
                enc.set_buffer(1, &wq8_dev, 0);
                enc.set_buffer(2, &q8_gate_ref_bf16, t * q8_rows * 2);
                enc.set_buffer(3, &q8_ref_f32, 0);
                enc.set_bytes(4, &p_v);
                enc.set_buffer(5, &wq8_dev, 0);
                enc.dispatch_threadgroups(MtlSize::grid_1d(q8_rows.div_ceil(8)), MtlSize::grid_1d(128));
            }
            enc.set_pipeline(&pso_q8_mul);
            enc.set_buffer(0, &xm_dev, 0);
            enc.set_buffer(1, &wq8_dev, 0);
            enc.set_buffer(2, &q8_dummy_bf16, 0);
            enc.set_buffer(3, &q8_mul_f32, 0);
            enc.set_bytes(4, &p_gated);
            enc.set_buffer(5, &wq8_dev, 0);
            enc.dispatch_threadgroups(MtlSize::grid_3d(q8_rows.div_ceil(32), 1, 1), MtlSize::grid_1d(128));
            enc.end();
        }
        cmd_extra.commit_and_wait().unwrap();
        let mut sk2_parts = vec![0.0f32; 2 * 4 * q8_rows];
        let mut sk1_ref = vec![0.0f32; 4 * q8_rows];
        q8_sk2_f32.read_pod(0, &mut sk2_parts).unwrap();
        let p_t4_sk1 = MslLinearParams { _pad0: 1, ..p_sk2 };
        let mut cmd_t4 = ctx.command_buffer().unwrap();
        {
            let mut enc = cmd_t4.compute_encoder().unwrap();
            enc.set_pipeline(&pso_q8_mul);
            enc.set_buffer(0, &xm_dev, 0);
            enc.set_buffer(1, &wq8_dev, 0);
            enc.set_buffer(2, &q8_dummy_bf16, 0);
            enc.set_buffer(3, &q8_ref_f32, 0);
            enc.set_bytes(4, &p_t4_sk1);
            enc.set_buffer(5, &wq8_dev, 0);
            enc.dispatch_threadgroups(MtlSize::grid_3d(q8_rows.div_ceil(32), 1, 1), MtlSize::grid_1d(128));
            enc.end();
        }
        cmd_t4.commit_and_wait().unwrap();
        q8_ref_f32.read_pod(0, &mut sk1_ref).unwrap();
        for i in 0..(4 * q8_rows) {
            let sum = sk2_parts[i] + sk2_parts[4 * q8_rows + i];
            assert!((sum - sk1_ref[i]).abs() < 1e-4, "gemv_q8_0_multi ks=2 idx={i}");
        }
        let mut g_ref_bf16 = vec![0u16; 10 * q8_rows];
        let mut g_mul_bf16 = vec![0u16; 10 * q8_rows];
        q8_gate_ref_bf16.read_pod(0, &mut g_ref_bf16).unwrap();
        q8_dummy_bf16.read_pod(0, &mut g_mul_bf16).unwrap();
        assert_eq!(g_ref_bf16, g_mul_bf16, "gemv_q8_0_multi gated T=10 mismatch vs gemv_q8_0_vec");

        // Validate grouped multi-token MoE kernels against single-slot moe_up_act/moe_down_combine
        // across all 6 formats with T=10 (so expert 1 has 10 > 8 pairs, exercising chunking).
        let g_t = 10usize;
        let g_topk = 2usize;
        let g_experts = 3usize;
        let g_pairs = g_t * g_topk;
        let xg_bf16: Vec<u16> = (0..(g_t * h_dim))
            .map(|i| half::bf16::from_f32((((i * 13 + 7) % 17) as f32 - 8.0) * 0.06).to_bits())
            .collect();
        let xg_dev = ctx.upload_pod(&xg_bf16).unwrap();
        let mut flat_ids = Vec::with_capacity(g_pairs);
        let mut flat_weights = Vec::with_capacity(g_pairs);
        for t in 0..g_t {
            flat_ids.push(1u32);
            flat_ids.push(if t % 2 == 0 { 2u32 } else { 0u32 });
            flat_weights.push(0.6f32);
            flat_weights.push(0.4f32);
        }
        // Build grouped CSR index: active experts = [0, 1, 2].
        let mut active_experts = Vec::new();
        let mut pair_offsets = vec![0u32];
        let mut pair_slots = Vec::new();
        for eid in 0..(g_experts as u32) {
            let mut slots_for_e = Vec::new();
            for (slot, &id) in flat_ids.iter().enumerate() {
                if id == eid {
                    slots_for_e.push(slot as u32);
                }
            }
            if !slots_for_e.is_empty() {
                active_experts.push(eid);
                pair_slots.extend_from_slice(&slots_for_e);
                pair_offsets.push(pair_slots.len() as u32);
            }
        }
        let ids_flat_dev = ctx.upload_pod(&flat_ids).unwrap();
        let wt_flat_dev = ctx.upload_pod(&flat_weights).unwrap();
        let g_eids_dev = ctx.upload_pod(&active_experts).unwrap();
        let g_offs_dev = ctx.upload_pod(&pair_offsets).unwrap();
        let g_slots_dev = ctx.upload_pod(&pair_slots).unwrap();

        for (name, kind, blk_elems, blk_bytes) in [
            ("q4k", Kind::Q4K, 256usize, std::mem::size_of::<BlockQ4K>()),
            ("q5k", Kind::Q5K, 256usize, std::mem::size_of::<BlockQ5K>()),
            ("q6k", Kind::Q6K, 256usize, std::mem::size_of::<BlockQ6K>()),
            ("q8_0", Kind::Q8_0, 32usize, std::mem::size_of::<BlockQ8_0>()),
            ("iq4xs", Kind::Iq4Xs, 256usize, std::mem::size_of::<BlockIq4Xs>()),
            ("iq4nl", Kind::Iq4Nl, 32usize, std::mem::size_of::<BlockIq4Nl>()),
        ] {
            let g_inter = if blk_elems == 32 { 192usize } else { 256usize };
            let n_blk_h = h_dim / blk_elems;
            let row_stride_h = n_blk_h * blk_bytes;
            let n_blk_i = g_inter / blk_elems;
            let row_stride_i = n_blk_i * blk_bytes;

            let mut gu_bytes = Vec::with_capacity(g_experts * 2 * g_inter * row_stride_h);
            for idx in 0..(g_experts * 2 * g_inter * n_blk_h) {
                let mut raw = make_block_bytes(blk_bytes, idx + 101);
                let d_bits = half::f16::from_f32(0.03).to_bits().to_le_bytes();
                match kind {
                    Kind::Q4K | Kind::Q5K => {
                        raw[0..2].copy_from_slice(&d_bits);
                        raw[2..4].copy_from_slice(&d_bits);
                    }
                    Kind::Q6K => raw[208..210].copy_from_slice(&d_bits),
                    Kind::Q8_0 | Kind::Iq4Xs | Kind::Iq4Nl => raw[0..2].copy_from_slice(&d_bits),
                }
                gu_bytes.extend_from_slice(&raw);
            }
            let out_h_dim = 18usize;
            let mut dn_bytes = Vec::with_capacity(g_experts * out_h_dim * row_stride_i);
            for idx in 0..(g_experts * out_h_dim * n_blk_i) {
                let mut raw = make_block_bytes(blk_bytes, idx + 211);
                let d_bits = half::f16::from_f32(0.03).to_bits().to_le_bytes();
                match kind {
                    Kind::Q4K | Kind::Q5K => {
                        raw[0..2].copy_from_slice(&d_bits);
                        raw[2..4].copy_from_slice(&d_bits);
                    }
                    Kind::Q6K => raw[208..210].copy_from_slice(&d_bits),
                    Kind::Q8_0 | Kind::Iq4Xs | Kind::Iq4Nl => raw[0..2].copy_from_slice(&d_bits),
                }
                dn_bytes.extend_from_slice(&raw);
            }

            let gu_dev = ctx.upload_bytes(&gu_bytes).unwrap();
            let dn_dev = ctx.upload_bytes(&dn_bytes).unwrap();
            let ref_h_dev = ctx.alloc_zeroed(g_pairs * g_inter * 2).unwrap();
            let grp_h_dev = ctx.alloc_zeroed(g_pairs * g_inter * 2).unwrap();
            let ref_y_dev = ctx.alloc_zeroed(g_pairs * out_h_dim * 4).unwrap();
            let grp_y_dev = ctx.alloc_zeroed(g_pairs * out_h_dim * 4).unwrap();

            let mp_up = MslMoeFfnParams {
                t_count: g_t as u32,
                top_k: g_topk as u32,
                h_dim: h_dim as u32,
                inter_dim: g_inter as u32,
                act_kind: 0,
                _pad0: 0,
            };
            let mp_dn = MslMoeFfnParams { h_dim: out_h_dim as u32, ..mp_up };
            let gp_up = MslGgufGroupedMoeParams {
                num_active_experts: active_experts.len() as u32,
                t_count: g_t as u32,
                top_k: g_topk as u32,
                h_dim: h_dim as u32,
                inter_dim: g_inter as u32,
                act_kind: 0,
            };
            let gp_dn = MslGgufGroupedMoeParams { h_dim: out_h_dim as u32, ..gp_up };

            let p_up_ref = lib.pipeline(&format!("moe_up_act_{name}")).unwrap();
            let p_up_grp = lib.pipeline(&format!("moe_up_act_{name}_grouped")).unwrap();
            let p_dn_ref = lib.pipeline(&format!("moe_down_combine_{name}")).unwrap();
            let p_dn_grp = lib.pipeline(&format!("moe_down_combine_{name}_grouped")).unwrap();

            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                enc.set_pipeline(&p_up_ref);
                enc.set_buffer(0, &xg_dev, 0);
                enc.set_buffer(1, &ids_flat_dev, 0);
                enc.set_buffer(2, &gu_dev, 0);
                enc.set_buffer(3, &ref_h_dev, 0);
                enc.set_bytes(4, &mp_up);
                enc.dispatch_threadgroups(MtlSize::grid_2d(g_inter.div_ceil(8), g_pairs), MtlSize::grid_1d(256));

                enc.set_pipeline(&p_up_grp);
                enc.set_buffer(0, &xg_dev, 0);
                enc.set_buffer(1, &g_eids_dev, 0);
                enc.set_buffer(2, &g_offs_dev, 0);
                enc.set_buffer(3, &g_slots_dev, 0);
                enc.set_buffer(4, &gu_dev, 0);
                enc.set_buffer(5, &grp_h_dev, 0);
                enc.set_bytes(6, &gp_up);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(g_inter.div_ceil(8), active_experts.len()),
                    MtlSize::grid_1d(256),
                );
                enc.memory_barrier_buffers();

                enc.set_pipeline(&p_dn_ref);
                enc.set_buffer(0, &ref_h_dev, 0);
                enc.set_buffer(1, &ids_flat_dev, 0);
                enc.set_buffer(2, &wt_flat_dev, 0);
                enc.set_buffer(3, &dn_dev, 0);
                enc.set_buffer(4, &ref_y_dev, 0);
                enc.set_bytes(5, &mp_dn);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(out_h_dim.div_ceil(16), g_pairs),
                    MtlSize::grid_1d(256),
                );

                enc.set_pipeline(&p_dn_grp);
                enc.set_buffer(0, &grp_h_dev, 0);
                enc.set_buffer(1, &g_eids_dev, 0);
                enc.set_buffer(2, &g_offs_dev, 0);
                enc.set_buffer(3, &g_slots_dev, 0);
                enc.set_buffer(4, &wt_flat_dev, 0);
                enc.set_buffer(5, &dn_dev, 0);
                enc.set_buffer(6, &grp_y_dev, 0);
                enc.set_bytes(7, &gp_dn);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(out_h_dim.div_ceil(16), active_experts.len()),
                    MtlSize::grid_1d(256),
                );
                enc.end();
            }
            cmd.commit_and_wait().unwrap();

            let mut r_h = vec![0u16; g_pairs * g_inter];
            let mut g_h = vec![0u16; g_pairs * g_inter];
            let mut r_y = vec![0.0f32; g_pairs * out_h_dim];
            let mut g_y = vec![0.0f32; g_pairs * out_h_dim];
            ref_h_dev.read_pod(0, &mut r_h).unwrap();
            grp_h_dev.read_pod(0, &mut g_h).unwrap();
            ref_y_dev.read_pod(0, &mut r_y).unwrap();
            grp_y_dev.read_pod(0, &mut g_y).unwrap();

            for i in 0..r_h.len() {
                let rf = half::bf16::from_bits(r_h[i]).to_f32();
                let gf = half::bf16::from_bits(g_h[i]).to_f32();
                let tol = rf.abs() * 0.01 + 1e-2;
                assert!((rf - gf).abs() <= tol, "moe_up_act_{name}_grouped idx={i}: ref={rf} grp={gf}");
            }
            for i in 0..r_y.len() {
                let tol = r_y[i].abs() * 1e-3 + 1e-3;
                assert!((r_y[i] - g_y[i]).abs() <= tol, "moe_down_combine_{name}_grouped idx={i}: ref={} grp={}", r_y[i], g_y[i]);
            }
        }
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn metal_mlx_affine_gemv_and_linear_oracle_parity() {
        use crate::metal_driver::{MetalContext, MtlSize};
        use crate::msl::MslLinearParams;

        let Ok(ctx) = MetalContext::open(0) else {
            return;
        };
        let lib = ctx.compile_library(&build_msl_gguf_native_module()).unwrap();
        let p_vec = lib.pipeline("gemv_mlx_affine_vec").unwrap();
        let p_lin = lib.pipeline("linear_mlx_affine_bf16").unwrap();
        let p_mma = lib.pipeline("gemm_mma_mlx_affine").unwrap();
        let p_few = lib.pipeline("gemm_mma_few_mlx_affine").unwrap();

        fn pack_row(vals: &[u32], bits: usize) -> Vec<u8> {
            let mut bytes = vec![0u8; (vals.len() * bits) / 8];
            for (c, &q) in vals.iter().enumerate() {
                let bp = c * bits;
                let bi = bp >> 3;
                let bo = bp & 7;
                let sh = (q as u16) << bo;
                bytes[bi] |= (sh & 0xFF) as u8;
                if bi + 1 < bytes.len() {
                    bytes[bi + 1] |= (sh >> 8) as u8;
                }
            }
            bytes
        }

        for &(bits, gs) in &[(2usize, 64usize), (3, 64), (4, 64), (6, 64), (8, 32), (4, 128)] {
            let rows = 19usize;
            let cols = gs.max(64) * 4;
            let num_groups = cols / gs;
            let t_few = 6usize;
            let t_mma = 20usize;
            let mask = (1u32 << bits) - 1;
            let packed_meta = (bits as u32) | ((gs as u32) << 8);

            let mut wg_bytes = Vec::new();
            let mut sg_u16 = Vec::new();
            let mut bg_u16 = Vec::new();
            let mut wu_bytes = Vec::new();
            let mut su_u16 = Vec::new();
            let mut bu_u16 = Vec::new();
            let mut wg_ref = vec![0.0f32; rows * cols];
            let mut wu_ref = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let mut qg = Vec::with_capacity(cols);
                let mut qu = Vec::with_capacity(cols);
                for g in 0..num_groups {
                    let norm = (mask as f32).max(1.0);
                    let scg = half::bf16::from_f32((0.35 / norm) * ((r % 5 + g + 1) as f32));
                    let big = half::bf16::from_f32(-0.10 + 0.03 * (g as f32));
                    let scu = half::bf16::from_f32((0.30 / norm) * ((r % 7 + g + 1) as f32));
                    let biu = half::bf16::from_f32(-0.08 + 0.02 * (g as f32));
                    sg_u16.push(scg.to_bits());
                    bg_u16.push(big.to_bits());
                    su_u16.push(scu.to_bits());
                    bu_u16.push(biu.to_bits());
                    for k in 0..gs {
                        let q0 = ((r * 19 + g * 23 + k * 7) as u32) & mask;
                        let q1 = ((r * 31 + g * 11 + k * 13 + 5) as u32) & mask;
                        qg.push(q0);
                        qu.push(q1);
                        wg_ref[r * cols + g * gs + k] = (q0 as f32) * scg.to_f32() + big.to_f32();
                        wu_ref[r * cols + g * gs + k] = (q1 as f32) * scu.to_f32() + biu.to_f32();
                    }
                }
                wg_bytes.extend_from_slice(&pack_row(&qg, bits));
                wu_bytes.extend_from_slice(&pack_row(&qu, bits));
            }

            let x_u16: Vec<u16> = (0..(t_mma * cols))
                .map(|i| half::bf16::from_f32(((i % 13) as f32 - 6.0) * 0.08).to_bits())
                .collect();
            let x_f32: Vec<f32> = x_u16
                .iter()
                .map(|&b| half::bf16::from_bits(b).to_f32())
                .collect();

            let x_dev = ctx.upload_pod(&x_u16).unwrap();
            let wg_dev = ctx.upload_bytes(&wg_bytes).unwrap();
            let sg_dev = ctx.upload_pod(&sg_u16).unwrap();
            let bg_dev = ctx.upload_pod(&bg_u16).unwrap();
            let wu_dev = ctx.upload_bytes(&wu_bytes).unwrap();
            let su_dev = ctx.upload_pod(&su_u16).unwrap();
            let bu_dev = ctx.upload_pod(&bu_u16).unwrap();

            let out_bf16_t1 = ctx.alloc_zeroed(rows * 2).unwrap();
            let out_f32_t1 = ctx.alloc_zeroed(rows * 4).unwrap();
            let out_bf16_lin = ctx.alloc_zeroed(t_few * rows * 2).unwrap();
            let out_f32_lin = ctx.alloc_zeroed(t_few * rows * 4).unwrap();
            let out_gate_t1 = ctx.alloc_zeroed(rows * 2).unwrap();
            let out_gate_lin = ctx.alloc_zeroed(t_few * rows * 2).unwrap();
            let out_f32_mma = ctx.alloc_zeroed(t_mma * rows * 4).unwrap();
            let out_gate_mma = ctx.alloc_zeroed(t_mma * rows * 2).unwrap();
            let out_f32_few = ctx.alloc_zeroed(t_few * rows * 4).unwrap();
            let out_f32_few_sk2 = ctx.alloc_zeroed(2 * t_few * rows * 4).unwrap();
            let out_gate_few = ctx.alloc_zeroed(t_few * rows * 2).unwrap();

            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                let bind_mlx = |enc: &mut crate::metal_driver::MetalComputeEncoder<'_>,
                                out_b: &crate::metal_driver::MetalBuffer,
                                out_f: &crate::metal_driver::MetalBuffer,
                                lp: &MslLinearParams| {
                    enc.set_buffer(0, &x_dev, 0);
                    enc.set_buffer(1, &wg_dev, 0);
                    enc.set_buffer(2, &sg_dev, 0);
                    enc.set_buffer(3, &bg_dev, 0);
                    enc.set_buffer(4, &wu_dev, 0);
                    enc.set_buffer(5, &su_dev, 0);
                    enc.set_buffer(6, &bu_dev, 0);
                    enc.set_buffer(7, out_b, 0);
                    enc.set_buffer(8, out_f, 0);
                    enc.set_bytes(9, lp);
                };

                // 1. gemv_mlx_affine_vec ungated (T=1, 16 rows/TG).
                let p1 = MslLinearParams {
                    t_count: 1,
                    rows: rows as u32,
                    cols: cols as u32,
                    epilogue: 1,
                    use_hadamard: packed_meta,
                    _pad0: 1,
                };
                enc.set_pipeline(&p_vec);
                bind_mlx(&mut enc, &out_bf16_t1, &out_f32_t1, &p1);
                enc.dispatch_threadgroups(MtlSize::grid_1d(rows.div_ceil(16)), MtlSize::grid_1d(128));

                // 2. linear_mlx_affine_bf16 ungated (T=6).
                let pm = MslLinearParams { t_count: t_few as u32, ..p1 };
                enc.set_pipeline(&p_lin);
                bind_mlx(&mut enc, &out_bf16_lin, &out_f32_lin, &pm);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(rows.div_ceil(4), t_few.div_ceil(16)),
                    MtlSize::grid_1d(128),
                );

                // 3. gemv_mlx_affine_vec gated (T=1, 8 rows/TG, separate w_up/s_up/b_up).
                let pg1 = MslLinearParams { epilogue: 2, ..p1 };
                enc.set_pipeline(&p_vec);
                bind_mlx(&mut enc, &out_gate_t1, &out_f32_t1, &pg1);
                enc.dispatch_threadgroups(MtlSize::grid_1d(rows.div_ceil(8)), MtlSize::grid_1d(128));

                // 4. linear_mlx_affine_bf16 gated (T=6).
                let pgm = MslLinearParams { t_count: t_few as u32, epilogue: 2, ..p1 };
                enc.set_pipeline(&p_lin);
                bind_mlx(&mut enc, &out_gate_lin, &out_f32_lin, &pgm);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(rows.div_ceil(4), t_few.div_ceil(16)),
                    MtlSize::grid_1d(128),
                );

                // 5. gemm_mma_mlx_affine ungated & gated (T=20).
                let p_m = MslLinearParams { t_count: t_mma as u32, ..p1 };
                enc.set_pipeline(&p_mma);
                bind_mlx(&mut enc, &out_gate_mma, &out_f32_mma, &p_m);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(rows.div_ceil(32), t_mma.div_ceil(32)),
                    MtlSize::grid_1d(128),
                );
                let p_mg = MslLinearParams { t_count: t_mma as u32, epilogue: 2, ..p1 };
                enc.set_pipeline(&p_mma);
                bind_mlx(&mut enc, &out_gate_mma, &out_f32_mma, &p_mg);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(rows.div_ceil(32), t_mma.div_ceil(32)),
                    MtlSize::grid_1d(128),
                );

                // 6. gemm_mma_few_mlx_affine ungated (ks=1 and ks=2) & gated (T=6).
                let p_f1 = MslLinearParams { t_count: t_few as u32, epilogue: 1, _pad0: 1, ..p1 };
                enc.set_pipeline(&p_few);
                bind_mlx(&mut enc, &out_gate_few, &out_f32_few, &p_f1);
                enc.dispatch_threadgroups(MtlSize::grid_3d(rows.div_ceil(32), 1, 1), MtlSize::grid_1d(128));

                let p_f2 = MslLinearParams { t_count: t_few as u32, epilogue: 1, _pad0: 2, ..p1 };
                enc.set_pipeline(&p_few);
                bind_mlx(&mut enc, &out_gate_few, &out_f32_few_sk2, &p_f2);
                enc.dispatch_threadgroups(MtlSize::grid_3d(rows.div_ceil(32), 1, 2), MtlSize::grid_1d(128));

                let p_fg = MslLinearParams { t_count: t_few as u32, epilogue: 2, _pad0: 1, ..p1 };
                enc.set_pipeline(&p_few);
                bind_mlx(&mut enc, &out_gate_few, &out_f32_few, &p_fg);
                enc.dispatch_threadgroups(MtlSize::grid_3d(rows.div_ceil(32), 1, 1), MtlSize::grid_1d(128));

                enc.end();
            }
            cmd.commit_and_wait().unwrap();

            let mut got_t1 = vec![0.0f32; rows];
            let mut got_lin = vec![0.0f32; t_few * rows];
            let mut got_g1 = vec![0u16; rows];
            let mut got_glin = vec![0u16; t_few * rows];
            let mut got_mma = vec![0.0f32; t_mma * rows];
            let mut got_gmma = vec![0u16; t_mma * rows];
            let mut got_few = vec![0.0f32; t_few * rows];
            let mut got_few_sk2 = vec![0.0f32; 2 * t_few * rows];
            let mut got_gfew = vec![0u16; t_few * rows];
            out_f32_t1.read_pod(0, &mut got_t1).unwrap();
            out_f32_lin.read_pod(0, &mut got_lin).unwrap();
            out_gate_t1.read_pod(0, &mut got_g1).unwrap();
            out_gate_lin.read_pod(0, &mut got_glin).unwrap();
            out_f32_mma.read_pod(0, &mut got_mma).unwrap();
            out_gate_mma.read_pod(0, &mut got_gmma).unwrap();
            out_f32_few.read_pod(0, &mut got_few).unwrap();
            out_f32_few_sk2.read_pod(0, &mut got_few_sk2).unwrap();
            out_gate_few.read_pod(0, &mut got_gfew).unwrap();

            for t in 0..t_mma {
                for r in 0..rows {
                    let mut ref_g = 0.0f32;
                    let mut ref_u = 0.0f32;
                    for c in 0..cols {
                        let xv = x_f32[t * cols + c];
                        ref_g += wg_ref[r * cols + c] * xv;
                        ref_u += wu_ref[r * cols + c] * xv;
                    }
                    let tol = ref_g.abs() * 1e-4 + 1e-4;
                    let mma_tol = ref_g.abs() * 5e-3 + 2e-2;
                    let silu_ref = (ref_g / (1.0 + (-ref_g).exp())) * ref_u;
                    let g_tol = silu_ref.abs() * 0.015 + 2e-2;
                    let gm_tol = silu_ref.abs() * 0.025 + 4e-2;

                    if t == 0 {
                        assert!(
                            (got_t1[r] - ref_g).abs() <= tol,
                            "gemv_mlx bits={bits} gs={gs} r={r}: got={} ref={ref_g}",
                            got_t1[r]
                        );
                        let g1 = half::bf16::from_bits(got_g1[r]).to_f32();
                        assert!(
                            (g1 - silu_ref).abs() <= g_tol,
                            "gemv_mlx gated bits={bits} gs={gs} r={r}: got={g1} ref={silu_ref}"
                        );
                    }
                    if t < t_few {
                        let idx = t * rows + r;
                        assert!(
                            (got_lin[idx] - ref_g).abs() <= tol,
                            "linear_mlx bits={bits} gs={gs} t={t} r={r}: got={} ref={ref_g}",
                            got_lin[idx]
                        );
                        let gm = half::bf16::from_bits(got_glin[idx]).to_f32();
                        assert!(
                            (gm - silu_ref).abs() <= g_tol,
                            "linear_mlx gated bits={bits} gs={gs} t={t} r={r}: got={gm} ref={silu_ref}"
                        );
                        assert!(
                            (got_few[idx] - ref_g).abs() <= mma_tol,
                            "gemm_mma_few_mlx bits={bits} gs={gs} t={t} r={r}: got={} ref={ref_g}",
                            got_few[idx]
                        );
                        let sk2_sum = got_few_sk2[idx] + got_few_sk2[t_few * rows + idx];
                        assert!(
                            (sk2_sum - ref_g).abs() <= mma_tol,
                            "gemm_mma_few_mlx ks=2 bits={bits} gs={gs} t={t} r={r}: got={sk2_sum} ref={ref_g}"
                        );
                        let gf = half::bf16::from_bits(got_gfew[idx]).to_f32();
                        assert!(
                            (gf - silu_ref).abs() <= gm_tol,
                            "gemm_mma_few_mlx gated bits={bits} gs={gs} t={t} r={r}: got={gf} ref={silu_ref}"
                        );
                    }
                    let midx = t * rows + r;
                    assert!(
                        (got_mma[midx] - ref_g).abs() <= mma_tol,
                        "gemm_mma_mlx bits={bits} gs={gs} t={t} r={r}: got={} ref={ref_g}",
                        got_mma[midx]
                    );
                    let gm = half::bf16::from_bits(got_gmma[midx]).to_f32();
                    assert!(
                        (gm - silu_ref).abs() <= gm_tol,
                        "gemm_mma_mlx gated bits={bits} gs={gs} t={t} r={r}: got={gm} ref={silu_ref}"
                    );
                }
            }
        }
    }
}

use std::fmt::Write as _;

use super::MSL_COMMON_HEADER;

pub fn build_msl_gguf_native_module() -> String {
    let mut s = String::with_capacity(32 * 1024);
    s.push_str(MSL_COMMON_HEADER);
    s.push_str("#include <metal_simdgroup_matrix>\n");
    s.push_str(
        r#"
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
        device const uchar* wu_row = w_row + ulong(p.rows) * row_stride;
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
    device const uchar* wu_row = wg_row + ulong(p.rows) * row_stride;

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
        device const uchar* wu_row = w_row + ulong(p.rows) * row_stride;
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
    device const uchar* wu_row = wg_row + ulong(p.rows) * row_stride;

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
    device const uchar* wu_row = valid_r ? (wg_row + ulong(p.rows) * row_stride) : w_q4k;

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
    device const uchar* wu_row = valid_r ? (wg_row + ulong(p.rows) * row_stride) : w_iq4xs;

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
        device const uchar* wu_row = w_row + ulong(p.rows) * row_stride;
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
    device const uchar* wu_row = wg_row + ulong(p.rows) * row_stride;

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
    device const uchar* wu_row = valid_r ? (wg_row + ulong(p.rows) * row_stride) : w_q5k;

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
        device const uchar* wu_row = w_row + ulong(p.rows) * row_stride;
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
    device const uchar* wu_row = wg_row + ulong(p.rows) * row_stride;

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
    device const uchar* wu_row = valid_r ? (wg_row + ulong(p.rows) * row_stride) : w_q6k;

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
        device const uchar* wu_row = w_row + ulong(p.rows) * row_stride;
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
    device const uchar* wu_row = wg_row + ulong(p.rows) * row_stride;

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
    device const uchar* wu_row = valid_r ? (wg_row + ulong(p.rows) * row_stride) : w_q8;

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
        device const uchar* wu_row = w_row + ulong(p.rows) * row_stride;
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
    device const uchar* wu_row = wg_row + ulong(p.rows) * row_stride;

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
    device const uchar* wu_row = valid_r ? (wg_row + ulong(p.rows) * row_stride) : w_iq4nl;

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
    device const uchar* wu_row = valid_r ? (wg_row + ulong(p.rows) * row_stride) : w_q4k;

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
    device const uchar* wu_row = valid_r ? (wg_row + ulong(p.rows) * row_stride) : w_q5k;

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
    device const uchar* wu_row = valid_r ? (wg_row + ulong(p.rows) * row_stride) : w_q6k;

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
    device const uchar* wu_row = valid_r ? (wg_row + ulong(p.rows) * row_stride) : w_q8;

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
    device const uchar* wu_row = valid_r ? (wg_row + ulong(p.rows) * row_stride) : w_iq4xs;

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
    device const uchar* wu_row = valid_r ? (wg_row + ulong(p.rows) * row_stride) : w_iq4nl;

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

// ---- Multi-row vectorized T=1 GEMVs (2 rows/simdgroup linear = 8 rows/TG, 1 pair/simdgroup gated) ----
// Grid: linear=(ceil(rows / 8), 1, 1), gated=(ceil(rows / 4), 1, 1), TG=(128, 1, 1).

inline void q4k_dot_row2(
    device const ushort* x_row,
    device const uchar* w0_row,
    device const uchar* w1_row,
    bool has1,
    uint n_blk,
    uint lane,
    thread float& out0,
    thread float& out1
) {
    uint il = lane >> 3u;
    uint sub_l = lane & 7u;
    uint is_lo = il << 1u;
    uint is_hi = is_lo + 1u;
    uint qs_off = 16u + (lane << 2u);
    uint x_off_lo = (il << 6u) + (sub_l << 2u);
    uint x_off_hi = x_off_lo + 32u;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint blk = 0u; blk < n_blk; ++blk) {
        ulong b_off = ulong(blk) * 144ul;
        device const uchar* b0 = w0_row + b_off;
        uint x_base = blk << 8u;
        float4 x_lo = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_lo)));
        float4 x_hi = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_row + x_base + x_off_hi)));
        float xsum1 = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);
        float xsum2 = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);

        float d0 = float(as_type<half>(*(reinterpret_cast<device const ushort*>(b0))));
        float dm0 = float(as_type<half>(*(reinterpret_cast<device const ushort*>(b0 + 2u))));
        uint sc00 = *(reinterpret_cast<device const uint*>(b0 + 4u));
        uint sc10 = *(reinterpret_cast<device const uint*>(b0 + 8u));
        uint sc20 = *(reinterpret_cast<device const uint*>(b0 + 12u));
        float sl0, ml0, sh0, mh0;
        q4k_unpack_scale_min(sc00, sc10, sc20, is_lo, sl0, ml0);
        q4k_unpack_scale_min(sc00, sc10, sc20, is_hi, sh0, mh0);
        uint q0 = *(reinterpret_cast<device const uint*>(b0 + qs_off));
        float qd10 = float(q0 & 0xFu) * x_lo.x + float((q0 >> 8u) & 0xFu) * x_lo.y
            + float((q0 >> 16u) & 0xFu) * x_lo.z + float((q0 >> 24u) & 0xFu) * x_lo.w;
        float qd20 = float((q0 >> 4u) & 0xFu) * x_hi.x + float((q0 >> 12u) & 0xFu) * x_hi.y
            + float((q0 >> 20u) & 0xFu) * x_hi.z + float((q0 >> 28u) & 0xFu) * x_hi.w;
        a0 += (d0 * sl0 * qd10 - dm0 * ml0 * xsum1) + (d0 * sh0 * qd20 - dm0 * mh0 * xsum2);

        if (has1) {
            device const uchar* b1 = w1_row + b_off;
            float d1 = float(as_type<half>(*(reinterpret_cast<device const ushort*>(b1))));
            float dm1 = float(as_type<half>(*(reinterpret_cast<device const ushort*>(b1 + 2u))));
            uint sc01 = *(reinterpret_cast<device const uint*>(b1 + 4u));
            uint sc11 = *(reinterpret_cast<device const uint*>(b1 + 8u));
            uint sc21 = *(reinterpret_cast<device const uint*>(b1 + 12u));
            float sl1, ml1, sh1, mh1;
            q4k_unpack_scale_min(sc01, sc11, sc21, is_lo, sl1, ml1);
            q4k_unpack_scale_min(sc01, sc11, sc21, is_hi, sh1, mh1);
            uint q1 = *(reinterpret_cast<device const uint*>(b1 + qs_off));
            float qd11 = float(q1 & 0xFu) * x_lo.x + float((q1 >> 8u) & 0xFu) * x_lo.y
                + float((q1 >> 16u) & 0xFu) * x_lo.z + float((q1 >> 24u) & 0xFu) * x_lo.w;
            float qd21 = float((q1 >> 4u) & 0xFu) * x_hi.x + float((q1 >> 12u) & 0xFu) * x_hi.y
                + float((q1 >> 20u) & 0xFu) * x_hi.z + float((q1 >> 28u) & 0xFu) * x_hi.w;
            a1 += (d1 * sl1 * qd11 - dm1 * ml1 * xsum1) + (d1 * sh1 * qd21 - dm1 * mh1 * xsum2);
        }
    }
    out0 = simd_sum(a0);
    out1 = has1 ? simd_sum(a1) : 0.0f;
}

kernel void gemv_q4k_vec(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q4k [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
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
        uint r0 = (tg_x * 4u + simd_id) * 2u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        device const uchar* w0 = w_q4k + ulong(r0) * row_stride;
        device const uchar* w1 = has1 ? (w0 + row_stride) : w0;
        float v0 = 0.0f, v1 = 0.0f;
        q4k_dot_row2(x, w0, w1, has1, n_blk, lane, v0, v1);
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
        device const uchar* wg = w_q4k + ulong(row) * row_stride;
        device const uchar* wu = wg + ulong(p.rows) * row_stride;
        float g_val = 0.0f, u_val = 0.0f;
        q4k_dot_row_pair(x, wg, wu, n_blk, lane, g_val, u_val);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), g_val, u_val, out_bf16, out_f32);
        }
    }
}

kernel void gemv_q5k_vec(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q5k [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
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
        uint r0 = (tg_x * 4u + simd_id) * 2u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        device const uchar* w0 = w_q5k + ulong(r0) * row_stride;
        device const uchar* w1 = has1 ? (w0 + row_stride) : w0;
        float v0 = 0.0f, v1 = 0.0f;
        q5k_dot_row_pair(x, w0, w1, n_blk, lane, v0, v1);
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
        device const uchar* wg = w_q5k + ulong(row) * row_stride;
        device const uchar* wu = wg + ulong(p.rows) * row_stride;
        float g_val = 0.0f, u_val = 0.0f;
        q5k_dot_row_pair(x, wg, wu, n_blk, lane, g_val, u_val);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), g_val, u_val, out_bf16, out_f32);
        }
    }
}

kernel void gemv_q6k_vec(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q6k [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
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
        uint r0 = (tg_x * 4u + simd_id) * 2u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        device const uchar* w0 = w_q6k + ulong(r0) * row_stride;
        device const uchar* w1 = has1 ? (w0 + row_stride) : w0;
        float v0 = 0.0f, v1 = 0.0f;
        q6k_dot_row_pair(x, w0, w1, n_blk, lane, v0, v1);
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
        device const uchar* wg = w_q6k + ulong(row) * row_stride;
        device const uchar* wu = wg + ulong(p.rows) * row_stride;
        float g_val = 0.0f, u_val = 0.0f;
        q6k_dot_row_pair(x, wg, wu, n_blk, lane, g_val, u_val);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), g_val, u_val, out_bf16, out_f32);
        }
    }
}

kernel void gemv_q8_0_vec(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_q8 [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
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
        uint r0 = (tg_x * 4u + simd_id) * 2u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        device const uchar* w0 = w_q8 + ulong(r0) * row_stride;
        device const uchar* w1 = has1 ? (w0 + row_stride) : w0;
        float v0 = 0.0f, v1 = 0.0f;
        q8_0_dot_row_pair(x, w0, w1, n_blk, lane, v0, v1);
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
        device const uchar* wg = w_q8 + ulong(row) * row_stride;
        device const uchar* wu = wg + ulong(p.rows) * row_stride;
        float g_val = 0.0f, u_val = 0.0f;
        q8_0_dot_row_pair(x, wg, wu, n_blk, lane, g_val, u_val);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), g_val, u_val, out_bf16, out_f32);
        }
    }
}

kernel void gemv_iq4xs_vec(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_iq4xs [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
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
        device const uchar* wu = wg + ulong(p.rows) * row_stride;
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
        device const uchar* wu = wg + ulong(p.rows) * row_stride;
        float g_val = 0.0f, u_val = 0.0f;
        iq4nl_dot_row_pair(x, wg, wu, n_blk, lane, g_val, u_val);
        if (lane == 0u) {
            write_gguf_native_out(p.epilogue, ulong(row), g_val, u_val, out_bf16, out_f32);
        }
    }
}

// ---- Native GGUF MoE shared threadgroup-activation tile helpers (sx[1024]) ----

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
"#,
    );
    for (fmt, blk_shift, blk_bytes, dot_fn) in [
        ("q4k", 8u32, 144u64, "q4k_dot_pair_tg"),
        ("q5k", 8u32, 176u64, "q5k_dot_pair_tg"),
        ("q6k", 8u32, 210u64, "q6k_dot_pair_tg"),
        ("q8_0", 5u32, 34u64, "q8_0_dot_pair_tg"),
        ("iq4xs", 8u32, 136u64, "iq4xs_dot_pair_tg"),
        ("iq4nl", 5u32, 18u64, "iq4nl_dot_pair_tg"),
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
"#
        )
        .expect("format gguf_native moe kernel");
    }
    s.push_str(
        r#""#,
    );
    s
}

#[cfg(test)]
mod tests {
    use super::build_msl_gguf_native_module;
    use crate::blocks::{
        BlockIq4Nl, BlockIq4Xs, BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8_0, QuantFormat,
    };
    use crate::metal_driver::{MetalContext, MtlSize, probe_metal_device};
    use crate::msl::{MslLinearParams, MslMoeFfnParams};

    #[test]
    fn gguf_native_moe_vec_and_few_kernels_compile_and_match_cpu() {
        let src = build_msl_gguf_native_module();
        for fmt in ["q4k", "q5k", "q6k", "q8_0", "iq4xs", "iq4nl"] {
            assert!(src.contains(&format!("kernel void moe_up_act_{fmt}(")));
            assert!(src.contains(&format!("kernel void moe_down_combine_{fmt}(")));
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
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                enc.set_pipeline(&pso_vec);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &w_dev, 0);
                enc.set_buffer(2, &out_bf16, 0);
                enc.set_buffer(3, &out_f32, 0);
                enc.set_bytes(4, &lp);
                enc.dispatch_threadgroups(MtlSize::grid_1d(rows_vec.div_ceil(8)), MtlSize::grid_1d(128));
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
    }
}

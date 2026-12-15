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
"#,
    );
    s
}

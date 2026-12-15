use super::MSL_COMMON_HEADER;

pub fn build_msl_gguf_native_module() -> String {
    let mut s = String::with_capacity(12 * 1024);
    s.push_str(MSL_COMMON_HEADER);
    s.push_str(
        r#"
constant float IQ4NL_LUT_F32[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f
};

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

inline void write_gguf_native_out(
    uint epilogue,
    ulong out_idx,
    float total,
    device ushort* out_bf16,
    device float* out_f32
) {
    if (epilogue == 0u) {
        out_bf16[out_idx] = f32_to_bf16(total);
    } else {
        out_f32[out_idx] = total;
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
    device const uchar* w_row = w_q4k + ulong(row) * ulong(n_blk) * 144ul;
    float total = q4k_dot_row(x, w_row, n_blk, lane);
    if (lane == 0u) {
        write_gguf_native_out(p.epilogue, ulong(row), total, out_bf16, out_f32);
    }
}

// Native GGUF Q4_K batched linear (t_count >= 1).
// Grid: (ceil(rows / 4), t_count, 1), Threadgroup: (128, 1, 1).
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
    uint t_idx = tg_id.y;
    if (row >= p.rows || t_idx >= p.t_count) {
        return;
    }
    uint n_blk = p.cols >> 8u;
    device const ushort* x_row = x + ulong(t_idx) * ulong(p.cols);
    device const uchar* w_row = w_q4k + ulong(row) * ulong(n_blk) * 144ul;
    float total = q4k_dot_row(x_row, w_row, n_blk, lane);
    if (lane == 0u) {
        write_gguf_native_out(p.epilogue, ulong(t_idx) * ulong(p.rows) + ulong(row), total, out_bf16, out_f32);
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
    device const uchar* w_row = w_iq4xs + ulong(row) * ulong(n_blk) * 136ul;
    float total = iq4xs_dot_row(x, w_row, n_blk, lane);
    if (lane == 0u) {
        write_gguf_native_out(p.epilogue, ulong(row), total, out_bf16, out_f32);
    }
}

// Native GGUF IQ4_XS batched linear (t_count >= 1).
// Grid: (ceil(rows / 4), t_count, 1), Threadgroup: (128, 1, 1).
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
    uint t_idx = tg_id.y;
    if (row >= p.rows || t_idx >= p.t_count) {
        return;
    }
    uint n_blk = p.cols >> 8u;
    device const ushort* x_row = x + ulong(t_idx) * ulong(p.cols);
    device const uchar* w_row = w_iq4xs + ulong(row) * ulong(n_blk) * 136ul;
    float total = iq4xs_dot_row(x_row, w_row, n_blk, lane);
    if (lane == 0u) {
        write_gguf_native_out(p.epilogue, ulong(t_idx) * ulong(p.rows) + ulong(row), total, out_bf16, out_f32);
    }
}
"#,
    );
    s
}

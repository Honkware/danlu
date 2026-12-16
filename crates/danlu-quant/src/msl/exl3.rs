use std::fmt::Write;

use super::MSL_COMMON_HEADER;

pub fn build_msl_exl3_module() -> String {
    let mut s = String::with_capacity(48128);
    s.push_str(MSL_COMMON_HEADER);
    s.push_str("#include <metal_simdgroup_matrix>\n");
    s.push_str(
        r#"
inline uint funnel_r_wrap(uint lo, uint hi, uint shift) {
    uint s = shift & 31u;
    return (s == 0u) ? lo : ((lo >> s) | (hi << (32u - s)));
}

template <bool IS_MUL1, bool AFFINE_FOLD = false>
inline half2 exl3_decode_pair_tpl(uint w0, uint w1, uint cb_id) {
    uint m0 = w0 & 0xFFFFu;
    uint m1 = w1 & 0xFFFFu;
    if (IS_MUL1) {
        uint x0 = m0 * 0x83DCD12Du;
        uint x1 = m1 * 0x83DCD12Du;
        uint t0 = (x0 & 0x00ff00ffu) + ((x0 >> 8u) & 0x00ff00ffu);
        uint t1 = (x1 & 0x00ff00ffu) + ((x1 >> 8u) & 0x00ff00ffu);
        ushort s0 = ushort(ushort(t0) + ushort(t0 >> 16u) + ushort(0x6400u));
        ushort s1 = ushort(ushort(t1) + ushort(t1 >> 16u) + ushort(0x6400u));
        half2 h01 = half2(as_type<half>(s0), as_type<half>(s1));
        if (AFFINE_FOLD) {
            return h01;
        }
        half2 ki = half2(as_type<half>(ushort(0x1eeeu)), as_type<half>(ushort(0x1eeeu)));
        half2 kb = half2(as_type<half>(ushort(0xc931u)), as_type<half>(ushort(0xc931u)));
        return fma(h01, ki, kb);
    }
    uint mul_c = (cb_id == 1u) ? 0xCBAC1FEDu : 89226354u;
    uint add_c = (cb_id == 1u) ? 0u : 64248484u;
    uint x0 = ((m0 * mul_c + add_c) & 0x8fff8fffu) ^ 0x3b603b60u;
    uint x1 = ((m1 * mul_c + add_c) & 0x8fff8fffu) ^ 0x3b603b60u;
    half2 a0 = as_type<half2>(x0);
    half2 a1 = as_type<half2>(x1);
    return half2(a0.x + a0.y, a1.x + a1.y);
}

// IEEE-754 O(1) zero-mean range [-0.5, +0.499] mul1 decoder (0x3C00u - 1.5h) avoiding half overflow in half2 FMAs.
// Since half(0x6400u + u) == 1024.0 * half(0x3C00u + u), final fold scales acc by mul1_a * 1024.0f and
// shifts mul1_b by +1.5 * mul1_a via exl3_o1_mul1_b(mul1_a).
inline float exl3_o1_mul1_b(float mul1_a) {
    return fma(1.5f, mul1_a, float(as_type<half>(ushort(0xc931u))));
}

template <bool IS_MUL1>
inline half2 exl3_decode_pair_o1_tpl(uint w0, uint w1, uint cb_id) {
    uint m0 = w0 & 0xFFFFu;
    uint m1 = w1 & 0xFFFFu;
    if (IS_MUL1) {
        uint x0 = m0 * 0x83DCD12Du;
        uint x1 = m1 * 0x83DCD12Du;
        uint t0 = (x0 & 0x00ff00ffu) + ((x0 >> 8u) & 0x00ff00ffu);
        uint t1 = (x1 & 0x00ff00ffu) + ((x1 >> 8u) & 0x00ff00ffu);
        ushort s0 = ushort(ushort(t0) + ushort(t0 >> 16u) + ushort(0x3C00u));
        ushort s1 = ushort(ushort(t1) + ushort(t1 >> 16u) + ushort(0x3C00u));
        return as_type<half2>(uint(s0) | (uint(s1) << 16u)) - half2(1.5h, 1.5h);
    }
    return exl3_decode_pair_tpl<false, false>(w0, w1, cb_id);
}

template <bool IS_MUL1>
inline void exl3_stream_word4_o1_tpl(
    uint b,
    uint a,
    uint cb_id,
    half2 xl,
    half2 xh,
    thread half2& c_lo,
    thread half2& c_hi
) {
    uint s = insert_bits(b >> 20u, a, 12u, 20u);
    c_lo = fma(exl3_decode_pair_o1_tpl<IS_MUL1>(s >> 8u, s >> 4u, cb_id), xl, c_lo);
    c_lo = fma(exl3_decode_pair_o1_tpl<IS_MUL1>(s, b >> 16u, cb_id), xh, c_lo);
    c_hi = fma(exl3_decode_pair_o1_tpl<IS_MUL1>(b >> 12u, b >> 8u, cb_id), xl, c_hi);
    c_hi = fma(exl3_decode_pair_o1_tpl<IS_MUL1>(b >> 4u, b, cb_id), xh, c_hi);
}

inline half2 exl3_decode_mul1_pk(uint w0, uint w1) {
    uint m0 = w0 & 0xFFFFu;
    uint m1 = w1 & 0xFFFFu;
    uint x0 = m0 * 0x83DCD12Du;
    uint x1 = m1 * 0x83DCD12Du;
    uint t0 = (x0 & 0x00ff00ffu) + ((x0 >> 8u) & 0x00ff00ffu);
    uint t1 = (x1 & 0x00ff00ffu) + ((x1 >> 8u) & 0x00ff00ffu);
    uint pk = (t0 & 0xFFFFu) + (t0 >> 16u) + (t1 << 16u) + (t1 & 0xFFFF0000u) + 0x3C003C00u;
    return as_type<half2>(pk) - half2(1.5h, 1.5h);
}

inline void exl3_stream_word4_mul1_pk(
    uint b,
    uint a,
    half2 xl,
    half2 xh,
    thread half2& c_lo,
    thread half2& c_hi
) {
    uint s = insert_bits(b >> 20u, a, 12u, 20u);
    c_lo = fma(exl3_decode_mul1_pk(s >> 8u, s >> 4u), xl, c_lo);
    c_lo = fma(exl3_decode_mul1_pk(s, b >> 16u), xh, c_lo);
    c_hi = fma(exl3_decode_mul1_pk(b >> 12u, b >> 8u), xl, c_hi);
    c_hi = fma(exl3_decode_mul1_pk(b >> 4u, b), xh, c_hi);
}

template <uint K_BITS, bool IS_MUL1>
inline void exl3_stream_lane8_o1_tpl(
    device const uint* tile_u32,
    uint l8,
    uint prev_lane,
    uint cb_id,
    half2 xl0, half2 xh0,
    half2 xl1, half2 xh1,
    half2 xl2, half2 xh2,
    half2 xl3, half2 xh3,
    thread float& a_lo,
    thread float& a_hi
) {
    if (K_BITS == 4u) {
        uint4 v = *(reinterpret_cast<device const uint4*>(tile_u32 + (l8 << 2u)));
        uint prev_w = simd_shuffle(v.w, ushort(prev_lane));
        half2 c_lo0 = half2(0.0h), c_hi0 = half2(0.0h);
        exl3_stream_word4_o1_tpl<IS_MUL1>(v.x, prev_w, cb_id, xl0, xh0, c_lo0, c_hi0);
        exl3_stream_word4_o1_tpl<IS_MUL1>(v.y, v.x, cb_id, xl1, xh1, c_lo0, c_hi0);
        a_lo += float(c_lo0.x) + float(c_lo0.y);
        a_hi += float(c_hi0.x) + float(c_hi0.y);
        half2 c_lo1 = half2(0.0h), c_hi1 = half2(0.0h);
        exl3_stream_word4_o1_tpl<IS_MUL1>(v.z, v.y, cb_id, xl2, xh2, c_lo1, c_hi1);
        exl3_stream_word4_o1_tpl<IS_MUL1>(v.w, v.z, cb_id, xl3, xh3, c_lo1, c_hi1);
        a_lo += float(c_lo1.x) + float(c_lo1.y);
        a_hi += float(c_hi1.x) + float(c_hi1.y);
        return;
    }
    uint d_ext[K_BITS + 1u];
    device const uint* lane_p = tile_u32 + l8 * K_BITS;
    if (K_BITS == 2u) {
        uint2 u = *(reinterpret_cast<device const uint2*>(lane_p));
        d_ext[1] = u.x;
        d_ext[2] = u.y;
    } else if (K_BITS == 6u) {
        device const uint2* p2 = reinterpret_cast<device const uint2*>(lane_p);
        uint2 u0 = p2[0];
        uint2 u1 = p2[1];
        uint2 u2 = p2[2];
        d_ext[1] = u0.x; d_ext[2] = u0.y;
        d_ext[3] = u1.x; d_ext[4] = u1.y;
        d_ext[5] = u2.x; d_ext[6] = u2.y;
    } else if (K_BITS == 8u) {
        device const uint4* p4 = reinterpret_cast<device const uint4*>(lane_p);
        uint4 u0 = p4[0];
        uint4 u1 = p4[1];
        d_ext[1] = u0.x; d_ext[2] = u0.y; d_ext[3] = u0.z; d_ext[4] = u0.w;
        d_ext[5] = u1.x; d_ext[6] = u1.y; d_ext[7] = u1.z; d_ext[8] = u1.w;
    } else {
        #pragma unroll
        for (uint i = 0u; i < K_BITS; ++i) {
            d_ext[i + 1u] = lane_p[i];
        }
    }
    d_ext[0] = simd_shuffle(d_ext[K_BITS], ushort(prev_lane));

    half2 c_lo = half2(0.0h), c_hi = half2(0.0h);
    #pragma unroll
    for (uint t4 = 0u; t4 < 4u; ++t4) {
        half2 xl = (t4 == 0u) ? xl0 : ((t4 == 1u) ? xl1 : ((t4 == 2u) ? xl2 : xl3));
        half2 xh = (t4 == 0u) ? xh0 : ((t4 == 1u) ? xh1 : ((t4 == 2u) ? xh2 : xh3));
        uint bit_t = (3u - t4) * (8u * K_BITS);
        uint w[8];
        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) {
            uint bit = bit_t + q * K_BITS;
            uint idx_lo = K_BITS - (bit >> 5u);
            uint b = bit & 31u;
            uint v_lo = d_ext[idx_lo];
            if (b <= 16u) {
                w[7u - q] = v_lo >> b;
            } else {
                uint v_hi = d_ext[idx_lo - 1u];
                w[7u - q] = (v_lo >> b) | (v_hi << (32u - b));
            }
        }
        c_lo = fma(exl3_decode_pair_o1_tpl<IS_MUL1>(w[0], w[1], cb_id), xl, c_lo);
        c_lo = fma(exl3_decode_pair_o1_tpl<IS_MUL1>(w[2], w[3], cb_id), xh, c_lo);
        c_hi = fma(exl3_decode_pair_o1_tpl<IS_MUL1>(w[4], w[5], cb_id), xl, c_hi);
        c_hi = fma(exl3_decode_pair_o1_tpl<IS_MUL1>(w[6], w[7], cb_id), xh, c_hi);
        if ((t4 & 1u) == 1u) {
            a_lo += float(c_lo.x) + float(c_lo.y);
            a_hi += float(c_hi.x) + float(c_hi.y);
            c_lo = half2(0.0h);
            c_hi = half2(0.0h);
        }
    }
}

template <bool IS_MUL1>
inline void exl3_dq8_4bit_o1_tpl(uint b, uint lane, uint cb_id, thread half2 out[4]) {
    uint a = simd_shuffle(b, ushort((lane + 31u) & 31u));
    uint s = insert_bits(b >> 20u, a, 12u, 20u);
    out[0] = exl3_decode_pair_o1_tpl<IS_MUL1>(extract_bits(s, 8u, 16u), extract_bits(s, 4u, 16u), cb_id);
    out[1] = exl3_decode_pair_o1_tpl<IS_MUL1>(s, b >> 16u, cb_id);
    out[2] = exl3_decode_pair_o1_tpl<IS_MUL1>(extract_bits(b, 12u, 16u), extract_bits(b, 8u, 16u), cb_id);
    out[3] = exl3_decode_pair_o1_tpl<IS_MUL1>(extract_bits(b, 4u, 16u), b, cb_id);
}

template <uint K_BITS, bool IS_MUL1>
inline void exl3_dq8_dq4_o1_tpl(
    device const uint* tile_u32,
    uint lane,
    uint cb_id,
    thread half2 out[4]
) {
    if (K_BITS == 4u) {
        exl3_dq8_4bit_o1_tpl<IS_MUL1>(tile_u32[lane], lane, cb_id, out);
        return;
    }
    constexpr uint tile_words = K_BITS << 3u;
    constexpr uint tile_words_m1 = tile_words - 1u;
    constexpr uint total_bits = K_BITS << 8u;
    uint c_base = total_bits - (lane + 1u) * tile_words;

    uint rev0 = c_base >> 5u;
    uint b0 = c_base & 31u;
    uint i_lo0 = tile_words_m1 - rev0;
    uint i_hi0 = (i_lo0 == 0u) ? tile_words_m1 : (i_lo0 - 1u);
    ulong merged0 = (ulong(tile_u32[i_hi0]) << 32) | ulong(tile_u32[i_lo0]);
    uint w7 = uint(merged0 >> b0);
    uint w6 = uint(merged0 >> (b0 + K_BITS));
    uint w5 = uint(merged0 >> (b0 + 2u * K_BITS));
    uint w4 = uint(merged0 >> (b0 + 3u * K_BITS));
    out[3] = exl3_decode_pair_o1_tpl<IS_MUL1>(w6, w7, cb_id);
    out[2] = exl3_decode_pair_o1_tpl<IS_MUL1>(w4, w5, cb_id);

    uint c1 = c_base + 4u * K_BITS;
    uint rev1 = c1 >> 5u;
    uint b1 = c1 & 31u;
    uint i_lo1 = tile_words_m1 - rev1;
    uint i_hi1 = (i_lo1 == 0u) ? tile_words_m1 : (i_lo1 - 1u);
    ulong merged1 = (ulong(tile_u32[i_hi1]) << 32) | ulong(tile_u32[i_lo1]);
    uint w3 = uint(merged1 >> b1);
    uint w2 = uint(merged1 >> (b1 + K_BITS));
    uint w1 = uint(merged1 >> (b1 + 2u * K_BITS));
    uint w0 = uint(merged1 >> (b1 + 3u * K_BITS));
    out[1] = exl3_decode_pair_o1_tpl<IS_MUL1>(w2, w3, cb_id);
    out[0] = exl3_decode_pair_o1_tpl<IS_MUL1>(w0, w1, cb_id);
}

inline void exl3_tile_fma_h2(
    thread const half2 w[4],
    half2 xl,
    half2 xh,
    thread half2& c0,
    thread half2& c1
) {
    c0 = fma(w[0], xl, c0);
    c0 = fma(w[1], xh, c0);
    c1 = fma(w[2], xl, c1);
    c1 = fma(w[3], xh, c1);
}

inline void exl3_tile_fma_f32_from_h2(
    thread const half2 w[4],
    half2 xl,
    half2 xh,
    thread float& acc0,
    thread float& acc1
) {
    acc0 = fma(float(w[0].x), float(xl.x), acc0);
    acc0 = fma(float(w[0].y), float(xl.y), acc0);
    acc0 = fma(float(w[1].x), float(xh.x), acc0);
    acc0 = fma(float(w[1].y), float(xh.y), acc0);
    acc1 = fma(float(w[2].x), float(xl.x), acc1);
    acc1 = fma(float(w[2].y), float(xl.y), acc1);
    acc1 = fma(float(w[3].x), float(xh.x), acc1);
    acc1 = fma(float(w[3].y), float(xh.y), acc1);
}

template <bool IS_MUL1>
inline void exl3_tile_accum1_h16(
    thread const half2 w[4],
    half2 xl,
    half2 xh,
    thread float& acc0,
    thread float& acc1
) {
    half2 c0 = half2(0.0h), c1 = half2(0.0h);
    exl3_tile_fma_h2(w, xl, xh, c0, c1);
    acc0 += float(c0.x) + float(c0.y);
    acc1 += float(c1.x) + float(c1.y);
}

template <bool IS_MUL1>
inline void exl3_tile_accum2_h16(
    thread const half2 w0[4],
    thread const half2 w1[4],
    half2 xl0,
    half2 xh0,
    half2 xl1,
    half2 xh1,
    thread float& acc0,
    thread float& acc1
) {
    half2 c0 = half2(0.0h), c1 = half2(0.0h);
    exl3_tile_fma_h2(w0, xl0, xh0, c0, c1);
    exl3_tile_fma_h2(w1, xl1, xh1, c0, c1);
    acc0 += float(c0.x) + float(c0.y);
    acc1 += float(c1.x) + float(c1.y);
}

inline half2 exl3_decode_pair_h2(uint w0, uint w1, uint cb_id) {
    if (cb_id == 2u) {
        return exl3_decode_pair_tpl<true, false>(w0, w1, cb_id);
    }
    return exl3_decode_pair_tpl<false, false>(w0, w1, cb_id);
}

template <bool IS_MUL1, bool AFFINE_FOLD = false>
inline void exl3_dq8_4bit_tpl(uint b, uint lane, uint cb_id, thread half2 out[4]) {
    uint a = simd_shuffle(b, ushort((lane + 31u) & 31u));
    uint s = insert_bits(b >> 20u, a, 12u, 20u);
    uint w7 = b;
    uint w6 = extract_bits(b, 4u, 16u);
    uint w5 = extract_bits(b, 8u, 16u);
    uint w4 = extract_bits(b, 12u, 16u);
    uint w3 = b >> 16u;
    uint w2 = s;
    uint w1 = extract_bits(s, 4u, 16u);
    uint w0 = extract_bits(s, 8u, 16u);
    out[0] = exl3_decode_pair_tpl<IS_MUL1, AFFINE_FOLD>(w0, w1, cb_id);
    out[1] = exl3_decode_pair_tpl<IS_MUL1, AFFINE_FOLD>(w2, w3, cb_id);
    out[2] = exl3_decode_pair_tpl<IS_MUL1, AFFINE_FOLD>(w4, w5, cb_id);
    out[3] = exl3_decode_pair_tpl<IS_MUL1, AFFINE_FOLD>(w6, w7, cb_id);
}

template <uint K_BITS, bool IS_MUL1, bool AFFINE_FOLD = false>
inline void exl3_dq8_dq4_tpl(
    device const uint* tile_u32,
    uint lane,
    uint cb_id,
    thread half2 out[4]
) {
    if (K_BITS == 4u) {
        exl3_dq8_4bit_tpl<IS_MUL1, AFFINE_FOLD>(tile_u32[lane], lane, cb_id, out);
        return;
    }
    constexpr uint tile_words = K_BITS << 3u;
    constexpr uint tile_words_m1 = tile_words - 1u;
    constexpr uint total_bits = K_BITS << 8u;
    uint c_base = total_bits - (lane + 1u) * tile_words;

    uint rev0 = c_base >> 5u;
    uint b0 = c_base & 31u;
    uint i_lo0 = tile_words_m1 - rev0;
    uint i_hi0 = (i_lo0 == 0u) ? tile_words_m1 : (i_lo0 - 1u);
    ulong merged0 = (ulong(tile_u32[i_hi0]) << 32) | ulong(tile_u32[i_lo0]);
    uint w7 = uint(merged0 >> b0);
    uint w6 = uint(merged0 >> (b0 + K_BITS));
    uint w5 = uint(merged0 >> (b0 + 2u * K_BITS));
    uint w4 = uint(merged0 >> (b0 + 3u * K_BITS));
    out[3] = exl3_decode_pair_tpl<IS_MUL1, AFFINE_FOLD>(w6, w7, cb_id);
    out[2] = exl3_decode_pair_tpl<IS_MUL1, AFFINE_FOLD>(w4, w5, cb_id);

    uint c1 = c_base + 4u * K_BITS;
    uint rev1 = c1 >> 5u;
    uint b1 = c1 & 31u;
    uint i_lo1 = tile_words_m1 - rev1;
    uint i_hi1 = (i_lo1 == 0u) ? tile_words_m1 : (i_lo1 - 1u);
    ulong merged1 = (ulong(tile_u32[i_hi1]) << 32) | ulong(tile_u32[i_lo1]);
    uint w3 = uint(merged1 >> b1);
    uint w2 = uint(merged1 >> (b1 + K_BITS));
    uint w1 = uint(merged1 >> (b1 + 2u * K_BITS));
    uint w0 = uint(merged1 >> (b1 + 3u * K_BITS));
    out[1] = exl3_decode_pair_tpl<IS_MUL1, AFFINE_FOLD>(w2, w3, cb_id);
    out[0] = exl3_decode_pair_tpl<IS_MUL1, AFFINE_FOLD>(w0, w1, cb_id);
}

inline void exl3_dq8_kbit(
    device const uint* tile_u32,
    uint lane,
    uint k_bits,
    uint cb_id,
    thread half2 out[4]
) {
    uint tile_words = k_bits << 3u;
    uint tile_words_m1 = tile_words - 1u;
    uint total_bits = k_bits << 8u;
    uint c_base = total_bits - (lane + 1u) * tile_words;
    uint rev0 = c_base >> 5u;
    uint i0 = tile_words_m1 - rev0;
    uint i1 = (i0 == 0u) ? tile_words_m1 : (i0 - 1u);
    uint i2 = (i1 == 0u) ? tile_words_m1 : (i1 - 1u);
    uint i3 = (i2 == 0u) ? tile_words_m1 : (i2 - 1u);
    uint u0 = tile_u32[i0];
    uint u1 = tile_u32[i1];
    uint u2 = tile_u32[i2];
    uint u3 = tile_u32[i3];
    uint w[8];
    for (uint p = 0u; p < 8u; ++p) {
        uint c = c_base + k_bits * p;
        uint d = (c >> 5u) - rev0;
        uint w_lo = (d == 0u) ? u0 : ((d == 1u) ? u1 : u2);
        uint w_hi = (d == 0u) ? u1 : ((d == 1u) ? u2 : u3);
        w[7u - p] = funnel_r_wrap(w_lo, w_hi, c & 31u);
    }
    out[0] = exl3_decode_pair_h2(w[0], w[1], cb_id);
    out[1] = exl3_decode_pair_h2(w[2], w[3], cb_id);
    out[2] = exl3_decode_pair_h2(w[4], w[5], cb_id);
    out[3] = exl3_decode_pair_h2(w[6], w[7], cb_id);
}

inline void exl3_dq8_fast(
    device const uint* tile_u32,
    uint lane,
    uint k_bits,
    uint cb_id,
    thread half2 out[4]
) {
    bool is_mul1 = (cb_id == 2u);
    switch (k_bits) {
        case 2u:
            if (is_mul1) exl3_dq8_dq4_tpl<2u, true>(tile_u32, lane, cb_id, out);
            else exl3_dq8_dq4_tpl<2u, false>(tile_u32, lane, cb_id, out);
            break;
        case 3u:
            if (is_mul1) exl3_dq8_dq4_tpl<3u, true>(tile_u32, lane, cb_id, out);
            else exl3_dq8_dq4_tpl<3u, false>(tile_u32, lane, cb_id, out);
            break;
        case 4u:
            if (is_mul1) exl3_dq8_dq4_tpl<4u, true>(tile_u32, lane, cb_id, out);
            else exl3_dq8_dq4_tpl<4u, false>(tile_u32, lane, cb_id, out);
            break;
        case 5u:
            if (is_mul1) exl3_dq8_dq4_tpl<5u, true>(tile_u32, lane, cb_id, out);
            else exl3_dq8_dq4_tpl<5u, false>(tile_u32, lane, cb_id, out);
            break;
        case 6u:
            if (is_mul1) exl3_dq8_dq4_tpl<6u, true>(tile_u32, lane, cb_id, out);
            else exl3_dq8_dq4_tpl<6u, false>(tile_u32, lane, cb_id, out);
            break;
        case 8u:
            if (is_mul1) exl3_dq8_dq4_tpl<8u, true>(tile_u32, lane, cb_id, out);
            else exl3_dq8_dq4_tpl<8u, false>(tile_u32, lane, cb_id, out);
            break;
        default:
            exl3_dq8_kbit(tile_u32, lane, k_bits, cb_id, out);
            break;
    }
}

inline void exl3_dq8_o1_fast(
    device const uint* tile_u32,
    uint lane,
    uint k_bits,
    uint cb_id,
    thread half2 out[4]
) {
    bool is_mul1 = (cb_id == 2u);
    switch (k_bits) {
        case 2u:
            if (is_mul1) exl3_dq8_dq4_o1_tpl<2u, true>(tile_u32, lane, cb_id, out);
            else exl3_dq8_dq4_o1_tpl<2u, false>(tile_u32, lane, cb_id, out);
            break;
        case 3u:
            if (is_mul1) exl3_dq8_dq4_o1_tpl<3u, true>(tile_u32, lane, cb_id, out);
            else exl3_dq8_dq4_o1_tpl<3u, false>(tile_u32, lane, cb_id, out);
            break;
        case 4u:
            if (is_mul1) exl3_dq8_dq4_o1_tpl<4u, true>(tile_u32, lane, cb_id, out);
            else exl3_dq8_dq4_o1_tpl<4u, false>(tile_u32, lane, cb_id, out);
            break;
        case 5u:
            if (is_mul1) exl3_dq8_dq4_o1_tpl<5u, true>(tile_u32, lane, cb_id, out);
            else exl3_dq8_dq4_o1_tpl<5u, false>(tile_u32, lane, cb_id, out);
            break;
        case 6u:
            if (is_mul1) exl3_dq8_dq4_o1_tpl<6u, true>(tile_u32, lane, cb_id, out);
            else exl3_dq8_dq4_o1_tpl<6u, false>(tile_u32, lane, cb_id, out);
            break;
        case 8u:
            if (is_mul1) exl3_dq8_dq4_o1_tpl<8u, true>(tile_u32, lane, cb_id, out);
            else exl3_dq8_dq4_o1_tpl<8u, false>(tile_u32, lane, cb_id, out);
            break;
        default:
            exl3_dq8_kbit(tile_u32, lane, k_bits, cb_id, out);
            break;
    }
}

inline void warp_fwht128_4x(uint lane, thread float4& v) {
    float4 t0 = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(t0.x + t0.z, t0.y + t0.w, t0.x - t0.z, t0.y - t0.w);

    for (uint m = 0u; m < 5u; ++m) {
        ushort mask = ushort(1u << m);
        bool is_hi = (lane & uint(mask)) != 0u;
        float4 peer = simd_shuffle_xor(v, mask);
        v = is_hi ? (peer - v) : (v + peer);
    }
    v *= as_type<float>(0x3db504f3u);
}

inline void store_bf16x4(device ushort* dst, ulong idx, float4 v) {
    ushort4 bits = ushort4(
        f32_to_bf16(v.x),
        f32_to_bf16(v.y),
        f32_to_bf16(v.z),
        f32_to_bf16(v.w)
    );
    *(reinterpret_cast<device ushort4*>(dst + idx)) = bits;
}

// Kernel 1: Decode raw EXL3 trellis tiles into row-major BF16 dst[rows, cols] (pre-WHT-128).
// Grid: (ceil(k_tiles * n_tiles / 4), 1, 1), Threadgroup: (128, 1, 1).
kernel void dequant_exl3_tiles_bf16(
    device const uint* trellis_u32 [[buffer(0)]],
    device ushort* dst_bf16 [[buffer(1)]],
    constant MslExl3LinearParams& p [[buffer(2)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n_tiles = p.rows >> 4u;
    uint k_tiles = p.cols >> 4u;
    uint tot_tiles = n_tiles * k_tiles;
    uint tile_idx = tg_x * 4u + sg_id;
    if (tile_idx >= tot_tiles) {
        return;
    }

    uint tk = tile_idx / n_tiles;
    uint tn = tile_idx - tk * n_tiles;
    uint tile_words = p.k_bits << 3u;
    device const uint* tile_ptr = trellis_u32 + ulong(tile_idx) * ulong(tile_words);

    half2 w[4];
    exl3_dq8_fast(tile_ptr, lane, p.k_bits, p.cb_id, w);

    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint n0 = (tn << 4u) + g;
    uint n1 = n0 + 8u;
    uint k0 = (t4 << 1u) + (tk << 4u);
    uint k1 = k0 + 8u;

    ulong cols64 = ulong(p.cols);
    float2 v00 = float2(w[0]);
    float2 v01 = float2(w[1]);
    float2 v10 = float2(w[2]);
    float2 v11 = float2(w[3]);

    *(reinterpret_cast<device ushort2*>(dst_bf16 + ulong(n0) * cols64 + ulong(k0))) =
        ushort2(f32_to_bf16(v00.x), f32_to_bf16(v00.y));
    *(reinterpret_cast<device ushort2*>(dst_bf16 + ulong(n0) * cols64 + ulong(k1))) =
        ushort2(f32_to_bf16(v01.x), f32_to_bf16(v01.y));
    *(reinterpret_cast<device ushort2*>(dst_bf16 + ulong(n1) * cols64 + ulong(k0))) =
        ushort2(f32_to_bf16(v10.x), f32_to_bf16(v10.y));
    *(reinterpret_cast<device ushort2*>(dst_bf16 + ulong(n1) * cols64 + ulong(k1))) =
        ushort2(f32_to_bf16(v11.x), f32_to_bf16(v11.y));
}

// Kernel 2: Apply W[:, c_blk] = (W[:, c_blk] @ H_128) * suh[c_blk] in-place on BF16 matrix.
// Grid: (ceil(rows * (cols / 128) / 4), 1, 1), Threadgroup: (128, 1, 1).
kernel void exl3_wht128_rows_suh_bf16(
    device ushort* w_bf16 [[buffer(0)]],
    device const ushort* suh_f16 [[buffer(1)]],
    constant MslExl3LinearParams& p [[buffer(2)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint c_blks = p.cols >> 7u;
    uint tot = p.rows * c_blks;
    uint idx = tg_x * 4u + sg_id;
    if (idx >= tot) {
        return;
    }

    uint r = idx / c_blks;
    uint cb = idx - r * c_blks;
    uint c_off = (cb << 7u) + (lane << 2u);
    ulong el = ulong(r) * ulong(p.cols) + ulong(c_off);

    float4 vals = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(w_bf16 + el)));
    warp_fwht128_4x(lane, vals);
    float4 s = float4(as_type<half4>(
        *(reinterpret_cast<device const ushort4*>(suh_f16 + c_off))
    ));
    store_bf16x4(w_bf16, el, vals * s);
}

// Kernel 3: Apply W[r_blk, c] = svh[r_blk] * (H_128 @ W[r_blk, c]) in-place on BF16 matrix.
// Grid: (ceil((rows / 128) * cols / 4), 1, 1), Threadgroup: (128, 1, 1).
kernel void exl3_wht128_cols_svh_bf16(
    device ushort* w_bf16 [[buffer(0)]],
    device const ushort* svh_f16 [[buffer(1)]],
    constant MslExl3LinearParams& p [[buffer(2)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r_blks = p.rows >> 7u;
    uint tot = r_blks * p.cols;
    uint idx = tg_x * 4u + sg_id;
    if (idx >= tot) {
        return;
    }

    uint rb = idx / p.cols;
    uint col = idx - rb * p.cols;
    uint r0 = (rb << 7u) + (lane << 2u);
    ulong cols64 = ulong(p.cols);
    ulong col64 = ulong(col);

    ulong e0 = ulong(r0) * cols64 + col64;
    ulong e1 = e0 + cols64;
    ulong e2 = e1 + cols64;
    ulong e3 = e2 + cols64;

    float4 vals = float4(
        bf16_to_f32(w_bf16[e0]),
        bf16_to_f32(w_bf16[e1]),
        bf16_to_f32(w_bf16[e2]),
        bf16_to_f32(w_bf16[e3])
    );
    warp_fwht128_4x(lane, vals);

    float4 s = float4(as_type<half4>(
        *(reinterpret_cast<device const ushort4*>(svh_f16 + r0))
    ));
    vals *= s;

    w_bf16[e0] = f32_to_bf16(vals.x);
    w_bf16[e1] = f32_to_bf16(vals.y);
    w_bf16[e2] = f32_to_bf16(vals.z);
    w_bf16[e3] = f32_to_bf16(vals.w);
}

// Kernel 4: Decoupled input transform x_rot = H_128(x_bf16 * suh). Zero barriers.
// Grid: (ceil((cols / 128) / 4), t_count, 1), Threadgroup: (128, 1, 1).
kernel void exl3_prep_wht128_bf16(
    device const ushort* x_bf16 [[buffer(0)]],
    device const ushort* suh_f16 [[buffer(1)]],
    device float* x_rot_f32 [[buffer(2)]],
    constant MslExl3LinearParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint c_blks = p.cols >> 7u;
    uint cb = tg_pos.x * 4u + sg_id;
    uint t_idx = tg_pos.y;
    if (cb >= c_blks || t_idx >= p.t_count) {
        return;
    }

    uint c_off = (cb << 7u) + (lane << 2u);
    ulong el = ulong(t_idx) * ulong(p.cols) + ulong(c_off);
    float4 fx = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_bf16 + el)));
    float4 fs = float4(as_type<half4>(
        *(reinterpret_cast<device const ushort4*>(suh_f16 + c_off))
    ));
    float4 prod = fx * fs;
    warp_fwht128_4x(lane, prod);
    *(reinterpret_cast<device float4*>(x_rot_f32 + el)) = prod;
}

// Kernel 4b: Decoupled dual-suh input transform reading x_bf16 once and writing two rotated buffers.
// Grid: (ceil((cols / 128) / 4), t_count, 1), Threadgroup: (128, 1, 1).
kernel void exl3_prep_wht128_pair_bf16(
    device const ushort* x_bf16 [[buffer(0)]],
    device const ushort* suh_a [[buffer(1)]],
    device const ushort* suh_b [[buffer(2)]],
    device float* x_rot_a [[buffer(3)]],
    device float* x_rot_b [[buffer(4)]],
    constant MslExl3LinearParams& p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint c_blks = p.cols >> 7u;
    uint cb = tg_pos.x * 4u + sg_id;
    uint t_idx = tg_pos.y;
    if (cb >= c_blks || t_idx >= p.t_count) {
        return;
    }

    uint c_off = (cb << 7u) + (lane << 2u);
    ulong el = ulong(t_idx) * ulong(p.cols) + ulong(c_off);
    float4 fx = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_bf16 + el)));

    float4 sa = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(suh_a + c_off))));
    float4 sb = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(suh_b + c_off))));
    float4 pa = fx * sa;
    float4 pb = fx * sb;
    warp_fwht128_4x(lane, pa);
    warp_fwht128_4x(lane, pb);
    *(reinterpret_cast<device float4*>(x_rot_a + el)) = pa;
    *(reinterpret_cast<device float4*>(x_rot_b + el)) = pb;
}

// Kernel 4c: Decoupled triple-suh input transform reading x_bf16 once for Q/K/V siblings.
// Grid: (ceil((cols / 128) / 4), t_count, 1), Threadgroup: (128, 1, 1).
kernel void exl3_prep_wht128_triple_bf16(
    device const ushort* x_bf16 [[buffer(0)]],
    device const ushort* suh_a [[buffer(1)]],
    device const ushort* suh_b [[buffer(2)]],
    device const ushort* suh_c [[buffer(3)]],
    device float* x_rot_a [[buffer(4)]],
    device float* x_rot_b [[buffer(5)]],
    device float* x_rot_c [[buffer(6)]],
    constant MslExl3LinearParams& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint c_blks = p.cols >> 7u;
    uint cb = tg_pos.x * 4u + sg_id;
    uint t_idx = tg_pos.y;
    if (cb >= c_blks || t_idx >= p.t_count) {
        return;
    }

    uint c_off = (cb << 7u) + (lane << 2u);
    ulong el = ulong(t_idx) * ulong(p.cols) + ulong(c_off);
    float4 fx = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_bf16 + el)));

    float4 sa = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(suh_a + c_off))));
    float4 sb = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(suh_b + c_off))));
    float4 sc = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(suh_c + c_off))));
    float4 pa = fx * sa;
    float4 pb = fx * sb;
    float4 pc = fx * sc;
    warp_fwht128_4x(lane, pa);
    warp_fwht128_4x(lane, pb);
    warp_fwht128_4x(lane, pc);
    *(reinterpret_cast<device float4*>(x_rot_a + el)) = pa;
    *(reinterpret_cast<device float4*>(x_rot_b + el)) = pb;
    *(reinterpret_cast<device float4*>(x_rot_c + el)) = pc;
}

// Kernel 4d: Half-precision (FP16) x_rot_h16 prep: x_rot_h16 = half4(H_128(x_bf16 * suh)).
// Grid: (ceil((cols / 128) / 4), t_count, 1), Threadgroup: (128, 1, 1).
kernel void exl3_prep_wht128_h16(
    device const ushort* x_bf16 [[buffer(0)]],
    device const ushort* suh_f16 [[buffer(1)]],
    device ushort* x_rot_h16 [[buffer(2)]],
    constant MslExl3LinearParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint c_blks = p.cols >> 7u;
    uint cb = tg_pos.x * 4u + sg_id;
    uint t_idx = tg_pos.y;
    if (cb >= c_blks || t_idx >= p.t_count) {
        return;
    }
    uint c_off = (cb << 7u) + (lane << 2u);
    ulong el = ulong(t_idx) * ulong(p.cols) + ulong(c_off);
    float4 fx = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_bf16 + el)));
    float4 fs = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(suh_f16 + c_off))));
    float4 prod = fx * fs;
    warp_fwht128_4x(lane, prod);
    *(reinterpret_cast<device ushort4*>(x_rot_h16 + el)) =
        as_type<ushort4>(half4(clamp(prod, -65504.0f, 65504.0f)));
}

// Kernel 4e: Dual-suh half-precision x_rot_h16 prep reading x_bf16 once.
// Grid: (ceil((cols / 128) / 4), t_count, 1), Threadgroup: (128, 1, 1).
kernel void exl3_prep_wht128_pair_h16(
    device const ushort* x_bf16 [[buffer(0)]],
    device const ushort* suh_a [[buffer(1)]],
    device const ushort* suh_b [[buffer(2)]],
    device ushort* x_rot_a_h16 [[buffer(3)]],
    device ushort* x_rot_b_h16 [[buffer(4)]],
    constant MslExl3LinearParams& p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint c_blks = p.cols >> 7u;
    uint cb = tg_pos.x * 4u + sg_id;
    uint t_idx = tg_pos.y;
    if (cb >= c_blks || t_idx >= p.t_count) {
        return;
    }
    uint c_off = (cb << 7u) + (lane << 2u);
    ulong el = ulong(t_idx) * ulong(p.cols) + ulong(c_off);
    float4 fx = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_bf16 + el)));
    float4 pa = fx * float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(suh_a + c_off))));
    float4 pb = fx * float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(suh_b + c_off))));
    warp_fwht128_4x(lane, pa);
    warp_fwht128_4x(lane, pb);
    *(reinterpret_cast<device ushort4*>(x_rot_a_h16 + el)) =
        as_type<ushort4>(half4(clamp(pa, -65504.0f, 65504.0f)));
    *(reinterpret_cast<device ushort4*>(x_rot_b_h16 + el)) =
        as_type<ushort4>(half4(clamp(pb, -65504.0f, 65504.0f)));
}

// Kernel 4f: Triple-suh half-precision x_rot_h16 prep reading x_bf16 once.
// Grid: (ceil((cols / 128) / 4), t_count, 1), Threadgroup: (128, 1, 1).
kernel void exl3_prep_wht128_triple_h16(
    device const ushort* x_bf16 [[buffer(0)]],
    device const ushort* suh_a [[buffer(1)]],
    device const ushort* suh_b [[buffer(2)]],
    device const ushort* suh_c [[buffer(3)]],
    device ushort* x_rot_a_h16 [[buffer(4)]],
    device ushort* x_rot_b_h16 [[buffer(5)]],
    device ushort* x_rot_c_h16 [[buffer(6)]],
    constant MslExl3LinearParams& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint c_blks = p.cols >> 7u;
    uint cb = tg_pos.x * 4u + sg_id;
    uint t_idx = tg_pos.y;
    if (cb >= c_blks || t_idx >= p.t_count) {
        return;
    }
    uint c_off = (cb << 7u) + (lane << 2u);
    ulong el = ulong(t_idx) * ulong(p.cols) + ulong(c_off);
    float4 fx = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_bf16 + el)));
    float4 pa = fx * float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(suh_a + c_off))));
    float4 pb = fx * float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(suh_b + c_off))));
    float4 pc = fx * float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(suh_c + c_off))));
    warp_fwht128_4x(lane, pa);
    warp_fwht128_4x(lane, pb);
    warp_fwht128_4x(lane, pc);
    *(reinterpret_cast<device ushort4*>(x_rot_a_h16 + el)) =
        as_type<ushort4>(half4(clamp(pa, -65504.0f, 65504.0f)));
    *(reinterpret_cast<device ushort4*>(x_rot_b_h16 + el)) =
        as_type<ushort4>(half4(clamp(pb, -65504.0f, 65504.0f)));
    *(reinterpret_cast<device ushort4*>(x_rot_c_h16 + el)) =
        as_type<ushort4>(half4(clamp(pc, -65504.0f, 65504.0f)));
}

// Kernel 4g: Fused RMSNorm + suh + WHT-128 -> x_rot_h16 (+ optional out_norm_bf16 if p.has_next != 0).
// Grid: (t_count, 1, 1), Threadgroup: (256, 1, 1). h_dim must be divisible by 128.
kernel void rmsnorm_exl3_prep_wht128_h16(
    device const ushort* x_bf16 [[buffer(0)]],
    device const float* norm_w_f32 [[buffer(1)]],
    device const ushort* suh_f16 [[buffer(2)]],
    device ushort* out_x_rot_h16 [[buffer(3)]],
    device ushort* out_norm_bf16 [[buffer(4)]],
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
    uint c_blks = p.h_dim >> 7u;
    ulong row_off = ulong(t_idx) * ulong(p.h_dim);
    float sq = 0.0f;
    for (uint cb = simd_id; cb < c_blks; cb += 8u) {
        uint c_off = (cb << 7u) + (lane << 2u);
        float4 xf = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_bf16 + row_off + ulong(c_off))));
        sq += dot(xf, xf);
    }
    sq = simd_sum(sq);
    if (lane == 0u) {
        sm_red[simd_id] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < 8u) ? sm_red[tid] : 0.0f;
    if (simd_id == 0u) {
        tot = simd_sum(tot);
        if (lane == 0u) {
            sm_red[0] = rsqrt(tot / float(p.h_dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm_red[0];

    for (uint cb = simd_id; cb < c_blks; cb += 8u) {
        uint c_off = (cb << 7u) + (lane << 2u);
        ulong el = row_off + ulong(c_off);
        float4 xf = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_bf16 + el))) * inv;
        float4 nw = (p.has_weight != 0u)
            ? (*(reinterpret_cast<device const float4*>(norm_w_f32 + c_off)) + float4(p.add_one))
            : float4(1.0f);
        float4 xn = xf * nw;
        if (p.has_next != 0u) {
            store_bf16x4(out_norm_bf16, el, xn);
        }
        float4 fs = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(suh_f16 + c_off))));
        float4 prod = xn * fs;
        warp_fwht128_4x(lane, prod);
        *(reinterpret_cast<device ushort4*>(out_x_rot_h16 + el)) =
            as_type<ushort4>(half4(clamp(prod, -65504.0f, 65504.0f)));
    }
}

// Kernel 4h: Fused RMSNorm + dual suh + WHT-128 -> x_rot_{a,b}_h16 (+ optional out_norm_bf16 if p.has_next != 0).
// Grid: (t_count, 1, 1), Threadgroup: (256, 1, 1). h_dim must be divisible by 128.
kernel void rmsnorm_exl3_prep_wht128_pair_h16(
    device const ushort* x_bf16 [[buffer(0)]],
    device const float* norm_w_f32 [[buffer(1)]],
    device const ushort* suh_a_f16 [[buffer(2)]],
    device const ushort* suh_b_f16 [[buffer(3)]],
    device ushort* out_x_rot_a_h16 [[buffer(4)]],
    device ushort* out_x_rot_b_h16 [[buffer(5)]],
    device ushort* out_norm_bf16 [[buffer(6)]],
    constant MslNormParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_red[8];
    if (t_idx >= p.t_count) {
        return;
    }
    uint c_blks = p.h_dim >> 7u;
    ulong row_off = ulong(t_idx) * ulong(p.h_dim);
    float sq = 0.0f;
    for (uint cb = simd_id; cb < c_blks; cb += 8u) {
        uint c_off = (cb << 7u) + (lane << 2u);
        float4 xf = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_bf16 + row_off + ulong(c_off))));
        sq += dot(xf, xf);
    }
    sq = simd_sum(sq);
    if (lane == 0u) {
        sm_red[simd_id] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < 8u) ? sm_red[tid] : 0.0f;
    if (simd_id == 0u) {
        tot = simd_sum(tot);
        if (lane == 0u) {
            sm_red[0] = rsqrt(tot / float(p.h_dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm_red[0];

    for (uint cb = simd_id; cb < c_blks; cb += 8u) {
        uint c_off = (cb << 7u) + (lane << 2u);
        ulong el = row_off + ulong(c_off);
        float4 xf = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_bf16 + el))) * inv;
        float4 nw = (p.has_weight != 0u)
            ? (*(reinterpret_cast<device const float4*>(norm_w_f32 + c_off)) + float4(p.add_one))
            : float4(1.0f);
        float4 xn = xf * nw;
        if (p.has_next != 0u) {
            store_bf16x4(out_norm_bf16, el, xn);
        }
        float4 pa = xn * float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(suh_a_f16 + c_off))));
        float4 pb = xn * float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(suh_b_f16 + c_off))));
        warp_fwht128_4x(lane, pa);
        warp_fwht128_4x(lane, pb);
        *(reinterpret_cast<device ushort4*>(out_x_rot_a_h16 + el)) =
            as_type<ushort4>(half4(clamp(pa, -65504.0f, 65504.0f)));
        *(reinterpret_cast<device ushort4*>(out_x_rot_b_h16 + el)) =
            as_type<ushort4>(half4(clamp(pb, -65504.0f, 65504.0f)));
    }
}

// Same as rmsnorm_exl3_prep_wht128_pair_h16 plus scalar [sum_a, sum_b] sums per token for mul1 x_sum.
kernel void rmsnorm_exl3_prep_wht128_pair_xsum_h16(
    device const ushort* x_bf16 [[buffer(0)]],
    device const float* norm_w_f32 [[buffer(1)]],
    device const ushort* suh_a_f16 [[buffer(2)]],
    device const ushort* suh_b_f16 [[buffer(3)]],
    device ushort* out_x_rot_a_h16 [[buffer(4)]],
    device ushort* out_x_rot_b_h16 [[buffer(5)]],
    device ushort* out_norm_bf16 [[buffer(6)]],
    constant MslNormParams& p [[buffer(7)]],
    device float* out_pair_sum_f32 [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_red[8];
    threadgroup float sm_sa[8];
    threadgroup float sm_sb[8];
    if (t_idx >= p.t_count) {
        return;
    }
    uint c_blks = p.h_dim >> 7u;
    ulong row_off = ulong(t_idx) * ulong(p.h_dim);
    float sq = 0.0f;
    for (uint cb = simd_id; cb < c_blks; cb += 8u) {
        uint c_off = (cb << 7u) + (lane << 2u);
        float4 xf = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_bf16 + row_off + ulong(c_off))));
        sq += dot(xf, xf);
    }
    sq = simd_sum(sq);
    if (lane == 0u) {
        sm_red[simd_id] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < 8u) ? sm_red[tid] : 0.0f;
    if (simd_id == 0u) {
        tot = simd_sum(tot);
        if (lane == 0u) {
            sm_red[0] = rsqrt(tot / float(p.h_dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm_red[0];

    float sa = 0.0f;
    float sb = 0.0f;
    for (uint cb = simd_id; cb < c_blks; cb += 8u) {
        uint c_off = (cb << 7u) + (lane << 2u);
        ulong el = row_off + ulong(c_off);
        float4 xf = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(x_bf16 + el))) * inv;
        float4 nw = (p.has_weight != 0u)
            ? (*(reinterpret_cast<device const float4*>(norm_w_f32 + c_off)) + float4(p.add_one))
            : float4(1.0f);
        float4 xn = xf * nw;
        if (p.has_next != 0u) {
            store_bf16x4(out_norm_bf16, el, xn);
        }
        float4 pa = xn * float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(suh_a_f16 + c_off))));
        float4 pb = xn * float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(suh_b_f16 + c_off))));
        warp_fwht128_4x(lane, pa);
        warp_fwht128_4x(lane, pb);
        half4 ha = half4(clamp(pa, -65504.0f, 65504.0f));
        half4 hb = half4(clamp(pb, -65504.0f, 65504.0f));
        *(reinterpret_cast<device ushort4*>(out_x_rot_a_h16 + el)) = as_type<ushort4>(ha);
        *(reinterpret_cast<device ushort4*>(out_x_rot_b_h16 + el)) = as_type<ushort4>(hb);
        float4 fa = float4(ha);
        float4 fb = float4(hb);
        sa += (fa.x + fa.y) + (fa.z + fa.w);
        sb += (fb.x + fb.y) + (fb.z + fb.w);
    }
    sa = simd_sum(sa);
    sb = simd_sum(sb);
    if (lane == 0u) {
        sm_sa[simd_id] = sa;
        sm_sb[simd_id] = sb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float ta = simd_sum((tid < 8u) ? sm_sa[tid] : 0.0f);
        float tb = simd_sum((tid < 8u) ? sm_sb[tid] : 0.0f);
        if (lane == 0u) {
            ulong ps_off = ulong(t_idx) * 2ul;
            out_pair_sum_f32[ps_off] = ta;
            out_pair_sum_f32[ps_off + 1ul] = tb;
        }
    }
}

// Kernel 5: Split-K / multi-token WHT-128 + svh finish kernel.
// Writes BF16 (epilogue == 0), F32 (epilogue == 1), or BF16 + res_bf16 (epilogue == 4).
// Optional res_bf16 at buffer(5) is only read when epilogue == 4.
// Grid: (rows / 128, t_count, 1), Threadgroup: (32, 1, 1).
kernel void exl3_finish_wht128_svh(
    device const float* part_f32 [[buffer(0)]],
    device const ushort* svh_f16 [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslExl3LinearParams& p [[buffer(4)]],
    device const ushort* res_bf16 [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row_blk = tg_pos.x;
    uint t_idx = tg_pos.y;
    uint r_base = row_blk << 7u;
    if (r_base >= p.rows || t_idx >= p.t_count) {
        return;
    }

    uint r_off = lane << 2u;
    uint r_glob = r_base + r_off;
    ulong base_idx = ulong(t_idx) * ulong(p.k_splits) * ulong(p.rows) + ulong(r_glob);
    ulong stride = ulong(p.rows);

    float4 acc = float4(0.0f);
    for (uint ks = 0u; ks < p.k_splits; ++ks) {
        acc += *(reinterpret_cast<device const float4*>(part_f32 + base_idx + ulong(ks) * stride));
    }

    warp_fwht128_4x(lane, acc);
    float4 sv = float4(as_type<half4>(
        *(reinterpret_cast<device const ushort4*>(svh_f16 + r_glob))
    ));
    float4 yv = acc * sv;

    ulong out_off = ulong(t_idx) * ulong(p.rows) + ulong(r_glob);
    if (p.epilogue == 1u) {
        *(reinterpret_cast<device float4*>(out_f32 + out_off)) = yv;
    } else if (p.epilogue == 4u) {
        float4 rv = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(res_bf16 + out_off)));
        store_bf16x4(out_bf16, out_off, yv + rv);
    } else {
        store_bf16x4(out_bf16, out_off, yv);
    }
}

// Variant of exl3_finish_wht128_svh for mul1 Stage 1 kernels that hoist x_sum computation.
// p._pad0 == 0 reads x_rot_h16 directly; p._pad0 != 0 reads precomputed 128-elem block sums (f32).
kernel void exl3_finish_wht128_svh_xsum(
    device const float* part_f32 [[buffer(0)]],
    device const ushort* svh_f16 [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslExl3LinearParams& p [[buffer(4)]],
    device const ushort* res_bf16 [[buffer(5)]],
    device const ushort* x_src [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row_blk = tg_pos.x;
    uint t_idx = tg_pos.y;
    uint r_base = row_blk << 7u;
    if (r_base >= p.rows || t_idx >= p.t_count) {
        return;
    }

    uint r_glob = r_base + (lane << 2u);
    ulong base_idx = ulong(t_idx) * ulong(p.k_splits) * ulong(p.rows) + ulong(r_glob);
    ulong stride = ulong(p.rows);

    float4 acc = float4(0.0f);
    for (uint ks = 0u; ks < p.k_splits; ++ks) {
        acc += *(reinterpret_cast<device const float4*>(part_f32 + base_idx + ulong(ks) * stride));
    }

    if (p.cb_id == 2u) {
        float xs = 0.0f;
        if (p._pad0 != 0u) {
            uint n_blks = p.cols >> 7u;
            device const float* blk_sum = reinterpret_cast<device const float*>(x_src) + ulong(t_idx) * ulong(n_blks);
            for (uint b = lane; b < n_blks; b += 32u) {
                xs += blk_sum[b];
            }
        } else {
            uint n8 = p.cols >> 3u;
            device const uint4* xp = reinterpret_cast<device const uint4*>(x_src + ulong(t_idx) * ulong(p.cols));
            for (uint i = lane; i < n8; i += 32u) {
                uint4 x0 = xp[i];
                float2 s = (float2(as_type<half2>(x0.x)) + float2(as_type<half2>(x0.y)))
                         + (float2(as_type<half2>(x0.z)) + float2(as_type<half2>(x0.w)));
                xs += s.x + s.y;
            }
        }
        float mul1_a = float(as_type<half>(ushort(0x1eeeu))) * 1024.0f;
        float mul1_b = exl3_o1_mul1_b(mul1_a);
        acc = fma(acc, float4(mul1_a), float4(mul1_b * simd_sum(xs)));
    }

    warp_fwht128_4x(lane, acc);
    float4 sv = float4(as_type<half4>(
        *(reinterpret_cast<device const ushort4*>(svh_f16 + r_glob))
    ));
    float4 yv = acc * sv;

    ulong out_off = ulong(t_idx) * ulong(p.rows) + ulong(r_glob);
    if (p.epilogue == 1u) {
        *(reinterpret_cast<device float4*>(out_f32 + out_off)) = yv;
    } else if (p.epilogue == 4u) {
        float4 rv = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(res_bf16 + out_off)));
        store_bf16x4(out_bf16, out_off, yv + rv);
    } else {
        store_bf16x4(out_bf16, out_off, yv);
    }
}

// Kernel 6: Gated FFN finish (dual split-K reduction + WHT-128 + svh + GLU activation).
// Expects k_splits in p._pad0 (>= 1).
// Grid: (inter / 128, t_count, 1), Threadgroup: (32, 1, 1).
kernel void exl3_finish_gated_wht128_svh(
    device const float* gate_part_f32 [[buffer(0)]],
    device const float* up_part_f32 [[buffer(1)]],
    device const ushort* gate_svh [[buffer(2)]],
    device const ushort* up_svh [[buffer(3)]],
    device ushort* out_bf16 [[buffer(4)]],
    constant MslExl3GatedParams& p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row_blk = tg_pos.x;
    uint t_idx = tg_pos.y;
    uint r_base = row_blk << 7u;
    if (r_base >= p.inter || t_idx >= p.t_count) {
        return;
    }

    uint k_splits = max(p._pad0, 1u);
    uint r_glob = r_base + (lane << 2u);
    ulong base_idx = ulong(t_idx) * ulong(k_splits) * ulong(p.inter) + ulong(r_glob);
    ulong stride = ulong(p.inter);

    float4 ag = float4(0.0f);
    float4 au = float4(0.0f);
    for (uint ks = 0u; ks < k_splits; ++ks) {
        ulong off = base_idx + ulong(ks) * stride;
        ag += *(reinterpret_cast<device const float4*>(gate_part_f32 + off));
        au += *(reinterpret_cast<device const float4*>(up_part_f32 + off));
    }

    warp_fwht128_4x(lane, ag);
    warp_fwht128_4x(lane, au);
    float4 sg = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(gate_svh + r_glob))));
    float4 su = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(up_svh + r_glob))));
    ag *= sg;
    au *= su;

    uint act_kind = (p.epilogue == 2u) ? 0u : ((p.epilogue == 3u) ? 1u : 2u);
    float4 out_v = float4(
        moe_act_select(ag.x, act_kind) * au.x,
        moe_act_select(ag.y, act_kind) * au.y,
        moe_act_select(ag.z, act_kind) * au.z,
        moe_act_select(ag.w, act_kind) * au.w
    );

    ulong out_off = ulong(t_idx) * ulong(p.inter) + ulong(r_glob);
    store_bf16x4(out_bf16, out_off, out_v);
}

// Barrier-free v12 decode GEMV: 1 N-tile (16 rows) per threadgroup, 4 simdgroups stride K.
template <uint K_BITS, bool IS_MUL1>
inline void exl3_v12_gemv_impl(
    device const float* x_rot_f32,
    device const uint* trellis_u32,
    device float* part_f32,
    constant MslExl3LinearParams& p,
    threadgroup float* sm,
    uint tid,
    uint2 tg_pos,
    uint sg_id,
    uint lane
) {
    uint tn = tg_pos.x;
    uint ks = tg_pos.y;
    uint n_tiles = p.rows >> 4u;
    if (tn >= n_tiles || ks >= p.k_splits) {
        return;
    }

    uint k_tiles = p.cols >> 4u;
    uint tiles_per_split = (k_tiles + p.k_splits - 1u) / p.k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);

    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;
    constexpr uint tile_words = K_BITS << 3u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float x_sum = 0.0f;
    for (uint tk = tk_begin + sg_id; tk < tk_end; tk += 4u) {
        device const float* xp = x_rot_f32 + ulong(tk << 4u) + ulong(t4_x2);
        float2 xl = *(reinterpret_cast<device const float2*>(xp));
        float2 xh = *(reinterpret_cast<device const float2*>(xp + 8u));

        ulong tidx = ulong(tk) * ulong(n_tiles) + ulong(tn);
        device const uint* tptr = trellis_u32 + tidx * ulong(tile_words);
        half2 w[4];
        exl3_dq8_dq4_tpl<K_BITS, IS_MUL1, IS_MUL1>(tptr, lane, p.cb_id, w);

        float2 w00 = float2(w[0]);
        float2 w01 = float2(w[1]);
        float2 w10 = float2(w[2]);
        float2 w11 = float2(w[3]);
        acc0 = fma(w00.x, xl.x, acc0);
        acc0 = fma(w00.y, xl.y, acc0);
        acc0 = fma(w01.x, xh.x, acc0);
        acc0 = fma(w01.y, xh.y, acc0);
        acc1 = fma(w10.x, xl.x, acc1);
        acc1 = fma(w10.y, xl.y, acc1);
        acc1 = fma(w11.x, xh.x, acc1);
        acc1 = fma(w11.y, xh.y, acc1);
        if (IS_MUL1) {
            x_sum += (xl.x + xl.y) + (xh.x + xh.y);
        }
    }

    if (IS_MUL1) {
        const float mul1_a = float(as_type<half>(ushort(0x1eeeu)));
        const float mul1_b = float(as_type<half>(ushort(0xc931u)));
        acc0 = fma(acc0, mul1_a, mul1_b * x_sum);
        acc1 = fma(acc1, mul1_a, mul1_b * x_sum);
    }

    acc0 += simd_shuffle_xor(acc0, ushort(1u));
    acc0 += simd_shuffle_xor(acc0, ushort(2u));
    acc1 += simd_shuffle_xor(acc1, ushort(1u));
    acc1 += simd_shuffle_xor(acc1, ushort(2u));

    if (t4 == 0u) {
        uint row_off = sg_id << 4u;
        sm[row_off + g] = acc0;
        sm[row_off + g + 8u] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        float sum = sm[tid] + sm[16u + tid] + sm[32u + tid] + sm[48u + tid];
        part_f32[ulong(ks) * ulong(p.rows) + ulong(tn * 16u + tid)] = sum;
    }
}
"#,
    );
    for k in [2u32, 3, 4, 5, 6, 8] {
        for (m, is_mul1) in [(0u32, "false"), (1u32, "true")] {
            let _ = write!(
                s,
                r#"
kernel void exl3_v12_gemv_k{k}_m{m}(
    device const float* x_rot_f32 [[buffer(0)]],
    device const uint* trellis_u32 [[buffer(1)]],
    device float* part_f32 [[buffer(2)]],
    constant MslExl3LinearParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sm[64];
    exl3_v12_gemv_impl<{k}u, {is_mul1}>(
        x_rot_f32, trellis_u32, part_f32, p, sm, tid, tg_pos, sg_id, lane
    );
}}
"#
            );
        }
    }
    s.push_str(
        r#"
// Generic barrier-free v12 GEMV fallback (covers k_bits == 7u and dynamic calls).
kernel void exl3_v12_gemv_generic(
    device const float* x_rot_f32 [[buffer(0)]],
    device const uint* trellis_u32 [[buffer(1)]],
    device float* part_f32 [[buffer(2)]],
    constant MslExl3LinearParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tn = tg_pos.x;
    uint ks = tg_pos.y;
    uint n_tiles = p.rows >> 4u;
    if (tn >= n_tiles || ks >= p.k_splits) {
        return;
    }

    uint k_tiles = p.cols >> 4u;
    uint tiles_per_split = (k_tiles + p.k_splits - 1u) / p.k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);

    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;
    uint tile_words = p.k_bits << 3u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint tk = tk_begin + sg_id; tk < tk_end; tk += 4u) {
        device const float* xp = x_rot_f32 + ulong(tk << 4u) + ulong(t4_x2);
        float2 xl = *(reinterpret_cast<device const float2*>(xp));
        float2 xh = *(reinterpret_cast<device const float2*>(xp + 8u));

        ulong tidx = ulong(tk) * ulong(n_tiles) + ulong(tn);
        device const uint* tptr = trellis_u32 + tidx * ulong(tile_words);
        half2 w[4];
        exl3_dq8_kbit(tptr, lane, p.k_bits, p.cb_id, w);

        float2 w00 = float2(w[0]);
        float2 w01 = float2(w[1]);
        float2 w10 = float2(w[2]);
        float2 w11 = float2(w[3]);
        acc0 = fma(w00.x, xl.x, acc0);
        acc0 = fma(w00.y, xl.y, acc0);
        acc0 = fma(w01.x, xh.x, acc0);
        acc0 = fma(w01.y, xh.y, acc0);
        acc1 = fma(w10.x, xl.x, acc1);
        acc1 = fma(w10.y, xl.y, acc1);
        acc1 = fma(w11.x, xh.x, acc1);
        acc1 = fma(w11.y, xh.y, acc1);
    }

    acc0 += simd_shuffle_xor(acc0, ushort(1u));
    acc0 += simd_shuffle_xor(acc0, ushort(2u));
    acc1 += simd_shuffle_xor(acc1, ushort(1u));
    acc1 += simd_shuffle_xor(acc1, ushort(2u));

    threadgroup float sm[4][16];
    if (t4 == 0u) {
        sm[sg_id][g] = acc0;
        sm[sg_id][g + 8u] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        float sum = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
        part_f32[ulong(ks) * ulong(p.rows) + ulong(tn * 16u + tid)] = sum;
    }
}

// Multi-token MT=8 EXL3 GEMM: decodes each weight once across 8 tokens using transposed staging.
// Reads x_rot_f32[t_count, cols] and writes y_raw_f32[t_count, rows] (pre-WHT-128).
// Grid: (rows / 16, ceil(t_count / 8), 1), Threadgroup: (128, 1, 1).
kernel void exl3_gemm_mt8(
    device const float* x_rot_f32 [[buffer(0)]],
    device const uint* trellis_u32 [[buffer(1)]],
    device float* y_raw_f32 [[buffer(2)]],
    constant MslExl3LinearParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tn = tg_pos.x;
    uint n_tiles = p.rows >> 4u;
    uint t_base = tg_pos.y * 8u;
    if (tn >= n_tiles || t_base >= p.t_count) {
        return;
    }

    uint k_tiles = p.cols >> 4u;
    uint tile_words = p.k_bits << 3u;
    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;

    threadgroup float tg_x[4][16][8];
    float4 acc0_lo = float4(0.0f);
    float4 acc0_hi = float4(0.0f);
    float4 acc1_lo = float4(0.0f);
    float4 acc1_hi = float4(0.0f);

    for (uint tk0 = 0u; tk0 < k_tiles; tk0 += 4u) {
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint sub_k = idx >> 7u;
            uint rem = idx & 127u;
            uint k_in = rem >> 3u;
            uint m = rem & 7u;
            uint t_idx = t_base + m;
            uint tk = tk0 + sub_k;
            float v = 0.0f;
            if (tk < k_tiles && t_idx < p.t_count) {
                v = x_rot_f32[ulong(t_idx) * ulong(p.cols) + ulong((tk << 4u) + k_in)];
            }
            tg_x[sub_k][k_in][m] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint tk = tk0 + sg_id;
        if (tk < k_tiles) {
            ulong tidx = ulong(tk) * ulong(n_tiles) + ulong(tn);
            device const uint* tptr = trellis_u32 + tidx * ulong(tile_words);
            half2 w[4];
            exl3_dq8_fast(tptr, lane, p.k_bits, p.cb_id, w);

            float2 w00 = float2(w[0]);
            float2 w01 = float2(w[1]);
            float2 w10 = float2(w[2]);
            float2 w11 = float2(w[3]);

            float4 xl0_lo = *(reinterpret_cast<threadgroup const float4*>(&tg_x[sg_id][t4_x2][0]));
            float4 xl0_hi = *(reinterpret_cast<threadgroup const float4*>(&tg_x[sg_id][t4_x2][4]));
            float4 xl1_lo = *(reinterpret_cast<threadgroup const float4*>(&tg_x[sg_id][t4_x2 + 1u][0]));
            float4 xl1_hi = *(reinterpret_cast<threadgroup const float4*>(&tg_x[sg_id][t4_x2 + 1u][4]));
            float4 xh0_lo = *(reinterpret_cast<threadgroup const float4*>(&tg_x[sg_id][t4_x2 + 8u][0]));
            float4 xh0_hi = *(reinterpret_cast<threadgroup const float4*>(&tg_x[sg_id][t4_x2 + 8u][4]));
            float4 xh1_lo = *(reinterpret_cast<threadgroup const float4*>(&tg_x[sg_id][t4_x2 + 9u][0]));
            float4 xh1_hi = *(reinterpret_cast<threadgroup const float4*>(&tg_x[sg_id][t4_x2 + 9u][4]));

            acc0_lo = fma(xl0_lo, float4(w00.x), acc0_lo);
            acc0_lo = fma(xl1_lo, float4(w00.y), acc0_lo);
            acc0_lo = fma(xh0_lo, float4(w01.x), acc0_lo);
            acc0_lo = fma(xh1_lo, float4(w01.y), acc0_lo);

            acc0_hi = fma(xl0_hi, float4(w00.x), acc0_hi);
            acc0_hi = fma(xl1_hi, float4(w00.y), acc0_hi);
            acc0_hi = fma(xh0_hi, float4(w01.x), acc0_hi);
            acc0_hi = fma(xh1_hi, float4(w01.y), acc0_hi);

            acc1_lo = fma(xl0_lo, float4(w10.x), acc1_lo);
            acc1_lo = fma(xl1_lo, float4(w10.y), acc1_lo);
            acc1_lo = fma(xh0_lo, float4(w11.x), acc1_lo);
            acc1_lo = fma(xh1_lo, float4(w11.y), acc1_lo);

            acc1_hi = fma(xl0_hi, float4(w10.x), acc1_hi);
            acc1_hi = fma(xl1_hi, float4(w10.y), acc1_hi);
            acc1_hi = fma(xh0_hi, float4(w11.x), acc1_hi);
            acc1_hi = fma(xh1_hi, float4(w11.y), acc1_hi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
        acc0_lo += simd_shuffle_xor(acc0_lo, ushort(mask));
        acc0_hi += simd_shuffle_xor(acc0_hi, ushort(mask));
        acc1_lo += simd_shuffle_xor(acc1_lo, ushort(mask));
        acc1_hi += simd_shuffle_xor(acc1_hi, ushort(mask));
    }

    if (t4 == 0u) {
        *(reinterpret_cast<threadgroup float4*>(&tg_x[sg_id][g][0])) = acc0_lo;
        *(reinterpret_cast<threadgroup float4*>(&tg_x[sg_id][g][4])) = acc0_hi;
        *(reinterpret_cast<threadgroup float4*>(&tg_x[sg_id][g + 8u][0])) = acc1_lo;
        *(reinterpret_cast<threadgroup float4*>(&tg_x[sg_id][g + 8u][4])) = acc1_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r = tid >> 3u;
    uint m = tid & 7u;
    uint t_idx = t_base + m;
    if (t_idx < p.t_count) {
        float sum = tg_x[0][r][m] + tg_x[1][r][m] + tg_x[2][r][m] + tg_x[3][r][m];
        y_raw_f32[ulong(t_idx) * ulong(p.rows) + ulong(tn * 16u + r)] = sum;
    }
}

// Universal Apple Silicon simdgroup_matrix 8x8 EXL3 GEMM for multi-token batches (M1-M5).
// Reads x_rot_f32[t_count, cols] and writes y_raw_f32[t_count, rows] (pre-WHT-128).
// Grid: (rows / 16, ceil(t_count / 8), 1), Threadgroup: (128, 1, 1).
kernel void exl3_mma_gemm_8x8(
    device const float* x_rot_f32 [[buffer(0)]],
    device const uint* trellis_u32 [[buffer(1)]],
    device float* y_raw_f32 [[buffer(2)]],
    constant MslExl3LinearParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tn = tg_pos.x;
    uint n_tiles = p.rows >> 4u;
    uint t_base = tg_pos.y * 8u;
    if (tn >= n_tiles || t_base >= p.t_count) {
        return;
    }

    uint k_tiles = p.cols >> 4u;
    uint tile_words = p.k_bits << 3u;
    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;

    threadgroup half tg_x[4][16][8];
    threadgroup half tg_w[4][16][16];
    threadgroup float tg_out[4][16][8];

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint tk0 = 0u; tk0 < k_tiles; tk0 += 4u) {
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint sub_k = idx >> 7u;
            uint rem = idx & 127u;
            uint k_in = rem >> 3u;
            uint m = rem & 7u;
            uint t_idx = t_base + m;
            uint tk = tk0 + sub_k;
            float v = 0.0f;
            if (tk < k_tiles && t_idx < p.t_count) {
                v = x_rot_f32[ulong(t_idx) * ulong(p.cols) + ulong((tk << 4u) + k_in)];
            }
            tg_x[sub_k][k_in][m] = half(v);
        }

        uint tk = tk0 + sg_id;
        if (tk < k_tiles) {
            ulong tidx = ulong(tk) * ulong(n_tiles) + ulong(tn);
            device const uint* tptr = trellis_u32 + tidx * ulong(tile_words);
            half2 w[4];
            exl3_dq8_fast(tptr, lane, p.k_bits, p.cb_id, w);
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g][t4_x2])) = w[0];
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g][t4_x2 + 8u])) = w[1];
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g + 8u][t4_x2])) = w[2];
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g + 8u][t4_x2 + 8u])) = w[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tk < k_tiles) {
            simdgroup_matrix<half, 8, 8> a00, a01, a10, a11, b0, b1;
            simdgroup_load(a00, &tg_w[sg_id][0][0], 16);
            simdgroup_load(a01, &tg_w[sg_id][0][8], 16);
            simdgroup_load(a10, &tg_w[sg_id][8][0], 16);
            simdgroup_load(a11, &tg_w[sg_id][8][8], 16);
            simdgroup_load(b0, &tg_x[sg_id][0][0], 8);
            simdgroup_load(b1, &tg_x[sg_id][8][0], 8);
            simdgroup_multiply_accumulate(acc0, a00, b0, acc0);
            simdgroup_multiply_accumulate(acc0, a01, b1, acc0);
            simdgroup_multiply_accumulate(acc1, a10, b0, acc1);
            simdgroup_multiply_accumulate(acc1, a11, b1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, &tg_out[sg_id][0][0], 8);
    simdgroup_store(acc1, &tg_out[sg_id][8][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r = tid >> 3u;
    uint m = tid & 7u;
    uint t_idx = t_base + m;
    if (t_idx < p.t_count) {
        float sum = tg_out[0][r][m] + tg_out[1][r][m] + tg_out[2][r][m] + tg_out[3][r][m];
        y_raw_f32[ulong(t_idx) * ulong(p.rows) + ulong(tn * 16u + r)] = sum;
    }
}

// Wide Apple Silicon simdgroup_matrix 8x8 EXL3 GEMM (t_count >= 16): BM=32, BN=16, 14 KB TG.
// Decodes each 16x16 trellis tile once across 32 tokens (4x more weight reuse than 8x8).
// Grid: (rows / 16, ceil(t_count / 32), 1), Threadgroup: (128, 1, 1).
kernel void exl3_mma_gemm_mt32(
    device const float* x_rot_f32 [[buffer(0)]],
    device const uint* trellis_u32 [[buffer(1)]],
    device float* y_raw_f32 [[buffer(2)]],
    constant MslExl3LinearParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tn = tg_pos.x;
    uint n_tiles = p.rows >> 4u;
    uint t_base = tg_pos.y * 32u;
    if (tn >= n_tiles || t_base >= p.t_count) {
        return;
    }

    uint k_tiles = p.cols >> 4u;
    uint tile_words = p.k_bits << 3u;
    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;

    threadgroup half tg_x[4][16][32];
    threadgroup half tg_w[4][16][16];
    threadgroup float tg_out[4][16][32];

    simdgroup_matrix<float, 8, 8> acc0[4];
    simdgroup_matrix<float, 8, 8> acc1[4];
    for (uint mb = 0u; mb < 4u; ++mb) {
        acc0[mb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[mb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint tk0 = 0u; tk0 < k_tiles; tk0 += 4u) {
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint sub_k = idx >> 9u;
            uint rem = idx & 511u;
            uint k_in = rem >> 5u;
            uint m = rem & 31u;
            uint t_idx = t_base + m;
            uint tk = tk0 + sub_k;
            float v = 0.0f;
            if (tk < k_tiles && t_idx < p.t_count) {
                v = x_rot_f32[ulong(t_idx) * ulong(p.cols) + ulong((tk << 4u) + k_in)];
            }
            tg_x[sub_k][k_in][m] = half(clamp(v, -65504.0f, 65504.0f));
        }

        uint tk = tk0 + sg_id;
        if (tk < k_tiles) {
            ulong tidx = ulong(tk) * ulong(n_tiles) + ulong(tn);
            device const uint* tptr = trellis_u32 + tidx * ulong(tile_words);
            half2 w[4];
            exl3_dq8_fast(tptr, lane, p.k_bits, p.cb_id, w);
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g][t4_x2])) = w[0];
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g][t4_x2 + 8u])) = w[1];
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g + 8u][t4_x2])) = w[2];
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g + 8u][t4_x2 + 8u])) = w[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tk < k_tiles) {
            simdgroup_matrix<half, 8, 8> a00, a01, a10, a11, b0, b1;
            simdgroup_load(a00, &tg_w[sg_id][0][0], 16);
            simdgroup_load(a01, &tg_w[sg_id][0][8], 16);
            simdgroup_load(a10, &tg_w[sg_id][8][0], 16);
            simdgroup_load(a11, &tg_w[sg_id][8][8], 16);
            for (uint mb = 0u; mb < 4u; ++mb) {
                uint m0 = mb << 3u;
                simdgroup_load(b0, &tg_x[sg_id][0][m0], 32);
                simdgroup_load(b1, &tg_x[sg_id][8][m0], 32);
                simdgroup_multiply_accumulate(acc0[mb], a00, b0, acc0[mb]);
                simdgroup_multiply_accumulate(acc0[mb], a01, b1, acc0[mb]);
                simdgroup_multiply_accumulate(acc1[mb], a10, b0, acc1[mb]);
                simdgroup_multiply_accumulate(acc1[mb], a11, b1, acc1[mb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint mb = 0u; mb < 4u; ++mb) {
        uint m0 = mb << 3u;
        simdgroup_store(acc0[mb], &tg_out[sg_id][0][m0], 32);
        simdgroup_store(acc1[mb], &tg_out[sg_id][8][m0], 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 512u; idx += 128u) {
        uint r = idx >> 5u;
        uint m = idx & 31u;
        uint t_idx = t_base + m;
        if (t_idx < p.t_count) {
            float sum = tg_out[0][r][m] + tg_out[1][r][m] + tg_out[2][r][m] + tg_out[3][r][m];
            y_raw_f32[ulong(t_idx) * ulong(p.rows) + ulong(tn * 16u + r)] = sum;
        }
    }
}

// MoE prep: x_rot_f32[(slot * 2 + is_up) * h_dim + ..] = WHT-128(x_bf16[t] * suh[eid]).
// Grid: (ceil((h_dim / 128) / 4), t_count * top_k * 2, 1), Threadgroup: (128, 1, 1).
kernel void exl3_moe_prep_wht128(
    device const ushort* x_bf16 [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const ushort* gate_suh [[buffer(2)]],
    device const ushort* up_suh [[buffer(3)]],
    device float* x_rot_f32 [[buffer(4)]],
    constant MslExl3MoeParams& p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint c_blks = p.h_dim >> 7u;
    uint cb = tg_pos.x * 4u + sg_id;
    uint row = tg_pos.y;
    uint total_rows = p.t_count * p.top_k * 2u;
    if (cb >= c_blks || row >= total_rows) {
        return;
    }

    uint slot = row >> 1u;
    uint is_up = row & 1u;
    uint t_idx = slot / p.top_k;
    uint eid = topk_ids[slot];
    uint c_off = (cb << 7u) + (lane << 2u);

    device const ushort* suh_ptr = (is_up != 0u) ? up_suh : gate_suh;
    float4 fx = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(
        x_bf16 + ulong(t_idx) * ulong(p.h_dim) + ulong(c_off)
    )));
    float4 fs = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(
        suh_ptr + ulong(eid) * ulong(p.h_dim) + ulong(c_off)
    ))));
    float4 prod = fx * fs;
    warp_fwht128_4x(lane, prod);

    *(reinterpret_cast<device float4*>(
        x_rot_f32 + ulong(row) * ulong(p.h_dim) + ulong(c_off)
    )) = prod;
}

// MoE Kernel A2: barrier-free 16-row v12 grid over ALL gate and up output tiles.
// Writes pre-WHT-128 moe_raw_f32[(slot * 2 + is_up) * inter_dim + r].
// Grid: (2 * (inter_dim / 16), t_count * top_k, 1), Threadgroup: (128, 1, 1).
kernel void moe_up_exl3_a2(
    device const float* x_rot_f32 [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const uint* gate_trellis [[buffer(2)]],
    device const uint* up_trellis [[buffer(3)]],
    device float* moe_raw_f32 [[buffer(4)]],
    constant MslExl3MoeParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint inter_tiles = p.inter_dim >> 4u;
    uint slot = tg_pos.y;
    uint total_slots = p.t_count * p.top_k;
    if (tg_pos.x >= inter_tiles * 2u || slot >= total_slots) {
        return;
    }

    uint is_up = (tg_pos.x >= inter_tiles) ? 1u : 0u;
    uint tn = (is_up != 0u) ? (tg_pos.x - inter_tiles) : tg_pos.x;
    uint eid = topk_ids[slot];
    uint row = slot * 2u + is_up;

    uint kb = (is_up != 0u) ? p.up_k_bits : p.gate_k_bits;
    uint cb = (is_up != 0u) ? p.up_cb_id : p.gate_cb_id;
    uint k_tiles = p.h_dim >> 4u;
    uint tile_words = kb << 3u;
    ulong elems_e = ulong(p.inter_dim) * ulong(p.h_dim);
    ulong tr_words_e = (elems_e * ulong(kb)) >> 5u;

    device const uint* tr_e = ((is_up != 0u) ? up_trellis : gate_trellis)
        + ulong(eid) * tr_words_e;
    device const float* x_in = x_rot_f32 + ulong(row) * ulong(p.h_dim);

    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint tk = sg_id; tk < k_tiles; tk += 4u) {
        device const float* xp = x_in + ulong(tk << 4u) + ulong(t4_x2);
        float2 xl = *(reinterpret_cast<device const float2*>(xp));
        float2 xh = *(reinterpret_cast<device const float2*>(xp + 8u));

        ulong tidx = ulong(tk) * ulong(inter_tiles) + ulong(tn);
        device const uint* tptr = tr_e + tidx * ulong(tile_words);
        half2 w[4];
        exl3_dq8_fast(tptr, lane, kb, cb, w);

        float2 w00 = float2(w[0]);
        float2 w01 = float2(w[1]);
        float2 w10 = float2(w[2]);
        float2 w11 = float2(w[3]);
        acc0 = fma(w00.x, xl.x, acc0);
        acc0 = fma(w00.y, xl.y, acc0);
        acc0 = fma(w01.x, xh.x, acc0);
        acc0 = fma(w01.y, xh.y, acc0);
        acc1 = fma(w10.x, xl.x, acc1);
        acc1 = fma(w10.y, xl.y, acc1);
        acc1 = fma(w11.x, xh.x, acc1);
        acc1 = fma(w11.y, xh.y, acc1);
    }

    acc0 += simd_shuffle_xor(acc0, ushort(1u));
    acc0 += simd_shuffle_xor(acc0, ushort(2u));
    acc1 += simd_shuffle_xor(acc1, ushort(1u));
    acc1 += simd_shuffle_xor(acc1, ushort(2u));

    threadgroup float sm[4][16];
    if (t4 == 0u) {
        sm[sg_id][g] = acc0;
        sm[sg_id][g + 8u] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        float sum = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
        moe_raw_f32[ulong(row) * ulong(p.inter_dim) + ulong(tn * 16u + tid)] = sum;
    }
}

// MoE Kernel B2 (inter_dim <= 2048): folds gate+up WHT-128+svh+GLU + down suh+WHT-128
// into the prologue, then executes a barrier-free down trellis K-loop + WHT-128+svh*rw.
// Expects down k_bits in p.gate_k_bits and down cb_id in p.gate_cb_id.
// Grid: (h_dim / 128, t_count * top_k, 1), Threadgroup: (128, 1, 1).
kernel void moe_down_combine_exl3_b2(
    device const float* moe_raw_f32 [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device const ushort* gate_svh [[buffer(3)]],
    device const ushort* up_svh [[buffer(4)]],
    device const uint* down_trellis [[buffer(5)]],
    device const ushort* down_suh [[buffer(6)]],
    device const ushort* down_svh [[buffer(7)]],
    device float* y_accum_f32 [[buffer(8)]],
    constant MslExl3MoeParams& p [[buffer(9)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row_blk = tg_pos.x;
    uint slot = tg_pos.y;
    uint r_base = row_blk << 7u;
    uint total_slots = p.t_count * p.top_k;
    if (r_base >= p.h_dim || slot >= total_slots || p.inter_dim > 2048u) {
        return;
    }

    threadgroup float tg_x_rot[2048];
    threadgroup float y_tg[128];

    uint eid = topk_ids[slot];
    float rw = topk_weights[slot];
    uint c_blks = p.inter_dim >> 7u;

    ulong g_raw_base = ulong(slot * 2u) * ulong(p.inter_dim);
    ulong u_raw_base = g_raw_base + ulong(p.inter_dim);
    ulong svh_inter_base = ulong(eid) * ulong(p.inter_dim);

    for (uint cb = sg_id; cb < c_blks; cb += 4u) {
        uint c_off = (cb << 7u) + (lane << 2u);
        float4 g_v = *(reinterpret_cast<device const float4*>(moe_raw_f32 + g_raw_base + ulong(c_off)));
        float4 u_v = *(reinterpret_cast<device const float4*>(moe_raw_f32 + u_raw_base + ulong(c_off)));
        warp_fwht128_4x(lane, g_v);
        warp_fwht128_4x(lane, u_v);

        float4 g_s = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(
            gate_svh + svh_inter_base + ulong(c_off)
        ))));
        float4 u_s = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(
            up_svh + svh_inter_base + ulong(c_off)
        ))));
        g_v *= g_s;
        u_v *= u_s;

        float4 h = float4(
            moe_act_select(g_v.x, p.act_kind) * u_v.x,
            moe_act_select(g_v.y, p.act_kind) * u_v.y,
            moe_act_select(g_v.z, p.act_kind) * u_v.z,
            moe_act_select(g_v.w, p.act_kind) * u_v.w
        );
        float4 d_s = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(
            down_suh + svh_inter_base + ulong(c_off)
        ))));
        h *= d_s;
        warp_fwht128_4x(lane, h);
        *(reinterpret_cast<threadgroup float4*>(tg_x_rot + c_off)) = h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_tiles = p.h_dim >> 4u;
    uint k_tiles = p.inter_dim >> 4u;
    uint down_kb = p.gate_k_bits;
    uint down_cb = p.gate_cb_id;
    uint tile_words = down_kb << 3u;
    ulong elems_e = ulong(p.h_dim) * ulong(p.inter_dim);
    ulong tr_words_e = (elems_e * ulong(down_kb)) >> 5u;
    device const uint* d_tr_e = down_trellis + ulong(eid) * tr_words_e;

    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;
    uint tn_local0 = sg_id << 1u;
    uint tn_local1 = tn_local0 + 1u;
    uint tn0 = row_blk * 8u + tn_local0;

    float acc00 = 0.0f;
    float acc01 = 0.0f;
    float acc10 = 0.0f;
    float acc11 = 0.0f;

    for (uint tk = 0u; tk < k_tiles; ++tk) {
        uint k_lo = (tk << 4u) + t4_x2;
        float2 xl = *(reinterpret_cast<threadgroup const float2*>(tg_x_rot + k_lo));
        float2 xh = *(reinterpret_cast<threadgroup const float2*>(tg_x_rot + k_lo + 8u));

        ulong tidx0 = ulong(tk) * ulong(n_tiles) + ulong(tn0);
        device const uint* tptr0 = d_tr_e + tidx0 * ulong(tile_words);
        device const uint* tptr1 = tptr0 + tile_words;

        half2 w[4];
        exl3_dq8_fast(tptr0, lane, down_kb, down_cb, w);
        float2 w00 = float2(w[0]);
        float2 w01 = float2(w[1]);
        float2 w10 = float2(w[2]);
        float2 w11 = float2(w[3]);
        acc00 = fma(w00.x, xl.x, acc00);
        acc00 = fma(w00.y, xl.y, acc00);
        acc00 = fma(w01.x, xh.x, acc00);
        acc00 = fma(w01.y, xh.y, acc00);
        acc01 = fma(w10.x, xl.x, acc01);
        acc01 = fma(w10.y, xl.y, acc01);
        acc01 = fma(w11.x, xh.x, acc01);
        acc01 = fma(w11.y, xh.y, acc01);

        exl3_dq8_fast(tptr1, lane, down_kb, down_cb, w);
        w00 = float2(w[0]);
        w01 = float2(w[1]);
        w10 = float2(w[2]);
        w11 = float2(w[3]);
        acc10 = fma(w00.x, xl.x, acc10);
        acc10 = fma(w00.y, xl.y, acc10);
        acc10 = fma(w01.x, xh.x, acc10);
        acc10 = fma(w01.y, xh.y, acc10);
        acc11 = fma(w10.x, xl.x, acc11);
        acc11 = fma(w10.y, xl.y, acc11);
        acc11 = fma(w11.x, xh.x, acc11);
        acc11 = fma(w11.y, xh.y, acc11);
    }

    acc00 += simd_shuffle_xor(acc00, ushort(1u));
    acc00 += simd_shuffle_xor(acc00, ushort(2u));
    acc01 += simd_shuffle_xor(acc01, ushort(1u));
    acc01 += simd_shuffle_xor(acc01, ushort(2u));
    acc10 += simd_shuffle_xor(acc10, ushort(1u));
    acc10 += simd_shuffle_xor(acc10, ushort(2u));
    acc11 += simd_shuffle_xor(acc11, ushort(1u));
    acc11 += simd_shuffle_xor(acc11, ushort(2u));

    if (t4 == 0u) {
        uint r_loc0 = (tn_local0 << 4u) + g;
        uint r_loc1 = (tn_local1 << 4u) + g;
        y_tg[r_loc0] = acc00;
        y_tg[r_loc0 + 8u] = acc01;
        y_tg[r_loc1] = acc10;
        y_tg[r_loc1 + 8u] = acc11;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id != 0u) {
        return;
    }

    uint r_glob = r_base + (lane << 2u);
    float4 yv = *(reinterpret_cast<threadgroup const float4*>(y_tg + (lane << 2u)));
    warp_fwht128_4x(lane, yv);
    float4 dsv = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(
        down_svh + ulong(eid) * ulong(p.h_dim) + ulong(r_glob)
    ))));
    yv = yv * dsv * rw;
    *(reinterpret_cast<device float4*>(
        y_accum_f32 + ulong(slot) * ulong(p.h_dim) + ulong(r_glob)
    )) = yv;
}

// Wide-expert glue fallback (when inter_dim > 2048): computes gate/up WHT+svh+GLU + down suh+WHT.
// Grid: (ceil((inter_dim / 128) / 4), t_count * top_k, 1), Threadgroup: (128, 1, 1).
kernel void exl3_moe_glu_prep_down(
    device const float* moe_raw_f32 [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const ushort* gate_svh [[buffer(2)]],
    device const ushort* up_svh [[buffer(3)]],
    device const ushort* down_suh [[buffer(4)]],
    device float* down_x_rot_f32 [[buffer(5)]],
    constant MslExl3MoeParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint c_blks = p.inter_dim >> 7u;
    uint cb = tg_pos.x * 4u + sg_id;
    uint slot = tg_pos.y;
    uint total_slots = p.t_count * p.top_k;
    if (cb >= c_blks || slot >= total_slots) {
        return;
    }

    uint eid = topk_ids[slot];
    uint c_off = (cb << 7u) + (lane << 2u);
    ulong g_raw_base = ulong(slot * 2u) * ulong(p.inter_dim);
    ulong u_raw_base = g_raw_base + ulong(p.inter_dim);
    ulong svh_inter_base = ulong(eid) * ulong(p.inter_dim);

    float4 g_v = *(reinterpret_cast<device const float4*>(moe_raw_f32 + g_raw_base + ulong(c_off)));
    float4 u_v = *(reinterpret_cast<device const float4*>(moe_raw_f32 + u_raw_base + ulong(c_off)));
    warp_fwht128_4x(lane, g_v);
    warp_fwht128_4x(lane, u_v);

    float4 g_s = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(
        gate_svh + svh_inter_base + ulong(c_off)
    ))));
    float4 u_s = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(
        up_svh + svh_inter_base + ulong(c_off)
    ))));
    g_v *= g_s;
    u_v *= u_s;

    float4 h = float4(
        moe_act_select(g_v.x, p.act_kind) * u_v.x,
        moe_act_select(g_v.y, p.act_kind) * u_v.y,
        moe_act_select(g_v.z, p.act_kind) * u_v.z,
        moe_act_select(g_v.w, p.act_kind) * u_v.w
    );
    float4 d_s = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(
        down_suh + svh_inter_base + ulong(c_off)
    ))));
    h *= d_s;
    warp_fwht128_4x(lane, h);

    *(reinterpret_cast<device float4*>(
        down_x_rot_f32 + ulong(slot) * ulong(p.inter_dim) + ulong(c_off)
    )) = h;
}

// Wide-expert barrier-free down projection reading pre-rotated down_x_rot_f32[slot, inter_dim].
// Expects down k_bits in p.gate_k_bits and down cb_id in p.gate_cb_id.
// Grid: (h_dim / 128, t_count * top_k, 1), Threadgroup: (128, 1, 1).
kernel void moe_down_combine_exl3_wide(
    device const float* down_x_rot_f32 [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device const uint* down_trellis [[buffer(3)]],
    device const ushort* down_svh [[buffer(4)]],
    device float* y_accum_f32 [[buffer(5)]],
    constant MslExl3MoeParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row_blk = tg_pos.x;
    uint slot = tg_pos.y;
    uint r_base = row_blk << 7u;
    uint total_slots = p.t_count * p.top_k;
    if (r_base >= p.h_dim || slot >= total_slots) {
        return;
    }

    uint eid = topk_ids[slot];
    float rw = topk_weights[slot];
    uint n_tiles = p.h_dim >> 4u;
    uint k_tiles = p.inter_dim >> 4u;
    uint down_kb = p.gate_k_bits;
    uint down_cb = p.gate_cb_id;
    uint tile_words = down_kb << 3u;
    ulong elems_e = ulong(p.h_dim) * ulong(p.inter_dim);
    ulong tr_words_e = (elems_e * ulong(down_kb)) >> 5u;
    device const uint* d_tr_e = down_trellis + ulong(eid) * tr_words_e;
    device const float* x_in = down_x_rot_f32 + ulong(slot) * ulong(p.inter_dim);

    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;
    uint tn_local0 = sg_id << 1u;
    uint tn_local1 = tn_local0 + 1u;
    uint tn0 = row_blk * 8u + tn_local0;

    float acc00 = 0.0f;
    float acc01 = 0.0f;
    float acc10 = 0.0f;
    float acc11 = 0.0f;

    for (uint tk = 0u; tk < k_tiles; ++tk) {
        device const float* xp = x_in + ulong(tk << 4u) + ulong(t4_x2);
        float2 xl = *(reinterpret_cast<device const float2*>(xp));
        float2 xh = *(reinterpret_cast<device const float2*>(xp + 8u));

        ulong tidx0 = ulong(tk) * ulong(n_tiles) + ulong(tn0);
        device const uint* tptr0 = d_tr_e + tidx0 * ulong(tile_words);
        device const uint* tptr1 = tptr0 + tile_words;

        half2 w[4];
        exl3_dq8_fast(tptr0, lane, down_kb, down_cb, w);
        float2 w00 = float2(w[0]);
        float2 w01 = float2(w[1]);
        float2 w10 = float2(w[2]);
        float2 w11 = float2(w[3]);
        acc00 = fma(w00.x, xl.x, acc00);
        acc00 = fma(w00.y, xl.y, acc00);
        acc00 = fma(w01.x, xh.x, acc00);
        acc00 = fma(w01.y, xh.y, acc00);
        acc01 = fma(w10.x, xl.x, acc01);
        acc01 = fma(w10.y, xl.y, acc01);
        acc01 = fma(w11.x, xh.x, acc01);
        acc01 = fma(w11.y, xh.y, acc01);

        exl3_dq8_fast(tptr1, lane, down_kb, down_cb, w);
        w00 = float2(w[0]);
        w01 = float2(w[1]);
        w10 = float2(w[2]);
        w11 = float2(w[3]);
        acc10 = fma(w00.x, xl.x, acc10);
        acc10 = fma(w00.y, xl.y, acc10);
        acc10 = fma(w01.x, xh.x, acc10);
        acc10 = fma(w01.y, xh.y, acc10);
        acc11 = fma(w10.x, xl.x, acc11);
        acc11 = fma(w10.y, xl.y, acc11);
        acc11 = fma(w11.x, xh.x, acc11);
        acc11 = fma(w11.y, xh.y, acc11);
    }

    acc00 += simd_shuffle_xor(acc00, ushort(1u));
    acc00 += simd_shuffle_xor(acc00, ushort(2u));
    acc01 += simd_shuffle_xor(acc01, ushort(1u));
    acc01 += simd_shuffle_xor(acc01, ushort(2u));
    acc10 += simd_shuffle_xor(acc10, ushort(1u));
    acc10 += simd_shuffle_xor(acc10, ushort(2u));
    acc11 += simd_shuffle_xor(acc11, ushort(1u));
    acc11 += simd_shuffle_xor(acc11, ushort(2u));

    threadgroup float y_tg[128];
    if (t4 == 0u) {
        uint r_loc0 = (tn_local0 << 4u) + g;
        uint r_loc1 = (tn_local1 << 4u) + g;
        y_tg[r_loc0] = acc00;
        y_tg[r_loc0 + 8u] = acc01;
        y_tg[r_loc1] = acc10;
        y_tg[r_loc1 + 8u] = acc11;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id != 0u) {
        return;
    }

    uint r_glob = r_base + (lane << 2u);
    float4 yv = *(reinterpret_cast<threadgroup const float4*>(y_tg + (lane << 2u)));
    warp_fwht128_4x(lane, yv);
    float4 dsv = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(
        down_svh + ulong(eid) * ulong(p.h_dim) + ulong(r_glob)
    ))));
    yv = yv * dsv * rw;
    *(reinterpret_cast<device float4*>(
        y_accum_f32 + ulong(slot) * ulong(p.h_dim) + ulong(r_glob)
    )) = yv;
}

inline void exl3_tile_fma(
    thread const half2 w[4],
    float2 xl,
    float2 xh,
    thread float& acc0,
    thread float& acc1
) {
    float2 w00 = float2(w[0]);
    float2 w01 = float2(w[1]);
    float2 w10 = float2(w[2]);
    float2 w11 = float2(w[3]);
    acc0 = fma(w00.x, xl.x, acc0);
    acc0 = fma(w00.y, xl.y, acc0);
    acc0 = fma(w01.x, xh.x, acc0);
    acc0 = fma(w01.y, xh.y, acc0);
    acc1 = fma(w10.x, xl.x, acc1);
    acc1 = fma(w10.y, xl.y, acc1);
    acc1 = fma(w11.x, xh.x, acc1);
    acc1 = fma(w11.y, xh.y, acc1);
}

// Coalesced [tn, tk] transposed-tile v12 EXL3 GEMV implementation.
// When k_splits <= 1: grid=(rows / 128, 1, 1), TG=(128, 1, 1); each simdgroup processes 2
// contiguous N-tiles, runs in-TG WHT-128 + svh + optional residual add (epilogue == 4) directly
// into out_bf16 (or out_f32 when epilogue == 1) with zero part_f32 DRAM roundtrip.
// When k_splits > 1: grid=(rows / 16, k_splits, 1), TG=(128, 1, 1); writes out_f32[ks, rows]
// for exl3_finish_wht128_svh using sequential [tn, tk] reads.
template <uint K_BITS, bool IS_MUL1>
inline void exl3_v12_gemv_coal_impl(
    device const float* x_rot_f32,
    device const uint* trellis_tn_u32,
    device const ushort* svh_f16,
    device ushort* out_bf16,
    device float* out_f32,
    device const ushort* res_bf16,
    constant MslExl3LinearParams& p,
    threadgroup float* sm,
    uint tid,
    uint2 tg_pos,
    uint sg_id,
    uint lane
) {
    uint n_tiles = p.rows >> 4u;
    uint k_tiles = p.cols >> 4u;
    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;
    constexpr uint tile_words = K_BITS << 3u;

    if (p.k_splits <= 1u) {
        uint row_blk = tg_pos.x;
        uint r_base = row_blk << 7u;
        if (r_base >= p.rows) {
            return;
        }
        uint tn0 = (row_blk << 3u) + (sg_id << 1u);
        uint tn1 = tn0 + 1u;
        bool has0 = tn0 < n_tiles;
        bool has1 = tn1 < n_tiles;
        device const uint* base0 = trellis_tn_u32 + ulong(tn0) * ulong(k_tiles) * ulong(tile_words);
        device const uint* base1 = trellis_tn_u32 + ulong(tn1) * ulong(k_tiles) * ulong(tile_words);

        float acc0_a = 0.0f, acc1_a = 0.0f;
        float acc0_b = 0.0f, acc1_b = 0.0f;
        float x_sum = 0.0f;

        for (uint tk = 0u; tk < k_tiles; ++tk) {
            device const float* xp = x_rot_f32 + ulong(tk << 4u) + ulong(t4_x2);
            float2 xl = *(reinterpret_cast<device const float2*>(xp));
            float2 xh = *(reinterpret_cast<device const float2*>(xp + 8u));
            if (IS_MUL1) {
                x_sum += (xl.x + xl.y) + (xh.x + xh.y);
            }
            ulong t_off = ulong(tk) * ulong(tile_words);
            if (has0) {
                half2 wa[4];
                exl3_dq8_dq4_tpl<K_BITS, IS_MUL1, IS_MUL1>(base0 + t_off, lane, p.cb_id, wa);
                float2 w00 = float2(wa[0]), w01 = float2(wa[1]), w10 = float2(wa[2]), w11 = float2(wa[3]);
                acc0_a = fma(w00.x, xl.x, acc0_a);
                acc0_a = fma(w00.y, xl.y, acc0_a);
                acc0_a = fma(w01.x, xh.x, acc0_a);
                acc0_a = fma(w01.y, xh.y, acc0_a);
                acc1_a = fma(w10.x, xl.x, acc1_a);
                acc1_a = fma(w10.y, xl.y, acc1_a);
                acc1_a = fma(w11.x, xh.x, acc1_a);
                acc1_a = fma(w11.y, xh.y, acc1_a);
            }
            if (has1) {
                half2 wb[4];
                exl3_dq8_dq4_tpl<K_BITS, IS_MUL1, IS_MUL1>(base1 + t_off, lane, p.cb_id, wb);
                float2 w00 = float2(wb[0]), w01 = float2(wb[1]), w10 = float2(wb[2]), w11 = float2(wb[3]);
                acc0_b = fma(w00.x, xl.x, acc0_b);
                acc0_b = fma(w00.y, xl.y, acc0_b);
                acc0_b = fma(w01.x, xh.x, acc0_b);
                acc0_b = fma(w01.y, xh.y, acc0_b);
                acc1_b = fma(w10.x, xl.x, acc1_b);
                acc1_b = fma(w10.y, xl.y, acc1_b);
                acc1_b = fma(w11.x, xh.x, acc1_b);
                acc1_b = fma(w11.y, xh.y, acc1_b);
            }
        }

        if (IS_MUL1) {
            const float mul1_a = float(as_type<half>(ushort(0x1eeeu)));
            const float mul1_b = float(as_type<half>(ushort(0xc931u)));
            float bx = mul1_b * x_sum;
            acc0_a = fma(acc0_a, mul1_a, bx);
            acc1_a = fma(acc1_a, mul1_a, bx);
            acc0_b = fma(acc0_b, mul1_a, bx);
            acc1_b = fma(acc1_b, mul1_a, bx);
        }

        for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
            acc0_a += simd_shuffle_xor(acc0_a, ushort(mask));
            acc1_a += simd_shuffle_xor(acc1_a, ushort(mask));
            acc0_b += simd_shuffle_xor(acc0_b, ushort(mask));
            acc1_b += simd_shuffle_xor(acc1_b, ushort(mask));
        }

        if (t4 == 0u) {
            uint base = sg_id << 5u;
            sm[base + g] = acc0_a;
            sm[base + g + 8u] = acc1_a;
            sm[base + g + 16u] = acc0_b;
            sm[base + g + 24u] = acc1_b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            uint r_glob = r_base + (lane << 2u);
            float4 yv = *(reinterpret_cast<threadgroup const float4*>(sm + (lane << 2u)));
            warp_fwht128_4x(lane, yv);
            float4 sv = float4(as_type<half4>(
                *(reinterpret_cast<device const ushort4*>(svh_f16 + r_glob))
            ));
            yv *= sv;
            if (p.epilogue == 1u) {
                *(reinterpret_cast<device float4*>(out_f32 + r_glob)) = yv;
            } else if (p.epilogue == 4u) {
                float4 rv = bf16x4_to_f32x4(
                    *(reinterpret_cast<device const ushort4*>(res_bf16 + r_glob))
                );
                store_bf16x4(out_bf16, r_glob, yv + rv);
            } else {
                store_bf16x4(out_bf16, r_glob, yv);
            }
        }
        return;
    }

    uint tn = tg_pos.x;
    uint ks = tg_pos.y;
    if (tn >= n_tiles || ks >= p.k_splits) {
        return;
    }
    uint tiles_per_split = (k_tiles + p.k_splits - 1u) / p.k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);
    device const uint* tn_base = trellis_tn_u32 + ulong(tn) * ulong(k_tiles) * ulong(tile_words);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float x_sum = 0.0f;
    uint tk = tk_begin + sg_id;
    for (; tk + 4u < tk_end; tk += 8u) {
        device const float* xp0 = x_rot_f32 + ulong(tk << 4u) + ulong(t4_x2);
        device const float* xp1 = x_rot_f32 + ulong((tk + 4u) << 4u) + ulong(t4_x2);
        float2 xl0 = *(reinterpret_cast<device const float2*>(xp0));
        float2 xh0 = *(reinterpret_cast<device const float2*>(xp0 + 8u));
        float2 xl1 = *(reinterpret_cast<device const float2*>(xp1));
        float2 xh1 = *(reinterpret_cast<device const float2*>(xp1 + 8u));

        half2 w0[4], w1[4];
        exl3_dq8_dq4_tpl<K_BITS, IS_MUL1, IS_MUL1>(tn_base + ulong(tk) * ulong(tile_words), lane, p.cb_id, w0);
        exl3_dq8_dq4_tpl<K_BITS, IS_MUL1, IS_MUL1>(tn_base + ulong(tk + 4u) * ulong(tile_words), lane, p.cb_id, w1);

        exl3_tile_fma(w0, xl0, xh0, acc0, acc1);
        exl3_tile_fma(w1, xl1, xh1, acc0, acc1);
        if (IS_MUL1) {
            x_sum += ((xl0.x + xl0.y) + (xh0.x + xh0.y)) + ((xl1.x + xl1.y) + (xh1.x + xh1.y));
        }
    }
    for (; tk < tk_end; tk += 4u) {
        device const float* xp = x_rot_f32 + ulong(tk << 4u) + ulong(t4_x2);
        float2 xl = *(reinterpret_cast<device const float2*>(xp));
        float2 xh = *(reinterpret_cast<device const float2*>(xp + 8u));

        device const uint* tptr = tn_base + ulong(tk) * ulong(tile_words);
        half2 w[4];
        exl3_dq8_dq4_tpl<K_BITS, IS_MUL1, IS_MUL1>(tptr, lane, p.cb_id, w);

        exl3_tile_fma(w, xl, xh, acc0, acc1);
        if (IS_MUL1) {
            x_sum += (xl.x + xl.y) + (xh.x + xh.y);
        }
    }

    if (IS_MUL1) {
        const float mul1_a = float(as_type<half>(ushort(0x1eeeu)));
        const float mul1_b = float(as_type<half>(ushort(0xc931u)));
        acc0 = fma(acc0, mul1_a, mul1_b * x_sum);
        acc1 = fma(acc1, mul1_a, mul1_b * x_sum);
    }

    acc0 += simd_shuffle_xor(acc0, ushort(1u));
    acc0 += simd_shuffle_xor(acc0, ushort(2u));
    acc1 += simd_shuffle_xor(acc1, ushort(1u));
    acc1 += simd_shuffle_xor(acc1, ushort(2u));

    if (t4 == 0u) {
        uint row_off = sg_id << 4u;
        sm[row_off + g] = acc0;
        sm[row_off + g + 8u] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        float sum = sm[tid] + sm[16u + tid] + sm[32u + tid] + sm[48u + tid];
        out_f32[ulong(ks) * ulong(p.rows) + ulong(tn * 16u + tid)] = sum;
    }
}
"#,
    );
    for k in [2u32, 3, 4, 5, 6, 8] {
        for (m, is_mul1) in [(0u32, "false"), (1u32, "true")] {
            let _ = write!(
                s,
                r#"
kernel void exl3_v12_gemv_coal_k{k}_m{m}(
    device const float* x_rot_f32 [[buffer(0)]],
    device const uint* trellis_tn_u32 [[buffer(1)]],
    device const ushort* svh_f16 [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    device const ushort* res_bf16 [[buffer(5)]],
    constant MslExl3LinearParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sm[128];
    exl3_v12_gemv_coal_impl<{k}u, {is_mul1}>(
        x_rot_f32, trellis_tn_u32, svh_f16, out_bf16, out_f32, res_bf16,
        p, sm, tid, tg_pos, sg_id, lane
    );
}}
"#
            );
        }
    }
    s.push_str(
        r#"
// Coalesced [tn, tk] generic EXL3 GEMV fallback (covers k_bits == 7u and dynamic calls).
kernel void exl3_v12_gemv_coal_generic(
    device const float* x_rot_f32 [[buffer(0)]],
    device const uint* trellis_tn_u32 [[buffer(1)]],
    device const ushort* svh_f16 [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    device const ushort* res_bf16 [[buffer(5)]],
    constant MslExl3LinearParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n_tiles = p.rows >> 4u;
    uint k_tiles = p.cols >> 4u;
    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;
    uint tile_words = p.k_bits << 3u;
    threadgroup float sm[128];

    if (p.k_splits <= 1u) {
        uint row_blk = tg_pos.x;
        uint r_base = row_blk << 7u;
        if (r_base >= p.rows) {
            return;
        }
        uint tn0 = (row_blk << 3u) + (sg_id << 1u);
        uint tn1 = tn0 + 1u;
        device const uint* base0 = trellis_tn_u32 + ulong(tn0) * ulong(k_tiles) * ulong(tile_words);
        device const uint* base1 = trellis_tn_u32 + ulong(tn1) * ulong(k_tiles) * ulong(tile_words);
        float acc0_a = 0.0f, acc1_a = 0.0f;
        float acc0_b = 0.0f, acc1_b = 0.0f;

        for (uint tk = 0u; tk < k_tiles; ++tk) {
            device const float* xp = x_rot_f32 + ulong(tk << 4u) + ulong(t4_x2);
            float2 xl = *(reinterpret_cast<device const float2*>(xp));
            float2 xh = *(reinterpret_cast<device const float2*>(xp + 8u));
            ulong t_off = ulong(tk) * ulong(tile_words);
            if (tn0 < n_tiles) {
                half2 wa[4];
                exl3_dq8_kbit(base0 + t_off, lane, p.k_bits, p.cb_id, wa);
                float2 w00 = float2(wa[0]), w01 = float2(wa[1]), w10 = float2(wa[2]), w11 = float2(wa[3]);
                acc0_a = fma(w00.x, xl.x, acc0_a);
                acc0_a = fma(w00.y, xl.y, acc0_a);
                acc0_a = fma(w01.x, xh.x, acc0_a);
                acc0_a = fma(w01.y, xh.y, acc0_a);
                acc1_a = fma(w10.x, xl.x, acc1_a);
                acc1_a = fma(w10.y, xl.y, acc1_a);
                acc1_a = fma(w11.x, xh.x, acc1_a);
                acc1_a = fma(w11.y, xh.y, acc1_a);
            }
            if (tn1 < n_tiles) {
                half2 wb[4];
                exl3_dq8_kbit(base1 + t_off, lane, p.k_bits, p.cb_id, wb);
                float2 w00 = float2(wb[0]), w01 = float2(wb[1]), w10 = float2(wb[2]), w11 = float2(wb[3]);
                acc0_b = fma(w00.x, xl.x, acc0_b);
                acc0_b = fma(w00.y, xl.y, acc0_b);
                acc0_b = fma(w01.x, xh.x, acc0_b);
                acc0_b = fma(w01.y, xh.y, acc0_b);
                acc1_b = fma(w10.x, xl.x, acc1_b);
                acc1_b = fma(w10.y, xl.y, acc1_b);
                acc1_b = fma(w11.x, xh.x, acc1_b);
                acc1_b = fma(w11.y, xh.y, acc1_b);
            }
        }
        for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
            acc0_a += simd_shuffle_xor(acc0_a, ushort(mask));
            acc1_a += simd_shuffle_xor(acc1_a, ushort(mask));
            acc0_b += simd_shuffle_xor(acc0_b, ushort(mask));
            acc1_b += simd_shuffle_xor(acc1_b, ushort(mask));
        }
        if (t4 == 0u) {
            uint base = sg_id << 5u;
            sm[base + g] = acc0_a;
            sm[base + g + 8u] = acc1_a;
            sm[base + g + 16u] = acc0_b;
            sm[base + g + 24u] = acc1_b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            uint r_glob = r_base + (lane << 2u);
            float4 yv = *(reinterpret_cast<threadgroup const float4*>(sm + (lane << 2u)));
            warp_fwht128_4x(lane, yv);
            float4 sv = float4(as_type<half4>(
                *(reinterpret_cast<device const ushort4*>(svh_f16 + r_glob))
            ));
            yv *= sv;
            if (p.epilogue == 1u) {
                *(reinterpret_cast<device float4*>(out_f32 + r_glob)) = yv;
            } else if (p.epilogue == 4u) {
                float4 rv = bf16x4_to_f32x4(
                    *(reinterpret_cast<device const ushort4*>(res_bf16 + r_glob))
                );
                store_bf16x4(out_bf16, r_glob, yv + rv);
            } else {
                store_bf16x4(out_bf16, r_glob, yv);
            }
        }
        return;
    }

    uint tn = tg_pos.x;
    uint ks = tg_pos.y;
    if (tn >= n_tiles || ks >= p.k_splits) {
        return;
    }
    uint tiles_per_split = (k_tiles + p.k_splits - 1u) / p.k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);
    device const uint* tn_base = trellis_tn_u32 + ulong(tn) * ulong(k_tiles) * ulong(tile_words);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint tk = tk_begin + sg_id; tk < tk_end; tk += 4u) {
        device const float* xp = x_rot_f32 + ulong(tk << 4u) + ulong(t4_x2);
        float2 xl = *(reinterpret_cast<device const float2*>(xp));
        float2 xh = *(reinterpret_cast<device const float2*>(xp + 8u));
        half2 w[4];
        exl3_dq8_kbit(tn_base + ulong(tk) * ulong(tile_words), lane, p.k_bits, p.cb_id, w);
        float2 w00 = float2(w[0]), w01 = float2(w[1]), w10 = float2(w[2]), w11 = float2(w[3]);
        acc0 = fma(w00.x, xl.x, acc0);
        acc0 = fma(w00.y, xl.y, acc0);
        acc0 = fma(w01.x, xh.x, acc0);
        acc0 = fma(w01.y, xh.y, acc0);
        acc1 = fma(w10.x, xl.x, acc1);
        acc1 = fma(w10.y, xl.y, acc1);
        acc1 = fma(w11.x, xh.x, acc1);
        acc1 = fma(w11.y, xh.y, acc1);
    }
    acc0 += simd_shuffle_xor(acc0, ushort(1u));
    acc0 += simd_shuffle_xor(acc0, ushort(2u));
    acc1 += simd_shuffle_xor(acc1, ushort(1u));
    acc1 += simd_shuffle_xor(acc1, ushort(2u));
    if (t4 == 0u) {
        uint row_off = sg_id << 4u;
        sm[row_off + g] = acc0;
        sm[row_off + g + 8u] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        float sum = sm[tid] + sm[16u + tid] + sm[32u + tid] + sm[48u + tid];
        out_f32[ulong(ks) * ulong(p.rows) + ulong(tn * 16u + tid)] = sum;
    }
}

// Monomorphic T=1 coalesced [tn, tk] EXL3 gated FFN implementation (zero T>1 SMEM/registers).
// When k_splits (p._pad0) <= 1: grid=(inter / 128, 1, 1), TG=(256, 1, 1) -> fused out_bf16.
// When k_splits (p._pad0) > 1: grid=(inter / 16, k_splits, 1), TG=(128, 1, 1) -> part_g/part_u
// for exl3_finish_gated_wht128_svh (`buffer(0)=gate_part_f32, buffer(1)=up_part_f32`).
template <uint K_BITS, bool IS_MUL1>
inline void exl3_gated_coal_t1_impl(
    device const float* x_gate_rot,
    device const float* x_up_rot,
    device const uint* gate_trellis_tn,
    device const uint* up_trellis_tn,
    device const ushort* gate_svh,
    device const ushort* up_svh,
    device ushort* out_bf16,
    device float* gate_part_f32,
    device float* up_part_f32,
    constant MslExl3GatedParams& p,
    threadgroup float* sm_g,
    threadgroup float* sm_u,
    uint tid,
    uint2 tg_pos,
    uint sg_id,
    uint lane
) {
    uint k_splits = max(p._pad0, 1u);
    uint n_tiles = p.inter >> 4u;
    uint k_tiles = p.cols >> 4u;
    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;
    constexpr uint tile_words = K_BITS << 3u;
    uint act_kind = (p.epilogue == 2u) ? 0u : ((p.epilogue == 3u) ? 1u : 2u);

    if (k_splits <= 1u) {
        uint row_blk = tg_pos.x;
        uint r_base = row_blk << 7u;
        if (r_base >= p.inter) {
            return;
        }
        uint tn = (row_blk << 3u) + sg_id;
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        float xg_sum = 0.0f, xu_sum = 0.0f;
        if (tn < n_tiles) {
            ulong t_stride = ulong(k_tiles) * ulong(tile_words);
            device const uint* g_base = gate_trellis_tn + ulong(tn) * t_stride;
            device const uint* u_base = up_trellis_tn + ulong(tn) * t_stride;
            uint tk = 0u;
            for (; tk + 1u < k_tiles; tk += 2u) {
                ulong x_off0 = ulong(tk << 4u) + ulong(t4_x2);
                ulong x_off1 = x_off0 + 16ul;
                float2 xgl0 = *(reinterpret_cast<device const float2*>(x_gate_rot + x_off0));
                float2 xgh0 = *(reinterpret_cast<device const float2*>(x_gate_rot + x_off0 + 8u));
                float2 xul0 = *(reinterpret_cast<device const float2*>(x_up_rot + x_off0));
                float2 xuh0 = *(reinterpret_cast<device const float2*>(x_up_rot + x_off0 + 8u));
                float2 xgl1 = *(reinterpret_cast<device const float2*>(x_gate_rot + x_off1));
                float2 xgh1 = *(reinterpret_cast<device const float2*>(x_gate_rot + x_off1 + 8u));
                float2 xul1 = *(reinterpret_cast<device const float2*>(x_up_rot + x_off1));
                float2 xuh1 = *(reinterpret_cast<device const float2*>(x_up_rot + x_off1 + 8u));

                half2 wg0[4], wg1[4], wu0[4], wu1[4];
                exl3_dq8_dq4_tpl<K_BITS, IS_MUL1, IS_MUL1>(g_base + ulong(tk) * ulong(tile_words), lane, p.gate_cb_id, wg0);
                exl3_dq8_dq4_tpl<K_BITS, IS_MUL1, IS_MUL1>(u_base + ulong(tk) * ulong(tile_words), lane, p.up_cb_id, wu0);
                exl3_dq8_dq4_tpl<K_BITS, IS_MUL1, IS_MUL1>(g_base + ulong(tk + 1u) * ulong(tile_words), lane, p.gate_cb_id, wg1);
                exl3_dq8_dq4_tpl<K_BITS, IS_MUL1, IS_MUL1>(u_base + ulong(tk + 1u) * ulong(tile_words), lane, p.up_cb_id, wu1);

                exl3_tile_fma(wg0, xgl0, xgh0, ag0, ag1);
                exl3_tile_fma(wu0, xul0, xuh0, au0, au1);
                exl3_tile_fma(wg1, xgl1, xgh1, ag0, ag1);
                exl3_tile_fma(wu1, xul1, xuh1, au0, au1);
                if (IS_MUL1) {
                    xg_sum += ((xgl0.x + xgl0.y) + (xgh0.x + xgh0.y)) + ((xgl1.x + xgl1.y) + (xgh1.x + xgh1.y));
                    xu_sum += ((xul0.x + xul0.y) + (xuh0.x + xuh0.y)) + ((xul1.x + xul1.y) + (xuh1.x + xuh1.y));
                }
            }
            for (; tk < k_tiles; ++tk) {
                ulong x_off = ulong(tk << 4u) + ulong(t4_x2);
                float2 xgl = *(reinterpret_cast<device const float2*>(x_gate_rot + x_off));
                float2 xgh = *(reinterpret_cast<device const float2*>(x_gate_rot + x_off + 8u));
                float2 xul = *(reinterpret_cast<device const float2*>(x_up_rot + x_off));
                float2 xuh = *(reinterpret_cast<device const float2*>(x_up_rot + x_off + 8u));
                half2 wg[4], wu[4];
                exl3_dq8_dq4_tpl<K_BITS, IS_MUL1, IS_MUL1>(g_base + ulong(tk) * ulong(tile_words), lane, p.gate_cb_id, wg);
                exl3_dq8_dq4_tpl<K_BITS, IS_MUL1, IS_MUL1>(u_base + ulong(tk) * ulong(tile_words), lane, p.up_cb_id, wu);
                exl3_tile_fma(wg, xgl, xgh, ag0, ag1);
                exl3_tile_fma(wu, xul, xuh, au0, au1);
                if (IS_MUL1) {
                    xg_sum += (xgl.x + xgl.y) + (xgh.x + xgh.y);
                    xu_sum += (xul.x + xul.y) + (xuh.x + xuh.y);
                }
            }
            if (IS_MUL1) {
                const float mul1_a = float(as_type<half>(ushort(0x1eeeu)));
                const float mul1_b = float(as_type<half>(ushort(0xc931u)));
                float bg = mul1_b * xg_sum;
                float bu = mul1_b * xu_sum;
                ag0 = fma(ag0, mul1_a, bg);
                ag1 = fma(ag1, mul1_a, bg);
                au0 = fma(au0, mul1_a, bu);
                au1 = fma(au1, mul1_a, bu);
            }
        }
        for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
            ag0 += simd_shuffle_xor(ag0, ushort(mask));
            ag1 += simd_shuffle_xor(ag1, ushort(mask));
            au0 += simd_shuffle_xor(au0, ushort(mask));
            au1 += simd_shuffle_xor(au1, ushort(mask));
        }
        if (t4 == 0u) {
            uint row_off = sg_id << 4u;
            sm_g[row_off + g] = ag0;
            sm_g[row_off + g + 8u] = ag1;
            sm_u[row_off + g] = au0;
            sm_u[row_off + g + 8u] = au1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            uint r_glob = r_base + (lane << 2u);
            float4 ag = *(reinterpret_cast<threadgroup const float4*>(sm_g + (lane << 2u)));
            float4 au = *(reinterpret_cast<threadgroup const float4*>(sm_u + (lane << 2u)));
            warp_fwht128_4x(lane, ag);
            warp_fwht128_4x(lane, au);
            float4 sg = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(gate_svh + r_glob))));
            float4 su = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(up_svh + r_glob))));
            ag *= sg;
            au *= su;
            float4 out_v = float4(
                moe_act_select(ag.x, act_kind) * au.x,
                moe_act_select(ag.y, act_kind) * au.y,
                moe_act_select(ag.z, act_kind) * au.z,
                moe_act_select(ag.w, act_kind) * au.w
            );
            store_bf16x4(out_bf16, r_glob, out_v);
        }
        return;
    }

    uint tn = tg_pos.x;
    uint ks = tg_pos.y;
    if (tn >= n_tiles || ks >= k_splits) {
        return;
    }
    uint tiles_per_split = (k_tiles + k_splits - 1u) / k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);
    ulong t_stride = ulong(k_tiles) * ulong(tile_words);
    device const uint* g_base = gate_trellis_tn + ulong(tn) * t_stride;
    device const uint* u_base = up_trellis_tn + ulong(tn) * t_stride;

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    float xg_sum = 0.0f, xu_sum = 0.0f;
    uint tk = tk_begin + sg_id;
    for (; tk + 4u < tk_end; tk += 8u) {
        ulong x_off0 = ulong(tk << 4u) + ulong(t4_x2);
        ulong x_off1 = ulong((tk + 4u) << 4u) + ulong(t4_x2);
        float2 xgl0 = *(reinterpret_cast<device const float2*>(x_gate_rot + x_off0));
        float2 xgh0 = *(reinterpret_cast<device const float2*>(x_gate_rot + x_off0 + 8u));
        float2 xul0 = *(reinterpret_cast<device const float2*>(x_up_rot + x_off0));
        float2 xuh0 = *(reinterpret_cast<device const float2*>(x_up_rot + x_off0 + 8u));
        float2 xgl1 = *(reinterpret_cast<device const float2*>(x_gate_rot + x_off1));
        float2 xgh1 = *(reinterpret_cast<device const float2*>(x_gate_rot + x_off1 + 8u));
        float2 xul1 = *(reinterpret_cast<device const float2*>(x_up_rot + x_off1));
        float2 xuh1 = *(reinterpret_cast<device const float2*>(x_up_rot + x_off1 + 8u));

        half2 wg0[4], wg1[4], wu0[4], wu1[4];
        exl3_dq8_dq4_tpl<K_BITS, IS_MUL1, IS_MUL1>(g_base + ulong(tk) * ulong(tile_words), lane, p.gate_cb_id, wg0);
        exl3_dq8_dq4_tpl<K_BITS, IS_MUL1, IS_MUL1>(u_base + ulong(tk) * ulong(tile_words), lane, p.up_cb_id, wu0);
        exl3_dq8_dq4_tpl<K_BITS, IS_MUL1, IS_MUL1>(g_base + ulong(tk + 4u) * ulong(tile_words), lane, p.gate_cb_id, wg1);
        exl3_dq8_dq4_tpl<K_BITS, IS_MUL1, IS_MUL1>(u_base + ulong(tk + 4u) * ulong(tile_words), lane, p.up_cb_id, wu1);

        exl3_tile_fma(wg0, xgl0, xgh0, ag0, ag1);
        exl3_tile_fma(wu0, xul0, xuh0, au0, au1);
        exl3_tile_fma(wg1, xgl1, xgh1, ag0, ag1);
        exl3_tile_fma(wu1, xul1, xuh1, au0, au1);
        if (IS_MUL1) {
            xg_sum += ((xgl0.x + xgl0.y) + (xgh0.x + xgh0.y)) + ((xgl1.x + xgl1.y) + (xgh1.x + xgh1.y));
            xu_sum += ((xul0.x + xul0.y) + (xuh0.x + xuh0.y)) + ((xul1.x + xul1.y) + (xuh1.x + xuh1.y));
        }
    }
    for (; tk < tk_end; tk += 4u) {
        ulong x_off = ulong(tk << 4u) + ulong(t4_x2);
        float2 xgl = *(reinterpret_cast<device const float2*>(x_gate_rot + x_off));
        float2 xgh = *(reinterpret_cast<device const float2*>(x_gate_rot + x_off + 8u));
        float2 xul = *(reinterpret_cast<device const float2*>(x_up_rot + x_off));
        float2 xuh = *(reinterpret_cast<device const float2*>(x_up_rot + x_off + 8u));
        half2 wg[4], wu[4];
        exl3_dq8_dq4_tpl<K_BITS, IS_MUL1, IS_MUL1>(g_base + ulong(tk) * ulong(tile_words), lane, p.gate_cb_id, wg);
        exl3_dq8_dq4_tpl<K_BITS, IS_MUL1, IS_MUL1>(u_base + ulong(tk) * ulong(tile_words), lane, p.up_cb_id, wu);
        exl3_tile_fma(wg, xgl, xgh, ag0, ag1);
        exl3_tile_fma(wu, xul, xuh, au0, au1);
        if (IS_MUL1) {
            xg_sum += (xgl.x + xgl.y) + (xgh.x + xgh.y);
            xu_sum += (xul.x + xul.y) + (xuh.x + xuh.y);
        }
    }
    if (IS_MUL1) {
        const float mul1_a = float(as_type<half>(ushort(0x1eeeu)));
        const float mul1_b = float(as_type<half>(ushort(0xc931u)));
        float bg = mul1_b * xg_sum;
        float bu = mul1_b * xu_sum;
        ag0 = fma(ag0, mul1_a, bg);
        ag1 = fma(ag1, mul1_a, bg);
        au0 = fma(au0, mul1_a, bu);
        au1 = fma(au1, mul1_a, bu);
    }
    for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
        ag0 += simd_shuffle_xor(ag0, ushort(mask));
        ag1 += simd_shuffle_xor(ag1, ushort(mask));
        au0 += simd_shuffle_xor(au0, ushort(mask));
        au1 += simd_shuffle_xor(au1, ushort(mask));
    }
    if (t4 == 0u) {
        uint row_off = sg_id << 4u;
        sm_g[row_off + g] = ag0;
        sm_g[row_off + g + 8u] = ag1;
        sm_u[row_off + g] = au0;
        sm_u[row_off + g + 8u] = au1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        float sg_sum = sm_g[tid] + sm_g[16u + tid] + sm_g[32u + tid] + sm_g[48u + tid];
        float su_sum = sm_u[tid] + sm_u[16u + tid] + sm_u[32u + tid] + sm_u[48u + tid];
        ulong dst_idx = ulong(ks) * ulong(p.inter) + ulong(tn * 16u + tid);
        gate_part_f32[dst_idx] = sg_sum;
        up_part_f32[dst_idx] = su_sum;
    }
}
"#,
    );
    for k in [2u32, 3, 4, 5, 6, 8] {
        for (m, is_mul1) in [(0u32, "false"), (1u32, "true")] {
            write!(
                s,
                r#"
kernel void exl3_gated_coal_t1_k{k}_m{m}(
    device const float* x_gate_rot [[buffer(0)]],
    device const float* x_up_rot [[buffer(1)]],
    device const uint* gate_trellis_tn [[buffer(2)]],
    device const uint* up_trellis_tn [[buffer(3)]],
    device const ushort* gate_svh [[buffer(4)]],
    device const ushort* up_svh [[buffer(5)]],
    device ushort* out_bf16 [[buffer(6)]],
    device float* gate_part_f32 [[buffer(7)]],
    device float* up_part_f32 [[buffer(8)]],
    constant MslExl3GatedParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sm_g[128];
    threadgroup float sm_u[128];
    exl3_gated_coal_t1_impl<{k}u, {is_mul1}>(
        x_gate_rot, x_up_rot, gate_trellis_tn, up_trellis_tn,
        gate_svh, up_svh, out_bf16, gate_part_f32, up_part_f32,
        p, sm_g, sm_u, tid, tg_pos, sg_id, lane
    );
}}
"#
            )
            .expect("format exl3_gated_coal_t1 kernel");
        }
    }
    s.push_str(
        r#"
// Generic T=1 coalesced [tn, tk] EXL3 gated FFN fallback (mixed k_bits / cb_id or k_bits == 7).
kernel void exl3_gated_coal_t1_generic(
    device const float* x_gate_rot [[buffer(0)]],
    device const float* x_up_rot [[buffer(1)]],
    device const uint* gate_trellis_tn [[buffer(2)]],
    device const uint* up_trellis_tn [[buffer(3)]],
    device const ushort* gate_svh [[buffer(4)]],
    device const ushort* up_svh [[buffer(5)]],
    device ushort* out_bf16 [[buffer(6)]],
    device float* gate_part_f32 [[buffer(7)]],
    device float* up_part_f32 [[buffer(8)]],
    constant MslExl3GatedParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_g[128];
    threadgroup float sm_u[128];
    uint k_splits = max(p._pad0, 1u);
    uint n_tiles = p.inter >> 4u;
    uint k_tiles = p.cols >> 4u;
    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;
    uint g_words = p.gate_k_bits << 3u;
    uint u_words = p.up_k_bits << 3u;
    uint act_kind = (p.epilogue == 2u) ? 0u : ((p.epilogue == 3u) ? 1u : 2u);

    if (k_splits <= 1u) {
        uint row_blk = tg_pos.x;
        uint r_base = row_blk << 7u;
        if (r_base >= p.inter) {
            return;
        }
        uint tn = (row_blk << 3u) + sg_id;
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        if (tn < n_tiles) {
            device const uint* g_base = gate_trellis_tn + ulong(tn) * ulong(k_tiles) * ulong(g_words);
            device const uint* u_base = up_trellis_tn + ulong(tn) * ulong(k_tiles) * ulong(u_words);
            for (uint tk = 0u; tk < k_tiles; ++tk) {
                ulong x_off = ulong(tk << 4u) + ulong(t4_x2);
                float2 xgl = *(reinterpret_cast<device const float2*>(x_gate_rot + x_off));
                float2 xgh = *(reinterpret_cast<device const float2*>(x_gate_rot + x_off + 8u));
                float2 xul = *(reinterpret_cast<device const float2*>(x_up_rot + x_off));
                float2 xuh = *(reinterpret_cast<device const float2*>(x_up_rot + x_off + 8u));
                half2 wg[4], wu[4];
                exl3_dq8_fast(g_base + ulong(tk) * ulong(g_words), lane, p.gate_k_bits, p.gate_cb_id, wg);
                exl3_dq8_fast(u_base + ulong(tk) * ulong(u_words), lane, p.up_k_bits, p.up_cb_id, wu);
                exl3_tile_fma(wg, xgl, xgh, ag0, ag1);
                exl3_tile_fma(wu, xul, xuh, au0, au1);
            }
        }
        for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
            ag0 += simd_shuffle_xor(ag0, ushort(mask));
            ag1 += simd_shuffle_xor(ag1, ushort(mask));
            au0 += simd_shuffle_xor(au0, ushort(mask));
            au1 += simd_shuffle_xor(au1, ushort(mask));
        }
        if (t4 == 0u) {
            uint row_off = sg_id << 4u;
            sm_g[row_off + g] = ag0;
            sm_g[row_off + g + 8u] = ag1;
            sm_u[row_off + g] = au0;
            sm_u[row_off + g + 8u] = au1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            uint r_glob = r_base + (lane << 2u);
            float4 ag = *(reinterpret_cast<threadgroup const float4*>(sm_g + (lane << 2u)));
            float4 au = *(reinterpret_cast<threadgroup const float4*>(sm_u + (lane << 2u)));
            warp_fwht128_4x(lane, ag);
            warp_fwht128_4x(lane, au);
            float4 sg = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(gate_svh + r_glob))));
            float4 su = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(up_svh + r_glob))));
            ag *= sg;
            au *= su;
            float4 out_v = float4(
                moe_act_select(ag.x, act_kind) * au.x,
                moe_act_select(ag.y, act_kind) * au.y,
                moe_act_select(ag.z, act_kind) * au.z,
                moe_act_select(ag.w, act_kind) * au.w
            );
            store_bf16x4(out_bf16, r_glob, out_v);
        }
        return;
    }

    uint tn = tg_pos.x;
    uint ks = tg_pos.y;
    if (tn >= n_tiles || ks >= k_splits) {
        return;
    }
    uint tiles_per_split = (k_tiles + k_splits - 1u) / k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);
    device const uint* g_base = gate_trellis_tn + ulong(tn) * ulong(k_tiles) * ulong(g_words);
    device const uint* u_base = up_trellis_tn + ulong(tn) * ulong(k_tiles) * ulong(u_words);
    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (uint tk = tk_begin + sg_id; tk < tk_end; tk += 4u) {
        ulong x_off = ulong(tk << 4u) + ulong(t4_x2);
        float2 xgl = *(reinterpret_cast<device const float2*>(x_gate_rot + x_off));
        float2 xgh = *(reinterpret_cast<device const float2*>(x_gate_rot + x_off + 8u));
        float2 xul = *(reinterpret_cast<device const float2*>(x_up_rot + x_off));
        float2 xuh = *(reinterpret_cast<device const float2*>(x_up_rot + x_off + 8u));
        half2 wg[4], wu[4];
        exl3_dq8_fast(g_base + ulong(tk) * ulong(g_words), lane, p.gate_k_bits, p.gate_cb_id, wg);
        exl3_dq8_fast(u_base + ulong(tk) * ulong(u_words), lane, p.up_k_bits, p.up_cb_id, wu);
        exl3_tile_fma(wg, xgl, xgh, ag0, ag1);
        exl3_tile_fma(wu, xul, xuh, au0, au1);
    }
    for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
        ag0 += simd_shuffle_xor(ag0, ushort(mask));
        ag1 += simd_shuffle_xor(ag1, ushort(mask));
        au0 += simd_shuffle_xor(au0, ushort(mask));
        au1 += simd_shuffle_xor(au1, ushort(mask));
    }
    if (t4 == 0u) {
        uint row_off = sg_id << 4u;
        sm_g[row_off + g] = ag0;
        sm_g[row_off + g + 8u] = ag1;
        sm_u[row_off + g] = au0;
        sm_u[row_off + g + 8u] = au1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        float sg_sum = sm_g[tid] + sm_g[16u + tid] + sm_g[32u + tid] + sm_g[48u + tid];
        float su_sum = sm_u[tid] + sm_u[16u + tid] + sm_u[32u + tid] + sm_u[48u + tid];
        ulong dst_idx = ulong(ks) * ulong(p.inter) + ulong(tn * 16u + tid);
        gate_part_f32[dst_idx] = sg_sum;
        up_part_f32[dst_idx] = su_sum;
    }
}

// Coalesced [tn, tk] fused EXL3 gated FFN (gate + up + WHT-128 + svh + GLU activation).
// Handles T=1 and T=2..16 cleanly in one kernel with zero part_f32 DRAM roundtrips.
// Grid: (inter / 128, ceil(t_count / 4), 1), Threadgroup: (256, 1, 1).
kernel void exl3_gated_coal(
    device const float* x_gate_rot [[buffer(0)]],
    device const float* x_up_rot [[buffer(1)]],
    device const uint* gate_trellis_tn [[buffer(2)]],
    device const uint* up_trellis_tn [[buffer(3)]],
    device const ushort* gate_svh [[buffer(4)]],
    device const ushort* up_svh [[buffer(5)]],
    device ushort* out_bf16 [[buffer(6)]],
    constant MslExl3GatedParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row_blk = tg_pos.x;
    uint r_base = row_blk << 7u;
    uint t_base = tg_pos.y << 2u;
    if (r_base >= p.inter || t_base >= p.t_count) {
        return;
    }

    uint n_tiles = p.inter >> 4u;
    uint k_tiles = p.cols >> 4u;
    uint tn = (row_blk << 3u) + sg_id;
    bool has_tn = tn < n_tiles;
    uint g_words = p.gate_k_bits << 3u;
    uint u_words = p.up_k_bits << 3u;
    device const uint* g_base = gate_trellis_tn + ulong(tn) * ulong(k_tiles) * ulong(g_words);
    device const uint* u_base = up_trellis_tn + ulong(tn) * ulong(k_tiles) * ulong(u_words);

    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;
    uint act_kind = (p.epilogue == 2u) ? 0u : ((p.epilogue == 3u) ? 1u : 2u);

    threadgroup float tg_g[4][128];
    threadgroup float tg_u[4][128];

    if (p.t_count == 1u) {
        float ag0 = 0.0f, ag1 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f;
        if (has_tn) {
            for (uint tk = 0u; tk < k_tiles; ++tk) {
                ulong x_off = ulong(tk << 4u) + ulong(t4_x2);
                device const float* xgp = x_gate_rot + x_off;
                device const float* xup = x_up_rot + x_off;
                float2 xgl = *(reinterpret_cast<device const float2*>(xgp));
                float2 xgh = *(reinterpret_cast<device const float2*>(xgp + 8u));
                float2 xul = *(reinterpret_cast<device const float2*>(xup));
                float2 xuh = *(reinterpret_cast<device const float2*>(xup + 8u));

                half2 wg[4], wu[4];
                exl3_dq8_fast(g_base + ulong(tk) * ulong(g_words), lane, p.gate_k_bits, p.gate_cb_id, wg);
                exl3_dq8_fast(u_base + ulong(tk) * ulong(u_words), lane, p.up_k_bits, p.up_cb_id, wu);

                float2 g00 = float2(wg[0]), g01 = float2(wg[1]), g10 = float2(wg[2]), g11 = float2(wg[3]);
                ag0 = fma(g00.x, xgl.x, ag0);
                ag0 = fma(g00.y, xgl.y, ag0);
                ag0 = fma(g01.x, xgh.x, ag0);
                ag0 = fma(g01.y, xgh.y, ag0);
                ag1 = fma(g10.x, xgl.x, ag1);
                ag1 = fma(g10.y, xgl.y, ag1);
                ag1 = fma(g11.x, xgh.x, ag1);
                ag1 = fma(g11.y, xgh.y, ag1);

                float2 u00 = float2(wu[0]), u01 = float2(wu[1]), u10 = float2(wu[2]), u11 = float2(wu[3]);
                au0 = fma(u00.x, xul.x, au0);
                au0 = fma(u00.y, xul.y, au0);
                au0 = fma(u01.x, xuh.x, au0);
                au0 = fma(u01.y, xuh.y, au0);
                au1 = fma(u10.x, xul.x, au1);
                au1 = fma(u10.y, xul.y, au1);
                au1 = fma(u11.x, xuh.x, au1);
                au1 = fma(u11.y, xuh.y, au1);
            }
        }
        for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
            ag0 += simd_shuffle_xor(ag0, ushort(mask));
            ag1 += simd_shuffle_xor(ag1, ushort(mask));
            au0 += simd_shuffle_xor(au0, ushort(mask));
            au1 += simd_shuffle_xor(au1, ushort(mask));
        }
        if (t4 == 0u) {
            uint row_off = sg_id << 4u;
            tg_g[0][row_off + g] = ag0;
            tg_g[0][row_off + g + 8u] = ag1;
            tg_u[0][row_off + g] = au0;
            tg_u[0][row_off + g + 8u] = au1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            uint r_glob = r_base + (lane << 2u);
            float4 ag = *(reinterpret_cast<threadgroup const float4*>(&tg_g[0][lane << 2u]));
            float4 au = *(reinterpret_cast<threadgroup const float4*>(&tg_u[0][lane << 2u]));
            warp_fwht128_4x(lane, ag);
            warp_fwht128_4x(lane, au);
            float4 sg = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(gate_svh + r_glob))));
            float4 su = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(up_svh + r_glob))));
            ag *= sg;
            au *= su;
            float4 out_v = float4(
                moe_act_select(ag.x, act_kind) * au.x,
                moe_act_select(ag.y, act_kind) * au.y,
                moe_act_select(ag.z, act_kind) * au.z,
                moe_act_select(ag.w, act_kind) * au.w
            );
            store_bf16x4(out_bf16, r_glob, out_v);
        }
        return;
    }

    uint nt = min(4u, p.t_count - t_base);
    threadgroup float tg_xg[16][4];
    threadgroup float tg_xu[16][4];

    float4 ag0 = float4(0.0f), ag1 = float4(0.0f);
    float4 au0 = float4(0.0f), au1 = float4(0.0f);

    for (uint tk = 0u; tk < k_tiles; ++tk) {
        if (tid < 64u) {
            uint m = tid >> 4u;
            uint k_in = tid & 15u;
            uint t_idx = t_base + m;
            float v = (t_idx < p.t_count)
                ? x_gate_rot[ulong(t_idx) * ulong(p.cols) + ulong((tk << 4u) + k_in)]
                : 0.0f;
            tg_xg[k_in][m] = v;
        } else if (tid < 128u) {
            uint lid = tid - 64u;
            uint m = lid >> 4u;
            uint k_in = lid & 15u;
            uint t_idx = t_base + m;
            float v = (t_idx < p.t_count)
                ? x_up_rot[ulong(t_idx) * ulong(p.cols) + ulong((tk << 4u) + k_in)]
                : 0.0f;
            tg_xu[k_in][m] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_tn) {
            half2 wg[4], wu[4];
            exl3_dq8_fast(g_base + ulong(tk) * ulong(g_words), lane, p.gate_k_bits, p.gate_cb_id, wg);
            exl3_dq8_fast(u_base + ulong(tk) * ulong(u_words), lane, p.up_k_bits, p.up_cb_id, wu);

            float4 xg0 = *(reinterpret_cast<threadgroup const float4*>(&tg_xg[t4_x2][0]));
            float4 xg1 = *(reinterpret_cast<threadgroup const float4*>(&tg_xg[t4_x2 + 1u][0]));
            float4 xg2 = *(reinterpret_cast<threadgroup const float4*>(&tg_xg[t4_x2 + 8u][0]));
            float4 xg3 = *(reinterpret_cast<threadgroup const float4*>(&tg_xg[t4_x2 + 9u][0]));
            float2 g00 = float2(wg[0]), g01 = float2(wg[1]), g10 = float2(wg[2]), g11 = float2(wg[3]);
            ag0 = fma(xg0, float4(g00.x), ag0);
            ag0 = fma(xg1, float4(g00.y), ag0);
            ag0 = fma(xg2, float4(g01.x), ag0);
            ag0 = fma(xg3, float4(g01.y), ag0);
            ag1 = fma(xg0, float4(g10.x), ag1);
            ag1 = fma(xg1, float4(g10.y), ag1);
            ag1 = fma(xg2, float4(g11.x), ag1);
            ag1 = fma(xg3, float4(g11.y), ag1);

            float4 xu0 = *(reinterpret_cast<threadgroup const float4*>(&tg_xu[t4_x2][0]));
            float4 xu1 = *(reinterpret_cast<threadgroup const float4*>(&tg_xu[t4_x2 + 1u][0]));
            float4 xu2 = *(reinterpret_cast<threadgroup const float4*>(&tg_xu[t4_x2 + 8u][0]));
            float4 xu3 = *(reinterpret_cast<threadgroup const float4*>(&tg_xu[t4_x2 + 9u][0]));
            float2 u00 = float2(wu[0]), u01 = float2(wu[1]), u10 = float2(wu[2]), u11 = float2(wu[3]);
            au0 = fma(xu0, float4(u00.x), au0);
            au0 = fma(xu1, float4(u00.y), au0);
            au0 = fma(xu2, float4(u01.x), au0);
            au0 = fma(xu3, float4(u01.y), au0);
            au1 = fma(xu0, float4(u10.x), au1);
            au1 = fma(xu1, float4(u10.y), au1);
            au1 = fma(xu2, float4(u11.x), au1);
            au1 = fma(xu3, float4(u11.y), au1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
        ag0 += simd_shuffle_xor(ag0, ushort(mask));
        ag1 += simd_shuffle_xor(ag1, ushort(mask));
        au0 += simd_shuffle_xor(au0, ushort(mask));
        au1 += simd_shuffle_xor(au1, ushort(mask));
    }

    if (t4 == 0u) {
        uint row_off = sg_id << 4u;
        float g0[4] = { ag0.x, ag0.y, ag0.z, ag0.w };
        float g1[4] = { ag1.x, ag1.y, ag1.z, ag1.w };
        float u0[4] = { au0.x, au0.y, au0.z, au0.w };
        float u1[4] = { au1.x, au1.y, au1.z, au1.w };
        for (uint m = 0u; m < nt; ++m) {
            tg_g[m][row_off + g] = g0[m];
            tg_g[m][row_off + g + 8u] = g1[m];
            tg_u[m][row_off + g] = u0[m];
            tg_u[m][row_off + g + 8u] = u1[m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id < nt) {
        uint t_idx = t_base + sg_id;
        uint r_glob = r_base + (lane << 2u);
        float4 ag = *(reinterpret_cast<threadgroup const float4*>(&tg_g[sg_id][lane << 2u]));
        float4 au = *(reinterpret_cast<threadgroup const float4*>(&tg_u[sg_id][lane << 2u]));
        warp_fwht128_4x(lane, ag);
        warp_fwht128_4x(lane, au);
        float4 sg = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(gate_svh + r_glob))));
        float4 su = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(up_svh + r_glob))));
        ag *= sg;
        au *= su;
        float4 out_v = float4(
            moe_act_select(ag.x, act_kind) * au.x,
            moe_act_select(ag.y, act_kind) * au.y,
            moe_act_select(ag.z, act_kind) * au.z,
            moe_act_select(ag.w, act_kind) * au.w
        );
        store_bf16x4(out_bf16, ulong(t_idx) * ulong(p.inter) + ulong(r_glob), out_v);
    }
}

// Coalesced [tn, tk] Apple Silicon simdgroup_matrix 8x8 EXL3 GEMM for T=2..16 with Split-K.
// Reads transposed-tile [tn, tk] trellis_tn_u32 and writes y_raw_f32[t_count, k_splits, rows]
// (pre-WHT-128), matching exl3_finish_wht128_svh (`part_f32[t_count, rows]` when k_splits == 1).
// Grid: (rows / 16, 1, max(p.k_splits, 1)), Threadgroup: (128, 1, 1).
kernel void exl3_mma_few_coal(
    device const float* x_rot_f32 [[buffer(0)]],
    device const uint* trellis_tn_u32 [[buffer(1)]],
    device float* y_raw_f32 [[buffer(2)]],
    constant MslExl3LinearParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tn = tg_id.x;
    uint n_tiles = p.rows >> 4u;
    uint t_n = min(p.t_count, 16u);
    if (tn >= n_tiles || t_n == 0u) {
        return;
    }

    uint k_splits = max(p.k_splits, 1u);
    uint ks = tg_id.z;
    if (ks >= k_splits) {
        return;
    }

    uint k_tiles = p.cols >> 4u;
    uint tiles_per_split = (k_tiles + k_splits - 1u) / k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);
    uint tile_words = p.k_bits << 3u;
    device const uint* tn_base = trellis_tn_u32 + ulong(tn) * ulong(k_tiles) * ulong(tile_words);

    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;
    bool two_row_tiles = t_n > 8u;

    threadgroup half tg_x[4][16][16];
    threadgroup half tg_w[4][16][16];
    threadgroup float tg_out[4][16][16];

    simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> d00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> d01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint x_stride_lim = two_row_tiles ? 1024u : 512u;
    uint x_stride_mask = two_row_tiles ? 15u : 7u;
    uint x_stride_shift = two_row_tiles ? 4u : 3u;

    for (uint tk0 = tk_begin; tk0 < tk_end; tk0 += 4u) {
        for (uint idx = tid; idx < x_stride_lim; idx += 128u) {
            uint sub_k = idx >> (4u + x_stride_shift);
            uint rem = idx & ((16u << x_stride_shift) - 1u);
            uint k_in = rem >> x_stride_shift;
            uint m = rem & x_stride_mask;
            uint tk = tk0 + sub_k;
            float v = 0.0f;
            if (tk < tk_end && m < t_n) {
                v = x_rot_f32[ulong(m) * ulong(p.cols) + ulong((tk << 4u) + k_in)];
            }
            tg_x[sub_k][k_in][m] = half(v);
        }

        uint tk = tk0 + sg_id;
        if (tk < tk_end) {
            half2 w[4];
            exl3_dq8_fast(tn_base + ulong(tk) * ulong(tile_words), lane, p.k_bits, p.cb_id, w);
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g][t4_x2])) = w[0];
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g][t4_x2 + 8u])) = w[1];
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g + 8u][t4_x2])) = w[2];
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g + 8u][t4_x2 + 8u])) = w[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tk < tk_end) {
            simdgroup_matrix<half, 8, 8> a00, a01, a10, a11, b0, b1;
            simdgroup_load(a00, &tg_w[sg_id][0][0], 16);
            simdgroup_load(a01, &tg_w[sg_id][0][8], 16);
            simdgroup_load(a10, &tg_w[sg_id][8][0], 16);
            simdgroup_load(a11, &tg_w[sg_id][8][8], 16);
            simdgroup_load(b0, &tg_x[sg_id][0][0], 16);
            simdgroup_load(b1, &tg_x[sg_id][8][0], 16);
            simdgroup_multiply_accumulate(c00, a00, b0, c00);
            simdgroup_multiply_accumulate(c00, a01, b1, c00);
            simdgroup_multiply_accumulate(c01, a10, b0, c01);
            simdgroup_multiply_accumulate(c01, a11, b1, c01);
            if (two_row_tiles) {
                simdgroup_load(b0, &tg_x[sg_id][0][8], 16);
                simdgroup_load(b1, &tg_x[sg_id][8][8], 16);
                simdgroup_multiply_accumulate(d00, a00, b0, d00);
                simdgroup_multiply_accumulate(d00, a01, b1, d00);
                simdgroup_multiply_accumulate(d01, a10, b0, d01);
                simdgroup_multiply_accumulate(d01, a11, b1, d01);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, &tg_out[sg_id][0][0], 16);
    simdgroup_store(c01, &tg_out[sg_id][8][0], 16);
    if (two_row_tiles) {
        simdgroup_store(d00, &tg_out[sg_id][0][8], 16);
        simdgroup_store(d01, &tg_out[sg_id][8][8], 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_elems = t_n << 4u;
    for (uint idx = tid; idx < out_elems; idx += 128u) {
        uint m = idx >> 4u;
        uint r = idx & 15u;
        float sum = tg_out[0][r][m] + tg_out[1][r][m] + tg_out[2][r][m] + tg_out[3][r][m];
        ulong dst_idx = (ulong(m) * ulong(k_splits) + ulong(ks)) * ulong(p.rows)
            + ulong(tn * 16u + r);
        y_raw_f32[dst_idx] = sum;
    }
}

// Fused gated finish: reduces split-K partials, runs dual WHT-128 + gate/up svh + GLU +
// down_suh + WHT-128 directly into out_down_rot_h16 (half), zero intermediate BF16 roundtrip.
// Grid: (inter / 128, t_count, 1), Threadgroup: (32, 1, 1).
kernel void exl3_finish_gated_silu_prep_down_h16(
    device const float* gate_part_f32 [[buffer(0)]],
    device const float* up_part_f32 [[buffer(1)]],
    device const ushort* gate_svh [[buffer(2)]],
    device const ushort* up_svh [[buffer(3)]],
    device const ushort* down_suh [[buffer(4)]],
    device ushort* out_down_rot_h16 [[buffer(5)]],
    constant MslExl3GatedParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row_blk = tg_pos.x;
    uint t_idx = tg_pos.y;
    uint r_base = row_blk << 7u;
    if (r_base >= p.inter || t_idx >= p.t_count) {
        return;
    }
    uint k_splits = max(p._pad0, 1u);
    uint r_glob = r_base + (lane << 2u);
    ulong base_idx = ulong(t_idx) * ulong(k_splits) * ulong(p.inter) + ulong(r_glob);
    ulong stride = ulong(p.inter);

    float4 ag = float4(0.0f);
    float4 au = float4(0.0f);
    for (uint ks = 0u; ks < k_splits; ++ks) {
        ulong off = base_idx + ulong(ks) * stride;
        ag += *(reinterpret_cast<device const float4*>(gate_part_f32 + off));
        au += *(reinterpret_cast<device const float4*>(up_part_f32 + off));
    }

    warp_fwht128_4x(lane, ag);
    warp_fwht128_4x(lane, au);
    ag *= float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(gate_svh + r_glob))));
    au *= float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(up_svh + r_glob))));

    uint act_kind = (p.epilogue == 2u) ? 0u : ((p.epilogue == 3u) ? 1u : 2u);
    float4 out_v = float4(
        moe_act_select(ag.x, act_kind) * au.x,
        moe_act_select(ag.y, act_kind) * au.y,
        moe_act_select(ag.z, act_kind) * au.z,
        moe_act_select(ag.w, act_kind) * au.w
    );
    out_v *= float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(down_suh + r_glob))));
    warp_fwht128_4x(lane, out_v);
    ulong out_off = ulong(t_idx) * ulong(p.inter) + ulong(r_glob);
    *(reinterpret_cast<device ushort4*>(out_down_rot_h16 + out_off)) =
        as_type<ushort4>(half4(clamp(out_v, -65504.0f, 65504.0f)));
}

// Gated FFN finish with hoisted mul1 x_sum + emitted 128-element down_x_rot block sums for down_proj.
kernel void exl3_finish_gated_silu_prep_down_xsum_h16(
    device const float* gate_part_f32 [[buffer(0)]],
    device const float* up_part_f32 [[buffer(1)]],
    device const ushort* gate_svh [[buffer(2)]],
    device const ushort* up_svh [[buffer(3)]],
    device const ushort* down_suh [[buffer(4)]],
    device ushort* out_down_rot_h16 [[buffer(5)]],
    constant MslExl3GatedParams& p [[buffer(6)]],
    device const ushort* xg_rot_h16 [[buffer(7)]],
    device const ushort* xu_rot_h16 [[buffer(8)]],
    device float* out_down_blk_sum_f32 [[buffer(9)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row_blk = tg_pos.x;
    uint t_idx = tg_pos.y;
    uint r_base = row_blk << 7u;
    if (r_base >= p.inter || t_idx >= p.t_count) {
        return;
    }
    uint k_splits = max(p._pad0, 1u);
    uint r_glob = r_base + (lane << 2u);
    ulong base_idx = ulong(t_idx) * ulong(k_splits) * ulong(p.inter) + ulong(r_glob);
    ulong stride = ulong(p.inter);

    float4 ag = float4(0.0f);
    float4 au = float4(0.0f);
    for (uint ks = 0u; ks < k_splits; ++ks) {
        ulong off = base_idx + ulong(ks) * stride;
        ag += *(reinterpret_cast<device const float4*>(gate_part_f32 + off));
        au += *(reinterpret_cast<device const float4*>(up_part_f32 + off));
    }

    if (p.gate_cb_id == 2u || p.up_cb_id == 2u) {
        float xgs = 0.0f;
        float xus = 0.0f;
        if (p._pad1 != 0u) {
            device const float* ps = reinterpret_cast<device const float*>(xg_rot_h16) + ulong(t_idx) * 2ul;
            xgs = ps[0];
            xus = ps[1];
        } else {
            uint n8 = p.cols >> 3u;
            device const uint4* gp = reinterpret_cast<device const uint4*>(xg_rot_h16 + ulong(t_idx) * ulong(p.cols));
            device const uint4* up = reinterpret_cast<device const uint4*>(xu_rot_h16 + ulong(t_idx) * ulong(p.cols));
            float tgs = 0.0f;
            float tus = 0.0f;
            for (uint i = lane; i < n8; i += 32u) {
                uint4 gx = gp[i];
                uint4 ux = up[i];
                float2 gs = (float2(as_type<half2>(gx.x)) + float2(as_type<half2>(gx.y)))
                          + (float2(as_type<half2>(gx.z)) + float2(as_type<half2>(gx.w)));
                float2 us = (float2(as_type<half2>(ux.x)) + float2(as_type<half2>(ux.y)))
                          + (float2(as_type<half2>(ux.z)) + float2(as_type<half2>(ux.w)));
                tgs += gs.x + gs.y;
                tus += us.x + us.y;
            }
            xgs = simd_sum(tgs);
            xus = simd_sum(tus);
        }
        float mul1_a = float(as_type<half>(ushort(0x1eeeu))) * 1024.0f;
        float mul1_b = exl3_o1_mul1_b(mul1_a);
        if (p.gate_cb_id == 2u) {
            ag = fma(ag, float4(mul1_a), float4(mul1_b * xgs));
        }
        if (p.up_cb_id == 2u) {
            au = fma(au, float4(mul1_a), float4(mul1_b * xus));
        }
    }

    warp_fwht128_4x(lane, ag);
    warp_fwht128_4x(lane, au);
    ag *= float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(gate_svh + r_glob))));
    au *= float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(up_svh + r_glob))));

    uint act_kind = (p.epilogue == 2u) ? 0u : ((p.epilogue == 3u) ? 1u : 2u);
    float4 out_v = float4(
        moe_act_select(ag.x, act_kind) * au.x,
        moe_act_select(ag.y, act_kind) * au.y,
        moe_act_select(ag.z, act_kind) * au.z,
        moe_act_select(ag.w, act_kind) * au.w
    );
    out_v *= float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(down_suh + r_glob))));
    warp_fwht128_4x(lane, out_v);
    half4 down_h = half4(clamp(out_v, -65504.0f, 65504.0f));
    ulong out_off = ulong(t_idx) * ulong(p.inter) + ulong(r_glob);
    *(reinterpret_cast<device ushort4*>(out_down_rot_h16 + out_off)) = as_type<ushort4>(down_h);

    float4 df = float4(down_h);
    float blk_sum = simd_sum((df.x + df.y) + (df.z + df.w));
    if (lane == 0u) {
        out_down_blk_sum_f32[ulong(t_idx) * ulong(p.inter >> 7u) + ulong(row_blk)] = blk_sum;
    }
}

// Round 6 8-lane streaming h16 EXL3 GEMV implementation reading x_rot_h16 (half) with O(1) zero-mean
// (w - 1.5h) half2 FMAs flushed to FP32 every 4 K-tiles (zero live w[4] arrays, zero xor(1,2) shuffles).
// k_splits <= 1: grid=(rows/128, 1, 1), TG=(128, 1, 1).
// k_splits > 1:  grid=(ceil(n_tiles/2), k_splits, 1), TG=(128, 1, 1) -> 2 N-tiles/TG reusing x 2x.
template <uint K_BITS, bool IS_MUL1>
inline void exl3_v12_gemv_coal_h16_impl(
    device const ushort* x_rot_h16,
    device const uint* trellis_tn_u32,
    device const ushort* svh_f16,
    device ushort* out_bf16,
    device float* out_f32,
    device const ushort* res_bf16,
    constant MslExl3LinearParams& p,
    threadgroup float* sm,
    uint tid,
    uint2 tg_pos,
    uint sg_id,
    uint lane
) {
    uint n_tiles = p.rows >> 4u;
    uint k_tiles = p.cols >> 4u;
    uint sub = lane >> 3u;
    uint l8 = lane & 7u;
    uint prev_lane = (lane & ~7u) | ((l8 + 7u) & 7u);
    constexpr uint tile_words = K_BITS << 3u;
    const float mul1_a = float(as_type<half>(ushort(0x1eeeu))) * 1024.0f;
    const float mul1_b = exl3_o1_mul1_b(mul1_a);

    if (p.k_splits <= 1u) {
        uint row_blk = tg_pos.x;
        uint r_base = row_blk << 7u;
        if (r_base >= p.rows) {
            return;
        }
        uint tn0 = (row_blk << 3u) + (sg_id << 1u);
        uint tn1 = tn0 + 1u;
        bool has0 = tn0 < n_tiles;
        bool has1 = tn1 < n_tiles;
        device const uint* base0 = trellis_tn_u32 + ulong(tn0) * ulong(k_tiles) * ulong(tile_words);
        device const uint* base1 = trellis_tn_u32 + ulong(tn1) * ulong(k_tiles) * ulong(tile_words);

        float acc0_a = 0.0f, acc1_a = 0.0f;
        float acc0_b = 0.0f, acc1_b = 0.0f;
        float x_sum = 0.0f;
        for (uint tk = sub; tk < k_tiles; tk += 4u) {
            device const uint4* xp = reinterpret_cast<device const uint4*>(x_rot_h16 + ulong(tk << 4u));
            uint4 x0 = xp[0];
            uint4 x1 = xp[1];
            half2 xl0 = as_type<half2>(x0.x), xl1 = as_type<half2>(x0.y), xl2 = as_type<half2>(x0.z), xl3 = as_type<half2>(x0.w);
            half2 xh0 = as_type<half2>(x1.x), xh1 = as_type<half2>(x1.y), xh2 = as_type<half2>(x1.z), xh3 = as_type<half2>(x1.w);
            if (IS_MUL1) {
                float2 xs = (float2(xl0) + float2(xl1)) + (float2(xl2) + float2(xl3))
                          + (float2(xh0) + float2(xh1)) + (float2(xh2) + float2(xh3));
                x_sum += xs.x + xs.y;
            }
            ulong t_off = ulong(tk) * ulong(tile_words);
            if (has0) {
                exl3_stream_lane8_o1_tpl<K_BITS, IS_MUL1>(
                    base0 + t_off, l8, prev_lane, p.cb_id,
                    xl0, xh0, xl1, xh1, xl2, xh2, xl3, xh3, acc0_a, acc1_a
                );
            }
            if (has1) {
                exl3_stream_lane8_o1_tpl<K_BITS, IS_MUL1>(
                    base1 + t_off, l8, prev_lane, p.cb_id,
                    xl0, xh0, xl1, xh1, xl2, xh2, xl3, xh3, acc0_b, acc1_b
                );
            }
        }
        if (IS_MUL1) {
            float bx = mul1_b * x_sum;
            acc0_a = fma(acc0_a, mul1_a, bx);
            acc1_a = fma(acc1_a, mul1_a, bx);
            acc0_b = fma(acc0_b, mul1_a, bx);
            acc1_b = fma(acc1_b, mul1_a, bx);
        }
        acc0_a += simd_shuffle_xor(acc0_a, 8u); acc0_a += simd_shuffle_xor(acc0_a, 16u);
        acc1_a += simd_shuffle_xor(acc1_a, 8u); acc1_a += simd_shuffle_xor(acc1_a, 16u);
        acc0_b += simd_shuffle_xor(acc0_b, 8u); acc0_b += simd_shuffle_xor(acc0_b, 16u);
        acc1_b += simd_shuffle_xor(acc1_b, 8u); acc1_b += simd_shuffle_xor(acc1_b, 16u);
        if (sub == 0u) {
            uint base = sg_id << 5u;
            sm[base + l8] = acc0_a;
            sm[base + l8 + 8u] = acc1_a;
            sm[base + l8 + 16u] = acc0_b;
            sm[base + l8 + 24u] = acc1_b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            uint r_glob = r_base + (lane << 2u);
            float4 yv = *(reinterpret_cast<threadgroup const float4*>(sm + (lane << 2u)));
            warp_fwht128_4x(lane, yv);
            float4 sv = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(svh_f16 + r_glob))));
            yv *= sv;
            if (p.epilogue == 1u) {
                *(reinterpret_cast<device float4*>(out_f32 + r_glob)) = yv;
            } else if (p.epilogue == 4u) {
                float4 rv = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(res_bf16 + r_glob)));
                store_bf16x4(out_bf16, r_glob, yv + rv);
            } else {
                store_bf16x4(out_bf16, r_glob, yv);
            }
        }
        return;
    }

    uint tn0 = tg_pos.x << 1u;
    uint ks = tg_pos.y;
    if (tn0 >= n_tiles || ks >= p.k_splits) {
        return;
    }
    uint tn1 = tn0 + 1u;
    bool has1 = tn1 < n_tiles;
    uint tiles_per_split = (k_tiles + p.k_splits - 1u) / p.k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);
    ulong row_words = ulong(k_tiles) * ulong(tile_words);
    device const uint* tn0_base = trellis_tn_u32 + ulong(tn0) * row_words;
    device const uint* tn1_base = trellis_tn_u32 + ulong(tn1) * row_words;

    float acc0_a = 0.0f, acc1_a = 0.0f;
    float acc0_b = 0.0f, acc1_b = 0.0f;
    float x_sum = 0.0f;
    for (uint tk = tk_begin + sg_id * 4u + sub; tk < tk_end; tk += 16u) {
        device const uint4* xp = reinterpret_cast<device const uint4*>(x_rot_h16 + ulong(tk << 4u));
        uint4 x0 = xp[0];
        uint4 x1 = xp[1];
        half2 xl0 = as_type<half2>(x0.x), xl1 = as_type<half2>(x0.y), xl2 = as_type<half2>(x0.z), xl3 = as_type<half2>(x0.w);
        half2 xh0 = as_type<half2>(x1.x), xh1 = as_type<half2>(x1.y), xh2 = as_type<half2>(x1.z), xh3 = as_type<half2>(x1.w);
        if (IS_MUL1) {
            float2 xs = (float2(xl0) + float2(xl1)) + (float2(xl2) + float2(xl3))
                      + (float2(xh0) + float2(xh1)) + (float2(xh2) + float2(xh3));
            x_sum += xs.x + xs.y;
        }
        ulong t_off = ulong(tk) * ulong(tile_words);
        exl3_stream_lane8_o1_tpl<K_BITS, IS_MUL1>(
            tn0_base + t_off, l8, prev_lane, p.cb_id,
            xl0, xh0, xl1, xh1, xl2, xh2, xl3, xh3, acc0_a, acc1_a
        );
        if (has1) {
            exl3_stream_lane8_o1_tpl<K_BITS, IS_MUL1>(
                tn1_base + t_off, l8, prev_lane, p.cb_id,
                xl0, xh0, xl1, xh1, xl2, xh2, xl3, xh3, acc0_b, acc1_b
            );
        }
    }
    if (IS_MUL1) {
        float bx = mul1_b * x_sum;
        acc0_a = fma(acc0_a, mul1_a, bx);
        acc1_a = fma(acc1_a, mul1_a, bx);
        acc0_b = fma(acc0_b, mul1_a, bx);
        acc1_b = fma(acc1_b, mul1_a, bx);
    }
    acc0_a += simd_shuffle_xor(acc0_a, 8u); acc0_a += simd_shuffle_xor(acc0_a, 16u);
    acc1_a += simd_shuffle_xor(acc1_a, 8u); acc1_a += simd_shuffle_xor(acc1_a, 16u);
    acc0_b += simd_shuffle_xor(acc0_b, 8u); acc0_b += simd_shuffle_xor(acc0_b, 16u);
    acc1_b += simd_shuffle_xor(acc1_b, 8u); acc1_b += simd_shuffle_xor(acc1_b, 16u);
    if (sub == 0u) {
        uint base = sg_id << 5u;
        sm[base + l8] = acc0_a;
        sm[base + l8 + 8u] = acc1_a;
        sm[base + l8 + 16u] = acc0_b;
        sm[base + l8 + 24u] = acc1_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        uint tn_loc = tid >> 4u;
        uint r_loc = tid & 15u;
        if (tn_loc == 0u || has1) {
            uint off = (tn_loc << 4u) + r_loc;
            float sum = sm[off] + sm[32u + off] + sm[64u + off] + sm[96u + off];
            out_f32[ulong(ks) * ulong(p.rows) + ulong((tn0 + tn_loc) * 16u + r_loc)] = sum;
        }
    }
}

// Round 6 TG=256 1-N-tile/TG winner (87.6% DRAM roof on mcg, 1024 occ on mul1):
// k_splits <= 1: grid=(rows/128, 1, 1), TG=(256, 1, 1) -> 1 SG per N-tile, 8 lanes/K-tile.
// k_splits > 1:  grid=(n_tiles, k_splits, 1), TG=(256, 1, 1) -> 1 N-tile/TG, 32 K-tiles/step.
template <uint K_BITS, bool IS_MUL1>
inline void exl3_v12_gemv_u4_1nt_impl(
    device const ushort* x_rot_h16,
    device const uint* trellis_tn_u32,
    device const ushort* svh_f16,
    device ushort* out_bf16,
    device float* out_f32,
    device const ushort* res_bf16,
    constant MslExl3LinearParams& p,
    threadgroup float* sm,
    uint tid,
    uint2 tg_pos,
    uint sg_id,
    uint lane
) {
    uint n_tiles = p.rows >> 4u;
    uint k_tiles = p.cols >> 4u;
    uint sub = lane >> 3u;
    uint l8 = lane & 7u;
    uint prev_lane = (lane & ~7u) | ((l8 + 7u) & 7u);
    constexpr uint tile_words = K_BITS << 3u;
    const float mul1_a = float(as_type<half>(ushort(0x1eeeu))) * 1024.0f;
    const float mul1_b = exl3_o1_mul1_b(mul1_a);

    if (p.k_splits <= 1u) {
        uint row_blk = tg_pos.x;
        uint r_base = row_blk << 7u;
        if (r_base >= p.rows) {
            return;
        }
        uint tn = (row_blk << 3u) + sg_id;
        float a_lo = 0.0f, a_hi = 0.0f, x_sum = 0.0f;
        if (tn < n_tiles) {
            device const uint* row_base = trellis_tn_u32 + ulong(tn) * ulong(k_tiles) * ulong(tile_words);
            for (uint tk = sub; tk < k_tiles; tk += 4u) {
                device const uint4* xp = reinterpret_cast<device const uint4*>(x_rot_h16 + ulong(tk << 4u));
                uint4 x0 = xp[0];
                uint4 x1 = xp[1];
                half2 xl0 = as_type<half2>(x0.x), xl1 = as_type<half2>(x0.y), xl2 = as_type<half2>(x0.z), xl3 = as_type<half2>(x0.w);
                half2 xh0 = as_type<half2>(x1.x), xh1 = as_type<half2>(x1.y), xh2 = as_type<half2>(x1.z), xh3 = as_type<half2>(x1.w);
                if (IS_MUL1) {
                    float2 xs = (float2(xl0) + float2(xl1)) + (float2(xl2) + float2(xl3))
                              + (float2(xh0) + float2(xh1)) + (float2(xh2) + float2(xh3));
                    x_sum += xs.x + xs.y;
                }
                exl3_stream_lane8_o1_tpl<K_BITS, IS_MUL1>(
                    row_base + ulong(tk) * ulong(tile_words), l8, prev_lane, p.cb_id,
                    xl0, xh0, xl1, xh1, xl2, xh2, xl3, xh3, a_lo, a_hi
                );
            }
            if (IS_MUL1) {
                float bx = mul1_b * x_sum;
                a_lo = fma(a_lo, mul1_a, bx);
                a_hi = fma(a_hi, mul1_a, bx);
            }
            a_lo += simd_shuffle_xor(a_lo, 8u); a_lo += simd_shuffle_xor(a_lo, 16u);
            a_hi += simd_shuffle_xor(a_hi, 8u); a_hi += simd_shuffle_xor(a_hi, 16u);
        }
        if (sub == 0u) {
            sm[(sg_id << 4u) + l8] = a_lo;
            sm[(sg_id << 4u) + l8 + 8u] = a_hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            uint r_glob = r_base + (lane << 2u);
            float4 yv = *(reinterpret_cast<threadgroup const float4*>(sm + (lane << 2u)));
            warp_fwht128_4x(lane, yv);
            float4 sv = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(svh_f16 + r_glob))));
            yv *= sv;
            if (p.epilogue == 1u) {
                *(reinterpret_cast<device float4*>(out_f32 + r_glob)) = yv;
            } else if (p.epilogue == 4u) {
                float4 rv = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(res_bf16 + r_glob)));
                store_bf16x4(out_bf16, r_glob, yv + rv);
            } else {
                store_bf16x4(out_bf16, r_glob, yv);
            }
        }
        return;
    }

    uint tn = tg_pos.x;
    uint ks = tg_pos.y;
    if (tn >= n_tiles || ks >= p.k_splits) {
        return;
    }
    uint tiles_per_split = (k_tiles + p.k_splits - 1u) / p.k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);
    device const uint* row_base = trellis_tn_u32 + ulong(tn) * ulong(k_tiles) * ulong(tile_words);

    float a_lo = 0.0f, a_hi = 0.0f, x_sum = 0.0f;
    for (uint tk = tk_begin + sg_id * 4u + sub; tk < tk_end; tk += 32u) {
        device const uint4* xp = reinterpret_cast<device const uint4*>(x_rot_h16 + ulong(tk << 4u));
        uint4 x0 = xp[0];
        uint4 x1 = xp[1];
        half2 xl0 = as_type<half2>(x0.x), xl1 = as_type<half2>(x0.y), xl2 = as_type<half2>(x0.z), xl3 = as_type<half2>(x0.w);
        half2 xh0 = as_type<half2>(x1.x), xh1 = as_type<half2>(x1.y), xh2 = as_type<half2>(x1.z), xh3 = as_type<half2>(x1.w);
        if (IS_MUL1) {
            float2 xs = (float2(xl0) + float2(xl1)) + (float2(xl2) + float2(xl3))
                      + (float2(xh0) + float2(xh1)) + (float2(xh2) + float2(xh3));
            x_sum += xs.x + xs.y;
        }
        exl3_stream_lane8_o1_tpl<K_BITS, IS_MUL1>(
            row_base + ulong(tk) * ulong(tile_words), l8, prev_lane, p.cb_id,
            xl0, xh0, xl1, xh1, xl2, xh2, xl3, xh3, a_lo, a_hi
        );
    }
    if (IS_MUL1) {
        float bx = mul1_b * x_sum;
        a_lo = fma(a_lo, mul1_a, bx);
        a_hi = fma(a_hi, mul1_a, bx);
    }
    a_lo += simd_shuffle_xor(a_lo, 8u); a_lo += simd_shuffle_xor(a_lo, 16u);
    a_hi += simd_shuffle_xor(a_hi, 8u); a_hi += simd_shuffle_xor(a_hi, 16u);
    if (sub == 0u) {
        sm[(sg_id << 4u) + l8] = a_lo;
        sm[(sg_id << 4u) + l8 + 8u] = a_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        float tot = sm[tid] + sm[16u + tid] + sm[32u + tid] + sm[48u + tid]
                  + sm[64u + tid] + sm[80u + tid] + sm[96u + tid] + sm[112u + tid];
        out_f32[ulong(ks) * ulong(p.rows) + ulong(tn * 16u + tid)] = tot;
    }
}
template <uint K_BITS>
inline void exl3_v12_gemv_1nt_128_nox_impl(
    device const ushort* x_rot_h16,
    device const uint* trellis_tn_u32,
    device float* out_f32,
    constant MslExl3LinearParams& p,
    threadgroup float* sm,
    uint tid,
    uint2 tg_pos,
    uint sg_id,
    uint lane
) {
    uint n_tiles = p.rows >> 4u;
    uint k_tiles = p.cols >> 4u;
    uint tn = tg_pos.x;
    uint ks = tg_pos.y;
    if (tn >= n_tiles || ks >= p.k_splits) {
        return;
    }
    uint sub = lane >> 3u;
    uint l8 = lane & 7u;
    uint prev_lane = (lane & ~7u) | ((l8 + 7u) & 7u);
    constexpr uint tile_words = K_BITS << 3u;
    uint tiles_per_split = (k_tiles + p.k_splits - 1u) / p.k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);
    device const uint* row_base = trellis_tn_u32 + ulong(tn) * ulong(k_tiles) * ulong(tile_words);

    float a_lo = 0.0f;
    float a_hi = 0.0f;
    for (uint tk = tk_begin + sg_id * 4u + sub; tk < tk_end; tk += 16u) {
        device const uint4* xp = reinterpret_cast<device const uint4*>(x_rot_h16 + ulong(tk << 4u));
        uint4 x0 = xp[0];
        uint4 x1 = xp[1];
        half2 xl0 = as_type<half2>(x0.x), xl1 = as_type<half2>(x0.y), xl2 = as_type<half2>(x0.z), xl3 = as_type<half2>(x0.w);
        half2 xh0 = as_type<half2>(x1.x), xh1 = as_type<half2>(x1.y), xh2 = as_type<half2>(x1.z), xh3 = as_type<half2>(x1.w);
        exl3_stream_lane8_o1_tpl<K_BITS, true>(
            row_base + ulong(tk) * ulong(tile_words), l8, prev_lane, p.cb_id,
            xl0, xh0, xl1, xh1, xl2, xh2, xl3, xh3, a_lo, a_hi
        );
    }
    a_lo += simd_shuffle_xor(a_lo, 8u);
    a_lo += simd_shuffle_xor(a_lo, 16u);
    a_hi += simd_shuffle_xor(a_hi, 8u);
    a_hi += simd_shuffle_xor(a_hi, 16u);
    if (sub == 0u) {
        sm[(sg_id << 4u) + l8] = a_lo;
        sm[(sg_id << 4u) + l8 + 8u] = a_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        float tot = sm[tid] + sm[16u + tid] + sm[32u + tid] + sm[48u + tid];
        out_f32[ulong(ks) * ulong(p.rows) + ulong(tn * 16u + tid)] = tot;
    }
}

template <uint K_BITS>
inline void exl3_gated_pk_nox_impl(
    device const ushort* x_gate_rot_h16,
    device const ushort* x_up_rot_h16,
    device const uint* gate_up_trellis_tn,
    device float* gate_part_f32,
    device float* up_part_f32,
    constant MslExl3GatedParams& p,
    threadgroup float* sm_g,
    threadgroup float* sm_u,
    uint tid,
    uint2 tg_pos,
    uint sg_id,
    uint lane
) {
    uint k_splits = max(p._pad0, 1u);
    uint n_tiles = p.inter >> 4u;
    uint k_tiles = p.cols >> 4u;
    uint tn = tg_pos.x;
    uint ks = tg_pos.y;
    if (tn >= n_tiles || ks >= k_splits) {
        return;
    }
    uint sub = lane >> 3u;
    uint l8 = lane & 7u;
    uint prev_lane = (lane & ~7u) | ((l8 + 7u) & 7u);
    constexpr uint tile_words = K_BITS << 3u;
    constexpr uint pair_words = tile_words << 1u;
    uint tiles_per_split = (k_tiles + k_splits - 1u) / k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);
    device const uint* row_base = gate_up_trellis_tn + ulong(tn) * ulong(k_tiles) * ulong(pair_words);

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (uint tk = tk_begin + sg_id * 4u + sub; tk < tk_end; tk += 16u) {
        device const uint4* xg4 = reinterpret_cast<device const uint4*>(x_gate_rot_h16 + ulong(tk << 4u));
        device const uint4* xu4 = reinterpret_cast<device const uint4*>(x_up_rot_h16 + ulong(tk << 4u));
        uint4 gx0 = xg4[0], gx1 = xg4[1];
        uint4 ux0 = xu4[0], ux1 = xu4[1];
        half2 xgl0 = as_type<half2>(gx0.x), xgl1 = as_type<half2>(gx0.y), xgl2 = as_type<half2>(gx0.z), xgl3 = as_type<half2>(gx0.w);
        half2 xgh0 = as_type<half2>(gx1.x), xgh1 = as_type<half2>(gx1.y), xgh2 = as_type<half2>(gx1.z), xgh3 = as_type<half2>(gx1.w);
        half2 xul0 = as_type<half2>(ux0.x), xul1 = as_type<half2>(ux0.y), xul2 = as_type<half2>(ux0.z), xul3 = as_type<half2>(ux0.w);
        half2 xuh0 = as_type<half2>(ux1.x), xuh1 = as_type<half2>(ux1.y), xuh2 = as_type<half2>(ux1.z), xuh3 = as_type<half2>(ux1.w);
        device const uint* tp = row_base + ulong(tk) * ulong(pair_words);
        if (K_BITS == 4u) {
            uint4 vg = *(reinterpret_cast<device const uint4*>(tp + (l8 << 2u)));
            uint prev_g = simd_shuffle(vg.w, ushort(prev_lane));
            half2 cg0 = half2(0.0h), cg1 = half2(0.0h);
            exl3_stream_word4_mul1_pk(vg.x, prev_g, xgl0, xgh0, cg0, cg1);
            exl3_stream_word4_mul1_pk(vg.y, vg.x, xgl1, xgh1, cg0, cg1);
            ag0 += float(cg0.x) + float(cg0.y);
            ag1 += float(cg1.x) + float(cg1.y);
            half2 cg2 = half2(0.0h), cg3 = half2(0.0h);
            exl3_stream_word4_mul1_pk(vg.z, vg.y, xgl2, xgh2, cg2, cg3);
            exl3_stream_word4_mul1_pk(vg.w, vg.z, xgl3, xgh3, cg2, cg3);
            ag0 += float(cg2.x) + float(cg2.y);
            ag1 += float(cg3.x) + float(cg3.y);

            uint4 vu = *(reinterpret_cast<device const uint4*>(tp + tile_words + (l8 << 2u)));
            uint prev_u = simd_shuffle(vu.w, ushort(prev_lane));
            half2 cu0 = half2(0.0h), cu1 = half2(0.0h);
            exl3_stream_word4_mul1_pk(vu.x, prev_u, xul0, xuh0, cu0, cu1);
            exl3_stream_word4_mul1_pk(vu.y, vu.x, xul1, xuh1, cu0, cu1);
            au0 += float(cu0.x) + float(cu0.y);
            au1 += float(cu1.x) + float(cu1.y);
            half2 cu2 = half2(0.0h), cu3 = half2(0.0h);
            exl3_stream_word4_mul1_pk(vu.z, vu.y, xul2, xuh2, cu2, cu3);
            exl3_stream_word4_mul1_pk(vu.w, vu.z, xul3, xuh3, cu2, cu3);
            au0 += float(cu2.x) + float(cu2.y);
            au1 += float(cu3.x) + float(cu3.y);
        } else {
            exl3_stream_lane8_o1_tpl<K_BITS, true>(
                tp, l8, prev_lane, p.gate_cb_id,
                xgl0, xgh0, xgl1, xgh1, xgl2, xgh2, xgl3, xgh3, ag0, ag1
            );
            exl3_stream_lane8_o1_tpl<K_BITS, true>(
                tp + tile_words, l8, prev_lane, p.up_cb_id,
                xul0, xuh0, xul1, xuh1, xul2, xuh2, xul3, xuh3, au0, au1
            );
        }
    }
    ag0 += simd_shuffle_xor(ag0, 8u); ag0 += simd_shuffle_xor(ag0, 16u);
    ag1 += simd_shuffle_xor(ag1, 8u); ag1 += simd_shuffle_xor(ag1, 16u);
    au0 += simd_shuffle_xor(au0, 8u); au0 += simd_shuffle_xor(au0, 16u);
    au1 += simd_shuffle_xor(au1, 8u); au1 += simd_shuffle_xor(au1, 16u);
    if (sub == 0u) {
        uint row_off = sg_id << 4u;
        sm_g[row_off + l8] = ag0;
        sm_g[row_off + l8 + 8u] = ag1;
        sm_u[row_off + l8] = au0;
        sm_u[row_off + l8 + 8u] = au1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        float sg_s = sm_g[tid] + sm_g[16u + tid] + sm_g[32u + tid] + sm_g[48u + tid];
        float su_s = sm_u[tid] + sm_u[16u + tid] + sm_u[32u + tid] + sm_u[48u + tid];
        ulong dst_idx = ulong(ks) * ulong(p.inter) + ulong(tn * 16u + tid);
        gate_part_f32[dst_idx] = sg_s;
        up_part_f32[dst_idx] = su_s;
    }
}
"#,
    );
    for k in [2u32, 3, 4, 5, 6, 8] {
        for (m, is_mul1) in [(0u32, "false"), (1u32, "true")] {
            write!(
                s,
                r#"
kernel void exl3_v12_gemv_coal_h16_k{k}_m{m}(
    device const ushort* x_rot_h16 [[buffer(0)]],
    device const uint* trellis_tn_u32 [[buffer(1)]],
    device const ushort* svh_f16 [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    device const ushort* res_bf16 [[buffer(5)]],
    constant MslExl3LinearParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sm[128];
    exl3_v12_gemv_coal_h16_impl<{k}u, {is_mul1}>(
        x_rot_h16, trellis_tn_u32, svh_f16, out_bf16, out_f32, res_bf16,
        p, sm, tid, tg_pos, sg_id, lane
    );
}}

kernel void exl3_v12_gemv_u4_1nt_k{k}_m{m}(
    device const ushort* x_rot_h16 [[buffer(0)]],
    device const uint* trellis_tn_u32 [[buffer(1)]],
    device const ushort* svh_f16 [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    device const ushort* res_bf16 [[buffer(5)]],
    constant MslExl3LinearParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sm[128];
    exl3_v12_gemv_u4_1nt_impl<{k}u, {is_mul1}>(
        x_rot_h16, trellis_tn_u32, svh_f16, out_bf16, out_f32, res_bf16,
        p, sm, tid, tg_pos, sg_id, lane
    );
}}
"#
            )
            .expect("format exl3_v12_gemv_coal_h16 kernel");
        }
        write!(
            s,
            r#"
kernel void exl3_v12_gemv_1nt_128_nox_k{k}(
    device const ushort* x_rot_h16 [[buffer(0)]],
    device const uint* trellis_tn_u32 [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant MslExl3LinearParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sm[64];
    exl3_v12_gemv_1nt_128_nox_impl<{k}u>(
        x_rot_h16, trellis_tn_u32, out_f32, p, sm, tid, tg_pos, sg_id, lane
    );
}}

kernel void exl3_gated_pk_nox_k{k}(
    device const ushort* x_gate_rot_h16 [[buffer(0)]],
    device const ushort* x_up_rot_h16 [[buffer(1)]],
    device const uint* gate_up_trellis_tn [[buffer(2)]],
    device float* gate_part_f32 [[buffer(3)]],
    device float* up_part_f32 [[buffer(4)]],
    constant MslExl3GatedParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sm_g[64];
    threadgroup float sm_u[64];
    exl3_gated_pk_nox_impl<{k}u>(
        x_gate_rot_h16, x_up_rot_h16, gate_up_trellis_tn,
        gate_part_f32, up_part_f32, p, sm_g, sm_u, tid, tg_pos, sg_id, lane
    );
}}
"#
        )
        .expect("format exl3_v12_gemv_1nt_128_nox kernel");
    }
    s.push_str(
        r#"
// Generic h16 EXL3 GEMV fallback (covers k_bits == 7u and dynamic calls).
kernel void exl3_v12_gemv_coal_h16_generic(
    device const ushort* x_rot_h16 [[buffer(0)]],
    device const uint* trellis_tn_u32 [[buffer(1)]],
    device const ushort* svh_f16 [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    device const ushort* res_bf16 [[buffer(5)]],
    constant MslExl3LinearParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n_tiles = p.rows >> 4u;
    uint k_tiles = p.cols >> 4u;
    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;
    uint tile_words = p.k_bits << 3u;
    threadgroup float sm[128];

    if (p.k_splits <= 1u) {
        uint row_blk = tg_pos.x;
        uint r_base = row_blk << 7u;
        if (r_base >= p.rows) {
            return;
        }
        uint tn0 = (row_blk << 3u) + (sg_id << 1u);
        uint tn1 = tn0 + 1u;
        device const uint* base0 = trellis_tn_u32 + ulong(tn0) * ulong(k_tiles) * ulong(tile_words);
        device const uint* base1 = trellis_tn_u32 + ulong(tn1) * ulong(k_tiles) * ulong(tile_words);
        float acc0_a = 0.0f, acc1_a = 0.0f, acc0_b = 0.0f, acc1_b = 0.0f;
        for (uint tk = 0u; tk < k_tiles; ++tk) {
            device const ushort* xp = x_rot_h16 + ulong(tk << 4u) + ulong(t4_x2);
            half2 xl = *(reinterpret_cast<device const half2*>(xp));
            half2 xh = *(reinterpret_cast<device const half2*>(xp + 8u));
            ulong t_off = ulong(tk) * ulong(tile_words);
            if (tn0 < n_tiles) {
                half2 wa[4];
                exl3_dq8_kbit(base0 + t_off, lane, p.k_bits, p.cb_id, wa);
                half2 c0 = half2(0.0h), c1 = half2(0.0h);
                exl3_tile_fma_h2(wa, xl, xh, c0, c1);
                acc0_a += float(c0.x) + float(c0.y);
                acc1_a += float(c1.x) + float(c1.y);
            }
            if (tn1 < n_tiles) {
                half2 wb[4];
                exl3_dq8_kbit(base1 + t_off, lane, p.k_bits, p.cb_id, wb);
                half2 c0 = half2(0.0h), c1 = half2(0.0h);
                exl3_tile_fma_h2(wb, xl, xh, c0, c1);
                acc0_b += float(c0.x) + float(c0.y);
                acc1_b += float(c1.x) + float(c1.y);
            }
        }
        for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
            acc0_a += simd_shuffle_xor(acc0_a, ushort(mask));
            acc1_a += simd_shuffle_xor(acc1_a, ushort(mask));
            acc0_b += simd_shuffle_xor(acc0_b, ushort(mask));
            acc1_b += simd_shuffle_xor(acc1_b, ushort(mask));
        }
        if (t4 == 0u) {
            uint base = sg_id << 5u;
            sm[base + g] = acc0_a;
            sm[base + g + 8u] = acc1_a;
            sm[base + g + 16u] = acc0_b;
            sm[base + g + 24u] = acc1_b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            uint r_glob = r_base + (lane << 2u);
            float4 yv = *(reinterpret_cast<threadgroup const float4*>(sm + (lane << 2u)));
            warp_fwht128_4x(lane, yv);
            yv *= float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(svh_f16 + r_glob))));
            if (p.epilogue == 1u) {
                *(reinterpret_cast<device float4*>(out_f32 + r_glob)) = yv;
            } else if (p.epilogue == 4u) {
                float4 rv = bf16x4_to_f32x4(*(reinterpret_cast<device const ushort4*>(res_bf16 + r_glob)));
                store_bf16x4(out_bf16, r_glob, yv + rv);
            } else {
                store_bf16x4(out_bf16, r_glob, yv);
            }
        }
        return;
    }

    uint tn0 = tg_pos.x << 1u;
    uint ks = tg_pos.y;
    if (tn0 >= n_tiles || ks >= p.k_splits) {
        return;
    }
    uint tn1 = tn0 + 1u;
    bool has1 = tn1 < n_tiles;
    uint tiles_per_split = (k_tiles + p.k_splits - 1u) / p.k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);
    ulong row_words = ulong(k_tiles) * ulong(tile_words);
    device const uint* tn0_base = trellis_tn_u32 + ulong(tn0) * row_words;
    device const uint* tn1_base = trellis_tn_u32 + ulong(tn1) * row_words;
    float acc0_a = 0.0f, acc1_a = 0.0f, acc0_b = 0.0f, acc1_b = 0.0f;
    for (uint tk = tk_begin + sg_id; tk < tk_end; tk += 4u) {
        device const ushort* xp = x_rot_h16 + ulong(tk << 4u) + ulong(t4_x2);
        half2 xl = *(reinterpret_cast<device const half2*>(xp));
        half2 xh = *(reinterpret_cast<device const half2*>(xp + 8u));
        half2 wa[4];
        exl3_dq8_kbit(tn0_base + ulong(tk) * ulong(tile_words), lane, p.k_bits, p.cb_id, wa);
        half2 ca0 = half2(0.0h), ca1 = half2(0.0h);
        exl3_tile_fma_h2(wa, xl, xh, ca0, ca1);
        acc0_a += float(ca0.x) + float(ca0.y);
        acc1_a += float(ca1.x) + float(ca1.y);
        if (has1) {
            half2 wb[4];
            exl3_dq8_kbit(tn1_base + ulong(tk) * ulong(tile_words), lane, p.k_bits, p.cb_id, wb);
            half2 cb0 = half2(0.0h), cb1 = half2(0.0h);
            exl3_tile_fma_h2(wb, xl, xh, cb0, cb1);
            acc0_b += float(cb0.x) + float(cb0.y);
            acc1_b += float(cb1.x) + float(cb1.y);
        }
    }
    for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
        acc0_a += simd_shuffle_xor(acc0_a, ushort(mask));
        acc1_a += simd_shuffle_xor(acc1_a, ushort(mask));
        acc0_b += simd_shuffle_xor(acc0_b, ushort(mask));
        acc1_b += simd_shuffle_xor(acc1_b, ushort(mask));
    }
    if (t4 == 0u) {
        uint base = sg_id << 5u;
        sm[base + g] = acc0_a;
        sm[base + g + 8u] = acc1_a;
        sm[base + g + 16u] = acc0_b;
        sm[base + g + 24u] = acc1_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        uint tn_loc = tid >> 4u;
        uint r_loc = tid & 15u;
        if (tn_loc == 0u || has1) {
            uint off = (tn_loc << 4u) + r_loc;
            float sum = sm[off] + sm[32u + off] + sm[64u + off] + sm[96u + off];
            out_f32[ulong(ks) * ulong(p.rows) + ulong((tn0 + tn_loc) * 16u + r_loc)] = sum;
        }
    }
}

// Round 6 8-lane streaming T=1 interleaved [tn, tk, 2] gate+up implementation with x_rot_h16 + O(1)
// zero-mean (w - 1.5h) half2 FMAs (0 live w[4] arrays, 0 xor(1,2)).
// p._pad0 <= 1: grid=(inter/128, 1, 1), TG=(256, 1, 1). If p._pad1 != 0, also fuses down_suh +
// WHT-128 directly into out_bf16 (as down_x_rot_h16 half4); else writes BF16 SiLU/GeLU(g)*u.
// p._pad0 > 1 (coal_t1_interleaved): grid=(inter/16, k_splits, 1), TG=(128, 1, 1).
// p._pad0 > 1 (gated_u4_1nt):        grid=(inter/16, k_splits, 1), TG=(256, 1, 1) -> Round 6 winner.
template <uint K_BITS, bool IS_MUL1, uint SPLIT_SG>
inline void exl3_gated_coal_t1_interleaved_tpl(
    device const ushort* x_gate_rot_h16,
    device const ushort* x_up_rot_h16,
    device const uint* gate_up_trellis_tn,
    device const ushort* gate_svh,
    device const ushort* up_svh,
    device const ushort* down_suh,
    device ushort* out_bf16,
    device float* gate_part_f32,
    device float* up_part_f32,
    constant MslExl3GatedParams& p,
    threadgroup float* sm_g,
    threadgroup float* sm_u,
    uint tid,
    uint2 tg_pos,
    uint sg_id,
    uint lane
) {
    uint k_splits = max(p._pad0, 1u);
    uint n_tiles = p.inter >> 4u;
    uint k_tiles = p.cols >> 4u;
    uint sub = lane >> 3u;
    uint l8 = lane & 7u;
    uint prev_lane = (lane & ~7u) | ((l8 + 7u) & 7u);
    constexpr uint tile_words = K_BITS << 3u;
    constexpr uint pair_words = tile_words << 1u;
    uint act_kind = (p.epilogue == 2u) ? 0u : ((p.epilogue == 3u) ? 1u : 2u);
    const float mul1_a = float(as_type<half>(ushort(0x1eeeu))) * 1024.0f;
    const float mul1_b = exl3_o1_mul1_b(mul1_a);

    if (k_splits <= 1u) {
        uint row_blk = tg_pos.x;
        uint r_base = row_blk << 7u;
        if (r_base >= p.inter) {
            return;
        }
        uint tn = (row_blk << 3u) + sg_id;
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        float xg_sum = 0.0f, xu_sum = 0.0f;
        if (tn < n_tiles) {
            device const uint* row_base = gate_up_trellis_tn + ulong(tn) * ulong(k_tiles) * ulong(pair_words);
            for (uint tk = sub; tk < k_tiles; tk += 4u) {
                device const uint4* xg4 = reinterpret_cast<device const uint4*>(x_gate_rot_h16 + ulong(tk << 4u));
                device const uint4* xu4 = reinterpret_cast<device const uint4*>(x_up_rot_h16 + ulong(tk << 4u));
                uint4 gx0 = xg4[0], gx1 = xg4[1];
                uint4 ux0 = xu4[0], ux1 = xu4[1];
                half2 xgl0 = as_type<half2>(gx0.x), xgl1 = as_type<half2>(gx0.y), xgl2 = as_type<half2>(gx0.z), xgl3 = as_type<half2>(gx0.w);
                half2 xgh0 = as_type<half2>(gx1.x), xgh1 = as_type<half2>(gx1.y), xgh2 = as_type<half2>(gx1.z), xgh3 = as_type<half2>(gx1.w);
                half2 xul0 = as_type<half2>(ux0.x), xul1 = as_type<half2>(ux0.y), xul2 = as_type<half2>(ux0.z), xul3 = as_type<half2>(ux0.w);
                half2 xuh0 = as_type<half2>(ux1.x), xuh1 = as_type<half2>(ux1.y), xuh2 = as_type<half2>(ux1.z), xuh3 = as_type<half2>(ux1.w);
                if (IS_MUL1) {
                    float2 xgs = (float2(xgl0) + float2(xgl1)) + (float2(xgl2) + float2(xgl3))
                               + (float2(xgh0) + float2(xgh1)) + (float2(xgh2) + float2(xgh3));
                    float2 xus = (float2(xul0) + float2(xul1)) + (float2(xul2) + float2(xul3))
                               + (float2(xuh0) + float2(xuh1)) + (float2(xuh2) + float2(xuh3));
                    xg_sum += xgs.x + xgs.y;
                    xu_sum += xus.x + xus.y;
                }
                device const uint* tp = row_base + ulong(tk) * ulong(pair_words);
                exl3_stream_lane8_o1_tpl<K_BITS, IS_MUL1>(
                    tp, l8, prev_lane, p.gate_cb_id,
                    xgl0, xgh0, xgl1, xgh1, xgl2, xgh2, xgl3, xgh3, ag0, ag1
                );
                exl3_stream_lane8_o1_tpl<K_BITS, IS_MUL1>(
                    tp + tile_words, l8, prev_lane, p.up_cb_id,
                    xul0, xuh0, xul1, xuh1, xul2, xuh2, xul3, xuh3, au0, au1
                );
            }
            if (IS_MUL1) {
                float bg = mul1_b * xg_sum;
                float bu = mul1_b * xu_sum;
                ag0 = fma(ag0, mul1_a, bg);
                ag1 = fma(ag1, mul1_a, bg);
                au0 = fma(au0, mul1_a, bu);
                au1 = fma(au1, mul1_a, bu);
            }
        }
        ag0 += simd_shuffle_xor(ag0, 8u); ag0 += simd_shuffle_xor(ag0, 16u);
        ag1 += simd_shuffle_xor(ag1, 8u); ag1 += simd_shuffle_xor(ag1, 16u);
        au0 += simd_shuffle_xor(au0, 8u); au0 += simd_shuffle_xor(au0, 16u);
        au1 += simd_shuffle_xor(au1, 8u); au1 += simd_shuffle_xor(au1, 16u);
        if (sub == 0u) {
            uint row_off = sg_id << 4u;
            sm_g[row_off + l8] = ag0;
            sm_g[row_off + l8 + 8u] = ag1;
            sm_u[row_off + l8] = au0;
            sm_u[row_off + l8 + 8u] = au1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            uint r_glob = r_base + (lane << 2u);
            float4 ag = *(reinterpret_cast<threadgroup const float4*>(sm_g + (lane << 2u)));
            float4 au = *(reinterpret_cast<threadgroup const float4*>(sm_u + (lane << 2u)));
            warp_fwht128_4x(lane, ag);
            warp_fwht128_4x(lane, au);
            ag *= float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(gate_svh + r_glob))));
            au *= float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(up_svh + r_glob))));
            float4 out_v = float4(
                moe_act_select(ag.x, act_kind) * au.x,
                moe_act_select(ag.y, act_kind) * au.y,
                moe_act_select(ag.z, act_kind) * au.z,
                moe_act_select(ag.w, act_kind) * au.w
            );
            if (p._pad1 != 0u) {
                out_v *= float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(down_suh + r_glob))));
                warp_fwht128_4x(lane, out_v);
                *(reinterpret_cast<device ushort4*>(out_bf16 + r_glob)) =
                    as_type<ushort4>(half4(clamp(out_v, -65504.0f, 65504.0f)));
            } else {
                store_bf16x4(out_bf16, r_glob, out_v);
            }
        }
        return;
    }

    uint tn = tg_pos.x;
    uint ks = tg_pos.y;
    if (tn >= n_tiles || ks >= k_splits) {
        return;
    }
    uint tiles_per_split = (k_tiles + k_splits - 1u) / k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);
    device const uint* row_base = gate_up_trellis_tn + ulong(tn) * ulong(k_tiles) * ulong(pair_words);

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    float xg_sum = 0.0f, xu_sum = 0.0f;
    constexpr uint stride_k = SPLIT_SG << 2u;
    for (uint tk = tk_begin + sg_id * 4u + sub; tk < tk_end; tk += stride_k) {
        device const uint4* xg4 = reinterpret_cast<device const uint4*>(x_gate_rot_h16 + ulong(tk << 4u));
        device const uint4* xu4 = reinterpret_cast<device const uint4*>(x_up_rot_h16 + ulong(tk << 4u));
        uint4 gx0 = xg4[0], gx1 = xg4[1];
        uint4 ux0 = xu4[0], ux1 = xu4[1];
        half2 xgl0 = as_type<half2>(gx0.x), xgl1 = as_type<half2>(gx0.y), xgl2 = as_type<half2>(gx0.z), xgl3 = as_type<half2>(gx0.w);
        half2 xgh0 = as_type<half2>(gx1.x), xgh1 = as_type<half2>(gx1.y), xgh2 = as_type<half2>(gx1.z), xgh3 = as_type<half2>(gx1.w);
        half2 xul0 = as_type<half2>(ux0.x), xul1 = as_type<half2>(ux0.y), xul2 = as_type<half2>(ux0.z), xul3 = as_type<half2>(ux0.w);
        half2 xuh0 = as_type<half2>(ux1.x), xuh1 = as_type<half2>(ux1.y), xuh2 = as_type<half2>(ux1.z), xuh3 = as_type<half2>(ux1.w);
        if (IS_MUL1) {
            float2 xgs = (float2(xgl0) + float2(xgl1)) + (float2(xgl2) + float2(xgl3))
                       + (float2(xgh0) + float2(xgh1)) + (float2(xgh2) + float2(xgh3));
            float2 xus = (float2(xul0) + float2(xul1)) + (float2(xul2) + float2(xul3))
                       + (float2(xuh0) + float2(xuh1)) + (float2(xuh2) + float2(xuh3));
            xg_sum += xgs.x + xgs.y;
            xu_sum += xus.x + xus.y;
        }
        device const uint* tp = row_base + ulong(tk) * ulong(pair_words);
        exl3_stream_lane8_o1_tpl<K_BITS, IS_MUL1>(
            tp, l8, prev_lane, p.gate_cb_id,
            xgl0, xgh0, xgl1, xgh1, xgl2, xgh2, xgl3, xgh3, ag0, ag1
        );
        exl3_stream_lane8_o1_tpl<K_BITS, IS_MUL1>(
            tp + tile_words, l8, prev_lane, p.up_cb_id,
            xul0, xuh0, xul1, xuh1, xul2, xuh2, xul3, xuh3, au0, au1
        );
    }
    if (IS_MUL1) {
        float bg = mul1_b * xg_sum;
        float bu = mul1_b * xu_sum;
        ag0 = fma(ag0, mul1_a, bg);
        ag1 = fma(ag1, mul1_a, bg);
        au0 = fma(au0, mul1_a, bu);
        au1 = fma(au1, mul1_a, bu);
    }
    ag0 += simd_shuffle_xor(ag0, 8u); ag0 += simd_shuffle_xor(ag0, 16u);
    ag1 += simd_shuffle_xor(ag1, 8u); ag1 += simd_shuffle_xor(ag1, 16u);
    au0 += simd_shuffle_xor(au0, 8u); au0 += simd_shuffle_xor(au0, 16u);
    au1 += simd_shuffle_xor(au1, 8u); au1 += simd_shuffle_xor(au1, 16u);
    if (sub == 0u) {
        uint row_off = sg_id << 4u;
        sm_g[row_off + l8] = ag0;
        sm_g[row_off + l8 + 8u] = ag1;
        sm_u[row_off + l8] = au0;
        sm_u[row_off + l8 + 8u] = au1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        float sg_sum = 0.0f;
        float su_sum = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < SPLIT_SG; ++s) {
            sg_sum += sm_g[(s << 4u) + tid];
            su_sum += sm_u[(s << 4u) + tid];
        }
        ulong dst_idx = ulong(ks) * ulong(p.inter) + ulong(tn * 16u + tid);
        gate_part_f32[dst_idx] = sg_sum;
        up_part_f32[dst_idx] = su_sum;
    }
}
"#,
    );
    for k in [2u32, 3, 4, 5, 6, 8] {
        for (m, is_mul1) in [(0u32, "false"), (1u32, "true")] {
            write!(
                s,
                r#"
kernel void exl3_gated_coal_t1_interleaved_k{k}_m{m}(
    device const ushort* x_gate_rot_h16 [[buffer(0)]],
    device const ushort* x_up_rot_h16 [[buffer(1)]],
    device const uint* gate_up_trellis_tn [[buffer(2)]],
    device const ushort* gate_svh [[buffer(3)]],
    device const ushort* up_svh [[buffer(4)]],
    device const ushort* down_suh [[buffer(5)]],
    device ushort* out_bf16 [[buffer(6)]],
    device float* gate_part_f32 [[buffer(7)]],
    device float* up_part_f32 [[buffer(8)]],
    constant MslExl3GatedParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sm_g[128];
    threadgroup float sm_u[128];
    exl3_gated_coal_t1_interleaved_tpl<{k}u, {is_mul1}, 4u>(
        x_gate_rot_h16, x_up_rot_h16, gate_up_trellis_tn, gate_svh, up_svh,
        down_suh, out_bf16, gate_part_f32, up_part_f32,
        p, sm_g, sm_u, tid, tg_pos, sg_id, lane
    );
}}

kernel void exl3_gated_u4_1nt_k{k}_m{m}(
    device const ushort* x_gate_rot_h16 [[buffer(0)]],
    device const ushort* x_up_rot_h16 [[buffer(1)]],
    device const uint* gate_up_trellis_tn [[buffer(2)]],
    device const ushort* gate_svh [[buffer(3)]],
    device const ushort* up_svh [[buffer(4)]],
    device const ushort* down_suh [[buffer(5)]],
    device ushort* out_bf16 [[buffer(6)]],
    device float* gate_part_f32 [[buffer(7)]],
    device float* up_part_f32 [[buffer(8)]],
    constant MslExl3GatedParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sm_g[128];
    threadgroup float sm_u[128];
    exl3_gated_coal_t1_interleaved_tpl<{k}u, {is_mul1}, 8u>(
        x_gate_rot_h16, x_up_rot_h16, gate_up_trellis_tn, gate_svh, up_svh,
        down_suh, out_bf16, gate_part_f32, up_part_f32,
        p, sm_g, sm_u, tid, tg_pos, sg_id, lane
    );
}}
"#
            )
            .expect("format exl3_gated_coal_t1_interleaved kernel");
        }
    }
    s.push_str(
        r#"
// Multi-token T=2..16 coalesced [tn, tk] MMA reading x_rot_h16 with O(1) 0x3C00u mul1 decode.
// Grid: (rows / 16, 1, max(p.k_splits, 1)), Threadgroup: (128, 1, 1).
kernel void exl3_mma_few_coal_h16(
    device const ushort* x_rot_h16 [[buffer(0)]],
    device const uint* trellis_tn_u32 [[buffer(1)]],
    device float* y_raw_f32 [[buffer(2)]],
    constant MslExl3LinearParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tn = tg_id.x;
    uint n_tiles = p.rows >> 4u;
    uint t_n = min(p.t_count, 16u);
    if (tn >= n_tiles || t_n == 0u) {
        return;
    }
    uint k_splits = max(p.k_splits, 1u);
    uint ks = tg_id.z;
    if (ks >= k_splits) {
        return;
    }
    uint k_tiles = p.cols >> 4u;
    uint tiles_per_split = (k_tiles + k_splits - 1u) / k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);
    uint tile_words = p.k_bits << 3u;
    device const uint* tn_base = trellis_tn_u32 + ulong(tn) * ulong(k_tiles) * ulong(tile_words);

    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;
    bool two_row_tiles = t_n > 8u;
    bool is_mul1 = p.cb_id == 2u;

    threadgroup half tg_x[4][16][16];
    threadgroup half tg_w[4][16][16];
    threadgroup float tg_out[4][16][16];

    simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> d00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> d01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint my_m = tid & 15u;
    float my_x_sum = 0.0f;

    for (uint tk0 = tk_begin; tk0 < tk_end; tk0 += 4u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint sub_k = idx >> 8u;
            uint rem = idx & 255u;
            uint k_in = rem >> 4u;
            uint tk = tk0 + sub_k;
            half vh = half(0.0h);
            if (tk < tk_end && my_m < t_n) {
                vh = as_type<half>(x_rot_h16[ulong(my_m) * ulong(p.cols) + ulong((tk << 4u) + k_in)]);
                if (is_mul1) {
                    my_x_sum += float(vh);
                }
            }
            tg_x[sub_k][k_in][my_m] = vh;
        }
        uint tk = tk0 + sg_id;
        if (tk < tk_end) {
            half2 w[4];
            exl3_dq8_o1_fast(tn_base + ulong(tk) * ulong(tile_words), lane, p.k_bits, p.cb_id, w);
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g][t4_x2])) = w[0];
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g][t4_x2 + 8u])) = w[1];
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g + 8u][t4_x2])) = w[2];
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g + 8u][t4_x2 + 8u])) = w[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tk < tk_end) {
            simdgroup_matrix<half, 8, 8> a00, a01, a10, a11, b0, b1;
            simdgroup_load(a00, &tg_w[sg_id][0][0], 16);
            simdgroup_load(a01, &tg_w[sg_id][0][8], 16);
            simdgroup_load(a10, &tg_w[sg_id][8][0], 16);
            simdgroup_load(a11, &tg_w[sg_id][8][8], 16);
            simdgroup_load(b0, &tg_x[sg_id][0][0], 16);
            simdgroup_load(b1, &tg_x[sg_id][8][0], 16);
            simdgroup_multiply_accumulate(c00, a00, b0, c00);
            simdgroup_multiply_accumulate(c00, a01, b1, c00);
            simdgroup_multiply_accumulate(c01, a10, b0, c01);
            simdgroup_multiply_accumulate(c01, a11, b1, c01);
            if (two_row_tiles) {
                simdgroup_load(b0, &tg_x[sg_id][0][8], 16);
                simdgroup_load(b1, &tg_x[sg_id][8][8], 16);
                simdgroup_multiply_accumulate(d00, a00, b0, d00);
                simdgroup_multiply_accumulate(d00, a01, b1, d00);
                simdgroup_multiply_accumulate(d01, a10, b0, d01);
                simdgroup_multiply_accumulate(d01, a11, b1, d01);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* x_sums = reinterpret_cast<threadgroup float*>(&tg_x[0][0][0]);
    if (is_mul1) {
        x_sums[((tid >> 4u) << 4u) + my_m] = my_x_sum;
    }
    simdgroup_store(c00, &tg_out[sg_id][0][0], 16);
    simdgroup_store(c01, &tg_out[sg_id][8][0], 16);
    if (two_row_tiles) {
        simdgroup_store(d00, &tg_out[sg_id][0][8], 16);
        simdgroup_store(d01, &tg_out[sg_id][8][8], 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_mul1 && tid < t_n) {
        float tot_x = 0.0f;
        for (uint k8 = 0u; k8 < 8u; ++k8) {
            tot_x += x_sums[(k8 << 4u) + tid];
        }
        x_sums[tid] = tot_x;
    }
    if (is_mul1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float mul1_a = float(as_type<half>(ushort(0x1eeeu))) * 1024.0f;
    const float mul1_b = exl3_o1_mul1_b(mul1_a);
    uint out_elems = t_n << 4u;
    for (uint idx = tid; idx < out_elems; idx += 128u) {
        uint m = idx >> 4u;
        uint r = idx & 15u;
        float sum = tg_out[0][r][m] + tg_out[1][r][m] + tg_out[2][r][m] + tg_out[3][r][m];
        if (is_mul1) {
            sum = fma(sum, mul1_a, mul1_b * x_sums[m]);
        }
        ulong dst_idx = (ulong(m) * ulong(k_splits) + ulong(ks)) * ulong(p.rows) + ulong(tn * 16u + r);
        y_raw_f32[dst_idx] = sum;
    }
}

// Multi-token T=2..16 interleaved [tn, tk, 2] gate+up MMA reading x_rot_h16 with O(1) 0x3C00u mul1.
// Writes gate_part_f32 and up_part_f32 in [t_count, k_splits, inter] layout for
// exl3_finish_gated_silu_prep_down_h16 or exl3_finish_gated_wht128_svh.
// Grid: (inter / 16, 1, max(p._pad0, 1)), Threadgroup: (128, 1, 1).
kernel void exl3_gated_coal_interleaved_mt(
    device const ushort* x_gate_rot_h16 [[buffer(0)]],
    device const ushort* x_up_rot_h16 [[buffer(1)]],
    device const uint* gate_up_trellis_tn [[buffer(2)]],
    device float* gate_part_f32 [[buffer(3)]],
    device float* up_part_f32 [[buffer(4)]],
    constant MslExl3GatedParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tn = tg_id.x;
    uint n_tiles = p.inter >> 4u;
    uint t_n = min(p.t_count, 16u);
    uint k_splits = max(p._pad0, 1u);
    uint ks = tg_id.z;
    if (tn >= n_tiles || t_n == 0u || ks >= k_splits) {
        return;
    }

    uint k_tiles = p.cols >> 4u;
    uint tiles_per_split = (k_tiles + k_splits - 1u) / k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);
    uint tile_words = p.gate_k_bits << 3u;
    uint pair_words = tile_words << 1u;
    device const uint* row_base = gate_up_trellis_tn + ulong(tn) * ulong(k_tiles) * ulong(pair_words);

    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;
    bool two_row_tiles = t_n > 8u;
    bool g_mul1 = p.gate_cb_id == 2u;
    bool u_mul1 = p.up_cb_id == 2u;

    threadgroup half tg_xg[4][16][16];
    threadgroup half tg_xu[4][16][16];
    threadgroup half tg_w[4][16][16];
    threadgroup float tg_og[4][16][16];
    threadgroup float tg_ou[4][16][16];

    simdgroup_matrix<float, 8, 8> g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint my_m = tid & 15u;
    float my_xg_sum = 0.0f;
    float my_xu_sum = 0.0f;

    for (uint tk0 = tk_begin; tk0 < tk_end; tk0 += 4u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint sub_k = idx >> 8u;
            uint rem = idx & 255u;
            uint k_in = rem >> 4u;
            uint tk = tk0 + sub_k;
            half vg = half(0.0h), vu = half(0.0h);
            if (tk < tk_end && my_m < t_n) {
                ulong x_off = ulong(my_m) * ulong(p.cols) + ulong((tk << 4u) + k_in);
                vg = as_type<half>(x_gate_rot_h16[x_off]);
                vu = as_type<half>(x_up_rot_h16[x_off]);
                if (g_mul1) { my_xg_sum += float(vg); }
                if (u_mul1) { my_xu_sum += float(vu); }
            }
            tg_xg[sub_k][k_in][my_m] = vg;
            tg_xu[sub_k][k_in][my_m] = vu;
        }
        uint tk = tk0 + sg_id;
        if (tk < tk_end) {
            half2 wg[4];
            exl3_dq8_o1_fast(row_base + ulong(tk) * ulong(pair_words), lane, p.gate_k_bits, p.gate_cb_id, wg);
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g][t4_x2])) = wg[0];
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g][t4_x2 + 8u])) = wg[1];
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g + 8u][t4_x2])) = wg[2];
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g + 8u][t4_x2 + 8u])) = wg[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tk < tk_end) {
            simdgroup_matrix<half, 8, 8> a00, a01, a10, a11, b0, b1;
            simdgroup_load(a00, &tg_w[sg_id][0][0], 16);
            simdgroup_load(a01, &tg_w[sg_id][0][8], 16);
            simdgroup_load(a10, &tg_w[sg_id][8][0], 16);
            simdgroup_load(a11, &tg_w[sg_id][8][8], 16);
            simdgroup_load(b0, &tg_xg[sg_id][0][0], 16);
            simdgroup_load(b1, &tg_xg[sg_id][8][0], 16);
            simdgroup_multiply_accumulate(g00, a00, b0, g00);
            simdgroup_multiply_accumulate(g00, a01, b1, g00);
            simdgroup_multiply_accumulate(g01, a10, b0, g01);
            simdgroup_multiply_accumulate(g01, a11, b1, g01);
            if (two_row_tiles) {
                simdgroup_load(b0, &tg_xg[sg_id][0][8], 16);
                simdgroup_load(b1, &tg_xg[sg_id][8][8], 16);
                simdgroup_multiply_accumulate(g10, a00, b0, g10);
                simdgroup_multiply_accumulate(g10, a01, b1, g10);
                simdgroup_multiply_accumulate(g11, a10, b0, g11);
                simdgroup_multiply_accumulate(g11, a11, b1, g11);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tk < tk_end) {
            half2 wu[4];
            exl3_dq8_o1_fast(row_base + ulong(tk) * ulong(pair_words) + ulong(tile_words), lane, p.up_k_bits, p.up_cb_id, wu);
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g][t4_x2])) = wu[0];
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g][t4_x2 + 8u])) = wu[1];
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g + 8u][t4_x2])) = wu[2];
            *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g + 8u][t4_x2 + 8u])) = wu[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tk < tk_end) {
            simdgroup_matrix<half, 8, 8> a00, a01, a10, a11, b0, b1;
            simdgroup_load(a00, &tg_w[sg_id][0][0], 16);
            simdgroup_load(a01, &tg_w[sg_id][0][8], 16);
            simdgroup_load(a10, &tg_w[sg_id][8][0], 16);
            simdgroup_load(a11, &tg_w[sg_id][8][8], 16);
            simdgroup_load(b0, &tg_xu[sg_id][0][0], 16);
            simdgroup_load(b1, &tg_xu[sg_id][8][0], 16);
            simdgroup_multiply_accumulate(u00, a00, b0, u00);
            simdgroup_multiply_accumulate(u00, a01, b1, u00);
            simdgroup_multiply_accumulate(u01, a10, b0, u01);
            simdgroup_multiply_accumulate(u01, a11, b1, u01);
            if (two_row_tiles) {
                simdgroup_load(b0, &tg_xu[sg_id][0][8], 16);
                simdgroup_load(b1, &tg_xu[sg_id][8][8], 16);
                simdgroup_multiply_accumulate(u10, a00, b0, u10);
                simdgroup_multiply_accumulate(u10, a01, b1, u10);
                simdgroup_multiply_accumulate(u11, a10, b0, u11);
                simdgroup_multiply_accumulate(u11, a11, b1, u11);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* xg_sums = reinterpret_cast<threadgroup float*>(&tg_xg[0][0][0]);
    threadgroup float* xu_sums = reinterpret_cast<threadgroup float*>(&tg_xu[0][0][0]);
    if (g_mul1) { xg_sums[((tid >> 4u) << 4u) + my_m] = my_xg_sum; }
    if (u_mul1) { xu_sums[((tid >> 4u) << 4u) + my_m] = my_xu_sum; }
    simdgroup_store(g00, &tg_og[sg_id][0][0], 16);
    simdgroup_store(g01, &tg_og[sg_id][8][0], 16);
    simdgroup_store(u00, &tg_ou[sg_id][0][0], 16);
    simdgroup_store(u01, &tg_ou[sg_id][8][0], 16);
    if (two_row_tiles) {
        simdgroup_store(g10, &tg_og[sg_id][0][8], 16);
        simdgroup_store(g11, &tg_og[sg_id][8][8], 16);
        simdgroup_store(u10, &tg_ou[sg_id][0][8], 16);
        simdgroup_store(u11, &tg_ou[sg_id][8][8], 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((g_mul1 || u_mul1) && tid < t_n) {
        float txg = 0.0f, txu = 0.0f;
        for (uint k8 = 0u; k8 < 8u; ++k8) {
            uint off = (k8 << 4u) + tid;
            if (g_mul1) { txg += xg_sums[off]; }
            if (u_mul1) { txu += xu_sums[off]; }
        }
        if (g_mul1) { xg_sums[tid] = txg; }
        if (u_mul1) { xu_sums[tid] = txu; }
    }
    if (g_mul1 || u_mul1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float mul1_a = float(as_type<half>(ushort(0x1eeeu))) * 1024.0f;
    const float mul1_b = exl3_o1_mul1_b(mul1_a);
    uint out_elems = t_n << 4u;
    for (uint idx = tid; idx < out_elems; idx += 128u) {
        uint m = idx >> 4u;
        uint r = idx & 15u;
        float gs = tg_og[0][r][m] + tg_og[1][r][m] + tg_og[2][r][m] + tg_og[3][r][m];
        float us = tg_ou[0][r][m] + tg_ou[1][r][m] + tg_ou[2][r][m] + tg_ou[3][r][m];
        if (g_mul1) { gs = fma(gs, mul1_a, mul1_b * xg_sums[m]); }
        if (u_mul1) { us = fma(us, mul1_a, mul1_b * xu_sums[m]); }
        ulong dst_idx = (ulong(m) * ulong(k_splits) + ulong(ks)) * ulong(p.inter) + ulong(tn * 16u + r);
        gate_part_f32[dst_idx] = gs;
        up_part_f32[dst_idx] = us;
    }
}

// Batched register-only nox GEMM (t=2..8 -> 2 N-tiles/TG, zero x_sum / zero xm[] pointer array).
// Out layout matches Stage-2 finish: part_f32[((m * k_splits + ks) * rows) + row].
template <uint K_BITS, bool IS_MUL1, uint CHUNK_T>
inline void exl3_v12_gemm_2nt_nox_tpl(
    device const ushort* x_rot_h16,
    device const uint* trellis_tn_u32,
    device float* y_raw_f32,
    constant MslExl3LinearParams& p,
    threadgroup float* sm,
    uint tid,
    uint3 tg_pos,
    uint sg_id,
    uint lane
) {
    uint n_tiles = p.rows >> 4u;
    uint tn0 = tg_pos.x << 1u;
    uint ks = tg_pos.z;
    uint k_splits = max(p.k_splits, 1u);
    uint t_n = min(p.t_count, CHUNK_T);
    if (tn0 >= n_tiles || ks >= k_splits || t_n == 0u) {
        return;
    }
    uint tn1 = tn0 + 1u;
    bool has1 = tn1 < n_tiles;
    uint k_tiles = p.cols >> 4u;
    uint tiles_per_split = (k_tiles + k_splits - 1u) / k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);
    constexpr uint tile_words = K_BITS << 3u;
    ulong row_words = ulong(k_tiles) * ulong(tile_words);
    device const uint* b0 = trellis_tn_u32 + ulong(tn0) * row_words;
    device const uint* b1 = trellis_tn_u32 + ulong(has1 ? tn1 : tn0) * row_words;

    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    ulong cols_u = ulong(p.cols);
    device const ushort* x_base = x_rot_h16 + ulong(t4 << 1u);
    float a0[CHUNK_T], a1[CHUNK_T], b0a[CHUNK_T], b1a[CHUNK_T];
    for (uint m = 0u; m < CHUNK_T; ++m) {
        a0[m] = 0.0f; a1[m] = 0.0f; b0a[m] = 0.0f; b1a[m] = 0.0f;
    }

    for (uint tk = tk_begin + sg_id; tk < tk_end; tk += 4u) {
        ulong t_off = ulong(tk) * ulong(tile_words);
        half2 wa[4], wb[4];
        exl3_dq8_dq4_o1_tpl<K_BITS, IS_MUL1>(b0 + t_off, lane, p.cb_id, wa);
        exl3_dq8_dq4_o1_tpl<K_BITS, IS_MUL1>(b1 + t_off, lane, p.cb_id, wb);
        device const ushort* xp = x_base + ulong(tk << 4u);
        #pragma unroll
        for (uint m = 0u; m < CHUNK_T; ++m) {
            uint mm = min(m, t_n - 1u);
            device const ushort* xm = xp + ulong(mm) * cols_u;
            half2 xl = *(reinterpret_cast<device const half2*>(xm));
            half2 xh = *(reinterpret_cast<device const half2*>(xm + 8u));
            exl3_tile_accum1_h16<IS_MUL1>(wa, xl, xh, a0[m], a1[m]);
            exl3_tile_accum1_h16<IS_MUL1>(wb, xl, xh, b0a[m], b1a[m]);
        }
    }

    constexpr uint sg_stride = 32u * CHUNK_T;
    uint sg_off = sg_id * sg_stride;
    #pragma unroll
    for (uint m = 0u; m < CHUNK_T; ++m) {
        float v0 = a0[m], v1 = a1[m], w0 = b0a[m], w1 = b1a[m];
        for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
            v0 += simd_shuffle_xor(v0, ushort(mask));
            v1 += simd_shuffle_xor(v1, ushort(mask));
            w0 += simd_shuffle_xor(w0, ushort(mask));
            w1 += simd_shuffle_xor(w1, ushort(mask));
        }
        if (t4 == 0u) {
            sm[sg_off + g * CHUNK_T + m] = v0;
            sm[sg_off + (g + 8u) * CHUNK_T + m] = v1;
            sm[sg_off + (g + 16u) * CHUNK_T + m] = w0;
            sm[sg_off + (g + 24u) * CHUNK_T + m] = w1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u * CHUNK_T) {
        uint r0 = tid / CHUNK_T;
        uint m = tid % CHUNK_T;
        if (m < t_n) {
            uint idx0 = r0 * CHUNK_T + m;
            float s0 = sm[idx0] + sm[sg_stride + idx0] + sm[2u * sg_stride + idx0] + sm[3u * sg_stride + idx0];
            ulong dst_base = (ulong(m) * ulong(k_splits) + ulong(ks)) * ulong(p.rows);
            y_raw_f32[dst_base + ulong(tn0 * 16u + r0)] = s0;
            if (has1) {
                uint idx1 = (r0 + 16u) * CHUNK_T + m;
                float s1 = sm[idx1] + sm[sg_stride + idx1] + sm[2u * sg_stride + idx1] + sm[3u * sg_stride + idx1];
                y_raw_f32[dst_base + ulong(tn1 * 16u + r0)] = s1;
            }
        }
    }
}

// Batched 1-N-tile/TG nox GEMM for t=9..16 (zero tg_w/tg_x barriers, 32 F32 accumulators/thread).
template <uint K_BITS, bool IS_MUL1>
inline void exl3_v12_gemm_1nt_nox_t16_tpl(
    device const ushort* x_rot_h16,
    device const uint* trellis_tn_u32,
    device float* y_raw_f32,
    constant MslExl3LinearParams& p,
    threadgroup float* sm,
    uint tid,
    uint3 tg_pos,
    uint sg_id,
    uint lane
) {
    uint n_tiles = p.rows >> 4u;
    uint tn = tg_pos.x;
    uint ks = tg_pos.z;
    uint k_splits = max(p.k_splits, 1u);
    uint t_n = min(p.t_count, 16u);
    if (tn >= n_tiles || ks >= k_splits || t_n == 0u) {
        return;
    }
    uint k_tiles = p.cols >> 4u;
    uint tiles_per_split = (k_tiles + k_splits - 1u) / k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);
    constexpr uint tile_words = K_BITS << 3u;
    device const uint* b0 = trellis_tn_u32 + ulong(tn) * ulong(k_tiles) * ulong(tile_words);

    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    ulong cols_u = ulong(p.cols);
    device const ushort* x_base = x_rot_h16 + ulong(t4 << 1u);
    float a0[16], a1[16];
    for (uint m = 0u; m < 16u; ++m) {
        a0[m] = 0.0f; a1[m] = 0.0f;
    }

    for (uint tk = tk_begin + sg_id; tk < tk_end; tk += 4u) {
        half2 wa[4];
        exl3_dq8_dq4_o1_tpl<K_BITS, IS_MUL1>(b0 + ulong(tk) * ulong(tile_words), lane, p.cb_id, wa);
        device const ushort* xp = x_base + ulong(tk << 4u);
        #pragma unroll
        for (uint m = 0u; m < 16u; ++m) {
            uint mm = min(m, t_n - 1u);
            device const ushort* xm = xp + ulong(mm) * cols_u;
            half2 xl = *(reinterpret_cast<device const half2*>(xm));
            half2 xh = *(reinterpret_cast<device const half2*>(xm + 8u));
            exl3_tile_accum1_h16<IS_MUL1>(wa, xl, xh, a0[m], a1[m]);
        }
    }

    constexpr uint sg_stride = 256u;
    uint sg_off = sg_id * sg_stride;
    #pragma unroll
    for (uint m = 0u; m < 16u; ++m) {
        float v0 = a0[m], v1 = a1[m];
        for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
            v0 += simd_shuffle_xor(v0, ushort(mask));
            v1 += simd_shuffle_xor(v1, ushort(mask));
        }
        if (t4 == 0u) {
            sm[sg_off + (g << 4u) + m] = v0;
            sm[sg_off + ((g + 8u) << 4u) + m] = v1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 256u; idx += 128u) {
        uint r0 = idx >> 4u;
        uint m = idx & 15u;
        if (m < t_n) {
            float s0 = sm[idx] + sm[256u + idx] + sm[512u + idx] + sm[768u + idx];
            ulong dst_base = (ulong(m) * ulong(k_splits) + ulong(ks)) * ulong(p.rows);
            y_raw_f32[dst_base + ulong(tn * 16u + r0)] = s0;
        }
    }
}

// Batched de-spilled gated [tn, tk, 2] nox kernel (zero x_sum, zero xm[] arrays).
template <uint K_BITS, uint CHUNK_T>
inline void exl3_gated_pk_nox_mt_tpl(
    device const ushort* x_gate_rot_h16,
    device const ushort* x_up_rot_h16,
    device const uint* gate_up_trellis_tn,
    device float* gate_part_f32,
    device float* up_part_f32,
    constant MslExl3GatedParams& p,
    threadgroup float* sm_g,
    threadgroup float* sm_u,
    uint tid,
    uint3 tg_pos,
    uint sg_id,
    uint lane
) {
    uint n_tiles = p.inter >> 4u;
    uint tn = tg_pos.x;
    uint ks = tg_pos.z;
    uint k_splits = max(p._pad0, 1u);
    uint t_n = min(p.t_count, CHUNK_T);
    if (tn >= n_tiles || ks >= k_splits || t_n == 0u) {
        return;
    }
    uint k_tiles = p.cols >> 4u;
    uint tiles_per_split = (k_tiles + k_splits - 1u) / k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);
    constexpr uint tile_words = K_BITS << 3u;
    constexpr uint pair_words = tile_words << 1u;
    device const uint* row_base = gate_up_trellis_tn + ulong(tn) * ulong(k_tiles) * ulong(pair_words);

    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    ulong t4_off = ulong(t4 << 1u);
    ulong cols_u = ulong(p.cols);
    device const ushort* xg_base = x_gate_rot_h16 + t4_off;
    device const ushort* xu_base = x_up_rot_h16 + t4_off;
    float ag0[CHUNK_T], ag1[CHUNK_T], au0[CHUNK_T], au1[CHUNK_T];
    for (uint m = 0u; m < CHUNK_T; ++m) {
        ag0[m] = 0.0f; ag1[m] = 0.0f; au0[m] = 0.0f; au1[m] = 0.0f;
    }

    for (uint tk = tk_begin + sg_id; tk < tk_end; tk += 4u) {
        device const uint* tp = row_base + ulong(tk) * ulong(pair_words);
        ulong k_off = ulong(tk << 4u);
        half2 w[4];
        exl3_dq8_dq4_o1_tpl<K_BITS, true>(tp, lane, p.gate_cb_id, w);
        device const ushort* xgp_base = xg_base + k_off;
        #pragma unroll
        for (uint m = 0u; m < CHUNK_T; ++m) {
            device const ushort* xgp = xgp_base + ulong(min(m, t_n - 1u)) * cols_u;
            half2 xgl = *(reinterpret_cast<device const half2*>(xgp));
            half2 xgh = *(reinterpret_cast<device const half2*>(xgp + 8u));
            exl3_tile_accum1_h16<true>(w, xgl, xgh, ag0[m], ag1[m]);
        }
        exl3_dq8_dq4_o1_tpl<K_BITS, true>(tp + tile_words, lane, p.up_cb_id, w);
        device const ushort* xup_base = xu_base + k_off;
        #pragma unroll
        for (uint m = 0u; m < CHUNK_T; ++m) {
            device const ushort* xup = xup_base + ulong(min(m, t_n - 1u)) * cols_u;
            half2 xul = *(reinterpret_cast<device const half2*>(xup));
            half2 xuh = *(reinterpret_cast<device const half2*>(xup + 8u));
            exl3_tile_accum1_h16<true>(w, xul, xuh, au0[m], au1[m]);
        }
    }

    constexpr uint sg_stride = 16u * CHUNK_T;
    uint sg_off = sg_id * sg_stride;
    #pragma unroll
    for (uint m = 0u; m < CHUNK_T; ++m) {
        float g0 = ag0[m], g1 = ag1[m], u0 = au0[m], u1 = au1[m];
        for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
            g0 += simd_shuffle_xor(g0, ushort(mask));
            g1 += simd_shuffle_xor(g1, ushort(mask));
            u0 += simd_shuffle_xor(u0, ushort(mask));
            u1 += simd_shuffle_xor(u1, ushort(mask));
        }
        if (t4 == 0u) {
            sm_g[sg_off + g * CHUNK_T + m] = g0;
            sm_g[sg_off + (g + 8u) * CHUNK_T + m] = g1;
            sm_u[sg_off + g * CHUNK_T + m] = u0;
            sm_u[sg_off + (g + 8u) * CHUNK_T + m] = u1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 16u * CHUNK_T; idx += 128u) {
        uint r = idx / CHUNK_T;
        uint m = idx % CHUNK_T;
        if (m < t_n) {
            float gs = sm_g[idx] + sm_g[sg_stride + idx] + sm_g[2u * sg_stride + idx] + sm_g[3u * sg_stride + idx];
            float us = sm_u[idx] + sm_u[sg_stride + idx] + sm_u[2u * sg_stride + idx] + sm_u[3u * sg_stride + idx];
            ulong dst_idx = (ulong(m) * ulong(k_splits) + ulong(ks)) * ulong(p.inter) + ulong(tn * 16u + r);
            gate_part_f32[dst_idx] = gs;
            up_part_f32[dst_idx] = us;
        }
    }
}
"#
    );
    for chunk_t in [4u32, 8u32] {
        for k in [2u32, 3, 4, 5, 6, 8] {
            write!(
                s,
                r#"
kernel void exl3_v12_gemm_nox_t{chunk_t}_k{k}(
    device const ushort* x_rot_h16 [[buffer(0)]],
    device const uint* trellis_tn_u32 [[buffer(1)]],
    device float* y_raw_f32 [[buffer(2)]],
    constant MslExl3LinearParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sm[{sm_lin}];
    exl3_v12_gemm_2nt_nox_tpl<{k}u, true, {chunk_t}u>(
        x_rot_h16, trellis_tn_u32, y_raw_f32, p, sm, tid, tg_pos, sg_id, lane
    );
}}

kernel void exl3_gated_pk_nox_t{chunk_t}_k{k}(
    device const ushort* x_gate_rot_h16 [[buffer(0)]],
    device const ushort* x_up_rot_h16 [[buffer(1)]],
    device const uint* gate_up_trellis_tn [[buffer(2)]],
    device float* gate_part_f32 [[buffer(3)]],
    device float* up_part_f32 [[buffer(4)]],
    constant MslExl3GatedParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sm_g[{sm_gat}];
    threadgroup float sm_u[{sm_gat}];
    exl3_gated_pk_nox_mt_tpl<{k}u, {chunk_t}u>(
        x_gate_rot_h16, x_up_rot_h16, gate_up_trellis_tn, gate_part_f32, up_part_f32,
        p, sm_g, sm_u, tid, tg_pos, sg_id, lane
    );
}}
"#,
                sm_lin = 4 * 32 * chunk_t,
                sm_gat = 4 * 16 * chunk_t
            )
            .expect("format exl3 batched nox kernels");
        }
    }
    for k in [2u32, 3, 4, 5, 6, 8] {
        write!(
            s,
            r#"
kernel void exl3_v12_gemm_1nt_nox_t16_k{k}(
    device const ushort* x_rot_h16 [[buffer(0)]],
    device const uint* trellis_tn_u32 [[buffer(1)]],
    device float* y_raw_f32 [[buffer(2)]],
    constant MslExl3LinearParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sm[1024];
    exl3_v12_gemm_1nt_nox_t16_tpl<{k}u, true>(
        x_rot_h16, trellis_tn_u32, y_raw_f32, p, sm, tid, tg_pos, sg_id, lane
    );
}}
"#
        )
        .expect("format exl3 batched t16 nox kernels");
    }
    s.push_str(
        r#"
// Multi-token T=2..16 lm_head stage1 sharing trellis weight reads across all tokens (k_top == 1).
// Grid: (n_parts, 1, 1), Threadgroup: (256, 1, 1) -> 8 simdgroups = 128 output rows/row_blk.
template <uint K_BITS, bool IS_MUL1>
inline void exl3_lm_head_topk_stage1_mt_impl(
    device const ushort* x_rot_h16,
    device const uint* trellis_tn_u32,
    device const ushort* svh_f16,
    device float* part_scores,
    device uint* part_ids,
    constant MslLmHeadParams& p,
    threadgroup half (*tg_x)[16],
    threadgroup half (*tg_w)[16][16],
    threadgroup float (*tg_out)[16],
    threadgroup float* sm_bx,
    uint tid,
    uint2 tg_pos,
    uint sg_id,
    uint lane
) {
    uint part_id = tg_pos.x;
    uint t_n = min(p.t_count, 16u);
    if (part_id >= p.n_parts || t_n == 0u) {
        return;
    }
    constexpr uint tile_words = K_BITS << 3u;
    uint cb_id = IS_MUL1 ? 2u : (p.use_hadamard & 3u);
    uint k_tiles = p.h_dim >> 4u;
    uint n_tiles = (p.vocab + 15u) >> 4u;
    uint r_blks = (p.vocab + 127u) >> 7u;
    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;
    bool two_row_tiles = t_n > 8u;

    const float mul1_a = float(as_type<half>(ushort(0x1eeeu))) * 1024.0f;
    const float mul1_b = exl3_o1_mul1_b(mul1_a);
    if (IS_MUL1) {
        uint n8 = p.h_dim >> 3u;
        for (uint m = sg_id; m < t_n; m += 8u) {
            device const uint4* xp = reinterpret_cast<device const uint4*>(x_rot_h16 + ulong(m) * ulong(p.h_dim));
            float xs = 0.0f;
            for (uint i = lane; i < n8; i += 32u) {
                uint4 x0 = xp[i];
                float2 s = (float2(as_type<half2>(x0.x)) + float2(as_type<half2>(x0.y)))
                         + (float2(as_type<half2>(x0.z)) + float2(as_type<half2>(x0.w)));
                xs += s.x + s.y;
            }
            xs = simd_sum(xs);
            if (lane == 0u) {
                sm_bx[m] = mul1_b * xs;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float best1_s[2] = { NEG_INF_SENTINEL, NEG_INF_SENTINEL };
    uint best1_id[2] = { 0xFFFFFFFFu, 0xFFFFFFFFu };
    ulong row_words = ulong(k_tiles) * ulong(tile_words);

    uint k_in_load = tid >> 4u;
    uint m_load = tid & 15u;
    bool valid_m_load = m_load < t_n;
    ulong x_m_base = ulong(m_load) * ulong(p.h_dim);

    for (uint row_blk = part_id; row_blk < r_blks; row_blk += p.n_parts) {
        uint tn = (row_blk << 3u) + sg_id;
        bool has_tn = tn < n_tiles;
        device const uint* tn_base = trellis_tn_u32 + ulong(tn) * row_words;

        simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> d00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> d01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint tk = 0u; tk < k_tiles; ++tk) {
            half vx = valid_m_load
                ? as_type<half>(x_rot_h16[x_m_base + ulong((tk << 4u) + k_in_load)])
                : half(0.0h);
            tg_x[k_in_load][m_load] = vx;
            if (has_tn) {
                half2 w[4];
                exl3_dq8_dq4_o1_tpl<K_BITS, IS_MUL1>(tn_base + ulong(tk) * ulong(tile_words), lane, cb_id, w);
                *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g][t4_x2])) = w[0];
                *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g][t4_x2 + 8u])) = w[1];
                *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g + 8u][t4_x2])) = w[2];
                *(reinterpret_cast<threadgroup half2*>(&tg_w[sg_id][g + 8u][t4_x2 + 8u])) = w[3];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (has_tn) {
                simdgroup_matrix<half, 8, 8> a00, a01, a10, a11, b0, b1;
                simdgroup_load(a00, &tg_w[sg_id][0][0], 16);
                simdgroup_load(a01, &tg_w[sg_id][0][8], 16);
                simdgroup_load(a10, &tg_w[sg_id][8][0], 16);
                simdgroup_load(a11, &tg_w[sg_id][8][8], 16);
                simdgroup_load(b0, &tg_x[0][0], 16);
                simdgroup_load(b1, &tg_x[8][0], 16);
                simdgroup_multiply_accumulate(c00, a00, b0, c00);
                simdgroup_multiply_accumulate(c00, a01, b1, c00);
                simdgroup_multiply_accumulate(c01, a10, b0, c01);
                simdgroup_multiply_accumulate(c01, a11, b1, c01);
                if (two_row_tiles) {
                    simdgroup_load(b0, &tg_x[0][8], 16);
                    simdgroup_load(b1, &tg_x[8][8], 16);
                    simdgroup_multiply_accumulate(d00, a00, b0, d00);
                    simdgroup_multiply_accumulate(d00, a01, b1, d00);
                    simdgroup_multiply_accumulate(d01, a10, b0, d01);
                    simdgroup_multiply_accumulate(d01, a11, b1, d01);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint r_out = sg_id << 4u;
        simdgroup_store(c00, &tg_out[r_out][0], 16);
        simdgroup_store(c01, &tg_out[r_out + 8u][0], 16);
        if (two_row_tiles) {
            simdgroup_store(d00, &tg_out[r_out][8], 16);
            simdgroup_store(d01, &tg_out[r_out + 8u][8], 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint r_base = row_blk << 7u;
        uint r_loc = lane << 2u;
        uint r_glob = r_base + r_loc;
        float4 sv = (r_glob < p.vocab)
            ? float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(svh_f16 + r_glob))))
            : float4(0.0f);
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint m = sg_id + (pass << 3u);
            if (m >= t_n) {
                continue;
            }
            float4 yv = float4(
                tg_out[r_loc][m],
                tg_out[r_loc + 1u][m],
                tg_out[r_loc + 2u][m],
                tg_out[r_loc + 3u][m]
            );
            if (IS_MUL1) {
                yv = fma(yv, float4(mul1_a), float4(sm_bx[m]));
            }
            warp_fwht128_4x(lane, yv);
            yv *= sv;
            if (r_glob < p.vocab && yv.x > best1_s[pass]) { best1_s[pass] = yv.x; best1_id[pass] = r_glob; }
            if (r_glob + 1u < p.vocab && yv.y > best1_s[pass]) { best1_s[pass] = yv.y; best1_id[pass] = r_glob + 1u; }
            if (r_glob + 2u < p.vocab && yv.z > best1_s[pass]) { best1_s[pass] = yv.z; best1_id[pass] = r_glob + 2u; }
            if (r_glob + 3u < p.vocab && yv.w > best1_s[pass]) { best1_s[pass] = yv.w; best1_id[pass] = r_glob + 3u; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint pass = 0u; pass < 2u; ++pass) {
        uint m = sg_id + (pass << 3u);
        if (m >= t_n) {
            continue;
        }
        float bs = best1_s[pass];
        uint bid = best1_id[pass];
        float gmax = simd_max(bs);
        uint cand = (bid != 0xFFFFFFFFu && bs == gmax) ? bid : 0xFFFFFFFFu;
        uint win = simd_min(cand);
        if (lane < 16u) {
            ulong out_base = (ulong(m) * ulong(p.n_parts) + ulong(part_id)) * 16ul;
            part_scores[out_base + ulong(lane)] = (lane == 0u && win != 0xFFFFFFFFu) ? gmax : NEG_INF_SENTINEL;
            part_ids[out_base + ulong(lane)] = (lane == 0u) ? win : 0xFFFFFFFFu;
        }
    }
}
"#
    );
    for k in [2u32, 3, 4, 5, 6, 8] {
        for (m, is_mul1) in [(0u32, "false"), (1u32, "true")] {
            write!(
                s,
                r#"
kernel void exl3_lm_head_topk_stage1_mt_k{k}_m{m}(
    device const ushort* x_rot_h16 [[buffer(0)]],
    device const uint* trellis_tn_u32 [[buffer(1)]],
    device const ushort* svh_f16 [[buffer(2)]],
    device float* part_scores [[buffer(3)]],
    device uint* part_ids [[buffer(4)]],
    constant MslLmHeadParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup half tg_x[16][16];
    threadgroup half tg_w[8][16][16];
    threadgroup float tg_out[128][16];
    threadgroup float sm_bx[16];
    exl3_lm_head_topk_stage1_mt_impl<{k}u, {is_mul1}>(
        x_rot_h16, trellis_tn_u32, svh_f16, part_scores, part_ids, p,
        tg_x, tg_w, tg_out, sm_bx, tid, tg_pos, sg_id, lane
    );
}}
"#
            )
            .expect("format exl3_lm_head_topk_stage1_mt");
        }
    }
    s.push_str(
        r#"
// Register-only barrier-free T=2..8 linear EXL3 h16 GEMM (2 N-tiles/TG, 0 tg_w/tg_x staging).
// Grid: (ceil((rows / 16) / 2), 1, max(p.k_splits, 1)), Threadgroup: (128, 1, 1).
template <uint K_BITS, bool IS_MUL1, uint CHUNK_T>
inline void exl3_v12_gemm_coal_h16_mt_chunk_tpl(
    device const ushort* x_rot_h16,
    device const uint* trellis_tn_u32,
    device float* y_raw_f32,
    constant MslExl3LinearParams& p,
    threadgroup float* sm,
    uint tid,
    uint3 tg_pos,
    uint sg_id,
    uint lane
) {
    uint n_tiles = p.rows >> 4u;
    uint tn0 = tg_pos.x << 1u;
    uint ks = tg_pos.z;
    uint k_splits = max(p.k_splits, 1u);
    uint t_n = min(p.t_count, CHUNK_T);
    if (tn0 >= n_tiles || ks >= k_splits || t_n == 0u) {
        return;
    }
    uint tn1 = tn0 + 1u;
    bool has1 = tn1 < n_tiles;
    uint k_tiles = p.cols >> 4u;
    uint tiles_per_split = (k_tiles + k_splits - 1u) / k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);
    uint tile_words = ((K_BITS == 0u) ? p.k_bits : K_BITS) << 3u;
    ulong row_words = ulong(k_tiles) * ulong(tile_words);
    device const uint* b0 = trellis_tn_u32 + ulong(tn0) * row_words;
    device const uint* b1 = trellis_tn_u32 + ulong(has1 ? tn1 : tn0) * row_words;

    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;
    device const ushort* xm[CHUNK_T];
    float a0[CHUNK_T], a1[CHUNK_T], b0a[CHUNK_T], b1a[CHUNK_T], x_sum[CHUNK_T];
    for (uint m = 0u; m < CHUNK_T; ++m) {
        xm[m] = x_rot_h16 + ulong(min(m, t_n - 1u)) * ulong(p.cols) + ulong(t4_x2);
        a0[m] = 0.0f; a1[m] = 0.0f;
        b0a[m] = 0.0f; b1a[m] = 0.0f;
        x_sum[m] = 0.0f;
    }

    for (uint tk = tk_begin + sg_id; tk < tk_end; tk += 4u) {
        ulong t_off = ulong(tk) * ulong(tile_words);
        half2 wa[4], wb[4];
        if (K_BITS == 0u) {
            exl3_dq8_kbit(b0 + t_off, lane, p.k_bits, p.cb_id, wa);
            exl3_dq8_kbit(b1 + t_off, lane, p.k_bits, p.cb_id, wb);
        } else {
            exl3_dq8_dq4_o1_tpl<K_BITS, IS_MUL1>(b0 + t_off, lane, p.cb_id, wa);
            exl3_dq8_dq4_o1_tpl<K_BITS, IS_MUL1>(b1 + t_off, lane, p.cb_id, wb);
        }
        ulong k_off = ulong(tk << 4u);
        #pragma unroll
        for (uint m = 0u; m < CHUNK_T; ++m) {
            device const ushort* xp = xm[m] + k_off;
            half2 xl = *(reinterpret_cast<device const half2*>(xp));
            half2 xh = *(reinterpret_cast<device const half2*>(xp + 8u));
            exl3_tile_accum1_h16<IS_MUL1>(wa, xl, xh, a0[m], a1[m]);
            exl3_tile_accum1_h16<IS_MUL1>(wb, xl, xh, b0a[m], b1a[m]);
            if (K_BITS != 0u && IS_MUL1) {
                float2 xs = float2(xl) + float2(xh);
                x_sum[m] += xs.x + xs.y;
            }
        }
    }

    const float mul1_a = float(as_type<half>(ushort(0x1eeeu))) * 1024.0f;
    const float mul1_b = exl3_o1_mul1_b(mul1_a);
    constexpr uint sg_stride = 32u * CHUNK_T;
    uint sg_off = sg_id * sg_stride;
    #pragma unroll
    for (uint m = 0u; m < CHUNK_T; ++m) {
        float v0 = a0[m];
        float v1 = a1[m];
        float w0 = b0a[m];
        float w1 = b1a[m];
        if (K_BITS != 0u && IS_MUL1) {
            float bx = mul1_b * x_sum[m];
            v0 = fma(v0, mul1_a, bx);
            v1 = fma(v1, mul1_a, bx);
            w0 = fma(w0, mul1_a, bx);
            w1 = fma(w1, mul1_a, bx);
        }
        for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
            v0 += simd_shuffle_xor(v0, ushort(mask));
            v1 += simd_shuffle_xor(v1, ushort(mask));
            w0 += simd_shuffle_xor(w0, ushort(mask));
            w1 += simd_shuffle_xor(w1, ushort(mask));
        }
        if (t4 == 0u) {
            sm[sg_off + g * CHUNK_T + m] = v0;
            sm[sg_off + (g + 8u) * CHUNK_T + m] = v1;
            sm[sg_off + (g + 16u) * CHUNK_T + m] = w0;
            sm[sg_off + (g + 24u) * CHUNK_T + m] = w1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u * CHUNK_T) {
        uint r0 = tid / CHUNK_T;
        uint m = tid % CHUNK_T;
        if (m < t_n) {
            uint idx0 = r0 * CHUNK_T + m;
            float s0 = sm[idx0] + sm[sg_stride + idx0] + sm[2u * sg_stride + idx0] + sm[3u * sg_stride + idx0];
            ulong dst_base = (ulong(m) * ulong(k_splits) + ulong(ks)) * ulong(p.rows);
            y_raw_f32[dst_base + ulong(tn0 * 16u + r0)] = s0;
            if (has1) {
                uint idx1 = (r0 + 16u) * CHUNK_T + m;
                float s1 = sm[idx1] + sm[sg_stride + idx1] + sm[2u * sg_stride + idx1] + sm[3u * sg_stride + idx1];
                y_raw_f32[dst_base + ulong(tn1 * 16u + r0)] = s1;
            }
        }
    }
}

template <uint K_BITS, bool IS_MUL1>
inline void exl3_v12_gemm_coal_h16_mt_impl(
    device const ushort* x_rot_h16,
    device const uint* trellis_tn_u32,
    device float* y_raw_f32,
    constant MslExl3LinearParams& p,
    threadgroup float* sm,
    uint tid,
    uint3 tg_pos,
    uint sg_id,
    uint lane
) {
    if (p.t_count <= 4u) {
        exl3_v12_gemm_coal_h16_mt_chunk_tpl<K_BITS, IS_MUL1, 4u>(
            x_rot_h16, trellis_tn_u32, y_raw_f32, p, sm, tid, tg_pos, sg_id, lane
        );
    } else {
        exl3_v12_gemm_coal_h16_mt_chunk_tpl<K_BITS, IS_MUL1, 8u>(
            x_rot_h16, trellis_tn_u32, y_raw_f32, p, sm, tid, tg_pos, sg_id, lane
        );
    }
}
"#
    );
    for chunk_t in [4u32, 8u32] {
        for k in [2u32, 3, 4, 5, 6, 8] {
            for (m, is_mul1) in [(0u32, "false"), (1u32, "true")] {
                write!(
                    s,
                    r#"
kernel void exl3_v12_gemm_coal_h16_t{chunk_t}_k{k}_m{m}(
    device const ushort* x_rot_h16 [[buffer(0)]],
    device const uint* trellis_tn_u32 [[buffer(1)]],
    device float* y_raw_f32 [[buffer(2)]],
    constant MslExl3LinearParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sm[{sm_len}];
    exl3_v12_gemm_coal_h16_mt_chunk_tpl<{k}u, {is_mul1}, {chunk_t}u>(
        x_rot_h16, trellis_tn_u32, y_raw_f32, p, sm, tid, tg_pos, sg_id, lane
    );
}}
"#,
                    sm_len = 4 * 32 * chunk_t
                )
                .expect("format exl3_v12_gemm_coal_h16_t kernel");
            }
        }
        write!(
            s,
            r#"
kernel void exl3_v12_gemm_coal_h16_t{chunk_t}_generic(
    device const ushort* x_rot_h16 [[buffer(0)]],
    device const uint* trellis_tn_u32 [[buffer(1)]],
    device float* y_raw_f32 [[buffer(2)]],
    constant MslExl3LinearParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sm[{sm_len}];
    exl3_v12_gemm_coal_h16_mt_chunk_tpl<0u, false, {chunk_t}u>(
        x_rot_h16, trellis_tn_u32, y_raw_f32, p, sm, tid, tg_pos, sg_id, lane
    );
}}
"#,
            sm_len = 4 * 32 * chunk_t
        )
        .expect("format exl3_v12_gemm_coal_h16_t generic kernel");
    }
    s.push_str(
        r#"

// Register-only barrier-free T=2..8 interleaved [tn, tk, 2] gate+up GEMM (1 N-tile/TG).
// Grid: (inter / 16, 1, max(p._pad0, 1)), Threadgroup: (128, 1, 1).
template <uint K_BITS, bool IS_MUL1, uint CHUNK_T>
inline void exl3_gated_coal_interleaved_mt_reg_chunk_tpl(
    device const ushort* x_gate_rot_h16,
    device const ushort* x_up_rot_h16,
    device const uint* gate_up_trellis_tn,
    device float* gate_part_f32,
    device float* up_part_f32,
    constant MslExl3GatedParams& p,
    threadgroup float* sm_g,
    threadgroup float* sm_u,
    uint tid,
    uint3 tg_pos,
    uint sg_id,
    uint lane
) {
    uint n_tiles = p.inter >> 4u;
    uint tn = tg_pos.x;
    uint ks = tg_pos.z;
    uint k_splits = max(p._pad0, 1u);
    uint t_n = min(p.t_count, CHUNK_T);
    if (tn >= n_tiles || ks >= k_splits || t_n == 0u) {
        return;
    }
    uint k_tiles = p.cols >> 4u;
    uint tiles_per_split = (k_tiles + k_splits - 1u) / k_splits;
    uint tk_begin = ks * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, k_tiles);
    uint g_words = ((K_BITS == 0u) ? p.gate_k_bits : K_BITS) << 3u;
    uint u_words = ((K_BITS == 0u) ? p.up_k_bits : K_BITS) << 3u;
    uint pair_words = g_words + u_words;
    device const uint* row_base = gate_up_trellis_tn + ulong(tn) * ulong(k_tiles) * ulong(pair_words);

    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;
    device const ushort* xgm[CHUNK_T];
    device const ushort* xum[CHUNK_T];
    float ag0[CHUNK_T], ag1[CHUNK_T], au0[CHUNK_T], au1[CHUNK_T];
    float xg_sum[CHUNK_T], xu_sum[CHUNK_T];
    for (uint m = 0u; m < CHUNK_T; ++m) {
        ulong m_off = ulong(min(m, t_n - 1u)) * ulong(p.cols) + ulong(t4_x2);
        xgm[m] = x_gate_rot_h16 + m_off;
        xum[m] = x_up_rot_h16 + m_off;
        ag0[m] = 0.0f; ag1[m] = 0.0f;
        au0[m] = 0.0f; au1[m] = 0.0f;
        xg_sum[m] = 0.0f; xu_sum[m] = 0.0f;
    }

    for (uint tk = tk_begin + sg_id; tk < tk_end; tk += 4u) {
        device const uint* tp = row_base + ulong(tk) * ulong(pair_words);
        ulong k_off = ulong(tk << 4u);
        half2 w[4];
        if (K_BITS == 0u) {
            exl3_dq8_kbit(tp, lane, p.gate_k_bits, p.gate_cb_id, w);
        } else {
            exl3_dq8_dq4_o1_tpl<K_BITS, IS_MUL1>(tp, lane, p.gate_cb_id, w);
        }
        #pragma unroll
        for (uint m = 0u; m < CHUNK_T; ++m) {
            device const ushort* xgp = xgm[m] + k_off;
            half2 xgl = *(reinterpret_cast<device const half2*>(xgp));
            half2 xgh = *(reinterpret_cast<device const half2*>(xgp + 8u));
            exl3_tile_accum1_h16<IS_MUL1>(w, xgl, xgh, ag0[m], ag1[m]);
            if (K_BITS != 0u && IS_MUL1) {
                float2 xgs = float2(xgl) + float2(xgh);
                xg_sum[m] += xgs.x + xgs.y;
            }
        }
        if (K_BITS == 0u) {
            exl3_dq8_kbit(tp + g_words, lane, p.up_k_bits, p.up_cb_id, w);
        } else {
            exl3_dq8_dq4_o1_tpl<K_BITS, IS_MUL1>(tp + g_words, lane, p.up_cb_id, w);
        }
        #pragma unroll
        for (uint m = 0u; m < CHUNK_T; ++m) {
            device const ushort* xup = xum[m] + k_off;
            half2 xul = *(reinterpret_cast<device const half2*>(xup));
            half2 xuh = *(reinterpret_cast<device const half2*>(xup + 8u));
            exl3_tile_accum1_h16<IS_MUL1>(w, xul, xuh, au0[m], au1[m]);
            if (K_BITS != 0u && IS_MUL1) {
                float2 xus = float2(xul) + float2(xuh);
                xu_sum[m] += xus.x + xus.y;
            }
        }
    }

    const float mul1_a = float(as_type<half>(ushort(0x1eeeu))) * 1024.0f;
    const float mul1_b = exl3_o1_mul1_b(mul1_a);
    constexpr uint sg_stride = 16u * CHUNK_T;
    uint sg_off = sg_id * sg_stride;
    #pragma unroll
    for (uint m = 0u; m < CHUNK_T; ++m) {
        float g0 = ag0[m], g1 = ag1[m], u0 = au0[m], u1 = au1[m];
        if (K_BITS != 0u && IS_MUL1) {
            float bg = mul1_b * xg_sum[m];
            float bu = mul1_b * xu_sum[m];
            g0 = fma(g0, mul1_a, bg);
            g1 = fma(g1, mul1_a, bg);
            u0 = fma(u0, mul1_a, bu);
            u1 = fma(u1, mul1_a, bu);
        }
        for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
            g0 += simd_shuffle_xor(g0, ushort(mask));
            g1 += simd_shuffle_xor(g1, ushort(mask));
            u0 += simd_shuffle_xor(u0, ushort(mask));
            u1 += simd_shuffle_xor(u1, ushort(mask));
        }
        if (t4 == 0u) {
            sm_g[sg_off + g * CHUNK_T + m] = g0;
            sm_g[sg_off + (g + 8u) * CHUNK_T + m] = g1;
            sm_u[sg_off + g * CHUNK_T + m] = u0;
            sm_u[sg_off + (g + 8u) * CHUNK_T + m] = u1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u * CHUNK_T) {
        uint r = tid / CHUNK_T;
        uint m = tid % CHUNK_T;
        if (m < t_n) {
            uint idx = r * CHUNK_T + m;
            float gs = sm_g[idx] + sm_g[sg_stride + idx] + sm_g[2u * sg_stride + idx] + sm_g[3u * sg_stride + idx];
            float us = sm_u[idx] + sm_u[sg_stride + idx] + sm_u[2u * sg_stride + idx] + sm_u[3u * sg_stride + idx];
            ulong dst_idx = (ulong(m) * ulong(k_splits) + ulong(ks)) * ulong(p.inter) + ulong(tn * 16u + r);
            gate_part_f32[dst_idx] = gs;
            up_part_f32[dst_idx] = us;
        }
    }
}

template <uint K_BITS, bool IS_MUL1>
inline void exl3_gated_coal_interleaved_mt_reg_impl(
    device const ushort* x_gate_rot_h16,
    device const ushort* x_up_rot_h16,
    device const uint* gate_up_trellis_tn,
    device float* gate_part_f32,
    device float* up_part_f32,
    constant MslExl3GatedParams& p,
    threadgroup float* sm_g,
    threadgroup float* sm_u,
    uint tid,
    uint3 tg_pos,
    uint sg_id,
    uint lane
) {
    if (p.t_count <= 4u) {
        exl3_gated_coal_interleaved_mt_reg_chunk_tpl<K_BITS, IS_MUL1, 4u>(
            x_gate_rot_h16, x_up_rot_h16, gate_up_trellis_tn, gate_part_f32, up_part_f32,
            p, sm_g, sm_u, tid, tg_pos, sg_id, lane
        );
    } else {
        exl3_gated_coal_interleaved_mt_reg_chunk_tpl<K_BITS, IS_MUL1, 8u>(
            x_gate_rot_h16, x_up_rot_h16, gate_up_trellis_tn, gate_part_f32, up_part_f32,
            p, sm_g, sm_u, tid, tg_pos, sg_id, lane
        );
    }
}
"#
    );
    for chunk_t in [4u32, 8u32] {
        for k in [2u32, 3, 4, 5, 6, 8] {
            for (m, is_mul1) in [(0u32, "false"), (1u32, "true")] {
                write!(
                    s,
                    r#"
kernel void exl3_gated_coal_interleaved_t{chunk_t}_k{k}_m{m}(
    device const ushort* x_gate_rot_h16 [[buffer(0)]],
    device const ushort* x_up_rot_h16 [[buffer(1)]],
    device const uint* gate_up_trellis_tn [[buffer(2)]],
    device float* gate_part_f32 [[buffer(3)]],
    device float* up_part_f32 [[buffer(4)]],
    constant MslExl3GatedParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sm_g[{sm_len}];
    threadgroup float sm_u[{sm_len}];
    exl3_gated_coal_interleaved_mt_reg_chunk_tpl<{k}u, {is_mul1}, {chunk_t}u>(
        x_gate_rot_h16, x_up_rot_h16, gate_up_trellis_tn, gate_part_f32, up_part_f32,
        p, sm_g, sm_u, tid, tg_pos, sg_id, lane
    );
}}
"#,
                    sm_len = 4 * 16 * chunk_t
                )
                .expect("format exl3_gated_coal_interleaved_t kernel");
            }
        }
        write!(
            s,
            r#"
kernel void exl3_gated_coal_interleaved_t{chunk_t}_generic(
    device const ushort* x_gate_rot_h16 [[buffer(0)]],
    device const ushort* x_up_rot_h16 [[buffer(1)]],
    device const uint* gate_up_trellis_tn [[buffer(2)]],
    device float* gate_part_f32 [[buffer(3)]],
    device float* up_part_f32 [[buffer(4)]],
    constant MslExl3GatedParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sm_g[{sm_len}];
    threadgroup float sm_u[{sm_len}];
    exl3_gated_coal_interleaved_mt_reg_chunk_tpl<0u, false, {chunk_t}u>(
        x_gate_rot_h16, x_up_rot_h16, gate_up_trellis_tn, gate_part_f32, up_part_f32,
        p, sm_g, sm_u, tid, tg_pos, sg_id, lane
    );
}}
"#,
            sm_len = 4 * 16 * chunk_t
        )
        .expect("format exl3_gated_coal_interleaved_t generic kernel");
    }
    s.push_str(
        r#"
inline void exl3_lane_topk16_insert(
    threadgroup float* sm_bs,
    threadgroup uint* sm_bi,
    uint lane,
    float score,
    uint row_id
) {
    uint worst_idx = 0u;
    float worst_s = sm_bs[lane];
    uint worst_id = sm_bi[lane];
    for (uint m = 1u; m < 16u; ++m) {
        uint off = (m << 5u) + lane;
        float s = sm_bs[off];
        uint id = sm_bi[off];
        if (worst_id != 0xFFFFFFFFu && (id == 0xFFFFFFFFu || s < worst_s || (s == worst_s && id > worst_id))) {
            worst_s = s;
            worst_id = id;
            worst_idx = m;
        }
    }
    bool better = (worst_id == 0xFFFFFFFFu) || (score > worst_s) || (score == worst_s && row_id < worst_id);
    if (better) {
        uint woff = (worst_idx << 5u) + lane;
        sm_bs[woff] = score;
        sm_bi[woff] = row_id;
    }
}

template <uint TG_SG>
inline float exl3_block_max_f32(float v, uint tid, uint sg_id, uint lane, threadgroup float* sm_rf) {
    v = simd_max(v);
    if (lane == 0u) {
        sm_rf[sg_id] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < TG_SG) ? sm_rf[tid] : NEG_INF_SENTINEL;
    if (sg_id == 0u) {
        tot = simd_max(tot);
        if (lane == 0u) {
            sm_rf[0] = tot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sm_rf[0];
}

template <uint TG_SG>
inline uint exl3_block_min_u32(uint v, uint tid, uint sg_id, uint lane, threadgroup uint* sm_ru) {
    v = simd_min(v);
    if (lane == 0u) {
        sm_ru[sg_id] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot = (tid < TG_SG) ? sm_ru[tid] : 0xFFFFFFFFu;
    if (sg_id == 0u) {
        tot = simd_min(tot);
        if (lane == 0u) {
            sm_ru[0] = tot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sm_ru[0];
}

// Fused EXL3 lm_head + WHT-128 + svh + per-partition top-16 stage1 (eliminates 1 MB DRAM logit write).
// Compatible with lm_head_topk_reduce (n_parts <= 256). Supports cb_id=0/1 in m0 via p.use_hadamard & 3u,
// and k_bits in generic via (p.use_hadamard >> 4u).
// Grid: (n_parts, t_count, 1), Threadgroup: (TG_SG * 32, 1, 1).
template <uint K_BITS, bool IS_MUL1, uint TG_SG = 4u>
inline void exl3_lm_head_topk_stage1_impl(
    device const ushort* x_rot_h16,
    device const uint* trellis_tn_u32,
    device const ushort* svh_f16,
    device float* part_scores,
    device uint* part_ids,
    constant MslLmHeadParams& p,
    threadgroup float* sm,
    threadgroup float* sm_bs,
    threadgroup uint* sm_bi,
    threadgroup float* sm_rf,
    threadgroup uint* sm_ru,
    uint tid,
    uint2 tg_pos,
    uint sg_id,
    uint lane
) {
    uint part_id = tg_pos.x;
    uint t_idx = tg_pos.y;
    if (part_id >= p.n_parts || t_idx >= p.t_count) {
        return;
    }
    uint k_bits = (K_BITS == 0u) ? max(p.use_hadamard >> 4u, 1u) : K_BITS;
    uint cb_id = IS_MUL1 ? 2u : (p.use_hadamard & 3u);
    uint tile_words = ((K_BITS == 0u) ? k_bits : K_BITS) << 3u;
    uint k_tiles = p.h_dim >> 4u;
    uint n_tiles = (p.vocab + 15u) >> 4u;
    uint r_blks = (p.vocab + 127u) >> 7u;
    uint sub = lane >> 3u;
    uint l8 = lane & 7u;
    uint prev_lane = (lane & ~7u) | ((l8 + 7u) & 7u);
    uint g = lane >> 2u;
    uint t4 = lane & 3u;
    uint t4_x2 = t4 << 1u;

    bool greedy_only = p.k_top <= 1u;
    if (!greedy_only) {
        for (uint s = tid; s < 512u; s += (TG_SG << 5u)) {
            sm_bs[s] = NEG_INF_SENTINEL;
            sm_bi[s] = 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float best1_s = NEG_INF_SENTINEL;
    uint best1_id = 0xFFFFFFFFu;
    float kth_s = NEG_INF_SENTINEL;
    uint kth_filled = 0u;

    device const ushort* x_tok = x_rot_h16 + ulong(t_idx) * ulong(p.h_dim);
    float mul1_a = float(as_type<half>(ushort(0x1eeeu))) * 1024.0f;
    float mul1_b = exl3_o1_mul1_b(mul1_a);
    float bx = 0.0f;
    if (K_BITS != 0u && IS_MUL1) {
        float x_sum = 0.0f;
        for (uint tk = sub; tk < k_tiles; tk += 4u) {
            device const uint4* xp = reinterpret_cast<device const uint4*>(x_tok + ulong(tk << 4u));
            uint4 x0 = xp[0];
            uint4 x1 = xp[1];
            half2 xl0 = as_type<half2>(x0.x), xl1 = as_type<half2>(x0.y), xl2 = as_type<half2>(x0.z), xl3 = as_type<half2>(x0.w);
            half2 xh0 = as_type<half2>(x1.x), xh1 = as_type<half2>(x1.y), xh2 = as_type<half2>(x1.z), xh3 = as_type<half2>(x1.w);
            float2 xs = (float2(xl0) + float2(xl1)) + (float2(xl2) + float2(xl3))
                      + (float2(xh0) + float2(xh1)) + (float2(xh2) + float2(xh3));
            x_sum += xs.x + xs.y;
        }
        bx = mul1_b * x_sum;
    }

    ulong row_words = ulong(k_tiles) * ulong(tile_words);
    for (uint row_blk = part_id; row_blk < r_blks; row_blk += p.n_parts) {
        uint r_base = row_blk << 7u;
        if (K_BITS != 0u && TG_SG == 8u) {
            uint tn = (row_blk << 3u) + sg_id;
            float a_lo = 0.0f, a_hi = 0.0f;
            if (tn < n_tiles) {
                device const uint* base_tn = trellis_tn_u32 + ulong(tn) * row_words;
                for (uint tk = sub; tk < k_tiles; tk += 4u) {
                    device const uint4* xp = reinterpret_cast<device const uint4*>(x_tok + ulong(tk << 4u));
                    uint4 x0 = xp[0];
                    uint4 x1 = xp[1];
                    half2 xl0 = as_type<half2>(x0.x), xl1 = as_type<half2>(x0.y), xl2 = as_type<half2>(x0.z), xl3 = as_type<half2>(x0.w);
                    half2 xh0 = as_type<half2>(x1.x), xh1 = as_type<half2>(x1.y), xh2 = as_type<half2>(x1.z), xh3 = as_type<half2>(x1.w);
                    exl3_stream_lane8_o1_tpl<K_BITS, IS_MUL1>(
                        base_tn + ulong(tk) * ulong(tile_words), l8, prev_lane, cb_id,
                        xl0, xh0, xl1, xh1, xl2, xh2, xl3, xh3, a_lo, a_hi
                    );
                }
                if (IS_MUL1) {
                    a_lo = fma(a_lo, mul1_a, bx);
                    a_hi = fma(a_hi, mul1_a, bx);
                }
                a_lo += simd_shuffle_xor(a_lo, 8u); a_lo += simd_shuffle_xor(a_lo, 16u);
                a_hi += simd_shuffle_xor(a_hi, 8u); a_hi += simd_shuffle_xor(a_hi, 16u);
            }
            if (sub == 0u) {
                sm[(sg_id << 4u) + l8] = a_lo;
                sm[(sg_id << 4u) + l8 + 8u] = a_hi;
            }
        } else if (K_BITS != 0u) {
            uint tn0 = (row_blk << 3u) + (sg_id << 1u);
            uint tn1 = tn0 + 1u;
            bool has0 = tn0 < n_tiles;
            bool has1 = tn1 < n_tiles;
            device const uint* base0 = trellis_tn_u32 + ulong(tn0) * row_words;
            device const uint* base1 = trellis_tn_u32 + ulong(tn1) * row_words;
            float acc0_a = 0.0f, acc1_a = 0.0f;
            float acc0_b = 0.0f, acc1_b = 0.0f;
            for (uint tk = sub; tk < k_tiles; tk += 4u) {
                device const uint4* xp = reinterpret_cast<device const uint4*>(x_tok + ulong(tk << 4u));
                uint4 x0 = xp[0];
                uint4 x1 = xp[1];
                half2 xl0 = as_type<half2>(x0.x), xl1 = as_type<half2>(x0.y), xl2 = as_type<half2>(x0.z), xl3 = as_type<half2>(x0.w);
                half2 xh0 = as_type<half2>(x1.x), xh1 = as_type<half2>(x1.y), xh2 = as_type<half2>(x1.z), xh3 = as_type<half2>(x1.w);
                ulong t_off = ulong(tk) * ulong(tile_words);
                if (has0) {
                    exl3_stream_lane8_o1_tpl<K_BITS, IS_MUL1>(
                        base0 + t_off, l8, prev_lane, cb_id,
                        xl0, xh0, xl1, xh1, xl2, xh2, xl3, xh3, acc0_a, acc1_a
                    );
                }
                if (has1) {
                    exl3_stream_lane8_o1_tpl<K_BITS, IS_MUL1>(
                        base1 + t_off, l8, prev_lane, cb_id,
                        xl0, xh0, xl1, xh1, xl2, xh2, xl3, xh3, acc0_b, acc1_b
                    );
                }
            }
            if (IS_MUL1) {
                acc0_a = fma(acc0_a, mul1_a, bx);
                acc1_a = fma(acc1_a, mul1_a, bx);
                acc0_b = fma(acc0_b, mul1_a, bx);
                acc1_b = fma(acc1_b, mul1_a, bx);
            }
            acc0_a += simd_shuffle_xor(acc0_a, 8u); acc0_a += simd_shuffle_xor(acc0_a, 16u);
            acc1_a += simd_shuffle_xor(acc1_a, 8u); acc1_a += simd_shuffle_xor(acc1_a, 16u);
            acc0_b += simd_shuffle_xor(acc0_b, 8u); acc0_b += simd_shuffle_xor(acc0_b, 16u);
            acc1_b += simd_shuffle_xor(acc1_b, 8u); acc1_b += simd_shuffle_xor(acc1_b, 16u);
            if (sub == 0u) {
                uint base = sg_id << 5u;
                sm[base + l8] = acc0_a;
                sm[base + l8 + 8u] = acc1_a;
                sm[base + l8 + 16u] = acc0_b;
                sm[base + l8 + 24u] = acc1_b;
            }
        } else {
            uint tn0 = (row_blk << 3u) + (sg_id << 1u);
            uint tn1 = tn0 + 1u;
            bool has0 = tn0 < n_tiles;
            bool has1 = tn1 < n_tiles;
            device const uint* base0 = trellis_tn_u32 + ulong(tn0) * row_words;
            device const uint* base1 = trellis_tn_u32 + ulong(tn1) * row_words;
            float acc0_a = 0.0f, acc1_a = 0.0f;
            float acc0_b = 0.0f, acc1_b = 0.0f;
            for (uint tk = 0u; tk < k_tiles; ++tk) {
                device const ushort* xp = x_tok + ulong(tk << 4u) + ulong(t4_x2);
                half2 xl = *(reinterpret_cast<device const half2*>(xp));
                half2 xh = *(reinterpret_cast<device const half2*>(xp + 8u));
                ulong t_off = ulong(tk) * ulong(tile_words);
                if (has0) {
                    half2 wa[4];
                    exl3_dq8_kbit(base0 + t_off, lane, k_bits, cb_id, wa);
                    exl3_tile_accum1_h16<false>(wa, xl, xh, acc0_a, acc1_a);
                }
                if (has1) {
                    half2 wb[4];
                    exl3_dq8_kbit(base1 + t_off, lane, k_bits, cb_id, wb);
                    exl3_tile_accum1_h16<false>(wb, xl, xh, acc0_b, acc1_b);
                }
            }
            for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
                acc0_a += simd_shuffle_xor(acc0_a, ushort(mask));
                acc1_a += simd_shuffle_xor(acc1_a, ushort(mask));
                acc0_b += simd_shuffle_xor(acc0_b, ushort(mask));
                acc1_b += simd_shuffle_xor(acc1_b, ushort(mask));
            }
            if (t4 == 0u) {
                uint base = sg_id << 5u;
                sm[base + g] = acc0_a;
                sm[base + g + 8u] = acc1_a;
                sm[base + g + 16u] = acc0_b;
                sm[base + g + 24u] = acc1_b;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            uint r_glob = r_base + (lane << 2u);
            float4 yv = *(reinterpret_cast<threadgroup const float4*>(sm + (lane << 2u)));
            warp_fwht128_4x(lane, yv);
            float4 sv = float4(as_type<half4>(*(reinterpret_cast<device const ushort4*>(svh_f16 + r_glob))));
            yv *= sv;
            if (greedy_only) {
                if (r_glob < p.vocab && yv.x > best1_s) { best1_s = yv.x; best1_id = r_glob; }
                if (r_glob + 1u < p.vocab && yv.y > best1_s) { best1_s = yv.y; best1_id = r_glob + 1u; }
                if (r_glob + 2u < p.vocab && yv.z > best1_s) { best1_s = yv.z; best1_id = r_glob + 2u; }
                if (r_glob + 3u < p.vocab && yv.w > best1_s) { best1_s = yv.w; best1_id = r_glob + 3u; }
            } else {
                if (r_glob < p.vocab && (kth_filled < 16u || yv.x >= kth_s)) {
                    exl3_lane_topk16_insert(sm_bs, sm_bi, lane, yv.x, r_glob);
                    if (kth_filled < 16u) { kth_filled += 1u; }
                }
                if (r_glob + 1u < p.vocab && (kth_filled < 16u || yv.y >= kth_s)) {
                    exl3_lane_topk16_insert(sm_bs, sm_bi, lane, yv.y, r_glob + 1u);
                    if (kth_filled < 16u) { kth_filled += 1u; }
                }
                if (r_glob + 2u < p.vocab && (kth_filled < 16u || yv.z >= kth_s)) {
                    exl3_lane_topk16_insert(sm_bs, sm_bi, lane, yv.z, r_glob + 2u);
                    if (kth_filled < 16u) { kth_filled += 1u; }
                }
                if (r_glob + 3u < p.vocab && (kth_filled < 16u || yv.w >= kth_s)) {
                    exl3_lane_topk16_insert(sm_bs, sm_bi, lane, yv.w, r_glob + 3u);
                    if (kth_filled < 16u) { kth_filled += 1u; }
                }
                if (kth_filled >= 16u) {
                    float min_k = sm_bs[lane];
                    for (uint m = 1u; m < 16u; ++m) {
                        min_k = min(min_k, sm_bs[(m << 5u) + lane]);
                    }
                    kth_s = min_k;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong out_base = (ulong(t_idx) * ulong(p.n_parts) + ulong(part_id)) * 16ul;
    if (greedy_only) {
        if (sg_id == 0u) {
            float gmax = simd_max(best1_s);
            uint cand = (best1_id != 0xFFFFFFFFu && best1_s == gmax) ? best1_id : 0xFFFFFFFFu;
            uint win = simd_min(cand);
            if (lane < 16u) {
                part_scores[out_base + ulong(lane)] = (lane == 0u && win != 0xFFFFFFFFu) ? gmax : NEG_INF_SENTINEL;
                part_ids[out_base + ulong(lane)] = (lane == 0u) ? win : 0xFFFFFFFFu;
            }
        }
        return;
    }

    float ls0 = sm_bs[tid];
    uint li0 = sm_bi[tid];
    float ls1 = sm_bs[tid + (TG_SG << 5u)];
    uint li1 = sm_bi[tid + (TG_SG << 5u)];
    float ls2 = (TG_SG == 4u) ? sm_bs[tid + 256u] : NEG_INF_SENTINEL;
    uint li2 = (TG_SG == 4u) ? sm_bi[tid + 256u] : 0xFFFFFFFFu;
    float ls3 = (TG_SG == 4u) ? sm_bs[tid + 384u] : NEG_INF_SENTINEL;
    uint li3 = (TG_SG == 4u) ? sm_bi[tid + 384u] : 0xFFFFFFFFu;

    for (uint m = 0u; m < 16u; ++m) {
        float loc_s = NEG_INF_SENTINEL;
        uint loc_id = 0xFFFFFFFFu;
        if (li0 != 0xFFFFFFFFu) { loc_s = ls0; loc_id = li0; }
        if (li1 != 0xFFFFFFFFu && (loc_id == 0xFFFFFFFFu || ls1 > loc_s || (ls1 == loc_s && li1 < loc_id))) { loc_s = ls1; loc_id = li1; }
        if (TG_SG == 4u) {
            if (li2 != 0xFFFFFFFFu && (loc_id == 0xFFFFFFFFu || ls2 > loc_s || (ls2 == loc_s && li2 < loc_id))) { loc_s = ls2; loc_id = li2; }
            if (li3 != 0xFFFFFFFFu && (loc_id == 0xFFFFFFFFu || ls3 > loc_s || (ls3 == loc_s && li3 < loc_id))) { loc_s = ls3; loc_id = li3; }
        }

        float gmax = exl3_block_max_f32<TG_SG>(loc_s, tid, sg_id, lane, sm_rf);
        uint cand_id = (loc_id != 0xFFFFFFFFu && loc_s == gmax) ? loc_id : 0xFFFFFFFFu;
        uint win_id = exl3_block_min_u32<TG_SG>(cand_id, tid, sg_id, lane, sm_ru);
        if (win_id != 0xFFFFFFFFu) {
            if (li0 == win_id) { li0 = 0xFFFFFFFFu; ls0 = NEG_INF_SENTINEL; }
            if (li1 == win_id) { li1 = 0xFFFFFFFFu; ls1 = NEG_INF_SENTINEL; }
            if (TG_SG == 4u) {
                if (li2 == win_id) { li2 = 0xFFFFFFFFu; ls2 = NEG_INF_SENTINEL; }
                if (li3 == win_id) { li3 = 0xFFFFFFFFu; ls3 = NEG_INF_SENTINEL; }
            }
        }
        if (tid == 0u) {
            part_scores[out_base + ulong(m)] = (win_id != 0xFFFFFFFFu) ? gmax : NEG_INF_SENTINEL;
            part_ids[out_base + ulong(m)] = win_id;
        }
    }
}
"#
    );
    for k in [2u32, 3, 4, 5, 6, 8] {
        for (m, is_mul1) in [(0u32, "false"), (1u32, "true")] {
            write!(
                s,
                r#"
kernel void exl3_lm_head_topk_stage1_k{k}_m{m}(
    device const ushort* x_rot_h16 [[buffer(0)]],
    device const uint* trellis_tn_u32 [[buffer(1)]],
    device const ushort* svh_f16 [[buffer(2)]],
    device float* part_scores [[buffer(3)]],
    device uint* part_ids [[buffer(4)]],
    constant MslLmHeadParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sm[128];
    threadgroup float sm_bs[512];
    threadgroup uint sm_bi[512];
    threadgroup float sm_rf[4];
    threadgroup uint sm_ru[4];
    exl3_lm_head_topk_stage1_impl<{k}u, {is_mul1}, 4u>(
        x_rot_h16, trellis_tn_u32, svh_f16, part_scores, part_ids, p,
        sm, sm_bs, sm_bi, sm_rf, sm_ru, tid, tg_pos, sg_id, lane
    );
}}

kernel void exl3_lm_head_topk_stage1_tg256_k{k}_m{m}(
    device const ushort* x_rot_h16 [[buffer(0)]],
    device const uint* trellis_tn_u32 [[buffer(1)]],
    device const ushort* svh_f16 [[buffer(2)]],
    device float* part_scores [[buffer(3)]],
    device uint* part_ids [[buffer(4)]],
    constant MslLmHeadParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float sm[128];
    threadgroup float sm_bs[512];
    threadgroup uint sm_bi[512];
    threadgroup float sm_rf[8];
    threadgroup uint sm_ru[8];
    exl3_lm_head_topk_stage1_impl<{k}u, {is_mul1}, 8u>(
        x_rot_h16, trellis_tn_u32, svh_f16, part_scores, part_ids, p,
        sm, sm_bs, sm_bi, sm_rf, sm_ru, tid, tg_pos, sg_id, lane
    );
}}
"#
            )
            .expect("format exl3_lm_head_topk_stage1 kernel");
        }
    }
    s.push_str(
        r#"
kernel void exl3_lm_head_topk_stage1_generic(
    device const ushort* x_rot_h16 [[buffer(0)]],
    device const uint* trellis_tn_u32 [[buffer(1)]],
    device const ushort* svh_f16 [[buffer(2)]],
    device float* part_scores [[buffer(3)]],
    device uint* part_ids [[buffer(4)]],
    constant MslLmHeadParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[128];
    threadgroup float sm_bs[512];
    threadgroup uint sm_bi[512];
    threadgroup float sm_rf[4];
    threadgroup uint sm_ru[4];
    exl3_lm_head_topk_stage1_impl<0u, false>(
        x_rot_h16, trellis_tn_u32, svh_f16, part_scores, part_ids, p,
        sm, sm_bs, sm_bi, sm_rf, sm_ru, tid, tg_pos, sg_id, lane
    );
}
"#,
    );
    s
}

#[cfg(test)]
mod tests {
    use super::build_msl_exl3_module;
    use crate::metal_driver::{MetalContext, MtlSize, probe_metal_device};
    use crate::msl::{MslExl3GatedParams, MslExl3LinearParams, MslLmHeadParams, MslNormParams};

    #[test]
    fn coalesced_exl3_kernels_compile_and_match_v12_oracle() {
        let src = build_msl_exl3_module();
        for k in [2u32, 3, 4, 5, 6, 8] {
            for m in [0u32, 1] {
                assert!(src.contains(&format!("kernel void exl3_v12_gemv_coal_k{k}_m{m}(")));
                assert!(src.contains(&format!("kernel void exl3_v12_gemv_coal_h16_k{k}_m{m}(")));
                assert!(src.contains(&format!("kernel void exl3_v12_gemv_u4_1nt_k{k}_m{m}(")));
                assert!(src.contains(&format!("kernel void exl3_gated_coal_t1_k{k}_m{m}(")));
                assert!(src.contains(&format!(
                    "kernel void exl3_gated_coal_t1_interleaved_k{k}_m{m}("
                )));
                assert!(src.contains(&format!("kernel void exl3_gated_u4_1nt_k{k}_m{m}(")));
                assert!(src.contains(&format!("kernel void exl3_v12_gemm_coal_h16_t4_k{k}_m{m}(")));
                assert!(src.contains(&format!("kernel void exl3_v12_gemm_coal_h16_t8_k{k}_m{m}(")));
                assert!(src.contains(&format!(
                    "kernel void exl3_gated_coal_interleaved_t4_k{k}_m{m}("
                )));
                assert!(src.contains(&format!(
                    "kernel void exl3_gated_coal_interleaved_t8_k{k}_m{m}("
                )));
                assert!(src.contains(&format!("kernel void exl3_lm_head_topk_stage1_k{k}_m{m}(")));
            }
        }
        assert!(src.contains("kernel void exl3_v12_gemv_coal_generic("));
        assert!(src.contains("kernel void exl3_v12_gemv_coal_h16_generic("));
        assert!(src.contains("kernel void exl3_v12_gemm_coal_h16_t4_generic("));
        assert!(src.contains("kernel void exl3_v12_gemm_coal_h16_t8_generic("));
        assert!(src.contains("kernel void exl3_gated_coal_t1_generic("));
        assert!(src.contains("kernel void exl3_gated_coal("));
        assert!(src.contains("kernel void exl3_mma_few_coal("));
        assert!(src.contains("kernel void exl3_mma_few_coal_h16("));
        assert!(src.contains("kernel void exl3_gated_coal_interleaved_mt("));
        assert!(src.contains("kernel void exl3_gated_coal_interleaved_t4_generic("));
        assert!(src.contains("kernel void exl3_gated_coal_interleaved_t8_generic("));
        assert!(src.contains("kernel void exl3_lm_head_topk_stage1_generic("));
        assert!(src.contains("kernel void exl3_finish_gated_silu_prep_down_h16("));
        assert!(src.contains("kernel void rmsnorm_exl3_prep_wht128_h16("));
        assert!(src.contains("kernel void rmsnorm_exl3_prep_wht128_pair_h16("));

        if probe_metal_device(0).is_none() {
            return;
        }
        let ctx = MetalContext::open(0).expect("open metal");
        let lib = ctx.compile_library(&src).expect("compile exl3 msl");

        let rows = 256usize;
        let cols = 256usize;
        let n_tiles = rows / 16;
        let k_tiles = cols / 16;
        let k_bits = 4u32;
        let tile_words = (k_bits as usize) * 8;
        let trellis_tk_tn: Vec<u32> = (0..(k_tiles * n_tiles * tile_words))
            .map(|i| ((i as u32).wrapping_mul(0x9E37_79B9).wrapping_add(0x045D_9F3B)) ^ (i as u32))
            .collect();
        let mut trellis_tn_tk = vec![0u32; trellis_tk_tn.len()];
        for tn in 0..n_tiles {
            for tk in 0..k_tiles {
                let src_off = (tk * n_tiles + tn) * tile_words;
                let dst_off = (tn * k_tiles + tk) * tile_words;
                trellis_tn_tk[dst_off..dst_off + tile_words]
                    .copy_from_slice(&trellis_tk_tn[src_off..src_off + tile_words]);
            }
        }

        let x_rot: Vec<f32> = (0..4 * cols)
            .map(|i| (((i * 37 + 11) % 23) as f32 - 11.0) * 0.05)
            .collect();
        let svh_f16: Vec<u16> = (0..rows)
            .map(|i| half::f16::from_f32(0.8 + (i % 7) as f32 * 0.05).to_bits())
            .collect();
        let res_bf16: Vec<u16> = (0..rows)
            .map(|i| half::bf16::from_f32(((i % 11) as f32 - 5.0) * 0.1).to_bits())
            .collect();

        let x_dev = ctx.upload_pod(&x_rot).unwrap();
        let tr_tk_dev = ctx.upload_pod(&trellis_tk_tn).unwrap();
        let tr_tn_dev = ctx.upload_pod(&trellis_tn_tk).unwrap();
        let svh_dev = ctx.upload_pod(&svh_f16).unwrap();
        let res_dev = ctx.upload_pod(&res_bf16).unwrap();
        let part_ref_dev = ctx.alloc_zeroed(4 * rows * 4).unwrap();
        let out_ref_dev = ctx.alloc_zeroed(4 * rows * 2).unwrap();
        let out_coal_dev = ctx.alloc_zeroed(4 * rows * 2).unwrap();
        let out_res_dev = ctx.alloc_zeroed(4 * rows * 2).unwrap();
        let dummy_f32_dev = ctx.alloc_zeroed(rows * 4).unwrap();

        let gemv_ref = lib.pipeline("exl3_v12_gemv_k4_m0").unwrap();
        let finish_pso = lib.pipeline("exl3_finish_wht128_svh").unwrap();
        let gemv_coal = lib.pipeline("exl3_v12_gemv_coal_k4_m0").unwrap();

        let p_t1 = MslExl3LinearParams {
            t_count: 1,
            rows: rows as u32,
            cols: cols as u32,
            k_bits,
            cb_id: 0,
            epilogue: 0,
            k_splits: 1,
            _pad0: 0,
        };
        let p_res = MslExl3LinearParams { epilogue: 4, ..p_t1 };

        let mut cmd = ctx.command_buffer().unwrap();
        {
            let mut enc = cmd.compute_encoder().unwrap();
            enc.set_pipeline(&gemv_ref);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &tr_tk_dev, 0);
            enc.set_buffer(2, &part_ref_dev, 0);
            enc.set_bytes(3, &p_t1);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles, 1), MtlSize::grid_1d(128));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&finish_pso);
            enc.set_buffer(0, &part_ref_dev, 0);
            enc.set_buffer(1, &svh_dev, 0);
            enc.set_buffer(2, &out_ref_dev, 0);
            enc.set_buffer(3, &dummy_f32_dev, 0);
            enc.set_bytes(4, &p_t1);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));

            enc.set_pipeline(&gemv_coal);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &tr_tn_dev, 0);
            enc.set_buffer(2, &svh_dev, 0);
            enc.set_buffer(3, &out_coal_dev, 0);
            enc.set_buffer(4, &dummy_f32_dev, 0);
            enc.set_buffer(5, &res_dev, 0);
            enc.set_bytes(6, &p_t1);
            enc.dispatch_threadgroups(MtlSize::grid_1d(rows / 128), MtlSize::grid_1d(128));

            enc.set_pipeline(&gemv_coal);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &tr_tn_dev, 0);
            enc.set_buffer(2, &svh_dev, 0);
            enc.set_buffer(3, &out_res_dev, 0);
            enc.set_buffer(4, &dummy_f32_dev, 0);
            enc.set_buffer(5, &res_dev, 0);
            enc.set_bytes(6, &p_res);
            enc.dispatch_threadgroups(MtlSize::grid_1d(rows / 128), MtlSize::grid_1d(128));
            enc.end();
        }
        cmd.commit_and_wait().unwrap();

        let mut got_ref = vec![0u16; rows];
        let mut got_coal = vec![0u16; rows];
        let mut got_res = vec![0u16; rows];
        out_ref_dev.read_pod(0, &mut got_ref).unwrap();
        out_coal_dev.read_pod(0, &mut got_coal).unwrap();
        out_res_dev.read_pod(0, &mut got_res).unwrap();
        assert_eq!(got_coal, got_ref, "exl3_v12_gemv_coal_k4_m0 must match v12+finish");
        for i in 0..rows {
            let ref_f = half::bf16::from_bits(got_ref[i]).to_f32();
            let res_f = half::bf16::from_bits(res_bf16[i]).to_f32();
            let expected = ref_f + res_f;
            let got = half::bf16::from_bits(got_res[i]).to_f32();
            let tol = expected.abs() * 0.02 + 0.05;
            let diff = (got - expected).abs();
            assert!(diff <= tol, "residual mismatch at {i}: diff={diff} tol={tol}");
        }

        // Verify T=4 exl3_mma_few_coal + exl3_finish_wht128_svh against exl3_mma_gemm_8x8.
        let mma_ref = lib.pipeline("exl3_mma_gemm_8x8").unwrap();
        let mma_coal = lib.pipeline("exl3_mma_few_coal").unwrap();
        let p_t4 = MslExl3LinearParams { t_count: 4, ..p_t1 };
        let mut cmd = ctx.command_buffer().unwrap();
        {
            let mut enc = cmd.compute_encoder().unwrap();
            enc.set_pipeline(&mma_ref);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &tr_tk_dev, 0);
            enc.set_buffer(2, &part_ref_dev, 0);
            enc.set_bytes(3, &p_t4);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles, 1), MtlSize::grid_1d(128));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&finish_pso);
            enc.set_buffer(0, &part_ref_dev, 0);
            enc.set_buffer(1, &svh_dev, 0);
            enc.set_buffer(2, &out_ref_dev, 0);
            enc.set_buffer(3, &dummy_f32_dev, 0);
            enc.set_bytes(4, &p_t4);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 4), MtlSize::grid_1d(32));

            enc.set_pipeline(&mma_coal);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &tr_tn_dev, 0);
            enc.set_buffer(2, &part_ref_dev, 0);
            enc.set_bytes(3, &p_t4);
            enc.dispatch_threadgroups(MtlSize::grid_3d(n_tiles, 1, 1), MtlSize::grid_1d(128));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&finish_pso);
            enc.set_buffer(0, &part_ref_dev, 0);
            enc.set_buffer(1, &svh_dev, 0);
            enc.set_buffer(2, &out_coal_dev, 0);
            enc.set_buffer(3, &dummy_f32_dev, 0);
            enc.set_bytes(4, &p_t4);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 4), MtlSize::grid_1d(32));
            enc.end();
        }
        cmd.commit_and_wait().unwrap();
        let mut got_ref4 = vec![0u16; 4 * rows];
        let mut got_coal4 = vec![0u16; 4 * rows];
        out_ref_dev.read_pod(0, &mut got_ref4).unwrap();
        out_coal_dev.read_pod(0, &mut got_coal4).unwrap();
        assert_eq!(got_coal4, got_ref4, "exl3_mma_few_coal must match exl3_mma_gemm_8x8");

        // Verify exl3_gated_coal at T=1 and T=4 against dual v12 + exl3_finish_gated_wht128_svh.
        let gated_coal = lib.pipeline("exl3_gated_coal").unwrap();
        let finish_gated = lib.pipeline("exl3_finish_gated_wht128_svh").unwrap();
        let part_u_dev = ctx.alloc_zeroed(4 * rows * 4).unwrap();
        let gp_t1 = MslExl3GatedParams {
            t_count: 1,
            inter: rows as u32,
            cols: cols as u32,
            gate_k_bits: k_bits,
            gate_cb_id: 0,
            up_k_bits: k_bits,
            up_cb_id: 0,
            epilogue: 2,
            _pad0: 1,
            _pad1: 0,
        };
        let gp_t4 = MslExl3GatedParams { t_count: 4, ..gp_t1 };
        for (t_val, gp) in [(1usize, gp_t1), (4usize, gp_t4)] {
            let p_l = MslExl3LinearParams { t_count: t_val as u32, ..p_t1 };
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                if t_val == 1 {
                    enc.set_pipeline(&gemv_ref);
                    enc.set_buffer(0, &x_dev, 0);
                    enc.set_buffer(1, &tr_tk_dev, 0);
                    enc.set_buffer(2, &part_ref_dev, 0);
                    enc.set_bytes(3, &p_l);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles, 1), MtlSize::grid_1d(128));
                    enc.set_pipeline(&gemv_ref);
                    enc.set_buffer(0, &x_dev, 0);
                    enc.set_buffer(1, &tr_tk_dev, 0);
                    enc.set_buffer(2, &part_u_dev, 0);
                    enc.set_bytes(3, &p_l);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles, 1), MtlSize::grid_1d(128));
                } else {
                    enc.set_pipeline(&mma_ref);
                    enc.set_buffer(0, &x_dev, 0);
                    enc.set_buffer(1, &tr_tk_dev, 0);
                    enc.set_buffer(2, &part_ref_dev, 0);
                    enc.set_bytes(3, &p_l);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles, 1), MtlSize::grid_1d(128));
                    enc.set_pipeline(&mma_ref);
                    enc.set_buffer(0, &x_dev, 0);
                    enc.set_buffer(1, &tr_tk_dev, 0);
                    enc.set_buffer(2, &part_u_dev, 0);
                    enc.set_bytes(3, &p_l);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles, 1), MtlSize::grid_1d(128));
                }
                enc.memory_barrier_buffers();

                enc.set_pipeline(&finish_gated);
                enc.set_buffer(0, &part_ref_dev, 0);
                enc.set_buffer(1, &part_u_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &svh_dev, 0);
                enc.set_buffer(4, &out_ref_dev, 0);
                enc.set_bytes(5, &gp);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, t_val), MtlSize::grid_1d(32));

                enc.set_pipeline(&gated_coal);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &x_dev, 0);
                enc.set_buffer(2, &tr_tn_dev, 0);
                enc.set_buffer(3, &tr_tn_dev, 0);
                enc.set_buffer(4, &svh_dev, 0);
                enc.set_buffer(5, &svh_dev, 0);
                enc.set_buffer(6, &out_coal_dev, 0);
                enc.set_bytes(7, &gp);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d(rows / 128, t_val.div_ceil(4)),
                    MtlSize::grid_1d(256),
                );
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
            let mut g_ref = vec![0u16; t_val * rows];
            let mut g_coal = vec![0u16; t_val * rows];
            out_ref_dev.read_pod(0, &mut g_ref).unwrap();
            out_coal_dev.read_pod(0, &mut g_coal).unwrap();
            for i in 0..g_ref.len() {
                let r_f = half::bf16::from_bits(g_ref[i]).to_f32();
                let c_f = half::bf16::from_bits(g_coal[i]).to_f32();
                let tol = r_f.abs() * 0.015 + 0.05;
                let d = (r_f - c_f).abs();
                assert!(d <= tol, "exl3_gated_coal T={t_val} idx={i}: ref={r_f} coal={c_f} d={d} tol={tol}");
            }
        }

        // Verify exl3_v12_gemv_coal_k4_m0 (k_splits=4) and exl3_gated_coal_t1_k4_m0 (ks=1 and ks=4).
        let p_t1_ks4 = MslExl3LinearParams { k_splits: 4, ..p_t1 };
        let gp_t1_ks4 = MslExl3GatedParams { _pad0: 4, ..gp_t1 };
        let gated_t1_k4 = lib.pipeline("exl3_gated_coal_t1_k4_m0").unwrap();
        let gated_t1_gen = lib.pipeline("exl3_gated_coal_t1_generic").unwrap();
        let mut cmd_s3 = ctx.command_buffer().unwrap();
        {
            let mut enc = cmd_s3.compute_encoder().unwrap();
            enc.set_pipeline(&gemv_coal);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &tr_tn_dev, 0);
            enc.set_buffer(2, &svh_dev, 0);
            enc.set_buffer(3, &out_coal_dev, 0);
            enc.set_buffer(4, &part_ref_dev, 0);
            enc.set_buffer(5, &res_dev, 0);
            enc.set_bytes(6, &p_t1_ks4);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles, 4), MtlSize::grid_1d(128));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&finish_pso);
            enc.set_buffer(0, &part_ref_dev, 0);
            enc.set_buffer(1, &svh_dev, 0);
            enc.set_buffer(2, &out_coal_dev, 0);
            enc.set_buffer(3, &dummy_f32_dev, 0);
            enc.set_bytes(4, &p_t1_ks4);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));
            enc.end();
        }
        cmd_s3.commit_and_wait().unwrap();
        let mut got_ks4 = vec![0u16; rows];
        out_coal_dev.read_pod(0, &mut got_ks4).unwrap();
        assert_eq!(got_ks4, got_ref, "exl3_v12_gemv_coal_k4_m0 ks=4 mismatch vs v12");

        for (name, pso) in [
            ("exl3_gated_coal_t1_k4_m0", &gated_t1_k4),
            ("exl3_gated_coal_t1_generic", &gated_t1_gen),
        ] {
            let mut cmd_g = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd_g.compute_encoder().unwrap();
                enc.set_pipeline(pso);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &x_dev, 0);
                enc.set_buffer(2, &tr_tn_dev, 0);
                enc.set_buffer(3, &tr_tn_dev, 0);
                enc.set_buffer(4, &svh_dev, 0);
                enc.set_buffer(5, &svh_dev, 0);
                enc.set_buffer(6, &out_ref_dev, 0);
                enc.set_buffer(7, &part_ref_dev, 0);
                enc.set_buffer(8, &part_u_dev, 0);
                enc.set_bytes(9, &gp_t1);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(256));

                enc.set_pipeline(pso);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &x_dev, 0);
                enc.set_buffer(2, &tr_tn_dev, 0);
                enc.set_buffer(3, &tr_tn_dev, 0);
                enc.set_buffer(4, &svh_dev, 0);
                enc.set_buffer(5, &svh_dev, 0);
                enc.set_buffer(6, &out_coal_dev, 0);
                enc.set_buffer(7, &part_ref_dev, 0);
                enc.set_buffer(8, &part_u_dev, 0);
                enc.set_bytes(9, &gp_t1_ks4);
                enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles, 4), MtlSize::grid_1d(128));
                enc.memory_barrier_buffers();

                enc.set_pipeline(&finish_gated);
                enc.set_buffer(0, &part_ref_dev, 0);
                enc.set_buffer(1, &part_u_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &svh_dev, 0);
                enc.set_buffer(4, &out_coal_dev, 0);
                enc.set_bytes(5, &gp_t1_ks4);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));
                enc.end();
            }
            cmd_g.commit_and_wait().unwrap();
            let mut g_ks1 = vec![0u16; rows];
            let mut g_ks4 = vec![0u16; rows];
            out_ref_dev.read_pod(0, &mut g_ks1).unwrap();
            out_coal_dev.read_pod(0, &mut g_ks4).unwrap();
            for i in 0..rows {
                let f1 = half::bf16::from_bits(g_ks1[i]).to_f32();
                let f4 = half::bf16::from_bits(g_ks4[i]).to_f32();
                let tol = f1.abs() * 0.01 + 1e-3;
                assert!(
                    (f1 - f4).abs() <= tol,
                    "{name} ks=1 vs ks=4 idx={i}: ks1={f1} ks4={f4} tol={tol}"
                );
            }
        }
    }

    #[test]
    fn round4_exl3_h16_o1_mul1_interleaved_and_fused_rmsnorm_parity() {
        for u in 0u16..=1020 {
            let lo = half::f16::from_bits(0x3C00u16 + u).to_f32() * 1024.0f32;
            let hi = half::f16::from_bits(0x6400u16 + u).to_f32();
            assert_eq!(lo.to_bits(), hi.to_bits(), "0x3C00u exactness u={u}");
        }
        if probe_metal_device(0).is_none() {
            return;
        }

        let ctx = MetalContext::open(0).expect("open metal");
        let src = build_msl_exl3_module();
        let lib = ctx.compile_library(&src).expect("compile exl3 msl");

        let rows = 256usize;
        let cols = 256usize;
        let t_max = 10usize;
        let n_tiles = rows / 16;
        let k_tiles = cols / 16;
        let k_bits = 4u32;
        let tile_words = (k_bits as usize) * 8;

        let make_trellis_tn = |seed: u32| -> Vec<u32> {
            let mut v = vec![0u32; n_tiles * k_tiles * tile_words];
            for tn in 0..n_tiles {
                for tk in 0..k_tiles {
                    let dst = (tn * k_tiles + tk) * tile_words;
                    for w in 0..tile_words {
                        let idx = (tn * k_tiles + tk) * tile_words + w;
                        v[dst + w] = (idx as u32)
                            .wrapping_mul(seed)
                            .wrapping_add(0x045D_9F3B)
                            ^ (idx as u32);
                    }
                }
            }
            v
        };
        let trellis_g_tn = make_trellis_tn(0x9E37_79B9);
        let trellis_u_tn = make_trellis_tn(0x85EB_CA6B);
        let mut trellis_gu_inter = vec![0u32; trellis_g_tn.len() * 2];
        for tn in 0..n_tiles {
            for tk in 0..k_tiles {
                let s_off = (tn * k_tiles + tk) * tile_words;
                let d_off = s_off * 2;
                trellis_gu_inter[d_off..d_off + tile_words]
                    .copy_from_slice(&trellis_g_tn[s_off..s_off + tile_words]);
                trellis_gu_inter[d_off + tile_words..d_off + tile_words * 2]
                    .copy_from_slice(&trellis_u_tn[s_off..s_off + tile_words]);
            }
        }

        let x_bf16: Vec<u16> = (0..t_max * cols)
            .map(|i| half::bf16::from_f32((((i * 29 + 7) % 31) as f32 - 15.0) * 0.04).to_bits())
            .collect();
        let norm_w_f32: Vec<f32> = (0..cols)
            .map(|i| 0.75 + (i % 13) as f32 * 0.04)
            .collect();
        let suh_a: Vec<u16> = (0..cols)
            .map(|i| half::f16::from_f32(if i % 3 == 0 { 1.0 } else { -1.0 }).to_bits())
            .collect();
        let suh_b: Vec<u16> = (0..cols)
            .map(|i| half::f16::from_f32(if i % 5 < 2 { -1.0 } else { 1.0 }).to_bits())
            .collect();
        let suh_c: Vec<u16> = (0..cols)
            .map(|i| half::f16::from_f32(if (i / 4) % 2 == 0 { 1.0 } else { -1.0 }).to_bits())
            .collect();
        let svh_f16: Vec<u16> = (0..rows)
            .map(|i| half::f16::from_f32(0.8 + (i % 7) as f32 * 0.05).to_bits())
            .collect();
        let down_suh: Vec<u16> = (0..rows)
            .map(|i| half::f16::from_f32(if i % 2 == 0 { 1.0 } else { -1.0 }).to_bits())
            .collect();
        let res_bf16: Vec<u16> = (0..rows)
            .map(|i| half::bf16::from_f32(((i % 11) as f32 - 5.0) * 0.1).to_bits())
            .collect();

        let x_bf16_dev = ctx.upload_pod(&x_bf16).unwrap();
        let norm_w_dev = ctx.upload_pod(&norm_w_f32).unwrap();
        let suh_a_dev = ctx.upload_pod(&suh_a).unwrap();
        let suh_b_dev = ctx.upload_pod(&suh_b).unwrap();
        let suh_c_dev = ctx.upload_pod(&suh_c).unwrap();
        let svh_dev = ctx.upload_pod(&svh_f16).unwrap();
        let down_suh_dev = ctx.upload_pod(&down_suh).unwrap();
        let res_dev = ctx.upload_pod(&res_bf16).unwrap();
        let tr_g_dev = ctx.upload_pod(&trellis_g_tn).unwrap();
        let tr_gu_dev = ctx.upload_pod(&trellis_gu_inter).unwrap();

        let xa_f32_dev = ctx.alloc_zeroed(t_max * cols * 4).unwrap();
        let xb_f32_dev = ctx.alloc_zeroed(t_max * cols * 4).unwrap();
        let xc_f32_dev = ctx.alloc_zeroed(t_max * cols * 4).unwrap();
        let xa_h16_dev = ctx.alloc_zeroed(t_max * cols * 2).unwrap();
        let xb_h16_dev = ctx.alloc_zeroed(t_max * cols * 2).unwrap();
        let xc_h16_dev = ctx.alloc_zeroed(t_max * cols * 2).unwrap();
        let x_norm_dev = ctx.alloc_zeroed(t_max * cols * 2).unwrap();
        let x_norm_pair_dev = ctx.alloc_zeroed(t_max * cols * 2).unwrap();
        let x_norm_a_h16_dev = ctx.alloc_zeroed(t_max * cols * 2).unwrap();
        let x_norm_b_h16_dev = ctx.alloc_zeroed(t_max * cols * 2).unwrap();
        let x_norm_ref_h16_dev = ctx.alloc_zeroed(t_max * cols * 2).unwrap();
        let part_ref_dev = ctx.alloc_zeroed(t_max * 4 * rows * 4).unwrap();
        let part_g_dev = ctx.alloc_zeroed(t_max * 4 * rows * 4).unwrap();
        let part_u_dev = ctx.alloc_zeroed(t_max * 4 * rows * 4).unwrap();
        let out_ref_dev = ctx.alloc_zeroed(t_max * rows * 2).unwrap();
        let out_test_dev = ctx.alloc_zeroed(t_max * rows * 2).unwrap();
        let out_f32_ref_dev = ctx.alloc_zeroed(rows * 4).unwrap();
        let out_f32_test_dev = ctx.alloc_zeroed(rows * 4).unwrap();
        let down_ref_h16_dev = ctx.alloc_zeroed(t_max * rows * 2).unwrap();
        let down_test_h16_dev = ctx.alloc_zeroed(t_max * rows * 2).unwrap();
        let dummy_f32_dev = ctx.alloc_zeroed(rows * 4).unwrap();

        // 1. Prep WHT-128 h16 (single/pair/triple) + fused RMSNorm+prep parity.
        let prep_triple_f32 = lib.pipeline("exl3_prep_wht128_triple_bf16").unwrap();
        let prep_h16 = lib.pipeline("exl3_prep_wht128_h16").unwrap();
        let prep_pair_h16 = lib.pipeline("exl3_prep_wht128_pair_h16").unwrap();
        let prep_triple_h16 = lib.pipeline("exl3_prep_wht128_triple_h16").unwrap();
        let rms_prep_h16 = lib.pipeline("rmsnorm_exl3_prep_wht128_h16").unwrap();
        let rms_prep_pair_h16 = lib.pipeline("rmsnorm_exl3_prep_wht128_pair_h16").unwrap();

        let p_prep = MslExl3LinearParams {
            t_count: 4,
            rows: rows as u32,
            cols: cols as u32,
            k_bits,
            cb_id: 0,
            epilogue: 0,
            k_splits: 1,
            _pad0: 0,
        };
        let p_norm = MslNormParams {
            t_count: 4,
            h_dim: cols as u32,
            has_weight: 1,
            has_next: 1,
            has_next_weight: 0,
            eps: 1e-5,
            add_one: 0.0,
            layer_scalar: 1.0,
        };
        let mut cmd = ctx.command_buffer().unwrap();
        {
            let mut enc = cmd.compute_encoder().unwrap();
            enc.set_pipeline(&prep_triple_f32);
            enc.set_buffer(0, &x_bf16_dev, 0);
            enc.set_buffer(1, &suh_a_dev, 0);
            enc.set_buffer(2, &suh_b_dev, 0);
            enc.set_buffer(3, &suh_c_dev, 0);
            enc.set_buffer(4, &xa_f32_dev, 0);
            enc.set_buffer(5, &xb_f32_dev, 0);
            enc.set_buffer(6, &xc_f32_dev, 0);
            enc.set_bytes(7, &p_prep);
            enc.dispatch_threadgroups(MtlSize::grid_2d(1, 4), MtlSize::grid_1d(128));

            enc.set_pipeline(&prep_triple_h16);
            enc.set_buffer(0, &x_bf16_dev, 0);
            enc.set_buffer(1, &suh_a_dev, 0);
            enc.set_buffer(2, &suh_b_dev, 0);
            enc.set_buffer(3, &suh_c_dev, 0);
            enc.set_buffer(4, &xa_h16_dev, 0);
            enc.set_buffer(5, &xb_h16_dev, 0);
            enc.set_buffer(6, &xc_h16_dev, 0);
            enc.set_bytes(7, &p_prep);
            enc.dispatch_threadgroups(MtlSize::grid_2d(1, 4), MtlSize::grid_1d(128));

            enc.set_pipeline(&rms_prep_h16);
            enc.set_buffer(0, &x_bf16_dev, 0);
            enc.set_buffer(1, &norm_w_dev, 0);
            enc.set_buffer(2, &suh_a_dev, 0);
            enc.set_buffer(3, &x_norm_a_h16_dev, 0);
            enc.set_buffer(4, &x_norm_dev, 0);
            enc.set_bytes(5, &p_norm);
            enc.dispatch_threadgroups(MtlSize::grid_2d(4, 1), MtlSize::grid_1d(256));

            enc.set_pipeline(&rms_prep_pair_h16);
            enc.set_buffer(0, &x_bf16_dev, 0);
            enc.set_buffer(1, &norm_w_dev, 0);
            enc.set_buffer(2, &suh_a_dev, 0);
            enc.set_buffer(3, &suh_b_dev, 0);
            enc.set_buffer(4, &x_norm_a_h16_dev, 0);
            enc.set_buffer(5, &x_norm_b_h16_dev, 0);
            enc.set_buffer(6, &x_norm_pair_dev, 0);
            enc.set_bytes(7, &p_norm);
            enc.dispatch_threadgroups(MtlSize::grid_2d(4, 1), MtlSize::grid_1d(256));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&prep_pair_h16);
            enc.set_buffer(0, &x_norm_dev, 0);
            enc.set_buffer(1, &suh_a_dev, 0);
            enc.set_buffer(2, &suh_b_dev, 0);
            enc.set_buffer(3, &x_norm_ref_h16_dev, 0);
            enc.set_buffer(4, &down_ref_h16_dev, 0);
            enc.set_bytes(5, &p_prep);
            enc.dispatch_threadgroups(MtlSize::grid_2d(1, 4), MtlSize::grid_1d(128));
            enc.end();
        }
        cmd.commit_and_wait().unwrap();

        let mut xa_f32 = vec![0f32; 4 * cols];
        let mut xb_f32 = vec![0f32; 4 * cols];
        let mut xc_f32 = vec![0f32; 4 * cols];
        let mut xa_h16 = vec![0u16; 4 * cols];
        let mut xb_h16 = vec![0u16; 4 * cols];
        let mut xc_h16 = vec![0u16; 4 * cols];
        xa_f32_dev.read_pod(0, &mut xa_f32).unwrap();
        xb_f32_dev.read_pod(0, &mut xb_f32).unwrap();
        xc_f32_dev.read_pod(0, &mut xc_f32).unwrap();
        xa_h16_dev.read_pod(0, &mut xa_h16).unwrap();
        xb_h16_dev.read_pod(0, &mut xb_h16).unwrap();
        xc_h16_dev.read_pod(0, &mut xc_h16).unwrap();
        for (tag, f_v, h_v) in [
            ("triple_a", &xa_f32, &xa_h16),
            ("triple_b", &xb_f32, &xb_h16),
            ("triple_c", &xc_f32, &xc_h16),
        ] {
            for i in 0..4 * cols {
                let hv = half::f16::from_bits(h_v[i]).to_f32();
                let tol = f_v[i].abs() * 0.005 + 1e-3;
                assert!((f_v[i] - hv).abs() <= tol, "{tag} i={i}: ref={} h16={hv}", f_v[i]);
            }
        }

        let mut xn0 = vec![0u16; 4 * cols];
        let mut xn1 = vec![0u16; 4 * cols];
        let mut r_a = vec![0u16; 4 * cols];
        let mut r_b = vec![0u16; 4 * cols];
        let mut ref_a = vec![0u16; 4 * cols];
        let mut ref_b = vec![0u16; 4 * cols];
        x_norm_dev.read_pod(0, &mut xn0).unwrap();
        x_norm_pair_dev.read_pod(0, &mut xn1).unwrap();
        x_norm_a_h16_dev.read_pod(0, &mut r_a).unwrap();
        x_norm_b_h16_dev.read_pod(0, &mut r_b).unwrap();
        x_norm_ref_h16_dev.read_pod(0, &mut ref_a).unwrap();
        down_ref_h16_dev.read_pod(0, &mut ref_b).unwrap();
        assert_eq!(xn0, xn1, "rmsnorm out_norm_bf16 single vs pair");
        for t in 0..4 {
            let row = &x_bf16[t * cols..(t + 1) * cols];
            let sq: f32 = row.iter().map(|&b| {
                let v = half::bf16::from_bits(b).to_f32();
                v * v
            }).sum();
            let inv = 1.0 / (sq / cols as f32 + 1e-5).sqrt();
            for c in 0..cols {
                let cpu_v = half::bf16::from_bits(row[c]).to_f32() * inv * norm_w_f32[c];
                let gpu_v = half::bf16::from_bits(xn0[t * cols + c]).to_f32();
                assert!((cpu_v - gpu_v).abs() <= cpu_v.abs() * 0.01 + 1e-3);
                let ha = half::f16::from_bits(r_a[t * cols + c]).to_f32();
                let hb = half::f16::from_bits(r_b[t * cols + c]).to_f32();
                let ra = half::f16::from_bits(ref_a[t * cols + c]).to_f32();
                let rb = half::f16::from_bits(ref_b[t * cols + c]).to_f32();
                assert!((ha - ra).abs() <= ra.abs() * 0.01 + 5e-3, "rms_prep_a t={t} c={c}");
                assert!((hb - rb).abs() <= rb.abs() * 0.01 + 5e-3, "rms_prep_b t={t} c={c}");
            }
        }

        // Convert x_rot_h16 for all t_max tokens and also upload exact FP32 equivalent so we isolate O(1) 0x3C00u math.
        let p_prep_all = MslExl3LinearParams { t_count: t_max as u32, ..p_prep };
        let mut cmd_p = ctx.command_buffer().unwrap();
        {
            let mut enc = cmd_p.compute_encoder().unwrap();
            enc.set_pipeline(&prep_pair_h16);
            enc.set_buffer(0, &x_bf16_dev, 0);
            enc.set_buffer(1, &suh_a_dev, 0);
            enc.set_buffer(2, &suh_b_dev, 0);
            enc.set_buffer(3, &xa_h16_dev, 0);
            enc.set_buffer(4, &xb_h16_dev, 0);
            enc.set_bytes(5, &p_prep_all);
            enc.dispatch_threadgroups(MtlSize::grid_2d(1, t_max), MtlSize::grid_1d(128));
            enc.end();
        }
        cmd_p.commit_and_wait().unwrap();
        let mut xa_h16_all = vec![0u16; t_max * cols];
        xa_h16_dev.read_pod(0, &mut xa_h16_all).unwrap();
        let xa_h16_as_f32: Vec<f32> = xa_h16_all
            .iter()
            .map(|&u| half::f16::from_bits(u).to_f32())
            .collect();
        let xa_h16_as_f32_dev = ctx.upload_pod(&xa_h16_as_f32).unwrap();

        // 2. T=1 O(1) 0x3C00u mul1 GEMV h16 (ks=1 ep=1/0/4, ks=4, generic) vs FP32 v12_gemv_coal.
        let finish_pso = lib.pipeline("exl3_finish_wht128_svh").unwrap();
        let gemv_h16_gen = lib.pipeline("exl3_v12_gemv_coal_h16_generic").unwrap();
        for (m, cb_id) in [(0u32, 0u32), (1u32, 2u32)] {
            let ref_pso = lib.pipeline(&format!("exl3_v12_gemv_coal_k4_m{m}")).unwrap();
            let h16_pso = lib.pipeline(&format!("exl3_v12_gemv_coal_h16_k4_m{m}")).unwrap();
            let p_ep1 = MslExl3LinearParams {
                t_count: 1,
                rows: rows as u32,
                cols: cols as u32,
                k_bits,
                cb_id,
                epilogue: 1,
                k_splits: 1,
                _pad0: 0,
            };
            let p_ep4 = MslExl3LinearParams { epilogue: 4, ..p_ep1 };
            let p_ks4 = MslExl3LinearParams { epilogue: 0, k_splits: 4, ..p_ep1 };

            let mut cmd_g = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd_g.compute_encoder().unwrap();
                enc.set_pipeline(&ref_pso);
                enc.set_buffer(0, &xa_h16_as_f32_dev, 0);
                enc.set_buffer(1, &tr_g_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &out_ref_dev, 0);
                enc.set_buffer(4, &out_f32_ref_dev, 0);
                enc.set_buffer(5, &res_dev, 0);
                enc.set_bytes(6, &p_ep1);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(128));

                enc.set_pipeline(&h16_pso);
                enc.set_buffer(0, &xa_h16_dev, 0);
                enc.set_buffer(1, &tr_g_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &out_test_dev, 0);
                enc.set_buffer(4, &out_f32_test_dev, 0);
                enc.set_buffer(5, &res_dev, 0);
                enc.set_bytes(6, &p_ep1);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(128));

                enc.set_pipeline(&ref_pso);
                enc.set_buffer(0, &xa_h16_as_f32_dev, 0);
                enc.set_buffer(3, &out_ref_dev, 0);
                enc.set_buffer(4, &out_f32_ref_dev, 0);
                enc.set_bytes(6, &p_ep4);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(128));

                enc.set_pipeline(&h16_pso);
                enc.set_buffer(0, &xa_h16_dev, 0);
                enc.set_buffer(3, &out_test_dev, 0);
                enc.set_buffer(4, &out_f32_test_dev, 0);
                enc.set_bytes(6, &p_ep4);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(128));
                enc.end();
            }
            cmd_g.commit_and_wait().unwrap();

            let mut f32_r = vec![0f32; rows];
            let mut f32_t = vec![0f32; rows];
            let mut bf_r = vec![0u16; rows];
            let mut bf_t = vec![0u16; rows];
            out_f32_ref_dev.read_pod(0, &mut f32_r).unwrap();
            out_f32_test_dev.read_pod(0, &mut f32_t).unwrap();
            out_ref_dev.read_pod(0, &mut bf_r).unwrap();
            out_test_dev.read_pod(0, &mut bf_t).unwrap();
            for i in 0..rows {
                let f32_tol = f32_r[i].abs() * 0.005 + 5e-3;
                assert!(
                    (f32_r[i] - f32_t[i]).abs() <= f32_tol,
                    "gemv_h16 m={m} f32 idx={i}: ref={} got={} tol={f32_tol}",
                    f32_r[i],
                    f32_t[i]
                );
                let br = half::bf16::from_bits(bf_r[i]).to_f32();
                let bt = half::bf16::from_bits(bf_t[i]).to_f32();
                let bf_tol = br.abs() * 0.01 + 5e-3;
                assert!(
                    (br - bt).abs() <= bf_tol,
                    "gemv_h16 m={m} bf16 idx={i}: ref={br} got={bt} tol={bf_tol}"
                );
            }

            // Verify ks=4 (2 N-tiles per TG) + generic fallback against ks=1 ep=4 reference without residual.
            let p_ep0 = MslExl3LinearParams { epilogue: 0, ..p_ep1 };
            let mut cmd_k = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd_k.compute_encoder().unwrap();
                enc.set_pipeline(&ref_pso);
                enc.set_buffer(0, &xa_h16_as_f32_dev, 0);
                enc.set_buffer(1, &tr_g_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &out_ref_dev, 0);
                enc.set_buffer(4, &dummy_f32_dev, 0);
                enc.set_buffer(5, &res_dev, 0);
                enc.set_bytes(6, &p_ep0);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(128));

                enc.set_pipeline(&h16_pso);
                enc.set_buffer(0, &xa_h16_dev, 0);
                enc.set_buffer(1, &tr_g_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &out_test_dev, 0);
                enc.set_buffer(4, &part_g_dev, 0);
                enc.set_buffer(5, &res_dev, 0);
                enc.set_bytes(6, &p_ks4);
                enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles.div_ceil(2), 4), MtlSize::grid_1d(128));
                enc.memory_barrier_buffers();

                enc.set_pipeline(&finish_pso);
                enc.set_buffer(0, &part_g_dev, 0);
                enc.set_buffer(1, &svh_dev, 0);
                enc.set_buffer(2, &out_test_dev, 0);
                enc.set_buffer(3, &dummy_f32_dev, 0);
                enc.set_bytes(4, &p_ks4);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));
                enc.end();
            }
            cmd_k.commit_and_wait().unwrap();
            out_ref_dev.read_pod(0, &mut bf_r).unwrap();
            out_test_dev.read_pod(0, &mut bf_t).unwrap();
            for i in 0..rows {
                let br = half::bf16::from_bits(bf_r[i]).to_f32();
                let bt = half::bf16::from_bits(bf_t[i]).to_f32();
                assert!((br - bt).abs() <= br.abs() * 0.01 + 5e-3, "gemv_h16 ks=4 m={m} idx={i}: br={br} bt={bt}");
            }

            let mut cmd_gen = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd_gen.compute_encoder().unwrap();
                enc.set_pipeline(&gemv_h16_gen);
                enc.set_buffer(0, &xa_h16_dev, 0);
                enc.set_buffer(1, &tr_g_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &out_test_dev, 0);
                enc.set_buffer(4, &out_f32_test_dev, 0);
                enc.set_buffer(5, &res_dev, 0);
                enc.set_bytes(6, &p_ep1);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(128));
                enc.end();
            }
            cmd_gen.commit_and_wait().unwrap();
            out_f32_test_dev.read_pod(0, &mut f32_t).unwrap();
            for i in 0..rows {
                let f32_tol = f32_r[i].abs() * 0.005 + 5e-3;
                assert!(
                    (f32_r[i] - f32_t[i]).abs() <= f32_tol,
                    "gemv_h16_generic m={m} idx={i}: ref={} got={} tol={f32_tol}",
                    f32_r[i],
                    f32_t[i]
                );
            }
        }

        // 3. Interleaved [tn, tk, 2] T=1 gated (ks=1 ep=bf16, ks=1 fused down_suh, ks=4 + finish_silu_prep_down_h16).
        let gated_ref = lib.pipeline("exl3_gated_coal").unwrap();
        let finish_down = lib.pipeline("exl3_finish_gated_silu_prep_down_h16").unwrap();
        let tr_u_dev = ctx.upload_pod(&trellis_u_tn).unwrap();
        for (m, cb) in [(0u32, 0u32), (1u32, 2u32)] {
            let inter_pso = lib
                .pipeline(&format!("exl3_gated_coal_t1_interleaved_k4_m{m}"))
                .unwrap();
            let gp_ref = MslExl3GatedParams {
                t_count: 1,
                cols: cols as u32,
                inter: rows as u32,
                gate_k_bits: k_bits,
                up_k_bits: k_bits,
                gate_cb_id: cb,
                up_cb_id: cb,
                epilogue: 2,
                _pad0: 1,
                _pad1: 0,
            };
            let gp_fused_down = MslExl3GatedParams { _pad1: 1, ..gp_ref };
            let gp_ks4 = MslExl3GatedParams { _pad0: 4, _pad1: 0, ..gp_ref };
            let p_down_prep = MslExl3LinearParams {
                t_count: 1,
                rows: rows as u32,
                cols: rows as u32,
                k_bits,
                cb_id: cb,
                epilogue: 0,
                k_splits: 1,
                _pad0: 0,
            };

            let mut cmd_i = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd_i.compute_encoder().unwrap();
                enc.set_pipeline(&gated_ref);
                enc.set_buffer(0, &xa_h16_as_f32_dev, 0);
                enc.set_buffer(1, &xa_h16_as_f32_dev, 0);
                enc.set_buffer(2, &tr_g_dev, 0);
                enc.set_buffer(3, &tr_u_dev, 0);
                enc.set_buffer(4, &svh_dev, 0);
                enc.set_buffer(5, &svh_dev, 0);
                enc.set_buffer(6, &out_ref_dev, 0);
                enc.set_bytes(7, &gp_ref);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(256));
                enc.memory_barrier_buffers();

                enc.set_pipeline(&prep_h16);
                enc.set_buffer(0, &out_ref_dev, 0);
                enc.set_buffer(1, &down_suh_dev, 0);
                enc.set_buffer(2, &down_ref_h16_dev, 0);
                enc.set_bytes(3, &p_down_prep);
                enc.dispatch_threadgroups(MtlSize::grid_2d((rows / 128).div_ceil(4), 1), MtlSize::grid_1d(128));

                enc.set_pipeline(&inter_pso);
                enc.set_buffer(0, &xa_h16_dev, 0);
                enc.set_buffer(1, &xa_h16_dev, 0);
                enc.set_buffer(2, &tr_gu_dev, 0);
                enc.set_buffer(3, &svh_dev, 0);
                enc.set_buffer(4, &svh_dev, 0);
                enc.set_buffer(5, &down_suh_dev, 0);
                enc.set_buffer(6, &out_test_dev, 0);
                enc.set_buffer(7, &part_g_dev, 0);
                enc.set_buffer(8, &part_u_dev, 0);
                enc.set_bytes(9, &gp_ref);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(256));

                enc.set_pipeline(&inter_pso);
                enc.set_buffer(6, &down_test_h16_dev, 0);
                enc.set_bytes(9, &gp_fused_down);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(256));

                enc.set_pipeline(&inter_pso);
                enc.set_buffer(6, &out_test_dev, 0);
                enc.set_bytes(9, &gp_ks4);
                enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles, 4), MtlSize::grid_1d(128));
                enc.memory_barrier_buffers();

                enc.set_pipeline(&finish_down);
                enc.set_buffer(0, &part_g_dev, 0);
                enc.set_buffer(1, &part_u_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &svh_dev, 0);
                enc.set_buffer(4, &down_suh_dev, 0);
                enc.set_buffer(5, &x_norm_a_h16_dev, 0);
                enc.set_bytes(6, &gp_ks4);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));
                enc.end();
            }
            cmd_i.commit_and_wait().unwrap();

            let mut bf_r = vec![0u16; rows];
            let mut bf_t = vec![0u16; rows];
            let mut dr_h = vec![0u16; rows];
            let mut df_h = vec![0u16; rows];
            let mut dk_h = vec![0u16; rows];
            out_ref_dev.read_pod(0, &mut bf_r).unwrap();
            out_test_dev.read_pod(0, &mut bf_t).unwrap();
            down_ref_h16_dev.read_pod(0, &mut dr_h).unwrap();
            down_test_h16_dev.read_pod(0, &mut df_h).unwrap();
            x_norm_a_h16_dev.read_pod(0, &mut dk_h).unwrap();
            for i in 0..rows {
                let r = half::bf16::from_bits(bf_r[i]).to_f32();
                let t = half::bf16::from_bits(bf_t[i]).to_f32();
                let rt_tol = if m == 1 { r.abs() * 0.035 + 0.01 } else { r.abs() * 0.05 + 0.05 };
                assert!((r - t).abs() <= rt_tol, "interleaved t1 m={m} ks=1 idx={i}: r={r} t={t} tol={rt_tol}");
                let hr = half::f16::from_bits(dr_h[i]).to_f32();
                let hf = half::f16::from_bits(df_h[i]).to_f32();
                let hk = half::f16::from_bits(dk_h[i]).to_f32();
                let fk_tol = if m == 1 { hf.abs() * 0.02 + 0.01 } else { hf.abs() * 0.05 + 0.05 };
                assert!((hf - hk).abs() <= fk_tol, "interleaved fused vs ks4 m={m} idx={i}: hf={hf} hk={hk} tol={fk_tol}");
                assert!((hr - hf).abs() <= hr.abs() * 0.08 + 0.08, "interleaved fused down m={m} idx={i}: hr={hr} hf={hf}");
            }
        }

        // 4. Multi-token T=4 & T=10: exl3_mma_few_coal_h16 and exl3_gated_coal_interleaved_mt.
        let mma_ref = lib.pipeline("exl3_mma_few_coal").unwrap();
        let mma_h16 = lib.pipeline("exl3_mma_few_coal_h16").unwrap();
        let gated_mt = lib.pipeline("exl3_gated_coal_interleaved_mt").unwrap();
        let xb_h16_all: Vec<u16> = {
            let mut v = vec![0u16; t_max * cols];
            xb_h16_dev.read_pod(0, &mut v).unwrap();
            v
        };
        let xb_h16_as_f32: Vec<f32> = xb_h16_all
            .iter()
            .map(|&u| half::f16::from_bits(u).to_f32())
            .collect();
        let xb_h16_as_f32_dev = ctx.upload_pod(&xb_h16_as_f32).unwrap();

        for t_cnt in [4usize, 10usize] {
            for cb_id in [0u32, 2u32] {
                let pm_ref = MslExl3LinearParams {
                    t_count: t_cnt as u32,
                    rows: rows as u32,
                    cols: cols as u32,
                    k_bits,
                    cb_id,
                    epilogue: 0,
                    k_splits: 1,
                    _pad0: 0,
                };
                let pm_ks2 = MslExl3LinearParams { k_splits: 2, ..pm_ref };
                let mut cmd_m = ctx.command_buffer().unwrap();
                {
                    let mut enc = cmd_m.compute_encoder().unwrap();
                    enc.set_pipeline(&mma_ref);
                    enc.set_buffer(0, &xa_h16_as_f32_dev, 0);
                    enc.set_buffer(1, &tr_g_dev, 0);
                    enc.set_buffer(2, &part_ref_dev, 0);
                    enc.set_bytes(3, &pm_ref);
                    enc.dispatch_threadgroups(MtlSize::grid_3d(n_tiles, 1, 1), MtlSize::grid_1d(128));
                    enc.memory_barrier_buffers();

                    enc.set_pipeline(&finish_pso);
                    enc.set_buffer(0, &part_ref_dev, 0);
                    enc.set_buffer(1, &svh_dev, 0);
                    enc.set_buffer(2, &out_ref_dev, 0);
                    enc.set_buffer(3, &dummy_f32_dev, 0);
                    enc.set_bytes(4, &pm_ref);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, t_cnt), MtlSize::grid_1d(32));

                    enc.set_pipeline(&mma_h16);
                    enc.set_buffer(0, &xa_h16_dev, 0);
                    enc.set_buffer(1, &tr_g_dev, 0);
                    enc.set_buffer(2, &part_g_dev, 0);
                    enc.set_bytes(3, &pm_ks2);
                    enc.dispatch_threadgroups(MtlSize::grid_3d(n_tiles, 1, 2), MtlSize::grid_1d(128));
                    enc.memory_barrier_buffers();

                    enc.set_pipeline(&finish_pso);
                    enc.set_buffer(0, &part_g_dev, 0);
                    enc.set_buffer(1, &svh_dev, 0);
                    enc.set_buffer(2, &out_test_dev, 0);
                    enc.set_buffer(3, &dummy_f32_dev, 0);
                    enc.set_bytes(4, &pm_ks2);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, t_cnt), MtlSize::grid_1d(32));
                    enc.end();
                }
                cmd_m.commit_and_wait().unwrap();
                let mut ref_v = vec![0u16; t_cnt * rows];
                let mut tst_v = vec![0u16; t_cnt * rows];
                out_ref_dev.read_pod(0, &mut ref_v).unwrap();
                out_test_dev.read_pod(0, &mut tst_v).unwrap();
                for i in 0..t_cnt * rows {
                    let fr = half::bf16::from_bits(ref_v[i]).to_f32();
                    let ft = half::bf16::from_bits(tst_v[i]).to_f32();
                    assert!(
                        (fr - ft).abs() <= fr.abs() * 0.02 + 5e-3,
                        "mma_few_h16 T={t_cnt} cb={cb_id} idx={i}: ref={fr} got={ft}"
                    );
                }
            }

            let gm_ref = MslExl3GatedParams {
                t_count: t_cnt as u32,
                cols: cols as u32,
                inter: rows as u32,
                gate_k_bits: k_bits,
                up_k_bits: k_bits,
                gate_cb_id: 2,
                up_cb_id: 0,
                epilogue: 2,
                _pad0: 1,
                _pad1: 0,
            };
            let gm_ks2 = MslExl3GatedParams { _pad0: 2, ..gm_ref };
            let p_prep_down = MslExl3LinearParams {
                t_count: t_cnt as u32,
                rows: rows as u32,
                cols: rows as u32,
                k_bits,
                cb_id: 0,
                epilogue: 0,
                k_splits: 1,
                _pad0: 0,
            };
            let mut cmd_gm = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd_gm.compute_encoder().unwrap();
                enc.set_pipeline(&gated_ref);
                enc.set_buffer(0, &xa_h16_as_f32_dev, 0);
                enc.set_buffer(1, &xb_h16_as_f32_dev, 0);
                enc.set_buffer(2, &tr_g_dev, 0);
                enc.set_buffer(3, &tr_u_dev, 0);
                enc.set_buffer(4, &svh_dev, 0);
                enc.set_buffer(5, &svh_dev, 0);
                enc.set_buffer(6, &out_ref_dev, 0);
                enc.set_bytes(7, &gm_ref);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, t_cnt.div_ceil(4)), MtlSize::grid_1d(256));
                enc.memory_barrier_buffers();

                enc.set_pipeline(&prep_h16);
                enc.set_buffer(0, &out_ref_dev, 0);
                enc.set_buffer(1, &down_suh_dev, 0);
                enc.set_buffer(2, &down_ref_h16_dev, 0);
                enc.set_bytes(3, &p_prep_down);
                enc.dispatch_threadgroups(
                    MtlSize::grid_2d((rows / 128).div_ceil(4), t_cnt),
                    MtlSize::grid_1d(128),
                );

                enc.set_pipeline(&gated_mt);
                enc.set_buffer(0, &xa_h16_dev, 0);
                enc.set_buffer(1, &xb_h16_dev, 0);
                enc.set_buffer(2, &tr_gu_dev, 0);
                enc.set_buffer(3, &part_g_dev, 0);
                enc.set_buffer(4, &part_u_dev, 0);
                enc.set_bytes(5, &gm_ks2);
                enc.dispatch_threadgroups(MtlSize::grid_3d(n_tiles, 1, 2), MtlSize::grid_1d(128));
                enc.memory_barrier_buffers();

                enc.set_pipeline(&finish_down);
                enc.set_buffer(0, &part_g_dev, 0);
                enc.set_buffer(1, &part_u_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &svh_dev, 0);
                enc.set_buffer(4, &down_suh_dev, 0);
                enc.set_buffer(5, &down_test_h16_dev, 0);
                enc.set_bytes(6, &gm_ks2);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, t_cnt), MtlSize::grid_1d(32));
                enc.end();
            }
            cmd_gm.commit_and_wait().unwrap();
            let mut dr = vec![0u16; t_cnt * rows];
            let mut dt = vec![0u16; t_cnt * rows];
            down_ref_h16_dev.read_pod(0, &mut dr).unwrap();
            down_test_h16_dev.read_pod(0, &mut dt).unwrap();
            for i in 0..t_cnt * rows {
                let fr = half::f16::from_bits(dr[i]).to_f32();
                let ft = half::f16::from_bits(dt[i]).to_f32();
                assert!(
                    (fr - ft).abs() <= fr.abs() * 0.08 + 0.08,
                    "gated_interleaved_mt T={t_cnt} idx={i}: ref={fr} got={ft}"
                );
            }
        }

        // 5. Register-only barrier-free T=2..8 EXL3 verify parity (linear _t{4,8} + gated _t{4,8} + generic).
        let gemm_t4_gen = lib.pipeline("exl3_v12_gemm_coal_h16_t4_generic").unwrap();
        let gated_t8_gen = lib.pipeline("exl3_gated_coal_interleaved_t8_generic").unwrap();
        for t_cnt in [2usize, 4, 7, 8] {
            let ct = if t_cnt <= 4 { 4 } else { 8 };
            for (m, cb_id) in [(0u32, 0u32), (1u32, 2u32)] {
                let gemm_reg = lib
                    .pipeline(&format!("exl3_v12_gemm_coal_h16_t{ct}_k4_m{m}"))
                    .unwrap();
                let gated_reg = lib
                    .pipeline(&format!("exl3_gated_coal_interleaved_t{ct}_k4_m{m}"))
                    .unwrap();
                let pm_ref = MslExl3LinearParams {
                    t_count: t_cnt as u32,
                    rows: rows as u32,
                    cols: cols as u32,
                    k_bits,
                    cb_id,
                    epilogue: 0,
                    k_splits: 1,
                    _pad0: 0,
                };
                let pm_ks2 = MslExl3LinearParams { k_splits: 2, ..pm_ref };
                let mut cmd_r = ctx.command_buffer().unwrap();
                {
                    let mut enc = cmd_r.compute_encoder().unwrap();
                    enc.set_pipeline(&mma_ref);
                    enc.set_buffer(0, &xa_h16_as_f32_dev, 0);
                    enc.set_buffer(1, &tr_g_dev, 0);
                    enc.set_buffer(2, &part_ref_dev, 0);
                    enc.set_bytes(3, &pm_ref);
                    enc.dispatch_threadgroups(MtlSize::grid_3d(n_tiles, 1, 1), MtlSize::grid_1d(128));
                    enc.memory_barrier_buffers();

                    enc.set_pipeline(&finish_pso);
                    enc.set_buffer(0, &part_ref_dev, 0);
                    enc.set_buffer(1, &svh_dev, 0);
                    enc.set_buffer(2, &out_ref_dev, 0);
                    enc.set_buffer(3, &dummy_f32_dev, 0);
                    enc.set_bytes(4, &pm_ref);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, t_cnt), MtlSize::grid_1d(32));

                    enc.set_pipeline(&gemm_reg);
                    enc.set_buffer(0, &xa_h16_dev, 0);
                    enc.set_buffer(1, &tr_g_dev, 0);
                    enc.set_buffer(2, &part_g_dev, 0);
                    enc.set_bytes(3, &pm_ks2);
                    enc.dispatch_threadgroups(MtlSize::grid_3d(n_tiles.div_ceil(2), 1, 2), MtlSize::grid_1d(128));
                    enc.memory_barrier_buffers();

                    enc.set_pipeline(&finish_pso);
                    enc.set_buffer(0, &part_g_dev, 0);
                    enc.set_buffer(1, &svh_dev, 0);
                    enc.set_buffer(2, &out_test_dev, 0);
                    enc.set_buffer(3, &dummy_f32_dev, 0);
                    enc.set_bytes(4, &pm_ks2);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, t_cnt), MtlSize::grid_1d(32));
                    enc.end();
                }
                cmd_r.commit_and_wait().unwrap();
                let mut ref_v = vec![0u16; t_cnt * rows];
                let mut tst_v = vec![0u16; t_cnt * rows];
                out_ref_dev.read_pod(0, &mut ref_v).unwrap();
                out_test_dev.read_pod(0, &mut tst_v).unwrap();
                for i in 0..t_cnt * rows {
                    let fr = half::bf16::from_bits(ref_v[i]).to_f32();
                    let ft = half::bf16::from_bits(tst_v[i]).to_f32();
                    assert!(
                        (fr - ft).abs() <= fr.abs() * 0.02 + 5e-3,
                        "gemm_h16_mt T={t_cnt} m={m} idx={i}: ref={fr} got={ft}"
                    );
                }

                let gm_ref = MslExl3GatedParams {
                    t_count: t_cnt as u32,
                    cols: cols as u32,
                    inter: rows as u32,
                    gate_k_bits: k_bits,
                    up_k_bits: k_bits,
                    gate_cb_id: cb_id,
                    up_cb_id: cb_id,
                    epilogue: 2,
                    _pad0: 1,
                    _pad1: 0,
                };
                let gm_ks2 = MslExl3GatedParams { _pad0: 2, ..gm_ref };
                let _ = gm_ref;
                let mut cmd_gr = ctx.command_buffer().unwrap();
                {
                    let mut enc = cmd_gr.compute_encoder().unwrap();
                    enc.set_pipeline(&gated_mt);
                    enc.set_buffer(0, &xa_h16_dev, 0);
                    enc.set_buffer(1, &xb_h16_dev, 0);
                    enc.set_buffer(2, &tr_gu_dev, 0);
                    enc.set_buffer(3, &part_g_dev, 0);
                    enc.set_buffer(4, &part_u_dev, 0);
                    enc.set_bytes(5, &gm_ks2);
                    enc.dispatch_threadgroups(MtlSize::grid_3d(n_tiles, 1, 2), MtlSize::grid_1d(128));
                    enc.memory_barrier_buffers();

                    enc.set_pipeline(&finish_down);
                    enc.set_buffer(0, &part_g_dev, 0);
                    enc.set_buffer(1, &part_u_dev, 0);
                    enc.set_buffer(2, &svh_dev, 0);
                    enc.set_buffer(3, &svh_dev, 0);
                    enc.set_buffer(4, &down_suh_dev, 0);
                    enc.set_buffer(5, &down_ref_h16_dev, 0);
                    enc.set_bytes(6, &gm_ks2);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, t_cnt), MtlSize::grid_1d(32));

                    enc.set_pipeline(&gated_reg);
                    enc.set_buffer(0, &xa_h16_dev, 0);
                    enc.set_buffer(1, &xb_h16_dev, 0);
                    enc.set_buffer(2, &tr_gu_dev, 0);
                    enc.set_buffer(3, &part_g_dev, 0);
                    enc.set_buffer(4, &part_u_dev, 0);
                    enc.set_bytes(5, &gm_ks2);
                    enc.dispatch_threadgroups(MtlSize::grid_3d(n_tiles, 1, 2), MtlSize::grid_1d(128));
                    enc.memory_barrier_buffers();

                    enc.set_pipeline(&finish_down);
                    enc.set_buffer(0, &part_g_dev, 0);
                    enc.set_buffer(1, &part_u_dev, 0);
                    enc.set_buffer(2, &svh_dev, 0);
                    enc.set_buffer(3, &svh_dev, 0);
                    enc.set_buffer(4, &down_suh_dev, 0);
                    enc.set_buffer(5, &down_test_h16_dev, 0);
                    enc.set_bytes(6, &gm_ks2);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, t_cnt), MtlSize::grid_1d(32));
                    enc.end();
                }
                cmd_gr.commit_and_wait().unwrap();
                let mut dr = vec![0u16; t_cnt * rows];
                let mut dt = vec![0u16; t_cnt * rows];
                down_ref_h16_dev.read_pod(0, &mut dr).unwrap();
                down_test_h16_dev.read_pod(0, &mut dt).unwrap();
                for i in 0..t_cnt * rows {
                    let fr = half::f16::from_bits(dr[i]).to_f32();
                    let ft = half::f16::from_bits(dt[i]).to_f32();
                    let tol = fr.abs() * 0.03 + 0.03;
                    assert!(
                        (fr - ft).abs() <= tol,
                        "gated_interleaved_t{ct} T={t_cnt} m={m} idx={i}: ref={fr} got={ft} tol={tol}"
                    );
                }

                if t_cnt == 7 && m == 1 {
                    let mut cmd_gen = ctx.command_buffer().unwrap();
                    {
                        let mut enc = cmd_gen.compute_encoder().unwrap();
                        enc.set_pipeline(&gemm_t4_gen);
                        enc.set_buffer(0, &xa_h16_dev, 0);
                        enc.set_buffer(1, &tr_g_dev, 0);
                        enc.set_buffer(2, &part_g_dev, 0);
                        enc.set_bytes(3, &MslExl3LinearParams { t_count: 3, ..pm_ks2 });
                        enc.dispatch_threadgroups(MtlSize::grid_3d(n_tiles.div_ceil(2), 1, 2), MtlSize::grid_1d(128));
                        enc.set_pipeline(&gated_t8_gen);
                        enc.set_buffer(0, &xa_h16_dev, 0);
                        enc.set_buffer(1, &xb_h16_dev, 0);
                        enc.set_buffer(2, &tr_gu_dev, 0);
                        enc.set_buffer(3, &part_g_dev, 0);
                        enc.set_buffer(4, &part_u_dev, 0);
                        enc.set_bytes(5, &gm_ks2);
                        enc.dispatch_threadgroups(MtlSize::grid_3d(n_tiles, 1, 2), MtlSize::grid_1d(128));
                        enc.memory_barrier_buffers();
                        enc.set_pipeline(&finish_down);
                        enc.set_buffer(0, &part_g_dev, 0);
                        enc.set_buffer(1, &part_u_dev, 0);
                        enc.set_buffer(2, &svh_dev, 0);
                        enc.set_buffer(3, &svh_dev, 0);
                        enc.set_buffer(4, &down_suh_dev, 0);
                        enc.set_buffer(5, &down_test_h16_dev, 0);
                        enc.set_bytes(6, &gm_ks2);
                        enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, t_cnt), MtlSize::grid_1d(32));
                        enc.end();
                    }
                    cmd_gen.commit_and_wait().unwrap();
                    down_test_h16_dev.read_pod(0, &mut dt).unwrap();
                    for i in 0..t_cnt * rows {
                        let fr = half::f16::from_bits(dr[i]).to_f32();
                        let ft = half::f16::from_bits(dt[i]).to_f32();
                        assert!(
                            (fr - ft).abs() <= fr.abs() * 0.03 + 0.03,
                            "gated_t8_generic T=7 idx={i}: ref={fr} got={ft}"
                        );
                    }
                }
            }
        }

        // 6. Verify 65536-entry ushort2 split mul1 bit-exactness, exl3_finish_wht128_svh ep=4 (+res_bf16),
        //    and exl3_lm_head_topk_stage1_{k4_m0, k4_m1, generic} exact top-16 parity.
        for m in 0u32..65536 {
            let x32 = m.wrapping_mul(0x83DC_D12D);
            let t = (x32 & 0x00FF_00FF) + ((x32 >> 8) & 0x00FF_00FF);
            let expected = ((t as u16).wrapping_add((t >> 16) as u16)).wrapping_add(0x3C00);
            let lo = m.wrapping_mul(0xD12D);
            let hi = ((lo >> 16) as u16).wrapping_add((m as u16).wrapping_mul(0x83DC));
            let lo16 = lo as u16;
            let got = (lo16 & 0x00FF)
                .wrapping_add(lo16 >> 8)
                .wrapping_add(hi & 0x00FF)
                .wrapping_add(hi >> 8)
                .wrapping_add(0x3C00);
            assert_eq!(got, expected, "ushort2 split mul1 mismatch m={m}");
        }

        let gemv_h16_m1 = lib.pipeline("exl3_v12_gemv_coal_h16_k4_m1").unwrap();
        let p_res_ks1 = MslExl3LinearParams {
            t_count: 1,
            rows: rows as u32,
            cols: cols as u32,
            k_bits,
            cb_id: 2,
            epilogue: 4,
            k_splits: 1,
            _pad0: 0,
        };
        let p_res_ks4 = MslExl3LinearParams { k_splits: 4, epilogue: 4, ..p_res_ks1 };
        let mut cmd_res = ctx.command_buffer().unwrap();
        {
            let mut enc = cmd_res.compute_encoder().unwrap();
            enc.set_pipeline(&gemv_h16_m1);
            enc.set_buffer(0, &xa_h16_dev, 0);
            enc.set_buffer(1, &tr_g_dev, 0);
            enc.set_buffer(2, &svh_dev, 0);
            enc.set_buffer(3, &out_ref_dev, 0);
            enc.set_buffer(4, &dummy_f32_dev, 0);
            enc.set_buffer(5, &res_dev, 0);
            enc.set_bytes(6, &p_res_ks1);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(128));

            enc.set_pipeline(&gemv_h16_m1);
            enc.set_buffer(4, &part_g_dev, 0);
            enc.set_bytes(6, &p_res_ks4);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles.div_ceil(2), 4), MtlSize::grid_1d(128));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&finish_pso);
            enc.set_buffer(0, &part_g_dev, 0);
            enc.set_buffer(1, &svh_dev, 0);
            enc.set_buffer(2, &out_test_dev, 0);
            enc.set_buffer(3, &dummy_f32_dev, 0);
            enc.set_bytes(4, &p_res_ks4);
            enc.set_buffer(5, &res_dev, 0);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));
            enc.end();
        }
        cmd_res.commit_and_wait().unwrap();
        let mut res_r = vec![0u16; rows];
        let mut res_t = vec![0u16; rows];
        out_ref_dev.read_pod(0, &mut res_r).unwrap();
        out_test_dev.read_pod(0, &mut res_t).unwrap();
        for i in 0..rows {
            let fr = half::bf16::from_bits(res_r[i]).to_f32();
            let ft = half::bf16::from_bits(res_t[i]).to_f32();
            assert!(
                (fr - ft).abs() <= fr.abs() * 0.01 + 5e-3,
                "finish_wht128_svh ep=4 idx={i}: ref={fr} got={ft}"
            );
        }

        // Verify exl3_lm_head_topk_stage1 on t_count=3 and non-128-multiple vocab=251.
        let vocab = 251usize;
        let t_lm = 3usize;
        let n_parts = 2usize;
        let part_scores_dev = ctx.alloc_zeroed(t_lm * n_parts * 16 * 4).unwrap();
        let part_ids_dev = ctx.alloc_zeroed(t_lm * n_parts * 16 * 4).unwrap();
        let logits_ref_dev = ctx.alloc_zeroed(t_lm * rows * 4).unwrap();
        let topk_gen = lib.pipeline("exl3_lm_head_topk_stage1_generic").unwrap();

        for (m, cb_id) in [(0u32, 0u32), (1u32, 2u32)] {
            let topk_pso = lib
                .pipeline(&format!("exl3_lm_head_topk_stage1_k4_m{m}"))
                .unwrap();
            let gemm_reg = lib
                .pipeline(&format!("exl3_v12_gemm_coal_h16_t4_k4_m{m}"))
                .unwrap();
            let pm_lm = MslExl3LinearParams {
                t_count: t_lm as u32,
                rows: rows as u32,
                cols: cols as u32,
                k_bits,
                cb_id,
                epilogue: 1,
                k_splits: 1,
                _pad0: 0,
            };
            let lm_p = MslLmHeadParams {
                t_count: t_lm as u32,
                vocab: vocab as u32,
                h_dim: cols as u32,
                n_parts: n_parts as u32,
                k_top: 16,
                use_hadamard: cb_id | (k_bits << 4),
                softcap: 0.0,
                tensor_scale: 1.0,
            };
            let mut cmd_lm = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd_lm.compute_encoder().unwrap();
                enc.set_pipeline(&gemm_reg);
                enc.set_buffer(0, &xa_h16_dev, 0);
                enc.set_buffer(1, &tr_g_dev, 0);
                enc.set_buffer(2, &part_ref_dev, 0);
                enc.set_bytes(3, &pm_lm);
                enc.dispatch_threadgroups(MtlSize::grid_3d(n_tiles.div_ceil(2), 1, 1), MtlSize::grid_1d(128));
                enc.memory_barrier_buffers();

                enc.set_pipeline(&finish_pso);
                enc.set_buffer(0, &part_ref_dev, 0);
                enc.set_buffer(1, &svh_dev, 0);
                enc.set_buffer(2, &out_ref_dev, 0);
                enc.set_buffer(3, &logits_ref_dev, 0);
                enc.set_bytes(4, &pm_lm);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, t_lm), MtlSize::grid_1d(32));

                enc.set_pipeline(&topk_pso);
                enc.set_buffer(0, &xa_h16_dev, 0);
                enc.set_buffer(1, &tr_g_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &part_scores_dev, 0);
                enc.set_buffer(4, &part_ids_dev, 0);
                enc.set_bytes(5, &lm_p);
                enc.dispatch_threadgroups(MtlSize::grid_2d(n_parts, t_lm), MtlSize::grid_1d(128));
                enc.end();
            }
            cmd_lm.commit_and_wait().unwrap();

            let mut ref_logits = vec![0f32; t_lm * rows];
            let mut p_scores = vec![0f32; t_lm * n_parts * 16];
            let mut p_ids = vec![0u32; t_lm * n_parts * 16];
            logits_ref_dev.read_pod(0, &mut ref_logits).unwrap();
            part_scores_dev.read_pod(0, &mut p_scores).unwrap();
            part_ids_dev.read_pod(0, &mut p_ids).unwrap();

            for t in 0..t_lm {
                let mut ref_pairs: Vec<(f32, usize)> = (0..vocab)
                    .map(|r| (ref_logits[t * rows + r], r))
                    .collect();
                ref_pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut gpu_pairs: Vec<(f32, usize)> = (0..n_parts * 16)
                    .filter_map(|i| {
                        let idx = (t * n_parts * 16) + i;
                        let id = p_ids[idx];
                        if id == u32::MAX { None } else { Some((p_scores[idx], id as usize)) }
                    })
                    .collect();
                gpu_pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                assert!(gpu_pairs.len() >= 16);
                assert_eq!(gpu_pairs[0].1, ref_pairs[0].1, "lm_head top1 m={m} t={t}");
                for k_i in 0..8 {
                    assert!(
                        (gpu_pairs[k_i].0 - ref_pairs[k_i].0).abs() <= ref_pairs[k_i].0.abs() * 0.01 + 5e-3,
                        "lm_head top{k_i} score m={m} t={t}: ref={:?} got={:?}",
                        ref_pairs[k_i],
                        gpu_pairs[k_i]
                    );
                }
            }

            if m == 1 {
                let mut cmd_g = ctx.command_buffer().unwrap();
                {
                    let mut enc = cmd_g.compute_encoder().unwrap();
                    enc.set_pipeline(&topk_gen);
                    enc.set_buffer(0, &xa_h16_dev, 0);
                    enc.set_buffer(1, &tr_g_dev, 0);
                    enc.set_buffer(2, &svh_dev, 0);
                    enc.set_buffer(3, &part_scores_dev, 0);
                    enc.set_buffer(4, &part_ids_dev, 0);
                    enc.set_bytes(5, &lm_p);
                    enc.dispatch_threadgroups(MtlSize::grid_2d(n_parts, t_lm), MtlSize::grid_1d(128));
                    enc.end();
                }
                cmd_g.commit_and_wait().unwrap();
                let mut p_scores_g = vec![0f32; t_lm * n_parts * 16];
                let mut p_ids_g = vec![0u32; t_lm * n_parts * 16];
                part_scores_dev.read_pod(0, &mut p_scores_g).unwrap();
                part_ids_dev.read_pod(0, &mut p_ids_g).unwrap();
                for t in 0..t_lm {
                    let mut best_id = 0u32;
                    let mut best_s = f32::NEG_INFINITY;
                    for i in 0..n_parts * 16 {
                        let idx = t * n_parts * 16 + i;
                        if p_ids_g[idx] != u32::MAX && p_scores_g[idx] > best_s {
                            best_s = p_scores_g[idx];
                            best_id = p_ids_g[idx];
                        }
                    }
                    let mut ref_best = 0usize;
                    let mut ref_s = f32::NEG_INFINITY;
                    for r in 0..vocab {
                        if ref_logits[t * rows + r] > ref_s {
                            ref_s = ref_logits[t * rows + r];
                            ref_best = r;
                        }
                    }
                    assert_eq!(best_id as usize, ref_best, "topk_generic top1 t={t}");
                }
            }
        }

        // Also test k_top == 1 fast path inside exl3_lm_head_topk_stage1_k4_m1.
        let topk_m1 = lib.pipeline("exl3_lm_head_topk_stage1_k4_m1").unwrap();
        let lm_p_k1 = MslLmHeadParams {
            t_count: 1,
            vocab: vocab as u32,
            h_dim: cols as u32,
            n_parts: n_parts as u32,
            k_top: 1,
            use_hadamard: 2,
            softcap: 0.0,
            tensor_scale: 1.0,
        };
        let mut cmd_k1 = ctx.command_buffer().unwrap();
        {
            let mut enc = cmd_k1.compute_encoder().unwrap();
            enc.set_pipeline(&topk_m1);
            enc.set_buffer(0, &xa_h16_dev, 0);
            enc.set_buffer(1, &tr_g_dev, 0);
            enc.set_buffer(2, &svh_dev, 0);
            enc.set_buffer(3, &part_scores_dev, 0);
            enc.set_buffer(4, &part_ids_dev, 0);
            enc.set_bytes(5, &lm_p_k1);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_parts, 1), MtlSize::grid_1d(128));
            enc.end();
        }
        cmd_k1.commit_and_wait().unwrap();
        let mut p_s1 = vec![0f32; n_parts * 16];
        let mut p_i1 = vec![0u32; n_parts * 16];
        part_scores_dev.read_pod(0, &mut p_s1).unwrap();
        part_ids_dev.read_pod(0, &mut p_i1).unwrap();
        let mut best_id1 = 0u32;
        let mut best_s1 = f32::NEG_INFINITY;
        for i in 0..n_parts * 16 {
            if p_i1[i] != u32::MAX && p_s1[i] > best_s1 {
                best_s1 = p_s1[i];
                best_id1 = p_i1[i];
            }
        }
        let mut gemv_logits0 = vec![0f32; rows];
        let p_gemv0 = MslExl3LinearParams { t_count: 1, rows: rows as u32, cols: cols as u32, k_bits, cb_id: 2, epilogue: 1, k_splits: 1, _pad0: 0 };
        let mut cmd_ref0 = ctx.command_buffer().unwrap();
        {
            let mut enc = cmd_ref0.compute_encoder().unwrap();
            enc.set_pipeline(&gemv_h16_m1);
            enc.set_buffer(0, &xa_h16_dev, 0);
            enc.set_buffer(1, &tr_g_dev, 0);
            enc.set_buffer(2, &svh_dev, 0);
            enc.set_buffer(3, &out_ref_dev, 0);
            enc.set_buffer(4, &logits_ref_dev, 0);
            enc.set_buffer(5, &res_dev, 0);
            enc.set_bytes(6, &p_gemv0);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(128));
            enc.end();
        }
        cmd_ref0.commit_and_wait().unwrap();
        logits_ref_dev.read_pod(0, &mut gemv_logits0).unwrap();
        let ref_top1 = (0..vocab).max_by(|&a, &b| gemv_logits0[a].total_cmp(&gemv_logits0[b])).unwrap();
        assert_eq!(best_id1 as usize, ref_top1, "exl3_lm_head_topk_stage1 k_top=1 mismatch");

        // 7. Verify Round 6 TG=256 1-N-tile kernels (exl3_v12_gemv_u4_1nt, exl3_gated_u4_1nt) + k_bits=6 parity.
        let mut out_f32_r = vec![0f32; rows];
        let mut out_f32_t = vec![0f32; rows];
        let f32_ref_dev = ctx.alloc_zeroed(rows * 4).unwrap();
        let f32_tst_dev = ctx.alloc_zeroed(rows * 4).unwrap();
        for (m, cb_id) in [(0u32, 0u32), (1u32, 2u32)] {
            let ref_pso = lib.pipeline(&format!("exl3_v12_gemv_coal_k4_m{m}")).unwrap();
            let u4_pso = lib.pipeline(&format!("exl3_v12_gemv_u4_1nt_k4_m{m}")).unwrap();
            let p_ks1 = MslExl3LinearParams {
                t_count: 1,
                rows: rows as u32,
                cols: cols as u32,
                k_bits: 4,
                cb_id,
                epilogue: 1,
                k_splits: 1,
                _pad0: 0,
            };
            let p_ks4 = MslExl3LinearParams { epilogue: 0, k_splits: 4, ..p_ks1 };
            let mut cmd_u4 = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd_u4.compute_encoder().unwrap();
                enc.set_pipeline(&ref_pso);
                enc.set_buffer(0, &xa_h16_as_f32_dev, 0);
                enc.set_buffer(1, &tr_g_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &out_ref_dev, 0);
                enc.set_buffer(4, &f32_ref_dev, 0);
                enc.set_buffer(5, &res_dev, 0);
                enc.set_bytes(6, &p_ks1);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(128));

                enc.set_pipeline(&u4_pso);
                enc.set_buffer(0, &xa_h16_dev, 0);
                enc.set_buffer(1, &tr_g_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &out_test_dev, 0);
                enc.set_buffer(4, &f32_tst_dev, 0);
                enc.set_buffer(5, &res_dev, 0);
                enc.set_bytes(6, &p_ks1);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(256));

                enc.set_pipeline(&u4_pso);
                enc.set_buffer(4, &part_g_dev, 0);
                enc.set_bytes(6, &p_ks4);
                enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles, 4), MtlSize::grid_1d(256));
                enc.memory_barrier_buffers();

                enc.set_pipeline(&finish_pso);
                enc.set_buffer(0, &part_g_dev, 0);
                enc.set_buffer(1, &svh_dev, 0);
                enc.set_buffer(2, &out_test_dev, 0);
                enc.set_buffer(3, &dummy_f32_dev, 0);
                enc.set_bytes(4, &MslExl3LinearParams { epilogue: 0, k_splits: 4, ..p_ks1 });
                enc.set_buffer(5, &res_dev, 0);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));
                enc.end();
            }
            cmd_u4.commit_and_wait().unwrap();
            f32_ref_dev.read_pod(0, &mut out_f32_r).unwrap();
            f32_tst_dev.read_pod(0, &mut out_f32_t).unwrap();
            let mut bf_t = vec![0u16; rows];
            out_test_dev.read_pod(0, &mut bf_t).unwrap();
            for i in 0..rows {
                let tol = out_f32_r[i].abs() * 0.005 + 5e-3;
                assert!((out_f32_r[i] - out_f32_t[i]).abs() <= tol, "u4_1nt ks=1 m={m} idx={i}: ref={} got={}", out_f32_r[i], out_f32_t[i]);
                let bt = half::bf16::from_bits(bf_t[i]).to_f32();
                assert!((out_f32_r[i] - bt).abs() <= out_f32_r[i].abs() * 0.01 + 5e-3, "u4_1nt ks=4 m={m} idx={i}: ref={} got={bt}", out_f32_r[i]);
            }

            let gated_ref = lib.pipeline(&format!("exl3_gated_coal_t1_interleaved_k4_m{m}")).unwrap();
            let gated_u4 = lib.pipeline(&format!("exl3_gated_u4_1nt_k4_m{m}")).unwrap();
            let gp_ks4 = MslExl3GatedParams {
                t_count: 1,
                cols: cols as u32,
                inter: rows as u32,
                gate_k_bits: 4,
                up_k_bits: 4,
                gate_cb_id: cb_id,
                up_cb_id: cb_id,
                epilogue: 2,
                _pad0: 4,
                _pad1: 0,
            };
            let mut cmd_gu = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd_gu.compute_encoder().unwrap();
                enc.set_pipeline(&gated_ref);
                enc.set_buffer(0, &xa_h16_dev, 0);
                enc.set_buffer(1, &xa_h16_dev, 0);
                enc.set_buffer(2, &tr_gu_dev, 0);
                enc.set_buffer(3, &svh_dev, 0);
                enc.set_buffer(4, &svh_dev, 0);
                enc.set_buffer(5, &down_suh_dev, 0);
                enc.set_buffer(6, &out_ref_dev, 0);
                enc.set_buffer(7, &part_g_dev, 0);
                enc.set_buffer(8, &part_u_dev, 0);
                enc.set_bytes(9, &gp_ks4);
                enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles, 4), MtlSize::grid_1d(128));
                enc.memory_barrier_buffers();

                enc.set_pipeline(&finish_down);
                enc.set_buffer(0, &part_g_dev, 0);
                enc.set_buffer(1, &part_u_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &svh_dev, 0);
                enc.set_buffer(4, &down_suh_dev, 0);
                enc.set_buffer(5, &down_ref_h16_dev, 0);
                enc.set_bytes(6, &gp_ks4);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));

                enc.set_pipeline(&gated_u4);
                enc.set_buffer(0, &xa_h16_dev, 0);
                enc.set_buffer(1, &xa_h16_dev, 0);
                enc.set_buffer(2, &tr_gu_dev, 0);
                enc.set_buffer(3, &svh_dev, 0);
                enc.set_buffer(4, &svh_dev, 0);
                enc.set_buffer(5, &down_suh_dev, 0);
                enc.set_buffer(6, &out_test_dev, 0);
                enc.set_buffer(7, &part_g_dev, 0);
                enc.set_buffer(8, &part_u_dev, 0);
                enc.set_bytes(9, &gp_ks4);
                enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles, 4), MtlSize::grid_1d(256));
                enc.memory_barrier_buffers();

                enc.set_pipeline(&finish_down);
                enc.set_buffer(0, &part_g_dev, 0);
                enc.set_buffer(1, &part_u_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &svh_dev, 0);
                enc.set_buffer(4, &down_suh_dev, 0);
                enc.set_buffer(5, &down_test_h16_dev, 0);
                enc.set_bytes(6, &gp_ks4);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));
                enc.end();
            }
            cmd_gu.commit_and_wait().unwrap();
            let mut dr = vec![0u16; rows];
            let mut dt = vec![0u16; rows];
            down_ref_h16_dev.read_pod(0, &mut dr).unwrap();
            down_test_h16_dev.read_pod(0, &mut dt).unwrap();
            for i in 0..rows {
                let fr = half::f16::from_bits(dr[i]).to_f32();
                let ft = half::f16::from_bits(dt[i]).to_f32();
                assert!((fr - ft).abs() <= fr.abs() * 0.005 + 5e-3, "gated_u4_1nt m={m} idx={i}: ref={fr} got={ft}");
            }
        }

        // k_bits=6 parity (gemv_h16, gemv_u4_1nt, lm_head_topk_stage1_k6_m{0,1}) matching Qwen3.8-27B lm_head.
        let tw6 = 6usize * 8;
        let tr6_g: Vec<u32> = (0..(n_tiles * k_tiles * tw6))
            .map(|i| ((i as u32).wrapping_mul(0x9E37_79B9).wrapping_add(0x45D9_F3B1)) ^ (i as u32))
            .collect();
        let tr6_g_dev = ctx.upload_pod(&tr6_g).unwrap();
        for (m, cb_id) in [(0u32, 0u32), (1u32, 2u32)] {
            let ref6 = lib.pipeline(&format!("exl3_v12_gemv_coal_k6_m{m}")).unwrap();
            let h16_6 = lib.pipeline(&format!("exl3_v12_gemv_coal_h16_k6_m{m}")).unwrap();
            let u4_6 = lib.pipeline(&format!("exl3_v12_gemv_u4_1nt_k6_m{m}")).unwrap();
            let topk6 = lib.pipeline(&format!("exl3_lm_head_topk_stage1_k6_m{m}")).unwrap();
            let topk6_256 = lib.pipeline(&format!("exl3_lm_head_topk_stage1_tg256_k6_m{m}")).unwrap();
            let p6 = MslExl3LinearParams {
                t_count: 1,
                rows: rows as u32,
                cols: cols as u32,
                k_bits: 6,
                cb_id,
                epilogue: 1,
                k_splits: 1,
                _pad0: 0,
            };
            let lm6 = MslLmHeadParams {
                t_count: 1,
                vocab: vocab as u32,
                h_dim: cols as u32,
                n_parts: n_parts as u32,
                k_top: 1,
                use_hadamard: cb_id | (6 << 4),
                softcap: 0.0,
                tensor_scale: 1.0,
            };
            let mut cmd6 = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd6.compute_encoder().unwrap();
                enc.set_pipeline(&ref6);
                enc.set_buffer(0, &xa_h16_as_f32_dev, 0);
                enc.set_buffer(1, &tr6_g_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &out_ref_dev, 0);
                enc.set_buffer(4, &f32_ref_dev, 0);
                enc.set_buffer(5, &res_dev, 0);
                enc.set_bytes(6, &p6);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(128));

                enc.set_pipeline(&h16_6);
                enc.set_buffer(0, &xa_h16_dev, 0);
                enc.set_buffer(3, &out_test_dev, 0);
                enc.set_buffer(4, &f32_tst_dev, 0);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(128));

                enc.set_pipeline(&topk6);
                enc.set_buffer(0, &xa_h16_dev, 0);
                enc.set_buffer(1, &tr6_g_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &part_scores_dev, 0);
                enc.set_buffer(4, &part_ids_dev, 0);
                enc.set_bytes(5, &lm6);
                enc.dispatch_threadgroups(MtlSize::grid_2d(n_parts, 1), MtlSize::grid_1d(128));
                enc.end();
            }
            cmd6.commit_and_wait().unwrap();
            f32_ref_dev.read_pod(0, &mut out_f32_r).unwrap();
            f32_tst_dev.read_pod(0, &mut out_f32_t).unwrap();
            for i in 0..rows {
                let tol = out_f32_r[i].abs() * 0.005 + 5e-3;
                assert!((out_f32_r[i] - out_f32_t[i]).abs() <= tol, "k6 gemv_h16 m={m} idx={i}: ref={} got={}", out_f32_r[i], out_f32_t[i]);
            }
            let mut ps = vec![0f32; n_parts * 16];
            let mut pi = vec![0u32; n_parts * 16];
            part_scores_dev.read_pod(0, &mut ps).unwrap();
            part_ids_dev.read_pod(0, &mut pi).unwrap();
            let topk_best = (0..n_parts * 16)
                .filter(|&i| pi[i] != u32::MAX)
                .max_by(|&a, &b| ps[a].total_cmp(&ps[b]))
                .map(|i| pi[i] as usize)
                .unwrap();
            let ref_top = (0..vocab).max_by(|&a, &b| out_f32_r[a].total_cmp(&out_f32_r[b])).unwrap();
            assert_eq!(topk_best, ref_top, "k6 lm_head_topk_stage1 m={m} top1 mismatch");

            let mut cmd6u = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd6u.compute_encoder().unwrap();
                enc.set_pipeline(&u4_6);
                enc.set_buffer(0, &xa_h16_dev, 0);
                enc.set_buffer(1, &tr6_g_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &out_test_dev, 0);
                enc.set_buffer(4, &f32_tst_dev, 0);
                enc.set_buffer(5, &res_dev, 0);
                enc.set_bytes(6, &p6);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(256));

                enc.set_pipeline(&topk6_256);
                enc.set_buffer(0, &xa_h16_dev, 0);
                enc.set_buffer(1, &tr6_g_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &part_scores_dev, 0);
                enc.set_buffer(4, &part_ids_dev, 0);
                enc.set_bytes(5, &MslLmHeadParams { k_top: 16, ..lm6 });
                enc.dispatch_threadgroups(MtlSize::grid_2d(n_parts, 1), MtlSize::grid_1d(256));
                enc.end();
            }
            cmd6u.commit_and_wait().unwrap();
            f32_tst_dev.read_pod(0, &mut out_f32_t).unwrap();
            for i in 0..rows {
                let tol = out_f32_r[i].abs() * 0.005 + 5e-3;
                assert!((out_f32_r[i] - out_f32_t[i]).abs() <= tol, "k6 u4_1nt m={m} idx={i}: ref={} got={}", out_f32_r[i], out_f32_t[i]);
            }
            part_scores_dev.read_pod(0, &mut ps).unwrap();
            part_ids_dev.read_pod(0, &mut pi).unwrap();
            let topk256_best = (0..n_parts * 16)
                .filter(|&i| pi[i] != u32::MAX)
                .max_by(|&a, &b| ps[a].total_cmp(&ps[b]))
                .map(|i| pi[i] as usize)
                .unwrap();
            assert_eq!(topk256_best, ref_top, "k6 lm_head_topk_stage1_tg256 m={m} top1 mismatch");
        }

        // Verify exl3_v12_gemv_1nt_128_nox_k4 + exl3_finish_wht128_svh_xsum & exl3_gated_pk_nox_k4 + finish_gated_xsum parity.
        let p_nox_lin = lib.pipeline("exl3_v12_gemv_1nt_128_nox_k4").unwrap();
        let fin_xsum = lib.pipeline("exl3_finish_wht128_svh_xsum").unwrap();
        let p_nox_gat = lib.pipeline("exl3_gated_pk_nox_k4").unwrap();
        let fin_gat_xsum = lib.pipeline("exl3_finish_gated_silu_prep_down_xsum_h16").unwrap();
        let ref_m1_lin = lib.pipeline("exl3_v12_gemv_coal_h16_k4_m1").unwrap();
        let ref_m1_gat = lib.pipeline("exl3_gated_coal_t1_interleaved_k4_m1").unwrap();
        let dummy_zero = ctx.alloc_zeroed(rows * 4).unwrap();
        let down_blk_sum = ctx.alloc_zeroed((rows / 128).max(1) * 4).unwrap();
        let p_n_ref = MslExl3LinearParams {
            t_count: 1,
            rows: rows as u32,
            cols: cols as u32,
            k_bits: 4,
            cb_id: 2,
            epilogue: 1,
            k_splits: 4,
            _pad0: 0,
        };
        let gp_n = MslExl3GatedParams {
            t_count: 1,
            cols: cols as u32,
            inter: rows as u32,
            gate_k_bits: 4,
            up_k_bits: 4,
            gate_cb_id: 2,
            up_cb_id: 2,
            epilogue: 2,
            _pad0: 4,
            _pad1: 0,
        };
        let mut cmd_nx = ctx.command_buffer().unwrap();
        {
            let mut enc = cmd_nx.compute_encoder().unwrap();
            enc.set_pipeline(&ref_m1_lin);
            enc.set_buffer(0, &xa_h16_dev, 0);
            enc.set_buffer(1, &tr_g_dev, 0);
            enc.set_buffer(2, &svh_dev, 0);
            enc.set_buffer(3, &out_ref_dev, 0);
            enc.set_buffer(4, &part_g_dev, 0);
            enc.set_buffer(5, &res_dev, 0);
            enc.set_bytes(6, &p_n_ref);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles.div_ceil(2), 4), MtlSize::grid_1d(128));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&finish_pso);
            enc.set_buffer(0, &part_g_dev, 0);
            enc.set_buffer(1, &svh_dev, 0);
            enc.set_buffer(2, &out_ref_dev, 0);
            enc.set_buffer(3, &f32_ref_dev, 0);
            enc.set_bytes(4, &p_n_ref);
            enc.set_buffer(5, &res_dev, 0);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&p_nox_lin);
            enc.set_buffer(0, &xa_h16_dev, 0);
            enc.set_buffer(1, &tr_g_dev, 0);
            enc.set_buffer(2, &part_g_dev, 0);
            enc.set_bytes(3, &p_n_ref);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles, 4), MtlSize::grid_1d(128));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&fin_xsum);
            enc.set_buffer(0, &part_g_dev, 0);
            enc.set_buffer(1, &svh_dev, 0);
            enc.set_buffer(2, &out_test_dev, 0);
            enc.set_buffer(3, &f32_tst_dev, 0);
            enc.set_bytes(4, &p_n_ref);
            enc.set_buffer(5, &res_dev, 0);
            enc.set_buffer(6, &xa_h16_dev, 0);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&ref_m1_gat);
            enc.set_buffer(0, &xa_h16_dev, 0);
            enc.set_buffer(1, &xa_h16_dev, 0);
            enc.set_buffer(2, &tr_gu_dev, 0);
            enc.set_buffer(3, &svh_dev, 0);
            enc.set_buffer(4, &svh_dev, 0);
            enc.set_buffer(5, &down_suh_dev, 0);
            enc.set_buffer(6, &dummy_zero, 0);
            enc.set_buffer(7, &part_g_dev, 0);
            enc.set_buffer(8, &part_u_dev, 0);
            enc.set_bytes(9, &gp_n);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles, 4), MtlSize::grid_1d(128));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&finish_down);
            enc.set_buffer(0, &part_g_dev, 0);
            enc.set_buffer(1, &part_u_dev, 0);
            enc.set_buffer(2, &svh_dev, 0);
            enc.set_buffer(3, &svh_dev, 0);
            enc.set_buffer(4, &down_suh_dev, 0);
            enc.set_buffer(5, &down_ref_h16_dev, 0);
            enc.set_bytes(6, &gp_n);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&p_nox_gat);
            enc.set_buffer(0, &xa_h16_dev, 0);
            enc.set_buffer(1, &xa_h16_dev, 0);
            enc.set_buffer(2, &tr_gu_dev, 0);
            enc.set_buffer(3, &part_g_dev, 0);
            enc.set_buffer(4, &part_u_dev, 0);
            enc.set_bytes(5, &gp_n);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles, 4), MtlSize::grid_1d(128));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&fin_gat_xsum);
            enc.set_buffer(0, &part_g_dev, 0);
            enc.set_buffer(1, &part_u_dev, 0);
            enc.set_buffer(2, &svh_dev, 0);
            enc.set_buffer(3, &svh_dev, 0);
            enc.set_buffer(4, &down_suh_dev, 0);
            enc.set_buffer(5, &down_test_h16_dev, 0);
            enc.set_bytes(6, &gp_n);
            enc.set_buffer(7, &xa_h16_dev, 0);
            enc.set_buffer(8, &xa_h16_dev, 0);
            enc.set_buffer(9, &down_blk_sum, 0);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));
            enc.end();
        }
        cmd_nx.commit_and_wait().unwrap();
        f32_ref_dev.read_pod(0, &mut out_f32_r).unwrap();
        f32_tst_dev.read_pod(0, &mut out_f32_t).unwrap();
        for i in 0..rows {
            let tol = out_f32_r[i].abs() * 0.005 + 5e-3;
            assert!((out_f32_r[i] - out_f32_t[i]).abs() <= tol, "1nt_128_nox idx={i}: ref={} got={}", out_f32_r[i], out_f32_t[i]);
        }
        let mut dr = vec![0u16; rows];
        let mut dt = vec![0u16; rows];
        down_ref_h16_dev.read_pod(0, &mut dr).unwrap();
        down_test_h16_dev.read_pod(0, &mut dt).unwrap();
        for i in 0..rows {
            let fr = half::f16::from_bits(dr[i]).to_f32();
            let ft = half::f16::from_bits(dt[i]).to_f32();
            assert!((fr - ft).abs() <= fr.abs() * 0.01 + 5e-3, "gated_pk_nox idx={i}: ref={fr} got={ft}");
        }

        // Verify finish_wht128_svh_xsum blk_sum mode (_pad0 = 1) matches _pad0 = 0 on down_test_h16_dev.
        let mut bsums = vec![0.0f32; rows / 128];
        down_blk_sum.read_pod(0, &mut bsums).unwrap();
        let total_blk: f32 = bsums.iter().sum();
        let total_h16: f32 = dt.iter().map(|&b| half::f16::from_bits(b).to_f32()).sum();
        assert!((total_blk - total_h16).abs() <= total_h16.abs() * 0.002 + 1e-2);

        let p_n_bsum = MslExl3LinearParams { _pad0: 1, ..p_n_ref };
        let mut cmd_bs = ctx.command_buffer().unwrap();
        {
            let mut enc = cmd_bs.compute_encoder().unwrap();
            enc.set_pipeline(&ref_m1_lin);
            enc.set_buffer(0, &down_test_h16_dev, 0);
            enc.set_buffer(1, &tr_g_dev, 0);
            enc.set_buffer(2, &svh_dev, 0);
            enc.set_buffer(3, &out_ref_dev, 0);
            enc.set_buffer(4, &part_g_dev, 0);
            enc.set_buffer(5, &res_dev, 0);
            enc.set_bytes(6, &p_n_ref);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles.div_ceil(2), 4), MtlSize::grid_1d(128));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&finish_pso);
            enc.set_buffer(0, &part_g_dev, 0);
            enc.set_buffer(1, &svh_dev, 0);
            enc.set_buffer(2, &out_ref_dev, 0);
            enc.set_buffer(3, &f32_ref_dev, 0);
            enc.set_bytes(4, &p_n_ref);
            enc.set_buffer(5, &res_dev, 0);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&p_nox_lin);
            enc.set_buffer(0, &down_test_h16_dev, 0);
            enc.set_buffer(1, &tr_g_dev, 0);
            enc.set_buffer(2, &part_g_dev, 0);
            enc.set_bytes(3, &p_n_bsum);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles, 4), MtlSize::grid_1d(128));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&fin_xsum);
            enc.set_buffer(0, &part_g_dev, 0);
            enc.set_buffer(1, &svh_dev, 0);
            enc.set_buffer(2, &out_test_dev, 0);
            enc.set_buffer(3, &f32_tst_dev, 0);
            enc.set_bytes(4, &p_n_bsum);
            enc.set_buffer(5, &res_dev, 0);
            enc.set_buffer(6, &down_blk_sum, 0);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));
            enc.end();
        }
        cmd_bs.commit_and_wait().unwrap();
        f32_ref_dev.read_pod(0, &mut out_f32_r).unwrap();
        f32_tst_dev.read_pod(0, &mut out_f32_t).unwrap();
        for i in 0..rows {
            let tol = out_f32_r[i].abs() * 0.005 + 5e-3;
            assert!((out_f32_r[i] - out_f32_t[i]).abs() <= tol, "finish_wht128_svh_xsum bsum idx={i}: ref={} got={}", out_f32_r[i], out_f32_t[i]);
        }

        // Verify rmsnorm_exl3_prep_wht128_pair_xsum_h16 + _pad1=1 finish_gated_xsum scalar pair_sum parity.
        let rms_xsum = lib.pipeline("rmsnorm_exl3_prep_wht128_pair_xsum_h16").unwrap();
        let x_bf16_host: Vec<u16> = (0..cols).map(|i| half::bf16::from_f32(((i % 19) as f32 - 9.0) * 0.1).to_bits()).collect();
        let nw_f32_host: Vec<f32> = (0..cols).map(|i| 0.9 + (i % 5) as f32 * 0.05).collect();
        let suha_host: Vec<u16> = (0..cols).map(|i| half::f16::from_f32(if i % 2 == 0 { 1.0 } else { -1.0 }).to_bits()).collect();
        let suhb_host: Vec<u16> = (0..cols).map(|i| half::f16::from_f32(if i % 3 == 0 { 1.0 } else { -1.0 }).to_bits()).collect();
        let x_bf16_dev = ctx.upload_pod(&x_bf16_host).unwrap();
        let nw_dev = ctx.upload_pod(&nw_f32_host).unwrap();
        let suha_dev = ctx.upload_pod(&suha_host).unwrap();
        let suhb_dev = ctx.upload_pod(&suhb_host).unwrap();
        let xrot_a_dev = ctx.alloc_zeroed(cols * 2).unwrap();
        let xrot_b_dev = ctx.alloc_zeroed(cols * 2).unwrap();
        let pair_sum_dev = ctx.alloc_zeroed(8).unwrap();
        let down_ps_dev = ctx.alloc_zeroed(rows * 2).unwrap();
        let np = MslNormParams { t_count: 1, h_dim: cols as u32, has_weight: 1, has_next: 0, has_next_weight: 0, eps: 1e-6, add_one: 0.0, layer_scalar: 1.0 };
        let mut cmd_ps = ctx.command_buffer().unwrap();
        {
            let mut enc = cmd_ps.compute_encoder().unwrap();
            enc.set_pipeline(&rms_xsum);
            enc.set_buffer(0, &x_bf16_dev, 0);
            enc.set_buffer(1, &nw_dev, 0);
            enc.set_buffer(2, &suha_dev, 0);
            enc.set_buffer(3, &suhb_dev, 0);
            enc.set_buffer(4, &xrot_a_dev, 0);
            enc.set_buffer(5, &xrot_b_dev, 0);
            enc.set_buffer(6, &dummy_zero, 0);
            enc.set_bytes(7, &np);
            enc.set_buffer(8, &pair_sum_dev, 0);
            enc.dispatch_threadgroups(MtlSize::grid_1d(1), MtlSize::grid_1d(256));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&ref_m1_gat);
            enc.set_buffer(0, &xrot_a_dev, 0);
            enc.set_buffer(1, &xrot_b_dev, 0);
            enc.set_buffer(2, &tr_gu_dev, 0);
            enc.set_buffer(3, &svh_dev, 0);
            enc.set_buffer(4, &svh_dev, 0);
            enc.set_buffer(5, &down_suh_dev, 0);
            enc.set_buffer(6, &down_ref_h16_dev, 0);
            enc.set_buffer(7, &part_g_dev, 0);
            enc.set_buffer(8, &part_u_dev, 0);
            enc.set_bytes(9, &gp_n);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles, 4), MtlSize::grid_1d(128));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&finish_down);
            enc.set_buffer(0, &part_g_dev, 0);
            enc.set_buffer(1, &part_u_dev, 0);
            enc.set_buffer(2, &svh_dev, 0);
            enc.set_buffer(3, &svh_dev, 0);
            enc.set_buffer(4, &down_suh_dev, 0);
            enc.set_buffer(5, &down_ref_h16_dev, 0);
            enc.set_bytes(6, &gp_n);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&p_nox_gat);
            enc.set_buffer(0, &xrot_a_dev, 0);
            enc.set_buffer(1, &xrot_b_dev, 0);
            enc.set_buffer(2, &tr_gu_dev, 0);
            enc.set_buffer(3, &part_g_dev, 0);
            enc.set_buffer(4, &part_u_dev, 0);
            enc.set_bytes(5, &gp_n);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_tiles, 4), MtlSize::grid_1d(128));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&fin_gat_xsum);
            enc.set_buffer(0, &part_g_dev, 0);
            enc.set_buffer(1, &part_u_dev, 0);
            enc.set_buffer(2, &svh_dev, 0);
            enc.set_buffer(3, &svh_dev, 0);
            enc.set_buffer(4, &down_suh_dev, 0);
            enc.set_buffer(5, &down_ps_dev, 0);
            enc.set_bytes(6, &MslExl3GatedParams { _pad1: 1, ..gp_n });
            enc.set_buffer(7, &pair_sum_dev, 0);
            enc.set_buffer(8, &pair_sum_dev, 0);
            enc.set_buffer(9, &down_blk_sum, 0);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, 1), MtlSize::grid_1d(32));
            enc.end();
        }
        cmd_ps.commit_and_wait().unwrap();
        let mut xa_h = vec![0u16; cols];
        let mut xb_h = vec![0u16; cols];
        let mut ps_h = [0.0f32; 2];
        xrot_a_dev.read_pod(0, &mut xa_h).unwrap();
        xrot_b_dev.read_pod(0, &mut xb_h).unwrap();
        pair_sum_dev.read_pod(0, &mut ps_h).unwrap();
        let sa_ref: f32 = xa_h.iter().map(|&b| half::f16::from_bits(b).to_f32()).sum();
        let sb_ref: f32 = xb_h.iter().map(|&b| half::f16::from_bits(b).to_f32()).sum();
        assert!((sa_ref - ps_h[0]).abs() <= sa_ref.abs() * 0.002 + 1e-2);
        assert!((sb_ref - ps_h[1]).abs() <= sb_ref.abs() * 0.002 + 1e-2);
        down_ref_h16_dev.read_pod(0, &mut dr).unwrap();
        down_ps_dev.read_pod(0, &mut dt).unwrap();
        for i in 0..rows {
            let fr = half::f16::from_bits(dr[i]).to_f32();
            let ft = half::f16::from_bits(dt[i]).to_f32();
            assert!((fr - ft).abs() <= fr.abs() * 0.01 + 5e-3, "pair_sum gated idx={i}: ref={fr} got={ft}");
        }

        // Verify batched nox kernels (t=7, t=10), chunked gated_pk_nox_t8, and lm_head_topk_stage1_mt (t=10).
        let bt = 10usize;
        let xa_bt_h16: Vec<u16> = (0..bt * cols)
            .map(|i| half::f16::from_f32((((i * 19 + 5) % 29) as f32 - 14.0) * 0.04).to_bits())
            .collect();
        let xb_bt_h16: Vec<u16> = (0..bt * cols)
            .map(|i| half::f16::from_f32((((i * 23 + 3) % 27) as f32 - 13.0) * 0.04).to_bits())
            .collect();
        let xa_bt_dev = ctx.upload_pod(&xa_bt_h16).unwrap();
        let xb_bt_dev = ctx.upload_pod(&xb_bt_h16).unwrap();
        let part_bt_g = ctx.alloc_zeroed(bt * 4 * rows * 4).unwrap();
        let part_bt_u = ctx.alloc_zeroed(bt * 4 * rows * 4).unwrap();
        let out_bt_ref = ctx.alloc_zeroed(bt * rows * 2).unwrap();
        let out_bt_tst = ctx.alloc_zeroed(bt * rows * 2).unwrap();
        let f32_bt_ref = ctx.alloc_zeroed(bt * rows * 4).unwrap();
        let f32_bt_tst = ctx.alloc_zeroed(bt * rows * 4).unwrap();
        let p_bt_ref = MslExl3LinearParams {
            t_count: bt as u32,
            rows: rows as u32,
            cols: cols as u32,
            k_bits: 4,
            cb_id: 2,
            epilogue: 1,
            k_splits: 4,
            _pad0: 0,
        };
        let gemm_bt_16 = lib.pipeline("exl3_v12_gemm_1nt_nox_t16_k4").unwrap();
        let mut cmd_bt = ctx.command_buffer().unwrap();
        {
            let mut enc = cmd_bt.compute_encoder().unwrap();
            enc.set_pipeline(&mma_h16);
            enc.set_buffer(0, &xa_bt_dev, 0);
            enc.set_buffer(1, &tr_g_dev, 0);
            enc.set_buffer(2, &part_bt_g, 0);
            enc.set_bytes(3, &p_bt_ref);
            enc.dispatch_threadgroups(MtlSize::grid_3d(n_tiles, 1, 4), MtlSize::grid_1d(128));
            enc.memory_barrier_buffers();
            enc.set_pipeline(&finish_pso);
            enc.set_buffer(0, &part_bt_g, 0);
            enc.set_buffer(1, &svh_dev, 0);
            enc.set_buffer(2, &out_bt_ref, 0);
            enc.set_buffer(3, &f32_bt_ref, 0);
            enc.set_bytes(4, &p_bt_ref);
            enc.set_buffer(5, &res_dev, 0);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, bt), MtlSize::grid_1d(32));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&gemm_bt_16);
            enc.set_buffer(0, &xa_bt_dev, 0);
            enc.set_buffer(1, &tr_g_dev, 0);
            enc.set_buffer(2, &part_bt_g, 0);
            enc.set_bytes(3, &p_bt_ref);
            enc.dispatch_threadgroups(MtlSize::grid_3d(n_tiles, 1, 4), MtlSize::grid_1d(128));
            enc.memory_barrier_buffers();
            enc.set_pipeline(&fin_xsum);
            enc.set_buffer(0, &part_bt_g, 0);
            enc.set_buffer(1, &svh_dev, 0);
            enc.set_buffer(2, &out_bt_tst, 0);
            enc.set_buffer(3, &f32_bt_tst, 0);
            enc.set_bytes(4, &p_bt_ref);
            enc.set_buffer(5, &res_dev, 0);
            enc.set_buffer(6, &xa_bt_dev, 0);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, bt), MtlSize::grid_1d(32));
            enc.end();
        }
        cmd_bt.commit_and_wait().unwrap();
        let mut ref_bt_f = vec![0.0f32; bt * rows];
        let mut tst_bt_f = vec![0.0f32; bt * rows];
        f32_bt_ref.read_pod(0, &mut ref_bt_f).unwrap();
        f32_bt_tst.read_pod(0, &mut tst_bt_f).unwrap();
        for i in 0..bt * rows {
            let tol = ref_bt_f[i].abs() * 0.005 + 5e-3;
            assert!((ref_bt_f[i] - tst_bt_f[i]).abs() <= tol, "gemm_1nt_nox_t16 idx={i}: ref={} got={}", ref_bt_f[i], tst_bt_f[i]);
        }

        // Verify chunked gated_pk_nox_t8 (bt=10, ks=2) + finish_gated_silu_prep_down_xsum_h16 matches gated_coal_interleaved_t8/t4.
        let gat_t8_ref = lib.pipeline("exl3_gated_coal_interleaved_t8_k4_m1").unwrap();
        let gat_t8_nox = lib.pipeline("exl3_gated_pk_nox_t8_k4").unwrap();
        let gp_bt = MslExl3GatedParams {
            t_count: bt as u32,
            cols: cols as u32,
            inter: rows as u32,
            gate_k_bits: 4,
            up_k_bits: 4,
            gate_cb_id: 2,
            up_cb_id: 2,
            epilogue: 2,
            _pad0: 2,
            _pad1: 0,
        };
        let d_bt_ref = ctx.alloc_zeroed(bt * rows * 2).unwrap();
        let d_bt_tst = ctx.alloc_zeroed(bt * rows * 2).unwrap();
        let bt_blk_sum = ctx.alloc_zeroed(bt * (rows / 128).max(1) * 4).unwrap();
        let mut cmd_gbt = ctx.command_buffer().unwrap();
        {
            let mut enc = cmd_gbt.compute_encoder().unwrap();
            for (t0, tc) in [(0usize, 8u32), (8usize, 2u32)] {
                let cp = MslExl3GatedParams { t_count: tc, ..gp_bt };
                enc.set_pipeline(&gat_t8_ref);
                enc.set_buffer(0, &xa_bt_dev, t0 * cols * 2);
                enc.set_buffer(1, &xb_bt_dev, t0 * cols * 2);
                enc.set_buffer(2, &tr_gu_dev, 0);
                enc.set_buffer(3, &part_bt_g, t0 * 2 * rows * 4);
                enc.set_buffer(4, &part_bt_u, t0 * 2 * rows * 4);
                enc.set_bytes(5, &cp);
                enc.dispatch_threadgroups(MtlSize::grid_3d(n_tiles, 1, 2), MtlSize::grid_1d(128));
            }
            enc.memory_barrier_buffers();
            enc.set_pipeline(&finish_down);
            enc.set_buffer(0, &part_bt_g, 0);
            enc.set_buffer(1, &part_bt_u, 0);
            enc.set_buffer(2, &svh_dev, 0);
            enc.set_buffer(3, &svh_dev, 0);
            enc.set_buffer(4, &down_suh_dev, 0);
            enc.set_buffer(5, &d_bt_ref, 0);
            enc.set_bytes(6, &gp_bt);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, bt), MtlSize::grid_1d(32));
            enc.memory_barrier_buffers();

            for (t0, tc) in [(0usize, 8u32), (8usize, 2u32)] {
                let cp = MslExl3GatedParams { t_count: tc, ..gp_bt };
                enc.set_pipeline(&gat_t8_nox);
                enc.set_buffer(0, &xa_bt_dev, t0 * cols * 2);
                enc.set_buffer(1, &xb_bt_dev, t0 * cols * 2);
                enc.set_buffer(2, &tr_gu_dev, 0);
                enc.set_buffer(3, &part_bt_g, t0 * 2 * rows * 4);
                enc.set_buffer(4, &part_bt_u, t0 * 2 * rows * 4);
                enc.set_bytes(5, &cp);
                enc.dispatch_threadgroups(MtlSize::grid_3d(n_tiles, 1, 2), MtlSize::grid_1d(128));
            }
            enc.memory_barrier_buffers();
            enc.set_pipeline(&fin_gat_xsum);
            enc.set_buffer(0, &part_bt_g, 0);
            enc.set_buffer(1, &part_bt_u, 0);
            enc.set_buffer(2, &svh_dev, 0);
            enc.set_buffer(3, &svh_dev, 0);
            enc.set_buffer(4, &down_suh_dev, 0);
            enc.set_buffer(5, &d_bt_tst, 0);
            enc.set_bytes(6, &gp_bt);
            enc.set_buffer(7, &xa_bt_dev, 0);
            enc.set_buffer(8, &xb_bt_dev, 0);
            enc.set_buffer(9, &bt_blk_sum, 0);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows / 128, bt), MtlSize::grid_1d(32));
            enc.end();
        }
        cmd_gbt.commit_and_wait().unwrap();
        let mut dbr = vec![0u16; bt * rows];
        let mut dbt = vec![0u16; bt * rows];
        d_bt_ref.read_pod(0, &mut dbr).unwrap();
        d_bt_tst.read_pod(0, &mut dbt).unwrap();
        for i in 0..bt * rows {
            let fr = half::f16::from_bits(dbr[i]).to_f32();
            let ft = half::f16::from_bits(dbt[i]).to_f32();
            assert!((fr - ft).abs() <= fr.abs() * 0.005 + 5e-3, "gated_pk_nox_t8 chunked idx={i}: ref={fr} got={ft}");
        }

        // Verify exl3_lm_head_topk_stage1_mt_k6_m{0,1} matches per-token top-1 for bt=10, vocab=251.
        for m in [0u32, 1u32] {
            let tr6_ref: Vec<u32> = (0..(n_tiles * k_tiles * 48))
                .map(|i| ((i as u32).wrapping_mul(0x7F4A_7C15).wrapping_add(13 + m)) ^ ((i as u32) << 3))
                .collect();
            let tr6_dev = ctx.upload_pod(&tr6_ref).unwrap();
            let mt_pso = lib.pipeline(&format!("exl3_lm_head_topk_stage1_mt_k6_m{m}")).unwrap();
            let s1_pso = lib.pipeline(&format!("exl3_lm_head_topk_stage1_tg256_k6_m{m}")).unwrap();
            let ps_ref_d = ctx.alloc_zeroed(bt * n_parts * 16 * 4).unwrap();
            let pi_ref_d = ctx.alloc_zeroed(bt * n_parts * 16 * 4).unwrap();
            let ps_mt_d = ctx.alloc_zeroed(bt * n_parts * 16 * 4).unwrap();
            let pi_mt_d = ctx.alloc_zeroed(bt * n_parts * 16 * 4).unwrap();
            let p_lm = MslLmHeadParams {
                t_count: bt as u32,
                vocab: vocab as u32,
                h_dim: cols as u32,
                n_parts: n_parts as u32,
                k_top: 1,
                use_hadamard: (6 << 4) | if m == 1 { 2 } else { 1 },
                softcap: 0.0,
                tensor_scale: 1.0,
            };
            let mut cmd_lm = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd_lm.compute_encoder().unwrap();
                enc.set_pipeline(&s1_pso);
                enc.set_buffer(0, &xa_bt_dev, 0);
                enc.set_buffer(1, &tr6_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &ps_ref_d, 0);
                enc.set_buffer(4, &pi_ref_d, 0);
                enc.set_bytes(5, &p_lm);
                enc.dispatch_threadgroups(MtlSize::grid_2d(n_parts, bt), MtlSize::grid_1d(256));
                enc.memory_barrier_buffers();

                enc.set_pipeline(&mt_pso);
                enc.set_buffer(0, &xa_bt_dev, 0);
                enc.set_buffer(1, &tr6_dev, 0);
                enc.set_buffer(2, &svh_dev, 0);
                enc.set_buffer(3, &ps_mt_d, 0);
                enc.set_buffer(4, &pi_mt_d, 0);
                enc.set_bytes(5, &p_lm);
                enc.dispatch_threadgroups(MtlSize::grid_2d(n_parts, 1), MtlSize::grid_1d(256));
                enc.end();
            }
            cmd_lm.commit_and_wait().unwrap();
            let mut psr = vec![0.0f32; bt * n_parts * 16];
            let mut pir = vec![0u32; bt * n_parts * 16];
            let mut psm = vec![0.0f32; bt * n_parts * 16];
            let mut pim = vec![0u32; bt * n_parts * 16];
            ps_ref_d.read_pod(0, &mut psr).unwrap();
            pi_ref_d.read_pod(0, &mut pir).unwrap();
            ps_mt_d.read_pod(0, &mut psm).unwrap();
            pi_mt_d.read_pod(0, &mut pim).unwrap();
            for ti in 0..bt {
                let s0 = ti * n_parts * 16;
                let e0 = s0 + n_parts * 16;
                let top_r = (s0..e0).filter(|&i| pir[i] != u32::MAX).max_by(|&a, &b| psr[a].total_cmp(&psr[b])).map(|i| pir[i]).unwrap();
                let top_m = (s0..e0).filter(|&i| pim[i] != u32::MAX).max_by(|&a, &b| psm[a].total_cmp(&psm[b])).map(|i| pim[i]).unwrap();
                assert_eq!(top_r, top_m, "lm_head_topk_stage1_mt m={m} t={ti} top1 mismatch");
            }
        }
    }

}

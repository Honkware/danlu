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

// Kernel 5: Split-K / multi-token WHT-128 + svh finish kernel.
// Reads part_f32[t_count, k_splits, rows] and writes BF16 (epilogue == 0) or F32 (epilogue == 1).
// Grid: (rows / 128, t_count, 1), Threadgroup: (32, 1, 1).
kernel void exl3_finish_wht128_svh(
    device const float* part_f32 [[buffer(0)]],
    device const ushort* svh_f16 [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslExl3LinearParams& p [[buffer(4)]],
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
"#,
    );
    s
}

#[cfg(test)]
mod tests {
    use super::build_msl_exl3_module;
    use crate::metal_driver::{MetalContext, MtlSize, probe_metal_device};
    use crate::msl::{MslExl3GatedParams, MslExl3LinearParams};

    #[test]
    fn coalesced_exl3_kernels_compile_and_match_v12_oracle() {
        let src = build_msl_exl3_module();
        for k in [2u32, 3, 4, 5, 6, 8] {
            for m in [0u32, 1] {
                assert!(src.contains(&format!("kernel void exl3_v12_gemv_coal_k{k}_m{m}(")));
                assert!(src.contains(&format!("kernel void exl3_gated_coal_t1_k{k}_m{m}(")));
            }
        }
        assert!(src.contains("kernel void exl3_v12_gemv_coal_generic("));
        assert!(src.contains("kernel void exl3_gated_coal_t1_generic("));
        assert!(src.contains("kernel void exl3_gated_coal("));
        assert!(src.contains("kernel void exl3_mma_few_coal("));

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
}

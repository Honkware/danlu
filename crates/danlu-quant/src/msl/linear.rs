use super::MSL_COMMON_HEADER;

pub fn build_msl_linear_module() -> String {
    let mut s = String::with_capacity(32768);
    s.push_str(MSL_COMMON_HEADER);
    s.push_str("#include <metal_simdgroup_matrix>\n");
    s.push_str(
        r#"
inline half clamp_f32_to_half(float v) {
    return half(clamp(v, -65504.0f, 65504.0f));
}

inline void write_linear_epilogue(
    uint epilogue,
    uint out_idx,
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

// BF16 GEMV (t_count == 1): 8 simdgroups x 1 row/simdgroup, barrier-free vectorized loads.
// Grid: (ceil(rows / 8), 1, 1), Threadgroup: (256, 1, 1).
kernel void gemv_bf16(
    device const ushort* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_x * 8u + simd_id;
    if (row >= p.rows) {
        return;
    }
    bool gated = p.epilogue >= 2u;
    ulong w_base = ulong(row) * ulong(p.cols);
    ulong w_up_base = gated ? (ulong(row + p.rows) * ulong(p.cols)) : ulong(0);

    float acc = 0.0f;
    float acc_up = 0.0f;

    if ((p.cols & 3u) == 0u) {
        device const ushort4* x4 = reinterpret_cast<device const ushort4*>(x);
        device const ushort4* w4 = reinterpret_cast<device const ushort4*>(w + w_base);
        device const ushort4* wu4 = reinterpret_cast<device const ushort4*>(w + w_up_base);
        uint n4 = p.cols >> 2;
        float4 v_acc = float4(0.0f);
        float4 v_up = float4(0.0f);
        uint k = lane;
        for (; k + 32u < n4; k += 64u) {
            float4 fx0 = bf16x4_to_f32x4(x4[k]);
            float4 fx1 = bf16x4_to_f32x4(x4[k + 32u]);
            v_acc = fma(fx0, bf16x4_to_f32x4(w4[k]), v_acc);
            v_acc = fma(fx1, bf16x4_to_f32x4(w4[k + 32u]), v_acc);
            if (gated) {
                v_up = fma(fx0, bf16x4_to_f32x4(wu4[k]), v_up);
                v_up = fma(fx1, bf16x4_to_f32x4(wu4[k + 32u]), v_up);
            }
        }
        if (k < n4) {
            float4 fx = bf16x4_to_f32x4(x4[k]);
            v_acc = fma(fx, bf16x4_to_f32x4(w4[k]), v_acc);
            if (gated) {
                v_up = fma(fx, bf16x4_to_f32x4(wu4[k]), v_up);
            }
        }
        acc = (v_acc.x + v_acc.y) + (v_acc.z + v_acc.w);
        acc_up = (v_up.x + v_up.y) + (v_up.z + v_up.w);
    } else {
        for (uint k = lane; k < p.cols; k += 32u) {
            float xv = bf16_to_f32(x[k]);
            acc = fma(bf16_to_f32(w[w_base + k]), xv, acc);
            if (gated) {
                acc_up = fma(bf16_to_f32(w[w_up_base + k]), xv, acc_up);
            }
        }
    }

    float sum0 = simd_sum(acc);
    float sum1 = gated ? simd_sum(acc_up) : 0.0f;
    if (lane == 0u) {
        write_linear_epilogue(p.epilogue, row, sum0, sum1, out_bf16, out_f32);
    }
}

// BF16 batched linear (arbitrary t_count >= 1): T_TILE=8, K_TILE=256 (8 KB threadgroup tile).
// Grid: (ceil(rows / 8), ceil(t_count / 8), 1), Threadgroup: (256, 1, 1).
kernel void linear_bf16(
    device const ushort* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[8 * 256];
    uint row = tg_id.x * 8u + simd_id;
    uint t0 = tg_id.y * 8u;
    uint t_n = (t0 < p.t_count) ? min(8u, p.t_count - t0) : 0u;
    if (t_n == 0u) {
        return;
    }

    bool active = row < p.rows;
    bool gated = p.epilogue >= 2u;
    uint row_up = row + p.rows;
    ulong w_base = active ? (ulong(row) * ulong(p.cols)) : ulong(0);
    ulong w_up_base = (active && gated) ? (ulong(row_up) * ulong(p.cols)) : ulong(0);

    float acc[8];
    float acc_up[8];
    for (uint ti = 0u; ti < 8u; ++ti) {
        acc[ti] = 0.0f;
        acc_up[ti] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.cols; k0 += 256u) {
        uint tile = min(256u, p.cols - k0);
        for (uint idx = tid; idx < t_n * tile; idx += 256u) {
            uint ti = idx / tile;
            uint ki = idx - ti * tile;
            sx[ti * 256u + ki] = bf16_to_f32(x[ulong(t0 + ti) * ulong(p.cols) + k0 + ki]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            if ((p.cols & 3u) == 0u) {
                uint tile4 = tile >> 2;
                device const ushort4* w4 = reinterpret_cast<device const ushort4*>(w + w_base + k0);
                device const ushort4* wu4 = reinterpret_cast<device const ushort4*>(w + w_up_base + k0);
                for (uint k4 = lane; k4 < tile4; k4 += 32u) {
                    float4 fw = bf16x4_to_f32x4(w4[k4]);
                    float4 fu = gated ? bf16x4_to_f32x4(wu4[k4]) : float4(0.0f);
                    for (uint ti = 0u; ti < t_n; ++ti) {
                        threadgroup const float4* sx4 =
                            reinterpret_cast<threadgroup const float4*>(sx + ti * 256u);
                        float4 fx = sx4[k4];
                        acc[ti] += dot(fw, fx);
                        if (gated) {
                            acc_up[ti] += dot(fu, fx);
                        }
                    }
                }
                for (uint k = (tile4 << 2) + lane; k < tile; k += 32u) {
                    float w0 = bf16_to_f32(w[w_base + k0 + k]);
                    float wu = gated ? bf16_to_f32(w[w_up_base + k0 + k]) : 0.0f;
                    for (uint ti = 0u; ti < t_n; ++ti) {
                        float xv = sx[ti * 256u + k];
                        acc[ti] += w0 * xv;
                        if (gated) {
                            acc_up[ti] += wu * xv;
                        }
                    }
                }
            } else {
                for (uint k = lane; k < tile; k += 32u) {
                    float w0 = bf16_to_f32(w[w_base + k0 + k]);
                    float wu = gated ? bf16_to_f32(w[w_up_base + k0 + k]) : 0.0f;
                    for (uint ti = 0u; ti < t_n; ++ti) {
                        float xv = sx[ti * 256u + k];
                        acc[ti] += w0 * xv;
                        if (gated) {
                            acc_up[ti] += wu * xv;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        for (uint ti = 0u; ti < t_n; ++ti) {
            float sum0 = simd_sum(acc[ti]);
            float sum1 = gated ? simd_sum(acc_up[ti]) : 0.0f;
            if (lane == 0u) {
                uint out_idx = (t0 + ti) * p.rows + row;
                write_linear_epilogue(p.epilogue, out_idx, sum0, sum1, out_bf16, out_f32);
            }
        }
    }
}

// FP8 E4M3FN GEMV (t_count == 1): barrier-free vectorized loads with per-row float scale.
// Grid: (ceil(rows / 8), 1, 1), Threadgroup: (256, 1, 1).
kernel void gemv_fp8(
    device const ushort* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    constant MslLinearParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_x * 8u + simd_id;
    if (row >= p.rows) {
        return;
    }
    bool gated = p.epilogue >= 2u;
    uint row_up = row + p.rows;
    ulong w_base = ulong(row) * ulong(p.cols);
    ulong w_up_base = gated ? (ulong(row_up) * ulong(p.cols)) : ulong(0);

    float acc = 0.0f;
    float acc_up = 0.0f;

    if ((p.cols & 7u) == 0u) {
        device const ushort4* x4 = reinterpret_cast<device const ushort4*>(x);
        device const uint2* w8 = reinterpret_cast<device const uint2*>(w + w_base);
        device const uint2* wu8 = reinterpret_cast<device const uint2*>(w + w_up_base);
        uint n8 = p.cols >> 3;
        float4 v_acc = float4(0.0f);
        float4 v_up = float4(0.0f);
        for (uint k = lane; k < n8; k += 32u) {
            uint2 pw = w8[k];
            uint xk = k << 1;
            float4 fx0 = bf16x4_to_f32x4(x4[xk]);
            float4 fx1 = bf16x4_to_f32x4(x4[xk + 1u]);
            v_acc = fma(fx0, e4m3x4_to_f32x4(pw.x), v_acc);
            v_acc = fma(fx1, e4m3x4_to_f32x4(pw.y), v_acc);
            if (gated) {
                uint2 pu = wu8[k];
                v_up = fma(fx0, e4m3x4_to_f32x4(pu.x), v_up);
                v_up = fma(fx1, e4m3x4_to_f32x4(pu.y), v_up);
            }
        }
        acc = (v_acc.x + v_acc.y) + (v_acc.z + v_acc.w);
        acc_up = (v_up.x + v_up.y) + (v_up.z + v_up.w);
    } else if ((p.cols & 3u) == 0u) {
        device const ushort4* x4 = reinterpret_cast<device const ushort4*>(x);
        device const uchar4* w4 = reinterpret_cast<device const uchar4*>(w + w_base);
        device const uchar4* wu4 = reinterpret_cast<device const uchar4*>(w + w_up_base);
        uint n4 = p.cols >> 2;
        float4 v_acc = float4(0.0f);
        float4 v_up = float4(0.0f);
        for (uint k = lane; k < n4; k += 32u) {
            float4 fx = bf16x4_to_f32x4(x4[k]);
            uchar4 bw = w4[k];
            v_acc = fma(fx, float4(e4m3_to_f32(bw.x), e4m3_to_f32(bw.y), e4m3_to_f32(bw.z), e4m3_to_f32(bw.w)), v_acc);
            if (gated) {
                uchar4 bu = wu4[k];
                v_up = fma(fx, float4(e4m3_to_f32(bu.x), e4m3_to_f32(bu.y), e4m3_to_f32(bu.z), e4m3_to_f32(bu.w)), v_up);
            }
        }
        acc = (v_acc.x + v_acc.y) + (v_acc.z + v_acc.w);
        acc_up = (v_up.x + v_up.y) + (v_up.z + v_up.w);
    } else {
        for (uint k = lane; k < p.cols; k += 32u) {
            float xv = bf16_to_f32(x[k]);
            acc = fma(e4m3_to_f32(w[w_base + k]), xv, acc);
            if (gated) {
                acc_up = fma(e4m3_to_f32(w[w_up_base + k]), xv, acc_up);
            }
        }
    }

    float sum0 = simd_sum(acc) * scales[row];
    float sum1 = gated ? (simd_sum(acc_up) * scales[row_up]) : 0.0f;
    if (lane == 0u) {
        write_linear_epilogue(p.epilogue, row, sum0, sum1, out_bf16, out_f32);
    }
}

// FP8 E4M3FN batched linear (arbitrary t_count >= 1).
// Grid: (ceil(rows / 8), ceil(t_count / 8), 1), Threadgroup: (256, 1, 1).
kernel void linear_fp8(
    device const ushort* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    constant MslLinearParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[8 * 256];
    uint row = tg_id.x * 8u + simd_id;
    uint t0 = tg_id.y * 8u;
    uint t_n = (t0 < p.t_count) ? min(8u, p.t_count - t0) : 0u;
    if (t_n == 0u) {
        return;
    }

    bool active = row < p.rows;
    bool gated = p.epilogue >= 2u;
    uint row_up = row + p.rows;
    ulong w_base = active ? (ulong(row) * ulong(p.cols)) : ulong(0);
    ulong w_up_base = (active && gated) ? (ulong(row_up) * ulong(p.cols)) : ulong(0);

    float acc[8];
    float acc_up[8];
    for (uint ti = 0u; ti < 8u; ++ti) {
        acc[ti] = 0.0f;
        acc_up[ti] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.cols; k0 += 256u) {
        uint tile = min(256u, p.cols - k0);
        for (uint idx = tid; idx < t_n * tile; idx += 256u) {
            uint ti = idx / tile;
            uint ki = idx - ti * tile;
            sx[ti * 256u + ki] = bf16_to_f32(x[ulong(t0 + ti) * ulong(p.cols) + k0 + ki]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            if ((p.cols & 3u) == 0u) {
                uint tile4 = tile >> 2;
                device const uint* w4 = reinterpret_cast<device const uint*>(w + w_base + k0);
                device const uint* wu4 = reinterpret_cast<device const uint*>(w + w_up_base + k0);
                for (uint k4 = lane; k4 < tile4; k4 += 32u) {
                    float4 fw = e4m3x4_to_f32x4(w4[k4]);
                    float4 fu = gated ? e4m3x4_to_f32x4(wu4[k4]) : float4(0.0f);
                    for (uint ti = 0u; ti < t_n; ++ti) {
                        threadgroup const float4* sx4 =
                            reinterpret_cast<threadgroup const float4*>(sx + ti * 256u);
                        float4 fx = sx4[k4];
                        acc[ti] += dot(fw, fx);
                        if (gated) {
                            acc_up[ti] += dot(fu, fx);
                        }
                    }
                }
                for (uint k = (tile4 << 2) + lane; k < tile; k += 32u) {
                    float w0 = e4m3_to_f32(w[w_base + k0 + k]);
                    float wu = gated ? e4m3_to_f32(w[w_up_base + k0 + k]) : 0.0f;
                    for (uint ti = 0u; ti < t_n; ++ti) {
                        float xv = sx[ti * 256u + k];
                        acc[ti] += w0 * xv;
                        if (gated) {
                            acc_up[ti] += wu * xv;
                        }
                    }
                }
            } else {
                for (uint k = lane; k < tile; k += 32u) {
                    float w0 = e4m3_to_f32(w[w_base + k0 + k]);
                    float wu = gated ? e4m3_to_f32(w[w_up_base + k0 + k]) : 0.0f;
                    for (uint ti = 0u; ti < t_n; ++ti) {
                        float xv = sx[ti * 256u + k];
                        acc[ti] += w0 * xv;
                        if (gated) {
                            acc_up[ti] += wu * xv;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        float sc0 = scales[row];
        float sc1 = gated ? scales[row_up] : 1.0f;
        for (uint ti = 0u; ti < t_n; ++ti) {
            float sum0 = simd_sum(acc[ti]) * sc0;
            float sum1 = gated ? (simd_sum(acc_up[ti]) * sc1) : 0.0f;
            if (lane == 0u) {
                uint out_idx = (t0 + ti) * p.rows + row;
                write_linear_epilogue(p.epilogue, out_idx, sum0, sum1, out_bf16, out_f32);
            }
        }
    }
}

inline void hadamard16_f32x4(
    thread float4& b0,
    thread float4& b1,
    thread float4& b2,
    thread float4& b3
) {
    b0 = float4(b0.x + b0.y, b0.x - b0.y, b0.z + b0.w, b0.z - b0.w);
    b1 = float4(b1.x + b1.y, b1.x - b1.y, b1.z + b1.w, b1.z - b1.w);
    b2 = float4(b2.x + b2.y, b2.x - b2.y, b2.z + b2.w, b2.z - b2.w);
    b3 = float4(b3.x + b3.y, b3.x - b3.y, b3.z + b3.w, b3.z - b3.w);
    b0 = float4(b0.xy + b0.zw, b0.xy - b0.zw);
    b1 = float4(b1.xy + b1.zw, b1.xy - b1.zw);
    b2 = float4(b2.xy + b2.zw, b2.xy - b2.zw);
    b3 = float4(b3.xy + b3.zw, b3.xy - b3.zw);
    float4 s0 = b0 + b1;
    b1 = b0 - b1;
    b0 = s0;
    float4 s2 = b2 + b3;
    b3 = b2 - b3;
    b2 = s2;
    float4 u0 = (b0 + b2) * 0.25f;
    b2 = (b0 - b2) * 0.25f;
    b0 = u0;
    float4 u1 = (b1 + b3) * 0.25f;
    b3 = (b1 - b3) * 0.25f;
    b1 = u1;
}

inline void unpack_x_blk16_nvfp4_opt(
    device const ushort4* xt,
    bool use_had,
    thread float2& x04_l,
    thread float2& x15_l,
    thread float2& x26_l,
    thread float2& x37_l,
    thread float2& x04_h,
    thread float2& x15_h,
    thread float2& x26_h,
    thread float2& x37_h
) {
    float4 fx0 = bf16x4_to_f32x4(xt[0]);
    float4 fx1 = bf16x4_to_f32x4(xt[1]);
    float4 fx2 = bf16x4_to_f32x4(xt[2]);
    float4 fx3 = bf16x4_to_f32x4(xt[3]);
    if (use_had) {
        hadamard16_f32x4(fx0, fx1, fx2, fx3);
    }
    x04_l = float2(fx0.x, fx1.x);
    x15_l = float2(fx0.y, fx1.y);
    x26_l = float2(fx0.z, fx1.z);
    x37_l = float2(fx0.w, fx1.w);
    x04_h = float2(fx2.x, fx3.x);
    x15_h = float2(fx2.y, fx3.y);
    x26_h = float2(fx2.z, fx3.z);
    x37_h = float2(fx2.w, fx3.w);
}

inline void unpack_x_blk16_nvfp4(
    device const ushort4* xt,
    thread float2& x04_l,
    thread float2& x15_l,
    thread float2& x26_l,
    thread float2& x37_l,
    thread float2& x04_h,
    thread float2& x15_h,
    thread float2& x26_h,
    thread float2& x37_h
) {
    unpack_x_blk16_nvfp4_opt(
        xt, false, x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h
    );
}

// NVFP4 GEMV (t_count == 1): cols must be divisible by 16, pre-Hadamard inputs expected.
// 4 simdgroups (128 threads): linear computes 2 rows/simdgroup (8 rows/TG),
// gated computes 1 pair/simdgroup (4 rows/TG) with paired-nibble half2 decoding.
// Grid: linear=(ceil(rows / 8), 1, 1), gated=(ceil(rows / 4), 1, 1), TG=(128, 1, 1).
kernel void gemv_nvfp4(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const uchar* w_scales [[buffer(2)]],
    device const float* scale2 [[buffer(3)]],
    device ushort* out_bf16 [[buffer(4)]],
    device float* out_f32 [[buffer(5)]],
    constant MslLinearParams& p [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    bool gated = p.epilogue >= 2u;
    uint half_cols = p.cols >> 1;
    uint blk_cols = p.cols >> 4;
    uint even_blk_cols = blk_cols & ~1u;
    device const ushort4* x4 = reinterpret_cast<device const ushort4*>(x);
    float sc0 = scale2[0];

    if (!gated) {
        uint r0 = (tg_x * 4u + simd_id) * 2u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        uint r1 = has1 ? (r0 + 1u) : r0;
        device const uint2* wp0 = reinterpret_cast<device const uint2*>(w_packed + ulong(r0) * ulong(half_cols));
        device const uint2* wp1 = reinterpret_cast<device const uint2*>(w_packed + ulong(r1) * ulong(half_cols));
        device const uchar* s0 = w_scales + ulong(r0) * ulong(blk_cols);
        device const uchar* s1 = w_scales + ulong(r1) * ulong(blk_cols);

        float a0 = 0.0f;
        float a1 = 0.0f;
        for (uint gb2 = lane << 1u; gb2 < even_blk_cols; gb2 += 64u) {
            packed_uint4 wq0 = *(reinterpret_cast<device const packed_uint4*>(wp0 + gb2));
            packed_uint4 wq1 = *(reinterpret_cast<device const packed_uint4*>(wp1 + gb2));
            packed_uchar2 sc_a = *(reinterpret_cast<device const packed_uchar2*>(s0 + gb2));
            packed_uchar2 sc_b = *(reinterpret_cast<device const packed_uchar2*>(s1 + gb2));
            float2 x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h;
            unpack_x_blk16_nvfp4(x4 + (gb2 << 2u), x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            a0 += dot_nvfp4_w04_blk(uint2(wq0[0], wq0[1]), sc_a[0], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            a1 += dot_nvfp4_w04_blk(uint2(wq1[0], wq1[1]), sc_b[0], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            unpack_x_blk16_nvfp4(x4 + ((gb2 + 1u) << 2u), x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            a0 += dot_nvfp4_w04_blk(uint2(wq0[2], wq0[3]), sc_a[1], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            a1 += dot_nvfp4_w04_blk(uint2(wq1[2], wq1[3]), sc_b[1], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
        }
        if (even_blk_cols < blk_cols && lane == 0u) {
            uint gb = even_blk_cols;
            float2 x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h;
            unpack_x_blk16_nvfp4(x4 + (gb << 2u), x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            a0 += dot_nvfp4_w04_blk(wp0[gb], s0[gb], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            a1 += dot_nvfp4_w04_blk(wp1[gb], s1[gb], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
        }
        float sum0 = simd_sum(a0) * sc0;
        float sum1 = simd_sum(a1) * sc0;
        if (lane == 0u) {
            write_linear_epilogue(p.epilogue, r0, sum0, 0.0f, out_bf16, out_f32);
            if (has1) {
                write_linear_epilogue(p.epilogue, r1, sum1, 0.0f, out_bf16, out_f32);
            }
        }
    } else {
        uint row = tg_x * 4u + simd_id;
        if (row >= p.rows) {
            return;
        }
        uint row_up = row + p.rows;
        device const uint2* wg = reinterpret_cast<device const uint2*>(w_packed + ulong(row) * ulong(half_cols));
        device const uint2* wu = reinterpret_cast<device const uint2*>(w_packed + ulong(row_up) * ulong(half_cols));
        device const uchar* sg = w_scales + ulong(row) * ulong(blk_cols);
        device const uchar* su = w_scales + ulong(row_up) * ulong(blk_cols);

        float ag = 0.0f;
        float au = 0.0f;
        for (uint gb2 = lane << 1u; gb2 < even_blk_cols; gb2 += 64u) {
            packed_uint4 wqg = *(reinterpret_cast<device const packed_uint4*>(wg + gb2));
            packed_uint4 wqu = *(reinterpret_cast<device const packed_uint4*>(wu + gb2));
            packed_uchar2 sc_g = *(reinterpret_cast<device const packed_uchar2*>(sg + gb2));
            packed_uchar2 sc_u = *(reinterpret_cast<device const packed_uchar2*>(su + gb2));
            float2 x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h;
            unpack_x_blk16_nvfp4(x4 + (gb2 << 2u), x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            ag += dot_nvfp4_w04_blk(uint2(wqg[0], wqg[1]), sc_g[0], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            au += dot_nvfp4_w04_blk(uint2(wqu[0], wqu[1]), sc_u[0], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            unpack_x_blk16_nvfp4(x4 + ((gb2 + 1u) << 2u), x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            ag += dot_nvfp4_w04_blk(uint2(wqg[2], wqg[3]), sc_g[1], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            au += dot_nvfp4_w04_blk(uint2(wqu[2], wqu[3]), sc_u[1], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
        }
        if (even_blk_cols < blk_cols && lane == 0u) {
            uint gb = even_blk_cols;
            float2 x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h;
            unpack_x_blk16_nvfp4(x4 + (gb << 2u), x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            ag += dot_nvfp4_w04_blk(wg[gb], sg[gb], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            au += dot_nvfp4_w04_blk(wu[gb], su[gb], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
        }
        float sum0 = simd_sum(ag) * sc0;
        float sum1 = simd_sum(au) * scale2[1];
        if (lane == 0u) {
            write_linear_epilogue(p.epilogue, row, sum0, sum1, out_bf16, out_f32);
        }
    }
}

// NVFP4 GEMV with inline 16-elem Walsh-Hadamard fallback when pre-Hadamard input is unavailable.
// Kept separate from gemv_nvfp4 so xv[16] registers never inflate the pre-Hadamard hot path.
// Grid: linear=(ceil(rows / 8), 1, 1), gated=(ceil(rows / 4), 1, 1), TG=(128, 1, 1).
kernel void gemv_nvfp4_had(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const uchar* w_scales [[buffer(2)]],
    device const float* scale2 [[buffer(3)]],
    device ushort* out_bf16 [[buffer(4)]],
    device float* out_f32 [[buffer(5)]],
    constant MslLinearParams& p [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    bool gated = p.epilogue >= 2u;
    uint half_cols = p.cols >> 1;
    uint blk_cols = p.cols >> 4;
    device const ushort4* x4 = reinterpret_cast<device const ushort4*>(x);
    float sc0 = scale2[0];

    if (!gated) {
        uint r0 = (tg_x * 4u + simd_id) * 2u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        uint r1 = has1 ? (r0 + 1u) : r0;
        device const uint2* wp0 = reinterpret_cast<device const uint2*>(w_packed + ulong(r0) * ulong(half_cols));
        device const uint2* wp1 = reinterpret_cast<device const uint2*>(w_packed + ulong(r1) * ulong(half_cols));
        device const uchar* s0 = w_scales + ulong(r0) * ulong(blk_cols);
        device const uchar* s1 = w_scales + ulong(r1) * ulong(blk_cols);

        float a0 = 0.0f;
        float a1 = 0.0f;
        for (uint gb = lane; gb < blk_cols; gb += 32u) {
            device const ushort4* xt = x4 + (gb << 2);
            float4 b0 = bf16x4_to_f32x4(xt[0]);
            float4 b1 = bf16x4_to_f32x4(xt[1]);
            float4 b2 = bf16x4_to_f32x4(xt[2]);
            float4 b3 = bf16x4_to_f32x4(xt[3]);
            if (p.use_hadamard != 0u) {
                float xv[16] = {
                    b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w,
                    b2.x, b2.y, b2.z, b2.w, b3.x, b3.y, b3.z, b3.w
                };
                hadamard16_inplace(xv);
                b0 = float4(xv[0], xv[1], xv[2], xv[3]);
                b1 = float4(xv[4], xv[5], xv[6], xv[7]);
                b2 = float4(xv[8], xv[9], xv[10], xv[11]);
                b3 = float4(xv[12], xv[13], xv[14], xv[15]);
            }
            a0 += dot_nvfp4_blk_f32x4(wp0[gb], s0[gb], b0, b1, b2, b3);
            a1 += dot_nvfp4_blk_f32x4(wp1[gb], s1[gb], b0, b1, b2, b3);
        }
        float sum0 = simd_sum(a0) * sc0;
        float sum1 = simd_sum(a1) * sc0;
        if (lane == 0u) {
            write_linear_epilogue(p.epilogue, r0, sum0, 0.0f, out_bf16, out_f32);
            if (has1) {
                write_linear_epilogue(p.epilogue, r1, sum1, 0.0f, out_bf16, out_f32);
            }
        }
    } else {
        uint row = tg_x * 4u + simd_id;
        if (row >= p.rows) {
            return;
        }
        uint row_up = row + p.rows;
        device const uint2* wg = reinterpret_cast<device const uint2*>(w_packed + ulong(row) * ulong(half_cols));
        device const uint2* wu = reinterpret_cast<device const uint2*>(w_packed + ulong(row_up) * ulong(half_cols));
        device const uchar* sg = w_scales + ulong(row) * ulong(blk_cols);
        device const uchar* su = w_scales + ulong(row_up) * ulong(blk_cols);

        float ag = 0.0f;
        float au = 0.0f;
        for (uint gb = lane; gb < blk_cols; gb += 32u) {
            device const ushort4* xt = x4 + (gb << 2);
            float4 b0 = bf16x4_to_f32x4(xt[0]);
            float4 b1 = bf16x4_to_f32x4(xt[1]);
            float4 b2 = bf16x4_to_f32x4(xt[2]);
            float4 b3 = bf16x4_to_f32x4(xt[3]);
            if (p.use_hadamard != 0u) {
                float xv[16] = {
                    b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w,
                    b2.x, b2.y, b2.z, b2.w, b3.x, b3.y, b3.z, b3.w
                };
                hadamard16_inplace(xv);
                b0 = float4(xv[0], xv[1], xv[2], xv[3]);
                b1 = float4(xv[4], xv[5], xv[6], xv[7]);
                b2 = float4(xv[8], xv[9], xv[10], xv[11]);
                b3 = float4(xv[12], xv[13], xv[14], xv[15]);
            }
            ag += dot_nvfp4_blk_f32x4(wg[gb], sg[gb], b0, b1, b2, b3);
            au += dot_nvfp4_blk_f32x4(wu[gb], su[gb], b0, b1, b2, b3);
        }
        float sum0 = simd_sum(ag) * sc0;
        float sum1 = simd_sum(au) * scale2[1];
        if (lane == 0u) {
            write_linear_epilogue(p.epilogue, row, sum0, sum1, out_bf16, out_f32);
        }
    }
}

// NVFP4 batched linear (arbitrary t_count >= 1, T_TILE=8, K_TILE=256).
// Grid: (ceil(rows / 8), ceil(t_count / 8), 1), Threadgroup: (256, 1, 1).
kernel void linear_nvfp4(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const uchar* w_scales [[buffer(2)]],
    device const float* scale2 [[buffer(3)]],
    device ushort* out_bf16 [[buffer(4)]],
    device float* out_f32 [[buffer(5)]],
    constant MslLinearParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[8 * 256];
    uint row = tg_id.x * 8u + simd_id;
    uint t0 = tg_id.y * 8u;
    uint t_n = (t0 < p.t_count) ? min(8u, p.t_count - t0) : 0u;
    if (t_n == 0u) {
        return;
    }

    bool active = row < p.rows;
    bool gated = p.epilogue >= 2u;
    uint row_up = row + p.rows;
    uint half_cols = p.cols >> 1;
    uint blk_cols = p.cols >> 4;
    ulong w_base = active ? (ulong(row) * ulong(half_cols)) : ulong(0);
    ulong s_base = active ? (ulong(row) * ulong(blk_cols)) : ulong(0);
    ulong w_up_base = (active && gated) ? (ulong(row_up) * ulong(half_cols)) : ulong(0);
    ulong s_up_base = (active && gated) ? (ulong(row_up) * ulong(blk_cols)) : ulong(0);

    float acc[8];
    float acc_up[8];
    for (uint ti = 0u; ti < 8u; ++ti) {
        acc[ti] = 0.0f;
        acc_up[ti] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.cols; k0 += 256u) {
        uint tile = min(256u, p.cols - k0);
        uint n_blks = tile >> 4;
        uint total_blks = t_n * n_blks;
        if (tid < total_blks) {
            uint ti = tid / n_blks;
            uint bi = tid - ti * n_blks;
            float xv[16];
            ulong x_off = ulong(t0 + ti) * ulong(p.cols) + k0 + (bi << 4);
            for (uint j = 0u; j < 16u; ++j) {
                xv[j] = bf16_to_f32(x[x_off + j]);
            }
            if (p.use_hadamard != 0u) {
                hadamard16_inplace(xv);
                for (uint j = 0u; j < 16u; ++j) {
                    xv[j] = bf16_to_f32(f32_to_bf16(xv[j]));
                }
            }
            uint s_off = ti * 256u + (bi << 4);
            for (uint j = 0u; j < 16u; ++j) {
                sx[s_off + j] = xv[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            device const uint2* wp_g = reinterpret_cast<device const uint2*>(w_packed + w_base);
            device const uint2* wp_u = reinterpret_cast<device const uint2*>(w_packed + w_up_base);
            uint blk0 = k0 >> 4;
            for (uint b = lane; b < n_blks; b += 32u) {
                uint gb = blk0 + b;
                uint2 wg_blk = wp_g[gb];
                uchar sg_blk = w_scales[s_base + gb];
                uint2 wu_blk = gated ? wp_u[gb] : uint2(0u);
                uchar su_blk = gated ? w_scales[s_up_base + gb] : uchar(0);
                for (uint ti = 0u; ti < t_n; ++ti) {
                    uint s_off = ti * 256u + (b << 4);
                    float4 fx0 = *(reinterpret_cast<threadgroup const float4*>(sx + s_off));
                    float4 fx1 = *(reinterpret_cast<threadgroup const float4*>(sx + s_off + 4u));
                    float4 fx2 = *(reinterpret_cast<threadgroup const float4*>(sx + s_off + 8u));
                    float4 fx3 = *(reinterpret_cast<threadgroup const float4*>(sx + s_off + 12u));
                    acc[ti] += dot_nvfp4_blk_f32x4(wg_blk, sg_blk, fx0, fx1, fx2, fx3);
                    if (gated) {
                        acc_up[ti] += dot_nvfp4_blk_f32x4(wu_blk, su_blk, fx0, fx1, fx2, fx3);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        float sc2_0 = scale2[0];
        float sc2_1 = gated ? scale2[1] : 1.0f;
        for (uint ti = 0u; ti < t_n; ++ti) {
            float sum0 = simd_sum(acc[ti]) * sc2_0;
            float sum1 = gated ? (simd_sum(acc_up[ti]) * sc2_1) : 0.0f;
            if (lane == 0u) {
                uint out_idx = (t0 + ti) * p.rows + row;
                write_linear_epilogue(p.epilogue, out_idx, sum0, sum1, out_bf16, out_f32);
            }
        }
    }
}

// BF16 simdgroup_matrix 8x8 batched GEMM (t_count >= 16): BM=32, BN=32, BK=32 (12 KB TG tile).
// Grid: (ceil(rows / 32), ceil(t_count / 32), 1), Threadgroup: (128, 1, 1).
kernel void gemm_mma_bf16(
    device const ushort* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half tg_x[32][32];
    threadgroup half tg_w[32][32];
    threadgroup float tg_out_g[32][32];
    threadgroup float tg_out_u[32][32];

    uint r0 = tg_id.x * 32u;
    uint t0 = tg_id.y * 32u;
    if (r0 >= p.rows || t0 >= p.t_count) {
        return;
    }

    bool gated = p.epilogue >= 2u;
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

    for (uint k0 = 0u; k0 < p.cols; k0 += 32u) {
        for (uint i = 0u; i < 8u; ++i) {
            uint idx = tid + i * 128u;
            uint a = idx >> 5u;
            uint b = idx & 31u;
            uint gt = t0 + a;
            uint gk = k0 + b;
            half xv = (gt < p.t_count && gk < p.cols)
                ? clamp_f32_to_half(bf16_to_f32(x[ulong(gt) * ulong(p.cols) + ulong(gk)]))
                : half(0.0f);
            tg_x[a][b] = xv;

            uint gr = r0 + a;
            half wv = (gr < p.rows && gk < p.cols)
                ? clamp_f32_to_half(bf16_to_f32(w[ulong(gr) * ulong(p.cols) + ulong(gk)]))
                : half(0.0f);
            tg_w[b][a] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
            simdgroup_load(a0, &tg_x[sg_t][kk], 32);
            simdgroup_load(a1, &tg_x[sg_t + 8u][kk], 32);
            simdgroup_load(b0, &tg_w[kk][sg_r], 32);
            simdgroup_load(b1, &tg_w[kk][sg_r + 8u], 32);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gated) {
            for (uint i = 0u; i < 8u; ++i) {
                uint idx = tid + i * 128u;
                uint ri = idx >> 5u;
                uint ki = idx & 31u;
                uint gr = r0 + ri;
                uint gk = k0 + ki;
                half wuv = (gr < p.rows && gk < p.cols)
                    ? clamp_f32_to_half(bf16_to_f32(w[ulong(gr + p.rows) * ulong(p.cols) + ulong(gk)]))
                    : half(0.0f);
                tg_w[ki][ri] = wuv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
                simdgroup_load(a0, &tg_x[sg_t][kk], 32);
                simdgroup_load(a1, &tg_x[sg_t + 8u][kk], 32);
                simdgroup_load(b0, &tg_w[kk][sg_r], 32);
                simdgroup_load(b1, &tg_w[kk][sg_r + 8u], 32);
                simdgroup_multiply_accumulate(u00, a0, b0, u00);
                simdgroup_multiply_accumulate(u01, a0, b1, u01);
                simdgroup_multiply_accumulate(u10, a1, b0, u10);
                simdgroup_multiply_accumulate(u11, a1, b1, u11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(c00, &tg_out_g[sg_t][sg_r], 32);
    simdgroup_store(c01, &tg_out_g[sg_t][sg_r + 8u], 32);
    simdgroup_store(c10, &tg_out_g[sg_t + 8u][sg_r], 32);
    simdgroup_store(c11, &tg_out_g[sg_t + 8u][sg_r + 8u], 32);
    if (gated) {
        simdgroup_store(u00, &tg_out_u[sg_t][sg_r], 32);
        simdgroup_store(u01, &tg_out_u[sg_t][sg_r + 8u], 32);
        simdgroup_store(u10, &tg_out_u[sg_t + 8u][sg_r], 32);
        simdgroup_store(u11, &tg_out_u[sg_t + 8u][sg_r + 8u], 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < 8u; ++i) {
        uint idx = tid + i * 128u;
        uint ti = idx >> 5u;
        uint ri = idx & 31u;
        uint gt = t0 + ti;
        uint gr = r0 + ri;
        if (gt < p.t_count && gr < p.rows) {
            uint out_idx = gt * p.rows + gr;
            float g_val = tg_out_g[ti][ri];
            float u_val = gated ? tg_out_u[ti][ri] : 0.0f;
            write_linear_epilogue(p.epilogue, out_idx, g_val, u_val, out_bf16, out_f32);
        }
    }
}

// FP8 E4M3FN simdgroup_matrix 8x8 batched GEMM (t_count >= 16): BM=32, BN=32, BK=32 (12 KB TG tile).
// Grid: (ceil(rows / 32), ceil(t_count / 32), 1), Threadgroup: (128, 1, 1).
kernel void gemm_mma_fp8(
    device const ushort* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    constant MslLinearParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half tg_x[32][32];
    threadgroup half tg_w[32][32];
    threadgroup float tg_out_g[32][32];
    threadgroup float tg_out_u[32][32];

    uint r0 = tg_id.x * 32u;
    uint t0 = tg_id.y * 32u;
    if (r0 >= p.rows || t0 >= p.t_count) {
        return;
    }

    bool gated = p.epilogue >= 2u;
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

    for (uint k0 = 0u; k0 < p.cols; k0 += 32u) {
        for (uint i = 0u; i < 8u; ++i) {
            uint idx = tid + i * 128u;
            uint a = idx >> 5u;
            uint b = idx & 31u;
            uint gt = t0 + a;
            uint gk = k0 + b;
            half xv = (gt < p.t_count && gk < p.cols)
                ? clamp_f32_to_half(bf16_to_f32(x[ulong(gt) * ulong(p.cols) + ulong(gk)]))
                : half(0.0f);
            tg_x[a][b] = xv;

            uint gr = r0 + a;
            half wv = (gr < p.rows && gk < p.cols)
                ? half(e4m3_to_f32(w[ulong(gr) * ulong(p.cols) + ulong(gk)]))
                : half(0.0f);
            tg_w[b][a] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
            simdgroup_load(a0, &tg_x[sg_t][kk], 32);
            simdgroup_load(a1, &tg_x[sg_t + 8u][kk], 32);
            simdgroup_load(b0, &tg_w[kk][sg_r], 32);
            simdgroup_load(b1, &tg_w[kk][sg_r + 8u], 32);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gated) {
            for (uint i = 0u; i < 8u; ++i) {
                uint idx = tid + i * 128u;
                uint ri = idx >> 5u;
                uint ki = idx & 31u;
                uint gr = r0 + ri;
                uint gk = k0 + ki;
                half wuv = (gr < p.rows && gk < p.cols)
                    ? half(e4m3_to_f32(w[ulong(gr + p.rows) * ulong(p.cols) + ulong(gk)]))
                    : half(0.0f);
                tg_w[ki][ri] = wuv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
                simdgroup_load(a0, &tg_x[sg_t][kk], 32);
                simdgroup_load(a1, &tg_x[sg_t + 8u][kk], 32);
                simdgroup_load(b0, &tg_w[kk][sg_r], 32);
                simdgroup_load(b1, &tg_w[kk][sg_r + 8u], 32);
                simdgroup_multiply_accumulate(u00, a0, b0, u00);
                simdgroup_multiply_accumulate(u01, a0, b1, u01);
                simdgroup_multiply_accumulate(u10, a1, b0, u10);
                simdgroup_multiply_accumulate(u11, a1, b1, u11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(c00, &tg_out_g[sg_t][sg_r], 32);
    simdgroup_store(c01, &tg_out_g[sg_t][sg_r + 8u], 32);
    simdgroup_store(c10, &tg_out_g[sg_t + 8u][sg_r], 32);
    simdgroup_store(c11, &tg_out_g[sg_t + 8u][sg_r + 8u], 32);
    if (gated) {
        simdgroup_store(u00, &tg_out_u[sg_t][sg_r], 32);
        simdgroup_store(u01, &tg_out_u[sg_t][sg_r + 8u], 32);
        simdgroup_store(u10, &tg_out_u[sg_t + 8u][sg_r], 32);
        simdgroup_store(u11, &tg_out_u[sg_t + 8u][sg_r + 8u], 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < 8u; ++i) {
        uint idx = tid + i * 128u;
        uint ti = idx >> 5u;
        uint ri = idx & 31u;
        uint gt = t0 + ti;
        uint gr = r0 + ri;
        if (gt < p.t_count && gr < p.rows) {
            uint out_idx = gt * p.rows + gr;
            float g_val = tg_out_g[ti][ri] * scales[gr];
            float u_val = gated ? (tg_out_u[ti][ri] * scales[gr + p.rows]) : 0.0f;
            write_linear_epilogue(p.epilogue, out_idx, g_val, u_val, out_bf16, out_f32);
        }
    }
}

// NVFP4 simdgroup_matrix 8x8 batched GEMM (t_count >= 16): BM=32, BN=32, BK=32 (12 KB TG tile).
// Grid: (ceil(rows / 32), ceil(t_count / 32), 1), Threadgroup: (128, 1, 1).
kernel void gemm_mma_nvfp4(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const uchar* w_scales [[buffer(2)]],
    device const float* scale2 [[buffer(3)]],
    device ushort* out_bf16 [[buffer(4)]],
    device float* out_f32 [[buffer(5)]],
    constant MslLinearParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half tg_x[32][32];
    threadgroup half tg_w[32][32];
    threadgroup float tg_out_g[32][32];
    threadgroup float tg_out_u[32][32];

    uint r0 = tg_id.x * 32u;
    uint t0 = tg_id.y * 32u;
    if (r0 >= p.rows || t0 >= p.t_count) {
        return;
    }

    bool gated = p.epilogue >= 2u;
    uint half_cols = p.cols >> 1;
    uint blk_cols = p.cols >> 4;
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

    for (uint k0 = 0u; k0 < p.cols; k0 += 32u) {
        uint blk0 = k0 >> 4u;
        if (tid < 64u) {
            uint ti = tid >> 1u;
            uint bi = tid & 1u;
            uint gt = t0 + ti;
            uint gb = blk0 + bi;
            uint k_off = bi << 4u;
            if (gt < p.t_count && gb < blk_cols) {
                float xv[16];
                ulong x_off = ulong(gt) * ulong(p.cols) + ulong(gb << 4u);
                for (uint j = 0u; j < 16u; ++j) {
                    xv[j] = bf16_to_f32(x[x_off + j]);
                }
                if (p.use_hadamard != 0u) {
                    hadamard16_inplace(xv);
                }
                for (uint j = 0u; j < 16u; ++j) {
                    tg_x[ti][k_off + j] = clamp_f32_to_half(xv[j]);
                }
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    tg_x[ti][k_off + j] = half(0.0f);
                }
            }
        } else {
            uint wid = tid - 64u;
            uint ri = wid >> 1u;
            uint bi = wid & 1u;
            uint gr = r0 + ri;
            uint gb = blk0 + bi;
            uint k_off = bi << 4u;
            if (gr < p.rows && gb < blk_cols) {
                float bs = ue4m3_to_f32(w_scales[ulong(gr) * ulong(blk_cols) + ulong(gb)]);
                ulong pb = ulong(gr) * ulong(half_cols) + ulong(gb) * ulong(8);
                for (uint i = 0u; i < 8u; ++i) {
                    uchar byte = w_packed[pb + i];
                    tg_w[k_off + i * 2u][ri] = clamp_f32_to_half(E2M1_LUT[byte & 0xFu] * bs);
                    tg_w[k_off + i * 2u + 1u][ri] = clamp_f32_to_half(E2M1_LUT[byte >> 4] * bs);
                }
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    tg_w[k_off + j][ri] = half(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
            simdgroup_load(a0, &tg_x[sg_t][kk], 32);
            simdgroup_load(a1, &tg_x[sg_t + 8u][kk], 32);
            simdgroup_load(b0, &tg_w[kk][sg_r], 32);
            simdgroup_load(b1, &tg_w[kk][sg_r + 8u], 32);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gated) {
            if (tid < 64u) {
                uint ri = tid >> 1u;
                uint bi = tid & 1u;
                uint gr = r0 + ri;
                uint gb = blk0 + bi;
                uint k_off = bi << 4u;
                if (gr < p.rows && gb < blk_cols) {
                    uint gr_up = gr + p.rows;
                    float bs = ue4m3_to_f32(w_scales[ulong(gr_up) * ulong(blk_cols) + ulong(gb)]);
                    ulong pb = ulong(gr_up) * ulong(half_cols) + ulong(gb) * ulong(8);
                    for (uint i = 0u; i < 8u; ++i) {
                        uchar byte = w_packed[pb + i];
                        tg_w[k_off + i * 2u][ri] = clamp_f32_to_half(E2M1_LUT[byte & 0xFu] * bs);
                        tg_w[k_off + i * 2u + 1u][ri] = clamp_f32_to_half(E2M1_LUT[byte >> 4] * bs);
                    }
                } else {
                    for (uint j = 0u; j < 16u; ++j) {
                        tg_w[k_off + j][ri] = half(0.0f);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
                simdgroup_load(a0, &tg_x[sg_t][kk], 32);
                simdgroup_load(a1, &tg_x[sg_t + 8u][kk], 32);
                simdgroup_load(b0, &tg_w[kk][sg_r], 32);
                simdgroup_load(b1, &tg_w[kk][sg_r + 8u], 32);
                simdgroup_multiply_accumulate(u00, a0, b0, u00);
                simdgroup_multiply_accumulate(u01, a0, b1, u01);
                simdgroup_multiply_accumulate(u10, a1, b0, u10);
                simdgroup_multiply_accumulate(u11, a1, b1, u11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(c00, &tg_out_g[sg_t][sg_r], 32);
    simdgroup_store(c01, &tg_out_g[sg_t][sg_r + 8u], 32);
    simdgroup_store(c10, &tg_out_g[sg_t + 8u][sg_r], 32);
    simdgroup_store(c11, &tg_out_g[sg_t + 8u][sg_r + 8u], 32);
    if (gated) {
        simdgroup_store(u00, &tg_out_u[sg_t][sg_r], 32);
        simdgroup_store(u01, &tg_out_u[sg_t][sg_r + 8u], 32);
        simdgroup_store(u10, &tg_out_u[sg_t + 8u][sg_r], 32);
        simdgroup_store(u11, &tg_out_u[sg_t + 8u][sg_r + 8u], 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc2_0 = scale2[0];
    float sc2_1 = gated ? scale2[1] : 1.0f;
    for (uint i = 0u; i < 8u; ++i) {
        uint idx = tid + i * 128u;
        uint ti = idx >> 5u;
        uint ri = idx & 31u;
        uint gt = t0 + ti;
        uint gr = r0 + ri;
        if (gt < p.t_count && gr < p.rows) {
            uint out_idx = gt * p.rows + gr;
            float g_val = tg_out_g[ti][ri] * sc2_0;
            float u_val = gated ? (tg_out_u[ti][ri] * sc2_1) : 0.0f;
            write_linear_epilogue(p.epilogue, out_idx, g_val, u_val, out_bf16, out_f32);
        }
    }
}

inline void load_bf16_w_tile16(
    device const ushort* w,
    ulong w_off,
    uint k_base,
    uint cols,
    uint w_k_half,
    uint w_ri,
    threadgroup half (&tg_w)[32][64]
) {
    if (k_base + 16u <= cols) {
        device const packed_ushort4* wp4 = reinterpret_cast<device const packed_ushort4*>(w + w_off);
        for (uint g = 0u; g < 4u; ++g) {
            float4 fv = bf16x4_to_f32x4(ushort4(wp4[g]));
            uint kb = w_k_half + (g << 2u);
            tg_w[kb][w_ri] = clamp_f32_to_half(fv.x);
            tg_w[kb + 1u][w_ri] = clamp_f32_to_half(fv.y);
            tg_w[kb + 2u][w_ri] = clamp_f32_to_half(fv.z);
            tg_w[kb + 3u][w_ri] = clamp_f32_to_half(fv.w);
        }
    } else {
        for (uint j = 0u; j < 16u; ++j) {
            uint gk = k_base + j;
            tg_w[w_k_half + j][w_ri] = (gk < cols)
                ? clamp_f32_to_half(bf16_to_f32(w[w_off + ulong(j)]))
                : half(0.0f);
        }
    }
}

inline void load_fp8_w_tile16(
    device const uchar* w,
    ulong w_off,
    uint k_base,
    uint cols,
    uint w_k_half,
    uint w_ri,
    threadgroup half (&tg_w)[32][64]
) {
    if (k_base + 16u <= cols && (w_off & 15u) == 0u) {
        uint4 wv = *(reinterpret_cast<device const uint4*>(w + w_off));
        uint words[4] = { wv.x, wv.y, wv.z, wv.w };
        for (uint g = 0u; g < 4u; ++g) {
            uint wd = words[g];
            uint kb = w_k_half + (g << 2u);
            tg_w[kb][w_ri] = half(e4m3_to_f32(uchar(wd & 0xFFu)));
            tg_w[kb + 1u][w_ri] = half(e4m3_to_f32(uchar((wd >> 8u) & 0xFFu)));
            tg_w[kb + 2u][w_ri] = half(e4m3_to_f32(uchar((wd >> 16u) & 0xFFu)));
            tg_w[kb + 3u][w_ri] = half(e4m3_to_f32(uchar(wd >> 24u)));
        }
    } else if (k_base + 16u <= cols) {
        device const packed_uchar4* wp4 = reinterpret_cast<device const packed_uchar4*>(w + w_off);
        for (uint g = 0u; g < 4u; ++g) {
            uchar4 v = uchar4(wp4[g]);
            uint kb = w_k_half + (g << 2u);
            tg_w[kb][w_ri] = half(e4m3_to_f32(v.x));
            tg_w[kb + 1u][w_ri] = half(e4m3_to_f32(v.y));
            tg_w[kb + 2u][w_ri] = half(e4m3_to_f32(v.z));
            tg_w[kb + 3u][w_ri] = half(e4m3_to_f32(v.w));
        }
    } else {
        for (uint j = 0u; j < 16u; ++j) {
            uint gk = k_base + j;
            tg_w[w_k_half + j][w_ri] = (gk < cols)
                ? half(e4m3_to_f32(w[w_off + ulong(j)]))
                : half(0.0f);
        }
    }
}

// Lane-direct few-row simdgroup_matrix MMA for BF16 (T=2..15) with dynamic Split-K (p._pad0).
// BN=64, BK=32, BM=16 (or BM=8 fast-path when t_count <= 8); 13 KB TG memory.
// Grid: (ceil(rows / 64), 1, max(p._pad0, 1)), Threadgroup: (128, 1, 1).
kernel void gemm_mma_few_bf16(
    device const ushort* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half tg_x[16][32];
    threadgroup half tg_w[32][64];
    threadgroup float tg_out_g[16][64];
    threadgroup float tg_out_u[16][64];

    uint r0 = tg_id.x * 64u;
    uint t_n = min(p.t_count, 16u);
    if (r0 >= p.rows || t_n == 0u) {
        return;
    }

    uint k_splits = max(p._pad0, 1u);
    uint k_tiles = (p.cols + 31u) >> 5u;
    uint tiles_per_split = (k_tiles + k_splits - 1u) / k_splits;
    uint k0_start = min(tg_id.z * tiles_per_split, k_tiles) << 5u;
    uint k0_end = min((tg_id.z + 1u) * tiles_per_split, k_tiles) << 5u;

    bool has_hi_t = t_n > 8u;
    bool gated = (k_splits == 1u) && (p.epilogue >= 2u);
    uint sg_r = simd_id * 16u;

    simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint w_ri = tid >> 1u;
    uint w_k_half = (tid & 1u) << 4u;
    uint gr_w = r0 + w_ri;
    bool valid_w_row = gr_w < p.rows;

    for (uint k0 = k0_start; k0 < k0_end; k0 += 32u) {
        uint x_total = t_n * 32u;
        for (uint idx = tid; idx < x_total; idx += 128u) {
            uint ti = idx >> 5u;
            uint ki = idx & 31u;
            uint gk = k0 + ki;
            tg_x[ti][ki] = (gk < p.cols)
                ? clamp_f32_to_half(bf16_to_f32(x[ulong(ti) * ulong(p.cols) + ulong(gk)]))
                : half(0.0f);
        }
        if (valid_w_row) {
            ulong w_off = ulong(gr_w) * ulong(p.cols) + ulong(k0 + w_k_half);
            load_bf16_w_tile16(w, w_off, k0 + w_k_half, p.cols, w_k_half, w_ri, tg_w);
        } else {
            for (uint j = 0u; j < 16u; ++j) {
                tg_w[w_k_half + j][w_ri] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> a0, b0, b1;
            simdgroup_load(a0, &tg_x[0][kk], 32);
            simdgroup_load(b0, &tg_w[kk][sg_r], 64);
            simdgroup_load(b1, &tg_w[kk][sg_r + 8u], 64);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            if (has_hi_t) {
                simdgroup_matrix<half, 8, 8> a1;
                simdgroup_load(a1, &tg_x[8][kk], 32);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gated) {
            if (valid_w_row) {
                ulong wu_off = ulong(gr_w + p.rows) * ulong(p.cols) + ulong(k0 + w_k_half);
                load_bf16_w_tile16(w, wu_off, k0 + w_k_half, p.cols, w_k_half, w_ri, tg_w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> a0, b0, b1;
                simdgroup_load(a0, &tg_x[0][kk], 32);
                simdgroup_load(b0, &tg_w[kk][sg_r], 64);
                simdgroup_load(b1, &tg_w[kk][sg_r + 8u], 64);
                simdgroup_multiply_accumulate(u00, a0, b0, u00);
                simdgroup_multiply_accumulate(u01, a0, b1, u01);
                if (has_hi_t) {
                    simdgroup_matrix<half, 8, 8> a1;
                    simdgroup_load(a1, &tg_x[8][kk], 32);
                    simdgroup_multiply_accumulate(u10, a1, b0, u10);
                    simdgroup_multiply_accumulate(u11, a1, b1, u11);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(c00, &tg_out_g[0][sg_r], 64);
    simdgroup_store(c01, &tg_out_g[0][sg_r + 8u], 64);
    if (has_hi_t) {
        simdgroup_store(c10, &tg_out_g[8][sg_r], 64);
        simdgroup_store(c11, &tg_out_g[8][sg_r + 8u], 64);
    }
    if (gated) {
        simdgroup_store(u00, &tg_out_u[0][sg_r], 64);
        simdgroup_store(u01, &tg_out_u[0][sg_r + 8u], 64);
        if (has_hi_t) {
            simdgroup_store(u10, &tg_out_u[8][sg_r], 64);
            simdgroup_store(u11, &tg_out_u[8][sg_r + 8u], 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_elems = t_n * 64u;
    for (uint idx = tid; idx < out_elems; idx += 128u) {
        uint ti = idx >> 6u;
        uint ri = idx & 63u;
        uint gr = r0 + ri;
        if (gr < p.rows) {
            float g_val = tg_out_g[ti][ri];
            if (k_splits > 1u) {
                ulong p_idx = (ulong(tg_id.z) * ulong(p.t_count) + ulong(ti)) * ulong(p.rows) + ulong(gr);
                out_f32[p_idx] = g_val;
            } else {
                uint out_idx = ti * p.rows + gr;
                float u_val = gated ? tg_out_u[ti][ri] : 0.0f;
                write_linear_epilogue(p.epilogue, out_idx, g_val, u_val, out_bf16, out_f32);
            }
        }
    }
}

// Lane-direct few-row simdgroup_matrix MMA for FP8 (T=2..15) with dynamic Split-K (p._pad0).
// Grid: (ceil(rows / 64), 1, max(p._pad0, 1)), Threadgroup: (128, 1, 1).
kernel void gemm_mma_few_fp8(
    device const ushort* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    constant MslLinearParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half tg_x[16][32];
    threadgroup half tg_w[32][64];
    threadgroup float tg_out_g[16][64];
    threadgroup float tg_out_u[16][64];

    uint r0 = tg_id.x * 64u;
    uint t_n = min(p.t_count, 16u);
    if (r0 >= p.rows || t_n == 0u) {
        return;
    }

    uint k_splits = max(p._pad0, 1u);
    uint k_tiles = (p.cols + 31u) >> 5u;
    uint tiles_per_split = (k_tiles + k_splits - 1u) / k_splits;
    uint k0_start = min(tg_id.z * tiles_per_split, k_tiles) << 5u;
    uint k0_end = min((tg_id.z + 1u) * tiles_per_split, k_tiles) << 5u;

    bool has_hi_t = t_n > 8u;
    bool gated = (k_splits == 1u) && (p.epilogue >= 2u);
    uint sg_r = simd_id * 16u;

    simdgroup_matrix<float, 8, 8> c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint w_ri = tid >> 1u;
    uint w_k_half = (tid & 1u) << 4u;
    uint gr_w = r0 + w_ri;
    bool valid_w_row = gr_w < p.rows;

    for (uint k0 = k0_start; k0 < k0_end; k0 += 32u) {
        uint x_total = t_n * 32u;
        for (uint idx = tid; idx < x_total; idx += 128u) {
            uint ti = idx >> 5u;
            uint ki = idx & 31u;
            uint gk = k0 + ki;
            tg_x[ti][ki] = (gk < p.cols)
                ? clamp_f32_to_half(bf16_to_f32(x[ulong(ti) * ulong(p.cols) + ulong(gk)]))
                : half(0.0f);
        }
        if (valid_w_row) {
            ulong w_off = ulong(gr_w) * ulong(p.cols) + ulong(k0 + w_k_half);
            load_fp8_w_tile16(w, w_off, k0 + w_k_half, p.cols, w_k_half, w_ri, tg_w);
        } else {
            for (uint j = 0u; j < 16u; ++j) {
                tg_w[w_k_half + j][w_ri] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> a0, b0, b1;
            simdgroup_load(a0, &tg_x[0][kk], 32);
            simdgroup_load(b0, &tg_w[kk][sg_r], 64);
            simdgroup_load(b1, &tg_w[kk][sg_r + 8u], 64);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            if (has_hi_t) {
                simdgroup_matrix<half, 8, 8> a1;
                simdgroup_load(a1, &tg_x[8][kk], 32);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gated) {
            if (valid_w_row) {
                ulong wu_off = ulong(gr_w + p.rows) * ulong(p.cols) + ulong(k0 + w_k_half);
                load_fp8_w_tile16(w, wu_off, k0 + w_k_half, p.cols, w_k_half, w_ri, tg_w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> a0, b0, b1;
                simdgroup_load(a0, &tg_x[0][kk], 32);
                simdgroup_load(b0, &tg_w[kk][sg_r], 64);
                simdgroup_load(b1, &tg_w[kk][sg_r + 8u], 64);
                simdgroup_multiply_accumulate(u00, a0, b0, u00);
                simdgroup_multiply_accumulate(u01, a0, b1, u01);
                if (has_hi_t) {
                    simdgroup_matrix<half, 8, 8> a1;
                    simdgroup_load(a1, &tg_x[8][kk], 32);
                    simdgroup_multiply_accumulate(u10, a1, b0, u10);
                    simdgroup_multiply_accumulate(u11, a1, b1, u11);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(c00, &tg_out_g[0][sg_r], 64);
    simdgroup_store(c01, &tg_out_g[0][sg_r + 8u], 64);
    if (has_hi_t) {
        simdgroup_store(c10, &tg_out_g[8][sg_r], 64);
        simdgroup_store(c11, &tg_out_g[8][sg_r + 8u], 64);
    }
    if (gated) {
        simdgroup_store(u00, &tg_out_u[0][sg_r], 64);
        simdgroup_store(u01, &tg_out_u[0][sg_r + 8u], 64);
        if (has_hi_t) {
            simdgroup_store(u10, &tg_out_u[8][sg_r], 64);
            simdgroup_store(u11, &tg_out_u[8][sg_r + 8u], 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_elems = t_n * 64u;
    for (uint idx = tid; idx < out_elems; idx += 128u) {
        uint ti = idx >> 6u;
        uint ri = idx & 63u;
        uint gr = r0 + ri;
        if (gr < p.rows) {
            float g_val = tg_out_g[ti][ri] * scales[gr];
            if (k_splits > 1u) {
                ulong p_idx = (ulong(tg_id.z) * ulong(p.t_count) + ulong(ti)) * ulong(p.rows) + ulong(gr);
                out_f32[p_idx] = g_val;
            } else {
                uint out_idx = ti * p.rows + gr;
                float u_val = gated ? (tg_out_u[ti][ri] * scales[gr + p.rows]) : 0.0f;
                write_linear_epilogue(p.epilogue, out_idx, g_val, u_val, out_bf16, out_f32);
            }
        }
    }
}

// Dynamic Split-K partial F32 reduction across k_splits slices into BF16 or F32.
// Grid: (ceil(rows / 256), t_count, 1), Threadgroup: (256, 1, 1).
kernel void splitk_reduce_bf16(
    device const float* part_f32 [[buffer(0)]],
    device ushort* out_bf16 [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant MslSplitKReduceParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = gid.x;
    uint t_idx = gid.y;
    if (row >= p.rows || t_idx >= p.t_count) {
        return;
    }
    float acc = 0.0f;
    ulong stride = ulong(p.t_count) * ulong(p.rows);
    ulong base = ulong(t_idx) * ulong(p.rows) + ulong(row);
    for (uint ks = 0u; ks < p.k_splits; ++ks) {
        acc += part_f32[ulong(ks) * stride + base];
    }
    if (p.epilogue == 1u) {
        out_f32[base] = acc;
    } else {
        out_bf16[base] = f32_to_bf16(acc);
    }
}

// Multi-row coalesced NVFP4 GEMV (t_count == 1): 4 rows/simdgroup linear (16 rows/TG),
// 2 pairs/simdgroup gated (8 pairs/TG); supports optional inline WHT-16 (p.use_hadamard != 0).
// 2-block packed_uint4 (16B) unrolled reads maximize x reuse and L1 cache utilization.
// Grid: linear=(ceil(rows / 16), 1, 1), gated=(ceil(rows / 8), 1, 1), TG=(128, 1, 1).
kernel void gemv_nvfp4_vec(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const uchar* w_scales [[buffer(2)]],
    device const float* scale2 [[buffer(3)]],
    device ushort* out_bf16 [[buffer(4)]],
    device float* out_f32 [[buffer(5)]],
    constant MslLinearParams& p [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    bool gated = p.epilogue >= 2u;
    bool use_had = p.use_hadamard != 0u;
    uint half_cols = p.cols >> 1;
    uint blk_cols = p.cols >> 4;
    uint even_blk_cols = blk_cols & ~1u;
    device const ushort4* x4 = reinterpret_cast<device const ushort4*>(x);
    float sc0 = scale2[0];

    if (!gated) {
        uint r0 = (tg_x * 4u + simd_id) * 4u;
        if (r0 >= p.rows) {
            return;
        }
        bool has1 = (r0 + 1u) < p.rows;
        bool has2 = (r0 + 2u) < p.rows;
        bool has3 = (r0 + 3u) < p.rows;
        uint r1 = has1 ? (r0 + 1u) : r0;
        uint r2 = has2 ? (r0 + 2u) : r0;
        uint r3 = has3 ? (r0 + 3u) : r0;
        device const uint2* wp0 = reinterpret_cast<device const uint2*>(w_packed + ulong(r0) * ulong(half_cols));
        device const uint2* wp1 = reinterpret_cast<device const uint2*>(w_packed + ulong(r1) * ulong(half_cols));
        device const uint2* wp2 = reinterpret_cast<device const uint2*>(w_packed + ulong(r2) * ulong(half_cols));
        device const uint2* wp3 = reinterpret_cast<device const uint2*>(w_packed + ulong(r3) * ulong(half_cols));
        device const uchar* s0 = w_scales + ulong(r0) * ulong(blk_cols);
        device const uchar* s1 = w_scales + ulong(r1) * ulong(blk_cols);
        device const uchar* s2 = w_scales + ulong(r2) * ulong(blk_cols);
        device const uchar* s3 = w_scales + ulong(r3) * ulong(blk_cols);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint gb2 = lane << 1u; gb2 < even_blk_cols; gb2 += 64u) {
            packed_uint4 wq0 = *(reinterpret_cast<device const packed_uint4*>(wp0 + gb2));
            packed_uint4 wq1 = *(reinterpret_cast<device const packed_uint4*>(wp1 + gb2));
            packed_uint4 wq2 = *(reinterpret_cast<device const packed_uint4*>(wp2 + gb2));
            packed_uint4 wq3 = *(reinterpret_cast<device const packed_uint4*>(wp3 + gb2));
            packed_uchar2 sc_0 = *(reinterpret_cast<device const packed_uchar2*>(s0 + gb2));
            packed_uchar2 sc_1 = *(reinterpret_cast<device const packed_uchar2*>(s1 + gb2));
            packed_uchar2 sc_2 = *(reinterpret_cast<device const packed_uchar2*>(s2 + gb2));
            packed_uchar2 sc_3 = *(reinterpret_cast<device const packed_uchar2*>(s3 + gb2));
            float2 x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h;
            unpack_x_blk16_nvfp4_opt(x4 + (gb2 << 2u), use_had, x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            a0 += dot_nvfp4_w04_blk(uint2(wq0[0], wq0[1]), sc_0[0], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            a1 += dot_nvfp4_w04_blk(uint2(wq1[0], wq1[1]), sc_1[0], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            a2 += dot_nvfp4_w04_blk(uint2(wq2[0], wq2[1]), sc_2[0], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            a3 += dot_nvfp4_w04_blk(uint2(wq3[0], wq3[1]), sc_3[0], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            unpack_x_blk16_nvfp4_opt(x4 + ((gb2 + 1u) << 2u), use_had, x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            a0 += dot_nvfp4_w04_blk(uint2(wq0[2], wq0[3]), sc_0[1], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            a1 += dot_nvfp4_w04_blk(uint2(wq1[2], wq1[3]), sc_1[1], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            a2 += dot_nvfp4_w04_blk(uint2(wq2[2], wq2[3]), sc_2[1], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            a3 += dot_nvfp4_w04_blk(uint2(wq3[2], wq3[3]), sc_3[1], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
        }
        if (even_blk_cols < blk_cols && lane == 0u) {
            uint gb = even_blk_cols;
            float2 x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h;
            unpack_x_blk16_nvfp4_opt(x4 + (gb << 2u), use_had, x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            a0 += dot_nvfp4_w04_blk(wp0[gb], s0[gb], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            a1 += dot_nvfp4_w04_blk(wp1[gb], s1[gb], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            a2 += dot_nvfp4_w04_blk(wp2[gb], s2[gb], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            a3 += dot_nvfp4_w04_blk(wp3[gb], s3[gb], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
        }
        float sum0 = simd_sum(a0) * sc0;
        float sum1 = simd_sum(a1) * sc0;
        float sum2 = simd_sum(a2) * sc0;
        float sum3 = simd_sum(a3) * sc0;
        if (lane == 0u) {
            write_linear_epilogue(p.epilogue, r0, sum0, 0.0f, out_bf16, out_f32);
            if (has1) { write_linear_epilogue(p.epilogue, r1, sum1, 0.0f, out_bf16, out_f32); }
            if (has2) { write_linear_epilogue(p.epilogue, r2, sum2, 0.0f, out_bf16, out_f32); }
            if (has3) { write_linear_epilogue(p.epilogue, r3, sum3, 0.0f, out_bf16, out_f32); }
        }
    } else {
        uint row0 = (tg_x * 4u + simd_id) * 2u;
        if (row0 >= p.rows) {
            return;
        }
        bool has1 = (row0 + 1u) < p.rows;
        uint row1 = has1 ? (row0 + 1u) : row0;
        uint row0_up = row0 + p.rows;
        uint row1_up = row1 + p.rows;
        device const uint2* wg0 = reinterpret_cast<device const uint2*>(w_packed + ulong(row0) * ulong(half_cols));
        device const uint2* wg1 = reinterpret_cast<device const uint2*>(w_packed + ulong(row1) * ulong(half_cols));
        device const uint2* wu0 = reinterpret_cast<device const uint2*>(w_packed + ulong(row0_up) * ulong(half_cols));
        device const uint2* wu1 = reinterpret_cast<device const uint2*>(w_packed + ulong(row1_up) * ulong(half_cols));
        device const uchar* sg0 = w_scales + ulong(row0) * ulong(blk_cols);
        device const uchar* sg1 = w_scales + ulong(row1) * ulong(blk_cols);
        device const uchar* su0 = w_scales + ulong(row0_up) * ulong(blk_cols);
        device const uchar* su1 = w_scales + ulong(row1_up) * ulong(blk_cols);

        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (uint gb2 = lane << 1u; gb2 < even_blk_cols; gb2 += 64u) {
            packed_uint4 wqg0 = *(reinterpret_cast<device const packed_uint4*>(wg0 + gb2));
            packed_uint4 wqg1 = *(reinterpret_cast<device const packed_uint4*>(wg1 + gb2));
            packed_uint4 wqu0 = *(reinterpret_cast<device const packed_uint4*>(wu0 + gb2));
            packed_uint4 wqu1 = *(reinterpret_cast<device const packed_uint4*>(wu1 + gb2));
            packed_uchar2 sc_g0 = *(reinterpret_cast<device const packed_uchar2*>(sg0 + gb2));
            packed_uchar2 sc_g1 = *(reinterpret_cast<device const packed_uchar2*>(sg1 + gb2));
            packed_uchar2 sc_u0 = *(reinterpret_cast<device const packed_uchar2*>(su0 + gb2));
            packed_uchar2 sc_u1 = *(reinterpret_cast<device const packed_uchar2*>(su1 + gb2));
            float2 x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h;
            unpack_x_blk16_nvfp4_opt(x4 + (gb2 << 2u), use_had, x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            ag0 += dot_nvfp4_w04_blk(uint2(wqg0[0], wqg0[1]), sc_g0[0], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            ag1 += dot_nvfp4_w04_blk(uint2(wqg1[0], wqg1[1]), sc_g1[0], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            au0 += dot_nvfp4_w04_blk(uint2(wqu0[0], wqu0[1]), sc_u0[0], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            au1 += dot_nvfp4_w04_blk(uint2(wqu1[0], wqu1[1]), sc_u1[0], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            unpack_x_blk16_nvfp4_opt(x4 + ((gb2 + 1u) << 2u), use_had, x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            ag0 += dot_nvfp4_w04_blk(uint2(wqg0[2], wqg0[3]), sc_g0[1], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            ag1 += dot_nvfp4_w04_blk(uint2(wqg1[2], wqg1[3]), sc_g1[1], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            au0 += dot_nvfp4_w04_blk(uint2(wqu0[2], wqu0[3]), sc_u0[1], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            au1 += dot_nvfp4_w04_blk(uint2(wqu1[2], wqu1[3]), sc_u1[1], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
        }
        if (even_blk_cols < blk_cols && lane == 0u) {
            uint gb = even_blk_cols;
            float2 x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h;
            unpack_x_blk16_nvfp4_opt(x4 + (gb << 2u), use_had, x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            ag0 += dot_nvfp4_w04_blk(wg0[gb], sg0[gb], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            ag1 += dot_nvfp4_w04_blk(wg1[gb], sg1[gb], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            au0 += dot_nvfp4_w04_blk(wu0[gb], su0[gb], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
            au1 += dot_nvfp4_w04_blk(wu1[gb], su1[gb], x04_l, x15_l, x26_l, x37_l, x04_h, x15_h, x26_h, x37_h);
        }
        float sc1 = scale2[1];
        float sum_g0 = simd_sum(ag0) * sc0;
        float sum_u0 = simd_sum(au0) * sc1;
        float sum_g1 = simd_sum(ag1) * sc0;
        float sum_u1 = simd_sum(au1) * sc1;
        if (lane == 0u) {
            write_linear_epilogue(p.epilogue, row0, sum_g0, sum_u0, out_bf16, out_f32);
            if (has1) {
                write_linear_epilogue(p.epilogue, row1, sum_g1, sum_u1, out_bf16, out_f32);
            }
        }
    }
}

inline void load_nvfp4_w_tile64(
    device const uchar* w_packed,
    device const uchar* w_scales,
    uint tid,
    uint gr,
    bool valid_row,
    uint gb,
    uint blk_cols,
    uint half_cols,
    bool valid_blk,
    threadgroup half (&tg_w)[64][32]
) {
    uint ri = tid >> 2u;
    uint k_off = (tid & 3u) << 4u;
    if (valid_row && valid_blk) {
        float bs = ue4m3_to_f32(w_scales[ulong(gr) * ulong(blk_cols) + ulong(gb)]);
        ulong pb = ulong(gr) * ulong(half_cols) + (ulong(gb) << 3u);
        uint2 wq = *(reinterpret_cast<device const uint2*>(w_packed + pb));
        uint words[2] = { wq.x, wq.y };
        for (uint w_idx = 0u; w_idx < 2u; ++w_idx) {
            uint word = words[w_idx];
            uint base = k_off + (w_idx << 3u);
            for (uint b = 0u; b < 4u; ++b) {
                uint byte = (word >> (b << 3u)) & 0xFFu;
                tg_w[base + b * 2u][ri] = clamp_f32_to_half(E2M1_LUT[byte & 0xFu] * bs);
                tg_w[base + b * 2u + 1u][ri] = clamp_f32_to_half(E2M1_LUT[byte >> 4u] * bs);
            }
        }
    } else {
        for (uint j = 0u; j < 16u; ++j) {
            tg_w[k_off + j][ri] = half(0.0f);
        }
    }
}

// Few-token NVFP4 simdgroup_matrix MMA (T=2..16) with BN=32, BK=64 and dynamic Split-K (p._pad0).
// Grid: (ceil(rows / 32), 1, max(p._pad0, 1)), Threadgroup: (128, 1, 1).
kernel void gemm_mma_few_nvfp4(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const uchar* w_scales [[buffer(2)]],
    device const float* scale2 [[buffer(3)]],
    device ushort* out_bf16 [[buffer(4)]],
    device float* out_f32 [[buffer(5)]],
    constant MslLinearParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half tg_x[16][64];
    threadgroup half tg_w[64][32];
    threadgroup float tg_out_g[16][32];
    threadgroup float tg_out_u[16][32];

    uint r0 = tg_id.x * 32u;
    uint t_n = min(p.t_count, 16u);
    if (r0 >= p.rows || t_n == 0u) {
        return;
    }

    uint half_cols = p.cols >> 1u;
    uint blk_cols = p.cols >> 4u;
    uint k_splits = max(p._pad0, 1u);
    uint blk_per_split = (blk_cols + k_splits - 1u) / k_splits;
    uint blk0_start = min(tg_id.z * blk_per_split, blk_cols);
    uint blk0_end = min((tg_id.z + 1u) * blk_per_split, blk_cols);
    bool gated = (k_splits == 1u) && (p.epilogue >= 2u);
    bool has_hi_t = t_n > 8u;
    uint sg_r = simd_id * 8u;

    simdgroup_matrix<float, 8, 8> c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint w_ri = tid >> 2u;
    uint w_bi = tid & 3u;
    uint gr_w = r0 + w_ri;
    bool valid_w_row = gr_w < p.rows;
    uint x_blks_per_step = t_n * 4u;

    for (uint blk0 = blk0_start; blk0 < blk0_end; blk0 += 4u) {
        if (tid < x_blks_per_step) {
            uint ti = tid >> 2u;
            uint bi = tid & 3u;
            uint gb = blk0 + bi;
            uint k_off = bi << 4u;
            if (gb < blk0_end) {
                float xv[16];
                device const ushort4* xt = reinterpret_cast<device const ushort4*>(
                    x + ulong(ti) * ulong(p.cols) + ulong(gb << 4u)
                );
                for (uint g = 0u; g < 4u; ++g) {
                    float4 fv = bf16x4_to_f32x4(xt[g]);
                    xv[g * 4u] = fv.x;
                    xv[g * 4u + 1u] = fv.y;
                    xv[g * 4u + 2u] = fv.z;
                    xv[g * 4u + 3u] = fv.w;
                }
                if (p.use_hadamard != 0u) {
                    hadamard16_inplace(xv);
                }
                for (uint j = 0u; j < 16u; ++j) {
                    tg_x[ti][k_off + j] = clamp_f32_to_half(xv[j]);
                }
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    tg_x[ti][k_off + j] = half(0.0f);
                }
            }
        }
        uint gb_w = blk0 + w_bi;
        bool valid_w_blk = gb_w < blk0_end;
        load_nvfp4_w_tile64(w_packed, w_scales, tid, gr_w, valid_w_row, gb_w, blk_cols, half_cols, valid_w_blk, tg_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> a0, b0;
            simdgroup_load(a0, &tg_x[0][kk], 64);
            simdgroup_load(b0, &tg_w[kk][sg_r], 32);
            simdgroup_multiply_accumulate(c0, a0, b0, c0);
            if (has_hi_t) {
                simdgroup_matrix<half, 8, 8> a1;
                simdgroup_load(a1, &tg_x[8][kk], 64);
                simdgroup_multiply_accumulate(c1, a1, b0, c1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gated) {
            load_nvfp4_w_tile64(w_packed, w_scales, tid, gr_w + p.rows, valid_w_row, gb_w, blk_cols, half_cols, valid_w_blk, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> a0, b0;
                simdgroup_load(a0, &tg_x[0][kk], 64);
                simdgroup_load(b0, &tg_w[kk][sg_r], 32);
                simdgroup_multiply_accumulate(u0, a0, b0, u0);
                if (has_hi_t) {
                    simdgroup_matrix<half, 8, 8> a1;
                    simdgroup_load(a1, &tg_x[8][kk], 64);
                    simdgroup_multiply_accumulate(u1, a1, b0, u1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(c0, &tg_out_g[0][sg_r], 32);
    if (has_hi_t) {
        simdgroup_store(c1, &tg_out_g[8][sg_r], 32);
    }
    if (gated) {
        simdgroup_store(u0, &tg_out_u[0][sg_r], 32);
        if (has_hi_t) {
            simdgroup_store(u1, &tg_out_u[8][sg_r], 32);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc2_0 = scale2[0];
    float sc2_1 = gated ? scale2[1] : 1.0f;
    uint out_elems = t_n * 32u;
    for (uint idx = tid; idx < out_elems; idx += 128u) {
        uint ti = idx >> 5u;
        uint ri = idx & 31u;
        uint gr = r0 + ri;
        if (gr < p.rows) {
            float g_val = tg_out_g[ti][ri] * sc2_0;
            if (k_splits > 1u) {
                ulong p_idx = (ulong(tg_id.z) * ulong(p.t_count) + ulong(ti)) * ulong(p.rows) + ulong(gr);
                out_f32[p_idx] = g_val;
            } else {
                uint out_idx = ti * p.rows + gr;
                float u_val = gated ? (tg_out_u[ti][ri] * sc2_1) : 0.0f;
                write_linear_epilogue(p.epilogue, out_idx, g_val, u_val, out_bf16, out_f32);
            }
        }
    }
}
"#,
    );
    s
}

/// Optional Metal 4 (Apple10/M5+) NAX `mpp::tensor_ops::matmul2d` library source.
/// Compiled ONLY when `MetalDeviceInfo::supports_nax_tensor_ops` is true.
pub fn build_msl_nax_module() -> String {
    let mut s = String::with_capacity(4096);
    s.push_str(
        r#"#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct MslLinearParams {
    uint t_count;
    uint rows;
    uint cols;
    uint epilogue;
    uint use_hadamard;
    uint _pad0;
};

// Metal 4 NAX tensor_ops::matmul2d BF16 GEMM (Apple10 / M5+ only).
// Grid: (ceil(rows / 64), ceil(t_count / 32), 1), Threadgroup: (128, 1, 1).
kernel void gemm_nax_bf16(
    device const ushort* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    constant MslLinearParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    uint m0 = tg_id.y * 32u;
    uint n0 = tg_id.x * 64u;
    if (m0 >= p.t_count || n0 >= p.rows) {
        return;
    }
    tensor<device bfloat, dextents<int, 2>, tensor_inline> t_x(
        reinterpret_cast<device const bfloat*>(x),
        dextents<int, 2>(int(p.cols), int(p.t_count))
    );
    tensor<device bfloat, dextents<int, 2>, tensor_inline> t_w(
        reinterpret_cast<device const bfloat*>(w),
        dextents<int, 2>(int(p.cols), int(p.rows))
    );
    tensor<device bfloat, dextents<int, 2>, tensor_inline> t_out(
        reinterpret_cast<device bfloat*>(out_bf16),
        dextents<int, 2>(int(p.rows), int(p.t_count))
    );
    constexpr matmul2d_descriptor desc(32, 64, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto m_slice = t_out.slice(int(n0), int(m0));
    op.run(t_x.slice(0, int(m0)), t_w.slice(0, int(n0)), m_slice);
}
"#,
    );
    s
}

#[cfg(test)]
mod tests {
    use super::build_msl_linear_module;
    use crate::metal_driver::{MetalContext, MtlSize, probe_metal_device};
    use crate::msl::{MslLinearParams, MslSplitKReduceParams};

    #[test]
    fn vectorized_nvfp4_and_mma_few_kernels_match_reference() {
        let src = build_msl_linear_module();
        assert!(src.contains("kernel void gemv_nvfp4("));
        assert!(src.contains("kernel void gemv_nvfp4_vec("));
        assert!(src.contains("kernel void gemm_mma_few_bf16("));
        assert!(src.contains("kernel void gemm_mma_few_fp8("));
        assert!(src.contains("kernel void gemm_mma_few_nvfp4("));

        if probe_metal_device(0).is_none() {
            return;
        }
        let ctx = MetalContext::open(0).expect("open metal");
        let lib = ctx.compile_library(&src).expect("compile linear msl");

        // 1. gemv_nvfp4 & gemv_nvfp4_vec (linear + gated, odd blk_cols=9 -> cols=144 to hit tail too).
        let rows = 64usize;
        let cols = 144usize;
        let blk_cols = cols / 16;
        let half_cols = cols / 2;
        let x_bf16: Vec<u16> = (0..(4 * cols))
            .map(|i| half::bf16::from_f32(((i % 13) as f32 - 6.0) * 0.1).to_bits())
            .collect();
        let w_packed: Vec<u8> = (0..(2 * rows * half_cols))
            .map(|i| ((i * 7 + 3) & 0xFF) as u8)
            .collect();
        let w_scales: Vec<u8> = (0..(2 * rows * blk_cols))
            .map(|i| 0x38u8.wrapping_add((i % 7) as u8))
            .collect();
        let scale2 = [1.25f32, 0.75f32];

        let x_dev = ctx.upload_pod(&x_bf16).unwrap();
        let wp_dev = ctx.upload_pod(&w_packed).unwrap();
        let ws_dev = ctx.upload_pod(&w_scales).unwrap();
        let sc2_dev = ctx.upload_pod(&scale2).unwrap();
        let out_ref_dev = ctx.alloc_zeroed(4 * rows * 2).unwrap();
        let out_vec_dev = ctx.alloc_zeroed(4 * rows * 2).unwrap();
        let dummy_f32 = ctx.alloc_zeroed(4 * rows * 4).unwrap();

        let pso_nvfp4 = lib.pipeline("gemv_nvfp4").unwrap();
        let pso_nvfp4_had = lib.pipeline("gemv_nvfp4_had").unwrap();
        let pso_nvfp4_vec = lib.pipeline("gemv_nvfp4_vec").unwrap();
        let pso_lin_nvfp4 = lib.pipeline("linear_nvfp4").unwrap();
        let pso_mma_nvfp4 = lib.pipeline("gemm_mma_nvfp4").unwrap();
        let pso_few_nvfp4 = lib.pipeline("gemm_mma_few_nvfp4").unwrap();
        let pso_splitk = lib.pipeline("splitk_reduce_bf16").unwrap();

        for (epilogue, use_hadamard) in [(0u32, 0u32), (2u32, 0u32), (0u32, 1u32), (2u32, 1u32)] {
            let p = MslLinearParams {
                t_count: 1,
                rows: rows as u32,
                cols: cols as u32,
                epilogue,
                use_hadamard,
                _pad0: 0,
            };
            let g_ref = if epilogue >= 2 { rows.div_ceil(4) } else { rows.div_ceil(8) };
            let g_vec = if epilogue >= 2 { rows.div_ceil(8) } else { rows.div_ceil(16) };
            let ref_pso = if use_hadamard != 0 { &pso_nvfp4_had } else { &pso_nvfp4 };
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                enc.set_pipeline(ref_pso);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &wp_dev, 0);
                enc.set_buffer(2, &ws_dev, 0);
                enc.set_buffer(3, &sc2_dev, 0);
                enc.set_buffer(4, &out_ref_dev, 0);
                enc.set_buffer(5, &dummy_f32, 0);
                enc.set_bytes(6, &p);
                enc.dispatch_threadgroups(MtlSize::grid_1d(g_ref), MtlSize::grid_1d(128));

                enc.set_pipeline(&pso_nvfp4_vec);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &wp_dev, 0);
                enc.set_buffer(2, &ws_dev, 0);
                enc.set_buffer(3, &sc2_dev, 0);
                enc.set_buffer(4, &out_vec_dev, 0);
                enc.set_buffer(5, &dummy_f32, 0);
                enc.set_bytes(6, &p);
                enc.dispatch_threadgroups(MtlSize::grid_1d(g_vec), MtlSize::grid_1d(128));
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
            let mut a = vec![0u16; rows];
            let mut b = vec![0u16; rows];
            out_ref_dev.read_pod(0, &mut a).unwrap();
            out_vec_dev.read_pod(0, &mut b).unwrap();
            assert_eq!(
                a, b,
                "gemv_nvfp4_vec epilogue={epilogue} had={use_hadamard} mismatch"
            );
        }

        // 2. gemm_mma_few_nvfp4 with use_hadamard=1 (linear & gated) vs gemm_mma_nvfp4 & linear_nvfp4.
        for epilogue in [0u32, 2u32] {
            let p_had = MslLinearParams {
                t_count: 4,
                rows: rows as u32,
                cols: cols as u32,
                epilogue,
                use_hadamard: 1,
                _pad0: 0,
            };
            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                enc.set_pipeline(&pso_mma_nvfp4);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &wp_dev, 0);
                enc.set_buffer(2, &ws_dev, 0);
                enc.set_buffer(3, &sc2_dev, 0);
                enc.set_buffer(4, &out_ref_dev, 0);
                enc.set_buffer(5, &dummy_f32, 0);
                enc.set_bytes(6, &p_had);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows.div_ceil(32), 1), MtlSize::grid_1d(128));

                enc.set_pipeline(&pso_few_nvfp4);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &wp_dev, 0);
                enc.set_buffer(2, &ws_dev, 0);
                enc.set_buffer(3, &sc2_dev, 0);
                enc.set_buffer(4, &out_vec_dev, 0);
                enc.set_buffer(5, &dummy_f32, 0);
                enc.set_bytes(6, &p_had);
                enc.dispatch_threadgroups(
                    MtlSize::grid_3d(rows.div_ceil(32), 1, 1),
                    MtlSize::grid_1d(128),
                );
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
            let mut mma_ref = vec![0u16; 4 * rows];
            let mut mma_few = vec![0u16; 4 * rows];
            out_ref_dev.read_pod(0, &mut mma_ref).unwrap();
            out_vec_dev.read_pod(0, &mut mma_few).unwrap();
            assert_eq!(
                mma_ref, mma_few,
                "gemm_mma_few_nvfp4 had=1 ep={epilogue} mismatch vs gemm_mma_nvfp4"
            );

            let mut cmd2 = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd2.compute_encoder().unwrap();
                enc.set_pipeline(&pso_lin_nvfp4);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &wp_dev, 0);
                enc.set_buffer(2, &ws_dev, 0);
                enc.set_buffer(3, &sc2_dev, 0);
                enc.set_buffer(4, &out_ref_dev, 0);
                enc.set_buffer(5, &dummy_f32, 0);
                enc.set_bytes(6, &p_had);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows.div_ceil(8), 1), MtlSize::grid_1d(256));
                enc.end();
            }
            cmd2.commit_and_wait().unwrap();
            let mut lin_a = vec![0u16; 4 * rows];
            out_ref_dev.read_pod(0, &mut lin_a).unwrap();
            for i in 0..lin_a.len() {
                let r_f = half::bf16::from_bits(lin_a[i]).to_f32();
                let m_f = half::bf16::from_bits(mma_few[i]).to_f32();
                let tol = r_f.abs() * 0.03 + 0.1;
                let d = (r_f - m_f).abs();
                assert!(
                    d <= tol,
                    "gemm_mma_few_nvfp4 vs linear_nvfp4 had=1 ep={epilogue} idx={i}: d={d} tol={tol}"
                );
            }
        }

        // 2. gemm_mma_few_nvfp4 (k_splits=1 and k_splits=2 + splitk_reduce_bf16) vs gemm_mma_nvfp4.
        let part_f32 = ctx.alloc_zeroed(2 * 4 * rows * 4).unwrap();
        let p_t4_ref = MslLinearParams {
            t_count: 4,
            rows: rows as u32,
            cols: cols as u32,
            epilogue: 0,
            use_hadamard: 0,
            _pad0: 0,
        };
        let p_t4_sk2 = MslLinearParams { _pad0: 2, ..p_t4_ref };
        let sk_p = MslSplitKReduceParams {
            t_count: 4,
            rows: rows as u32,
            k_splits: 2,
            epilogue: 0,
        };
        let mut cmd = ctx.command_buffer().unwrap();
        {
            let mut enc = cmd.compute_encoder().unwrap();
            enc.set_pipeline(&pso_mma_nvfp4);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &wp_dev, 0);
            enc.set_buffer(2, &ws_dev, 0);
            enc.set_buffer(3, &sc2_dev, 0);
            enc.set_buffer(4, &out_ref_dev, 0);
            enc.set_buffer(5, &dummy_f32, 0);
            enc.set_bytes(6, &p_t4_ref);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows.div_ceil(32), 1), MtlSize::grid_1d(128));

            enc.set_pipeline(&pso_few_nvfp4);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &wp_dev, 0);
            enc.set_buffer(2, &ws_dev, 0);
            enc.set_buffer(3, &sc2_dev, 0);
            enc.set_buffer(4, &out_vec_dev, 0);
            enc.set_buffer(5, &part_f32, 0);
            enc.set_bytes(6, &p_t4_sk2);
            enc.dispatch_threadgroups(MtlSize::grid_3d(rows.div_ceil(32), 1, 2), MtlSize::grid_1d(128));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&pso_splitk);
            enc.set_buffer(0, &part_f32, 0);
            enc.set_buffer(1, &out_vec_dev, 0);
            enc.set_buffer(2, &dummy_f32, 0);
            enc.set_bytes(3, &sk_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows.div_ceil(256), 4), MtlSize::grid_1d(256));
            enc.end();
        }
        cmd.commit_and_wait().unwrap();
        let mut mma_a = vec![0u16; 4 * rows];
        let mut mma_b = vec![0u16; 4 * rows];
        out_ref_dev.read_pod(0, &mut mma_a).unwrap();
        out_vec_dev.read_pod(0, &mut mma_b).unwrap();
        for i in 0..mma_a.len() {
            let d = (half::bf16::from_bits(mma_a[i]).to_f32()
                - half::bf16::from_bits(mma_b[i]).to_f32())
            .abs();
            assert!(d <= 2e-2, "gemm_mma_few_nvfp4 splitk=2 mismatch idx={i}: d={d}");
        }

        // 3. Vectorized gemm_mma_few_bf16 and gemm_mma_few_fp8 match CPU BF16/FP8 dot at T=4.
        let pso_few_bf16 = lib.pipeline("gemm_mma_few_bf16").unwrap();
        let pso_few_fp8 = lib.pipeline("gemm_mma_few_fp8").unwrap();
        let w_bf16: Vec<u16> = (0..(rows * cols))
            .map(|i| half::bf16::from_f32(((i % 11) as f32 - 5.0) * 0.125).to_bits())
            .collect();
        let w_fp8: Vec<u8> = (0..(rows * cols))
            .map(|i| match i % 5 { 0 => 0x38, 1 => 0x40, 2 => 0xB8, 3 => 0x3C, _ => 0x00 })
            .collect();
        let scales_fp8 = vec![1.0f32; rows];
        let wb_dev = ctx.upload_pod(&w_bf16).unwrap();
        let wf_dev = ctx.upload_pod(&w_fp8).unwrap();
        let sf_dev = ctx.upload_pod(&scales_fp8).unwrap();
        let mut cmd = ctx.command_buffer().unwrap();
        {
            let mut enc = cmd.compute_encoder().unwrap();
            enc.set_pipeline(&pso_few_bf16);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &wb_dev, 0);
            enc.set_buffer(2, &out_ref_dev, 0);
            enc.set_buffer(3, &dummy_f32, 0);
            enc.set_bytes(4, &p_t4_ref);
            enc.dispatch_threadgroups(MtlSize::grid_3d(rows.div_ceil(64), 1, 1), MtlSize::grid_1d(128));

            enc.set_pipeline(&pso_few_fp8);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &wf_dev, 0);
            enc.set_buffer(2, &sf_dev, 0);
            enc.set_buffer(3, &out_vec_dev, 0);
            enc.set_buffer(4, &dummy_f32, 0);
            enc.set_bytes(5, &p_t4_ref);
            enc.dispatch_threadgroups(MtlSize::grid_3d(rows.div_ceil(64), 1, 1), MtlSize::grid_1d(128));
            enc.end();
        }
        cmd.commit_and_wait().unwrap();
        out_ref_dev.read_pod(0, &mut mma_a).unwrap();
        out_vec_dev.read_pod(0, &mut mma_b).unwrap();
        for t in 0..4 {
            for r in 0..rows {
                let mut ref_b = 0.0f32;
                let mut ref_f = 0.0f32;
                for c in 0..cols {
                    let xv = half::bf16::from_bits(x_bf16[t * cols + c]).to_f32();
                    let wbv = half::bf16::from_bits(w_bf16[r * cols + c]).to_f32();
                    let byte = w_fp8[r * cols + c];
                    let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
                    let exp = ((byte >> 3) & 0xF) as i32;
                    let man = (byte & 0x7) as f32;
                    let wfv = if exp == 0 {
                        sign * (man / 8.0) * 2.0f32.powi(-6)
                    } else {
                        sign * (1.0 + man / 8.0) * 2.0f32.powi(exp - 7)
                    };
                    ref_b += xv * wbv;
                    ref_f += xv * wfv;
                }
                let db = (half::bf16::from_bits(mma_a[t * rows + r]).to_f32() - ref_b).abs();
                let df = (half::bf16::from_bits(mma_b[t * rows + r]).to_f32() - ref_f).abs();
                assert!(db <= 5e-2, "gemm_mma_few_bf16 t={t} r={r} db={db}");
                assert!(df <= 5e-2, "gemm_mma_few_fp8 t={t} r={r} df={df}");
            }
        }
    }
}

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
            float4 fx0 = bf16x4_to_f32x4(xt[0]);
            float4 fx1 = bf16x4_to_f32x4(xt[1]);
            float4 fx2 = bf16x4_to_f32x4(xt[2]);
            float4 fx3 = bf16x4_to_f32x4(xt[3]);
            float2 x04_l = float2(fx0.x, fx1.x), x15_l = float2(fx0.y, fx1.y);
            float2 x26_l = float2(fx0.z, fx1.z), x37_l = float2(fx0.w, fx1.w);
            float2 x04_h = float2(fx2.x, fx3.x), x15_h = float2(fx2.y, fx3.y);
            float2 x26_h = float2(fx2.z, fx3.z), x37_h = float2(fx2.w, fx3.w);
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
        for (uint gb = lane; gb < blk_cols; gb += 32u) {
            device const ushort4* xt = x4 + (gb << 2);
            float4 fx0 = bf16x4_to_f32x4(xt[0]);
            float4 fx1 = bf16x4_to_f32x4(xt[1]);
            float4 fx2 = bf16x4_to_f32x4(xt[2]);
            float4 fx3 = bf16x4_to_f32x4(xt[3]);
            float2 x04_l = float2(fx0.x, fx1.x), x15_l = float2(fx0.y, fx1.y);
            float2 x26_l = float2(fx0.z, fx1.z), x37_l = float2(fx0.w, fx1.w);
            float2 x04_h = float2(fx2.x, fx3.x), x15_h = float2(fx2.y, fx3.y);
            float2 x26_h = float2(fx2.z, fx3.z), x37_h = float2(fx2.w, fx3.w);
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
            for (uint j = 0u; j < 16u; ++j) {
                uint gk = k0 + w_k_half + j;
                tg_w[w_k_half + j][w_ri] = (gk < p.cols)
                    ? clamp_f32_to_half(bf16_to_f32(w[w_off + ulong(j)]))
                    : half(0.0f);
            }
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
                for (uint j = 0u; j < 16u; ++j) {
                    uint gk = k0 + w_k_half + j;
                    tg_w[w_k_half + j][w_ri] = (gk < p.cols)
                        ? clamp_f32_to_half(bf16_to_f32(w[wu_off + ulong(j)]))
                        : half(0.0f);
                }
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
            for (uint j = 0u; j < 16u; ++j) {
                uint gk = k0 + w_k_half + j;
                tg_w[w_k_half + j][w_ri] = (gk < p.cols)
                    ? half(e4m3_to_f32(w[w_off + ulong(j)]))
                    : half(0.0f);
            }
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
                for (uint j = 0u; j < 16u; ++j) {
                    uint gk = k0 + w_k_half + j;
                    tg_w[w_k_half + j][w_ri] = (gk < p.cols)
                        ? half(e4m3_to_f32(w[wu_off + ulong(j)]))
                        : half(0.0f);
                }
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

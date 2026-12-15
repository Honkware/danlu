use super::MSL_COMMON_HEADER;

pub fn build_msl_mla_quest_module() -> String {
    let mut s = String::with_capacity(16384);
    s.push_str(MSL_COMMON_HEADER);
    s.push_str(
        r#"
// Absorbs per-head W_UK (`[num_heads, d_nope, d_kv_lora]` BF16) into `q_nope` (`[num_heads, d_nope]` BF16),
// writing `q_absorbed` (`[num_heads, d_kv_lora]` BF16): `q_absorbed[h, l] = sum_d q_nope[h, d] * w_uk[h, d, l]`.
// Grid: (ceil(d_kv_lora / 128), num_heads, 1), Threadgroup: (128, 1, 1).
kernel void mla_absorb_q_bf16(
    device const ushort* q_nope [[buffer(0)]],
    device const ushort* w_uk [[buffer(1)]],
    device ushort* q_absorbed [[buffer(2)]],
    constant MslMlaParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    threadgroup float sm_q[128];
    uint h = tg_id.y;
    if (h >= p.num_heads) {
        return;
    }
    uint l = tg_id.x * 128u + tid;
    ulong q_base = ulong(h) * ulong(p.d_nope);
    ulong w_base = ulong(h) * ulong(p.d_nope) * ulong(p.d_kv_lora);

    float acc = 0.0f;
    for (uint d0 = 0u; d0 < p.d_nope; d0 += 128u) {
        uint d_load = d0 + tid;
        if (d_load < p.d_nope) {
            sm_q[tid] = bf16_to_f32(q_nope[q_base + ulong(d_load)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint chunk = min(128u, p.d_nope - d0);
        if (l < p.d_kv_lora) {
            for (uint k = 0u; k < chunk; ++k) {
                float w = bf16_to_f32(w_uk[w_base + ulong(d0 + k) * ulong(p.d_kv_lora) + ulong(l)]);
                acc = fma(sm_q[k], w, acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (l < p.d_kv_lora) {
        q_absorbed[ulong(h) * ulong(p.d_kv_lora) + ulong(l)] = f32_to_bf16(acc);
    }
}

// FlashMLA absorbed latent attention over cached `[c_kv, k_pe]` (`[seq_len, d_kv_lora + d_rope]` BF16)
// given `q_absorbed` (`[num_heads, d_kv_lora]` BF16) and `q_rope` (`[num_heads, d_rope]` BF16),
// outputting `out_latent` (`[num_heads, d_kv_lora]` F32).
// Grid: (num_heads, 1, 1), Threadgroup: (128, 1, 1).
kernel void mla_latent_decode_bf16(
    device const ushort* q_absorbed [[buffer(0)]],
    device const ushort* q_rope [[buffer(1)]],
    device const ushort* latent_kv [[buffer(2)]],
    device float* out_latent [[buffer(3)]],
    constant MslMlaParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float q_abs_tg[1024];
    threadgroup float q_pe_tg[256];
    threadgroup float tg_reduce[4];
    threadgroup float tg_score;

    uint h = tg_x;
    if (h >= p.num_heads) {
        return;
    }

    ulong q_abs_base = ulong(h) * ulong(p.d_kv_lora);
    ulong q_pe_base = ulong(h) * ulong(p.d_rope);
    uint abs_tg_lim = min(p.d_kv_lora, 1024u);
    for (uint l = tid; l < abs_tg_lim; l += 128u) {
        q_abs_tg[l] = bf16_to_f32(q_absorbed[q_abs_base + ulong(l)]);
    }
    uint pe_tg_lim = min(p.d_rope, 256u);
    for (uint d = tid; d < pe_tg_lim; d += 128u) {
        q_pe_tg[d] = bf16_to_f32(q_rope[q_pe_base + ulong(d)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint stride = p.d_kv_lora + p.d_rope;
    uint n_chunks = min((p.d_kv_lora + 127u) >> 7, 16u);
    float m_loc = NEG_INF_SENTINEL;
    float l_loc = 0.0f;
    float o_loc[16];
    float c_reg[16];
    for (uint c = 0u; c < 16u; ++c) {
        o_loc[c] = 0.0f;
        c_reg[c] = 0.0f;
    }

    for (uint t = 0u; t < p.seq_len; ++t) {
        ulong kv_base = ulong(t) * ulong(stride);
        float dot = 0.0f;

        for (uint c = 0u; c < n_chunks; ++c) {
            uint l = c * 128u + tid;
            if (l < p.d_kv_lora) {
                float cv = bf16_to_f32(latent_kv[kv_base + ulong(l)]);
                float qv = (l < 1024u) ? q_abs_tg[l] : bf16_to_f32(q_absorbed[q_abs_base + ulong(l)]);
                c_reg[c] = cv;
                dot = fma(qv, cv, dot);
            } else {
                c_reg[c] = 0.0f;
            }
        }
        for (uint l = n_chunks * 128u + tid; l < p.d_kv_lora; l += 128u) {
            float cv = bf16_to_f32(latent_kv[kv_base + ulong(l)]);
            float qv = (l < 1024u) ? q_abs_tg[l] : bf16_to_f32(q_absorbed[q_abs_base + ulong(l)]);
            dot = fma(qv, cv, dot);
        }
        for (uint d = tid; d < p.d_rope; d += 128u) {
            float kv = bf16_to_f32(latent_kv[kv_base + ulong(p.d_kv_lora) + ulong(d)]);
            float qv = (d < 256u) ? q_pe_tg[d] : bf16_to_f32(q_rope[q_pe_base + ulong(d)]);
            dot = fma(qv, kv, dot);
        }

        float wsum = simd_sum(dot);
        if (lane == 0u) {
            tg_reduce[simd_id] = wsum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float s4 = (lane < 4u) ? tg_reduce[lane] : 0.0f;
            s4 = simd_sum(s4);
            if (lane == 0u) {
                tg_score = s4;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float score = tg_score * p.scale;
        if (isfinite(score)) {
            float new_m = max(m_loc, score);
            float alpha = (l_loc > 0.0f) ? exp(m_loc - new_m) : 0.0f;
            float w = exp(score - new_m);
            m_loc = new_m;
            l_loc = l_loc * alpha + w;
            for (uint c = 0u; c < n_chunks; ++c) {
                o_loc[c] = o_loc[c] * alpha + w * c_reg[c];
            }
        }
    }

    float inv_l = (l_loc > 0.0f && isfinite(l_loc)) ? (1.0f / l_loc) : 0.0f;
    for (uint c = 0u; c < n_chunks; ++c) {
        uint l = c * 128u + tid;
        if (l < p.d_kv_lora) {
            out_latent[q_abs_base + ulong(l)] = o_loc[c] * inv_l;
        }
    }
}

// Projects `out_latent` (`[num_heads, d_kv_lora]` F32) through per-head `w_uv`
// (`[num_heads, d_v, d_kv_lora]` BF16) into `out_v` (`[num_heads, d_v]` BF16).
// Grid: (ceil(d_v / 4), num_heads, 1), Threadgroup: (128, 1, 1).
kernel void mla_project_v_bf16(
    device const float* out_latent [[buffer(0)]],
    device const ushort* w_uv [[buffer(1)]],
    device ushort* out_v [[buffer(2)]],
    constant MslMlaParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tg_id.y;
    uint v = tg_id.x * 4u + simd_id;
    if (h >= p.num_heads || v >= p.d_v) {
        return;
    }

    ulong lat_base = ulong(h) * ulong(p.d_kv_lora);
    ulong w_base = (ulong(h) * ulong(p.d_v) + ulong(v)) * ulong(p.d_kv_lora);
    float acc = 0.0f;
    for (uint l = lane; l < p.d_kv_lora; l += 32u) {
        float w = bf16_to_f32(w_uv[w_base + ulong(l)]);
        acc = fma(w, out_latent[lat_base + ulong(l)], acc);
    }
    float tot = simd_sum(acc);
    if (lane == 0u) {
        out_v[ulong(h) * ulong(p.d_v) + ulong(v)] = f32_to_bf16(tot);
    }
}

// Computes per-page per-KV-head elementwise `k_min` and `k_max` (`[num_pages, num_kv_heads, head_dim]` BF16)
// from paged `k_pool` (`[total_pages, num_kv_heads, page_tokens, head_dim]` BF16) via `page_table` (`[num_pages]`).
// Grid: (ceil(head_dim / 64), num_kv_heads, num_pages), Threadgroup: (64, 1, 1).
kernel void quest_update_page_bounds_bf16(
    device const ushort* k_pool [[buffer(0)]],
    device const uint* page_table [[buffer(1)]],
    device ushort* k_min [[buffer(2)]],
    device ushort* k_max [[buffer(3)]],
    constant MslQuestParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint kv_h = gid.y;
    uint page_idx = gid.z;
    if (d >= p.head_dim || kv_h >= p.num_kv_heads || page_idx >= p.num_pages) {
        return;
    }

    ulong out_idx = (ulong(page_idx) * ulong(p.num_kv_heads) + ulong(kv_h)) * ulong(p.head_dim) + ulong(d);
    uint start_tok = page_idx * p.page_tokens;
    if (start_tok >= p.seq_len) {
        k_min[out_idx] = f32_to_bf16(0.0f);
        k_max[out_idx] = f32_to_bf16(0.0f);
        return;
    }

    uint valid = min(p.page_tokens, p.seq_len - start_tok);
    uint phys_page = page_table[page_idx];
    ulong page_kv_base = (ulong(phys_page) * ulong(p.num_kv_heads) + ulong(kv_h))
        * ulong(p.page_tokens) * ulong(p.head_dim);

    float mn = bf16_to_f32(k_pool[page_kv_base + ulong(d)]);
    float mx = mn;
    for (uint t = 1u; t < valid; ++t) {
        float v = bf16_to_f32(k_pool[page_kv_base + ulong(t) * ulong(p.head_dim) + ulong(d)]);
        mn = min(mn, v);
        mx = max(mx, v);
    }
    k_min[out_idx] = f32_to_bf16(mn);
    k_max[out_idx] = f32_to_bf16(mx);
}

// Computes Quest upper-bound page scores:
// `page_scores[h, p] = sum_d max(q[h, d] * k_min[p, kv_h, d], q[h, d] * k_max[p, kv_h, d])`.
// Grid: (ceil(num_pages / 4), num_heads, 1), Threadgroup: (128, 1, 1).
kernel void quest_score_pages_bf16(
    device const ushort* q_buf [[buffer(0)]],
    device const ushort* k_min [[buffer(1)]],
    device const ushort* k_max [[buffer(2)]],
    device float* page_scores [[buffer(3)]],
    constant MslQuestParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tg_id.y;
    uint page_idx = tg_id.x * 4u + simd_id;
    if (h >= p.num_heads || page_idx >= p.num_pages) {
        return;
    }

    ulong out_idx = ulong(h) * ulong(p.num_pages) + ulong(page_idx);
    if (page_idx * p.page_tokens >= p.seq_len) {
        if (lane == 0u) {
            page_scores[out_idx] = NEG_INF_SENTINEL;
        }
        return;
    }

    uint gqa_group = p.num_heads / max(p.num_kv_heads, 1u);
    uint kv_h = h / max(gqa_group, 1u);
    ulong q_base = ulong(h) * ulong(p.head_dim);
    ulong k_base = (ulong(page_idx) * ulong(p.num_kv_heads) + ulong(kv_h)) * ulong(p.head_dim);

    float acc = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float qv = bf16_to_f32(q_buf[q_base + ulong(d)]);
        float kmn = bf16_to_f32(k_min[k_base + ulong(d)]);
        float kmx = bf16_to_f32(k_max[k_base + ulong(d)]);
        acc += max(qv * kmn, qv * kmx);
    }
    float tot = simd_sum(acc);
    if (lane == 0u) {
        page_scores[out_idx] = isfinite(tot) ? tot : NEG_INF_SENTINEL;
    }
}

// Paged GQA FlashAttention decode attending ONLY over `selected_pages[h, 0..min(top_k_pages, num_pages)]`
// reading `k_pool` and `v_pool` (`[total_pages, num_kv_heads, page_tokens, head_dim]` BF16) via `page_table`,
// writing `out_buf` (`[num_heads, head_dim]` BF16).
// Grid: (num_heads, 1, 1), Threadgroup: (128, 1, 1).
kernel void paged_gqa_quest_decode_bf16(
    device const ushort* q_buf [[buffer(0)]],
    device const ushort* k_pool [[buffer(1)]],
    device const ushort* v_pool [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device const uint* selected_pages [[buffer(4)]],
    device ushort* out_buf [[buffer(5)]],
    constant MslQuestParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_q[512];
    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[128];

    uint h = tg_x;
    if (h >= p.num_heads) {
        return;
    }

    uint gqa_group = p.num_heads / max(p.num_kv_heads, 1u);
    uint kvh = h / max(gqa_group, 1u);
    ulong q_base = ulong(h) * ulong(p.head_dim);

    uint q_tg_lim = min(p.head_dim, 512u);
    for (uint d = tid; d < q_tg_lim; d += 128u) {
        sm_q[d] = bf16_to_f32(q_buf[q_base + ulong(d)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_chunks = min((p.head_dim + 31u) >> 5, 16u);
    float m_loc = NEG_INF_SENTINEL;
    float l_loc = 0.0f;
    float o_loc[16];
    for (uint c = 0u; c < 16u; ++c) {
        o_loc[c] = 0.0f;
    }

    uint k_sel = min(p.top_k_pages, p.num_pages);
    ulong sel_base = ulong(h) * ulong(p.top_k_pages);
    for (uint s = 0u; s < k_sel; ++s) {
        uint logical_page = selected_pages[sel_base + ulong(s)];
        if (logical_page >= p.num_pages) {
            continue;
        }
        uint start_tok = logical_page * p.page_tokens;
        if (start_tok >= p.seq_len) {
            continue;
        }
        uint valid = min(p.page_tokens, p.seq_len - start_tok);
        uint phys = page_table[logical_page];
        ulong page_kv_base = (ulong(phys) * ulong(p.num_kv_heads) + ulong(kvh))
            * ulong(p.page_tokens) * ulong(p.head_dim);

        for (uint tok = simd_id; tok < valid; tok += 4u) {
            ulong kv_base = page_kv_base + ulong(tok) * ulong(p.head_dim);
            float dot = 0.0f;
            for (uint c = 0u; c < n_chunks; ++c) {
                uint d = c * 32u + lane;
                if (d < p.head_dim) {
                    float qv = (d < 512u) ? sm_q[d] : bf16_to_f32(q_buf[q_base + ulong(d)]);
                    dot = fma(qv, bf16_to_f32(k_pool[kv_base + ulong(d)]), dot);
                }
            }
            float score = simd_sum(dot) * p.scale;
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
    }

    if (lane == 0u) {
        sm_m[simd_id] = m_loc;
        sm_l[simd_id] = l_loc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_glob = NEG_INF_SENTINEL;
    for (uint st = 0u; st < 4u; ++st) {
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
    for (uint st = 0u; st < 4u; ++st) {
        l_glob += sm_l[st];
    }
    float inv_l = (l_glob > 0.0f && isfinite(l_glob)) ? (1.0f / l_glob) : 0.0f;

    for (uint c = 0u; c < n_chunks; ++c) {
        sm_o[simd_id * 32u + lane] = o_loc[c] * scale_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            uint d = c * 32u + lane;
            if (d < p.head_dim) {
                float tot_o = 0.0f;
                for (uint st = 0u; st < 4u; ++st) {
                    tot_o += sm_o[st * 32u + lane];
                }
                out_buf[q_base + ulong(d)] = f32_to_bf16(tot_o * inv_l);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"#,
    );
    s
}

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

// Incrementally updates per-page pre-RoPE unrotated key bounds `k_min`, `k_max`
// (`[max_pages, num_kv_heads, head_dim]` BF16) from `k_unrot` (`[t_count, num_kv_heads, head_dim]`).
// MslQuestParams mapping: `num_pages` = t_count, `seq_len` = start_pos.
// Grid: (ceil(head_dim / 64), num_kv_heads, 1), Threadgroup: (64, 1, 1).
kernel void quest_append_unrotated_bounds_bf16(
    device const ushort* k_unrot [[buffer(0)]],
    device ushort* k_min [[buffer(1)]],
    device ushort* k_max [[buffer(2)]],
    constant MslQuestParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint kv_h = gid.y;
    uint t_count = p.num_pages;
    if (d >= p.head_dim || kv_h >= p.num_kv_heads || t_count == 0u || p.page_tokens == 0u) {
        return;
    }

    uint cur_page = 0xFFFFFFFFu;
    float mn = 0.0f;
    float mx = 0.0f;
    for (uint t = 0u; t < t_count; ++t) {
        uint pos = p.seq_len + t;
        uint page_idx = pos / p.page_tokens;
        uint in_page = pos % p.page_tokens;
        float v = bf16_to_f32(
            k_unrot[(ulong(t) * ulong(p.num_kv_heads) + ulong(kv_h)) * ulong(p.head_dim) + ulong(d)]
        );
        if (page_idx != cur_page) {
            if (cur_page != 0xFFFFFFFFu) {
                ulong prev_idx = (ulong(cur_page) * ulong(p.num_kv_heads) + ulong(kv_h)) * ulong(p.head_dim)
                    + ulong(d);
                k_min[prev_idx] = f32_to_bf16(mn);
                k_max[prev_idx] = f32_to_bf16(mx);
            }
            cur_page = page_idx;
            if (in_page == 0u) {
                mn = v;
                mx = v;
            } else {
                ulong dst_idx = (ulong(page_idx) * ulong(p.num_kv_heads) + ulong(kv_h)) * ulong(p.head_dim)
                    + ulong(d);
                mn = min(bf16_to_f32(k_min[dst_idx]), v);
                mx = max(bf16_to_f32(k_max[dst_idx]), v);
            }
        } else {
            mn = min(mn, v);
            mx = max(mx, v);
        }
    }
    if (cur_page != 0xFFFFFFFFu) {
        ulong last_idx = (ulong(cur_page) * ulong(p.num_kv_heads) + ulong(kv_h)) * ulong(p.head_dim) + ulong(d);
        k_min[last_idx] = f32_to_bf16(mn);
        k_max[last_idx] = f32_to_bf16(mx);
    }
}

// GPU GQA-shared Top-K page selection with sink + tail pinning (zero host readback).
// Takes `page_scores` (`[num_heads, num_pages]` F32), maximizes across GQA Q-heads per KV head,
// pins `pin_sink_pages` + `pin_tail_pages`, selects top remaining pages, and broadcasts the shared
// page list into `selected_pages` (`[num_heads, top_k_pages]` u32).
// Grid: (num_kv_heads, 1, 1), Threadgroup: (256, 1, 1).
kernel void quest_select_gqa_shared_pages(
    device const float* page_scores [[buffer(0)]],
    device uint* selected_pages [[buffer(1)]],
    constant MslQuestSelectParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint kv_h [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_val[8];
    threadgroup uint sm_idx[8];
    threadgroup uint sel_tg[256];
    threadgroup uint tg_best_pg;

    if (kv_h >= p.num_kv_heads || p.num_pages == 0u || p.top_k_pages == 0u) {
        return;
    }

    uint gqa_group = p.num_heads / max(p.num_kv_heads, 1u);
    uint h0 = kv_h * gqa_group;
    uint k_cap = min(p.top_k_pages, p.num_pages);
    uint sink_end = min(p.pin_sink_pages, k_cap);
    uint tail_want = min(p.pin_tail_pages, p.num_pages - sink_end);
    uint tail_start = p.num_pages - tail_want;

    uint count = 0u;
    if (tid == 0u) {
        for (uint pg = 0u; pg < sink_end && count < k_cap; ++pg) {
            for (uint g = 0u; g < gqa_group; ++g) {
                selected_pages[ulong(h0 + g) * ulong(p.top_k_pages) + ulong(count)] = pg;
            }
            count += 1u;
        }
        for (uint pg = tail_start; pg < p.num_pages && count < k_cap; ++pg) {
            for (uint g = 0u; g < gqa_group; ++g) {
                selected_pages[ulong(h0 + g) * ulong(p.top_k_pages) + ulong(count)] = pg;
            }
            count += 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base_pinned = sink_end + (p.num_pages - tail_start);
    uint start_cnt = min(base_pinned, k_cap);
    uint unpinned_cnt = 0u;
    for (uint c = start_cnt; c < k_cap; ++c) {
        float best_s = NEG_INF_SENTINEL;
        uint best_pg = 0xFFFFFFFFu;
        for (uint pg = sink_end + tid; pg < tail_start; pg += 256u) {
            bool already = false;
            uint tg_lim = min(unpinned_cnt, 256u);
            for (uint u = 0u; u < tg_lim; ++u) {
                if (sel_tg[u] == pg) {
                    already = true;
                    break;
                }
            }
            if (!already && unpinned_cnt > 256u) {
                for (uint u = 256u; u < unpinned_cnt; ++u) {
                    if (selected_pages[ulong(h0) * ulong(p.top_k_pages) + ulong(start_cnt + u)] == pg) {
                        already = true;
                        break;
                    }
                }
            }
            if (already) {
                continue;
            }
            float gqa_sc = NEG_INF_SENTINEL;
            for (uint g = 0u; g < gqa_group; ++g) {
                float sc = page_scores[ulong(h0 + g) * ulong(p.num_pages) + ulong(pg)];
                if (isfinite(sc)) {
                    gqa_sc = max(gqa_sc, sc);
                }
            }
            if (gqa_sc > best_s) {
                best_s = gqa_sc;
                best_pg = pg;
            }
        }

        // Simdgroup argmax reduction.
        for (uint off = 16u; off >= 1u; off >>= 1) {
            float o_s = simd_shuffle_down(best_s, off);
            uint o_p = simd_shuffle_down(best_pg, off);
            if (o_p != 0xFFFFFFFFu && (best_pg == 0xFFFFFFFFu || o_s > best_s || (o_s == best_s && o_p < best_pg))) {
                best_s = o_s;
                best_pg = o_p;
            }
        }
        if (lane == 0u) {
            sm_val[simd_id] = best_s;
            sm_idx[simd_id] = best_pg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float win_s = NEG_INF_SENTINEL;
            uint win_p = 0xFFFFFFFFu;
            for (uint s = 0u; s < 8u; ++s) {
                uint cp = sm_idx[s];
                float cs = sm_val[s];
                if (cp != 0xFFFFFFFFu && (win_p == 0xFFFFFFFFu || cs > win_s || (cs == win_s && cp < win_p))) {
                    win_s = cs;
                    win_p = cp;
                }
            }
            if (win_p == 0xFFFFFFFFu) {
                win_p = sink_end;
            }
            if (unpinned_cnt < 256u) {
                sel_tg[unpinned_cnt] = win_p;
            }
            for (uint g = 0u; g < gqa_group; ++g) {
                selected_pages[ulong(h0 + g) * ulong(p.top_k_pages) + ulong(c)] = win_p;
            }
            tg_best_pg = win_p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        unpinned_cnt += 1u;
    }
}

inline void swa_qk_norm_rope_ring_write_impl(
    device ushort* q_buf,
    device const ushort* k_in,
    device const ushort* v_in,
    device const float* q_bias,
    device const float* k_bias,
    device const float* v_bias,
    device const float* q_norm_w,
    device const float* k_norm_w,
    device const float* inv_freq,
    device ushort* k_ring,
    device ushort* v_ring,
    constant MslQkNormRopeTqParams& p,
    uint rope_pos,
    uint kv_pos,
    threadgroup float* sm_vec,
    threadgroup float* sm_red,
    uint tid,
    uint2 tg_id,
    uint simd_id,
    uint lane
) {
    uint head_slot = tg_id.x;
    uint t_idx = tg_id.y;
    bool is_q = head_slot < p.num_heads;
    bool is_k = (!is_q) && (head_slot < p.num_heads + p.num_kv_heads);
    bool is_v = head_slot >= (p.num_heads + p.num_kv_heads);
    uint local_h = is_q ? head_slot : (is_k ? (head_slot - p.num_heads) : (head_slot - p.num_heads - p.num_kv_heads));
    ulong q_off = ulong(t_idx) * ulong(p.num_heads) + ulong(local_h);
    ulong kv_off = ulong(t_idx) * ulong(p.num_kv_heads) + ulong(local_h);
    bool k_eq_v = (p.flags & 4u) != 0u;

    float sq = 0.0f;
    for (uint d = tid; d < p.head_dim; d += 256u) {
        float val = 0.0f;
        if (is_q) {
            val = bf16_to_f32(q_buf[q_off * ulong(p.head_dim) + ulong(d)]);
            if (p.has_q_bias != 0u) {
                val += q_bias[ulong(local_h) * ulong(p.head_dim) + ulong(d)];
            }
        } else if (is_k || (is_v && k_eq_v)) {
            val = bf16_to_f32(k_in[kv_off * ulong(p.head_dim) + ulong(d)]);
            if (p.has_k_bias != 0u) {
                val += k_bias[ulong(local_h) * ulong(p.head_dim) + ulong(d)];
            }
        } else {
            val = bf16_to_f32(v_in[kv_off * ulong(p.head_dim) + ulong(d)]);
            if (p.has_v_bias != 0u) {
                val += v_bias[ulong(local_h) * ulong(p.head_dim) + ulong(d)];
            }
        }
        sm_vec[d] = val;
        sq += val * val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool apply_norm = (is_q && (p.has_q_norm != 0u))
        || (is_k && (p.has_k_norm != 0u))
        || (is_v && ((p.flags & 2u) != 0u));
    if (apply_norm) {
        float tot = block256_sum(sq, tid, simd_id, lane, sm_red);
        float inv = rsqrt(tot / float(p.head_dim) + p.eps);
        for (uint d = tid; d < p.head_dim; d += 256u) {
            float w = 1.0f;
            if (is_q && (p.has_q_norm != 0u)) {
                w = q_norm_w[d] + p.add_one;
            } else if (is_k && (p.has_k_norm != 0u)) {
                w = k_norm_w[d] + p.add_one;
            }
            sm_vec[d] = sm_vec[d] * inv * w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!is_v) {
        uint half_d = p.head_dim >> 1;
        uint pairs = min(p.rotary_dim >> 1, half_d);
        uint stride_neox = ((p.flags & 8u) != 0u) ? half_d : pairs;
        bool neox = (p.flags & 1u) != 0u;
        for (uint i = tid; i < pairs; i += 256u) {
            float angle = float(rope_pos) * inv_freq[i];
            float sn = sin(angle);
            float cs = cos(angle);
            uint idx0 = neox ? i : (2u * i);
            uint idx1 = neox ? (i + stride_neox) : (2u * i + 1u);
            float x0 = sm_vec[idx0];
            float x1 = sm_vec[idx1];
            sm_vec[idx0] = x0 * cs - x1 * sn;
            sm_vec[idx1] = x0 * sn + x1 * cs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (is_q) {
        ulong dst_base = q_off * ulong(p.head_dim);
        for (uint d = tid; d < p.head_dim; d += 256u) {
            q_buf[dst_base + ulong(d)] = f32_to_bf16(sm_vec[d]);
        }
    } else {
        uint ring_cap = max(p.slot_id, 1u);
        uint ring_pos = kv_pos % ring_cap;
        ulong dst_base = (ulong(ring_pos) * ulong(p.num_kv_heads) + ulong(local_h)) * ulong(p.head_dim);
        device ushort* dst = is_k ? k_ring : v_ring;
        for (uint d = tid; d < p.head_dim; d += 256u) {
            dst[dst_base + ulong(d)] = f32_to_bf16(sm_vec[d]);
        }
    }
}

// Per-sequence SWA circular ring QK-norm + RoPE + KV append (`[ring_cap, num_kv_heads, head_dim]` BF16).
// Uses MslQkNormRopeTqParams where `slot_id` carries `ring_cap`.
// Grid: (num_heads + 2 * num_kv_heads, t_count, 1), Threadgroup: (256, 1, 1).
kernel void swa_qk_norm_rope_ring_write_bf16(
    device ushort* q_buf [[buffer(0)]],
    device const ushort* k_in [[buffer(1)]],
    device const ushort* v_in [[buffer(2)]],
    device const float* q_bias [[buffer(3)]],
    device const float* k_bias [[buffer(4)]],
    device const float* v_bias [[buffer(5)]],
    device const float* q_norm_w [[buffer(6)]],
    device const float* k_norm_w [[buffer(7)]],
    device const float* inv_freq [[buffer(8)]],
    device ushort* k_ring [[buffer(9)]],
    device ushort* v_ring [[buffer(10)]],
    constant MslQkNormRopeTqParams& p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_vec[512];
    threadgroup float sm_red[8];

    uint head_slot = tg_id.x;
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count || head_slot >= p.num_heads + 2u * p.num_kv_heads || p.head_dim > 512u) {
        return;
    }
    uint pos = p.pos_start + t_idx;
    swa_qk_norm_rope_ring_write_impl(
        q_buf, k_in, v_in, q_bias, k_bias, v_bias, q_norm_w, k_norm_w, inv_freq,
        k_ring, v_ring, p, pos, pos,
        sm_vec, sm_red, tid, tg_id, simd_id, lane
    );
}

// Tree-verify SWA circular ring QK-norm + depth-indexed RoPE + KV write.
// Grid: (num_heads + 2 * num_kv_heads, n_nodes, 1), Threadgroup: (256, 1, 1).
kernel void swa_qk_norm_rope_tree_write_bf16(
    device ushort* q_buf [[buffer(0)]],
    device const ushort* k_in [[buffer(1)]],
    device const ushort* v_in [[buffer(2)]],
    device const float* q_bias [[buffer(3)]],
    device const float* k_bias [[buffer(4)]],
    device const float* v_bias [[buffer(5)]],
    device const float* q_norm_w [[buffer(6)]],
    device const float* k_norm_w [[buffer(7)]],
    device const float* inv_freq [[buffer(8)]],
    device ushort* k_ring [[buffer(9)]],
    device ushort* v_ring [[buffer(10)]],
    constant MslQkNormRopeTqParams& p [[buffer(11)]],
    constant MslTreeAttnParams& tree_p [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_vec[512];
    threadgroup float sm_red[8];

    uint head_slot = tg_id.x;
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count || head_slot >= p.num_heads + 2u * p.num_kv_heads || p.head_dim > 512u) {
        return;
    }
    uint depth = (tree_p.tree_depth_packed[t_idx >> 2u] >> ((t_idx & 3u) * 8u)) & 0xFFu;
    swa_qk_norm_rope_ring_write_impl(
        q_buf, k_in, v_in, q_bias, k_bias, v_bias, q_norm_w, k_norm_w, inv_freq,
        k_ring, v_ring, p, p.pos_start + depth, p.pos_start + t_idx,
        sm_vec, sm_red, tid, tg_id, simd_id, lane
    );
}

// Per-sequence SWA circular ring GQA decode (`t_count = 1`), indexing `(k_pos % ring_cap)`.
// MslSdpa2PassParams mapping: `n_splits` = ring_cap (defaults to `sliding_window` if 0).
// Grid: (num_heads, 1, 1), Threadgroup: (128, 1, 1).
kernel void paged_gqa_swa_ring_decode(
    device const ushort* q_buf [[buffer(0)]],
    device const ushort* k_ring [[buffer(1)]],
    device const ushort* v_ring [[buffer(2)]],
    device ushort* out_buf [[buffer(3)]],
    constant MslSdpa2PassParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint h [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_q[512];
    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[128];

    if (h >= p.num_heads) {
        return;
    }

    uint gqa_group = p.num_heads / max(p.num_kv_heads, 1u);
    uint kvh = h / max(gqa_group, 1u);
    uint ring_cap = max((p.n_splits > 0u) ? p.n_splits : p.sliding_window, 1u);
    uint win = max(p.sliding_window, 1u);
    uint q_pos = p.pos_start;
    uint min_pos = (q_pos + 1u > win) ? (q_pos + 1u - win) : 0u;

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

    for (uint kp = min_pos + simd_id; kp <= q_pos; kp += 4u) {
        uint rp = kp % ring_cap;
        ulong kv_base = (ulong(rp) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim);
        float dot = 0.0f;
        for (uint c = 0u; c < n_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < p.head_dim) {
                float qv = (d < 512u) ? sm_q[d] : bf16_to_f32(q_buf[q_base + ulong(d)]);
                dot = fma(qv, bf16_to_f32(k_ring[kv_base + ulong(d)]), dot);
            }
        }
        float score = simd_sum(dot) * p.scale;
        if (p.softcap > 0.0f) {
            score = tanh_clamped_f32(score / p.softcap) * p.softcap;
        }
        if (isfinite(score)) {
            float new_m = max(m_loc, score);
            float alpha = (l_loc > 0.0f) ? exp(m_loc - new_m) : 0.0f;
            float w = exp(score - new_m);
            m_loc = new_m;
            l_loc = l_loc * alpha + w;
            for (uint c = 0u; c < n_chunks; ++c) {
                uint d = c * 32u + lane;
                float vv = (d < p.head_dim) ? bf16_to_f32(v_ring[kv_base + ulong(d)]) : 0.0f;
                o_loc[c] = o_loc[c] * alpha + w * vv;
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

// Per-sequence SWA circular ring causal GQA prefill/verify (`t_count >= 1`).
// Grid: (num_heads, t_count, 1), Threadgroup: (128, 1, 1).
kernel void paged_gqa_swa_ring_prefill(
    device const ushort* q_buf [[buffer(0)]],
    device const ushort* k_ring [[buffer(1)]],
    device const ushort* v_ring [[buffer(2)]],
    device ushort* out_buf [[buffer(3)]],
    constant MslSdpa2PassParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_q[512];
    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[128];

    uint h = tg_id.x;
    uint t_q = tg_id.y;
    if (h >= p.num_heads || t_q >= p.t_count) {
        return;
    }

    uint gqa_group = p.num_heads / max(p.num_kv_heads, 1u);
    uint kvh = h / max(gqa_group, 1u);
    uint ring_cap = max((p.n_splits > 0u) ? p.n_splits : p.sliding_window, 1u);
    uint win = max(p.sliding_window, 1u);
    uint q_pos = p.pos_start + t_q;
    uint min_pos = (q_pos + 1u > win) ? (q_pos + 1u - win) : 0u;

    ulong q_base = (ulong(t_q) * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim);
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

    for (uint kp = min_pos + simd_id; kp <= q_pos; kp += 4u) {
        uint rp = kp % ring_cap;
        ulong kv_base = (ulong(rp) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim);
        float dot = 0.0f;
        for (uint c = 0u; c < n_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < p.head_dim) {
                float qv = (d < 512u) ? sm_q[d] : bf16_to_f32(q_buf[q_base + ulong(d)]);
                dot = fma(qv, bf16_to_f32(k_ring[kv_base + ulong(d)]), dot);
            }
        }
        float score = simd_sum(dot) * p.scale;
        if (p.softcap > 0.0f) {
            score = tanh_clamped_f32(score / p.softcap) * p.softcap;
        }
        if (isfinite(score)) {
            float new_m = max(m_loc, score);
            float alpha = (l_loc > 0.0f) ? exp(m_loc - new_m) : 0.0f;
            float w = exp(score - new_m);
            m_loc = new_m;
            l_loc = l_loc * alpha + w;
            for (uint c = 0u; c < n_chunks; ++c) {
                uint d = c * 32u + lane;
                float vv = (d < p.head_dim) ? bf16_to_f32(v_ring[kv_base + ulong(d)]) : 0.0f;
                o_loc[c] = o_loc[c] * alpha + w * vv;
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

// Per-sequence SWA circular ring tree-masked GQA verify (`n_nodes <= 16`).
// `ring_cap` is passed at buffer(5).
// Grid: (num_heads, n_nodes, 1), Threadgroup: (128, 1, 1).
kernel void paged_gqa_swa_ring_tree_verify(
    device const ushort* q_buf [[buffer(0)]],
    device const ushort* k_ring [[buffer(1)]],
    device const ushort* v_ring [[buffer(2)]],
    device ushort* out_buf [[buffer(3)]],
    constant MslTreeAttnParams& p [[buffer(4)]],
    constant uint& ring_cap_in [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_q[512];
    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[128];

    uint h = tg_id.x;
    uint t_q = tg_id.y;
    if (h >= p.num_heads || t_q >= p.t_count) {
        return;
    }

    uint gqa_group = p.num_heads / max(p.num_kv_heads, 1u);
    uint kvh = h / max(gqa_group, 1u);
    uint ring_cap = max((ring_cap_in > 0u) ? ring_cap_in : p.sliding_window, 1u);
    uint win = max(p.sliding_window, 1u);
    uint q_depth = (p.tree_depth_packed[t_q >> 2u] >> ((t_q & 3u) * 8u)) & 0xFFu;
    uint q_mask = (p.tree_mask_packed[t_q >> 1u] >> ((t_q & 1u) * 16u)) & 0xFFFFu;
    uint win_end = p.pos_start + q_depth + 1u;
    uint min_pos = (win_end > win) ? (win_end - win) : 0u;
    uint max_kp = p.pos_start + p.t_count;

    ulong q_base = (ulong(t_q) * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim);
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

    for (uint kp = min_pos + simd_id; kp < max_kp; kp += 4u) {
        if (kp >= p.pos_start) {
            uint tree_j = kp - p.pos_start;
            if (tree_j >= 16u || ((q_mask >> tree_j) & 1u) == 0u) {
                continue;
            }
        }
        uint rp = kp % ring_cap;
        ulong kv_base = (ulong(rp) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim);
        float dot = 0.0f;
        for (uint c = 0u; c < n_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < p.head_dim) {
                float qv = (d < 512u) ? sm_q[d] : bf16_to_f32(q_buf[q_base + ulong(d)]);
                dot = fma(qv, bf16_to_f32(k_ring[kv_base + ulong(d)]), dot);
            }
        }
        float score = simd_sum(dot) * p.scale;
        if (p.softcap > 0.0f) {
            score = tanh_clamped_f32(score / p.softcap) * p.softcap;
        }
        if (isfinite(score)) {
            float new_m = max(m_loc, score);
            float alpha = (l_loc > 0.0f) ? exp(m_loc - new_m) : 0.0f;
            float w = exp(score - new_m);
            m_loc = new_m;
            l_loc = l_loc * alpha + w;
            for (uint c = 0u; c < n_chunks; ++c) {
                uint d = c * 32u + lane;
                float vv = (d < p.head_dim) ? bf16_to_f32(v_ring[kv_base + ulong(d)]) : 0.0f;
                o_loc[c] = o_loc[c] * alpha + w * vv;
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

inline void mla_kv_rope_append_impl(
    device const ushort* kv_a,
    device const float* kv_a_norm,
    device const float* inv_freq,
    device ushort* q_rope,
    device ushort* latent_kv,
    constant MslMlaAppendParams& p,
    uint rope_pos,
    uint kv_pos,
    threadgroup float* sm_red,
    threadgroup float* sm_pe,
    uint tid,
    uint t_idx,
    uint simd_id,
    uint lane
) {
    uint stride = p.d_kv_lora + p.d_rope;
    ulong src_base = ulong(t_idx) * ulong(stride);
    ulong dst_base = ulong(kv_pos) * ulong(stride);

    float sq = 0.0f;
    for (uint l = tid; l < p.d_kv_lora; l += 256u) {
        float v = bf16_to_f32(kv_a[src_base + ulong(l)]);
        sq += v * v;
    }
    float tot_sq = block256_sum(sq, tid, simd_id, lane, sm_red);
    float inv = rsqrt(tot_sq / float(max(p.d_kv_lora, 1u)) + p.eps);
    for (uint l = tid; l < p.d_kv_lora; l += 256u) {
        float v = bf16_to_f32(kv_a[src_base + ulong(l)]);
        latent_kv[dst_base + ulong(l)] = f32_to_bf16(v * inv * kv_a_norm[l]);
    }

    uint pe_lim = min(p.d_rope, 256u);
    for (uint d = tid; d < pe_lim; d += 256u) {
        sm_pe[d] = bf16_to_f32(kv_a[src_base + ulong(p.d_kv_lora) + ulong(d)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pairs = min(p.rotary_dim, p.d_rope) >> 1;
    bool neox = p.rope_neox != 0u;
    for (uint i = tid; i < pairs; i += 256u) {
        float angle = float(rope_pos) * inv_freq[i];
        float sn = sin(angle);
        float cs = cos(angle);
        uint idx0 = neox ? i : (2u * i);
        uint idx1 = neox ? (i + pairs) : (2u * i + 1u);
        if (idx1 < pe_lim) {
            float x0 = sm_pe[idx0];
            float x1 = sm_pe[idx1];
            sm_pe[idx0] = x0 * cs - x1 * sn;
            sm_pe[idx1] = x0 * sn + x1 * cs;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = tid; d < pe_lim; d += 256u) {
        latent_kv[dst_base + ulong(p.d_kv_lora) + ulong(d)] = f32_to_bf16(sm_pe[d]);
    }

    for (uint h = 0u; h < p.num_heads; ++h) {
        ulong qr_base = (ulong(t_idx) * ulong(p.num_heads) + ulong(h)) * ulong(p.d_rope);
        for (uint i = tid; i < pairs; i += 256u) {
            float angle = float(rope_pos) * inv_freq[i];
            float sn = sin(angle);
            float cs = cos(angle);
            uint idx0 = neox ? i : (2u * i);
            uint idx1 = neox ? (i + pairs) : (2u * i + 1u);
            float x0 = bf16_to_f32(q_rope[qr_base + ulong(idx0)]);
            float x1 = bf16_to_f32(q_rope[qr_base + ulong(idx1)]);
            q_rope[qr_base + ulong(idx0)] = f32_to_bf16(x0 * cs - x1 * sn);
            q_rope[qr_base + ulong(idx1)] = f32_to_bf16(x0 * sn + x1 * cs);
        }
    }
}

// Fused MLA KV-latent RMSNorm + RoPE (on `k_pe` and all heads of `q_rope`) + latent cache append.
// Writes `[c_kv, k_pe]` into `latent_kv[start_pos + t, 0..d_kv_lora + d_rope]`.
// Grid: (t_count, 1, 1), Threadgroup: (256, 1, 1).
kernel void mla_kv_rope_append_bf16(
    device const ushort* kv_a [[buffer(0)]],
    device const float* kv_a_norm [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    device ushort* q_rope [[buffer(3)]],
    device ushort* latent_kv [[buffer(4)]],
    constant MslMlaAppendParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_red[8];
    threadgroup float sm_pe[256];
    if (t_idx >= p.t_count) {
        return;
    }
    uint pos = p.start_pos + t_idx;
    mla_kv_rope_append_impl(
        kv_a, kv_a_norm, inv_freq, q_rope, latent_kv, p,
        pos, pos, sm_red, sm_pe, tid, t_idx, simd_id, lane
    );
}

// Tree-verify MLA KV-latent RMSNorm + depth-indexed RoPE + latent cache append.
// Grid: (n_nodes, 1, 1), Threadgroup: (256, 1, 1).
kernel void mla_kv_rope_tree_append_bf16(
    device const ushort* kv_a [[buffer(0)]],
    device const float* kv_a_norm [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    device ushort* q_rope [[buffer(3)]],
    device ushort* latent_kv [[buffer(4)]],
    constant MslMlaAppendParams& p [[buffer(5)]],
    constant MslTreeAttnParams& tree_p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_red[8];
    threadgroup float sm_pe[256];
    if (t_idx >= p.t_count) {
        return;
    }
    uint depth = (tree_p.tree_depth_packed[t_idx >> 2u] >> ((t_idx & 3u) * 8u)) & 0xFFu;
    mla_kv_rope_append_impl(
        kv_a, kv_a_norm, inv_freq, q_rope, latent_kv, p,
        p.start_pos + depth, p.start_pos + t_idx, sm_red, sm_pe, tid, t_idx, simd_id, lane
    );
}

// Batched multi-token MLA Q absorption: `q_absorbed[t, h, l] = sum_d q_nope[t, h, d] * w_uk[h, d, l]`.
// Grid: (ceil(d_kv_lora / 128), num_heads, t_count), Threadgroup: (128, 1, 1).
kernel void mla_absorb_q_batch_bf16(
    device const ushort* q_nope [[buffer(0)]],
    device const ushort* w_uk [[buffer(1)]],
    device ushort* q_absorbed [[buffer(2)]],
    constant MslMlaPrefillParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]]
) {
    threadgroup float sm_q[128];
    uint h = tg_id.y;
    uint t_idx = tg_id.z;
    if (h >= p.num_heads || t_idx >= p.t_count) {
        return;
    }
    uint l = tg_id.x * 128u + tid;
    ulong q_base = (ulong(t_idx) * ulong(p.num_heads) + ulong(h)) * ulong(p.d_nope);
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
        q_absorbed[(ulong(t_idx) * ulong(p.num_heads) + ulong(h)) * ulong(p.d_kv_lora) + ulong(l)] =
            f32_to_bf16(acc);
    }
}

inline void mla_latent_prefill_impl(
    device const ushort* q_absorbed,
    device const ushort* q_rope,
    device const ushort* latent_kv,
    device float* out_latent,
    constant MslMlaPrefillParams& p,
    bool is_tree,
    uint tree_mask_q,
    threadgroup float* q_abs_tg,
    threadgroup float* q_pe_tg,
    threadgroup float* tg_reduce,
    threadgroup float* tg_score,
    uint tid,
    uint2 tg_id,
    uint simd_id,
    uint lane
) {
    uint h = tg_id.x;
    uint t_q = tg_id.y;

    ulong q_abs_base = (ulong(t_q) * ulong(p.num_heads) + ulong(h)) * ulong(p.d_kv_lora);
    ulong q_pe_base = (ulong(t_q) * ulong(p.num_heads) + ulong(h)) * ulong(p.d_rope);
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

    uint k_end = is_tree ? (p.start_pos + p.t_count) : (p.start_pos + t_q + 1u);
    for (uint t = 0u; t < k_end; ++t) {
        if (is_tree && t >= p.start_pos) {
            uint tree_j = t - p.start_pos;
            if (tree_j >= 16u || ((tree_mask_q >> tree_j) & 1u) == 0u) {
                continue;
            }
        }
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
                *tg_score = s4;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float score = (*tg_score) * p.scale;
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

// Multi-token causal FlashMLA over cached `[c_kv, k_pe]` (`[start_pos + t_count, d_kv_lora + d_rope]` BF16).
// Grid: (num_heads, t_count, 1), Threadgroup: (128, 1, 1).
kernel void mla_latent_prefill_bf16(
    device const ushort* q_absorbed [[buffer(0)]],
    device const ushort* q_rope [[buffer(1)]],
    device const ushort* latent_kv [[buffer(2)]],
    device float* out_latent [[buffer(3)]],
    constant MslMlaPrefillParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float q_abs_tg[1024];
    threadgroup float q_pe_tg[256];
    threadgroup float tg_reduce[4];
    threadgroup float tg_score;
    if (tg_id.x >= p.num_heads || tg_id.y >= p.t_count) {
        return;
    }
    mla_latent_prefill_impl(
        q_absorbed, q_rope, latent_kv, out_latent, p, false, 0u,
        q_abs_tg, q_pe_tg, tg_reduce, &tg_score, tid, tg_id, simd_id, lane
    );
}

// Tree-masked FlashMLA verification (`n_nodes <= 16`).
// Grid: (num_heads, n_nodes, 1), Threadgroup: (128, 1, 1).
kernel void mla_latent_tree_verify_bf16(
    device const ushort* q_absorbed [[buffer(0)]],
    device const ushort* q_rope [[buffer(1)]],
    device const ushort* latent_kv [[buffer(2)]],
    device float* out_latent [[buffer(3)]],
    constant MslMlaPrefillParams& p [[buffer(4)]],
    constant MslTreeAttnParams& tree_p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float q_abs_tg[1024];
    threadgroup float q_pe_tg[256];
    threadgroup float tg_reduce[4];
    threadgroup float tg_score;
    if (tg_id.x >= p.num_heads || tg_id.y >= p.t_count) {
        return;
    }
    uint t_q = tg_id.y;
    uint tree_mask_q = (tree_p.tree_mask_packed[t_q >> 1u] >> ((t_q & 1u) * 16u)) & 0xFFFFu;
    mla_latent_prefill_impl(
        q_absorbed, q_rope, latent_kv, out_latent, p, true, tree_mask_q,
        q_abs_tg, q_pe_tg, tg_reduce, &tg_score, tid, tg_id, simd_id, lane
    );
}

// Batched multi-token MLA V projection: `out_v[t, h, v] = sum_l w_uv[h, v, l] * out_latent[t, h, l]`.
// Grid: (ceil(d_v / 4), num_heads, t_count), Threadgroup: (128, 1, 1).
kernel void mla_project_v_batch_bf16(
    device const float* out_latent [[buffer(0)]],
    device const ushort* w_uv [[buffer(1)]],
    device ushort* out_v [[buffer(2)]],
    constant MslMlaPrefillParams& p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tg_id.y;
    uint t_idx = tg_id.z;
    uint v = tg_id.x * 4u + simd_id;
    if (h >= p.num_heads || t_idx >= p.t_count || v >= p.d_v) {
        return;
    }

    ulong lat_base = (ulong(t_idx) * ulong(p.num_heads) + ulong(h)) * ulong(p.d_kv_lora);
    ulong w_base = (ulong(h) * ulong(p.d_v) + ulong(v)) * ulong(p.d_kv_lora);
    float acc = 0.0f;
    for (uint l = lane; l < p.d_kv_lora; l += 32u) {
        float w = bf16_to_f32(w_uv[w_base + ulong(l)]);
        acc = fma(w, out_latent[lat_base + ulong(l)], acc);
    }
    float tot = simd_sum(acc);
    if (lane == 0u) {
        out_v[(ulong(t_idx) * ulong(p.num_heads) + ulong(h)) * ulong(p.d_v) + ulong(v)] = f32_to_bf16(tot);
    }
}

// Splits interleaved `[t_count, num_heads, d_nope + d_rope]` Q projection output into
// contiguous `q_nope` (`[t_count, num_heads, d_nope]`) and `q_rope` (`[t_count, num_heads, d_rope]`).
// Grid: (ceil((d_nope + d_rope) / 256), num_heads, t_count), Threadgroup: (256, 1, 1).
kernel void mla_split_q_bf16(
    device const ushort* q_full [[buffer(0)]],
    device ushort* q_nope [[buffer(1)]],
    device ushort* q_rope [[buffer(2)]],
    constant MslMlaPrefillParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]]
) {
    uint h = tg_id.y;
    uint t_idx = tg_id.z;
    uint d = tg_id.x * 256u + tid;
    uint q_dim = p.d_nope + p.d_rope;
    if (h >= p.num_heads || t_idx >= p.t_count || d >= q_dim) {
        return;
    }
    ulong th = ulong(t_idx) * ulong(p.num_heads) + ulong(h);
    ushort val = q_full[th * ulong(q_dim) + ulong(d)];
    if (d < p.d_nope) {
        q_nope[th * ulong(p.d_nope) + ulong(d)] = val;
    } else {
        q_rope[th * ulong(p.d_rope) + ulong(d - p.d_nope)] = val;
    }
}

// Two-pass Split-K FlashMLA stage 1 (`d_kv_lora <= 512`, `d_rope <= 256`).
// `p._pad0` carries `n_splits` (>= 1). Each simdgroup processes one token per step
// with zero threadgroup barriers inside the KV loop.
// Grid: (num_heads, n_splits, 1), Threadgroup: (256, 1, 1).
kernel void mla_latent_decode_splitk_stage1(
    device const ushort* q_absorbed [[buffer(0)]],
    device const ushort* q_rope [[buffer(1)]],
    device const ushort* latent_kv [[buffer(2)]],
    device float* part_o [[buffer(3)]],
    device float* part_m [[buffer(4)]],
    device float* part_l [[buffer(5)]],
    constant MslMlaParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_m[8];
    threadgroup float sm_l[8];
    threadgroup float sm_o[256];

    uint n_splits = max(p._pad0, 1u);
    uint h = tg_id.x;
    uint sp = tg_id.y;
    if (h >= p.num_heads || sp >= n_splits || p.d_kv_lora > 512u || p.d_rope > 256u) {
        return;
    }

    uint per_split = (p.seq_len + n_splits - 1u) / n_splits;
    uint s_lo = min(sp * per_split, p.seq_len);
    uint s_hi = min((sp + 1u) * per_split, p.seq_len);

    ulong q_abs_base = ulong(h) * ulong(p.d_kv_lora);
    ulong q_pe_base = ulong(h) * ulong(p.d_rope);
    uint stride = p.d_kv_lora + p.d_rope;
    uint n_pe_chunks = min((p.d_rope + 31u) >> 5, 8u);

    float q_pe_reg[8];
    for (uint r = 0u; r < n_pe_chunks; ++r) {
        uint d = r * 32u + lane;
        q_pe_reg[r] = (d < p.d_rope) ? bf16_to_f32(q_rope[q_pe_base + ulong(d)]) : 0.0f;
    }

    float m_loc = NEG_INF_SENTINEL;
    float l_loc = 0.0f;
    float scale_s = 0.0f;
    float inv_l = 0.0f;

    bool use_vec4 = ((p.d_kv_lora & 3u) == 0u) && ((p.d_rope & 3u) == 0u);
    if (use_vec4) {
        uint n_v4 = p.d_kv_lora >> 2;
        uint n_v4_chunks = min((n_v4 + 31u) >> 5, 4u);
        float4 q_abs_reg4[4];
        float4 o_loc4[4];
        for (uint c = 0u; c < 4u; ++c) {
            o_loc4[c] = float4(0.0f);
            uint j = c * 32u + lane;
            if (c < n_v4_chunks && j < n_v4) {
                device const ushort4* q4 = (device const ushort4*)(q_absorbed + q_abs_base);
                ushort4 qv = q4[j];
                q_abs_reg4[c] = float4(bf16_to_f32(qv.x), bf16_to_f32(qv.y), bf16_to_f32(qv.z), bf16_to_f32(qv.w));
            } else {
                q_abs_reg4[c] = float4(0.0f);
            }
        }

        for (uint t = s_lo + simd_id; t < s_hi; t += 8u) {
            ulong kv_base = ulong(t) * ulong(stride);
            device const ushort4* kv4 = (device const ushort4*)(latent_kv + kv_base);
            float4 c_reg4[4];
            float acc_dot = 0.0f;
            for (uint c = 0u; c < n_v4_chunks; ++c) {
                uint j = c * 32u + lane;
                if (j < n_v4) {
                    ushort4 cv = kv4[j];
                    float4 cf = float4(bf16_to_f32(cv.x), bf16_to_f32(cv.y), bf16_to_f32(cv.z), bf16_to_f32(cv.w));
                    c_reg4[c] = cf;
                    acc_dot += dot(q_abs_reg4[c], cf);
                } else {
                    c_reg4[c] = float4(0.0f);
                }
            }
            for (uint r = 0u; r < n_pe_chunks; ++r) {
                uint d = r * 32u + lane;
                if (d < p.d_rope) {
                    acc_dot = fma(q_pe_reg[r], bf16_to_f32(latent_kv[kv_base + ulong(p.d_kv_lora) + ulong(d)]), acc_dot);
                }
            }
            float score = simd_sum(acc_dot) * p.scale;
            if (isfinite(score)) {
                float new_m = max(m_loc, score);
                float alpha = (l_loc > 0.0f) ? exp(m_loc - new_m) : 0.0f;
                float w = exp(score - new_m);
                m_loc = new_m;
                l_loc = l_loc * alpha + w;
                for (uint c = 0u; c < n_v4_chunks; ++c) {
                    o_loc4[c] = o_loc4[c] * alpha + w * c_reg4[c];
                }
            }
        }

        if (lane == 0u) {
            sm_m[simd_id] = m_loc;
            sm_l[simd_id] = l_loc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_glob = NEG_INF_SENTINEL;
        for (uint st = 0u; st < 8u; ++st) {
            if (sm_l[st] > 0.0f) {
                m_glob = max(m_glob, sm_m[st]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        scale_s = (l_loc > 0.0f) ? exp(m_loc - m_glob) : 0.0f;
        if (lane == 0u) {
            sm_l[simd_id] = l_loc * scale_s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float l_glob = 0.0f;
        for (uint st = 0u; st < 8u; ++st) {
            l_glob += sm_l[st];
        }
        ulong ml_idx = ulong(h) * ulong(n_splits) + ulong(sp);
        if (tid == 0u) {
            part_m[ml_idx] = (l_glob > 0.0f) ? m_glob : NEG_INF_SENTINEL;
            part_l[ml_idx] = l_glob;
        }
        inv_l = (l_glob > 0.0f && isfinite(l_glob)) ? (1.0f / l_glob) : 0.0f;
        ulong o_base = ml_idx * ulong(p.d_kv_lora);
        for (uint c = 0u; c < n_v4_chunks; ++c) {
            for (uint comp = 0u; comp < 4u; ++comp) {
                float ov = (comp == 0u) ? o_loc4[c].x : ((comp == 1u) ? o_loc4[c].y : ((comp == 2u) ? o_loc4[c].z : o_loc4[c].w));
                sm_o[simd_id * 32u + lane] = ov * scale_s;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_id == 0u) {
                    uint l = (c * 32u + lane) * 4u + comp;
                    if (l < p.d_kv_lora) {
                        float tot_o = 0.0f;
                        for (uint st = 0u; st < 8u; ++st) {
                            tot_o += sm_o[st * 32u + lane];
                        }
                        part_o[o_base + ulong(l)] = tot_o * inv_l;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        uint n_chunks = min((p.d_kv_lora + 31u) >> 5, 16u);
        float q_abs_reg[16];
        float o_loc[16];
        for (uint c = 0u; c < 16u; ++c) {
            o_loc[c] = 0.0f;
            uint l = c * 32u + lane;
            q_abs_reg[c] = (c < n_chunks && l < p.d_kv_lora) ? bf16_to_f32(q_absorbed[q_abs_base + ulong(l)]) : 0.0f;
        }

        for (uint t = s_lo + simd_id; t < s_hi; t += 8u) {
            ulong kv_base = ulong(t) * ulong(stride);
            float c_reg[16];
            float acc_dot = 0.0f;
            for (uint c = 0u; c < n_chunks; ++c) {
                uint l = c * 32u + lane;
                if (l < p.d_kv_lora) {
                    float cv = bf16_to_f32(latent_kv[kv_base + ulong(l)]);
                    c_reg[c] = cv;
                    acc_dot = fma(q_abs_reg[c], cv, acc_dot);
                } else {
                    c_reg[c] = 0.0f;
                }
            }
            for (uint r = 0u; r < n_pe_chunks; ++r) {
                uint d = r * 32u + lane;
                if (d < p.d_rope) {
                    acc_dot = fma(q_pe_reg[r], bf16_to_f32(latent_kv[kv_base + ulong(p.d_kv_lora) + ulong(d)]), acc_dot);
                }
            }
            float score = simd_sum(acc_dot) * p.scale;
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

        if (lane == 0u) {
            sm_m[simd_id] = m_loc;
            sm_l[simd_id] = l_loc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_glob = NEG_INF_SENTINEL;
        for (uint st = 0u; st < 8u; ++st) {
            if (sm_l[st] > 0.0f) {
                m_glob = max(m_glob, sm_m[st]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        scale_s = (l_loc > 0.0f) ? exp(m_loc - m_glob) : 0.0f;
        if (lane == 0u) {
            sm_l[simd_id] = l_loc * scale_s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float l_glob = 0.0f;
        for (uint st = 0u; st < 8u; ++st) {
            l_glob += sm_l[st];
        }
        ulong ml_idx = ulong(h) * ulong(n_splits) + ulong(sp);
        if (tid == 0u) {
            part_m[ml_idx] = (l_glob > 0.0f) ? m_glob : NEG_INF_SENTINEL;
            part_l[ml_idx] = l_glob;
        }
        inv_l = (l_glob > 0.0f && isfinite(l_glob)) ? (1.0f / l_glob) : 0.0f;
        ulong o_base = ml_idx * ulong(p.d_kv_lora);
        for (uint c = 0u; c < n_chunks; ++c) {
            sm_o[simd_id * 32u + lane] = o_loc[c] * scale_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u) {
                uint l = c * 32u + lane;
                if (l < p.d_kv_lora) {
                    float tot_o = 0.0f;
                    for (uint st = 0u; st < 8u; ++st) {
                        tot_o += sm_o[st * 32u + lane];
                    }
                    part_o[o_base + ulong(l)] = tot_o * inv_l;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Two-pass Split-K FlashMLA stage 2 reduction across `n_splits` (`p._pad0`), outputting F32 `out_latent`.
// Grid: (num_heads, 1, 1), Threadgroup: (256, 1, 1).
kernel void mla_latent_decode_splitk_reduce(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device float* out_latent [[buffer(3)]],
    constant MslMlaParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint h [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_m[8];
    threadgroup float sm_l[8];

    uint n_splits = max(p._pad0, 1u);
    if (h >= p.num_heads) {
        return;
    }

    ulong ml_base = ulong(h) * ulong(n_splits);
    float loc_m = NEG_INF_SENTINEL;
    for (uint sp = tid; sp < n_splits; sp += 256u) {
        float lv = part_l[ml_base + ulong(sp)];
        if (lv > 0.0f) {
            loc_m = max(loc_m, part_m[ml_base + ulong(sp)]);
        }
    }
    float wmax = simd_max(loc_m);
    if (lane == 0u) {
        sm_m[simd_id] = wmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_glob = (tid < 8u) ? sm_m[tid] : NEG_INF_SENTINEL;
    if (simd_id == 0u) {
        m_glob = simd_max(m_glob);
        if (tid == 0u) {
            sm_m[0] = m_glob;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m_glob = sm_m[0];

    float loc_l = 0.0f;
    for (uint sp = tid; sp < n_splits; sp += 256u) {
        float lv = part_l[ml_base + ulong(sp)];
        if (lv > 0.0f) {
            loc_l += lv * exp(part_m[ml_base + ulong(sp)] - m_glob);
        }
    }
    float wsum_l = simd_sum(loc_l);
    if (lane == 0u) {
        sm_l[simd_id] = wsum_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float l_glob = (tid < 8u) ? sm_l[tid] : 0.0f;
    if (simd_id == 0u) {
        l_glob = simd_sum(l_glob);
        if (tid == 0u) {
            sm_l[0] = l_glob;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    l_glob = sm_l[0];
    float inv_l = (l_glob > 0.0f && isfinite(l_glob)) ? (1.0f / l_glob) : 0.0f;

    ulong out_base = ulong(h) * ulong(p.d_kv_lora);
    for (uint l = tid; l < p.d_kv_lora; l += 256u) {
        float acc = 0.0f;
        for (uint sp = 0u; sp < n_splits; ++sp) {
            float lv = part_l[ml_base + ulong(sp)];
            if (lv > 0.0f) {
                float w = lv * exp(part_m[ml_base + ulong(sp)] - m_glob);
                ulong o_base = (ml_base + ulong(sp)) * ulong(p.d_kv_lora);
                acc += w * part_o[o_base + ulong(l)];
            }
        }
        out_latent[out_base + ulong(l)] = acc * inv_l;
    }
}

// Two-pass Split-K SWA circular ring GQA decode stage 1 (`t_count = 1`, `head_dim <= 512`).
// Pair with `sdpa_vector_2pass_reduce`. Uses `ushort4` coalesced loads when `head_dim % 4 == 0`.
// Grid: (num_heads, n_splits, 1), Threadgroup: (256, 1, 1).
kernel void paged_gqa_swa_ring_decode_splitk_stage1(
    device const ushort* q_buf [[buffer(0)]],
    device const ushort* k_ring [[buffer(1)]],
    device const ushort* v_ring [[buffer(2)]],
    device float* part_o [[buffer(3)]],
    device float* part_m [[buffer(4)]],
    device float* part_l [[buffer(5)]],
    constant MslSdpa2PassParams& p [[buffer(6)]],
    constant uint& ring_cap_in [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_m[8];
    threadgroup float sm_l[8];
    threadgroup float sm_o[256];

    uint qh = tg_id.x;
    uint sp = tg_id.y;
    if (qh >= p.num_heads || sp >= p.n_splits || p.head_dim > 512u) {
        return;
    }

    uint gqa_group = p.num_heads / max(p.num_kv_heads, 1u);
    uint kvh = qh / max(gqa_group, 1u);
    uint ring_cap = max((ring_cap_in > 0u) ? ring_cap_in : p.sliding_window, 1u);
    uint win = max(p.sliding_window, 1u);
    uint q_pos = p.pos_start;
    uint min_pos = (q_pos + 1u > win) ? (q_pos + 1u - win) : 0u;
    uint k_end = q_pos + 1u;
    uint k_len = (k_end > min_pos) ? (k_end - min_pos) : 0u;
    uint per_split = (k_len + p.n_splits - 1u) / max(p.n_splits, 1u);
    uint s_lo = min_pos + min(sp * per_split, k_len);
    uint s_hi = min_pos + min((sp + 1u) * per_split, k_len);

    ulong q_base = ulong(qh) * ulong(p.head_dim);
    float m_loc = NEG_INF_SENTINEL;
    float l_loc = 0.0f;

    if ((p.head_dim & 3u) == 0u) {
        uint n_v4 = p.head_dim >> 2;
        uint n_v4_chunks = min((n_v4 + 31u) >> 5, 4u);
        float4 q_reg4[4];
        float4 o_loc4[4];
        for (uint c = 0u; c < 4u; ++c) {
            o_loc4[c] = float4(0.0f);
            uint j = c * 32u + lane;
            if (c < n_v4_chunks && j < n_v4) {
                device const ushort4* q4 = (device const ushort4*)(q_buf + q_base);
                ushort4 qv = q4[j];
                q_reg4[c] = float4(bf16_to_f32(qv.x), bf16_to_f32(qv.y), bf16_to_f32(qv.z), bf16_to_f32(qv.w));
            } else {
                q_reg4[c] = float4(0.0f);
            }
        }

        for (uint kp = s_lo + simd_id; kp < s_hi; kp += 8u) {
            uint rp = kp % ring_cap;
            ulong kv_base = (ulong(rp) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim);
            device const ushort4* k4 = (device const ushort4*)(k_ring + kv_base);
            device const ushort4* v4 = (device const ushort4*)(v_ring + kv_base);
            float acc_dot = 0.0f;
            for (uint c = 0u; c < n_v4_chunks; ++c) {
                uint j = c * 32u + lane;
                if (j < n_v4) {
                    ushort4 kv = k4[j];
                    float4 kf = float4(bf16_to_f32(kv.x), bf16_to_f32(kv.y), bf16_to_f32(kv.z), bf16_to_f32(kv.w));
                    acc_dot += dot(q_reg4[c], kf);
                }
            }
            float score = simd_sum(acc_dot) * p.scale;
            if (p.softcap > 0.0f) {
                score = tanh_clamped_f32(score / p.softcap) * p.softcap;
            }
            if (isfinite(score)) {
                float new_m = max(m_loc, score);
                float alpha = (l_loc > 0.0f) ? exp(m_loc - new_m) : 0.0f;
                float w = exp(score - new_m);
                m_loc = new_m;
                l_loc = l_loc * alpha + w;
                for (uint c = 0u; c < n_v4_chunks; ++c) {
                    uint j = c * 32u + lane;
                    float4 vf = float4(0.0f);
                    if (j < n_v4) {
                        ushort4 vv = v4[j];
                        vf = float4(bf16_to_f32(vv.x), bf16_to_f32(vv.y), bf16_to_f32(vv.z), bf16_to_f32(vv.w));
                    }
                    o_loc4[c] = o_loc4[c] * alpha + w * vf;
                }
            }
        }

        if (lane == 0u) {
            sm_m[simd_id] = m_loc;
            sm_l[simd_id] = l_loc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_glob = NEG_INF_SENTINEL;
        for (uint st = 0u; st < 8u; ++st) {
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
        for (uint st = 0u; st < 8u; ++st) {
            l_glob += sm_l[st];
        }
        ulong ml_idx = ulong(qh) * ulong(p.n_splits) + ulong(sp);
        if (tid == 0u) {
            part_m[ml_idx] = (l_glob > 0.0f) ? m_glob : NEG_INF_SENTINEL;
            part_l[ml_idx] = l_glob;
        }
        float inv_l = (l_glob > 0.0f && isfinite(l_glob)) ? (1.0f / l_glob) : 0.0f;
        ulong o_base = ml_idx * ulong(p.head_dim);
        for (uint c = 0u; c < n_v4_chunks; ++c) {
            for (uint comp = 0u; comp < 4u; ++comp) {
                float ov = (comp == 0u) ? o_loc4[c].x : ((comp == 1u) ? o_loc4[c].y : ((comp == 2u) ? o_loc4[c].z : o_loc4[c].w));
                sm_o[simd_id * 32u + lane] = ov * scale_s;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_id == 0u) {
                    uint d = (c * 32u + lane) * 4u + comp;
                    if (d < p.head_dim) {
                        float tot_o = 0.0f;
                        for (uint st = 0u; st < 8u; ++st) {
                            tot_o += sm_o[st * 32u + lane];
                        }
                        part_o[o_base + ulong(d)] = tot_o * inv_l;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        uint n_chunks = min((p.head_dim + 31u) >> 5, 16u);
        float q_reg[16];
        float o_loc[16];
        for (uint c = 0u; c < 16u; ++c) {
            o_loc[c] = 0.0f;
            uint d = c * 32u + lane;
            q_reg[c] = (c < n_chunks && d < p.head_dim) ? bf16_to_f32(q_buf[q_base + ulong(d)]) : 0.0f;
        }

        for (uint kp = s_lo + simd_id; kp < s_hi; kp += 8u) {
            uint rp = kp % ring_cap;
            ulong kv_base = (ulong(rp) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim);
            float acc_dot = 0.0f;
            for (uint c = 0u; c < n_chunks; ++c) {
                uint d = c * 32u + lane;
                if (d < p.head_dim) {
                    acc_dot = fma(q_reg[c], bf16_to_f32(k_ring[kv_base + ulong(d)]), acc_dot);
                }
            }
            float score = simd_sum(acc_dot) * p.scale;
            if (p.softcap > 0.0f) {
                score = tanh_clamped_f32(score / p.softcap) * p.softcap;
            }
            if (isfinite(score)) {
                float new_m = max(m_loc, score);
                float alpha = (l_loc > 0.0f) ? exp(m_loc - new_m) : 0.0f;
                float w = exp(score - new_m);
                m_loc = new_m;
                l_loc = l_loc * alpha + w;
                for (uint c = 0u; c < n_chunks; ++c) {
                    uint d = c * 32u + lane;
                    float vv = (d < p.head_dim) ? bf16_to_f32(v_ring[kv_base + ulong(d)]) : 0.0f;
                    o_loc[c] = o_loc[c] * alpha + w * vv;
                }
            }
        }

        if (lane == 0u) {
            sm_m[simd_id] = m_loc;
            sm_l[simd_id] = l_loc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_glob = NEG_INF_SENTINEL;
        for (uint st = 0u; st < 8u; ++st) {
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
        for (uint st = 0u; st < 8u; ++st) {
            l_glob += sm_l[st];
        }
        ulong ml_idx = ulong(qh) * ulong(p.n_splits) + ulong(sp);
        if (tid == 0u) {
            part_m[ml_idx] = (l_glob > 0.0f) ? m_glob : NEG_INF_SENTINEL;
            part_l[ml_idx] = l_glob;
        }
        float inv_l = (l_glob > 0.0f && isfinite(l_glob)) ? (1.0f / l_glob) : 0.0f;
        ulong o_base = ml_idx * ulong(p.head_dim);
        for (uint c = 0u; c < n_chunks; ++c) {
            sm_o[simd_id * 32u + lane] = o_loc[c] * scale_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u) {
                uint d = c * 32u + lane;
                if (d < p.head_dim) {
                    float tot_o = 0.0f;
                    for (uint st = 0u; st < 8u; ++st) {
                        tot_o += sm_o[st * 32u + lane];
                    }
                    part_o[o_base + ulong(d)] = tot_o * inv_l;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
"#,
    );
    s
}

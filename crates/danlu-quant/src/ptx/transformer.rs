use super::builder::{PtxKernel, PtxModule, PtxReg, PtxTarget, PtxType};

pub fn build_transformer_module(target: PtxTarget) -> String {
    let mut m = PtxModule::new(target);

    m.add_kernel("embed_gather_scaled_bf16", emit_embed_gather_scaled_bf16);
    m.add_kernel("rmsnorm_bf16", emit_rmsnorm_bf16);
    m.add_kernel("residual_add_rmsnorm_bf16", emit_residual_add_rmsnorm_bf16);
    m.add_kernel(
        "post_norm_residual_pre_norm_bf16",
        emit_post_norm_residual_pre_norm_bf16,
    );
    m.add_kernel("qk_norm_rope_paged_kv_append", |k| {
        emit_qk_norm_rope_paged_kv_append_impl(k, false, false);
    });
    m.add_kernel("qk_norm_rope_paged_kv_append_k8v4", |k| {
        emit_qk_norm_rope_paged_kv_append_impl(k, true, false);
    });
    m.add_kernel("qk_norm_rope_paged_kv_append_batch", |k| {
        emit_qk_norm_rope_paged_kv_append_impl(k, false, true);
    });
    m.add_kernel("qk_norm_rope_paged_kv_append_batch_k8v4", |k| {
        emit_qk_norm_rope_paged_kv_append_impl(k, true, true);
    });
    m.add_kernel("paged_gqa_flash_decode_direct", |k| {
        emit_paged_gqa_attn_body(k, GqaMode::DecodeDirect, false);
    });
    m.add_kernel("paged_gqa_flash_decode_direct_k8v4", |k| {
        emit_paged_gqa_attn_body(k, GqaMode::DecodeDirect, true);
    });
    m.add_kernel("paged_gqa_flash_decode_direct_batch", |k| {
        emit_paged_gqa_attn_body(k, GqaMode::DecodeDirectBatch, false);
    });
    m.add_kernel("paged_gqa_flash_decode_direct_batch_k8v4", |k| {
        emit_paged_gqa_attn_body(k, GqaMode::DecodeDirectBatch, true);
    });
    m.add_kernel("paged_gqa_flash_decode_splitk", |k| {
        emit_paged_gqa_attn_body(k, GqaMode::DecodeSplitK, false);
    });
    m.add_kernel("paged_gqa_flash_decode_splitk_k8v4", |k| {
        emit_paged_gqa_attn_body(k, GqaMode::DecodeSplitK, true);
    });
    m.add_kernel("paged_gqa_flash_decode_merge", |k| {
        emit_paged_gqa_flash_decode_merge_impl(k, false);
    });
    m.add_kernel("paged_gqa_flash_decode_merge_k8v4", |k| {
        emit_paged_gqa_flash_decode_merge_impl(k, true);
    });
    m.add_kernel("paged_gqa_prefill_causal", |k| {
        emit_paged_gqa_attn_body(k, GqaMode::PrefillCausal, false);
    });
    m.add_kernel("paged_gqa_prefill_causal_k8v4", |k| {
        emit_paged_gqa_attn_body(k, GqaMode::PrefillCausal, true);
    });
    m.add_kernel("qk_norm_rope_tq_kv_append", emit_qk_norm_rope_tq_kv_append);
    m.add_kernel("paged_gqa_tq_decode_direct", |k| {
        emit_paged_gqa_tq_attn_body(k, false);
    });
    m.add_kernel("paged_gqa_tq_prefill_causal", |k| {
        emit_paged_gqa_tq_attn_body(k, true);
    });
    m.add_kernel("sage2pp_prefill_causal", |k| {
        emit_sage2pp_prefill_causal(k, false);
    });
    m.add_kernel("sage2pp_prefill_causal_k8v4", |k| {
        emit_sage2pp_prefill_causal(k, true);
    });
    m.add_kernel("logit_softcap_f32", emit_logit_softcap_f32);
    m.add_kernel("act_mul_bf16", emit_act_mul_bf16);
    m.add_kernel("mla_split_q_bf16", emit_mla_split_q_bf16);
    m.add_kernel("mla_kv_rope_append_bf16", emit_mla_kv_rope_append_bf16);
    m.add_kernel("mla_absorb_q_bf16", emit_mla_absorb_q_bf16);
    m.add_kernel("mla_latent_decode_bf16", |k| emit_mla_latent_decode_impl(k, false));
    m.add_kernel("mla_latent_decode_ptr_bf16", |k| emit_mla_latent_decode_impl(k, true));
    m.add_kernel("mla_project_v_bf16", emit_mla_project_v_bf16);
    m.add_kernel("quest_update_page_bounds_bf16", emit_quest_update_page_bounds_bf16);
    m.add_kernel("quest_score_pages_bf16", emit_quest_score_pages_bf16);
    m.add_kernel("paged_gqa_quest_decode_bf16", emit_paged_gqa_quest_decode_bf16);

    m.finish()
}

fn emit_block256_sum_reduce(k: &mut PtxKernel, smem: PtxReg, tid: PtxReg, val: PtxReg) -> PtxReg {
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let p_l0 = k.reg(PtxType::Pred);
    let p_w0 = k.reg(PtxType::Pred);
    let p_l8 = k.reg(PtxType::Pred);
    let p_act8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.emit(format!("setp.lt.u32 {p_l8}, {lane}, 8;"));
    k.emit(format!("and.pred {p_act8}, {p_w0}, {p_l8};"));

    let w_sum = k.warp_reduce_sum_f32(val);
    let wp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wp}, {wid}, 4, {smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{wp}], {w_sum};"));
    k.bar_sync();

    let s_in = k.reg(PtxType::F32);
    let lp = k.reg(PtxType::U32);
    k.emit(format!("mov.f32 {s_in}, 0f00000000;"));
    k.emit(format!("mad.lo.u32 {lp}, {lane}, 4, {smem};"));
    k.emit(format!("@{p_act8} ld.shared.f32 {s_in}, [{lp}];"));
    let tot = k.warp_reduce_sum_f32(s_in);
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
    k.emit(format!("@{p_t0} st.shared.f32 [{smem}], {tot};"));
    k.bar_sync();

    let out = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {out}, [{smem}];"));
    out
}

fn emit_block256_rms_inv(
    k: &mut PtxKernel,
    smem: PtxReg,
    tid: PtxReg,
    sq_sum: PtxReg,
    h_dim: PtxReg,
    eps: PtxReg,
) -> PtxReg {
    let tot = emit_block256_sum_reduce(k, smem, tid, sq_sum);
    let hf = k.reg(PtxType::F32);
    let mean = k.reg(PtxType::F32);
    let mean_eps = k.reg(PtxType::F32);
    let inv = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {hf}, {h_dim};"));
    k.emit(format!("div.rn.f32 {mean}, {tot}, {hf};"));
    k.emit(format!("add.f32 {mean_eps}, {mean}, {eps};"));
    k.emit(format!("rsqrt.approx.ftz.f32 {inv}, {mean_eps};"));
    inv
}

/// Gathers `embed_w[tokens[t]] * scale` into BF16 `out[t, 0..h_dim]`.
/// Grid: `(ceil(h_dim / 256), t_count, 1)`, Block: `256`.
fn emit_embed_gather_scaled_bf16(k: &mut PtxKernel) {
    let tokens = k.param_u64("tokens");
    let embed_w = k.param_u64("embed_w");
    let out = k.param_u64("out");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let scale = k.param_f32("scale");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let cid_x = k.ctaid_x();
    let t_idx = k.ctaid_y();
    let d = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {d}, {cid_x}, 256, {tid};"));

    let l_done = k.label("emb_done");
    let p_t = k.reg(PtxType::Pred);
    let p_d = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {h_dim};"));
    k.bra_if(p_d, &l_done);
    k.pdl_wait();

    let tp = k.addr_add_u32_elem(tokens, t_idx, 4);
    let tok = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {tok}, [{tp}];"));

    let row_off = k.reg(PtxType::U64);
    let d64 = k.reg(PtxType::U64);
    let el = k.reg(PtxType::U64);
    let boff = k.reg(PtxType::U64);
    let wp = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_off}, {tok}, {h_dim};"));
    k.emit(format!("cvt.u64.u32 {d64}, {d};"));
    k.emit(format!("add.u64 {el}, {row_off}, {d64};"));
    k.emit(format!("shl.b64 {boff}, {el}, 1;"));
    k.emit(format!("add.u64 {wp}, {embed_w}, {boff};"));

    let w_raw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {w_raw}, [{wp}];"));
    let wf = k.bf16_to_f32(w_raw);
    let scaled = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {scaled}, {wf}, {scale};"));
    let out_bf = k.f32_to_bf16(scaled);

    let o_row = k.reg(PtxType::U64);
    let o_el = k.reg(PtxType::U64);
    let o_b = k.reg(PtxType::U64);
    let op = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {o_row}, {t_idx}, {h_dim};"));
    k.emit(format!("add.u64 {o_el}, {o_row}, {d64};"));
    k.emit(format!("shl.b64 {o_b}, {o_el}, 1;"));
    k.emit(format!("add.u64 {op}, {out}, {o_b};"));
    k.emit(format!("st.global.b16 [{op}], {out_bf};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Computes `out[t, d] = x[t, d] * rsqrt(mean(x[t]^2) + eps) * ((weight ? weight[d] + add_one : 1.0))`.
/// Grid: `(t_count, 1, 1)`, Block: `256`.
fn emit_rmsnorm_bf16(k: &mut PtxKernel) {
    let x = k.param_u64("x");
    let weight = k.param_u64("weight");
    let out = k.param_u64("out");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let eps = k.param_f32("eps");
    let add_one = k.param_f32("add_one");

    k.set_maxntid(256);
    let smem = k.static_smem_u32(32);
    let tid = k.tid_x();
    let t_idx = k.ctaid_x();

    let l_done = k.label("rms_done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);
    k.pdl_wait();

    let row_off = k.reg(PtxType::U64);
    let x_row = k.reg(PtxType::U64);
    let o_row = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_off}, {t_idx}, {h_dim};"));
    k.emit(format!("shl.b64 {row_off}, {row_off}, 1;"));
    k.emit(format!("add.u64 {x_row}, {x}, {row_off};"));
    k.emit(format!("add.u64 {o_row}, {out}, {row_off};"));

    let p_has_w = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_has_w}, {weight}, 0;"));

    // Vectorized 1-pass register-cached fast path when h_dim % 8 == 0 && h_dim <= 4096.
    let h_rem7 = k.reg(PtxType::U32);
    let p_aligned = k.reg(PtxType::Pred);
    let p_le4096 = k.reg(PtxType::Pred);
    let p_fast = k.reg(PtxType::Pred);
    let l_slow = k.label("rms_slow");
    k.emit(format!("and.b32 {h_rem7}, {h_dim}, 7;"));
    k.emit(format!("setp.eq.u32 {p_aligned}, {h_rem7}, 0;"));
    k.emit(format!("setp.le.u32 {p_le4096}, {h_dim}, 4096;"));
    k.emit(format!("and.pred {p_fast}, {p_aligned}, {p_le4096};"));
    k.bra_if_not(p_fast, &l_slow);
    {
        let sq_v = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {sq_v}, 0f00000000;"));
        let d0 = k.reg(PtxType::U32);
        let d1 = k.reg(PtxType::U32);
        let p_act0 = k.reg(PtxType::Pred);
        let p_act1 = k.reg(PtxType::Pred);
        k.emit(format!("shl.b32 {d0}, {tid}, 3;"));
        k.emit(format!("add.u32 {d1}, {d0}, 2048;"));
        k.emit(format!("setp.lt.u32 {p_act0}, {d0}, {h_dim};"));
        k.emit(format!("setp.lt.u32 {p_act1}, {d1}, {h_dim};"));
        let mut x_raw0 = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
        let mut x_raw1 = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
        for r in x_raw0.iter_mut().chain(x_raw1.iter_mut()) {
            *r = k.reg(PtxType::B32);
            k.emit(format!("mov.b32 {r}, 0;"));
        }
        let l_sk0 = k.label("rms_vsk0");
        k.bra_if_not(p_act0, &l_sk0);
        {
            let xp = k.addr_add_u32_elem(x_row, d0, 2);
            let raw = k.ld_global_nc_v4_b32(xp);
            for i in 0..4usize {
                k.emit(format!("mov.b32 {}, {};", x_raw0[i], raw[i]));
                let (a, b) = k.bf16x2_to_f32_pair(raw[i]);
                k.emit(format!("fma.rn.f32 {sq_v}, {a}, {a}, {sq_v};"));
                k.emit(format!("fma.rn.f32 {sq_v}, {b}, {b}, {sq_v};"));
            }
        }
        k.emit_label(&l_sk0);
        let l_sk1 = k.label("rms_vsk1");
        k.bra_if_not(p_act1, &l_sk1);
        {
            let xp = k.addr_add_u32_elem(x_row, d1, 2);
            let raw = k.ld_global_nc_v4_b32(xp);
            for i in 0..4usize {
                k.emit(format!("mov.b32 {}, {};", x_raw1[i], raw[i]));
                let (a, b) = k.bf16x2_to_f32_pair(raw[i]);
                k.emit(format!("fma.rn.f32 {sq_v}, {a}, {a}, {sq_v};"));
                k.emit(format!("fma.rn.f32 {sq_v}, {b}, {b}, {sq_v};"));
            }
        }
        k.emit_label(&l_sk1);
        let inv_v = emit_block256_rms_inv(k, smem, tid, sq_v, h_dim, eps);
        for (idx, (d_cur, p_cur, x_cur)) in
            [(d0, p_act0, &x_raw0), (d1, p_act1, &x_raw1)].into_iter().enumerate()
        {
            let l_skip_w = k.label(&format!("rms_vout_sk{idx}"));
            k.bra_if_not(p_cur, &l_skip_w);
            let mut w_vals = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
            for wv in &mut w_vals {
                *wv = k.reg(PtxType::F32);
                k.emit(format!("mov.f32 {wv}, 0f3f800000;"));
            }
            let l_now = k.label(&format!("rms_vnow{idx}"));
            k.bra_if_not(p_has_w, &l_now);
            {
                let wp0 = k.addr_add_u32_elem(weight, d_cur, 4);
                let d4 = k.reg(PtxType::U32);
                k.emit(format!("add.u32 {d4}, {d_cur}, 4;"));
                let wp1 = k.addr_add_u32_elem(weight, d4, 4);
                k.emit(format!(
                    "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{wp0}];",
                    w_vals[0], w_vals[1], w_vals[2], w_vals[3]
                ));
                k.emit(format!(
                    "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{wp1}];",
                    w_vals[4], w_vals[5], w_vals[6], w_vals[7]
                ));
                for wv in &w_vals {
                    k.emit(format!("add.f32 {wv}, {wv}, {add_one};"));
                }
            }
            k.emit_label(&l_now);
            let mut o_packed = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
            for i in 0..4usize {
                let (x0, x1) = k.bf16x2_to_f32_pair(x_cur[i]);
                let y0 = k.reg(PtxType::F32);
                let y1 = k.reg(PtxType::F32);
                k.emit(format!("mul.f32 {y0}, {x0}, {inv_v};"));
                k.emit(format!("mul.f32 {y1}, {x1}, {inv_v};"));
                k.emit(format!("mul.f32 {y0}, {y0}, {};", w_vals[i * 2]));
                k.emit(format!("mul.f32 {y1}, {y1}, {};", w_vals[i * 2 + 1]));
                o_packed[i] = k.f32_pair_to_bf16x2(y0, y1);
            }
            let op = k.addr_add_u32_elem(o_row, d_cur, 2);
            k.emit(format!(
                "st.global.v4.b32 [{op}], {{{}, {}, {}, {}}};",
                o_packed[0], o_packed[1], o_packed[2], o_packed[3]
            ));
            k.emit_label(&l_skip_w);
        }
        k.bra(&l_done);
    }
    k.emit_label(&l_slow);

    let sq = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sq}, 0f00000000;"));
    let d = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_p1 = k.label("rms_p1");
    let l_p1e = k.label("rms_p1e");
    let p1 = k.reg(PtxType::Pred);
    k.emit_label(&l_p1);
    k.emit(format!("setp.ge.u32 {p1}, {d}, {h_dim};"));
    k.bra_if(p1, &l_p1e);
    let xp = k.addr_add_u32_elem(x_row, d, 2);
    let xr = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {xr}, [{xp}];"));
    let xf = k.bf16_to_f32(xr);
    k.emit(format!("fma.rn.f32 {sq}, {xf}, {xf}, {sq};"));
    k.emit(format!("add.u32 {d}, {d}, 256;"));
    k.bra(&l_p1);
    k.emit_label(&l_p1e);

    let inv = emit_block256_rms_inv(k, smem, tid, sq, h_dim, eps);

    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_p2 = k.label("rms_p2");
    let l_p2e = k.label("rms_p2e");
    let p2 = k.reg(PtxType::Pred);
    k.emit_label(&l_p2);
    k.emit(format!("setp.ge.u32 {p2}, {d}, {h_dim};"));
    k.bra_if(p2, &l_p2e);

    let xp2 = k.addr_add_u32_elem(x_row, d, 2);
    let op2 = k.addr_add_u32_elem(o_row, d, 2);
    let xr2 = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {xr2}, [{xp2}];"));
    let xf2 = k.bf16_to_f32(xr2);

    let w_val = k.reg(PtxType::F32);
    let w_plus = k.reg(PtxType::F32);
    let scale_w = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {w_val}, 0f00000000;"));
    let wp = k.addr_add_u32_elem(weight, d, 4);
    k.emit(format!("@{p_has_w} ld.global.nc.f32 {w_val}, [{wp}];"));
    k.emit(format!("add.f32 {w_plus}, {w_val}, {add_one};"));
    k.emit(format!("selp.f32 {scale_w}, {w_plus}, 0f3f800000, {p_has_w};"));

    let y = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {y}, {xf2}, {inv};"));
    k.emit(format!("mul.f32 {y}, {y}, {scale_w};"));
    let ybf = k.f32_to_bf16(y);
    k.emit(format!("st.global.b16 [{op2}], {ybf};"));
    k.emit(format!("add.u32 {d}, {d}, 256;"));
    k.bra(&l_p2);
    k.emit_label(&l_p2e);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Fuses `residual = (residual + delta) * layer_scalar` and optional `norm_out = rmsnorm(residual, weight)`.
/// When `norm_out == 0`, only updates `residual` in-place.
/// Grid: `(t_count, 1, 1)`, Block: `256`.
fn emit_residual_add_rmsnorm_bf16(k: &mut PtxKernel) {
    let residual = k.param_u64("residual");
    let delta = k.param_u64("delta");
    let weight = k.param_u64("weight");
    let norm_out = k.param_u64("norm_out");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let eps = k.param_f32("eps");
    let add_one = k.param_f32("add_one");
    let layer_scalar = k.param_f32("layer_scalar");

    k.set_maxntid(256);
    let smem = k.static_smem_u32(32);
    let tid = k.tid_x();
    let t_idx = k.ctaid_x();

    let l_done = k.label("rar_done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);
    k.pdl_wait();

    let row_off = k.reg(PtxType::U64);
    let r_row = k.reg(PtxType::U64);
    let d_row = k.reg(PtxType::U64);
    let n_row = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_off}, {t_idx}, {h_dim};"));
    k.emit(format!("shl.b64 {row_off}, {row_off}, 1;"));
    k.emit(format!("add.u64 {r_row}, {residual}, {row_off};"));
    k.emit(format!("add.u64 {d_row}, {delta}, {row_off};"));
    k.emit(format!("add.u64 {n_row}, {norm_out}, {row_off};"));

    let p_do_norm = k.reg(PtxType::Pred);
    let p_has_w = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_do_norm}, {norm_out}, 0;"));
    k.emit(format!("setp.ne.u64 {p_has_w}, {weight}, 0;"));

    // Vectorized 1-pass register-cached fast path when h_dim % 8 == 0 && h_dim <= 4096.
    let h_rem7 = k.reg(PtxType::U32);
    let p_aligned = k.reg(PtxType::Pred);
    let p_le4096 = k.reg(PtxType::Pred);
    let p_fast = k.reg(PtxType::Pred);
    let l_slow = k.label("rar_slow");
    k.emit(format!("and.b32 {h_rem7}, {h_dim}, 7;"));
    k.emit(format!("setp.eq.u32 {p_aligned}, {h_rem7}, 0;"));
    k.emit(format!("setp.le.u32 {p_le4096}, {h_dim}, 4096;"));
    k.emit(format!("and.pred {p_fast}, {p_aligned}, {p_le4096};"));
    k.bra_if_not(p_fast, &l_slow);
    {
        let sq_v = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {sq_v}, 0f00000000;"));
        let d0 = k.reg(PtxType::U32);
        let d1 = k.reg(PtxType::U32);
        let p_act0 = k.reg(PtxType::Pred);
        let p_act1 = k.reg(PtxType::Pred);
        k.emit(format!("shl.b32 {d0}, {tid}, 3;"));
        k.emit(format!("add.u32 {d1}, {d0}, 2048;"));
        k.emit(format!("setp.lt.u32 {p_act0}, {d0}, {h_dim};"));
        k.emit(format!("setp.lt.u32 {p_act1}, {d1}, {h_dim};"));
        let mut r_packed0 = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
        let mut r_packed1 = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
        for r in r_packed0.iter_mut().chain(r_packed1.iter_mut()) {
            *r = k.reg(PtxType::B32);
            k.emit(format!("mov.b32 {r}, 0;"));
        }
        for (idx, (d_cur, p_cur, r_cur)) in [
            (d0, p_act0, &mut r_packed0),
            (d1, p_act1, &mut r_packed1),
        ]
        .into_iter()
        .enumerate()
        {
            let l_sk = k.label(&format!("rar_vsk{idx}"));
            k.bra_if_not(p_cur, &l_sk);
            let rp = k.addr_add_u32_elem(r_row, d_cur, 2);
            let dp = k.addr_add_u32_elem(d_row, d_cur, 2);
            let r_raw = k.ld_global_v4_b32(rp);
            let d_raw = k.ld_global_nc_v4_b32(dp);
            for i in 0..4usize {
                let (r0, r1) = k.bf16x2_to_f32_pair(r_raw[i]);
                let (d0_f, d1_f) = k.bf16x2_to_f32_pair(d_raw[i]);
                let s0 = k.reg(PtxType::F32);
                let s1 = k.reg(PtxType::F32);
                let rn0 = k.reg(PtxType::F32);
                let rn1 = k.reg(PtxType::F32);
                k.emit(format!("add.f32 {s0}, {r0}, {d0_f};"));
                k.emit(format!("add.f32 {s1}, {r1}, {d1_f};"));
                k.emit(format!("mul.f32 {rn0}, {s0}, {layer_scalar};"));
                k.emit(format!("mul.f32 {rn1}, {s1}, {layer_scalar};"));
                let pk = k.f32_pair_to_bf16x2(rn0, rn1);
                k.emit(format!("mov.b32 {}, {pk};", r_cur[i]));
                k.emit(format!("fma.rn.f32 {sq_v}, {rn0}, {rn0}, {sq_v};"));
                k.emit(format!("fma.rn.f32 {sq_v}, {rn1}, {rn1}, {sq_v};"));
            }
            k.emit(format!(
                "st.global.v4.b32 [{rp}], {{{}, {}, {}, {}}};",
                r_cur[0], r_cur[1], r_cur[2], r_cur[3]
            ));
            k.emit_label(&l_sk);
        }
        k.bra_if_not(p_do_norm, &l_done);
        let inv_v = emit_block256_rms_inv(k, smem, tid, sq_v, h_dim, eps);
        for (idx, (d_cur, p_cur, r_cur)) in
            [(d0, p_act0, &r_packed0), (d1, p_act1, &r_packed1)].into_iter().enumerate()
        {
            let l_skip_n = k.label(&format!("rar_vout_sk{idx}"));
            k.bra_if_not(p_cur, &l_skip_n);
            let mut w_vals = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
            for wv in &mut w_vals {
                *wv = k.reg(PtxType::F32);
                k.emit(format!("mov.f32 {wv}, 0f3f800000;"));
            }
            let l_now = k.label(&format!("rar_vnow{idx}"));
            k.bra_if_not(p_has_w, &l_now);
            {
                let wp0 = k.addr_add_u32_elem(weight, d_cur, 4);
                let d4 = k.reg(PtxType::U32);
                k.emit(format!("add.u32 {d4}, {d_cur}, 4;"));
                let wp1 = k.addr_add_u32_elem(weight, d4, 4);
                k.emit(format!(
                    "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{wp0}];",
                    w_vals[0], w_vals[1], w_vals[2], w_vals[3]
                ));
                k.emit(format!(
                    "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{wp1}];",
                    w_vals[4], w_vals[5], w_vals[6], w_vals[7]
                ));
                for wv in &w_vals {
                    k.emit(format!("add.f32 {wv}, {wv}, {add_one};"));
                }
            }
            k.emit_label(&l_now);
            let mut n_packed = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
            for i in 0..4usize {
                let (rf0, rf1) = k.bf16x2_to_f32_pair(r_cur[i]);
                let y0 = k.reg(PtxType::F32);
                let y1 = k.reg(PtxType::F32);
                k.emit(format!("mul.f32 {y0}, {rf0}, {inv_v};"));
                k.emit(format!("mul.f32 {y1}, {rf1}, {inv_v};"));
                k.emit(format!("mul.f32 {y0}, {y0}, {};", w_vals[i * 2]));
                k.emit(format!("mul.f32 {y1}, {y1}, {};", w_vals[i * 2 + 1]));
                n_packed[i] = k.f32_pair_to_bf16x2(y0, y1);
            }
            let np = k.addr_add_u32_elem(n_row, d_cur, 2);
            k.emit(format!(
                "st.global.v4.b32 [{np}], {{{}, {}, {}, {}}};",
                n_packed[0], n_packed[1], n_packed[2], n_packed[3]
            ));
            k.emit_label(&l_skip_n);
        }
        k.bra(&l_done);
    }
    k.emit_label(&l_slow);

    let sq = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sq}, 0f00000000;"));
    let d = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_p1 = k.label("rar_p1");
    let l_p1e = k.label("rar_p1e");
    let p1 = k.reg(PtxType::Pred);
    k.emit_label(&l_p1);
    k.emit(format!("setp.ge.u32 {p1}, {d}, {h_dim};"));
    k.bra_if(p1, &l_p1e);

    let rp = k.addr_add_u32_elem(r_row, d, 2);
    let dp = k.addr_add_u32_elem(d_row, d, 2);
    let r_raw = k.reg(PtxType::U16);
    let d_raw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.u16 {r_raw}, [{rp}];"));
    k.emit(format!("ld.global.nc.u16 {d_raw}, [{dp}];"));
    let rf = k.bf16_to_f32(r_raw);
    let df = k.bf16_to_f32(d_raw);
    let sum = k.reg(PtxType::F32);
    let r_new = k.reg(PtxType::F32);
    k.emit(format!("add.f32 {sum}, {rf}, {df};"));
    k.emit(format!("mul.f32 {r_new}, {sum}, {layer_scalar};"));
    let r_bf = k.f32_to_bf16(r_new);
    k.emit(format!("st.global.b16 [{rp}], {r_bf};"));
    k.emit(format!("fma.rn.f32 {sq}, {r_new}, {r_new}, {sq};"));
    k.emit(format!("add.u32 {d}, {d}, 256;"));
    k.bra(&l_p1);
    k.emit_label(&l_p1e);

    k.bra_if_not(p_do_norm, &l_done);

    let inv = emit_block256_rms_inv(k, smem, tid, sq, h_dim, eps);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_p2 = k.label("rar_p2");
    let l_p2e = k.label("rar_p2e");
    let p2 = k.reg(PtxType::Pred);
    k.emit_label(&l_p2);
    k.emit(format!("setp.ge.u32 {p2}, {d}, {h_dim};"));
    k.bra_if(p2, &l_p2e);

    let rp2 = k.addr_add_u32_elem(r_row, d, 2);
    let np2 = k.addr_add_u32_elem(n_row, d, 2);
    let r_raw2 = k.reg(PtxType::U16);
    k.emit(format!("ld.global.u16 {r_raw2}, [{rp2}];"));
    let rf2 = k.bf16_to_f32(r_raw2);

    let w_val = k.reg(PtxType::F32);
    let w_plus = k.reg(PtxType::F32);
    let scale_w = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {w_val}, 0f00000000;"));
    let wp = k.addr_add_u32_elem(weight, d, 4);
    k.emit(format!("@{p_has_w} ld.global.nc.f32 {w_val}, [{wp}];"));
    k.emit(format!("add.f32 {w_plus}, {w_val}, {add_one};"));
    k.emit(format!("selp.f32 {scale_w}, {w_plus}, 0f3f800000, {p_has_w};"));

    let y = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {y}, {rf2}, {inv};"));
    k.emit(format!("mul.f32 {y}, {y}, {scale_w};"));
    let ybf = k.f32_to_bf16(y);
    k.emit(format!("st.global.b16 [{np2}], {ybf};"));
    k.emit(format!("add.u32 {d}, {d}, 256;"));
    k.bra(&l_p2);
    k.emit_label(&l_p2e);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Fuses 4-norm post-branch RMSNorm + residual addition + optional layer_scalar + next pre-norm:
/// `d_norm = rmsnorm(delta, post_w); residual = (residual + d_norm) * layer_scalar;`
/// and when `next_norm_out != 0`, `next_norm_out = rmsnorm(residual, next_w)`.
/// Grid: `(t_count, 1, 1)`, Block: `256`.
fn emit_post_norm_residual_pre_norm_bf16(k: &mut PtxKernel) {
    let residual = k.param_u64("residual");
    let delta = k.param_u64("delta");
    let post_w = k.param_u64("post_w");
    let next_w = k.param_u64("next_w");
    let next_norm_out = k.param_u64("next_norm_out");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let eps = k.param_f32("eps");
    let add_one = k.param_f32("add_one");
    let layer_scalar = k.param_f32("layer_scalar");

    k.set_maxntid(256);
    let smem = k.static_smem_u32(32);
    let tid = k.tid_x();
    let t_idx = k.ctaid_x();

    let l_done = k.label("pnpn_done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);
    k.pdl_wait();

    let row_off = k.reg(PtxType::U64);
    let r_row = k.reg(PtxType::U64);
    let d_row = k.reg(PtxType::U64);
    let n_row = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_off}, {t_idx}, {h_dim};"));
    k.emit(format!("shl.b64 {row_off}, {row_off}, 1;"));
    k.emit(format!("add.u64 {r_row}, {residual}, {row_off};"));
    k.emit(format!("add.u64 {d_row}, {delta}, {row_off};"));
    k.emit(format!("add.u64 {n_row}, {next_norm_out}, {row_off};"));

    let p_has_pw = k.reg(PtxType::Pred);
    let p_do_next = k.reg(PtxType::Pred);
    let p_has_nw = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_has_pw}, {post_w}, 0;"));
    k.emit(format!("setp.ne.u64 {p_do_next}, {next_norm_out}, 0;"));
    k.emit(format!("setp.ne.u64 {p_has_nw}, {next_w}, 0;"));

    // Pass 1: sum delta^2 -> post_inv.
    let sq_d = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sq_d}, 0f00000000;"));
    let d = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_p1 = k.label("pnpn_p1");
    let l_p1e = k.label("pnpn_p1e");
    let p1 = k.reg(PtxType::Pred);
    k.emit_label(&l_p1);
    k.emit(format!("setp.ge.u32 {p1}, {d}, {h_dim};"));
    k.bra_if(p1, &l_p1e);
    let dp1 = k.addr_add_u32_elem(d_row, d, 2);
    let dr1 = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {dr1}, [{dp1}];"));
    let df1 = k.bf16_to_f32(dr1);
    k.emit(format!("fma.rn.f32 {sq_d}, {df1}, {df1}, {sq_d};"));
    k.emit(format!("add.u32 {d}, {d}, 256;"));
    k.bra(&l_p1);
    k.emit_label(&l_p1e);

    let post_inv = emit_block256_rms_inv(k, smem, tid, sq_d, h_dim, eps);

    // Pass 2: residual = (residual + d_norm) * layer_scalar, accumulating residual^2.
    let sq_r = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sq_r}, 0f00000000;"));
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_p2 = k.label("pnpn_p2");
    let l_p2e = k.label("pnpn_p2e");
    let p2 = k.reg(PtxType::Pred);
    k.emit_label(&l_p2);
    k.emit(format!("setp.ge.u32 {p2}, {d}, {h_dim};"));
    k.bra_if(p2, &l_p2e);

    let rp2 = k.addr_add_u32_elem(r_row, d, 2);
    let dp2 = k.addr_add_u32_elem(d_row, d, 2);
    let rr2 = k.reg(PtxType::U16);
    let dr2 = k.reg(PtxType::U16);
    k.emit(format!("ld.global.u16 {rr2}, [{rp2}];"));
    k.emit(format!("ld.global.nc.u16 {dr2}, [{dp2}];"));
    let rf2 = k.bf16_to_f32(rr2);
    let df2 = k.bf16_to_f32(dr2);

    let pw = k.reg(PtxType::F32);
    let pw_plus = k.reg(PtxType::F32);
    let pw_sc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {pw}, 0f00000000;"));
    let pwp = k.addr_add_u32_elem(post_w, d, 4);
    k.emit(format!("@{p_has_pw} ld.global.nc.f32 {pw}, [{pwp}];"));
    k.emit(format!("add.f32 {pw_plus}, {pw}, {add_one};"));
    k.emit(format!("selp.f32 {pw_sc}, {pw_plus}, 0f3f800000, {p_has_pw};"));

    let d_norm = k.reg(PtxType::F32);
    let added = k.reg(PtxType::F32);
    let r_new = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {d_norm}, {df2}, {post_inv};"));
    k.emit(format!("mul.f32 {d_norm}, {d_norm}, {pw_sc};"));
    k.emit(format!("add.f32 {added}, {rf2}, {d_norm};"));
    k.emit(format!("mul.f32 {r_new}, {added}, {layer_scalar};"));
    let r_bf = k.f32_to_bf16(r_new);
    k.emit(format!("st.global.b16 [{rp2}], {r_bf};"));
    k.emit(format!("fma.rn.f32 {sq_r}, {r_new}, {r_new}, {sq_r};"));
    k.emit(format!("add.u32 {d}, {d}, 256;"));
    k.bra(&l_p2);
    k.emit_label(&l_p2e);

    k.bra_if_not(p_do_next, &l_done);

    // Pass 3: next_norm_out = rmsnorm(residual, next_w).
    let next_inv = emit_block256_rms_inv(k, smem, tid, sq_r, h_dim, eps);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_p3 = k.label("pnpn_p3");
    let l_p3e = k.label("pnpn_p3e");
    let p3 = k.reg(PtxType::Pred);
    k.emit_label(&l_p3);
    k.emit(format!("setp.ge.u32 {p3}, {d}, {h_dim};"));
    k.bra_if(p3, &l_p3e);

    let rp3 = k.addr_add_u32_elem(r_row, d, 2);
    let np3 = k.addr_add_u32_elem(n_row, d, 2);
    let rr3 = k.reg(PtxType::U16);
    k.emit(format!("ld.global.u16 {rr3}, [{rp3}];"));
    let rf3 = k.bf16_to_f32(rr3);

    let nw = k.reg(PtxType::F32);
    let nw_plus = k.reg(PtxType::F32);
    let nw_sc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {nw}, 0f00000000;"));
    let nwp = k.addr_add_u32_elem(next_w, d, 4);
    k.emit(format!("@{p_has_nw} ld.global.nc.f32 {nw}, [{nwp}];"));
    k.emit(format!("add.f32 {nw_plus}, {nw}, {add_one};"));
    k.emit(format!("selp.f32 {nw_sc}, {nw_plus}, 0f3f800000, {p_has_nw};"));

    let y = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {y}, {rf3}, {next_inv};"));
    k.emit(format!("mul.f32 {y}, {y}, {nw_sc};"));
    let ybf = k.f32_to_bf16(y);
    k.emit(format!("st.global.b16 [{np3}], {ybf};"));
    k.emit(format!("add.u32 {d}, {d}, 256;"));
    k.bra(&l_p3);
    k.emit_label(&l_p3e);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Fuses QKV bias + per-head Q/K RMSNorm + weightless V RMSNorm + `k_eq_v` + NeoX/interleaved/proportional RoPE + paged KV append.
/// `flags`: bit 0 = neox_rope, bit 1 = v_norm, bit 2 = k_eq_v, bit 3 = proportional_rope.
/// Grid: `(num_heads + 2 * num_kv_heads, t_count, 1)`, Block: `128`, Static SMEM: `4096 B`.
/// In-place orthonormal 128-point Walsh-Hadamard transform (`H_128`, self-inverse) across a 128-thread CTA.
/// Uses 5 warp-butterfly shuffles (`stride = 1..16`) + 2 shared-memory butterfly stages (`stride = 32, 64`).
/// `smem` must have at least 512 bytes (128 f32s) available.
fn emit_block128_fwht_f32(k: &mut PtxKernel, smem: PtxReg, tid: PtxReg, val: PtxReg) -> PtxReg {
    let cur = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {cur}, {val};"));

    for stride in [1u32, 2, 4, 8, 16] {
        let peer = k.reg(PtxType::F32);
        let bit = k.reg(PtxType::U32);
        let p_hi = k.reg(PtxType::Pred);
        let sum = k.reg(PtxType::F32);
        let diff = k.reg(PtxType::F32);
        k.emit(format!(
            "shfl.sync.bfly.b32 {peer}, {cur}, {stride}, 31, 0xffffffff;"
        ));
        k.emit(format!("and.b32 {bit}, {tid}, {stride};"));
        k.emit(format!("setp.ne.u32 {p_hi}, {bit}, 0;"));
        k.emit(format!("add.f32 {sum}, {cur}, {peer};"));
        k.emit(format!("sub.f32 {diff}, {peer}, {cur};"));
        k.emit(format!("selp.f32 {cur}, {diff}, {sum}, {p_hi};"));
    }

    for stride in [32u32, 64] {
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {tid}, 4, {smem};"));
        k.emit(format!("st.shared.f32 [{sp}], {cur};"));
        k.bar_sync();

        let peer_idx = k.reg(PtxType::U32);
        let pp = k.reg(PtxType::U32);
        let peer = k.reg(PtxType::F32);
        let bit = k.reg(PtxType::U32);
        let p_hi = k.reg(PtxType::Pred);
        let sum = k.reg(PtxType::F32);
        let diff = k.reg(PtxType::F32);
        k.emit(format!("xor.b32 {peer_idx}, {tid}, {stride};"));
        k.emit(format!("mad.lo.u32 {pp}, {peer_idx}, 4, {smem};"));
        k.emit(format!("ld.shared.f32 {peer}, [{pp}];"));
        k.emit(format!("and.b32 {bit}, {tid}, {stride};"));
        k.emit(format!("setp.ne.u32 {p_hi}, {bit}, 0;"));
        k.emit(format!("add.f32 {sum}, {cur}, {peer};"));
        k.emit(format!("sub.f32 {diff}, {peer}, {cur};"));
        k.emit(format!("selp.f32 {cur}, {diff}, {sum}, {p_hi};"));
        k.bar_sync();
    }

    // Orthonormal scale: 1 / sqrt(128) = 0.08838834764831845 (0x3db504f3).
    k.emit(format!("mul.f32 {cur}, {cur}, 0f3db504f3;"));
    cur
}

fn emit_block128_max_reduce(k: &mut PtxKernel, red_smem: PtxReg, tid: PtxReg, val: PtxReg) -> PtxReg {
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let w_max = k.warp_reduce_max_f32(val);
    let wp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wp}, {wid}, 4, {red_smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{wp}], {w_max};"));
    k.bar_sync();
    let m0 = k.reg(PtxType::F32);
    let m1 = k.reg(PtxType::F32);
    let m2 = k.reg(PtxType::F32);
    let m3 = k.reg(PtxType::F32);
    k.emit(format!(
        "ld.shared.v4.f32 {{{m0}, {m1}, {m2}, {m3}}}, [{red_smem}];"
    ));
    k.emit(format!("max.f32 {m0}, {m0}, {m1};"));
    k.emit(format!("max.f32 {m2}, {m2}, {m3};"));
    k.emit(format!("max.f32 {m0}, {m0}, {m2};"));
    m0
}

fn emit_qk_norm_rope_paged_kv_append_impl(k: &mut PtxKernel, k8v4: bool, batched: bool) {
    let q_buf = k.param_u64("q_buf");
    let k_in = k.param_u64("k_in");
    let v_in = k.param_u64("v_in");
    let q_bias = k.param_u64("q_bias");
    let k_bias = k.param_u64("k_bias");
    let v_bias = k.param_u64("v_bias");
    let q_norm_w = k.param_u64("q_norm_w");
    let k_norm_w = k.param_u64("k_norm_w");
    let inv_freq = k.param_u64("inv_freq");
    let k_pool = k.param_u64("k_pool");
    let v_pool = k.param_u64("v_pool");
    let k_scales_p = k8v4.then(|| k.param_u64("k_scales"));
    let v_scales_p = k8v4.then(|| k.param_u64("v_scales"));
    let page_table = k.param_u64("page_table");
    let (pos_ptr_p, pos_imm_p, slot_ids_ptr_p, pos_ids_ptr_p, max_pages_per_slot_p) = if batched {
        let slot_ids_ptr = k.param_u64("slot_ids_ptr");
        let pos_ids_ptr = k.param_u64("pos_ids_ptr");
        let max_pages_per_slot = k.param_u32("max_pages_per_slot");
        (
            None,
            None,
            Some(slot_ids_ptr),
            Some(pos_ids_ptr),
            Some(max_pages_per_slot),
        )
    } else {
        (
            Some(k.param_u64("pos_ptr")),
            Some(k.param_u32("pos_imm")),
            None,
            None,
            None,
        )
    };
    let t_count = k.param_u32("t_count");
    let num_heads = k.param_u32("num_heads");
    let num_kv_heads = k.param_u32("num_kv_heads");
    let head_dim = k.param_u32("head_dim");
    let rotary_dim = k.param_u32("rotary_dim");
    let eps = k.param_f32("eps");
    let add_one = k.param_f32("add_one");
    let flags = k.param_u32("flags");

    k.set_maxntid(128);
    // SMEM: 2048 B head buffer (512 f32) + 2048 B scratch (16 B used for 4 warps).
    let smem = k.static_smem_u32(4096);
    let red_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {red_smem}, {smem}, 2048;"));

    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let blk = k.ctaid_x();
    let t_idx = k.ctaid_y();

    let total_blks = k.reg(PtxType::U32);
    let two_kv = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {two_kv}, {num_kv_heads}, 1;"));
    k.emit(format!("add.u32 {total_blks}, {num_heads}, {two_kv};"));

    let l_done = k.label("qk_done");
    let p_t = k.reg(PtxType::Pred);
    let p_b = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);
    k.emit(format!("setp.ge.u32 {p_b}, {blk}, {total_blks};"));
    k.bra_if(p_b, &l_done);
    k.pdl_wait();

    let p_l0 = k.reg(PtxType::Pred);
    let p_t0 = k.reg(PtxType::Pred);
    let p_w0 = k.reg(PtxType::Pred);
    let p_l4 = k.reg(PtxType::Pred);
    let p_act4 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.emit(format!("setp.lt.u32 {p_l4}, {lane}, 4;"));
    k.emit(format!("and.pred {p_act4}, {p_w0}, {p_l4};"));

    let (pos, slot_p) = if batched {
        let slot_ptr = k.addr_add_u32_elem(slot_ids_ptr_p.expect("slot_ids_ptr"), t_idx, 4);
        let pos_p = k.addr_add_u32_elem(pos_ids_ptr_p.expect("pos_ids_ptr"), t_idx, 4);
        let slot = k.reg(PtxType::U32);
        let pos = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u32 {slot}, [{slot_ptr}];"));
        k.emit(format!("ld.global.nc.u32 {pos}, [{pos_p}];"));
        (pos, Some(slot))
    } else {
        let pos_ptr = pos_ptr_p.expect("pos_ptr");
        let pos_imm = pos_imm_p.expect("pos_imm");
        let p_pos_ptr = k.reg(PtxType::Pred);
        let base_pos = k.reg(PtxType::U32);
        let pos = k.reg(PtxType::U32);
        k.emit(format!("setp.ne.u64 {p_pos_ptr}, {pos_ptr}, 0;"));
        k.emit(format!("mov.u32 {base_pos}, {pos_imm};"));
        k.emit(format!("@{p_pos_ptr} ld.global.nc.u32 {base_pos}, [{pos_ptr}];"));
        k.emit(format!("add.u32 {pos}, {base_pos}, {t_idx};"));
        (pos, None)
    };

    let b0 = k.reg(PtxType::U32);
    let b1 = k.reg(PtxType::U32);
    let b2 = k.reg(PtxType::U32);
    let b3 = k.reg(PtxType::U32);
    let p_neox = k.reg(PtxType::Pred);
    let p_vnorm = k.reg(PtxType::Pred);
    let p_keqv = k.reg(PtxType::Pred);
    let p_prop = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {b0}, {flags}, 1;"));
    k.emit(format!("and.b32 {b1}, {flags}, 2;"));
    k.emit(format!("and.b32 {b2}, {flags}, 4;"));
    k.emit(format!("and.b32 {b3}, {flags}, 8;"));
    k.emit(format!("setp.ne.u32 {p_neox}, {b0}, 0;"));
    k.emit(format!("setp.ne.u32 {p_vnorm}, {b1}, 0;"));
    k.emit(format!("setp.ne.u32 {p_keqv}, {b2}, 0;"));
    k.emit(format!("setp.ne.u32 {p_prop}, {b3}, 0;"));

    let cut_k = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {cut_k}, {num_heads}, {num_kv_heads};"));
    let p_is_q = k.reg(PtxType::Pred);
    let p_is_qk = k.reg(PtxType::Pred);
    let p_is_v = k.reg(PtxType::Pred);
    let p_is_k = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_is_q}, {blk}, {num_heads};"));
    k.emit(format!("setp.lt.u32 {p_is_qk}, {blk}, {cut_k};"));
    k.emit(format!("setp.ge.u32 {p_is_v}, {blk}, {cut_k};"));
    let not_q = k.reg(PtxType::Pred);
    k.emit(format!("not.pred {not_q}, {p_is_q};"));
    k.emit(format!("and.pred {p_is_k}, {p_is_qk}, {not_q};"));

    // Head index within group: Q -> blk, K -> blk - num_heads, V -> blk - cut_k.
    let kh_k = k.reg(PtxType::U32);
    let kh_v = k.reg(PtxType::U32);
    let kh = k.reg(PtxType::U32);
    let h_idx = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {kh_k}, {blk}, {num_heads};"));
    k.emit(format!("sub.u32 {kh_v}, {blk}, {cut_k};"));
    k.emit(format!("selp.u32 {kh}, {kh_v}, {kh_k}, {p_is_v};"));
    k.emit(format!("selp.u32 {h_idx}, {blk}, {kh}, {p_is_q};"));

    // Select source vector base, bias base, and norm params uniformly across CTA.
    let n_heads_sel = k.reg(PtxType::U32);
    let p_use_v_src = k.reg(PtxType::Pred);
    let not_keqv = k.reg(PtxType::Pred);
    k.emit(format!("not.pred {not_keqv}, {p_keqv};"));
    k.emit(format!("and.pred {p_use_v_src}, {p_is_v}, {not_keqv};"));
    k.emit(format!("selp.u32 {n_heads_sel}, {num_heads}, {num_kv_heads}, {p_is_q};"));

    let t_h_off = k.reg(PtxType::U64);
    let h64 = k.reg(PtxType::U64);
    let hd64 = k.reg(PtxType::U64);
    let src_el = k.reg(PtxType::U64);
    let src_boff = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {t_h_off}, {t_idx}, {n_heads_sel};"));
    k.emit(format!("cvt.u64.u32 {h64}, {h_idx};"));
    k.emit(format!("add.u64 {t_h_off}, {t_h_off}, {h64};"));
    k.emit(format!("cvt.u64.u32 {hd64}, {head_dim};"));
    k.emit(format!("mul.lo.u64 {src_el}, {t_h_off}, {hd64};"));
    k.emit(format!("shl.b64 {src_boff}, {src_el}, 1;"));

    let src_base0 = k.reg(PtxType::U64);
    let src_base = k.reg(PtxType::U64);
    k.emit(format!("selp.u64 {src_base0}, {q_buf}, {k_in}, {p_is_q};"));
    k.emit(format!("selp.u64 {src_base0}, {v_in}, {src_base0}, {p_use_v_src};"));
    k.emit(format!("add.u64 {src_base}, {src_base0}, {src_boff};"));

    let bias_base0 = k.reg(PtxType::U64);
    let bias_off = k.reg(PtxType::U64);
    let bias_base = k.reg(PtxType::U64);
    let p_has_bias = k.reg(PtxType::Pred);
    k.emit(format!("selp.u64 {bias_base0}, {q_bias}, {k_bias}, {p_is_q};"));
    k.emit(format!("selp.u64 {bias_base0}, {v_bias}, {bias_base0}, {p_use_v_src};"));
    k.emit(format!("setp.ne.u64 {p_has_bias}, {bias_base0}, 0;"));
    k.emit(format!("mul.wide.u32 {bias_off}, {h_idx}, {head_dim};"));
    k.emit(format!("shl.b64 {bias_off}, {bias_off}, 2;"));
    k.emit(format!("add.u64 {bias_base}, {bias_base0}, {bias_off};"));

    let norm_w_base = k.reg(PtxType::U64);
    let p_has_norm_w = k.reg(PtxType::Pred);
    let p_apply_norm = k.reg(PtxType::Pred);
    let p_use_vnorm_only = k.reg(PtxType::Pred);
    k.emit(format!("selp.u64 {norm_w_base}, {q_norm_w}, {k_norm_w}, {p_is_q};"));
    k.emit(format!("selp.u64 {norm_w_base}, 0, {norm_w_base}, {p_is_v};"));
    k.emit(format!("setp.ne.u64 {p_has_norm_w}, {norm_w_base}, 0;"));
    k.emit(format!("and.pred {p_use_vnorm_only}, {p_is_v}, {p_vnorm};"));
    k.emit(format!("or.pred {p_apply_norm}, {p_has_norm_w}, {p_use_vnorm_only};"));

    // Load head vector + optional bias into SMEM and compute sq = sum(val^2).
    let sq = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sq}, 0f00000000;"));
    let d = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_ld = k.label("qk_ld");
    let l_lde = k.label("qk_lde");
    let p_ld = k.reg(PtxType::Pred);
    k.emit_label(&l_ld);
    k.emit(format!("setp.ge.u32 {p_ld}, {d}, {head_dim};"));
    k.bra_if(p_ld, &l_lde);

    let sp_in = k.addr_add_u32_elem(src_base, d, 2);
    let raw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {raw}, [{sp_in}];"));
    let val = k.bf16_to_f32(raw);

    let bval = k.reg(PtxType::F32);
    let v_sum = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {bval}, 0f00000000;"));
    let bp = k.addr_add_u32_elem(bias_base, d, 4);
    k.emit(format!("@{p_has_bias} ld.global.nc.f32 {bval}, [{bp}];"));
    k.emit(format!("add.f32 {v_sum}, {val}, {bval};"));

    let sm_p = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sm_p}, {d}, 4, {smem};"));
    k.emit(format!("st.shared.f32 [{sm_p}], {v_sum};"));
    k.emit(format!("fma.rn.f32 {sq}, {v_sum}, {v_sum}, {sq};"));
    k.emit(format!("add.u32 {d}, {d}, 128;"));
    k.bra(&l_ld);
    k.emit_label(&l_lde);
    k.bar_sync();

    // Optional RMSNorm step (4 warps reduce `sq`).
    let l_after_norm = k.label("qk_after_norm");
    k.bra_if_not(p_apply_norm, &l_after_norm);
    {
        let w_sum = k.warp_reduce_sum_f32(sq);
        let wp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {wp}, {wid}, 4, {red_smem};"));
        k.emit(format!("@{p_l0} st.shared.f32 [{wp}], {w_sum};"));
        k.bar_sync();

        let s_in = k.reg(PtxType::F32);
        let lp = k.reg(PtxType::U32);
        k.emit(format!("mov.f32 {s_in}, 0f00000000;"));
        k.emit(format!("mad.lo.u32 {lp}, {lane}, 4, {red_smem};"));
        k.emit(format!("@{p_act4} ld.shared.f32 {s_in}, [{lp}];"));
        let tot = k.warp_reduce_sum_f32(s_in);
        k.emit(format!("@{p_t0} st.shared.f32 [{red_smem}], {tot};"));
        k.bar_sync();

        let tot_b = k.reg(PtxType::F32);
        let hf = k.reg(PtxType::F32);
        let mean = k.reg(PtxType::F32);
        let mean_eps = k.reg(PtxType::F32);
        let inv = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {tot_b}, [{red_smem}];"));
        k.emit(format!("cvt.rn.f32.u32 {hf}, {head_dim};"));
        k.emit(format!("div.rn.f32 {mean}, {tot_b}, {hf};"));
        k.emit(format!("add.f32 {mean_eps}, {mean}, {eps};"));
        k.emit(format!("rsqrt.approx.ftz.f32 {inv}, {mean_eps};"));

        k.emit(format!("mov.u32 {d}, {tid};"));
        let l_nrm = k.label("qk_nrm");
        let l_nrme = k.label("qk_nrme");
        let p_nrm = k.reg(PtxType::Pred);
        k.emit_label(&l_nrm);
        k.emit(format!("setp.ge.u32 {p_nrm}, {d}, {head_dim};"));
        k.bra_if(p_nrm, &l_nrme);

        let sm_p = k.reg(PtxType::U32);
        let x_cur = k.reg(PtxType::F32);
        k.emit(format!("mad.lo.u32 {sm_p}, {d}, 4, {smem};"));
        k.emit(format!("ld.shared.f32 {x_cur}, [{sm_p}];"));

        let w_val = k.reg(PtxType::F32);
        let w_plus = k.reg(PtxType::F32);
        let w_sc = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {w_val}, 0f00000000;"));
        let nwp = k.addr_add_u32_elem(norm_w_base, d, 4);
        k.emit(format!("@{p_has_norm_w} ld.global.nc.f32 {w_val}, [{nwp}];"));
        k.emit(format!("add.f32 {w_plus}, {w_val}, {add_one};"));
        k.emit(format!("selp.f32 {w_sc}, {w_plus}, 0f3f800000, {p_has_norm_w};"));

        let x_out = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {x_out}, {x_cur}, {inv};"));
        k.emit(format!("mul.f32 {x_out}, {x_out}, {w_sc};"));
        k.emit(format!("st.shared.f32 [{sm_p}], {x_out};"));
        k.emit(format!("add.u32 {d}, {d}, 128;"));
        k.bra(&l_nrm);
        k.emit_label(&l_nrme);
        k.bar_sync();
    }
    k.emit_label(&l_after_norm);

    // RoPE step for Q and K heads (V skips RoPE).
    let l_after_rope = k.label("qk_after_rope");
    k.bra_if(p_is_v, &l_after_rope);
    {
        let half_d = k.reg(PtxType::U32);
        let pairs = k.reg(PtxType::U32);
        let pos_f = k.reg(PtxType::F32);
        k.emit(format!("shr.u32 {half_d}, {head_dim}, 1;"));
        k.emit(format!("shr.u32 {pairs}, {rotary_dim}, 1;"));
        k.emit(format!("min.u32 {pairs}, {pairs}, {half_d};"));
        k.emit(format!("cvt.rn.f32.u32 {pos_f}, {pos};"));

        let stride_neox = k.reg(PtxType::U32);
        k.emit(format!("selp.u32 {stride_neox}, {half_d}, {pairs}, {p_prop};"));

        let i = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {i}, {tid};"));
        let l_rp = k.label("qk_rp");
        let l_rpe = k.label("qk_rpe");
        let p_rp = k.reg(PtxType::Pred);
        k.emit_label(&l_rp);
        k.emit(format!("setp.ge.u32 {p_rp}, {i}, {pairs};"));
        k.bra_if(p_rp, &l_rpe);

        let ifp = k.addr_add_u32_elem(inv_freq, i, 4);
        let freq = k.reg(PtxType::F32);
        let angle = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {freq}, [{ifp}];"));
        k.emit(format!("mul.f32 {angle}, {pos_f}, {freq};"));
        let (sin_v, cos_v) = k.sin_cos_f32(angle);

        let i2 = k.reg(PtxType::U32);
        let i2p1 = k.reg(PtxType::U32);
        let n_idx1 = k.reg(PtxType::U32);
        let idx0 = k.reg(PtxType::U32);
        let idx1 = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {i2}, {i}, 1;"));
        k.emit(format!("add.u32 {i2p1}, {i2}, 1;"));
        k.emit(format!("add.u32 {n_idx1}, {i}, {stride_neox};"));
        k.emit(format!("selp.u32 {idx0}, {i}, {i2}, {p_neox};"));
        k.emit(format!("selp.u32 {idx1}, {n_idx1}, {i2p1}, {p_neox};"));

        let p0 = k.reg(PtxType::U32);
        let p1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {p0}, {idx0}, 4, {smem};"));
        k.emit(format!("mad.lo.u32 {p1}, {idx1}, 4, {smem};"));
        let x0 = k.reg(PtxType::F32);
        let x1 = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {x0}, [{p0}];"));
        k.emit(format!("ld.shared.f32 {x1}, [{p1}];"));

        let x0_c = k.reg(PtxType::F32);
        let x0_s = k.reg(PtxType::F32);
        let n_x1s = k.reg(PtxType::F32);
        let y0 = k.reg(PtxType::F32);
        let y1 = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {x0_c}, {x0}, {cos_v};"));
        k.emit(format!("mul.f32 {n_x1s}, {x1}, {sin_v};"));
        k.emit(format!("sub.f32 {y0}, {x0_c}, {n_x1s};"));
        k.emit(format!("mul.f32 {x0_s}, {x0}, {sin_v};"));
        k.emit(format!("fma.rn.f32 {y1}, {x1}, {cos_v}, {x0_s};"));
        k.emit(format!("st.shared.f32 [{p0}], {y0};"));
        k.emit(format!("st.shared.f32 [{p1}], {y1};"));

        k.emit(format!("add.u32 {i}, {i}, 128;"));
        k.bra(&l_rp);
        k.emit_label(&l_rpe);
        k.bar_sync();
    }
    k.emit_label(&l_after_rope);

    // Destination base address: q_buf for Q, paged pool for K/V.
    let page_idx = k.reg(PtxType::U32);
    let slot_in_page = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {page_idx}, {pos}, 6;"));
    k.emit(format!("and.b32 {slot_in_page}, {pos}, 63;"));
    let ptp = if let Some(slot) = slot_p {
        let max_pages = max_pages_per_slot_p.expect("max_pages_per_slot");
        let slot_base = k.reg(PtxType::U64);
        let pg64 = k.reg(PtxType::U64);
        let pt_el = k.reg(PtxType::U64);
        let pt_boff = k.reg(PtxType::U64);
        let ptr = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {slot_base}, {slot}, {max_pages};"));
        k.emit(format!("cvt.u64.u32 {pg64}, {page_idx};"));
        k.emit(format!("add.u64 {pt_el}, {slot_base}, {pg64};"));
        k.emit(format!("shl.b64 {pt_boff}, {pt_el}, 2;"));
        k.emit(format!("add.u64 {ptr}, {page_table}, {pt_boff};"));
        ptr
    } else {
        k.addr_add_u32_elem(page_table, page_idx, 4)
    };
    let phys_page = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {phys_page}, [{ptp}];"));

    let kv_page_head = k.reg(PtxType::U64);
    let kv_slots = k.reg(PtxType::U64);
    let sp64 = k.reg(PtxType::U64);
    let kv_row = k.reg(PtxType::U64);
    let kv_el = k.reg(PtxType::U64);
    let kv_boff = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {kv_page_head}, {phys_page}, {num_kv_heads};"));
    k.emit(format!("add.u64 {kv_page_head}, {kv_page_head}, {h64};"));
    k.emit(format!("shl.b64 {kv_slots}, {kv_page_head}, 6;"));
    k.emit(format!("cvt.u64.u32 {sp64}, {slot_in_page};"));
    k.emit(format!("add.u64 {kv_row}, {kv_slots}, {sp64};"));
    k.emit(format!("mul.lo.u64 {kv_el}, {kv_row}, {hd64};"));
    k.emit(format!("shl.b64 {kv_boff}, {kv_el}, 1;"));

    if k8v4 {
        // K8/V4-Hadamard paged KV append for head_dim == 128:
        // Q writes BF16 to q_buf; K quantizes to symmetric i8 + f32 scale; V applies H_128 then packs biased i4 + f32 scale.
        let l_kv_store = k.label("qk_k8v4_kv");
        k.bra_if_not(p_is_q, &l_kv_store);
        {
            let dst_q = k.reg(PtxType::U64);
            k.emit(format!("add.u64 {dst_q}, {q_buf}, {src_boff};"));
            let sm_p = k.reg(PtxType::U32);
            let v_f = k.reg(PtxType::F32);
            k.emit(format!("mad.lo.u32 {sm_p}, {tid}, 4, {smem};"));
            k.emit(format!("ld.shared.f32 {v_f}, [{sm_p}];"));
            let v_bf = k.f32_to_bf16(v_f);
            let dp = k.addr_add_u32_elem(dst_q, tid, 2);
            k.emit(format!("st.global.b16 [{dp}], {v_bf};"));
            k.bra(&l_done);
        }
        k.emit_label(&l_kv_store);

        let sm_p = k.reg(PtxType::U32);
        let v_f = k.reg(PtxType::F32);
        k.emit(format!("mad.lo.u32 {sm_p}, {tid}, 4, {smem};"));
        k.emit(format!("ld.shared.f32 {v_f}, [{sm_p}];"));

        let l_v_store = k.label("qk_k8v4_v");
        k.bra_if_not(p_is_k, &l_v_store);
        {
            // Symmetric INT8 key quantization: scale = max(absmax / 127.0, 1e-8).
            let av = k.reg(PtxType::F32);
            k.emit(format!("abs.f32 {av}, {v_f};"));
            let amax = emit_block128_max_reduce(k, red_smem, tid, av);
            let k_sc_raw = k.reg(PtxType::F32);
            let k_sc = k.reg(PtxType::F32);
            let inv_k = k.reg(PtxType::F32);
            k.emit(format!("div.rn.f32 {k_sc_raw}, {amax}, 0f42fe0000;")); // 127.0
            k.emit(format!("max.f32 {k_sc}, {k_sc_raw}, 0f322bcc77;")); // 1e-8
            k.emit(format!("div.rn.f32 {inv_k}, 0f3f800000, {k_sc};"));

            let scaled = k.reg(PtxType::F32);
            let qi = k.reg(PtxType::S32);
            k.emit(format!("mul.f32 {scaled}, {v_f}, {inv_k};"));
            k.emit(format!("cvt.rni.s32.f32 {qi}, {scaled};"));
            k.emit(format!("min.s32 {qi}, {qi}, 127;"));
            k.emit(format!("max.s32 {qi}, {qi}, -127;"));

            let k_boff = k.reg(PtxType::U64);
            let k_row_ptr = k.reg(PtxType::U64);
            k.emit(format!("shl.b64 {k_boff}, {kv_row}, 7;")); // 128 B/row
            k.emit(format!("add.u64 {k_row_ptr}, {k_pool}, {k_boff};"));
            let kp = k.addr_add_u32_elem(k_row_ptr, tid, 1);
            k.emit(format!("st.global.s8 [{kp}], {qi};"));

            let ks_off = k.reg(PtxType::U64);
            let ks_ptr = k.reg(PtxType::U64);
            k.emit(format!("shl.b64 {ks_off}, {kv_row}, 2;"));
            k.emit(format!("add.u64 {ks_ptr}, {}, {ks_off};", k_scales_p.expect("k_scales")));
            k.emit(format!("@{p_t0} st.global.f32 [{ks_ptr}], {k_sc};"));
            k.bra(&l_done);
        }
        k.emit_label(&l_v_store);
        {
            // Walsh-Hadamard rotated 4-bit value quantization: v_rot = H_128(v), q = clamp(round(v_rot / scale), -7, 7) + 8.
            let v_rot = emit_block128_fwht_f32(k, smem, tid, v_f);
            let av = k.reg(PtxType::F32);
            k.emit(format!("abs.f32 {av}, {v_rot};"));
            let amax = emit_block128_max_reduce(k, red_smem, tid, av);
            let v_sc_raw = k.reg(PtxType::F32);
            let v_sc = k.reg(PtxType::F32);
            let inv_v = k.reg(PtxType::F32);
            k.emit(format!("div.rn.f32 {v_sc_raw}, {amax}, 0f40e00000;")); // 7.0
            k.emit(format!("max.f32 {v_sc}, {v_sc_raw}, 0f322bcc77;")); // 1e-8
            k.emit(format!("div.rn.f32 {inv_v}, 0f3f800000, {v_sc};"));

            let scaled = k.reg(PtxType::F32);
            let qi = k.reg(PtxType::S32);
            let q_bias = k.reg(PtxType::U32);
            k.emit(format!("mul.f32 {scaled}, {v_rot}, {inv_v};"));
            k.emit(format!("cvt.rni.s32.f32 {qi}, {scaled};"));
            k.emit(format!("min.s32 {qi}, {qi}, 7;"));
            k.emit(format!("max.s32 {qi}, {qi}, -7;"));
            k.emit(format!("add.s32 {qi}, {qi}, 8;"));
            k.emit(format!("mov.b32 {q_bias}, {qi};"));

            let q_odd = k.reg(PtxType::U32);
            let q_hi = k.reg(PtxType::U32);
            let packed = k.reg(PtxType::U32);
            let is_odd = k.reg(PtxType::U32);
            let p_even = k.reg(PtxType::Pred);
            let byte_idx = k.reg(PtxType::U32);
            k.emit(format!(
                "shfl.sync.bfly.b32 {q_odd}, {q_bias}, 1, 31, 0xffffffff;"
            ));
            k.emit(format!("shl.b32 {q_hi}, {q_odd}, 4;"));
            k.emit(format!("or.b32 {packed}, {q_bias}, {q_hi};"));
            k.emit(format!("and.b32 {is_odd}, {tid}, 1;"));
            k.emit(format!("setp.eq.u32 {p_even}, {is_odd}, 0;"));
            k.emit(format!("shr.u32 {byte_idx}, {tid}, 1;"));

            let v_boff = k.reg(PtxType::U64);
            let v_row_ptr = k.reg(PtxType::U64);
            k.emit(format!("shl.b64 {v_boff}, {kv_row}, 6;")); // 64 B/row
            k.emit(format!("add.u64 {v_row_ptr}, {v_pool}, {v_boff};"));
            let vp = k.addr_add_u32_elem(v_row_ptr, byte_idx, 1);
            k.emit(format!("@{p_even} st.global.u8 [{vp}], {packed};"));

            let vs_off = k.reg(PtxType::U64);
            let vs_ptr = k.reg(PtxType::U64);
            k.emit(format!("shl.b64 {vs_off}, {kv_row}, 2;"));
            k.emit(format!("add.u64 {vs_ptr}, {}, {vs_off};", v_scales_p.expect("v_scales")));
            k.emit(format!("@{p_t0} st.global.f32 [{vs_ptr}], {v_sc};"));
            k.bra(&l_done);
        }
    }

    let pool_ptr = k.reg(PtxType::U64);
    let dst_kv = k.reg(PtxType::U64);
    let dst_q = k.reg(PtxType::U64);
    let dst_base = k.reg(PtxType::U64);
    k.emit(format!("selp.u64 {pool_ptr}, {k_pool}, {v_pool}, {p_is_k};"));
    k.emit(format!("add.u64 {dst_kv}, {pool_ptr}, {kv_boff};"));
    k.emit(format!("add.u64 {dst_q}, {q_buf}, {src_boff};"));
    k.emit(format!("selp.u64 {dst_base}, {dst_q}, {dst_kv}, {p_is_q};"));

    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_st = k.label("qk_st");
    let l_ste = k.label("qk_ste");
    let p_st = k.reg(PtxType::Pred);
    k.emit_label(&l_st);
    k.emit(format!("setp.ge.u32 {p_st}, {d}, {head_dim};"));
    k.bra_if(p_st, &l_ste);

    let sm_p = k.reg(PtxType::U32);
    let v_f = k.reg(PtxType::F32);
    k.emit(format!("mad.lo.u32 {sm_p}, {d}, 4, {smem};"));
    k.emit(format!("ld.shared.f32 {v_f}, [{sm_p}];"));
    let v_bf = k.f32_to_bf16(v_f);
    let dp = k.addr_add_u32_elem(dst_base, d, 2);
    k.emit(format!("st.global.b16 [{dp}], {v_bf};"));
    k.emit(format!("add.u32 {d}, {d}, 128;"));
    k.bra(&l_st);
    k.emit_label(&l_ste);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GqaMode {
    DecodeDirect,
    DecodeDirectBatch,
    DecodeSplitK,
    PrefillCausal,
}

fn emit_paged_gqa_attn_body(k: &mut PtxKernel, mode: GqaMode, k8v4: bool) {
    let q = k.param_u64("q");
    let k_pool = k.param_u64("k_pool");
    let v_pool = k.param_u64("v_pool");
    let k_scales_p = k8v4.then(|| k.param_u64("k_scales"));
    let v_scales_p = k8v4.then(|| k.param_u64("v_scales"));
    let page_table = k.param_u64("page_table");
    let (out_or_partial, partial_m_p, partial_l_p) = match mode {
        GqaMode::DecodeSplitK => (
            k.param_u64("partial_o"),
            Some(k.param_u64("partial_m")),
            Some(k.param_u64("partial_l")),
        ),
        GqaMode::DecodeDirect | GqaMode::DecodeDirectBatch | GqaMode::PrefillCausal => {
            (k.param_u64("out"), None, None)
        }
    };
    let (
        seq_len_ptr_p,
        seq_len_imm_p,
        slot_ids_ptr_p,
        max_pages_per_slot_p,
        start_pos_p,
        t_count_p,
    ) = match mode {
        GqaMode::DecodeDirect | GqaMode::DecodeSplitK => (
            Some(k.param_u64("seq_len_ptr")),
            Some(k.param_u32("seq_len_imm")),
            None,
            None,
            None,
            None,
        ),
        GqaMode::DecodeDirectBatch => {
            let slot_ids = k.param_u64("slot_ids_ptr");
            let seq_lens = k.param_u64("seq_lens_ptr");
            let max_pages = k.param_u32("max_pages_per_slot");
            let t_count = k.param_u32("t_count");
            (
                Some(seq_lens),
                None,
                Some(slot_ids),
                Some(max_pages),
                None,
                Some(t_count),
            )
        }
        GqaMode::PrefillCausal => (
            None,
            None,
            None,
            None,
            Some(k.param_u32("start_pos")),
            Some(k.param_u32("t_count")),
        ),
    };
    let num_heads = k.param_u32("num_heads");
    let num_kv_heads = k.param_u32("num_kv_heads");
    let head_dim = k.param_u32("head_dim");
    let window_size = k.param_u32("window_size");
    let num_splits_p = (mode == GqaMode::DecodeSplitK).then(|| k.param_u32("num_splits"));
    let scale = k.param_f32("scale");
    let softcap = k.param_f32("softcap");

    k.set_maxntid(128);
    // SMEM: 2048 B q_smem[512] + 8192 B o_smem[4][512] + 64 B (warp_m[4], warp_l[4]) = 10,304 B.
    let smem = k.static_smem_u32(10304);
    let o_smem = k.reg(PtxType::U32);
    let m_smem = k.reg(PtxType::U32);
    let l_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {o_smem}, {smem}, 2048;"));
    k.emit(format!("add.u32 {m_smem}, {smem}, 10240;"));
    k.emit(format!("add.u32 {l_smem}, {smem}, 10256;"));

    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let qh = k.ctaid_x();
    let cid_y = k.ctaid_y();

    let l_done = k.label("attn_done");
    let p_qh = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_qh}, {qh}, {num_heads};"));
    k.bra_if(p_qh, &l_done);

    if let Some(t_count) = t_count_p {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {cid_y}, {t_count};"));
        k.bra_if(p_t, &l_done);
    }
    if let Some(num_splits) = num_splits_p {
        let p_sp = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_sp}, {cid_y}, {num_splits};"));
        k.bra_if(p_sp, &l_done);
    }
    k.pdl_wait();

    // Determine KV range [t_start, t_end).
    let kv_end = match mode {
        GqaMode::DecodeDirect | GqaMode::DecodeSplitK => {
            let slp = seq_len_ptr_p.expect("seq_len_ptr");
            let sli = seq_len_imm_p.expect("seq_len_imm");
            let p_slp = k.reg(PtxType::Pred);
            let sl = k.reg(PtxType::U32);
            k.emit(format!("setp.ne.u64 {p_slp}, {slp}, 0;"));
            k.emit(format!("mov.u32 {sl}, {sli};"));
            k.emit(format!("@{p_slp} ld.global.nc.u32 {sl}, [{slp}];"));
            sl
        }
        GqaMode::DecodeDirectBatch => {
            let slp = seq_len_ptr_p.expect("seq_lens_ptr");
            let sl_addr = k.addr_add_u32_elem(slp, cid_y, 4);
            let sl = k.reg(PtxType::U32);
            k.emit(format!("ld.global.nc.u32 {sl}, [{sl_addr}];"));
            sl
        }
        GqaMode::PrefillCausal => {
            let start_pos = start_pos_p.expect("start_pos");
            let r = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {r}, {start_pos}, {cid_y};"));
            k.emit(format!("add.u32 {r}, {r}, 1;"));
            r
        }
    };

    let slot_page_table = if let Some(slot_ids_ptr) = slot_ids_ptr_p {
        let max_pages = max_pages_per_slot_p.expect("max_pages_per_slot");
        let sp_addr = k.addr_add_u32_elem(slot_ids_ptr, cid_y, 4);
        let slot_id = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u32 {slot_id}, [{sp_addr}];"));
        let slot_pg_off = k.reg(PtxType::U64);
        let slot_pt_boff = k.reg(PtxType::U64);
        let slot_pt = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {slot_pg_off}, {slot_id}, {max_pages};"));
        k.emit(format!("shl.b64 {slot_pt_boff}, {slot_pg_off}, 2;"));
        k.emit(format!("add.u64 {slot_pt}, {page_table}, {slot_pt_boff};"));
        slot_pt
    } else {
        page_table
    };

    let t_win_start = k.reg(PtxType::U32);
    let p_has_win = k.reg(PtxType::Pred);
    let p_over_win = k.reg(PtxType::Pred);
    let p_clamp_win = k.reg(PtxType::Pred);
    let win_sub = k.reg(PtxType::U32);
    k.emit(format!("setp.gt.u32 {p_has_win}, {window_size}, 0;"));
    k.emit(format!("setp.gt.u32 {p_over_win}, {kv_end}, {window_size};"));
    k.emit(format!("and.pred {p_clamp_win}, {p_has_win}, {p_over_win};"));
    k.emit(format!("sub.u32 {win_sub}, {kv_end}, {window_size};"));
    k.emit(format!("selp.u32 {t_win_start}, {win_sub}, 0, {p_clamp_win};"));

    let (t_start, t_end) = if let Some(num_splits) = num_splits_p {
        let win_len = k.reg(PtxType::U32);
        let num_m1 = k.reg(PtxType::U32);
        let num_num = k.reg(PtxType::U32);
        let chunk = k.reg(PtxType::U32);
        let sp_off = k.reg(PtxType::U32);
        let sp_end = k.reg(PtxType::U32);
        let s_t0 = k.reg(PtxType::U32);
        let s_t1 = k.reg(PtxType::U32);
        k.emit(format!("sub.u32 {win_len}, {kv_end}, {t_win_start};"));
        k.emit(format!("sub.u32 {num_m1}, {num_splits}, 1;"));
        k.emit(format!("add.u32 {num_num}, {win_len}, {num_m1};"));
        k.emit(format!("div.u32 {chunk}, {num_num}, {num_splits};"));
        k.emit(format!("max.u32 {chunk}, {chunk}, 1;"));
        k.emit(format!("mul.lo.u32 {sp_off}, {cid_y}, {chunk};"));
        k.emit(format!("add.u32 {sp_end}, {sp_off}, {chunk};"));
        k.emit(format!("add.u32 {s_t0}, {t_win_start}, {sp_off};"));
        k.emit(format!("add.u32 {s_t1}, {t_win_start}, {sp_end};"));
        k.emit(format!("min.u32 {s_t0}, {s_t0}, {kv_end};"));
        k.emit(format!("min.u32 {s_t1}, {s_t1}, {kv_end};"));
        (s_t0, s_t1)
    } else {
        (t_win_start, kv_end)
    };

    // Load Q head into q_smem[0..head_dim] as F32.
    let q_head_slot = if matches!(mode, GqaMode::PrefillCausal | GqaMode::DecodeDirectBatch) {
        let r = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {r}, {cid_y}, {num_heads}, {qh};"));
        r
    } else {
        qh
    };
    let q_el_off = k.reg(PtxType::U64);
    let q_boff = k.reg(PtxType::U64);
    let q_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {q_el_off}, {q_head_slot}, {head_dim};"));
    k.emit(format!("shl.b64 {q_boff}, {q_el_off}, 1;"));
    k.emit(format!("add.u64 {q_base}, {q}, {q_boff};"));

    // Fast path for head_dim == 128: each lane owns 4 contiguous elements [lane*4 .. lane*4+4] via v2.b32 loads.
    let p_hd128 = k.reg(PtxType::Pred);
    let l_hd_generic = k.label("attn_hd_gen");
    let l_merge = k.label("attn_merge");
    k.emit(format!("setp.eq.u32 {p_hd128}, {head_dim}, 128;"));
    k.bra_if_not(p_hd128, &l_hd_generic);
    {
        let gqa_g = k.reg(PtxType::U32);
        let kvh_f = k.reg(PtxType::U32);
        k.emit(format!("div.u32 {gqa_g}, {num_heads}, {num_kv_heads};"));
        k.emit(format!("max.u32 {gqa_g}, {gqa_g}, 1;"));
        k.emit(format!("div.u32 {kvh_f}, {qh}, {gqa_g};"));

        let kvh64_f = k.reg(PtxType::U64);
        let nkvh64_f = k.reg(PtxType::U64);
        k.emit(format!("cvt.u64.u32 {kvh64_f}, {kvh_f};"));
        k.emit(format!("cvt.u64.u32 {nkvh64_f}, {num_kv_heads};"));

        let p_cap_f = k.reg(PtxType::Pred);
        let inv_cap_f = k.reg(PtxType::F32);
        k.emit(format!("setp.gt.f32 {p_cap_f}, {softcap}, 0f00000000;"));
        k.emit(format!("div.rn.f32 {inv_cap_f}, 0f3f800000, {softcap};"));

        let d_off = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {d_off}, {lane}, 2;"));
        let qp_f = k.addr_add_u32_elem(q_base, d_off, 2);
        let qv0 = k.reg(PtxType::B32);
        let qv1 = k.reg(PtxType::B32);
        k.emit(format!("ld.global.nc.v2.b32 {{{qv0}, {qv1}}}, [{qp_f}];"));
        let (qf0, qf1) = k.bf16x2_to_f32_pair(qv0);
        let (qf2, qf3) = k.bf16x2_to_f32_pair(qv1);
        let q_f = [qf0, qf1, qf2, qf3];

        let mut o_f = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
        for r in &mut o_f {
            *r = k.reg(PtxType::F32);
            k.emit(format!("mov.f32 {r}, 0f00000000;"));
        }
        let mf_i = k.reg(PtxType::F32);
        let lf_i = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {mf_i}, 0fff800000;"));
        k.emit(format!("mov.f32 {lf_i}, 0f00000000;"));

        let tf = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {tf}, {t_start}, {wid};"));
        let l_kvf = k.label("attn_fkv");
        let l_kvfe = k.label("attn_fkve");
        let p_kvf = k.reg(PtxType::Pred);
        k.emit_label(&l_kvf);
        k.emit(format!("setp.ge.u32 {p_kvf}, {tf}, {t_end};"));
        k.bra_if(p_kvf, &l_kvfe);

        let pg_i = k.reg(PtxType::U32);
        let sl_i = k.reg(PtxType::U32);
        k.emit(format!("shr.u32 {pg_i}, {tf}, 6;"));
        k.emit(format!("and.b32 {sl_i}, {tf}, 63;"));
        let ptp_f = k.addr_add_u32_elem(slot_page_table, pg_i, 4);
        let ppg = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u32 {ppg}, [{ptp_f}];"));

        let pp64_f = k.reg(PtxType::U64);
        let kv_ph_f = k.reg(PtxType::U64);
        let kv_sl_f = k.reg(PtxType::U64);
        let sp64_f = k.reg(PtxType::U64);
        let kv_row_f = k.reg(PtxType::U64);
        k.emit(format!("cvt.u64.u32 {pp64_f}, {ppg};"));
        k.emit(format!("mul.lo.u64 {kv_ph_f}, {pp64_f}, {nkvh64_f};"));
        k.emit(format!("add.u64 {kv_ph_f}, {kv_ph_f}, {kvh64_f};"));
        k.emit(format!("shl.b64 {kv_sl_f}, {kv_ph_f}, 6;"));
        k.emit(format!("cvt.u64.u32 {sp64_f}, {sl_i};"));
        k.emit(format!("add.u64 {kv_row_f}, {kv_sl_f}, {sp64_f};"));

        let (sc_f0, vt_b, v_sc_opt) = if k8v4 {
            let k_boff = k.reg(PtxType::U64);
            let v_boff = k.reg(PtxType::U64);
            let sc_off = k.reg(PtxType::U64);
            let kt_b = k.reg(PtxType::U64);
            let vt_b = k.reg(PtxType::U64);
            let ks_p = k.reg(PtxType::U64);
            let vs_p = k.reg(PtxType::U64);
            k.emit(format!("shl.b64 {k_boff}, {kv_row_f}, 7;")); // 128 B/row
            k.emit(format!("shl.b64 {v_boff}, {kv_row_f}, 6;")); // 64 B/row
            k.emit(format!("shl.b64 {sc_off}, {kv_row_f}, 2;")); // 4 B/row
            k.emit(format!("add.u64 {kt_b}, {k_pool}, {k_boff};"));
            k.emit(format!("add.u64 {vt_b}, {v_pool}, {v_boff};"));
            k.emit(format!(
                "add.u64 {ks_p}, {}, {sc_off};",
                k_scales_p.expect("k_scales")
            ));
            k.emit(format!(
                "add.u64 {vs_p}, {}, {sc_off};",
                v_scales_p.expect("v_scales")
            ));

            let k_sc = k.reg(PtxType::F32);
            let v_sc = k.reg(PtxType::F32);
            k.emit(format!("ld.global.nc.f32 {k_sc}, [{ks_p}];"));
            k.emit(format!("ld.global.nc.f32 {v_sc}, [{vs_p}];"));

            let kp_f = k.addr_add_u32_elem(kt_b, d_off, 1);
            let k_pack = k.reg(PtxType::U32);
            k.emit(format!("ld.global.nc.u32 {k_pack}, [{kp_f}];"));
            let dot_f = k.reg(PtxType::F32);
            k.emit(format!("mov.f32 {dot_f}, 0f00000000;"));
            for c in 0..4u32 {
                let kb = k.reg(PtxType::S32);
                let kf = k.reg(PtxType::F32);
                k.emit(format!("bfe.s32 {kb}, {k_pack}, {}, 8;", c * 8));
                k.emit(format!("cvt.rn.f32.s32 {kf}, {kb};"));
                k.emit(format!(
                    "fma.rn.f32 {dot_f}, {}, {kf}, {dot_f};",
                    q_f[c as usize]
                ));
            }
            let tot_d = k.warp_reduce_sum_f32(dot_f);
            let sc_k = k.reg(PtxType::F32);
            let sc_f0 = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {sc_k}, {tot_d}, {k_sc};"));
            k.emit(format!("mul.f32 {sc_f0}, {sc_k}, {scale};"));
            (sc_f0, vt_b, Some(v_sc))
        } else {
            let kv_boff_f = k.reg(PtxType::U64);
            let kt_b = k.reg(PtxType::U64);
            let vt_b = k.reg(PtxType::U64);
            k.emit(format!("shl.b64 {kv_boff_f}, {kv_row_f}, 8;")); // 128 * 2 = 256 bytes/row
            k.emit(format!("add.u64 {kt_b}, {k_pool}, {kv_boff_f};"));
            k.emit(format!("add.u64 {vt_b}, {v_pool}, {kv_boff_f};"));

            let kp_f = k.addr_add_u32_elem(kt_b, d_off, 2);
            let kv0 = k.reg(PtxType::B32);
            let kv1 = k.reg(PtxType::B32);
            k.emit(format!("ld.global.nc.v2.b32 {{{kv0}, {kv1}}}, [{kp_f}];"));
            let (kf0, kf1) = k.bf16x2_to_f32_pair(kv0);
            let (kf2, kf3) = k.bf16x2_to_f32_pair(kv1);
            let dot_f = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {dot_f}, {}, {kf0};", q_f[0]));
            k.emit(format!("fma.rn.f32 {dot_f}, {}, {kf1}, {dot_f};", q_f[1]));
            k.emit(format!("fma.rn.f32 {dot_f}, {}, {kf2}, {dot_f};", q_f[2]));
            k.emit(format!("fma.rn.f32 {dot_f}, {}, {kf3}, {dot_f};", q_f[3]));

            let tot_d = k.warp_reduce_sum_f32(dot_f);
            let sc_f0 = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {sc_f0}, {tot_d}, {scale};"));
            (sc_f0, vt_b, None)
        };

        let sc_f = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {sc_f}, {sc_f0};"));
        let l_nc_f = k.label("attn_fnc");
        k.bra_if_not(p_cap_f, &l_nc_f);
        {
            let sn = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {sn}, {sc_f0}, {inv_cap_f};"));
            let th = k.tanh_f32(sn);
            k.emit(format!("mul.f32 {sc_f}, {th}, {softcap};"));
        }
        k.emit_label(&l_nc_f);

        let mn = k.reg(PtxType::F32);
        let dmo = k.reg(PtxType::F32);
        let dmn = k.reg(PtxType::F32);
        let p_hm = k.reg(PtxType::Pred);
        k.emit(format!("max.f32 {mn}, {mf_i}, {sc_f};"));
        k.emit(format!("setp.gt.f32 {p_hm}, {lf_i}, 0f00000000;"));
        k.emit(format!("sub.f32 {dmo}, {mf_i}, {mn};"));
        k.emit(format!("sub.f32 {dmn}, {sc_f}, {mn};"));
        let a_raw = k.exp_f32(dmo);
        let alpha_f = k.reg(PtxType::F32);
        k.emit(format!("selp.f32 {alpha_f}, {a_raw}, 0f00000000, {p_hm};"));
        let pw_f = k.exp_f32(dmn);
        k.emit(format!("fma.rn.f32 {lf_i}, {lf_i}, {alpha_f}, {pw_f};"));
        k.emit(format!("mov.f32 {mf_i}, {mn};"));

        if let Some(v_sc) = v_sc_opt {
            let v_byte_off = k.reg(PtxType::U32);
            k.emit(format!("shl.b32 {v_byte_off}, {lane}, 1;"));
            let vp_f = k.addr_add_u32_elem(vt_b, v_byte_off, 1);
            let v_u16 = k.reg(PtxType::U16);
            let v_u32 = k.reg(PtxType::U32);
            k.emit(format!("ld.global.nc.u16 {v_u16}, [{vp_f}];"));
            k.emit(format!("cvt.u32.u16 {v_u32}, {v_u16};"));
            let pw_v = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {pw_v}, {pw_f}, {v_sc};"));
            for c in 0..4u32 {
                let nib = k.reg(PtxType::U32);
                let ns = k.reg(PtxType::S32);
                let vf = k.reg(PtxType::F32);
                let so = k.reg(PtxType::F32);
                k.emit(format!("bfe.u32 {nib}, {v_u32}, {}, 4;", c * 4));
                k.emit(format!("sub.s32 {ns}, {nib}, 8;"));
                k.emit(format!("cvt.rn.f32.s32 {vf}, {ns};"));
                k.emit(format!("mul.f32 {so}, {}, {alpha_f};", o_f[c as usize]));
                k.emit(format!("fma.rn.f32 {}, {pw_v}, {vf}, {so};", o_f[c as usize]));
            }
        } else {
            let vp_f = k.addr_add_u32_elem(vt_b, d_off, 2);
            let vv0 = k.reg(PtxType::B32);
            let vv1 = k.reg(PtxType::B32);
            k.emit(format!("ld.global.nc.v2.b32 {{{vv0}, {vv1}}}, [{vp_f}];"));
            let (vf0, vf1) = k.bf16x2_to_f32_pair(vv0);
            let (vf2, vf3) = k.bf16x2_to_f32_pair(vv1);
            for (o_reg, vf) in [(o_f[0], vf0), (o_f[1], vf1), (o_f[2], vf2), (o_f[3], vf3)] {
                let so = k.reg(PtxType::F32);
                k.emit(format!("mul.f32 {so}, {o_reg}, {alpha_f};"));
                k.emit(format!("fma.rn.f32 {o_reg}, {pw_f}, {vf}, {so};"));
            }
        }

        k.emit(format!("add.u32 {tf}, {tf}, 4;"));
        k.bra(&l_kvf);
        k.emit_label(&l_kvfe);

        let w_ob = k.reg(PtxType::U32);
        let w_oe = k.reg(PtxType::U32);
        let sp_f = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {w_oe}, {wid}, 9;"));
        k.emit(format!("mad.lo.u32 {w_ob}, {w_oe}, 4, {o_smem};"));
        k.emit(format!("mad.lo.u32 {sp_f}, {d_off}, 4, {w_ob};"));
        k.emit(format!(
            "st.shared.v4.f32 [{sp_f}], {{{}, {}, {}, {}}};",
            o_f[0], o_f[1], o_f[2], o_f[3]
        ));
        let p_l0_f = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_l0_f}, {lane}, 0;"));
        let mp_f = k.reg(PtxType::U32);
        let lp_f = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {mp_f}, {wid}, 4, {m_smem};"));
        k.emit(format!("mad.lo.u32 {lp_f}, {wid}, 4, {l_smem};"));
        k.emit(format!("@{p_l0_f} st.shared.f32 [{mp_f}], {mf_i};"));
        k.emit(format!("@{p_l0_f} st.shared.f32 [{lp_f}], {lf_i};"));
        k.bar_sync();
        k.bra(&l_merge);
    }
    k.emit_label(&l_hd_generic);

    let d_ld = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d_ld}, {tid};"));
    let l_qld = k.label("attn_qld");
    let l_qlde = k.label("attn_qlde");
    let p_qld = k.reg(PtxType::Pred);
    k.emit_label(&l_qld);
    k.emit(format!("setp.ge.u32 {p_qld}, {d_ld}, {head_dim};"));
    k.bra_if(p_qld, &l_qlde);
    let qp = k.addr_add_u32_elem(q_base, d_ld, 2);
    let q_raw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {q_raw}, [{qp}];"));
    let q_f = k.bf16_to_f32(q_raw);
    let qsp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {qsp}, {d_ld}, 4, {smem};"));
    k.emit(format!("st.shared.f32 [{qsp}], {q_f};"));
    k.emit(format!("add.u32 {d_ld}, {d_ld}, 128;"));
    k.bra(&l_qld);
    k.emit_label(&l_qlde);
    k.bar_sync();

    let gqa_group = k.reg(PtxType::U32);
    let kvh = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {gqa_group}, {num_heads}, {num_kv_heads};"));
    k.emit(format!("max.u32 {gqa_group}, {gqa_group}, 1;"));
    k.emit(format!("div.u32 {kvh}, {qh}, {gqa_group};"));

    let kvh64 = k.reg(PtxType::U64);
    let num_kvh64 = k.reg(PtxType::U64);
    let hd64 = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {kvh64}, {kvh};"));
    k.emit(format!("cvt.u64.u32 {num_kvh64}, {num_kv_heads};"));
    k.emit(format!("cvt.u64.u32 {hd64}, {head_dim};"));

    let p_cap = k.reg(PtxType::Pred);
    let inv_cap = k.reg(PtxType::F32);
    k.emit(format!("setp.gt.f32 {p_cap}, {softcap}, 0f00000000;"));
    k.emit(format!("div.rn.f32 {inv_cap}, 0f3f800000, {softcap};"));

    // Cache lane's Q slices [lane + c * 32] in registers and initialize warp online softmax accumulators.
    let mut q_reg = [PtxReg { id: 0, ty: PtxType::F32 }; 16];
    let mut o_acc = [PtxReg { id: 0, ty: PtxType::F32 }; 16];
    let mut d_lane = [PtxReg { id: 0, ty: PtxType::U32 }; 16];
    let mut p_d_lane = [PtxReg { id: 0, ty: PtxType::Pred }; 16];
    for c in 0..16usize {
        q_reg[c] = k.reg(PtxType::F32);
        o_acc[c] = k.reg(PtxType::F32);
        d_lane[c] = k.reg(PtxType::U32);
        p_d_lane[c] = k.reg(PtxType::Pred);
        k.emit(format!("add.u32 {}, {lane}, {};", d_lane[c], (c as u32) * 32));
        k.emit(format!("setp.lt.u32 {}, {}, {head_dim};", p_d_lane[c], d_lane[c]));
        k.emit(format!("mov.f32 {}, 0f00000000;", q_reg[c]));
        k.emit(format!("mov.f32 {}, 0f00000000;", o_acc[c]));
        let qsp_c = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {qsp_c}, {}, 4, {smem};", d_lane[c]));
        k.emit(format!("@{} ld.shared.f32 {}, [{qsp_c}];", p_d_lane[c], q_reg[c]));
    }

    let m_i = k.reg(PtxType::F32);
    let l_i = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {m_i}, 0fff800000;"));
    k.emit(format!("mov.f32 {l_i}, 0f00000000;"));

    let t = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {t}, {t_start}, {wid};"));
    let l_kv = k.label("attn_kv");
    let l_kve = k.label("attn_kve");
    let p_kv = k.reg(PtxType::Pred);
    k.emit_label(&l_kv);
    k.emit(format!("setp.ge.u32 {p_kv}, {t}, {t_end};"));
    k.bra_if(p_kv, &l_kve);

    let page_idx = k.reg(PtxType::U32);
    let slot_in_page = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {page_idx}, {t}, 6;"));
    k.emit(format!("and.b32 {slot_in_page}, {t}, 63;"));
    let ptp = k.addr_add_u32_elem(slot_page_table, page_idx, 4);
    let phys_page = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {phys_page}, [{ptp}];"));

    let pp64 = k.reg(PtxType::U64);
    let kv_ph = k.reg(PtxType::U64);
    let kv_slots = k.reg(PtxType::U64);
    let sp64 = k.reg(PtxType::U64);
    let kv_row = k.reg(PtxType::U64);
    let kv_el = k.reg(PtxType::U64);
    let kv_boff = k.reg(PtxType::U64);
    let kt_base = k.reg(PtxType::U64);
    let vt_base = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {pp64}, {phys_page};"));
    k.emit(format!("mul.lo.u64 {kv_ph}, {pp64}, {num_kvh64};"));
    k.emit(format!("add.u64 {kv_ph}, {kv_ph}, {kvh64};"));
    k.emit(format!("shl.b64 {kv_slots}, {kv_ph}, 6;"));
    k.emit(format!("cvt.u64.u32 {sp64}, {slot_in_page};"));
    k.emit(format!("add.u64 {kv_row}, {kv_slots}, {sp64};"));
    k.emit(format!("mul.lo.u64 {kv_el}, {kv_row}, {hd64};"));
    k.emit(format!("shl.b64 {kv_boff}, {kv_el}, 1;"));
    k.emit(format!("add.u64 {kt_base}, {k_pool}, {kv_boff};"));
    k.emit(format!("add.u64 {vt_base}, {v_pool}, {kv_boff};"));

    let dot = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {dot}, 0f00000000;"));
    for c in 0..16usize {
        let kp = k.addr_add_u32_elem(kt_base, d_lane[c], 2);
        let k_raw = k.reg(PtxType::U16);
        k.emit(format!("mov.u16 {k_raw}, 0;"));
        k.emit(format!("@{} ld.global.nc.u16 {k_raw}, [{kp}];", p_d_lane[c]));
        let kf = k.bf16_to_f32(k_raw);
        k.emit(format!("fma.rn.f32 {dot}, {}, {kf}, {dot};", q_reg[c]));
    }

    let tot_dot = k.warp_reduce_sum_f32(dot);
    let sc0 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {sc0}, {tot_dot}, {scale};"));

    let score = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {score}, {sc0};"));
    let l_nocap = k.label("attn_nocap");
    k.bra_if_not(p_cap, &l_nocap);
    {
        let sn = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {sn}, {sc0}, {inv_cap};"));
        let th = k.tanh_f32(sn);
        k.emit(format!("mul.f32 {score}, {th}, {softcap};"));
    }
    k.emit_label(&l_nocap);

    let m_new = k.reg(PtxType::F32);
    let dm_old = k.reg(PtxType::F32);
    let dm_new = k.reg(PtxType::F32);
    let p_has_m = k.reg(PtxType::Pred);
    k.emit(format!("max.f32 {m_new}, {m_i}, {score};"));
    k.emit(format!("setp.gt.f32 {p_has_m}, {l_i}, 0f00000000;"));
    k.emit(format!("sub.f32 {dm_old}, {m_i}, {m_new};"));
    k.emit(format!("sub.f32 {dm_new}, {score}, {m_new};"));
    let alpha_raw = k.exp_f32(dm_old);
    let alpha = k.reg(PtxType::F32);
    k.emit(format!("selp.f32 {alpha}, {alpha_raw}, 0f00000000, {p_has_m};"));
    let p_wt = k.exp_f32(dm_new);

    let l_next = k.reg(PtxType::F32);
    k.emit(format!("fma.rn.f32 {l_next}, {l_i}, {alpha}, {p_wt};"));
    k.emit(format!("mov.f32 {l_i}, {l_next};"));
    k.emit(format!("mov.f32 {m_i}, {m_new};"));

    for c in 0..16usize {
        let vp = k.addr_add_u32_elem(vt_base, d_lane[c], 2);
        let v_raw = k.reg(PtxType::U16);
        k.emit(format!("mov.u16 {v_raw}, 0;"));
        k.emit(format!("@{} ld.global.nc.u16 {v_raw}, [{vp}];", p_d_lane[c]));
        let vf = k.bf16_to_f32(v_raw);
        let scaled_o = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {scaled_o}, {}, {alpha};", o_acc[c]));
        k.emit(format!("fma.rn.f32 {}, {p_wt}, {vf}, {scaled_o};", o_acc[c]));
    }

    k.emit(format!("add.u32 {t}, {t}, 4;"));
    k.bra(&l_kv);
    k.emit_label(&l_kve);

    // Flush 4 warps' accumulators and (m_i, l_i) to SMEM and combine cleanly across head_dim.
    let w_o_base = k.reg(PtxType::U32);
    let w_o_el = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w_o_el}, {wid}, 9;"));
    k.emit(format!("mad.lo.u32 {w_o_base}, {w_o_el}, 4, {o_smem};"));
    for c in 0..16usize {
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {}, 4, {w_o_base};", d_lane[c]));
        k.emit(format!("@{} st.shared.f32 [{sp}], {};", p_d_lane[c], o_acc[c]));
    }
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let mp = k.reg(PtxType::U32);
    let lp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {mp}, {wid}, 4, {m_smem};"));
    k.emit(format!("mad.lo.u32 {lp}, {wid}, 4, {l_smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{mp}], {m_i};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{lp}], {l_i};"));
    k.bar_sync();
    k.emit_label(&l_merge);

    let mut wm = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    let mut wl = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    let mut p_wl = [PtxReg { id: 0, ty: PtxType::Pred }; 4];
    let mut wm_eff = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for w in 0..4u32 {
        let wi = w as usize;
        wm[wi] = k.reg(PtxType::F32);
        wl[wi] = k.reg(PtxType::F32);
        p_wl[wi] = k.reg(PtxType::Pred);
        wm_eff[wi] = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {}, [{m_smem}+{}];", wm[wi], w * 4));
        k.emit(format!("ld.shared.f32 {}, [{l_smem}+{}];", wl[wi], w * 4));
        k.emit(format!("setp.gt.f32 {}, {}, 0f00000000;", p_wl[wi], wl[wi]));
        k.emit(format!(
            "selp.f32 {}, {}, 0fff800000, {};",
            wm_eff[wi], wm[wi], p_wl[wi]
        ));
    }
    let m01 = k.reg(PtxType::F32);
    let m23 = k.reg(PtxType::F32);
    let m_glob = k.reg(PtxType::F32);
    k.emit(format!("max.f32 {m01}, {}, {};", wm_eff[0], wm_eff[1]));
    k.emit(format!("max.f32 {m23}, {}, {};", wm_eff[2], wm_eff[3]));
    k.emit(format!("max.f32 {m_glob}, {m01}, {m23};"));

    let mut ew = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for w in 0..4usize {
        let diff = k.reg(PtxType::F32);
        k.emit(format!("sub.f32 {diff}, {}, {m_glob};", wm_eff[w]));
        let ex = k.exp_f32(diff);
        ew[w] = k.reg(PtxType::F32);
        k.emit(format!("selp.f32 {}, {ex}, 0f00000000, {};", ew[w], p_wl[w]));
    }
    let l_tot = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {l_tot}, 0f00000000;"));
    for w in 0..4usize {
        k.emit(format!("fma.rn.f32 {l_tot}, {}, {}, {l_tot};", ew[w], wl[w]));
    }

    let p_nz_l = k.reg(PtxType::Pred);
    k.emit(format!("setp.gt.f32 {p_nz_l}, {l_tot}, 0f00000000;"));

    if mode == GqaMode::DecodeSplitK {
        let split_slot = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {split_slot}, {cid_y}, {num_heads}, {qh};"));
        let p_t0 = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
        let mp_g = k.addr_add_u32_elem(partial_m_p.expect("partial_m"), split_slot, 4);
        let lp_g = k.addr_add_u32_elem(partial_l_p.expect("partial_l"), split_slot, 4);
        let m_store = k.reg(PtxType::F32);
        k.emit(format!("selp.f32 {m_store}, {m_glob}, 0fff800000, {p_nz_l};"));
        k.emit(format!("@{p_t0} st.global.f32 [{mp_g}], {m_store};"));
        k.emit(format!("@{p_t0} st.global.f32 [{lp_g}], {l_tot};"));

        let po_off = k.reg(PtxType::U64);
        let po_base = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {po_off}, {split_slot}, {head_dim};"));
        k.emit(format!("shl.b64 {po_off}, {po_off}, 2;"));
        k.emit(format!("add.u64 {po_base}, {out_or_partial}, {po_off};"));

        let d = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {d}, {tid};"));
        let l_wr = k.label("attn_sp_wr");
        let l_wre = k.label("attn_sp_wre");
        let p_wr = k.reg(PtxType::Pred);
        k.emit_label(&l_wr);
        k.emit(format!("setp.ge.u32 {p_wr}, {d}, {head_dim};"));
        k.bra_if(p_wr, &l_wre);
        let sum_o = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {sum_o}, 0f00000000;"));
        for w in 0..4u32 {
            let so_el = k.reg(PtxType::U32);
            let sp_w = k.reg(PtxType::U32);
            let ov = k.reg(PtxType::F32);
            k.emit(format!("add.u32 {so_el}, {d}, {};", w * 512));
            k.emit(format!("mad.lo.u32 {sp_w}, {so_el}, 4, {o_smem};"));
            k.emit(format!("ld.shared.f32 {ov}, [{sp_w}];"));
            k.emit(format!("fma.rn.f32 {sum_o}, {}, {ov}, {sum_o};", ew[w as usize]));
        }
        let op = k.addr_add_u32_elem(po_base, d, 4);
        k.emit(format!("st.global.f32 [{op}], {sum_o};"));
        k.emit(format!("add.u32 {d}, {d}, 128;"));
        k.bra(&l_wr);
        k.emit_label(&l_wre);
    } else {
        let inv_l_raw = k.reg(PtxType::F32);
        let inv_l = k.reg(PtxType::F32);
        k.emit(format!("div.rn.f32 {inv_l_raw}, 0f3f800000, {l_tot};"));
        k.emit(format!("selp.f32 {inv_l}, {inv_l_raw}, 0f00000000, {p_nz_l};"));

        let out_off = k.reg(PtxType::U64);
        let out_base = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {out_off}, {q_head_slot}, {head_dim};"));
        k.emit(format!("shl.b64 {out_off}, {out_off}, 1;"));
        k.emit(format!("add.u64 {out_base}, {out_or_partial}, {out_off};"));

        let d = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {d}, {tid};"));
        let l_wr = k.label("attn_wr");
        let l_wre = k.label("attn_wre");
        let p_wr = k.reg(PtxType::Pred);
        k.emit_label(&l_wr);
        k.emit(format!("setp.ge.u32 {p_wr}, {d}, {head_dim};"));
        k.bra_if(p_wr, &l_wre);
        let sum_o = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {sum_o}, 0f00000000;"));
        for w in 0..4u32 {
            let so_el = k.reg(PtxType::U32);
            let sp_w = k.reg(PtxType::U32);
            let ov = k.reg(PtxType::F32);
            k.emit(format!("add.u32 {so_el}, {d}, {};", w * 512));
            k.emit(format!("mad.lo.u32 {sp_w}, {so_el}, 4, {o_smem};"));
            k.emit(format!("ld.shared.f32 {ov}, [{sp_w}];"));
            k.emit(format!("fma.rn.f32 {sum_o}, {}, {ov}, {sum_o};", ew[w as usize]));
        }
        let norm_o = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {norm_o}, {sum_o}, {inv_l};"));
        let final_o = if k8v4 {
            emit_block128_fwht_f32(k, smem, tid, norm_o)
        } else {
            norm_o
        };
        let bf_o = k.f32_to_bf16(final_o);
        let op = k.addr_add_u32_elem(out_base, d, 2);
        k.emit(format!("st.global.b16 [{op}], {bf_o};"));
        k.emit(format!("add.u32 {d}, {d}, 128;"));
        k.bra(&l_wr);
        k.emit_label(&l_wre);
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

fn emit_block128_sum_reduce(k: &mut PtxKernel, red_smem: PtxReg, tid: PtxReg, val: PtxReg) -> PtxReg {
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let w_sum = k.warp_reduce_sum_f32(val);
    let wp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wp}, {wid}, 4, {red_smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{wp}], {w_sum};"));
    k.bar_sync();
    let s0 = k.reg(PtxType::F32);
    let s1 = k.reg(PtxType::F32);
    let s2 = k.reg(PtxType::F32);
    let s3 = k.reg(PtxType::F32);
    k.emit(format!(
        "ld.shared.v4.f32 {{{s0}, {s1}, {s2}, {s3}}}, [{red_smem}];"
    ));
    k.emit(format!("add.f32 {s0}, {s0}, {s1};"));
    k.emit(format!("add.f32 {s2}, {s2}, {s3};"));
    k.emit(format!("add.f32 {s0}, {s0}, {s2};"));
    s0
}

fn emit_block_fwht_256(k: &mut PtxKernel, smem: PtxReg, tid: PtxReg, head_dim: PtxReg) {
    let half_lim = k.reg(PtxType::U32);
    let p_act = k.reg(PtxType::Pred);
    k.emit(format!("shr.u32 {half_lim}, {head_dim}, 1;"));
    k.emit(format!("setp.lt.u32 {p_act}, {tid}, {half_lim};"));

    let l_done = k.label("tq_fwht_done");
    for s in 0..8u32 {
        let half_s = 1u32 << s;
        let p_run = k.reg(PtxType::Pred);
        k.emit(format!("setp.gt.u32 {p_run}, {head_dim}, {half_s};"));
        k.bra_if_not(p_run, &l_done);

        let l_skip = k.label(&format!("tq_fwht_skip_{s}"));
        k.bra_if_not(p_act, &l_skip);

        let pair_blk = k.reg(PtxType::U32);
        let pair_off = k.reg(PtxType::U32);
        let i0_hi = k.reg(PtxType::U32);
        let i0 = k.reg(PtxType::U32);
        let i1 = k.reg(PtxType::U32);
        k.emit(format!("shr.u32 {pair_blk}, {tid}, {s};"));
        k.emit(format!("and.b32 {pair_off}, {tid}, {};", half_s - 1));
        k.emit(format!("shl.b32 {i0_hi}, {pair_blk}, {};", s + 1));
        k.emit(format!("add.u32 {i0}, {i0_hi}, {pair_off};"));
        k.emit(format!("add.u32 {i1}, {i0}, {half_s};"));

        let sp0 = k.reg(PtxType::U32);
        let sp1 = k.reg(PtxType::U32);
        let va = k.reg(PtxType::F32);
        let vb = k.reg(PtxType::F32);
        let sum = k.reg(PtxType::F32);
        let diff = k.reg(PtxType::F32);
        k.emit(format!("mad.lo.u32 {sp0}, {i0}, 4, {smem};"));
        k.emit(format!("mad.lo.u32 {sp1}, {i1}, 4, {smem};"));
        k.emit(format!("ld.shared.f32 {va}, [{sp0}];"));
        k.emit(format!("ld.shared.f32 {vb}, [{sp1}];"));
        k.emit(format!("add.f32 {sum}, {va}, {vb};"));
        k.emit(format!("sub.f32 {diff}, {va}, {vb};"));
        k.emit(format!("st.shared.f32 [{sp0}], {sum};"));
        k.emit(format!("st.shared.f32 [{sp1}], {diff};"));

        k.emit_label(&l_skip);
        k.bar_sync();
    }
    k.emit_label(&l_done);
}

fn emit_tq_sign_for_dim(k: &mut PtxKernel, tq_tables: PtxReg, dim_reg: PtxReg) -> PtxReg {
    let w_idx = k.reg(PtxType::U32);
    let bit_idx = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {w_idx}, {dim_reg}, 5;"));
    k.emit(format!("and.b32 {w_idx}, {w_idx}, 7;"));
    k.emit(format!("and.b32 {bit_idx}, {dim_reg}, 31;"));
    let wp = k.addr_add_u32_elem(tq_tables, w_idx, 4);
    let word = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {word}, [{wp}];"));
    let sh = k.reg(PtxType::U32);
    let bit = k.reg(PtxType::U32);
    let p_neg = k.reg(PtxType::Pred);
    let sgn = k.reg(PtxType::F32);
    k.emit(format!("shr.u32 {sh}, {word}, {bit_idx};"));
    k.emit(format!("and.b32 {bit}, {sh}, 1;"));
    k.emit(format!("setp.ne.u32 {p_neg}, {bit}, 0;"));
    k.emit(format!("selp.f32 {sgn}, 0fbf800000, 0f3f800000, {p_neg};"));
    sgn
}

fn emit_qk_norm_rope_tq_kv_append(k: &mut PtxKernel) {
    let q_buf = k.param_u64("q_buf");
    let k_in = k.param_u64("k_in");
    let v_in = k.param_u64("v_in");
    let q_bias = k.param_u64("q_bias");
    let k_bias = k.param_u64("k_bias");
    let v_bias = k.param_u64("v_bias");
    let q_norm_w = k.param_u64("q_norm_w");
    let k_norm_w = k.param_u64("k_norm_w");
    let inv_freq = k.param_u64("inv_freq");
    let k_pool = k.param_u64("k_pool");
    let v_pool = k.param_u64("v_pool");
    let k_scales = k.param_u64("k_scales");
    let v_scales = k.param_u64("v_scales");
    let ov_k = k.param_u64("ov_k");
    let ov_v = k.param_u64("ov_v");
    let ov_tags = k.param_u64("ov_tags");
    let tq_tables = k.param_u64("tq_tables");
    let page_table = k.param_u64("page_table");
    let pos_ptr = k.param_u64("pos_ptr");
    let pos_imm = k.param_u32("pos_imm");
    let t_count = k.param_u32("t_count");
    let num_heads = k.param_u32("num_heads");
    let num_kv_heads = k.param_u32("num_kv_heads");
    let head_dim = k.param_u32("head_dim");
    let rotary_dim = k.param_u32("rotary_dim");
    let slot_id = k.param_u32("slot_id");
    let tq_bits = k.param_u32("tq_bits");
    let eps = k.param_f32("eps");
    let add_one = k.param_f32("add_one");
    let flags = k.param_u32("flags");

    k.set_maxntid(128);
    // SMEM: 2048 B head buffer (512 f32) + 2048 B reduction scratch.
    let smem = k.static_smem_u32(4096);
    let red_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {red_smem}, {smem}, 2048;"));

    let tid = k.tid_x();
    let lane = k.lane_id(tid);
    let blk = k.ctaid_x();
    let t_idx = k.ctaid_y();

    let total_blks = k.reg(PtxType::U32);
    let two_kv = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {two_kv}, {num_kv_heads}, 1;"));
    k.emit(format!("add.u32 {total_blks}, {num_heads}, {two_kv};"));

    let l_done = k.label("tq_qk_done");
    let p_t = k.reg(PtxType::Pred);
    let p_b = k.reg(PtxType::Pred);
    let p_hd_gt = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);
    k.emit(format!("setp.ge.u32 {p_b}, {blk}, {total_blks};"));
    k.bra_if(p_b, &l_done);
    k.emit(format!("setp.gt.u32 {p_hd_gt}, {head_dim}, 256;"));
    k.bra_if(p_hd_gt, &l_done);
    k.pdl_wait();

    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));

    let p_pos_ptr = k.reg(PtxType::Pred);
    let base_pos = k.reg(PtxType::U32);
    let pos = k.reg(PtxType::U32);
    k.emit(format!("setp.ne.u64 {p_pos_ptr}, {pos_ptr}, 0;"));
    k.emit(format!("mov.u32 {base_pos}, {pos_imm};"));
    k.emit(format!("@{p_pos_ptr} ld.global.nc.u32 {base_pos}, [{pos_ptr}];"));
    k.emit(format!("add.u32 {pos}, {base_pos}, {t_idx};"));

    let b0 = k.reg(PtxType::U32);
    let b1 = k.reg(PtxType::U32);
    let b2 = k.reg(PtxType::U32);
    let b3 = k.reg(PtxType::U32);
    let p_neox = k.reg(PtxType::Pred);
    let p_vnorm = k.reg(PtxType::Pred);
    let p_keqv = k.reg(PtxType::Pred);
    let p_prop = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {b0}, {flags}, 1;"));
    k.emit(format!("and.b32 {b1}, {flags}, 2;"));
    k.emit(format!("and.b32 {b2}, {flags}, 4;"));
    k.emit(format!("and.b32 {b3}, {flags}, 8;"));
    k.emit(format!("setp.ne.u32 {p_neox}, {b0}, 0;"));
    k.emit(format!("setp.ne.u32 {p_vnorm}, {b1}, 0;"));
    k.emit(format!("setp.ne.u32 {p_keqv}, {b2}, 0;"));
    k.emit(format!("setp.ne.u32 {p_prop}, {b3}, 0;"));

    let cut_k = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {cut_k}, {num_heads}, {num_kv_heads};"));
    let p_is_q = k.reg(PtxType::Pred);
    let p_is_qk = k.reg(PtxType::Pred);
    let p_is_v = k.reg(PtxType::Pred);
    let p_is_k = k.reg(PtxType::Pred);
    let not_q = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_is_q}, {blk}, {num_heads};"));
    k.emit(format!("setp.lt.u32 {p_is_qk}, {blk}, {cut_k};"));
    k.emit(format!("setp.ge.u32 {p_is_v}, {blk}, {cut_k};"));
    k.emit(format!("not.pred {not_q}, {p_is_q};"));
    k.emit(format!("and.pred {p_is_k}, {p_is_qk}, {not_q};"));

    let kh_k = k.reg(PtxType::U32);
    let kh_v = k.reg(PtxType::U32);
    let kh = k.reg(PtxType::U32);
    let h_idx = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {kh_k}, {blk}, {num_heads};"));
    k.emit(format!("sub.u32 {kh_v}, {blk}, {cut_k};"));
    k.emit(format!("selp.u32 {kh}, {kh_v}, {kh_k}, {p_is_v};"));
    k.emit(format!("selp.u32 {h_idx}, {blk}, {kh}, {p_is_q};"));

    let n_heads_sel = k.reg(PtxType::U32);
    let p_use_v_src = k.reg(PtxType::Pred);
    let not_keqv = k.reg(PtxType::Pred);
    k.emit(format!("not.pred {not_keqv}, {p_keqv};"));
    k.emit(format!("and.pred {p_use_v_src}, {p_is_v}, {not_keqv};"));
    k.emit(format!("selp.u32 {n_heads_sel}, {num_heads}, {num_kv_heads}, {p_is_q};"));

    let t_h_off = k.reg(PtxType::U64);
    let h64 = k.reg(PtxType::U64);
    let hd64 = k.reg(PtxType::U64);
    let src_el = k.reg(PtxType::U64);
    let src_boff = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {t_h_off}, {t_idx}, {n_heads_sel};"));
    k.emit(format!("cvt.u64.u32 {h64}, {h_idx};"));
    k.emit(format!("add.u64 {t_h_off}, {t_h_off}, {h64};"));
    k.emit(format!("cvt.u64.u32 {hd64}, {head_dim};"));
    k.emit(format!("mul.lo.u64 {src_el}, {t_h_off}, {hd64};"));
    k.emit(format!("shl.b64 {src_boff}, {src_el}, 1;"));

    let src_base0 = k.reg(PtxType::U64);
    let src_base = k.reg(PtxType::U64);
    k.emit(format!("selp.u64 {src_base0}, {q_buf}, {k_in}, {p_is_q};"));
    k.emit(format!("selp.u64 {src_base0}, {v_in}, {src_base0}, {p_use_v_src};"));
    k.emit(format!("add.u64 {src_base}, {src_base0}, {src_boff};"));

    let bias_base0 = k.reg(PtxType::U64);
    let bias_off = k.reg(PtxType::U64);
    let bias_base = k.reg(PtxType::U64);
    let p_has_bias = k.reg(PtxType::Pred);
    k.emit(format!("selp.u64 {bias_base0}, {q_bias}, {k_bias}, {p_is_q};"));
    k.emit(format!("selp.u64 {bias_base0}, {v_bias}, {bias_base0}, {p_use_v_src};"));
    k.emit(format!("setp.ne.u64 {p_has_bias}, {bias_base0}, 0;"));
    k.emit(format!("mul.wide.u32 {bias_off}, {h_idx}, {head_dim};"));
    k.emit(format!("shl.b64 {bias_off}, {bias_off}, 2;"));
    k.emit(format!("add.u64 {bias_base}, {bias_base0}, {bias_off};"));

    let norm_w_base = k.reg(PtxType::U64);
    let p_has_norm_w = k.reg(PtxType::Pred);
    let p_apply_norm = k.reg(PtxType::Pred);
    let p_use_vnorm_only = k.reg(PtxType::Pred);
    k.emit(format!("selp.u64 {norm_w_base}, {q_norm_w}, {k_norm_w}, {p_is_q};"));
    k.emit(format!("selp.u64 {norm_w_base}, 0, {norm_w_base}, {p_is_v};"));
    k.emit(format!("setp.ne.u64 {p_has_norm_w}, {norm_w_base}, 0;"));
    k.emit(format!("and.pred {p_use_vnorm_only}, {p_is_v}, {p_vnorm};"));
    k.emit(format!("or.pred {p_apply_norm}, {p_has_norm_w}, {p_use_vnorm_only};"));

    let sq = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sq}, 0f00000000;"));
    let d = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_ld = k.label("tq_qk_ld");
    let l_lde = k.label("tq_qk_lde");
    let p_ld = k.reg(PtxType::Pred);
    k.emit_label(&l_ld);
    k.emit(format!("setp.ge.u32 {p_ld}, {d}, {head_dim};"));
    k.bra_if(p_ld, &l_lde);
    let sp_in = k.addr_add_u32_elem(src_base, d, 2);
    let raw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {raw}, [{sp_in}];"));
    let val = k.bf16_to_f32(raw);
    let bval = k.reg(PtxType::F32);
    let v_sum = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {bval}, 0f00000000;"));
    let bp = k.addr_add_u32_elem(bias_base, d, 4);
    k.emit(format!("@{p_has_bias} ld.global.nc.f32 {bval}, [{bp}];"));
    k.emit(format!("add.f32 {v_sum}, {val}, {bval};"));
    let sm_p = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sm_p}, {d}, 4, {smem};"));
    k.emit(format!("st.shared.f32 [{sm_p}], {v_sum};"));
    k.emit(format!("fma.rn.f32 {sq}, {v_sum}, {v_sum}, {sq};"));
    k.emit(format!("add.u32 {d}, {d}, 128;"));
    k.bra(&l_ld);
    k.emit_label(&l_lde);
    k.bar_sync();

    let l_after_norm = k.label("tq_qk_after_norm");
    k.bra_if_not(p_apply_norm, &l_after_norm);
    {
        let tot_b = emit_block128_sum_reduce(k, red_smem, tid, sq);
        let hf = k.reg(PtxType::F32);
        let mean = k.reg(PtxType::F32);
        let mean_eps = k.reg(PtxType::F32);
        let inv = k.reg(PtxType::F32);
        k.emit(format!("cvt.rn.f32.u32 {hf}, {head_dim};"));
        k.emit(format!("div.rn.f32 {mean}, {tot_b}, {hf};"));
        k.emit(format!("add.f32 {mean_eps}, {mean}, {eps};"));
        k.emit(format!("rsqrt.approx.ftz.f32 {inv}, {mean_eps};"));

        k.emit(format!("mov.u32 {d}, {tid};"));
        let l_nrm = k.label("tq_qk_nrm");
        let l_nrme = k.label("tq_qk_nrme");
        let p_nrm = k.reg(PtxType::Pred);
        k.emit_label(&l_nrm);
        k.emit(format!("setp.ge.u32 {p_nrm}, {d}, {head_dim};"));
        k.bra_if(p_nrm, &l_nrme);
        let sm_p2 = k.reg(PtxType::U32);
        let x_cur = k.reg(PtxType::F32);
        k.emit(format!("mad.lo.u32 {sm_p2}, {d}, 4, {smem};"));
        k.emit(format!("ld.shared.f32 {x_cur}, [{sm_p2}];"));
        let w_val = k.reg(PtxType::F32);
        let w_plus = k.reg(PtxType::F32);
        let w_sc = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {w_val}, 0f00000000;"));
        let nwp = k.addr_add_u32_elem(norm_w_base, d, 4);
        k.emit(format!("@{p_has_norm_w} ld.global.nc.f32 {w_val}, [{nwp}];"));
        k.emit(format!("add.f32 {w_plus}, {w_val}, {add_one};"));
        k.emit(format!("selp.f32 {w_sc}, {w_plus}, 0f3f800000, {p_has_norm_w};"));
        let x_out = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {x_out}, {x_cur}, {inv};"));
        k.emit(format!("mul.f32 {x_out}, {x_out}, {w_sc};"));
        k.emit(format!("st.shared.f32 [{sm_p2}], {x_out};"));
        k.emit(format!("add.u32 {d}, {d}, 128;"));
        k.bra(&l_nrm);
        k.emit_label(&l_nrme);
        k.bar_sync();
    }
    k.emit_label(&l_after_norm);

    let l_after_rope = k.label("tq_qk_after_rope");
    k.bra_if(p_is_v, &l_after_rope);
    {
        let half_d = k.reg(PtxType::U32);
        let pairs = k.reg(PtxType::U32);
        let pos_f = k.reg(PtxType::F32);
        k.emit(format!("shr.u32 {half_d}, {head_dim}, 1;"));
        k.emit(format!("shr.u32 {pairs}, {rotary_dim}, 1;"));
        k.emit(format!("min.u32 {pairs}, {pairs}, {half_d};"));
        k.emit(format!("cvt.rn.f32.u32 {pos_f}, {pos};"));
        let stride_neox = k.reg(PtxType::U32);
        k.emit(format!("selp.u32 {stride_neox}, {half_d}, {pairs}, {p_prop};"));

        let i = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {i}, {tid};"));
        let l_rp = k.label("tq_qk_rp");
        let l_rpe = k.label("tq_qk_rpe");
        let p_rp = k.reg(PtxType::Pred);
        k.emit_label(&l_rp);
        k.emit(format!("setp.ge.u32 {p_rp}, {i}, {pairs};"));
        k.bra_if(p_rp, &l_rpe);

        let ifp = k.addr_add_u32_elem(inv_freq, i, 4);
        let freq = k.reg(PtxType::F32);
        let angle = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {freq}, [{ifp}];"));
        k.emit(format!("mul.f32 {angle}, {pos_f}, {freq};"));
        let (sin_v, cos_v) = k.sin_cos_f32(angle);

        let i2 = k.reg(PtxType::U32);
        let i2p1 = k.reg(PtxType::U32);
        let n_idx1 = k.reg(PtxType::U32);
        let idx0 = k.reg(PtxType::U32);
        let idx1 = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {i2}, {i}, 1;"));
        k.emit(format!("add.u32 {i2p1}, {i2}, 1;"));
        k.emit(format!("add.u32 {n_idx1}, {i}, {stride_neox};"));
        k.emit(format!("selp.u32 {idx0}, {i}, {i2}, {p_neox};"));
        k.emit(format!("selp.u32 {idx1}, {n_idx1}, {i2p1}, {p_neox};"));

        let p0 = k.reg(PtxType::U32);
        let p1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {p0}, {idx0}, 4, {smem};"));
        k.emit(format!("mad.lo.u32 {p1}, {idx1}, 4, {smem};"));
        let x0 = k.reg(PtxType::F32);
        let x1 = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {x0}, [{p0}];"));
        k.emit(format!("ld.shared.f32 {x1}, [{p1}];"));

        let x0_c = k.reg(PtxType::F32);
        let n_x1s = k.reg(PtxType::F32);
        let y0 = k.reg(PtxType::F32);
        let x0_s = k.reg(PtxType::F32);
        let y1 = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {x0_c}, {x0}, {cos_v};"));
        k.emit(format!("mul.f32 {n_x1s}, {x1}, {sin_v};"));
        k.emit(format!("sub.f32 {y0}, {x0_c}, {n_x1s};"));
        k.emit(format!("mul.f32 {x0_s}, {x0}, {sin_v};"));
        k.emit(format!("fma.rn.f32 {y1}, {x1}, {cos_v}, {x0_s};"));
        k.emit(format!("st.shared.f32 [{p0}], {y0};"));
        k.emit(format!("st.shared.f32 [{p1}], {y1};"));
        k.emit(format!("add.u32 {i}, {i}, 128;"));
        k.bra(&l_rp);
        k.emit_label(&l_rpe);
        k.bar_sync();
    }
    k.emit_label(&l_after_rope);

    // Apply random signs in SMEM and compute orthonormal FWHT H_D / sqrt(D).
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_sg = k.label("tq_qk_sgn");
    let l_sge = k.label("tq_qk_sgne");
    let p_sg = k.reg(PtxType::Pred);
    k.emit_label(&l_sg);
    k.emit(format!("setp.ge.u32 {p_sg}, {d}, {head_dim};"));
    k.bra_if(p_sg, &l_sge);
    let sgn = emit_tq_sign_for_dim(k, tq_tables, d);
    let smp = k.reg(PtxType::U32);
    let xv = k.reg(PtxType::F32);
    k.emit(format!("mad.lo.u32 {smp}, {d}, 4, {smem};"));
    k.emit(format!("ld.shared.f32 {xv}, [{smp}];"));
    k.emit(format!("mul.f32 {xv}, {xv}, {sgn};"));
    k.emit(format!("st.shared.f32 [{smp}], {xv};"));
    k.emit(format!("add.u32 {d}, {d}, 128;"));
    k.bra(&l_sg);
    k.emit_label(&l_sge);
    k.bar_sync();

    emit_block_fwht_256(k, smem, tid, head_dim);

    let hd_f = k.reg(PtxType::F32);
    let sqrt_d = k.reg(PtxType::F32);
    let inv_sqrt_d = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {hd_f}, {head_dim};"));
    k.emit(format!("sqrt.rn.f32 {sqrt_d}, {hd_f};"));
    k.emit(format!("rsqrt.approx.ftz.f32 {inv_sqrt_d}, {hd_f};"));

    // For Q heads: write rotated BF16 query vectors directly and return.
    let l_kv_path = k.label("tq_kv_path");
    k.bra_if_not(p_is_q, &l_kv_path);
    {
        let dst_q = k.reg(PtxType::U64);
        k.emit(format!("add.u64 {dst_q}, {q_buf}, {src_boff};"));
        k.emit(format!("mov.u32 {d}, {tid};"));
        let l_qs = k.label("tq_q_st");
        let l_qse = k.label("tq_q_ste");
        let p_qs = k.reg(PtxType::Pred);
        k.emit_label(&l_qs);
        k.emit(format!("setp.ge.u32 {p_qs}, {d}, {head_dim};"));
        k.bra_if(p_qs, &l_qse);
        let smp_q = k.reg(PtxType::U32);
        let vq = k.reg(PtxType::F32);
        k.emit(format!("mad.lo.u32 {smp_q}, {d}, 4, {smem};"));
        k.emit(format!("ld.shared.f32 {vq}, [{smp_q}];"));
        k.emit(format!("mul.f32 {vq}, {vq}, {inv_sqrt_d};"));
        let bf_q = k.f32_to_bf16(vq);
        let qp = k.addr_add_u32_elem(dst_q, d, 2);
        k.emit(format!("st.global.b16 [{qp}], {bf_q};"));
        k.emit(format!("add.u32 {d}, {d}, 128;"));
        k.bra(&l_qs);
        k.emit_label(&l_qse);
        k.bra(&l_done);
    }
    k.emit_label(&l_kv_path);

    // K / V path: store exact f16 rotated vector into 4-sink + 128-window overlay, then quantize to TQ bit-planes.
    let p_lt4 = k.reg(PtxType::Pred);
    let pos_mask = k.reg(PtxType::U32);
    let win_slot = k.reg(PtxType::U32);
    let ov_slot = k.reg(PtxType::U32);
    k.emit(format!("setp.lt.u32 {p_lt4}, {pos}, 4;"));
    k.emit(format!("and.b32 {pos_mask}, {pos}, 127;"));
    k.emit(format!("add.u32 {win_slot}, {pos_mask}, 4;"));
    k.emit(format!("selp.u32 {ov_slot}, {pos}, {win_slot}, {p_lt4};"));

    let slot_x132 = k.reg(PtxType::U64);
    let ov_slot64 = k.reg(PtxType::U64);
    let ov_row_s = k.reg(PtxType::U64);
    let ov_head_idx = k.reg(PtxType::U64);
    let ov_elem_boff = k.reg(PtxType::U64);
    let ov_dst_base = k.reg(PtxType::U64);
    let ov_dst = k.reg(PtxType::U64);
    let nkv64 = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {slot_x132}, {slot_id}, 132;"));
    k.emit(format!("cvt.u64.u32 {ov_slot64}, {ov_slot};"));
    k.emit(format!("add.u64 {ov_row_s}, {slot_x132}, {ov_slot64};"));
    k.emit(format!("cvt.u64.u32 {nkv64}, {num_kv_heads};"));
    k.emit(format!("mul.lo.u64 {ov_head_idx}, {ov_row_s}, {nkv64};"));
    k.emit(format!("add.u64 {ov_head_idx}, {ov_head_idx}, {h64};"));
    k.emit(format!("mul.lo.u64 {ov_elem_boff}, {ov_head_idx}, {hd64};"));
    k.emit(format!("shl.b64 {ov_elem_boff}, {ov_elem_boff}, 1;"));
    k.emit(format!("selp.u64 {ov_dst_base}, {ov_k}, {ov_v}, {p_is_k};"));
    k.emit(format!("add.u64 {ov_dst}, {ov_dst_base}, {ov_elem_boff};"));

    let is_v_u = k.reg(PtxType::U32);
    let ov_tag_slot = k.reg(PtxType::U64);
    let ov_tag_idx = k.reg(PtxType::U64);
    let ov_tag_boff = k.reg(PtxType::U64);
    let ov_tag_ptr = k.reg(PtxType::U64);
    k.emit(format!("selp.u32 {is_v_u}, 1, 0, {p_is_v};"));
    k.emit(format!("shl.b64 {ov_tag_slot}, {ov_head_idx}, 1;"));
    let iv64 = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {iv64}, {is_v_u};"));
    k.emit(format!("add.u64 {ov_tag_idx}, {ov_tag_slot}, {iv64};"));
    k.emit(format!("shl.b64 {ov_tag_boff}, {ov_tag_idx}, 2;"));
    k.emit(format!("add.u64 {ov_tag_ptr}, {ov_tags}, {ov_tag_boff};"));
    k.emit(format!("@{p_t0} st.global.u32 [{ov_tag_ptr}], {pos};"));

    // Load y_rot for pass 0 (d = tid) and pass 1 (d = tid + 128), write f16 overlay, and accumulate norm_sq.
    let norm_sq = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {norm_sq}, 0f00000000;"));
    let mut y_vals = [PtxReg { id: 0, ty: PtxType::F32 }; 2];
    let mut d_vals = [PtxReg { id: 0, ty: PtxType::U32 }; 2];
    let mut p_d_vals = [PtxReg { id: 0, ty: PtxType::Pred }; 2];
    for pass in 0..2usize {
        y_vals[pass] = k.reg(PtxType::F32);
        d_vals[pass] = k.reg(PtxType::U32);
        p_d_vals[pass] = k.reg(PtxType::Pred);
        if pass == 0 {
            k.emit(format!("mov.u32 {}, {tid};", d_vals[0]));
        } else {
            k.emit(format!("add.u32 {}, {tid}, 128;", d_vals[1]));
        }
        k.emit(format!("setp.lt.u32 {}, {}, {head_dim};", p_d_vals[pass], d_vals[pass]));
        k.emit(format!("mov.f32 {}, 0f00000000;", y_vals[pass]));
        let l_sk = k.label(&format!("tq_ov_sk_{pass}"));
        k.bra_if_not(p_d_vals[pass], &l_sk);
        let sp = k.reg(PtxType::U32);
        let raw_y = k.reg(PtxType::F32);
        k.emit(format!("mad.lo.u32 {sp}, {}, 4, {smem};", d_vals[pass]));
        k.emit(format!("ld.shared.f32 {raw_y}, [{sp}];"));
        k.emit(format!("mul.f32 {}, {raw_y}, {inv_sqrt_d};", y_vals[pass]));
        k.emit(format!(
            "fma.rn.f32 {norm_sq}, {}, {}, {norm_sq};",
            y_vals[pass], y_vals[pass]
        ));
        let h_ov = k.reg(PtxType::B16);
        let ovp = k.addr_add_u32_elem(ov_dst, d_vals[pass], 2);
        k.emit(format!("cvt.rn.f16.f32 {h_ov}, {};", y_vals[pass]));
        k.emit(format!("st.global.b16 [{ovp}], {h_ov};"));
        k.emit_label(&l_sk);
    }

    let tot_norm_sq = emit_block128_sum_reduce(k, red_smem, tid, norm_sq);
    let y_norm = k.reg(PtxType::F32);
    let p_nz_y = k.reg(PtxType::Pred);
    let u_scale = k.reg(PtxType::F32);
    let u_scale_raw = k.reg(PtxType::F32);
    k.emit(format!("sqrt.rn.f32 {y_norm}, {tot_norm_sq};"));
    k.emit(format!("setp.gt.f32 {p_nz_y}, {y_norm}, 0f2b8cbccc;")); // 1e-12
    k.emit(format!("div.rn.f32 {u_scale_raw}, {sqrt_d}, {y_norm};"));
    k.emit(format!("selp.f32 {u_scale}, {u_scale_raw}, 0f00000000, {p_nz_y};"));

    let p_tq5 = k.reg(PtxType::Pred);
    let p_tq6 = k.reg(PtxType::Pred);
    let tq5_base = k.reg(PtxType::U64);
    let tq6_base = k.reg(PtxType::U64);
    let cent_base = k.reg(PtxType::U64);
    k.emit(format!("setp.eq.u32 {p_tq5}, {tq_bits}, 5;"));
    k.emit(format!("setp.eq.u32 {p_tq6}, {tq_bits}, 6;"));
    k.emit(format!("add.u64 {tq5_base}, {tq_tables}, 32;"));
    k.emit(format!("add.u64 {tq6_base}, {tq_tables}, 160;"));
    k.emit(format!("selp.u64 {cent_base}, {tq5_base}, {tq6_base}, {p_tq5};"));

    let page_idx = k.reg(PtxType::U32);
    let slot_in_page = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {page_idx}, {pos}, 6;"));
    k.emit(format!("and.b32 {slot_in_page}, {pos}, 63;"));
    let ptp = k.addr_add_u32_elem(page_table, page_idx, 4);
    let phys_page = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {phys_page}, [{ptp}];"));

    let kv_page_head = k.reg(PtxType::U64);
    let kv_slots = k.reg(PtxType::U64);
    let sp64 = k.reg(PtxType::U64);
    let vec_idx = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {kv_page_head}, {phys_page}, {num_kv_heads};"));
    k.emit(format!("add.u64 {kv_page_head}, {kv_page_head}, {h64};"));
    k.emit(format!("shl.b64 {kv_slots}, {kv_page_head}, 6;"));
    k.emit(format!("cvt.u64.u32 {sp64}, {slot_in_page};"));
    k.emit(format!("add.u64 {vec_idx}, {kv_slots}, {sp64};"));

    let pool_dst = k.reg(PtxType::U64);
    let scale_dst = k.reg(PtxType::U64);
    k.emit(format!("selp.u64 {pool_dst}, {k_pool}, {v_pool}, {p_is_k};"));
    k.emit(format!("selp.u64 {scale_dst}, {k_scales}, {v_scales}, {p_is_k};"));

    let n_groups = k.reg(PtxType::U32);
    let n_groups64 = k.reg(PtxType::U64);
    let tqb64 = k.reg(PtxType::U64);
    let vec_grp = k.reg(PtxType::U64);
    k.emit(format!("shr.u32 {n_groups}, {head_dim}, 5;"));
    k.emit(format!("cvt.u64.u32 {n_groups64}, {n_groups};"));
    k.emit(format!("cvt.u64.u32 {tqb64}, {tq_bits};"));
    k.emit(format!("mul.lo.u64 {vec_grp}, {vec_idx}, {n_groups64};"));

    let lane7 = k.reg(PtxType::U32);
    let lo4_sh = k.reg(PtxType::U32);
    let w_lo_idx = k.reg(PtxType::U32);
    let p_lo_wr = k.reg(PtxType::Pred);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {lane7}, {lane}, 7;"));
    k.emit(format!("shl.b32 {lo4_sh}, {lane7}, 2;"));
    k.emit(format!("shr.u32 {w_lo_idx}, {lane}, 3;"));
    k.emit(format!("setp.eq.u32 {p_lo_wr}, {lane7}, 0;"));
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));

    let mu_sq_loc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {mu_sq_loc}, 0f00000000;"));

    for pass in 0..2usize {
        let l_skip_pass = k.label(&format!("tq_q_skip_p_{pass}"));
        if pass == 1 {
            let p_hd256 = k.reg(PtxType::Pred);
            k.emit(format!("setp.gt.u32 {p_hd256}, {head_dim}, 128;"));
            k.bra_if_not(p_hd256, &l_skip_pass);
        }

        let u_val = k.reg(PtxType::F32);
        let code = k.reg(PtxType::U32);
        k.emit(format!("mul.f32 {u_val}, {}, {u_scale};", y_vals[pass]));
        k.emit(format!("mov.u32 {code}, 0;"));

        let l_after_search = k.label(&format!("tq_q_srch_end_{pass}"));
        k.bra_if_not(p_d_vals[pass], &l_after_search);
        for step in [32u32, 16, 8, 4, 2, 1] {
            let i0 = k.reg(PtxType::U32);
            let i1 = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {i1}, {code}, {step};"));
            k.emit(format!("sub.u32 {i0}, {i1}, 1;"));
            let c0p = k.addr_add_u32_elem(cent_base, i0, 4);
            let c1p = k.addr_add_u32_elem(cent_base, i1, 4);
            let m0 = k.reg(PtxType::F32);
            let m1 = k.reg(PtxType::F32);
            let sum = k.reg(PtxType::F32);
            let mid = k.reg(PtxType::F32);
            let p_gt = k.reg(PtxType::Pred);
            k.emit(format!("ld.global.nc.f32 {m0}, [{c0p}];"));
            k.emit(format!("ld.global.nc.f32 {m1}, [{c1p}];"));
            k.emit(format!("add.f32 {sum}, {m0}, {m1};"));
            k.emit(format!("mul.f32 {mid}, {sum}, 0f3f000000;"));
            k.emit(format!("setp.gt.f32 {p_gt}, {u_val}, {mid};"));
            if step == 32 {
                let p_step = k.reg(PtxType::Pred);
                k.emit(format!("and.pred {p_step}, {p_gt}, {p_tq6};"));
                k.emit(format!("@{p_step} add.u32 {code}, {code}, 32;"));
            } else {
                k.emit(format!("@{p_gt} add.u32 {code}, {code}, {step};"));
            }
        }
        let cp = k.addr_add_u32_elem(cent_base, code, 4);
        let mu = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {mu}, [{cp}];"));
        k.emit(format!("fma.rn.f32 {mu_sq_loc}, {mu}, {mu}, {mu_sq_loc};"));
        k.emit_label(&l_after_search);

        // Pack per-32-element group bit-planes across warp lanes (`1 warp == 32 elements == 1 group`).
        let g_idx = k.reg(PtxType::U32);
        let g64 = k.reg(PtxType::U64);
        let g_tot = k.reg(PtxType::U64);
        let blk_idx = k.reg(PtxType::U64);
        let blk_boff = k.reg(PtxType::U64);
        let blk_ptr = k.reg(PtxType::U64);
        k.emit(format!("shr.u32 {g_idx}, {}, 5;", d_vals[pass]));
        k.emit(format!("cvt.u64.u32 {g64}, {g_idx};"));
        k.emit(format!("add.u64 {g_tot}, {vec_grp}, {g64};"));
        k.emit(format!("mul.lo.u64 {blk_idx}, {g_tot}, {tqb64};"));
        k.emit(format!("shl.b64 {blk_boff}, {blk_idx}, 2;"));
        k.emit(format!("add.u64 {blk_ptr}, {pool_dst}, {blk_boff};"));

        let lo4 = k.reg(PtxType::U32);
        let lo4_w = k.reg(PtxType::U32);
        k.emit(format!("and.b32 {lo4}, {code}, 15;"));
        k.emit(format!("shl.b32 {lo4_w}, {lo4}, {lo4_sh};"));
        for mask in [1u32, 2, 4] {
            let peer = k.reg(PtxType::U32);
            k.emit(format!("shfl.sync.bfly.b32 {peer}, {lo4_w}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("or.b32 {lo4_w}, {lo4_w}, {peer};"));
        }
        let p_wr_lo = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_wr_lo}, {p_lo_wr}, {};", p_d_vals[pass]));
        let wlo_ptr = k.addr_add_u32_elem(blk_ptr, w_lo_idx, 4);
        k.emit(format!("@{p_wr_lo} st.global.u32 [{wlo_ptr}], {lo4_w};"));

        let b4 = k.reg(PtxType::U32);
        let b4_w = k.reg(PtxType::U32);
        k.emit(format!("bfe.u32 {b4}, {code}, 4, 1;"));
        k.emit(format!("shl.b32 {b4_w}, {b4}, {lane};"));
        for mask in [1u32, 2, 4, 8, 16] {
            let peer = k.reg(PtxType::U32);
            k.emit(format!("shfl.sync.bfly.b32 {peer}, {b4_w}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("or.b32 {b4_w}, {b4_w}, {peer};"));
        }
        let p_wr_b4 = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_wr_b4}, {p_l0}, {};", p_d_vals[pass]));
        let b4_ptr = k.reg(PtxType::U64);
        k.emit(format!("add.u64 {b4_ptr}, {blk_ptr}, 16;"));
        k.emit(format!("@{p_wr_b4} st.global.u32 [{b4_ptr}], {b4_w};"));

        let b5 = k.reg(PtxType::U32);
        let b5_w = k.reg(PtxType::U32);
        k.emit(format!("bfe.u32 {b5}, {code}, 5, 1;"));
        k.emit(format!("shl.b32 {b5_w}, {b5}, {lane};"));
        for mask in [1u32, 2, 4, 8, 16] {
            let peer = k.reg(PtxType::U32);
            k.emit(format!("shfl.sync.bfly.b32 {peer}, {b5_w}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("or.b32 {b5_w}, {b5_w}, {peer};"));
        }
        let p_wr_b5_0 = k.reg(PtxType::Pred);
        let p_wr_b5 = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_wr_b5_0}, {p_wr_b4}, {p_tq6};"));
        k.emit(format!("mov.pred {p_wr_b5}, {p_wr_b5_0};"));
        let b5_ptr = k.reg(PtxType::U64);
        k.emit(format!("add.u64 {b5_ptr}, {blk_ptr}, 20;"));
        k.emit(format!("@{p_wr_b5} st.global.u32 [{b5_ptr}], {b5_w};"));

        k.emit_label(&l_skip_pass);
    }

    let mu_sq = emit_block128_sum_reduce(k, red_smem, tid, mu_sq_loc);
    let p_nz_mu = k.reg(PtxType::Pred);
    let p_sc_ok = k.reg(PtxType::Pred);
    let rsqrt_mu = k.reg(PtxType::F32);
    let sc_raw = k.reg(PtxType::F32);
    let sc_f32 = k.reg(PtxType::F32);
    let sc_f16 = k.reg(PtxType::B16);
    k.emit(format!("setp.gt.f32 {p_nz_mu}, {mu_sq}, 0f2b8cbccc;"));
    k.emit(format!("and.pred {p_sc_ok}, {p_nz_y}, {p_nz_mu};"));
    k.emit(format!("rsqrt.approx.ftz.f32 {rsqrt_mu}, {mu_sq};"));
    k.emit(format!("mul.f32 {sc_raw}, {y_norm}, {rsqrt_mu};"));
    k.emit(format!("selp.f32 {sc_f32}, {sc_raw}, 0f00000000, {p_sc_ok};"));
    k.emit(format!("cvt.rn.f16.f32 {sc_f16}, {sc_f32};"));
    let sc_ptr = k.reg(PtxType::U64);
    let sc_off64 = k.reg(PtxType::U64);
    k.emit(format!("shl.b64 {sc_off64}, {vec_idx}, 1;"));
    k.emit(format!("add.u64 {sc_ptr}, {scale_dst}, {sc_off64};"));
    k.emit(format!("@{p_t0} st.global.b16 [{sc_ptr}], {sc_f16};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

fn emit_paged_gqa_tq_attn_body(k: &mut PtxKernel, prefill: bool) {
    let q = k.param_u64("q");
    let k_pool = k.param_u64("k_pool");
    let v_pool = k.param_u64("v_pool");
    let k_scales = k.param_u64("k_scales");
    let v_scales = k.param_u64("v_scales");
    let ov_k = k.param_u64("ov_k");
    let ov_v = k.param_u64("ov_v");
    let ov_tags = k.param_u64("ov_tags");
    let tq_tables = k.param_u64("tq_tables");
    let page_table = k.param_u64("page_table");
    let out = k.param_u64("out");
    let (seq_len_ptr_p, seq_len_imm_p, start_pos_p, t_count_p) = if prefill {
        (None, None, Some(k.param_u32("start_pos")), Some(k.param_u32("t_count")))
    } else {
        (Some(k.param_u64("seq_len_ptr")), Some(k.param_u32("seq_len_imm")), None, None)
    };
    let num_heads = k.param_u32("num_heads");
    let num_kv_heads = k.param_u32("num_kv_heads");
    let head_dim = k.param_u32("head_dim");
    let window_size = k.param_u32("window_size");
    let slot_id = k.param_u32("slot_id");
    let tq_bits = k.param_u32("tq_bits");
    let scale = k.param_f32("scale");
    let softcap = k.param_f32("softcap");

    k.set_maxntid(128);
    // SMEM: 1024 B q_smem[256] + 4096 B o_smem[4][256] + 64 B (warp_m[4], warp_l[4]) = 5184 B.
    let smem = k.static_smem_u32(5184);
    let o_smem = k.reg(PtxType::U32);
    let m_smem = k.reg(PtxType::U32);
    let l_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {o_smem}, {smem}, 1024;"));
    k.emit(format!("add.u32 {m_smem}, {smem}, 5120;"));
    k.emit(format!("add.u32 {l_smem}, {smem}, 5136;"));

    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let qh = k.ctaid_x();
    let cid_y = k.ctaid_y();

    let l_done = k.label("tq_attn_done");
    let p_qh = k.reg(PtxType::Pred);
    let p_hd_gt = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_qh}, {qh}, {num_heads};"));
    k.bra_if(p_qh, &l_done);
    k.emit(format!("setp.gt.u32 {p_hd_gt}, {head_dim}, 256;"));
    k.bra_if(p_hd_gt, &l_done);
    if let Some(tc) = t_count_p {
        let p_tc = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_tc}, {cid_y}, {tc};"));
        k.bra_if(p_tc, &l_done);
    }
    k.pdl_wait();

    let kv_end = if prefill {
        let r = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {r}, {}, {cid_y};", start_pos_p.expect("start_pos")));
        k.emit(format!("add.u32 {r}, {r}, 1;"));
        r
    } else {
        let seq_len_ptr = seq_len_ptr_p.expect("seq_len_ptr");
        let seq_len_imm = seq_len_imm_p.expect("seq_len_imm");
        let p_slp = k.reg(PtxType::Pred);
        let r = k.reg(PtxType::U32);
        k.emit(format!("setp.ne.u64 {p_slp}, {seq_len_ptr}, 0;"));
        k.emit(format!("mov.u32 {r}, {seq_len_imm};"));
        k.emit(format!("@{p_slp} ld.global.nc.u32 {r}, [{seq_len_ptr}];"));
        r
    };

    let t_start = k.reg(PtxType::U32);
    let p_has_win = k.reg(PtxType::Pred);
    let p_over_win = k.reg(PtxType::Pred);
    let p_clamp_win = k.reg(PtxType::Pred);
    let win_sub = k.reg(PtxType::U32);
    k.emit(format!("setp.gt.u32 {p_has_win}, {window_size}, 0;"));
    k.emit(format!("setp.gt.u32 {p_over_win}, {kv_end}, {window_size};"));
    k.emit(format!("and.pred {p_clamp_win}, {p_has_win}, {p_over_win};"));
    k.emit(format!("sub.u32 {win_sub}, {kv_end}, {window_size};"));
    k.emit(format!("selp.u32 {t_start}, {win_sub}, 0, {p_clamp_win};"));

    let q_head_slot = if prefill {
        let r = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {r}, {cid_y}, {num_heads}, {qh};"));
        r
    } else {
        qh
    };
    let q_el = k.reg(PtxType::U64);
    let q_boff = k.reg(PtxType::U64);
    let q_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {q_el}, {q_head_slot}, {head_dim};"));
    k.emit(format!("shl.b64 {q_boff}, {q_el}, 1;"));
    k.emit(format!("add.u64 {q_base}, {q}, {q_boff};"));

    // Load already-rotated BF16 Q head into SMEM and cache warp-lane chunks in registers.
    let d_ld = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d_ld}, {tid};"));
    let l_qld = k.label("tq_attn_qld");
    let l_qlde = k.label("tq_attn_qlde");
    let p_qld = k.reg(PtxType::Pred);
    k.emit_label(&l_qld);
    k.emit(format!("setp.ge.u32 {p_qld}, {d_ld}, {head_dim};"));
    k.bra_if(p_qld, &l_qlde);
    let qp = k.addr_add_u32_elem(q_base, d_ld, 2);
    let q_raw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {q_raw}, [{qp}];"));
    let q_f = k.bf16_to_f32(q_raw);
    let qsp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {qsp}, {d_ld}, 4, {smem};"));
    k.emit(format!("st.shared.f32 [{qsp}], {q_f};"));
    k.emit(format!("add.u32 {d_ld}, {d_ld}, 128;"));
    k.bra(&l_qld);
    k.emit_label(&l_qlde);
    k.bar_sync();

    let n_chunks = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_chunks}, {head_dim}, 5;"));
    let mut q_reg = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
    let mut o_acc = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
    let mut d_lane = [PtxReg { id: 0, ty: PtxType::U32 }; 8];
    let mut p_chunk = [PtxReg { id: 0, ty: PtxType::Pred }; 8];
    for c in 0..8usize {
        q_reg[c] = k.reg(PtxType::F32);
        o_acc[c] = k.reg(PtxType::F32);
        d_lane[c] = k.reg(PtxType::U32);
        p_chunk[c] = k.reg(PtxType::Pred);
        k.emit(format!("add.u32 {}, {lane}, {};", d_lane[c], (c as u32) * 32));
        k.emit(format!("setp.lt.u32 {}, {}, {n_chunks};", p_chunk[c], c as u32));
        k.emit(format!("mov.f32 {}, 0f00000000;", q_reg[c]));
        k.emit(format!("mov.f32 {}, 0f00000000;", o_acc[c]));
        let qsp_c = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {qsp_c}, {}, 4, {smem};", d_lane[c]));
        k.emit(format!("@{} ld.shared.f32 {}, [{qsp_c}];", p_chunk[c], q_reg[c]));
    }

    let gqa_group = k.reg(PtxType::U32);
    let kvh = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {gqa_group}, {num_heads}, {num_kv_heads};"));
    k.emit(format!("max.u32 {gqa_group}, {gqa_group}, 1;"));
    k.emit(format!("div.u32 {kvh}, {qh}, {gqa_group};"));

    let kvh64 = k.reg(PtxType::U64);
    let num_kvh64 = k.reg(PtxType::U64);
    let hd64 = k.reg(PtxType::U64);
    let n_chunks64 = k.reg(PtxType::U64);
    let tqb64 = k.reg(PtxType::U64);
    let slot_x132 = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {kvh64}, {kvh};"));
    k.emit(format!("cvt.u64.u32 {num_kvh64}, {num_kv_heads};"));
    k.emit(format!("cvt.u64.u32 {hd64}, {head_dim};"));
    k.emit(format!("cvt.u64.u32 {n_chunks64}, {n_chunks};"));
    k.emit(format!("cvt.u64.u32 {tqb64}, {tq_bits};"));
    k.emit(format!("mul.wide.u32 {slot_x132}, {slot_id}, 132;"));

    let p_tq5 = k.reg(PtxType::Pred);
    let p_tq6 = k.reg(PtxType::Pred);
    let p_lane_word = k.reg(PtxType::Pred);
    let lane_div8 = k.reg(PtxType::U32);
    let lo4_sh = k.reg(PtxType::U32);
    let tq5_base = k.reg(PtxType::U64);
    let tq6_base = k.reg(PtxType::U64);
    let cent_base = k.reg(PtxType::U64);
    k.emit(format!("setp.eq.u32 {p_tq5}, {tq_bits}, 5;"));
    k.emit(format!("setp.eq.u32 {p_tq6}, {tq_bits}, 6;"));
    k.emit(format!("setp.lt.u32 {p_lane_word}, {lane}, {tq_bits};"));
    k.emit(format!("shr.u32 {lane_div8}, {lane}, 3;"));
    let lane7 = k.reg(PtxType::U32);
    k.emit(format!("and.b32 {lane7}, {lane}, 7;"));
    k.emit(format!("shl.b32 {lo4_sh}, {lane7}, 2;"));
    k.emit(format!("add.u64 {tq5_base}, {tq_tables}, 32;"));
    k.emit(format!("add.u64 {tq6_base}, {tq_tables}, 160;"));
    k.emit(format!("selp.u64 {cent_base}, {tq5_base}, {tq6_base}, {p_tq5};"));

    let p_cap = k.reg(PtxType::Pred);
    let inv_cap = k.reg(PtxType::F32);
    k.emit(format!("setp.gt.f32 {p_cap}, {softcap}, 0f00000000;"));
    k.emit(format!("div.rn.f32 {inv_cap}, 0f3f800000, {softcap};"));

    let m_i = k.reg(PtxType::F32);
    let l_i = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {m_i}, 0fff800000;"));
    k.emit(format!("mov.f32 {l_i}, 0f00000000;"));

    let t = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {t}, {t_start}, {wid};"));
    let l_kv = k.label("tq_attn_kv");
    let l_kve = k.label("tq_attn_kve");
    let p_kv = k.reg(PtxType::Pred);
    k.emit_label(&l_kv);
    k.emit(format!("setp.ge.u32 {p_kv}, {t}, {kv_end};"));
    k.bra_if(p_kv, &l_kve);

    let page_idx = k.reg(PtxType::U32);
    let slot_in_page = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {page_idx}, {t}, 6;"));
    k.emit(format!("and.b32 {slot_in_page}, {t}, 63;"));
    let ptp = k.addr_add_u32_elem(page_table, page_idx, 4);
    let phys_page = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {phys_page}, [{ptp}];"));

    let pp64 = k.reg(PtxType::U64);
    let kv_ph = k.reg(PtxType::U64);
    let kv_slots = k.reg(PtxType::U64);
    let sp64 = k.reg(PtxType::U64);
    let vec_idx = k.reg(PtxType::U64);
    let vec_grp = k.reg(PtxType::U64);
    let sc_boff = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {pp64}, {phys_page};"));
    k.emit(format!("mul.lo.u64 {kv_ph}, {pp64}, {num_kvh64};"));
    k.emit(format!("add.u64 {kv_ph}, {kv_ph}, {kvh64};"));
    k.emit(format!("shl.b64 {kv_slots}, {kv_ph}, 6;"));
    k.emit(format!("cvt.u64.u32 {sp64}, {slot_in_page};"));
    k.emit(format!("add.u64 {vec_idx}, {kv_slots}, {sp64};"));
    k.emit(format!("mul.lo.u64 {vec_grp}, {vec_idx}, {n_chunks64};"));
    k.emit(format!("shl.b64 {sc_boff}, {vec_idx}, 1;"));

    let p_lt4 = k.reg(PtxType::Pred);
    let t_mask = k.reg(PtxType::U32);
    let win_slot = k.reg(PtxType::U32);
    let ov_slot = k.reg(PtxType::U32);
    let ov_slot64 = k.reg(PtxType::U64);
    let ov_row = k.reg(PtxType::U64);
    let ov_head_idx = k.reg(PtxType::U64);
    let ov_elem_boff = k.reg(PtxType::U64);
    let ov_tag_base = k.reg(PtxType::U64);
    let ov_tag_ptr_k = k.reg(PtxType::U64);
    let ov_tag_ptr_v = k.reg(PtxType::U64);
    let tag_k = k.reg(PtxType::U32);
    let tag_v = k.reg(PtxType::U32);
    let use_ov_k = k.reg(PtxType::Pred);
    let use_ov_v = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_lt4}, {t}, 4;"));
    k.emit(format!("and.b32 {t_mask}, {t}, 127;"));
    k.emit(format!("add.u32 {win_slot}, {t_mask}, 4;"));
    k.emit(format!("selp.u32 {ov_slot}, {t}, {win_slot}, {p_lt4};"));
    k.emit(format!("cvt.u64.u32 {ov_slot64}, {ov_slot};"));
    k.emit(format!("add.u64 {ov_row}, {slot_x132}, {ov_slot64};"));
    k.emit(format!("mul.lo.u64 {ov_head_idx}, {ov_row}, {num_kvh64};"));
    k.emit(format!("add.u64 {ov_head_idx}, {ov_head_idx}, {kvh64};"));
    k.emit(format!("mul.lo.u64 {ov_elem_boff}, {ov_head_idx}, {hd64};"));
    k.emit(format!("shl.b64 {ov_elem_boff}, {ov_elem_boff}, 1;"));
    k.emit(format!("shl.b64 {ov_tag_base}, {ov_head_idx}, 3;"));
    k.emit(format!("add.u64 {ov_tag_ptr_k}, {ov_tags}, {ov_tag_base};"));
    k.emit(format!("add.u64 {ov_tag_ptr_v}, {ov_tag_ptr_k}, 4;"));
    k.emit(format!("ld.global.nc.u32 {tag_k}, [{ov_tag_ptr_k}];"));
    k.emit(format!("ld.global.nc.u32 {tag_v}, [{ov_tag_ptr_v}];"));
    k.emit(format!("setp.eq.u32 {use_ov_k}, {tag_k}, {t};"));
    k.emit(format!("setp.eq.u32 {use_ov_v}, {tag_v}, {t};"));

    // Q . K^T score
    let dot = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {dot}, 0f00000000;"));
    let l_k_pool = k.label("tq_attn_k_pool");
    let l_k_done = k.label("tq_attn_k_done");
    k.bra_if_not(use_ov_k, &l_k_pool);
    {
        let ok_base = k.reg(PtxType::U64);
        k.emit(format!("add.u64 {ok_base}, {ov_k}, {ov_elem_boff};"));
        for c in 0..8usize {
            let l_ck = k.label(&format!("tq_ok_skip_{c}"));
            k.bra_if_not(p_chunk[c], &l_ck);
            let kp = k.addr_add_u32_elem(ok_base, d_lane[c], 2);
            let kh = k.reg(PtxType::B16);
            let kf = k.reg(PtxType::F32);
            k.emit(format!("ld.global.nc.b16 {kh}, [{kp}];"));
            k.emit(format!("cvt.f32.f16 {kf}, {kh};"));
            k.emit(format!("fma.rn.f32 {dot}, {}, {kf}, {dot};", q_reg[c]));
            k.emit_label(&l_ck);
        }
        k.bra(&l_k_done);
    }
    k.emit_label(&l_k_pool);
    {
        let ksp = k.reg(PtxType::U64);
        let ksh = k.reg(PtxType::B16);
        let k_sc = k.reg(PtxType::F32);
        k.emit(format!("add.u64 {ksp}, {k_scales}, {sc_boff};"));
        k.emit(format!("ld.global.nc.b16 {ksh}, [{ksp}];"));
        k.emit(format!("cvt.f32.f16 {k_sc}, {ksh};"));
        for c in 0..8usize {
            let l_ck = k.label(&format!("tq_kp_skip_{c}"));
            k.bra_if_not(p_chunk[c], &l_ck);
            let grp = k.reg(PtxType::U64);
            let blk = k.reg(PtxType::U64);
            let boff = k.reg(PtxType::U64);
            let bptr = k.reg(PtxType::U64);
            k.emit(format!("add.u64 {grp}, {vec_grp}, {};", c as u64));
            k.emit(format!("mul.lo.u64 {blk}, {grp}, {tqb64};"));
            k.emit(format!("shl.b64 {boff}, {blk}, 2;"));
            k.emit(format!("add.u64 {bptr}, {k_pool}, {boff};"));
            let wp = k.addr_add_u32_elem(bptr, lane, 4);
            let w_in = k.reg(PtxType::U32);
            k.emit(format!("mov.u32 {w_in}, 0;"));
            k.emit(format!("@{p_lane_word} ld.global.nc.u32 {w_in}, [{wp}];"));
            let w_lo = k.reg(PtxType::U32);
            let w4 = k.reg(PtxType::U32);
            let w5 = k.reg(PtxType::U32);
            k.emit(format!("shfl.sync.idx.b32 {w_lo}, {w_in}, {lane_div8}, 31, 0xffffffff;"));
            k.emit(format!("shfl.sync.idx.b32 {w4}, {w_in}, 4, 31, 0xffffffff;"));
            k.emit(format!("shfl.sync.idx.b32 {w5}, {w_in}, 5, 31, 0xffffffff;"));
            let c0 = k.reg(PtxType::U32);
            let c1 = k.reg(PtxType::U32);
            let c2 = k.reg(PtxType::U32);
            let c2_mask = k.reg(PtxType::U32);
            let code = k.reg(PtxType::U32);
            k.emit(format!("bfe.u32 {c0}, {w_lo}, {lo4_sh}, 4;"));
            k.emit(format!("bfe.u32 {c1}, {w4}, {lane}, 1;"));
            k.emit(format!("shl.b32 {c1}, {c1}, 4;"));
            k.emit(format!("bfe.u32 {c2}, {w5}, {lane}, 1;"));
            k.emit(format!("shl.b32 {c2}, {c2}, 5;"));
            k.emit(format!("selp.u32 {c2_mask}, {c2}, 0, {p_tq6};"));
            k.emit(format!("or.b32 {code}, {c0}, {c1};"));
            k.emit(format!("or.b32 {code}, {code}, {c2_mask};"));
            let cp = k.addr_add_u32_elem(cent_base, code, 4);
            let cv = k.reg(PtxType::F32);
            let kv = k.reg(PtxType::F32);
            k.emit(format!("ld.global.nc.f32 {cv}, [{cp}];"));
            k.emit(format!("mul.f32 {kv}, {k_sc}, {cv};"));
            k.emit(format!("fma.rn.f32 {dot}, {}, {kv}, {dot};", q_reg[c]));
            k.emit_label(&l_ck);
        }
    }
    k.emit_label(&l_k_done);

    let tot_dot = k.warp_reduce_sum_f32(dot);
    let sc0 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {sc0}, {tot_dot}, {scale};"));
    let score = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {score}, {sc0};"));
    let l_nocap = k.label("tq_attn_nocap");
    k.bra_if_not(p_cap, &l_nocap);
    {
        let sn = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {sn}, {sc0}, {inv_cap};"));
        let th = k.tanh_f32(sn);
        k.emit(format!("mul.f32 {score}, {th}, {softcap};"));
    }
    k.emit_label(&l_nocap);

    let m_new = k.reg(PtxType::F32);
    let dm_old = k.reg(PtxType::F32);
    let dm_new = k.reg(PtxType::F32);
    let p_has_m = k.reg(PtxType::Pred);
    k.emit(format!("max.f32 {m_new}, {m_i}, {score};"));
    k.emit(format!("setp.gt.f32 {p_has_m}, {l_i}, 0f00000000;"));
    k.emit(format!("sub.f32 {dm_old}, {m_i}, {m_new};"));
    k.emit(format!("sub.f32 {dm_new}, {score}, {m_new};"));
    let alpha_raw = k.exp_f32(dm_old);
    let alpha = k.reg(PtxType::F32);
    k.emit(format!("selp.f32 {alpha}, {alpha_raw}, 0f00000000, {p_has_m};"));
    let p_wt = k.exp_f32(dm_new);
    let l_next = k.reg(PtxType::F32);
    k.emit(format!("fma.rn.f32 {l_next}, {l_i}, {alpha}, {p_wt};"));
    k.emit(format!("mov.f32 {l_i}, {l_next};"));
    k.emit(format!("mov.f32 {m_i}, {m_new};"));

    // Accumulate weighted V.
    let l_v_pool = k.label("tq_attn_v_pool");
    let l_v_done = k.label("tq_attn_v_done");
    k.bra_if_not(use_ov_v, &l_v_pool);
    {
        let ov_base = k.reg(PtxType::U64);
        k.emit(format!("add.u64 {ov_base}, {ov_v}, {ov_elem_boff};"));
        for c in 0..8usize {
            let l_cv = k.label(&format!("tq_ov_skip_{c}"));
            k.bra_if_not(p_chunk[c], &l_cv);
            let vp = k.addr_add_u32_elem(ov_base, d_lane[c], 2);
            let vh = k.reg(PtxType::B16);
            let vf = k.reg(PtxType::F32);
            let so = k.reg(PtxType::F32);
            k.emit(format!("ld.global.nc.b16 {vh}, [{vp}];"));
            k.emit(format!("cvt.f32.f16 {vf}, {vh};"));
            k.emit(format!("mul.f32 {so}, {}, {alpha};", o_acc[c]));
            k.emit(format!("fma.rn.f32 {}, {p_wt}, {vf}, {so};", o_acc[c]));
            k.emit_label(&l_cv);
        }
        k.bra(&l_v_done);
    }
    k.emit_label(&l_v_pool);
    {
        let vsp = k.reg(PtxType::U64);
        let vsh = k.reg(PtxType::B16);
        let v_sc = k.reg(PtxType::F32);
        k.emit(format!("add.u64 {vsp}, {v_scales}, {sc_boff};"));
        k.emit(format!("ld.global.nc.b16 {vsh}, [{vsp}];"));
        k.emit(format!("cvt.f32.f16 {v_sc}, {vsh};"));
        for c in 0..8usize {
            let l_cv = k.label(&format!("tq_vp_skip_{c}"));
            k.bra_if_not(p_chunk[c], &l_cv);
            let grp = k.reg(PtxType::U64);
            let blk = k.reg(PtxType::U64);
            let boff = k.reg(PtxType::U64);
            let bptr = k.reg(PtxType::U64);
            k.emit(format!("add.u64 {grp}, {vec_grp}, {};", c as u64));
            k.emit(format!("mul.lo.u64 {blk}, {grp}, {tqb64};"));
            k.emit(format!("shl.b64 {boff}, {blk}, 2;"));
            k.emit(format!("add.u64 {bptr}, {v_pool}, {boff};"));
            let wp = k.addr_add_u32_elem(bptr, lane, 4);
            let w_in = k.reg(PtxType::U32);
            k.emit(format!("mov.u32 {w_in}, 0;"));
            k.emit(format!("@{p_lane_word} ld.global.nc.u32 {w_in}, [{wp}];"));
            let w_lo = k.reg(PtxType::U32);
            let w4 = k.reg(PtxType::U32);
            let w5 = k.reg(PtxType::U32);
            k.emit(format!("shfl.sync.idx.b32 {w_lo}, {w_in}, {lane_div8}, 31, 0xffffffff;"));
            k.emit(format!("shfl.sync.idx.b32 {w4}, {w_in}, 4, 31, 0xffffffff;"));
            k.emit(format!("shfl.sync.idx.b32 {w5}, {w_in}, 5, 31, 0xffffffff;"));
            let c0 = k.reg(PtxType::U32);
            let c1 = k.reg(PtxType::U32);
            let c2 = k.reg(PtxType::U32);
            let c2_mask = k.reg(PtxType::U32);
            let code = k.reg(PtxType::U32);
            k.emit(format!("bfe.u32 {c0}, {w_lo}, {lo4_sh}, 4;"));
            k.emit(format!("bfe.u32 {c1}, {w4}, {lane}, 1;"));
            k.emit(format!("shl.b32 {c1}, {c1}, 4;"));
            k.emit(format!("bfe.u32 {c2}, {w5}, {lane}, 1;"));
            k.emit(format!("shl.b32 {c2}, {c2}, 5;"));
            k.emit(format!("selp.u32 {c2_mask}, {c2}, 0, {p_tq6};"));
            k.emit(format!("or.b32 {code}, {c0}, {c1};"));
            k.emit(format!("or.b32 {code}, {code}, {c2_mask};"));
            let cp = k.addr_add_u32_elem(cent_base, code, 4);
            let cv = k.reg(PtxType::F32);
            let vv = k.reg(PtxType::F32);
            let so = k.reg(PtxType::F32);
            k.emit(format!("ld.global.nc.f32 {cv}, [{cp}];"));
            k.emit(format!("mul.f32 {vv}, {v_sc}, {cv};"));
            k.emit(format!("mul.f32 {so}, {}, {alpha};", o_acc[c]));
            k.emit(format!("fma.rn.f32 {}, {p_wt}, {vv}, {so};", o_acc[c]));
            k.emit_label(&l_cv);
        }
    }
    k.emit_label(&l_v_done);

    k.emit(format!("add.u32 {t}, {t}, 4;"));
    k.bra(&l_kv);
    k.emit_label(&l_kve);

    // Flush 4 warps' accumulators (o_smem[wid][d]), warp m, warp l to SMEM.
    let w_o_el = k.reg(PtxType::U32);
    let w_o_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w_o_el}, {wid}, 8;")); // wid * 256
    k.emit(format!("mad.lo.u32 {w_o_base}, {w_o_el}, 4, {o_smem};"));
    for c in 0..8usize {
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {}, 4, {w_o_base};", d_lane[c]));
        k.emit(format!("@{} st.shared.f32 [{sp}], {};", p_chunk[c], o_acc[c]));
    }
    let p_l0 = k.reg(PtxType::Pred);
    let mp = k.reg(PtxType::U32);
    let lp = k.reg(PtxType::U32);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    k.emit(format!("mad.lo.u32 {mp}, {wid}, 4, {m_smem};"));
    k.emit(format!("mad.lo.u32 {lp}, {wid}, 4, {l_smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{mp}], {m_i};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{lp}], {l_i};"));
    k.bar_sync();

    let mut wm = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    let mut wl = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    let mut p_wl = [PtxReg { id: 0, ty: PtxType::Pred }; 4];
    let mut wm_eff = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for w in 0..4u32 {
        let wi = w as usize;
        wm[wi] = k.reg(PtxType::F32);
        wl[wi] = k.reg(PtxType::F32);
        p_wl[wi] = k.reg(PtxType::Pred);
        wm_eff[wi] = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {}, [{m_smem}+{}];", wm[wi], w * 4));
        k.emit(format!("ld.shared.f32 {}, [{l_smem}+{}];", wl[wi], w * 4));
        k.emit(format!("setp.gt.f32 {}, {}, 0f00000000;", p_wl[wi], wl[wi]));
        k.emit(format!("selp.f32 {}, {}, 0fff800000, {};", wm_eff[wi], wm[wi], p_wl[wi]));
    }
    let m01 = k.reg(PtxType::F32);
    let m23 = k.reg(PtxType::F32);
    let m_glob = k.reg(PtxType::F32);
    k.emit(format!("max.f32 {m01}, {}, {};", wm_eff[0], wm_eff[1]));
    k.emit(format!("max.f32 {m23}, {}, {};", wm_eff[2], wm_eff[3]));
    k.emit(format!("max.f32 {m_glob}, {m01}, {m23};"));

    let mut ew = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for w in 0..4usize {
        let diff = k.reg(PtxType::F32);
        k.emit(format!("sub.f32 {diff}, {}, {m_glob};", wm_eff[w]));
        let ex = k.exp_f32(diff);
        ew[w] = k.reg(PtxType::F32);
        k.emit(format!("selp.f32 {}, {ex}, 0f00000000, {};", ew[w], p_wl[w]));
    }
    let l_tot = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {l_tot}, 0f00000000;"));
    for w in 0..4usize {
        k.emit(format!("fma.rn.f32 {l_tot}, {}, {}, {l_tot};", ew[w], wl[w]));
    }
    let p_nz_l = k.reg(PtxType::Pred);
    let inv_l_raw = k.reg(PtxType::F32);
    let inv_l = k.reg(PtxType::F32);
    k.emit(format!("setp.gt.f32 {p_nz_l}, {l_tot}, 0f00000000;"));
    k.emit(format!("div.rn.f32 {inv_l_raw}, 0f3f800000, {l_tot};"));
    k.emit(format!("selp.f32 {inv_l}, {inv_l_raw}, 0f00000000, {p_nz_l};"));

    // Combine normalized rotated output into q_smem (smem[0..head_dim]).
    let d = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_comb = k.label("tq_attn_comb");
    let l_combe = k.label("tq_attn_combe");
    let p_comb = k.reg(PtxType::Pred);
    k.emit_label(&l_comb);
    k.emit(format!("setp.ge.u32 {p_comb}, {d}, {head_dim};"));
    k.bra_if(p_comb, &l_combe);
    let sum_o = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sum_o}, 0f00000000;"));
    for w in 0..4u32 {
        let so_el = k.reg(PtxType::U32);
        let sp_w = k.reg(PtxType::U32);
        let ov = k.reg(PtxType::F32);
        k.emit(format!("add.u32 {so_el}, {d}, {};", w * 256));
        k.emit(format!("mad.lo.u32 {sp_w}, {so_el}, 4, {o_smem};"));
        k.emit(format!("ld.shared.f32 {ov}, [{sp_w}];"));
        k.emit(format!("fma.rn.f32 {sum_o}, {}, {ov}, {sum_o};", ew[w as usize]));
    }
    let norm_o = k.reg(PtxType::F32);
    let q_wr = k.reg(PtxType::U32);
    k.emit(format!("mul.f32 {norm_o}, {sum_o}, {inv_l};"));
    k.emit(format!("mad.lo.u32 {q_wr}, {d}, 4, {smem};"));
    k.emit(format!("st.shared.f32 [{q_wr}], {norm_o};"));
    k.emit(format!("add.u32 {d}, {d}, 128;"));
    k.bra(&l_comb);
    k.emit_label(&l_combe);
    k.bar_sync();

    // Unrotate output R^T(o_rot) = diag(s) * H_D(o_rot) / sqrt(D) and store BF16.
    emit_block_fwht_256(k, smem, tid, head_dim);

    let hd_f = k.reg(PtxType::F32);
    let inv_sqrt_d = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {hd_f}, {head_dim};"));
    k.emit(format!("rsqrt.approx.ftz.f32 {inv_sqrt_d}, {hd_f};"));

    let out_off = k.reg(PtxType::U64);
    let out_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {out_off}, {q_head_slot}, {head_dim};"));
    k.emit(format!("shl.b64 {out_off}, {out_off}, 1;"));
    k.emit(format!("add.u64 {out_base}, {out}, {out_off};"));

    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_wr = k.label("tq_attn_wr");
    let l_wre = k.label("tq_attn_wre");
    let p_wr = k.reg(PtxType::Pred);
    k.emit_label(&l_wr);
    k.emit(format!("setp.ge.u32 {p_wr}, {d}, {head_dim};"));
    k.bra_if(p_wr, &l_wre);
    let smp_o = k.reg(PtxType::U32);
    let o_unr = k.reg(PtxType::F32);
    let sgn_o = emit_tq_sign_for_dim(k, tq_tables, d);
    k.emit(format!("mad.lo.u32 {smp_o}, {d}, 4, {smem};"));
    k.emit(format!("ld.shared.f32 {o_unr}, [{smp_o}];"));
    k.emit(format!("mul.f32 {o_unr}, {o_unr}, {inv_sqrt_d};"));
    k.emit(format!("mul.f32 {o_unr}, {o_unr}, {sgn_o};"));
    let bf_o = k.f32_to_bf16(o_unr);
    let op = k.addr_add_u32_elem(out_base, d, 2);
    k.emit(format!("st.global.b16 [{op}], {bf_o};"));
    k.emit(format!("add.u32 {d}, {d}, 128;"));
    k.bra(&l_wr);
    k.emit_label(&l_wre);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Merges `partial_o[s, qh, d]`, `partial_m[s, qh]`, `partial_l[s, qh]` into BF16 `out[qh, d]`.
/// Grid: `(num_heads, 1, 1)`, Block: `128`.
fn emit_paged_gqa_flash_decode_merge_impl(k: &mut PtxKernel, k8v4: bool) {
    let partial_o = k.param_u64("partial_o");
    let partial_m = k.param_u64("partial_m");
    let partial_l = k.param_u64("partial_l");
    let out = k.param_u64("out");
    let num_heads = k.param_u32("num_heads");
    let head_dim = k.param_u32("head_dim");
    let num_splits = k.param_u32("num_splits");

    k.set_maxntid(128);
    let fwht_smem = k8v4.then(|| k.static_smem_u32(512));
    let tid = k.tid_x();
    let qh = k.ctaid_x();

    let l_done = k.label("merge_done");
    let p_qh = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_qh}, {qh}, {num_heads};"));
    k.bra_if(p_qh, &l_done);
    k.pdl_wait();

    let m_max = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {m_max}, 0fff800000;"));
    let s = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {s}, 0;"));
    let l_m1 = k.label("merge_m1");
    let l_m1e = k.label("merge_m1e");
    let p_m1 = k.reg(PtxType::Pred);
    k.emit_label(&l_m1);
    k.emit(format!("setp.ge.u32 {p_m1}, {s}, {num_splits};"));
    k.bra_if(p_m1, &l_m1e);

    let slot = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {slot}, {s}, {num_heads}, {qh};"));
    let mp = k.addr_add_u32_elem(partial_m, slot, 4);
    let lp = k.addr_add_u32_elem(partial_l, slot, 4);
    let mv = k.reg(PtxType::F32);
    let lv = k.reg(PtxType::F32);
    let p_lv = k.reg(PtxType::Pred);
    k.emit(format!("ld.global.nc.f32 {mv}, [{mp}];"));
    k.emit(format!("ld.global.nc.f32 {lv}, [{lp}];"));
    k.emit(format!("setp.gt.f32 {p_lv}, {lv}, 0f00000000;"));
    let mv_eff = k.reg(PtxType::F32);
    k.emit(format!("selp.f32 {mv_eff}, {mv}, 0fff800000, {p_lv};"));
    k.emit(format!("max.f32 {m_max}, {m_max}, {mv_eff};"));
    k.emit(format!("add.u32 {s}, {s}, 1;"));
    k.bra(&l_m1);
    k.emit_label(&l_m1e);

    let out_off = k.reg(PtxType::U64);
    let out_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {out_off}, {qh}, {head_dim};"));
    k.emit(format!("shl.b64 {out_off}, {out_off}, 1;"));
    k.emit(format!("add.u64 {out_base}, {out}, {out_off};"));

    let d = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_d = k.label("merge_d");
    let l_de = k.label("merge_de");
    let p_d = k.reg(PtxType::Pred);
    k.emit_label(&l_d);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {head_dim};"));
    k.bra_if(p_d, &l_de);

    let o_sum = k.reg(PtxType::F32);
    let l_sum = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {o_sum}, 0f00000000;"));
    k.emit(format!("mov.f32 {l_sum}, 0f00000000;"));

    k.emit(format!("mov.u32 {s}, 0;"));
    let l_s = k.label("merge_s");
    let l_se = k.label("merge_se");
    let p_s = k.reg(PtxType::Pred);
    k.emit_label(&l_s);
    k.emit(format!("setp.ge.u32 {p_s}, {s}, {num_splits};"));
    k.bra_if(p_s, &l_se);

    let slot2 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {slot2}, {s}, {num_heads}, {qh};"));
    let mp2 = k.addr_add_u32_elem(partial_m, slot2, 4);
    let lp2 = k.addr_add_u32_elem(partial_l, slot2, 4);
    let mv2 = k.reg(PtxType::F32);
    let lv2 = k.reg(PtxType::F32);
    let p_lv2 = k.reg(PtxType::Pred);
    k.emit(format!("ld.global.nc.f32 {mv2}, [{mp2}];"));
    k.emit(format!("ld.global.nc.f32 {lv2}, [{lp2}];"));
    k.emit(format!("setp.gt.f32 {p_lv2}, {lv2}, 0f00000000;"));

    let l_sk = k.label("merge_sks");
    k.bra_if_not(p_lv2, &l_sk);
    {
        let diff = k.reg(PtxType::F32);
        k.emit(format!("sub.f32 {diff}, {mv2}, {m_max};"));
        let w = k.exp_f32(diff);
        let po_el = k.reg(PtxType::U64);
        let d64 = k.reg(PtxType::U64);
        let po_el_d = k.reg(PtxType::U64);
        let po_b = k.reg(PtxType::U64);
        let po_p = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {po_el}, {slot2}, {head_dim};"));
        k.emit(format!("cvt.u64.u32 {d64}, {d};"));
        k.emit(format!("add.u64 {po_el_d}, {po_el}, {d64};"));
        k.emit(format!("shl.b64 {po_b}, {po_el_d}, 2;"));
        k.emit(format!("add.u64 {po_p}, {partial_o}, {po_b};"));
        let ov = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {ov}, [{po_p}];"));
        k.emit(format!("fma.rn.f32 {o_sum}, {w}, {ov}, {o_sum};"));
        k.emit(format!("fma.rn.f32 {l_sum}, {w}, {lv2}, {l_sum};"));
    }
    k.emit_label(&l_sk);

    k.emit(format!("add.u32 {s}, {s}, 1;"));
    k.bra(&l_s);
    k.emit_label(&l_se);

    let p_nz = k.reg(PtxType::Pred);
    let q_norm = k.reg(PtxType::F32);
    let o_fin = k.reg(PtxType::F32);
    k.emit(format!("setp.gt.f32 {p_nz}, {l_sum}, 0f00000000;"));
    k.emit(format!("div.rn.f32 {q_norm}, {o_sum}, {l_sum};"));
    k.emit(format!("selp.f32 {o_fin}, {q_norm}, 0f00000000, {p_nz};"));
    let o_out = if let Some(smem_f) = fwht_smem {
        emit_block128_fwht_f32(k, smem_f, tid, o_fin)
    } else {
        o_fin
    };
    let obf = k.f32_to_bf16(o_out);
    let op = k.addr_add_u32_elem(out_base, d, 2);
    k.emit(format!("st.global.b16 [{op}], {obf};"));

    k.emit(format!("add.u32 {d}, {d}, 128;"));
    k.bra(&l_d);
    k.emit_label(&l_de);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Applies in-place softcapping `logits[i] = softcap * tanh(logits[i] / softcap)` when `softcap > 0.0`.
/// Grid: `(ceil(n / 256), 1, 1)`, Block: `256`.
fn emit_logit_softcap_f32(k: &mut PtxKernel) {
    let logits = k.param_u64("logits");
    let n = k.param_u32("n");
    let softcap = k.param_f32("softcap");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {idx}, {cid}, 256, {tid};"));

    let l_done = k.label("sc_done");
    let p_n = k.reg(PtxType::Pred);
    let p_pos = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_n}, {idx}, {n};"));
    k.bra_if(p_n, &l_done);
    k.emit(format!("setp.le.f32 {p_pos}, {softcap}, 0f00000000;"));
    k.bra_if(p_pos, &l_done);
    k.pdl_wait();

    let inv_cap = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {inv_cap}, 0f3f800000, {softcap};"));
    let lp = k.addr_add_u32_elem(logits, idx, 4);
    let v = k.reg(PtxType::F32);
    let norm = k.reg(PtxType::F32);
    k.emit(format!("ld.global.f32 {v}, [{lp}];"));
    k.emit(format!("mul.f32 {norm}, {v}, {inv_cap};"));
    let th = k.tanh_f32(norm);
    let out = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {out}, {th}, {softcap};"));
    k.emit(format!("st.global.f32 [{lp}], {out};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Helper: quantize 4 `f32` values to packed 4x `s8` in a `b32` register given `inv_scale`.
fn pack_f32x4_to_s8x4(k: &mut PtxKernel, vals: [PtxReg; 4], inv_scale: PtxReg) -> PtxReg {
    let out = k.reg(PtxType::B32);
    k.emit(format!("mov.b32 {out}, 0;"));
    for (i, &v) in vals.iter().enumerate() {
        let sc = k.reg(PtxType::F32);
        let qi = k.reg(PtxType::S32);
        let qc = k.reg(PtxType::S32);
        let qb = k.reg(PtxType::B32);
        k.emit(format!("mul.f32 {sc}, {v}, {inv_scale};"));
        k.emit(format!("cvt.rni.s32.f32 {qi}, {sc};"));
        k.emit(format!("min.s32 {qc}, {qi}, 127;"));
        k.emit(format!("max.s32 {qc}, {qc}, -127;"));
        k.emit(format!("and.b32 {qb}, {qc}, 255;"));
        if i > 0 {
            let sh = k.reg(PtxType::B32);
            k.emit(format!("shl.b32 {sh}, {qb}, {};", i * 8));
            k.emit(format!("or.b32 {out}, {out}, {sh};"));
        } else {
            k.emit(format!("mov.b32 {out}, {qb};"));
        }
    }
    out
}

/// SageAttention2++ + SpargeAttn Stage-2 tiled causal prefill attention for `head_dim == 128`.
/// - `QK^T`: 660.6 TOPS INT8 Tensor Core (`m16n8k32.s32.s8.s8.s32`)
/// - `PV`: 660.6 TFLOP/s FP8-F16 Tensor Core (`m16n8k32.f16.e4m3.e4m3.f16`)
/// - `SpargeAttn` Stage-2: skips `PV` MMA whenever `max_warp(tile_row_max - m_old) < -11.0`
/// - `k8v4`: zero-SMEM in-register 128-point inverse FWHT (`H_128`) before BF16 store
///
/// Grid: `(num_heads, ceil(t_count / 64), 1)`, Block: `128` (4 warps x 16 query rows = 64 Q rows/CTA).
fn emit_sage2pp_prefill_causal(k: &mut PtxKernel, k8v4: bool) {
    let q = k.param_u64("q");
    let k_pool = k.param_u64("k_pool");
    let v_pool = k.param_u64("v_pool");
    let k_scales_p = k8v4.then(|| k.param_u64("k_scales"));
    let v_scales_p = k8v4.then(|| k.param_u64("v_scales"));
    let page_table = k.param_u64("page_table");
    let out = k.param_u64("out");
    let start_pos = k.param_u32("start_pos");
    let t_count = k.param_u32("t_count");
    let num_heads = k.param_u32("num_heads");
    let num_kv_heads = k.param_u32("num_kv_heads");
    let head_dim = k.param_u32("head_dim");
    let window_size = k.param_u32("window_size");
    let scale = k.param_f32("scale");
    let softcap = k.param_f32("softcap");

    k.set_maxntid(128);
    if !k.target().supports_fp8_cvt() {
        let _ = (
            q,
            k_pool,
            v_pool,
            k_scales_p,
            v_scales_p,
            page_table,
            out,
            start_pos,
            t_count,
            num_heads,
            num_kv_heads,
            head_dim,
            window_size,
            scale,
            softcap,
        );
        k.ret();
        return;
    }

    // SMEM layout (8,960 B total -> 4+ CTAs/SM):
    // - smem_k [0..4096):     32 x 128 B s8 K_tile
    // - smem_v [4096..8704):  128 x 36 B e4m3 V_tile (transposed [d][r], 4B pad -> zero bank conflicts)
    // - smem_ks [8704..8832): 32 x f32 k_scales
    // - smem_vs [8832..8960): 32 x f32 v_scales
    let smem = k.static_smem_u32(8960);
    let smem_v = k.reg(PtxType::U32);
    let smem_ks = k.reg(PtxType::U32);
    let smem_vs = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {smem_v}, {smem}, 4096;"));
    k.emit(format!("add.u32 {smem_ks}, {smem}, 8704;"));
    k.emit(format!("add.u32 {smem_vs}, {smem}, 8832;"));

    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let qh = k.ctaid_x();
    let cid_y = k.ctaid_y();

    let l_done = k.label("s2pp_done");
    let p_qh = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_qh}, {qh}, {num_heads};"));
    k.bra_if(p_qh, &l_done);
    let p_hd = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_hd}, {head_dim}, 128;"));
    k.bra_if(p_hd, &l_done);

    let cta_q_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {cta_q_base}, {cid_y}, 6;"));
    let p_qblk = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_qblk}, {cta_q_base}, {t_count};"));
    k.bra_if(p_qblk, &l_done);
    k.pdl_wait();

    let g = k.reg(PtxType::U32);
    let t4 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {g}, {lane}, 2;"));
    k.emit(format!("and.b32 {t4}, {lane}, 3;"));

    let gqa_g = k.reg(PtxType::U32);
    let kvh = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {gqa_g}, {num_heads}, {num_kv_heads};"));
    k.emit(format!("max.u32 {gqa_g}, {gqa_g}, 1;"));
    k.emit(format!("div.u32 {kvh}, {qh}, {gqa_g};"));
    let kvh64 = k.reg(PtxType::U64);
    let nkvh64 = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {kvh64}, {kvh};"));
    k.emit(format!("cvt.u64.u32 {nkvh64}, {num_kv_heads};"));

    let p_cap = k.reg(PtxType::Pred);
    let inv_cap = k.reg(PtxType::F32);
    k.emit(format!("setp.gt.f32 {p_cap}, {softcap}, 0f00000000;"));
    k.emit(format!("div.rn.f32 {inv_cap}, 0f3f800000, {softcap};"));

    let warp_q_base = k.reg(PtxType::U32);
    let wid16 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {wid16}, {wid}, 4;"));
    k.emit(format!("add.u32 {warp_q_base}, {cta_q_base}, {wid16};"));
    let q_row = [k.reg(PtxType::U32), k.reg(PtxType::U32)];
    let q_pos = [k.reg(PtxType::U32), k.reg(PtxType::U32)];
    let p_q_ok = [k.reg(PtxType::Pred), k.reg(PtxType::Pred)];
    k.emit(format!("add.u32 {}, {warp_q_base}, {g};", q_row[0]));
    k.emit(format!("add.u32 {}, {}, 8;", q_row[1], q_row[0]));
    for r in 0..2 {
        k.emit(format!("setp.lt.u32 {}, {}, {t_count};", p_q_ok[r], q_row[r]));
        k.emit(format!("add.u32 {}, {start_pos}, {};", q_pos[r], q_row[r]));
    }

    // Load Q[16 x 128] for this warp and quantize per-row to s8 in registers: q_s8[k_step][a0..a3].
    let mut q_s8 = [[PtxReg { id: 0, ty: PtxType::B32 }; 4]; 4];
    let q_scale = [k.reg(PtxType::F32), k.reg(PtxType::F32)];
    let t4_x4 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {t4_x4}, {t4}, 2;"));
    for r in 0..2 {
        let q_slot = k.reg(PtxType::U32);
        let q_el = k.reg(PtxType::U64);
        let q_boff = k.reg(PtxType::U64);
        let q_ptr = k.reg(PtxType::U64);
        k.emit(format!("mad.lo.u32 {q_slot}, {}, {num_heads}, {qh};", q_row[r]));
        k.emit(format!("cvt.u64.u32 {q_el}, {q_slot};"));
        k.emit(format!("shl.b64 {q_boff}, {q_el}, 8;")); // 128 * 2 = 256 B/head
        k.emit(format!("add.u64 {q_ptr}, {q}, {q_boff};"));

        let amax = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {amax}, 0f00000000;"));
        let mut q_vals = [[[PtxReg { id: 0, ty: PtxType::F32 }; 4]; 2]; 4];
        for (ks, q_ks) in q_vals.iter_mut().enumerate() {
            for (half, q_half) in q_ks.iter_mut().enumerate() {
                let d_off = k.reg(PtxType::U32);
                k.emit(format!("add.u32 {d_off}, {t4_x4}, {};", ks * 32 + half * 16));
                let addr = k.addr_add_u32_elem(q_ptr, d_off, 2);
                let v0 = k.reg(PtxType::B32);
                let v1 = k.reg(PtxType::B32);
                k.emit(format!("mov.b32 {v0}, 0;"));
                k.emit(format!("mov.b32 {v1}, 0;"));
                k.emit(format!("@{} ld.global.nc.v2.b32 {{{v0}, {v1}}}, [{addr}];", p_q_ok[r]));
                let (f0, f1) = k.bf16x2_to_f32_pair(v0);
                let (f2, f3) = k.bf16x2_to_f32_pair(v1);
                *q_half = [f0, f1, f2, f3];
                for &fv in q_half.iter() {
                    let av = k.reg(PtxType::F32);
                    k.emit(format!("abs.f32 {av}, {fv};"));
                    k.emit(format!("max.f32 {amax}, {amax}, {av};"));
                }
            }
        }
        for mask in [1u32, 2] {
            let peer = k.reg(PtxType::F32);
            k.emit(format!("shfl.sync.bfly.b32 {peer}, {amax}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("max.f32 {amax}, {amax}, {peer};"));
        }
        let p_nz = k.reg(PtxType::Pred);
        k.emit(format!("setp.gt.f32 {p_nz}, {amax}, 0f358637bd;"));
        let q_inv = k.reg(PtxType::F32);
        let q_inv_raw = k.reg(PtxType::F32);
        k.emit(format!("div.rn.f32 {q_inv_raw}, 0f42fe0000, {amax};"));
        k.emit(format!("selp.f32 {q_inv}, {q_inv_raw}, 0f00000000, {p_nz};"));
        k.emit(format!("mul.f32 {}, {amax}, 0f3c010204;", q_scale[r]));
        for ks in 0..4usize {
            let p_lo = pack_f32x4_to_s8x4(k, q_vals[ks][0], q_inv);
            let p_hi = pack_f32x4_to_s8x4(k, q_vals[ks][1], q_inv);
            q_s8[ks][r] = p_lo;
            q_s8[ks][r + 2] = p_hi;
        }
    }

    let m_st = [k.reg(PtxType::F32), k.reg(PtxType::F32)];
    let l_st = [k.reg(PtxType::F32), k.reg(PtxType::F32)];
    for r in 0..2 {
        k.emit(format!("mov.f32 {}, 0fff800000;", m_st[r]));
        k.emit(format!("mov.f32 {}, 0f00000000;", l_st[r]));
    }
    let mut o_acc = [[PtxReg { id: 0, ty: PtxType::F32 }; 4]; 16];
    for row in &mut o_acc {
        for slot in row {
            let reg = k.reg(PtxType::F32);
            k.emit(format!("mov.f32 {reg}, 0f00000000;"));
            *slot = reg;
        }
    }

    let cta_q_end = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {cta_q_end}, {cta_q_base}, 64;"));
    k.emit(format!("min.u32 {cta_q_end}, {cta_q_end}, {t_count};"));
    let kv_end = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {kv_end}, {start_pos}, {cta_q_end};"));

    let cta_first_end = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {cta_first_end}, {start_pos}, {cta_q_base};"));
    k.emit(format!("add.u32 {cta_first_end}, {cta_first_end}, 1;"));
    let p_has_win = k.reg(PtxType::Pred);
    let p_over_win = k.reg(PtxType::Pred);
    let p_clamp_win = k.reg(PtxType::Pred);
    let win_sub = k.reg(PtxType::U32);
    let kv_start = k.reg(PtxType::U32);
    k.emit(format!("setp.gt.u32 {p_has_win}, {window_size}, 0;"));
    k.emit(format!("setp.gt.u32 {p_over_win}, {cta_first_end}, {window_size};"));
    k.emit(format!("and.pred {p_clamp_win}, {p_has_win}, {p_over_win};"));
    k.emit(format!("sub.u32 {win_sub}, {cta_first_end}, {window_size};"));
    k.emit(format!("selp.u32 {kv_start}, {win_sub}, 0, {p_clamp_win};"));

    let warp_max_kv = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {warp_max_kv}, {start_pos}, {warp_q_base};"));
    k.emit(format!("add.u32 {warp_max_kv}, {warp_max_kv}, 16;"));

    let lane_x4 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lane_x4}, {lane}, 2;"));
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));

    let kv_base = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {kv_base}, {kv_start};"));
    let l_kv_loop = k.label("s2pp_kv_loop");
    let l_kv_done = k.label("s2pp_kv_done");
    let p_kv_loop = k.reg(PtxType::Pred);
    k.emit_label(&l_kv_loop);
    k.emit(format!("setp.ge.u32 {p_kv_loop}, {kv_base}, {kv_end};"));
    k.bra_if(p_kv_loop, &l_kv_done);

    // Cooperative load of 32 KV rows: each warp loads 8 rows (r = wid, wid+4, ..., wid+28).
    let r_it = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {r_it}, {wid};"));
    let l_ld = k.label("s2pp_ld");
    let l_ld_end = k.label("s2pp_ld_end");
    let p_ld = k.reg(PtxType::Pred);
    k.emit_label(&l_ld);
    k.emit(format!("setp.ge.u32 {p_ld}, {r_it}, 32;"));
    k.bra_if(p_ld, &l_ld_end);

    let kv_pos = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {kv_pos}, {kv_base}, {r_it};"));
    let p_kv_ok = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_kv_ok}, {kv_pos}, {kv_end};"));

    let sm_k_row = k.reg(PtxType::U32);
    let sm_k_ptr = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {sm_k_row}, {r_it}, 7;"));
    k.emit(format!("add.u32 {sm_k_ptr}, {smem}, {sm_k_row};"));
    k.emit(format!("add.u32 {sm_k_ptr}, {sm_k_ptr}, {lane_x4};"));
    let sm_ks_ptr = k.reg(PtxType::U32);
    let sm_vs_ptr = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sm_ks_ptr}, {r_it}, 4, {smem_ks};"));
    k.emit(format!("mad.lo.u32 {sm_vs_ptr}, {r_it}, 4, {smem_vs};"));

    let l_ld_zero = k.label("s2pp_ld_z");
    let l_ld_next = k.label("s2pp_ld_n");
    k.bra_if_not(p_kv_ok, &l_ld_zero);
    {
        let pg = k.reg(PtxType::U32);
        let sl = k.reg(PtxType::U32);
        k.emit(format!("shr.u32 {pg}, {kv_pos}, 6;"));
        k.emit(format!("and.b32 {sl}, {kv_pos}, 63;"));
        let ptp = k.addr_add_u32_elem(page_table, pg, 4);
        let ppg = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u32 {ppg}, [{ptp}];"));
        let pp64 = k.reg(PtxType::U64);
        let kv_ph = k.reg(PtxType::U64);
        let kv_sl = k.reg(PtxType::U64);
        let sl64 = k.reg(PtxType::U64);
        let kv_row = k.reg(PtxType::U64);
        k.emit(format!("cvt.u64.u32 {pp64}, {ppg};"));
        k.emit(format!("mul.lo.u64 {kv_ph}, {pp64}, {nkvh64};"));
        k.emit(format!("add.u64 {kv_ph}, {kv_ph}, {kvh64};"));
        k.emit(format!("shl.b64 {kv_sl}, {kv_ph}, 6;"));
        k.emit(format!("cvt.u64.u32 {sl64}, {sl};"));
        k.emit(format!("add.u64 {kv_row}, {kv_sl}, {sl64};"));

        if k8v4 {
            let k_boff = k.reg(PtxType::U64);
            let v_boff = k.reg(PtxType::U64);
            let sc_off = k.reg(PtxType::U64);
            let kt_b = k.reg(PtxType::U64);
            let vt_b = k.reg(PtxType::U64);
            let ks_p = k.reg(PtxType::U64);
            let vs_p = k.reg(PtxType::U64);
            k.emit(format!("shl.b64 {k_boff}, {kv_row}, 7;"));
            k.emit(format!("shl.b64 {v_boff}, {kv_row}, 6;"));
            k.emit(format!("shl.b64 {sc_off}, {kv_row}, 2;"));
            k.emit(format!("add.u64 {kt_b}, {k_pool}, {k_boff};"));
            k.emit(format!("add.u64 {vt_b}, {v_pool}, {v_boff};"));
            k.emit(format!("add.u64 {ks_p}, {}, {sc_off};", k_scales_p.expect("k_scales")));
            k.emit(format!("add.u64 {vs_p}, {}, {sc_off};", v_scales_p.expect("v_scales")));

            let kp = k.addr_add_u32_elem(kt_b, lane_x4, 1);
            let k_pack = k.reg(PtxType::B32);
            k.emit(format!("ld.global.nc.b32 {k_pack}, [{kp}];"));
            k.emit(format!("st.shared.b32 [{sm_k_ptr}], {k_pack};"));

            let k_sc = k.reg(PtxType::F32);
            let v_sc = k.reg(PtxType::F32);
            k.emit(format!("@{p_l0} ld.global.nc.f32 {k_sc}, [{ks_p}];"));
            k.emit(format!("@{p_l0} ld.global.nc.f32 {v_sc}, [{vs_p}];"));
            k.emit(format!("@{p_l0} st.shared.f32 [{sm_ks_ptr}], {k_sc};"));
            k.emit(format!("@{p_l0} st.shared.f32 [{sm_vs_ptr}], {v_sc};"));

            let v_bo = k.reg(PtxType::U32);
            k.emit(format!("shl.b32 {v_bo}, {lane}, 1;"));
            let vp = k.addr_add_u32_elem(vt_b, v_bo, 1);
            let v_u16 = k.reg(PtxType::U16);
            let v_u32 = k.reg(PtxType::U32);
            k.emit(format!("ld.global.nc.u16 {v_u16}, [{vp}];"));
            k.emit(format!("cvt.u32.u16 {v_u32}, {v_u16};"));
            let mut vf = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
            for c in 0..4u32 {
                let nib = k.reg(PtxType::U32);
                let ns = k.reg(PtxType::S32);
                let f = k.reg(PtxType::F32);
                k.emit(format!("bfe.u32 {nib}, {v_u32}, {}, 4;", c * 4));
                k.emit(format!("sub.s32 {ns}, {nib}, 8;"));
                k.emit(format!("cvt.rn.f32.s32 {f}, {ns};"));
                vf[c as usize] = f;
            }
            let e01 = k.f32_pair_to_e4m3x2_b16(vf[0], vf[1]);
            let e23 = k.f32_pair_to_e4m3x2_b16(vf[2], vf[3]);
            let u01 = k.reg(PtxType::U32);
            let u23 = k.reg(PtxType::U32);
            k.emit(format!("mov.b32 {u01}, {{{e01}, {e01}}};"));
            k.emit(format!("mov.b32 {u23}, {{{e23}, {e23}}};"));
            let u01_hi = k.reg(PtxType::U32);
            let u23_hi = k.reg(PtxType::U32);
            k.emit(format!("shr.u32 {u01_hi}, {u01}, 8;"));
            k.emit(format!("shr.u32 {u23_hi}, {u23}, 8;"));
            for (c, b_reg) in [u01, u01_hi, u23, u23_hi].into_iter().enumerate() {
                let d_idx = k.reg(PtxType::U32);
                let sv_off = k.reg(PtxType::U32);
                let sv_ptr = k.reg(PtxType::U32);
                k.emit(format!("add.u32 {d_idx}, {lane_x4}, {c};"));
                k.emit(format!("mad.lo.u32 {sv_off}, {d_idx}, 36, {r_it};"));
                k.emit(format!("add.u32 {sv_ptr}, {smem_v}, {sv_off};"));
                k.emit(format!("st.shared.u8 [{sv_ptr}], {b_reg};"));
            }
        } else {
            let kv_boff = k.reg(PtxType::U64);
            let kt_b = k.reg(PtxType::U64);
            let vt_b = k.reg(PtxType::U64);
            k.emit(format!("shl.b64 {kv_boff}, {kv_row}, 8;"));
            k.emit(format!("add.u64 {kt_b}, {k_pool}, {kv_boff};"));
            k.emit(format!("add.u64 {vt_b}, {v_pool}, {kv_boff};"));

            let kp = k.addr_add_u32_elem(kt_b, lane_x4, 2);
            let kv0 = k.reg(PtxType::B32);
            let kv1 = k.reg(PtxType::B32);
            k.emit(format!("ld.global.nc.v2.b32 {{{kv0}, {kv1}}}, [{kp}];"));
            let (kf0, kf1) = k.bf16x2_to_f32_pair(kv0);
            let (kf2, kf3) = k.bf16x2_to_f32_pair(kv1);
            let k_arr = [kf0, kf1, kf2, kf3];
            let kamax = k.reg(PtxType::F32);
            k.emit(format!("abs.f32 {kamax}, {kf0};"));
            for &fv in &k_arr[1..] {
                let av = k.reg(PtxType::F32);
                k.emit(format!("abs.f32 {av}, {fv};"));
                k.emit(format!("max.f32 {kamax}, {kamax}, {av};"));
            }
            let kamax = k.warp_reduce_max_f32(kamax);
            let p_knz = k.reg(PtxType::Pred);
            k.emit(format!("setp.gt.f32 {p_knz}, {kamax}, 0f358637bd;"));
            let k_inv_r = k.reg(PtxType::F32);
            let k_inv = k.reg(PtxType::F32);
            let k_sc = k.reg(PtxType::F32);
            k.emit(format!("div.rn.f32 {k_inv_r}, 0f42fe0000, {kamax};"));
            k.emit(format!("selp.f32 {k_inv}, {k_inv_r}, 0f00000000, {p_knz};"));
            k.emit(format!("mul.f32 {k_sc}, {kamax}, 0f3c010204;"));
            let k_pack = pack_f32x4_to_s8x4(k, k_arr, k_inv);
            k.emit(format!("st.shared.b32 [{sm_k_ptr}], {k_pack};"));
            k.emit(format!("@{p_l0} st.shared.f32 [{sm_ks_ptr}], {k_sc};"));

            let vp = k.addr_add_u32_elem(vt_b, lane_x4, 2);
            let vv0 = k.reg(PtxType::B32);
            let vv1 = k.reg(PtxType::B32);
            k.emit(format!("ld.global.nc.v2.b32 {{{vv0}, {vv1}}}, [{vp}];"));
            let (vf0, vf1) = k.bf16x2_to_f32_pair(vv0);
            let (vf2, vf3) = k.bf16x2_to_f32_pair(vv1);
            let v_arr = [vf0, vf1, vf2, vf3];
            let vamax = k.reg(PtxType::F32);
            k.emit(format!("abs.f32 {vamax}, {vf0};"));
            for &fv in &v_arr[1..] {
                let av = k.reg(PtxType::F32);
                k.emit(format!("abs.f32 {av}, {fv};"));
                k.emit(format!("max.f32 {vamax}, {vamax}, {av};"));
            }
            let vamax = k.warp_reduce_max_f32(vamax);
            let p_vnz = k.reg(PtxType::Pred);
            k.emit(format!("setp.gt.f32 {p_vnz}, {vamax}, 0f358637bd;"));
            let v_inv_r = k.reg(PtxType::F32);
            let v_inv = k.reg(PtxType::F32);
            let v_sc = k.reg(PtxType::F32);
            k.emit(format!("div.rn.f32 {v_inv_r}, 0f40800000, {vamax};"));
            k.emit(format!("selp.f32 {v_inv}, {v_inv_r}, 0f00000000, {p_vnz};"));
            k.emit(format!("mul.f32 {v_sc}, {vamax}, 0f3e800000;"));
            k.emit(format!("@{p_l0} st.shared.f32 [{sm_vs_ptr}], {v_sc};"));

            let mut vs_f = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
            for c in 0..4 {
                let r = k.reg(PtxType::F32);
                k.emit(format!("mul.f32 {r}, {}, {v_inv};", v_arr[c]));
                vs_f[c] = r;
            }
            let e01 = k.f32_pair_to_e4m3x2_b16(vs_f[0], vs_f[1]);
            let e23 = k.f32_pair_to_e4m3x2_b16(vs_f[2], vs_f[3]);
            let u01 = k.reg(PtxType::U32);
            let u23 = k.reg(PtxType::U32);
            k.emit(format!("mov.b32 {u01}, {{{e01}, {e01}}};"));
            k.emit(format!("mov.b32 {u23}, {{{e23}, {e23}}};"));
            let u01_hi = k.reg(PtxType::U32);
            let u23_hi = k.reg(PtxType::U32);
            k.emit(format!("shr.u32 {u01_hi}, {u01}, 8;"));
            k.emit(format!("shr.u32 {u23_hi}, {u23}, 8;"));
            for (c, b_reg) in [u01, u01_hi, u23, u23_hi].into_iter().enumerate() {
                let d_idx = k.reg(PtxType::U32);
                let sv_off = k.reg(PtxType::U32);
                let sv_ptr = k.reg(PtxType::U32);
                k.emit(format!("add.u32 {d_idx}, {lane_x4}, {c};"));
                k.emit(format!("mad.lo.u32 {sv_off}, {d_idx}, 36, {r_it};"));
                k.emit(format!("add.u32 {sv_ptr}, {smem_v}, {sv_off};"));
                k.emit(format!("st.shared.u8 [{sv_ptr}], {b_reg};"));
            }
        }
        k.bra(&l_ld_next);
    }
    k.emit_label(&l_ld_zero);
    {
        k.emit(format!("st.shared.b32 [{sm_k_ptr}], 0;"));
        k.emit(format!("@{p_l0} st.shared.f32 [{sm_ks_ptr}], 0f00000000;"));
        k.emit(format!("@{p_l0} st.shared.f32 [{sm_vs_ptr}], 0f00000000;"));
        for c in 0..4u32 {
            let d_idx = k.reg(PtxType::U32);
            let sv_off = k.reg(PtxType::U32);
            let sv_ptr = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {d_idx}, {lane_x4}, {c};"));
            k.emit(format!("mad.lo.u32 {sv_off}, {d_idx}, 36, {r_it};"));
            k.emit(format!("add.u32 {sv_ptr}, {smem_v}, {sv_off};"));
            k.emit(format!("st.shared.u8 [{sv_ptr}], 0;"));
        }
    }
    k.emit_label(&l_ld_next);
    k.emit(format!("add.u32 {r_it}, {r_it}, 4;"));
    k.bra(&l_ld);
    k.emit_label(&l_ld_end);
    k.bar_sync();

    let l_skip_tile = k.label("s2pp_skip_t");
    let p_causal_skip = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_causal_skip}, {kv_base}, {warp_max_kv};"));
    k.bra_if(p_causal_skip, &l_skip_tile);

    // 1) QK^T via INT8 m16n8k32 (4 N-tiles x 4 K-steps).
    let mut s_f = [[[PtxReg { id: 0, ty: PtxType::F32 }; 2]; 4]; 2];
    let tile_max = [k.reg(PtxType::F32), k.reg(PtxType::F32)];
    k.emit(format!("mov.f32 {}, 0fff800000;", tile_max[0]));
    k.emit(format!("mov.f32 {}, 0fff800000;", tile_max[1]));

    let qs_sc = [k.reg(PtxType::F32), k.reg(PtxType::F32)];
    k.emit(format!("mul.f32 {}, {}, {scale};", qs_sc[0], q_scale[0]));
    k.emit(format!("mul.f32 {}, {}, {scale};", qs_sc[1], q_scale[1]));

    let (sf0, sf1) = s_f.split_at_mut(1);
    for (nt, (s_nt0, s_nt1)) in sf0[0].iter_mut().zip(sf1[0].iter_mut()).enumerate() {
        let mut s_i = [PtxReg { id: 0, ty: PtxType::S32 }; 4];
        for r in &mut s_i {
            *r = k.reg(PtxType::S32);
            k.emit(format!("mov.s32 {r}, 0;"));
        }
        let k_row_n = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {k_row_n}, {g}, {};", nt * 8));
        let k_row_off = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {k_row_off}, {k_row_n}, 7;"));
        let k_row_base = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {k_row_base}, {smem}, {k_row_off};"));
        k.emit(format!("add.u32 {k_row_base}, {k_row_base}, {t4_x4};"));

        for (ks, &q_k) in q_s8.iter().enumerate() {
            let b0 = k.reg(PtxType::B32);
            let b1 = k.reg(PtxType::B32);
            let off0 = ks * 32;
            let off1 = ks * 32 + 16;
            k.emit(format!("ld.shared.b32 {b0}, [{k_row_base}+{off0}];"));
            k.emit(format!("ld.shared.b32 {b1}, [{k_row_base}+{off1}];"));
            k.mma_m16n8k32_s8_s32(q_k, [b0, b1], s_i, s_i);
        }

        let col0 = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {col0}, {t4}, 1;"));
        k.emit(format!("add.u32 {col0}, {col0}, {};", nt * 8));
        let mut ksc_c = [PtxReg { id: 0, ty: PtxType::F32 }; 2];
        let mut kvp_c = [PtxReg { id: 0, ty: PtxType::U32 }; 2];
        for c in 0..2u32 {
            let col_i = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {col_i}, {col0}, {c};"));
            let ksp = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {ksp}, {col_i}, 4, {smem_ks};"));
            let ks_v = k.reg(PtxType::F32);
            k.emit(format!("ld.shared.f32 {ks_v}, [{ksp}];"));
            ksc_c[c as usize] = ks_v;
            let kvp = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {kvp}, {kv_base}, {col_i};"));
            kvp_c[c as usize] = kvp;
        }

        for r in 0..2usize {
            for c in 0..2usize {
                let sf = k.reg(PtxType::F32);
                k.emit(format!("cvt.rn.f32.s32 {sf}, {};", s_i[r * 2 + c]));
                k.emit(format!("mul.f32 {sf}, {sf}, {};", ksc_c[c]));
                k.emit(format!("mul.f32 {sf}, {sf}, {};", qs_sc[r]));

                let sf_cap = k.reg(PtxType::F32);
                k.emit(format!("mov.f32 {sf_cap}, {sf};"));
                let l_nc = k.label("s2pp_nc");
                k.bra_if_not(p_cap, &l_nc);
                {
                    let sn = k.reg(PtxType::F32);
                    k.emit(format!("mul.f32 {sn}, {sf}, {inv_cap};"));
                    let th = k.tanh_f32(sn);
                    k.emit(format!("mul.f32 {sf_cap}, {th}, {softcap};"));
                }
                k.emit_label(&l_nc);

                let p_c1 = k.reg(PtxType::Pred);
                let p_c2 = k.reg(PtxType::Pred);
                let p_ok = k.reg(PtxType::Pred);
                k.emit(format!("setp.le.u32 {p_c1}, {}, {};", kvp_c[c], q_pos[r]));
                k.emit(format!("setp.lt.u32 {p_c2}, {}, {kv_end};", kvp_c[c]));
                k.emit(format!("and.pred {p_ok}, {p_c1}, {p_c2};"));
                k.emit(format!("and.pred {p_ok}, {p_ok}, {};", p_q_ok[r]));

                let kv_pw = k.reg(PtxType::U32);
                let p_win_ok = k.reg(PtxType::Pred);
                let p_win_pass = k.reg(PtxType::Pred);
                let p_no_win = k.reg(PtxType::Pred);
                k.emit(format!("not.pred {p_no_win}, {p_has_win};"));
                k.emit(format!("add.u32 {kv_pw}, {}, {window_size};", kvp_c[c]));
                k.emit(format!("setp.gt.u32 {p_win_ok}, {kv_pw}, {};", q_pos[r]));
                k.emit(format!("or.pred {p_win_pass}, {p_no_win}, {p_win_ok};"));
                k.emit(format!("and.pred {p_ok}, {p_ok}, {p_win_pass};"));

                let s_masked = k.reg(PtxType::F32);
                k.emit(format!("selp.f32 {s_masked}, {sf_cap}, 0fff800000, {p_ok};"));
                if r == 0 {
                    s_nt0[c] = s_masked;
                } else {
                    s_nt1[c] = s_masked;
                }
                k.emit(format!("max.f32 {}, {}, {s_masked};", tile_max[r], tile_max[r]));
            }
        }
    }

    for &tm in &tile_max {
        for mask in [1u32, 2] {
            let peer = k.reg(PtxType::F32);
            k.emit(format!("shfl.sync.bfly.b32 {peer}, {tm}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("max.f32 {tm}, {tm}, {peer};"));
        }
    }

    // SpargeAttn Stage-2 max-delta block skip: skip softmax + PV MMA when every row
    // in the warp has tile_max == -inf or (tile_max - m_old < -11.0).
    let mut eff_d = [PtxReg { id: 0, ty: PtxType::F32 }; 2];
    for r in 0..2 {
        let p_tm = k.reg(PtxType::Pred);
        let p_mo = k.reg(PtxType::Pred);
        let d_sub = k.reg(PtxType::F32);
        let d_or = k.reg(PtxType::F32);
        let d_fin = k.reg(PtxType::F32);
        k.emit(format!("setp.gt.f32 {p_tm}, {}, 0ff0000000;", tile_max[r]));
        k.emit(format!("setp.gt.f32 {p_mo}, {}, 0ff0000000;", m_st[r]));
        k.emit(format!("sub.f32 {d_sub}, {}, {};", tile_max[r], m_st[r]));
        k.emit(format!("selp.f32 {d_or}, {d_sub}, 0f42c80000, {p_mo};"));
        k.emit(format!("selp.f32 {d_fin}, {d_or}, 0fc2c80000, {p_tm};"));
        eff_d[r] = d_fin;
    }
    let loc_d = k.reg(PtxType::F32);
    k.emit(format!("max.f32 {loc_d}, {}, {};", eff_d[0], eff_d[1]));
    let warp_d = k.warp_reduce_max_f32(loc_d);
    let p_sparge = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.f32 {p_sparge}, {warp_d}, 0fc1300000;"));
    k.bra_if(p_sparge, &l_skip_tile);

    let vs_l_ptr = k.reg(PtxType::U32);
    let vs_l_val = k.reg(PtxType::F32);
    k.emit(format!("mad.lo.u32 {vs_l_ptr}, {lane}, 4, {smem_vs};"));
    k.emit(format!("ld.shared.f32 {vs_l_val}, [{vs_l_ptr}];"));
    let v_tile_max = k.warp_reduce_max_f32(vs_l_val);
    k.emit(format!("max.f32 {v_tile_max}, {v_tile_max}, 0f358637bd;"));
    let v_norm_factor = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {v_norm_factor}, 0f41800000, {v_tile_max};"));

    let mut p_u32 = [[PtxReg { id: 0, ty: PtxType::U32 }; 4]; 2];
    for r in 0..2usize {
        let m_new = k.reg(PtxType::F32);
        k.emit(format!("max.f32 {m_new}, {}, {};", m_st[r], tile_max[r]));
        let p_valid_m = k.reg(PtxType::Pred);
        let p_has_l = k.reg(PtxType::Pred);
        let p_do_alpha = k.reg(PtxType::Pred);
        k.emit(format!("setp.gt.f32 {p_valid_m}, {m_new}, 0ff0000000;"));
        k.emit(format!("setp.gt.f32 {p_has_l}, {}, 0f00000000;", l_st[r]));
        k.emit(format!("and.pred {p_do_alpha}, {p_valid_m}, {p_has_l};"));

        let dm = k.reg(PtxType::F32);
        k.emit(format!("sub.f32 {dm}, {}, {m_new};", m_st[r]));
        let a_exp = k.exp_f32(dm);
        let alpha = k.reg(PtxType::F32);
        k.emit(format!("selp.f32 {alpha}, {a_exp}, 0f00000000, {p_do_alpha};"));
        k.emit(format!("mul.f32 {}, {}, {alpha};", l_st[r], l_st[r]));
        for row in &mut o_acc {
            k.emit(format!("mul.f32 {}, {}, {alpha};", row[r * 2], row[r * 2]));
            k.emit(format!(
                "mul.f32 {}, {}, {alpha};",
                row[r * 2 + 1],
                row[r * 2 + 1]
            ));
        }
        k.emit(format!("mov.f32 {}, {m_new};", m_st[r]));

        let l_sum = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {l_sum}, 0f00000000;"));
        for nt in 0..4usize {
            let mut ps = [PtxReg { id: 0, ty: PtxType::F32 }; 2];
            for c in 0..2usize {
                let sv = s_f[r][nt][c];
                let p_sv = k.reg(PtxType::Pred);
                k.emit(format!("setp.gt.f32 {p_sv}, {sv}, 0ff0000000;"));
                let ds = k.reg(PtxType::F32);
                k.emit(format!("sub.f32 {ds}, {sv}, {m_new};"));
                let pe = k.exp_f32(ds);
                let pw = k.reg(PtxType::F32);
                k.emit(format!("selp.f32 {pw}, {pe}, 0f00000000, {p_sv};"));
                k.emit(format!("add.f32 {l_sum}, {l_sum}, {pw};"));

                let col_i = k.reg(PtxType::U32);
                k.emit(format!("shl.b32 {col_i}, {t4}, 1;"));
                k.emit(format!("add.u32 {col_i}, {col_i}, {};", nt * 8 + c));
                let vsp = k.reg(PtxType::U32);
                let vs_v = k.reg(PtxType::F32);
                k.emit(format!("mad.lo.u32 {vsp}, {col_i}, 4, {smem_vs};"));
                k.emit(format!("ld.shared.f32 {vs_v}, [{vsp}];"));
                let p_sc = k.reg(PtxType::F32);
                k.emit(format!("mul.f32 {p_sc}, {pw}, {vs_v};"));
                k.emit(format!("mul.f32 {p_sc}, {p_sc}, {v_norm_factor};"));
                ps[c] = p_sc;
            }
            let e_b16 = k.f32_pair_to_e4m3x2_b16(ps[0], ps[1]);
            let eu = k.reg(PtxType::U32);
            k.emit(format!("mov.b32 {eu}, {{{e_b16}, {e_b16}}};"));
            p_u32[r][nt] = eu;
        }
        for mask in [1u32, 2] {
            let peer = k.reg(PtxType::F32);
            k.emit(format!("shfl.sync.bfly.b32 {peer}, {l_sum}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("add.f32 {l_sum}, {l_sum}, {peer};"));
        }
        k.emit(format!("add.f32 {}, {}, {l_sum};", l_st[r], l_st[r]));
    }

    let g4 = k.reg(PtxType::U32);
    let t_odd = k.reg(PtxType::U32);
    let src_lo = k.reg(PtxType::U32);
    let src_hi = k.reg(PtxType::U32);
    let p_t_hi = k.reg(PtxType::Pred);
    k.emit(format!("shl.b32 {g4}, {g}, 2;"));
    k.emit(format!("and.b32 {t_odd}, {t4}, 1;"));
    k.emit(format!("mad.lo.u32 {src_lo}, {t_odd}, 2, {g4};"));
    k.emit(format!("add.u32 {src_hi}, {src_lo}, 1;"));
    k.emit(format!("setp.ge.u32 {p_t_hi}, {t4}, 2;"));

    let mut p_a = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
    for r in 0..2usize {
        for half in 0..2usize {
            let n_a = half * 2;
            let n_b = half * 2 + 1;
            let lo_a = k.reg(PtxType::U32);
            let hi_a = k.reg(PtxType::U32);
            let lo_b = k.reg(PtxType::U32);
            let hi_b = k.reg(PtxType::U32);
            k.emit(format!("shfl.sync.idx.b32 {lo_a}, {}, {src_lo}, 31, 0xffffffff;", p_u32[r][n_a]));
            k.emit(format!("shfl.sync.idx.b32 {hi_a}, {}, {src_hi}, 31, 0xffffffff;", p_u32[r][n_a]));
            k.emit(format!("shfl.sync.idx.b32 {lo_b}, {}, {src_lo}, 31, 0xffffffff;", p_u32[r][n_b]));
            k.emit(format!("shfl.sync.idx.b32 {hi_b}, {}, {src_hi}, 31, 0xffffffff;", p_u32[r][n_b]));
            let lo_sel = k.reg(PtxType::U32);
            let hi_sel = k.reg(PtxType::U32);
            k.emit(format!("selp.u32 {lo_sel}, {lo_b}, {lo_a}, {p_t_hi};"));
            k.emit(format!("selp.u32 {hi_sel}, {hi_b}, {hi_a}, {p_t_hi};"));
            let packed = k.reg(PtxType::B32);
            k.emit(format!("prmt.b32 {packed}, {lo_sel}, {hi_sel}, 0x5410;"));
            p_a[half * 2 + r] = packed;
        }
    }

    // 2) PV via 660.6 TFLOP/s FP8-F16 m16n8k32 across 16 output column blocks (16 x 8 = 128).
    let v_out_scale = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {v_out_scale}, {v_tile_max}, 0f3d800000;"));
    let zero_b32 = k.reg(PtxType::B32);
    k.emit(format!("mov.b32 {zero_b32}, 0;"));
    for (d_blk, acc_row) in o_acc.iter().enumerate() {
        let v_row = k.reg(PtxType::U32);
        let v_ptr = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {v_row}, {g}, {};", d_blk * 8));
        k.emit(format!("mad.lo.u32 {v_ptr}, {v_row}, 36, {smem_v};"));
        k.emit(format!("add.u32 {v_ptr}, {v_ptr}, {t4_x4};"));
        let b0 = k.reg(PtxType::B32);
        let b1 = k.reg(PtxType::B32);
        k.emit(format!("ld.shared.b32 {b0}, [{v_ptr}];"));
        k.emit(format!("ld.shared.b32 {b1}, [{v_ptr}+16];"));
        let pv0 = k.reg(PtxType::B32);
        let pv1 = k.reg(PtxType::B32);
        k.mma_m16n8k32_e4m3_f16(p_a, [b0, b1], [zero_b32, zero_b32], [pv0, pv1]);
        let (f0, f1) = k.f16x2_to_f32_pair(pv0);
        let (f2, f3) = k.f16x2_to_f32_pair(pv1);
        k.emit(format!("fma.rn.f32 {}, {f0}, {v_out_scale}, {};", acc_row[0], acc_row[0]));
        k.emit(format!("fma.rn.f32 {}, {f1}, {v_out_scale}, {};", acc_row[1], acc_row[1]));
        k.emit(format!("fma.rn.f32 {}, {f2}, {v_out_scale}, {};", acc_row[2], acc_row[2]));
        k.emit(format!("fma.rn.f32 {}, {f3}, {v_out_scale}, {};", acc_row[3], acc_row[3]));
    }

    k.emit_label(&l_skip_tile);
    k.bar_sync();
    k.emit(format!("add.u32 {kv_base}, {kv_base}, 32;"));
    k.bra(&l_kv_loop);
    k.emit_label(&l_kv_done);

    // Normalize O by 1 / l_st, apply in-register H_128 FWHT if k8v4, and store BF16.
    for r in 0..2usize {
        let p_nz = k.reg(PtxType::Pred);
        let inv_l_r = k.reg(PtxType::F32);
        let inv_l = k.reg(PtxType::F32);
        k.emit(format!("setp.gt.f32 {p_nz}, {}, 0f00000000;", l_st[r]));
        k.emit(format!("div.rn.f32 {inv_l_r}, 0f3f800000, {};", l_st[r]));
        k.emit(format!("selp.f32 {inv_l}, {inv_l_r}, 0f00000000, {p_nz};"));

        let mut row_v = [[PtxReg { id: 0, ty: PtxType::F32 }; 2]; 16];
        for d_blk in 0..16 {
            for c in 0..2 {
                let nv = k.reg(PtxType::F32);
                k.emit(format!("mul.f32 {nv}, {}, {inv_l};", o_acc[d_blk][r * 2 + c]));
                row_v[d_blk][c] = nv;
            }
        }

        if k8v4 {
            for pair in &mut row_v {
                let s = k.reg(PtxType::F32);
                let d = k.reg(PtxType::F32);
                k.emit(format!("add.f32 {s}, {}, {};", pair[0], pair[1]));
                k.emit(format!("sub.f32 {d}, {}, {};", pair[0], pair[1]));
                pair[0] = s;
                pair[1] = d;
            }
            for mask in [1u32, 2] {
                let bit = k.reg(PtxType::U32);
                let p_hi = k.reg(PtxType::Pred);
                k.emit(format!("and.b32 {bit}, {lane}, {mask};"));
                k.emit(format!("setp.ne.u32 {p_hi}, {bit}, 0;"));
                for row in &mut row_v {
                    for slot in row {
                        let cur = *slot;
                        let peer = k.reg(PtxType::F32);
                        let s = k.reg(PtxType::F32);
                        let d = k.reg(PtxType::F32);
                        let nxt = k.reg(PtxType::F32);
                        k.emit(format!("shfl.sync.bfly.b32 {peer}, {cur}, {mask}, 31, 0xffffffff;"));
                        k.emit(format!("add.f32 {s}, {cur}, {peer};"));
                        k.emit(format!("sub.f32 {d}, {peer}, {cur};"));
                        k.emit(format!("selp.f32 {nxt}, {d}, {s}, {p_hi};"));
                        *slot = nxt;
                    }
                }
            }
            for step in [1usize, 2, 4, 8] {
                for base in (0..16).step_by(step * 2) {
                    for j in 0..step {
                        let i0 = base + j;
                        let i1 = i0 + step;
                        let (lo, hi) = row_v.split_at_mut(i1);
                        for (a, b) in lo[i0].iter_mut().zip(hi[0].iter_mut()) {
                            let s = k.reg(PtxType::F32);
                            let d = k.reg(PtxType::F32);
                            k.emit(format!("add.f32 {s}, {a}, {b};"));
                            k.emit(format!("sub.f32 {d}, {a}, {b};"));
                            *a = s;
                            *b = d;
                        }
                    }
                }
            }
            for row in &row_v {
                for &rv in row {
                    k.emit(format!("mul.f32 {rv}, {rv}, 0f3db504f3;"));
                }
            }
        }

        let o_slot = k.reg(PtxType::U32);
        let o_el = k.reg(PtxType::U64);
        let o_boff = k.reg(PtxType::U64);
        let o_base = k.reg(PtxType::U64);
        k.emit(format!("mad.lo.u32 {o_slot}, {}, {num_heads}, {qh};", q_row[r]));
        k.emit(format!("cvt.u64.u32 {o_el}, {o_slot};"));
        k.emit(format!("shl.b64 {o_boff}, {o_el}, 8;"));
        k.emit(format!("add.u64 {o_base}, {out}, {o_boff};"));

        let t4_x2 = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {t4_x2}, {t4}, 1;"));
        for (d_blk, row_pair) in row_v.iter().enumerate() {
            let pair = k.f32_pair_to_bf16x2(row_pair[0], row_pair[1]);
            let d_off = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {d_off}, {t4_x2}, {};", d_blk * 8));
            let op = k.addr_add_u32_elem(o_base, d_off, 2);
            k.emit(format!("@{} st.global.b32 [{op}], {pair};", p_q_ok[r]));
        }
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Absorbs per-head `W_UK` (`[num_heads, d_nope, d_kv_lora]` BF16) into `q_nope`
/// (`[num_heads, d_nope]` BF16), writing `q_absorbed` (`[num_heads, d_kv_lora]` BF16).
/// Grid: `(ceil(d_kv_lora / 128), num_heads, 1)`, Block: `128`, Static SMEM: `512 B`.
fn emit_mla_absorb_q_bf16(k: &mut PtxKernel) {
    let q_nope = k.param_u64("q_nope");
    let w_uk = k.param_u64("w_uk");
    let q_absorbed = k.param_u64("q_absorbed");
    let num_heads = k.param_u32("num_heads");
    let d_nope = k.param_u32("d_nope");
    let d_kv_lora = k.param_u32("d_kv_lora");

    k.set_maxntid(128);
    let sm_q = k.static_smem_u32(512);
    let tid = k.tid_x();
    let cid_x = k.ctaid_x();
    let h = k.ctaid_y();

    let l_done = k.label("mla_abs_done");
    let p_h = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_h}, {h}, {num_heads};"));
    k.bra_if(p_h, &l_done);
    k.pdl_wait();

    let l_col = k.reg(PtxType::U32);
    let p_l = k.reg(PtxType::Pred);
    k.emit(format!("mad.lo.u32 {l_col}, {cid_x}, 128, {tid};"));
    k.emit(format!("setp.lt.u32 {p_l}, {l_col}, {d_kv_lora};"));

    let q_base_el = k.reg(PtxType::U64);
    let q_base_b = k.reg(PtxType::U64);
    let q_base_p = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {q_base_el}, {h}, {d_nope};"));
    k.emit(format!("shl.b64 {q_base_b}, {q_base_el}, 1;"));
    k.emit(format!("add.u64 {q_base_p}, {q_nope}, {q_base_b};"));

    let w_base_el = k.reg(PtxType::U64);
    let dkv64 = k.reg(PtxType::U64);
    let w_base_b = k.reg(PtxType::U64);
    let w_base_p = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {dkv64}, {d_kv_lora};"));
    k.emit(format!("mul.lo.u64 {w_base_el}, {q_base_el}, {dkv64};"));
    k.emit(format!("shl.b64 {w_base_b}, {w_base_el}, 1;"));
    k.emit(format!("add.u64 {w_base_p}, {w_uk}, {w_base_b};"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));

    let d0 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d0}, 0;"));
    let l_dlp = k.label("mla_abs_dlp");
    let l_dend = k.label("mla_abs_dend");
    let p_d = k.reg(PtxType::Pred);
    k.emit_label(&l_dlp);
    k.emit(format!("setp.ge.u32 {p_d}, {d0}, {d_nope};"));
    k.bra_if(p_d, &l_dend);

    let d_load = k.reg(PtxType::U32);
    let p_dl = k.reg(PtxType::Pred);
    let q_raw = k.reg(PtxType::U16);
    k.emit(format!("add.u32 {d_load}, {d0}, {tid};"));
    k.emit(format!("setp.lt.u32 {p_dl}, {d_load}, {d_nope};"));
    k.emit(format!("mov.u16 {q_raw}, 0;"));
    let qp = k.addr_add_u32_elem(q_base_p, d_load, 2);
    k.emit(format!("@{p_dl} ld.global.nc.u16 {q_raw}, [{qp}];"));
    let qf = k.bf16_to_f32(q_raw);
    let sm_p = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sm_p}, {tid}, 4, {sm_q};"));
    k.emit(format!("@{p_dl} st.shared.f32 [{sm_p}], {qf};"));
    k.bar_sync();

    let l_skip_k = k.label("mla_abs_sk");
    k.bra_if_not(p_l, &l_skip_k);
    {
        let rem_d = k.reg(PtxType::U32);
        let chunk = k.reg(PtxType::U32);
        k.emit(format!("sub.u32 {rem_d}, {d_nope}, {d0};"));
        k.emit(format!("min.u32 {chunk}, {rem_d}, 128;"));

        let kk = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {kk}, 0;"));
        let l_klp = k.label("mla_abs_klp");
        let l_kend = k.label("mla_abs_kend");
        let p_k = k.reg(PtxType::Pred);
        k.emit_label(&l_klp);
        k.emit(format!("setp.ge.u32 {p_k}, {kk}, {chunk};"));
        k.bra_if(p_k, &l_kend);

        let sm_k = k.reg(PtxType::U32);
        let qk = k.reg(PtxType::F32);
        k.emit(format!("mad.lo.u32 {sm_k}, {kk}, 4, {sm_q};"));
        k.emit(format!("ld.shared.f32 {qk}, [{sm_k}];"));

        let d_row = k.reg(PtxType::U32);
        let w_el = k.reg(PtxType::U64);
        let l64 = k.reg(PtxType::U64);
        let w_tot = k.reg(PtxType::U64);
        let w_boff = k.reg(PtxType::U64);
        let wp = k.reg(PtxType::U64);
        k.emit(format!("add.u32 {d_row}, {d0}, {kk};"));
        k.emit(format!("cvt.u64.u32 {l64}, {l_col};"));
        k.emit(format!("mul.wide.u32 {w_el}, {d_row}, {d_kv_lora};"));
        k.emit(format!("add.u64 {w_tot}, {w_el}, {l64};"));
        k.emit(format!("shl.b64 {w_boff}, {w_tot}, 1;"));
        k.emit(format!("add.u64 {wp}, {w_base_p}, {w_boff};"));
        let w_raw = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {w_raw}, [{wp}];"));
        let wf = k.bf16_to_f32(w_raw);
        k.emit(format!("fma.rn.f32 {acc}, {qk}, {wf}, {acc};"));

        k.emit(format!("add.u32 {kk}, {kk}, 1;"));
        k.bra(&l_klp);
        k.emit_label(&l_kend);
    }
    k.emit_label(&l_skip_k);
    k.bar_sync();

    k.emit(format!("add.u32 {d0}, {d0}, 128;"));
    k.bra(&l_dlp);
    k.emit_label(&l_dend);

    let l_skip_st = k.label("mla_abs_skst");
    k.bra_if_not(p_l, &l_skip_st);
    {
        let out_el = k.reg(PtxType::U64);
        let l64 = k.reg(PtxType::U64);
        let tot = k.reg(PtxType::U64);
        let boff = k.reg(PtxType::U64);
        let op = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {out_el}, {h}, {d_kv_lora};"));
        k.emit(format!("cvt.u64.u32 {l64}, {l_col};"));
        k.emit(format!("add.u64 {tot}, {out_el}, {l64};"));
        k.emit(format!("shl.b64 {boff}, {tot}, 1;"));
        k.emit(format!("add.u64 {op}, {q_absorbed}, {boff};"));
        let bf = k.f32_to_bf16(acc);
        k.emit(format!("st.global.b16 [{op}], {bf};"));
    }
    k.emit_label(&l_skip_st);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// FlashMLA absorbed latent attention decode over cached `[c_kv, k_pe]`
/// (`[seq_len, d_kv_lora + d_rope]` BF16) given `q_absorbed` (`[num_heads, d_kv_lora]` BF16)
/// and `q_rope` (`[num_heads, d_rope]` BF16), writing `out_latent` (`[num_heads, d_kv_lora]` F32).
/// Grid: `(num_heads, 1, 1)`, Block: `128`, Static SMEM: `5136 B`.
fn emit_mla_latent_decode_impl(k: &mut PtxKernel, use_seq_ptr: bool) {
    let q_absorbed = k.param_u64("q_absorbed");
    let q_rope = k.param_u64("q_rope");
    let latent_kv = k.param_u64("latent_kv");
    let out_latent = k.param_u64("out_latent");
    let num_heads = k.param_u32("num_heads");
    let seq_len = if use_seq_ptr {
        let seq_len_ptr = k.param_u64("seq_len_ptr");
        let seq_len_imm = k.param_u32("seq_len_imm");
        let sl = k.reg(PtxType::U32);
        let p_sp = k.reg(PtxType::Pred);
        k.emit(format!("mov.u32 {sl}, {seq_len_imm};"));
        k.emit(format!("setp.ne.u64 {p_sp}, {seq_len_ptr}, 0;"));
        k.emit(format!("@{p_sp} ld.global.u32 {sl}, [{seq_len_ptr}];"));
        sl
    } else {
        k.param_u32("seq_len")
    };
    let d_kv_lora = k.param_u32("d_kv_lora");
    let d_rope = k.param_u32("d_rope");
    let scale = k.param_f32("scale");

    k.set_maxntid(128);
    // SMEM: q_abs[1024] f32 (4096 B) + q_pe[256] f32 (1024 B) + red[4] f32 (16 B) = 5136 B.
    let smem = k.static_smem_u32(5136);
    let q_pe_sm = k.reg(PtxType::U32);
    let red_sm = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {q_pe_sm}, {smem}, 4096;"));
    k.emit(format!("add.u32 {red_sm}, {smem}, 5120;"));

    let tid = k.tid_x();
    let h = k.ctaid_x();
    let l_done = k.label("mla_dec_done");
    let p_h = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_h}, {h}, {num_heads};"));
    k.bra_if(p_h, &l_done);
    k.pdl_wait();

    let q_abs_el = k.reg(PtxType::U64);
    let q_abs_b = k.reg(PtxType::U64);
    let q_abs_base = k.reg(PtxType::U64);
    let out_base = k.reg(PtxType::U64);
    let q_abs_f32_b = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {q_abs_el}, {h}, {d_kv_lora};"));
    k.emit(format!("shl.b64 {q_abs_b}, {q_abs_el}, 1;"));
    k.emit(format!("shl.b64 {q_abs_f32_b}, {q_abs_el}, 2;"));
    k.emit(format!("add.u64 {q_abs_base}, {q_absorbed}, {q_abs_b};"));
    k.emit(format!("add.u64 {out_base}, {out_latent}, {q_abs_f32_b};"));

    let q_pe_el = k.reg(PtxType::U64);
    let q_pe_b = k.reg(PtxType::U64);
    let q_pe_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {q_pe_el}, {h}, {d_rope};"));
    k.emit(format!("shl.b64 {q_pe_b}, {q_pe_el}, 1;"));
    k.emit(format!("add.u64 {q_pe_base}, {q_rope}, {q_pe_b};"));

    let abs_lim = k.reg(PtxType::U32);
    k.emit(format!("min.u32 {abs_lim}, {d_kv_lora}, 1024;"));
    let l_qa = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {l_qa}, {tid};"));
    let l_qalp = k.label("mla_qa_lp");
    let l_qaend = k.label("mla_qa_end");
    let p_qa = k.reg(PtxType::Pred);
    k.emit_label(&l_qalp);
    k.emit(format!("setp.ge.u32 {p_qa}, {l_qa}, {abs_lim};"));
    k.bra_if(p_qa, &l_qaend);
    {
        let qp = k.addr_add_u32_elem(q_abs_base, l_qa, 2);
        let qraw = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {qraw}, [{qp}];"));
        let qf = k.bf16_to_f32(qraw);
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {l_qa}, 4, {smem};"));
        k.emit(format!("st.shared.f32 [{sp}], {qf};"));
        k.emit(format!("add.u32 {l_qa}, {l_qa}, 128;"));
        k.bra(&l_qalp);
    }
    k.emit_label(&l_qaend);

    let pe_lim = k.reg(PtxType::U32);
    k.emit(format!("min.u32 {pe_lim}, {d_rope}, 256;"));
    let d_qp = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d_qp}, {tid};"));
    let l_qplp = k.label("mla_qp_lp");
    let l_qpend = k.label("mla_qp_end");
    let p_qp = k.reg(PtxType::Pred);
    k.emit_label(&l_qplp);
    k.emit(format!("setp.ge.u32 {p_qp}, {d_qp}, {pe_lim};"));
    k.bra_if(p_qp, &l_qpend);
    {
        let qp = k.addr_add_u32_elem(q_pe_base, d_qp, 2);
        let qraw = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {qraw}, [{qp}];"));
        let qf = k.bf16_to_f32(qraw);
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {d_qp}, 4, {q_pe_sm};"));
        k.emit(format!("st.shared.f32 [{sp}], {qf};"));
        k.emit(format!("add.u32 {d_qp}, {d_qp}, 128;"));
        k.bra(&l_qplp);
    }
    k.emit_label(&l_qpend);
    k.bar_sync();

    let stride = k.reg(PtxType::U32);
    let n_chunks_raw = k.reg(PtxType::U32);
    let n_chunks = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {stride}, {d_kv_lora}, {d_rope};"));
    k.emit(format!("add.u32 {n_chunks_raw}, {d_kv_lora}, 127;"));
    k.emit(format!("shr.u32 {n_chunks_raw}, {n_chunks_raw}, 7;"));
    k.emit(format!("min.u32 {n_chunks}, {n_chunks_raw}, 16;"));

    let neg_inf = format!("0f{:08x}", (-1e30_f32).to_bits());
    let m_loc = k.reg(PtxType::F32);
    let l_loc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {m_loc}, {neg_inf};"));
    k.emit(format!("mov.f32 {l_loc}, 0f00000000;"));

    let o_loc = k.reg_array(PtxType::F32, 16);
    let c_reg = k.reg_array(PtxType::F32, 16);
    let l_idx = k.reg_array(PtxType::U32, 16);
    let p_l_in = k.reg_array(PtxType::Pred, 16);
    let p_c_in = k.reg_array(PtxType::Pred, 16);
    for c in 0..16usize {
        k.emit(format!("mov.f32 {}, 0f00000000;", o_loc[c]));
        k.emit(format!("mov.f32 {}, 0f00000000;", c_reg[c]));
        k.emit(format!("add.u32 {}, {tid}, {};", l_idx[c], (c as u32) * 128));
        k.emit(format!("setp.lt.u32 {}, {}, {d_kv_lora};", p_l_in[c], l_idx[c]));
        k.emit(format!("setp.lt.u32 {}, {}, {n_chunks};", p_c_in[c], c as u32));
    }

    let t = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t}, 0;"));
    let l_tlp = k.label("mla_tlp");
    let l_tend = k.label("mla_tend");
    let p_t = k.reg(PtxType::Pred);
    k.emit_label(&l_tlp);
    k.emit(format!("setp.ge.u32 {p_t}, {t}, {seq_len};"));
    k.bra_if(p_t, &l_tend);
    {
        let kv_el = k.reg(PtxType::U64);
        let kv_b = k.reg(PtxType::U64);
        let kv_base = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {kv_el}, {t}, {stride};"));
        k.emit(format!("shl.b64 {kv_b}, {kv_el}, 1;"));
        k.emit(format!("add.u64 {kv_base}, {latent_kv}, {kv_b};"));
        let kpe_base = k.addr_add_u32_elem(kv_base, d_kv_lora, 2);

        let dot = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {dot}, 0f00000000;"));

        let l_c_end = k.label("mla_c_end");
        for c in 0..16usize {
            k.bra_if_not(p_c_in[c], &l_c_end);
            let l_skip_el = k.label(&format!("mla_csk_{c}"));
            k.emit(format!("mov.f32 {}, 0f00000000;", c_reg[c]));
            k.bra_if_not(p_l_in[c], &l_skip_el);
            let cp = k.addr_add_u32_elem(kv_base, l_idx[c], 2);
            let craw = k.reg(PtxType::U16);
            k.emit(format!("ld.global.nc.u16 {craw}, [{cp}];"));
            let cv = k.bf16_to_f32(craw);
            k.emit(format!("mov.f32 {}, {cv};", c_reg[c]));
            let qv = if c < 8 {
                let sp = k.reg(PtxType::U32);
                let qf = k.reg(PtxType::F32);
                k.emit(format!("mad.lo.u32 {sp}, {}, 4, {smem};", l_idx[c]));
                k.emit(format!("ld.shared.f32 {qf}, [{sp}];"));
                qf
            } else {
                let qp = k.addr_add_u32_elem(q_abs_base, l_idx[c], 2);
                let qraw = k.reg(PtxType::U16);
                k.emit(format!("ld.global.nc.u16 {qraw}, [{qp}];"));
                k.bf16_to_f32(qraw)
            };
            k.emit(format!("fma.rn.f32 {dot}, {qv}, {cv}, {dot};"));
            k.emit_label(&l_skip_el);
        }
        k.emit_label(&l_c_end);

        let l_ov = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {l_ov}, {n_chunks}, 7;"));
        k.emit(format!("add.u32 {l_ov}, {l_ov}, {tid};"));
        let l_ovlp = k.label("mla_ov_lp");
        let l_ovend = k.label("mla_ov_end");
        let p_ov = k.reg(PtxType::Pred);
        k.emit_label(&l_ovlp);
        k.emit(format!("setp.ge.u32 {p_ov}, {l_ov}, {d_kv_lora};"));
        k.bra_if(p_ov, &l_ovend);
        {
            let cp = k.addr_add_u32_elem(kv_base, l_ov, 2);
            let qp = k.addr_add_u32_elem(q_abs_base, l_ov, 2);
            let craw = k.reg(PtxType::U16);
            let qraw = k.reg(PtxType::U16);
            k.emit(format!("ld.global.nc.u16 {craw}, [{cp}];"));
            k.emit(format!("ld.global.nc.u16 {qraw}, [{qp}];"));
            let cv = k.bf16_to_f32(craw);
            let qv = k.bf16_to_f32(qraw);
            k.emit(format!("fma.rn.f32 {dot}, {qv}, {cv}, {dot};"));
            k.emit(format!("add.u32 {l_ov}, {l_ov}, 128;"));
            k.bra(&l_ovlp);
        }
        k.emit_label(&l_ovend);

        let d_ro = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {d_ro}, {tid};"));
        let l_rolp = k.label("mla_ro_lp");
        let l_roend = k.label("mla_ro_end");
        let p_ro = k.reg(PtxType::Pred);
        k.emit_label(&l_rolp);
        k.emit(format!("setp.ge.u32 {p_ro}, {d_ro}, {d_rope};"));
        k.bra_if(p_ro, &l_roend);
        {
            let kp = k.addr_add_u32_elem(kpe_base, d_ro, 2);
            let kraw = k.reg(PtxType::U16);
            k.emit(format!("ld.global.nc.u16 {kraw}, [{kp}];"));
            let kv = k.bf16_to_f32(kraw);
            let p_sm = k.reg(PtxType::Pred);
            let l_ro_g = k.label("mla_ro_g");
            let l_ro_f = k.label("mla_ro_f");
            let qv = k.reg(PtxType::F32);
            k.emit(format!("setp.lt.u32 {p_sm}, {d_ro}, 256;"));
            k.bra_if_not(p_sm, &l_ro_g);
            {
                let sp = k.reg(PtxType::U32);
                k.emit(format!("mad.lo.u32 {sp}, {d_ro}, 4, {q_pe_sm};"));
                k.emit(format!("ld.shared.f32 {qv}, [{sp}];"));
                k.bra(&l_ro_f);
            }
            k.emit_label(&l_ro_g);
            {
                let qp = k.addr_add_u32_elem(q_pe_base, d_ro, 2);
                let qraw = k.reg(PtxType::U16);
                k.emit(format!("ld.global.nc.u16 {qraw}, [{qp}];"));
                let qf = k.bf16_to_f32(qraw);
                k.emit(format!("mov.f32 {qv}, {qf};"));
            }
            k.emit_label(&l_ro_f);
            k.emit(format!("fma.rn.f32 {dot}, {qv}, {kv}, {dot};"));
            k.emit(format!("add.u32 {d_ro}, {d_ro}, 128;"));
            k.bra(&l_rolp);
        }
        k.emit_label(&l_roend);

        let tot_dot = emit_block128_sum_reduce(k, red_sm, tid, dot);
        let score = k.reg(PtxType::F32);
        let abs_s = k.reg(PtxType::F32);
        let p_fin = k.reg(PtxType::Pred);
        let l_skip_sc = k.label("mla_sk_sc");
        k.emit(format!("mul.f32 {score}, {tot_dot}, {scale};"));
        k.emit(format!("abs.f32 {abs_s}, {score};"));
        k.emit(format!("setp.lt.f32 {p_fin}, {abs_s}, 0f7f800000;"));
        k.bra_if_not(p_fin, &l_skip_sc);
        {
            let new_m = k.reg(PtxType::F32);
            let dm_old = k.reg(PtxType::F32);
            let dm_new = k.reg(PtxType::F32);
            let p_has = k.reg(PtxType::Pred);
            let alpha = k.reg(PtxType::F32);
            k.emit(format!("max.f32 {new_m}, {m_loc}, {score};"));
            k.emit(format!("setp.gt.f32 {p_has}, {l_loc}, 0f00000000;"));
            k.emit(format!("sub.f32 {dm_old}, {m_loc}, {new_m};"));
            k.emit(format!("sub.f32 {dm_new}, {score}, {new_m};"));
            let a_raw = k.exp_f32(dm_old);
            k.emit(format!("selp.f32 {alpha}, {a_raw}, 0f00000000, {p_has};"));
            let w_val = k.exp_f32(dm_new);
            k.emit(format!("mov.f32 {m_loc}, {new_m};"));
            k.emit(format!("fma.rn.f32 {l_loc}, {l_loc}, {alpha}, {w_val};"));

            let l_o_end = k.label("mla_o_end");
            for c in 0..16usize {
                k.bra_if_not(p_c_in[c], &l_o_end);
                let scaled = k.reg(PtxType::F32);
                k.emit(format!("mul.f32 {scaled}, {}, {alpha};", o_loc[c]));
                k.emit(format!("fma.rn.f32 {}, {w_val}, {}, {scaled};", o_loc[c], c_reg[c]));
            }
            k.emit_label(&l_o_end);
        }
        k.emit_label(&l_skip_sc);

        k.emit(format!("add.u32 {t}, {t}, 1;"));
        k.bra(&l_tlp);
    }
    k.emit_label(&l_tend);

    let p_lpos = k.reg(PtxType::Pred);
    let p_lfin = k.reg(PtxType::Pred);
    let p_lok = k.reg(PtxType::Pred);
    let inv_raw = k.reg(PtxType::F32);
    let inv_l = k.reg(PtxType::F32);
    k.emit(format!("setp.gt.f32 {p_lpos}, {l_loc}, 0f00000000;"));
    k.emit(format!("setp.lt.f32 {p_lfin}, {l_loc}, 0f7f800000;"));
    k.emit(format!("and.pred {p_lok}, {p_lpos}, {p_lfin};"));
    k.emit(format!("div.rn.f32 {inv_raw}, 0f3f800000, {l_loc};"));
    k.emit(format!("selp.f32 {inv_l}, {inv_raw}, 0f00000000, {p_lok};"));

    let l_st_end = k.label("mla_st_end");
    for c in 0..16usize {
        k.bra_if_not(p_c_in[c], &l_st_end);
        let ov = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {ov}, {}, {inv_l};", o_loc[c]));
        let op = k.addr_add_u32_elem(out_base, l_idx[c], 4);
        k.emit(format!("@{} st.global.f32 [{op}], {ov};", p_l_in[c]));
    }
    k.emit_label(&l_st_end);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Projects `out_latent` (`[num_heads, d_kv_lora]` F32) through per-head `w_uv`
/// (`[num_heads, d_v, d_kv_lora]` BF16) into `out_v` (`[num_heads, d_v]` BF16).
/// Grid: `(ceil(d_v / 4), num_heads, 1)`, Block: `128`, Static SMEM: `0`.
fn emit_mla_project_v_bf16(k: &mut PtxKernel) {
    let out_latent = k.param_u64("out_latent");
    let w_uv = k.param_u64("w_uv");
    let out_v = k.param_u64("out_v");
    let num_heads = k.param_u32("num_heads");
    let d_v = k.param_u32("d_v");
    let d_kv_lora = k.param_u32("d_kv_lora");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let h = k.ctaid_y();

    let v = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {v}, {cid_x}, 4, {wid};"));
    let l_done = k.label("mla_pv_done");
    let p_h = k.reg(PtxType::Pred);
    let p_v = k.reg(PtxType::Pred);
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_h}, {h}, {num_heads};"));
    k.emit(format!("setp.ge.u32 {p_v}, {v}, {d_v};"));
    k.emit(format!("or.pred {p_oob}, {p_h}, {p_v};"));
    k.bra_if(p_oob, &l_done);
    k.pdl_wait();

    let lat_el = k.reg(PtxType::U64);
    let lat_b = k.reg(PtxType::U64);
    let lat_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {lat_el}, {h}, {d_kv_lora};"));
    k.emit(format!("shl.b64 {lat_b}, {lat_el}, 2;"));
    k.emit(format!("add.u64 {lat_base}, {out_latent}, {lat_b};"));

    let hv_row = k.reg(PtxType::U32);
    let w_el = k.reg(PtxType::U64);
    let w_b = k.reg(PtxType::U64);
    let w_base = k.reg(PtxType::U64);
    k.emit(format!("mad.lo.u32 {hv_row}, {h}, {d_v}, {v};"));
    k.emit(format!("mul.wide.u32 {w_el}, {hv_row}, {d_kv_lora};"));
    k.emit(format!("shl.b64 {w_b}, {w_el}, 1;"));
    k.emit(format!("add.u64 {w_base}, {w_uv}, {w_b};"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));
    let l = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {l}, {lane};"));
    let l_lp = k.label("mla_pv_lp");
    let l_end = k.label("mla_pv_end");
    let p_l = k.reg(PtxType::Pred);
    k.emit_label(&l_lp);
    k.emit(format!("setp.ge.u32 {p_l}, {l}, {d_kv_lora};"));
    k.bra_if(p_l, &l_end);
    {
        let wp = k.addr_add_u32_elem(w_base, l, 2);
        let lp = k.addr_add_u32_elem(lat_base, l, 4);
        let w_raw = k.reg(PtxType::U16);
        let lat_f = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.u16 {w_raw}, [{wp}];"));
        k.emit(format!("ld.global.nc.f32 {lat_f}, [{lp}];"));
        let wf = k.bf16_to_f32(w_raw);
        k.emit(format!("fma.rn.f32 {acc}, {wf}, {lat_f}, {acc};"));
        k.emit(format!("add.u32 {l}, {l}, 32;"));
        k.bra(&l_lp);
    }
    k.emit_label(&l_end);

    let tot = k.warp_reduce_sum_f32(acc);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let bf = k.f32_to_bf16(tot);
    let op = k.addr_add_u32_elem(out_v, hv_row, 2);
    k.emit(format!("@{p_l0} st.global.b16 [{op}], {bf};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Elementwise BF16 gated activation: `out[i] = bf16(act(gate[i]) * up[i])`.
/// `is_geglu == 0` -> SiLU (SwiGLU), `is_geglu != 0` -> GeLU-tanh (GeGLU).
/// Grid: `(ceil(count / 256), 1, 1)`, Block: `256`.
fn emit_act_mul_bf16(k: &mut PtxKernel) {
    let gate = k.param_u64("gate");
    let up = k.param_u64("up");
    let out = k.param_u64("out");
    let count = k.param_u32("count");
    let is_geglu = k.param_u32("is_geglu");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {idx}, {cid}, 256, {tid};"));

    let l_done = k.label("actmul_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {idx}, {count};"));
    k.bra_if(p_oob, &l_done);
    k.pdl_wait();

    let gp = k.addr_add_u32_elem(gate, idx, 2);
    let up_p = k.addr_add_u32_elem(up, idx, 2);
    let op = k.addr_add_u32_elem(out, idx, 2);
    let gr = k.reg(PtxType::U16);
    let ur = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {gr}, [{gp}];"));
    k.emit(format!("ld.global.nc.u16 {ur}, [{up_p}];"));
    let gf = k.bf16_to_f32(gr);
    let uf = k.bf16_to_f32(ur);

    let act_v = k.reg(PtxType::F32);
    let p_ge = k.reg(PtxType::Pred);
    let l_ge = k.label("actmul_ge");
    let l_mul = k.label("actmul_mul");
    k.emit(format!("setp.ne.u32 {p_ge}, {is_geglu}, 0;"));
    k.bra_if(p_ge, &l_ge);
    {
        let s = k.silu_f32(gf);
        k.emit(format!("mov.f32 {act_v}, {s};"));
        k.bra(&l_mul);
    }
    k.emit_label(&l_ge);
    {
        let g = k.gelu_tanh_f32(gf);
        k.emit(format!("mov.f32 {act_v}, {g};"));
    }
    k.emit_label(&l_mul);

    let prod = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {prod}, {act_v}, {uf};"));
    let bf = k.f32_to_bf16(prod);
    k.emit(format!("st.global.b16 [{op}], {bf};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Splits interleaved MLA `q_full` (`[t_count, num_heads, d_nope + d_rope]` BF16) into
/// contiguous `q_nope` (`[t_count, num_heads, d_nope]`) and `q_rope` (`[t_count, num_heads, d_rope]`).
/// Grid: `(ceil((d_nope + d_rope) / 256), num_heads, t_count)`, Block: `256`.
fn emit_mla_split_q_bf16(k: &mut PtxKernel) {
    let q_full = k.param_u64("q_full");
    let q_nope = k.param_u64("q_nope");
    let q_rope = k.param_u64("q_rope");
    let t_count = k.param_u32("t_count");
    let num_heads = k.param_u32("num_heads");
    let d_nope = k.param_u32("d_nope");
    let d_rope = k.param_u32("d_rope");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let cid_x = k.ctaid_x();
    let h = k.ctaid_y();
    let t_idx = k.ctaid_z();

    let d = k.reg(PtxType::U32);
    let q_dim = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {d}, {cid_x}, 256, {tid};"));
    k.emit(format!("add.u32 {q_dim}, {d_nope}, {d_rope};"));

    let l_done = k.label("mla_sq_done");
    let p_h = k.reg(PtxType::Pred);
    let p_t = k.reg(PtxType::Pred);
    let p_d = k.reg(PtxType::Pred);
    let p_oob1 = k.reg(PtxType::Pred);
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_h}, {h}, {num_heads};"));
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {q_dim};"));
    k.emit(format!("or.pred {p_oob1}, {p_h}, {p_t};"));
    k.emit(format!("or.pred {p_oob}, {p_oob1}, {p_d};"));
    k.bra_if(p_oob, &l_done);
    k.pdl_wait();

    let th = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {th}, {t_idx}, {num_heads}, {h};"));
    let th64 = k.reg(PtxType::U64);
    let q_dim64 = k.reg(PtxType::U64);
    let d64 = k.reg(PtxType::U64);
    let src_el = k.reg(PtxType::U64);
    let src_b = k.reg(PtxType::U64);
    let src_p = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {th64}, {th};"));
    k.emit(format!("cvt.u64.u32 {q_dim64}, {q_dim};"));
    k.emit(format!("cvt.u64.u32 {d64}, {d};"));
    k.emit(format!("mad.lo.u64 {src_el}, {th64}, {q_dim64}, {d64};"));
    k.emit(format!("shl.b64 {src_b}, {src_el}, 1;"));
    k.emit(format!("add.u64 {src_p}, {q_full}, {src_b};"));

    let val = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {val}, [{src_p}];"));

    let p_nope = k.reg(PtxType::Pred);
    let l_rope = k.label("mla_sq_rope");
    k.emit(format!("setp.ge.u32 {p_nope}, {d}, {d_nope};"));
    k.bra_if(p_nope, &l_rope);
    {
        let dn64 = k.reg(PtxType::U64);
        let dst_el = k.reg(PtxType::U64);
        let dst_b = k.reg(PtxType::U64);
        let dst_p = k.reg(PtxType::U64);
        k.emit(format!("cvt.u64.u32 {dn64}, {d_nope};"));
        k.emit(format!("mad.lo.u64 {dst_el}, {th64}, {dn64}, {d64};"));
        k.emit(format!("shl.b64 {dst_b}, {dst_el}, 1;"));
        k.emit(format!("add.u64 {dst_p}, {q_nope}, {dst_b};"));
        k.emit(format!("st.global.b16 [{dst_p}], {val};"));
        k.bra(&l_done);
    }
    k.emit_label(&l_rope);
    {
        let d_sub = k.reg(PtxType::U32);
        let d_sub64 = k.reg(PtxType::U64);
        let dr64 = k.reg(PtxType::U64);
        let dst_el = k.reg(PtxType::U64);
        let dst_b = k.reg(PtxType::U64);
        let dst_p = k.reg(PtxType::U64);
        k.emit(format!("sub.u32 {d_sub}, {d}, {d_nope};"));
        k.emit(format!("cvt.u64.u32 {d_sub64}, {d_sub};"));
        k.emit(format!("cvt.u64.u32 {dr64}, {d_rope};"));
        k.emit(format!("mad.lo.u64 {dst_el}, {th64}, {dr64}, {d_sub64};"));
        k.emit(format!("shl.b64 {dst_b}, {dst_el}, 1;"));
        k.emit(format!("add.u64 {dst_p}, {q_rope}, {dst_b};"));
        k.emit(format!("st.global.b16 [{dst_p}], {val};"));
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Fused MLA KV-latent RMSNorm + RoPE (on `k_pe` and all heads of `q_rope`) + latent cache append.
/// Writes `[c_kv, k_pe]` into `latent_kv[start_pos + t, 0..d_kv_lora + d_rope]`.
/// Grid: `(t_count, 1, 1)`, Block: `256`, Static SMEM: `1056 B`.
fn emit_mla_kv_rope_append_bf16(k: &mut PtxKernel) {
    let kv_a = k.param_u64("kv_a");
    let kv_a_norm = k.param_u64("kv_a_norm");
    let inv_freq = k.param_u64("inv_freq");
    let q_rope = k.param_u64("q_rope");
    let latent_kv = k.param_u64("latent_kv");
    let pos_ptr = k.param_u64("pos_ptr");
    let pos_imm = k.param_u32("pos_imm");
    let t_count = k.param_u32("t_count");
    let num_heads = k.param_u32("num_heads");
    let d_kv_lora = k.param_u32("d_kv_lora");
    let d_rope = k.param_u32("d_rope");
    let rotary_dim = k.param_u32("rotary_dim");
    let rope_neox = k.param_u32("rope_neox");
    let eps = k.param_f32("eps");

    k.set_maxntid(256);
    // SMEM: sm_red[8] f32 (32 B) + sm_pe[256] f32 (1024 B) = 1056 B.
    let smem = k.static_smem_u32(1056);
    let sm_pe = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {sm_pe}, {smem}, 32;"));

    let tid = k.tid_x();
    let t_idx = k.ctaid_x();
    let l_done = k.label("mla_app_done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);
    k.pdl_wait();

    let start_pos = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {start_pos}, {pos_imm};"));
    let p_ptr = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_ptr}, {pos_ptr}, 0;"));
    k.emit(format!("@{p_ptr} ld.global.u32 {start_pos}, [{pos_ptr}];"));
    let pos = k.reg(PtxType::U32);
    let pos_f = k.reg(PtxType::F32);
    k.emit(format!("add.u32 {pos}, {start_pos}, {t_idx};"));
    k.emit(format!("cvt.rn.f32.u32 {pos_f}, {pos};"));

    let stride = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {stride}, {d_kv_lora}, {d_rope};"));
    let src_el = k.reg(PtxType::U64);
    let src_b = k.reg(PtxType::U64);
    let src_base = k.reg(PtxType::U64);
    let dst_el = k.reg(PtxType::U64);
    let dst_b = k.reg(PtxType::U64);
    let dst_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {src_el}, {t_idx}, {stride};"));
    k.emit(format!("shl.b64 {src_b}, {src_el}, 1;"));
    k.emit(format!("add.u64 {src_base}, {kv_a}, {src_b};"));
    k.emit(format!("mul.wide.u32 {dst_el}, {pos}, {stride};"));
    k.emit(format!("shl.b64 {dst_b}, {dst_el}, 1;"));
    k.emit(format!("add.u64 {dst_base}, {latent_kv}, {dst_b};"));

    // 1. RMSNorm c_kv[0..d_kv_lora] into latent_kv[pos, 0..d_kv_lora].
    let sq = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sq}, 0f00000000;"));
    let l_idx = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {l_idx}, {tid};"));
    let l_sq = k.label("mla_app_sq");
    let l_sq_end = k.label("mla_app_sq_end");
    let p_l = k.reg(PtxType::Pred);
    k.emit_label(&l_sq);
    k.emit(format!("setp.ge.u32 {p_l}, {l_idx}, {d_kv_lora};"));
    k.bra_if(p_l, &l_sq_end);
    {
        let sp = k.addr_add_u32_elem(src_base, l_idx, 2);
        let raw = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {raw}, [{sp}];"));
        let vf = k.bf16_to_f32(raw);
        k.emit(format!("fma.rn.f32 {sq}, {vf}, {vf}, {sq};"));
        k.emit(format!("add.u32 {l_idx}, {l_idx}, 256;"));
        k.bra(&l_sq);
    }
    k.emit_label(&l_sq_end);

    let tot_sq = emit_block256_sum_reduce(k, smem, tid, sq);
    let dl_max = k.reg(PtxType::U32);
    let dl_f = k.reg(PtxType::F32);
    let mean = k.reg(PtxType::F32);
    let var = k.reg(PtxType::F32);
    let inv = k.reg(PtxType::F32);
    k.emit(format!("max.u32 {dl_max}, {d_kv_lora}, 1;"));
    k.emit(format!("cvt.rn.f32.u32 {dl_f}, {dl_max};"));
    k.emit(format!("div.rn.f32 {mean}, {tot_sq}, {dl_f};"));
    k.emit(format!("add.f32 {var}, {mean}, {eps};"));
    k.emit(format!("rsqrt.approx.ftz.f32 {inv}, {var};"));

    k.emit(format!("mov.u32 {l_idx}, {tid};"));
    let l_wr = k.label("mla_app_wr");
    let l_wr_end = k.label("mla_app_wr_end");
    k.emit_label(&l_wr);
    k.emit(format!("setp.ge.u32 {p_l}, {l_idx}, {d_kv_lora};"));
    k.bra_if(p_l, &l_wr_end);
    {
        let sp = k.addr_add_u32_elem(src_base, l_idx, 2);
        let wp = k.addr_add_u32_elem(kv_a_norm, l_idx, 4);
        let dp = k.addr_add_u32_elem(dst_base, l_idx, 2);
        let raw = k.reg(PtxType::U16);
        let wf = k.reg(PtxType::F32);
        let n1 = k.reg(PtxType::F32);
        let n2 = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.u16 {raw}, [{sp}];"));
        k.emit(format!("ld.global.nc.f32 {wf}, [{wp}];"));
        let vf = k.bf16_to_f32(raw);
        k.emit(format!("mul.f32 {n1}, {vf}, {inv};"));
        k.emit(format!("mul.f32 {n2}, {n1}, {wf};"));
        let bf = k.f32_to_bf16(n2);
        k.emit(format!("st.global.b16 [{dp}], {bf};"));
        k.emit(format!("add.u32 {l_idx}, {l_idx}, 256;"));
        k.bra(&l_wr);
    }
    k.emit_label(&l_wr_end);

    // 2. Load k_pe[0..min(d_rope, 256)] into sm_pe, apply RoPE, store to latent_kv[pos, d_kv_lora..].
    let pe_lim = k.reg(PtxType::U32);
    k.emit(format!("min.u32 {pe_lim}, {d_rope}, 256;"));
    let src_pe_base = k.addr_add_u32_elem(src_base, d_kv_lora, 2);
    let dst_pe_base = k.addr_add_u32_elem(dst_base, d_kv_lora, 2);
    let p_pe = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_pe}, {tid}, {pe_lim};"));
    let l_skip_ld = k.label("mla_app_skld");
    k.bra_if_not(p_pe, &l_skip_ld);
    {
        let kp = k.addr_add_u32_elem(src_pe_base, tid, 2);
        let raw = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {raw}, [{kp}];"));
        let kf = k.bf16_to_f32(raw);
        let smp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {smp}, {tid}, 4, {sm_pe};"));
        k.emit(format!("st.shared.f32 [{smp}], {kf};"));
    }
    k.emit_label(&l_skip_ld);
    k.bar_sync();

    let rot_min = k.reg(PtxType::U32);
    let pairs = k.reg(PtxType::U32);
    let p_neox = k.reg(PtxType::Pred);
    k.emit(format!("min.u32 {rot_min}, {rotary_dim}, {d_rope};"));
    k.emit(format!("shr.u32 {pairs}, {rot_min}, 1;"));
    k.emit(format!("setp.ne.u32 {p_neox}, {rope_neox}, 0;"));

    let p_pair = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_pair}, {tid}, {pairs};"));
    let l_skip_krot = k.label("mla_app_skkr");
    k.bra_if_not(p_pair, &l_skip_krot);
    {
        let ifp = k.addr_add_u32_elem(inv_freq, tid, 4);
        let freq = k.reg(PtxType::F32);
        let angle = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {freq}, [{ifp}];"));
        k.emit(format!("mul.f32 {angle}, {pos_f}, {freq};"));
        let (sn, cs) = k.sin_cos_f32(angle);

        let i2 = k.reg(PtxType::U32);
        let i2p1 = k.reg(PtxType::U32);
        let ip = k.reg(PtxType::U32);
        let idx0 = k.reg(PtxType::U32);
        let idx1 = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {i2}, {tid}, 1;"));
        k.emit(format!("add.u32 {i2p1}, {i2}, 1;"));
        k.emit(format!("add.u32 {ip}, {tid}, {pairs};"));
        k.emit(format!("selp.u32 {idx0}, {tid}, {i2}, {p_neox};"));
        k.emit(format!("selp.u32 {idx1}, {ip}, {i2p1}, {p_neox};"));

        let p_in = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_in}, {idx1}, {pe_lim};"));
        let l_skip_in = k.label("mla_app_skin");
        k.bra_if_not(p_in, &l_skip_in);
        {
            let sp0 = k.reg(PtxType::U32);
            let sp1 = k.reg(PtxType::U32);
            let x0 = k.reg(PtxType::F32);
            let x1 = k.reg(PtxType::F32);
            let t0 = k.reg(PtxType::F32);
            let t1 = k.reg(PtxType::F32);
            let y0 = k.reg(PtxType::F32);
            let y1 = k.reg(PtxType::F32);
            k.emit(format!("mad.lo.u32 {sp0}, {idx0}, 4, {sm_pe};"));
            k.emit(format!("mad.lo.u32 {sp1}, {idx1}, 4, {sm_pe};"));
            k.emit(format!("ld.shared.f32 {x0}, [{sp0}];"));
            k.emit(format!("ld.shared.f32 {x1}, [{sp1}];"));
            k.emit(format!("mul.f32 {t0}, {x0}, {cs};"));
            k.emit(format!("mul.f32 {t1}, {x1}, {sn};"));
            k.emit(format!("sub.f32 {y0}, {t0}, {t1};"));
            k.emit(format!("mul.f32 {t0}, {x0}, {sn};"));
            k.emit(format!("fma.rn.f32 {y1}, {x1}, {cs}, {t0};"));
            k.emit(format!("st.shared.f32 [{sp0}], {y0};"));
            k.emit(format!("st.shared.f32 [{sp1}], {y1};"));
        }
        k.emit_label(&l_skip_in);
    }
    k.emit_label(&l_skip_krot);
    k.bar_sync();

    let l_skip_st = k.label("mla_app_skst");
    k.bra_if_not(p_pe, &l_skip_st);
    {
        let smp = k.reg(PtxType::U32);
        let kv = k.reg(PtxType::F32);
        k.emit(format!("mad.lo.u32 {smp}, {tid}, 4, {sm_pe};"));
        k.emit(format!("ld.shared.f32 {kv}, [{smp}];"));
        let bf = k.f32_to_bf16(kv);
        let dp = k.addr_add_u32_elem(dst_pe_base, tid, 2);
        k.emit(format!("st.global.b16 [{dp}], {bf};"));
    }
    k.emit_label(&l_skip_st);

    // 3. Apply RoPE in-place to q_rope[t_idx, h, 0..d_rope] for all heads h.
    let l_skip_qrot = k.label("mla_app_skqr");
    k.bra_if_not(p_pair, &l_skip_qrot);
    {
        let ifp = k.addr_add_u32_elem(inv_freq, tid, 4);
        let freq = k.reg(PtxType::F32);
        let angle = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {freq}, [{ifp}];"));
        k.emit(format!("mul.f32 {angle}, {pos_f}, {freq};"));
        let (sn, cs) = k.sin_cos_f32(angle);

        let i2 = k.reg(PtxType::U32);
        let i2p1 = k.reg(PtxType::U32);
        let ip = k.reg(PtxType::U32);
        let idx0 = k.reg(PtxType::U32);
        let idx1 = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {i2}, {tid}, 1;"));
        k.emit(format!("add.u32 {i2p1}, {i2}, 1;"));
        k.emit(format!("add.u32 {ip}, {tid}, {pairs};"));
        k.emit(format!("selp.u32 {idx0}, {tid}, {i2}, {p_neox};"));
        k.emit(format!("selp.u32 {idx1}, {ip}, {i2p1}, {p_neox};"));

        let h = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {h}, 0;"));
        let l_hlp = k.label("mla_app_hlp");
        let l_hend = k.label("mla_app_hend");
        let p_h = k.reg(PtxType::Pred);
        k.emit_label(&l_hlp);
        k.emit(format!("setp.ge.u32 {p_h}, {h}, {num_heads};"));
        k.bra_if(p_h, &l_hend);
        {
            let th = k.reg(PtxType::U32);
            let qr_el = k.reg(PtxType::U64);
            let qr_b = k.reg(PtxType::U64);
            let qr_base = k.reg(PtxType::U64);
            k.emit(format!("mad.lo.u32 {th}, {t_idx}, {num_heads}, {h};"));
            k.emit(format!("mul.wide.u32 {qr_el}, {th}, {d_rope};"));
            k.emit(format!("shl.b64 {qr_b}, {qr_el}, 1;"));
            k.emit(format!("add.u64 {qr_base}, {q_rope}, {qr_b};"));

            let p0 = k.addr_add_u32_elem(qr_base, idx0, 2);
            let p1 = k.addr_add_u32_elem(qr_base, idx1, 2);
            let r0 = k.reg(PtxType::U16);
            let r1 = k.reg(PtxType::U16);
            k.emit(format!("ld.global.u16 {r0}, [{p0}];"));
            k.emit(format!("ld.global.u16 {r1}, [{p1}];"));
            let x0 = k.bf16_to_f32(r0);
            let x1 = k.bf16_to_f32(r1);
            let t0 = k.reg(PtxType::F32);
            let t1 = k.reg(PtxType::F32);
            let y0 = k.reg(PtxType::F32);
            let y1 = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {t0}, {x0}, {cs};"));
            k.emit(format!("mul.f32 {t1}, {x1}, {sn};"));
            k.emit(format!("sub.f32 {y0}, {t0}, {t1};"));
            k.emit(format!("mul.f32 {t0}, {x0}, {sn};"));
            k.emit(format!("fma.rn.f32 {y1}, {x1}, {cs}, {t0};"));
            let b0 = k.f32_to_bf16(y0);
            let b1 = k.f32_to_bf16(y1);
            k.emit(format!("st.global.b16 [{p0}], {b0};"));
            k.emit(format!("st.global.b16 [{p1}], {b1};"));

            k.emit(format!("add.u32 {h}, {h}, 1;"));
            k.bra(&l_hlp);
        }
        k.emit_label(&l_hend);
    }
    k.emit_label(&l_skip_qrot);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}
/// (`[num_pages, num_kv_heads, head_dim]` BF16) from paged `k_pool` via `page_table`.
/// Grid: `(ceil(head_dim / 64), num_kv_heads, num_pages)`, Block: `64`, Static SMEM: `0`.
fn emit_quest_update_page_bounds_bf16(k: &mut PtxKernel) {
    let k_pool = k.param_u64("k_pool");
    let page_table = k.param_u64("page_table");
    let k_min = k.param_u64("k_min");
    let k_max = k.param_u64("k_max");
    let num_pages = k.param_u32("num_pages");
    let num_kv_heads = k.param_u32("num_kv_heads");
    let page_tokens = k.param_u32("page_tokens");
    let head_dim = k.param_u32("head_dim");
    let seq_len = k.param_u32("seq_len");

    k.set_maxntid(64);
    let tid = k.tid_x();
    let cid_x = k.ctaid_x();
    let kv_h = k.ctaid_y();
    let page_idx = k.ctaid_z();

    let d = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {d}, {cid_x}, 64, {tid};"));
    let l_done = k.label("qbnd_done");
    let p_d = k.reg(PtxType::Pred);
    let p_kvh = k.reg(PtxType::Pred);
    let p_pg = k.reg(PtxType::Pred);
    let p_dk = k.reg(PtxType::Pred);
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {head_dim};"));
    k.emit(format!("setp.ge.u32 {p_kvh}, {kv_h}, {num_kv_heads};"));
    k.emit(format!("setp.ge.u32 {p_pg}, {page_idx}, {num_pages};"));
    k.emit(format!("or.pred {p_dk}, {p_d}, {p_kvh};"));
    k.emit(format!("or.pred {p_oob}, {p_dk}, {p_pg};"));
    k.bra_if(p_oob, &l_done);
    k.pdl_wait();

    let out_row = k.reg(PtxType::U32);
    let out_el = k.reg(PtxType::U64);
    let d64 = k.reg(PtxType::U64);
    let out_tot = k.reg(PtxType::U64);
    let out_boff = k.reg(PtxType::U64);
    let min_p = k.reg(PtxType::U64);
    let max_p = k.reg(PtxType::U64);
    k.emit(format!("mad.lo.u32 {out_row}, {page_idx}, {num_kv_heads}, {kv_h};"));
    k.emit(format!("mul.wide.u32 {out_el}, {out_row}, {head_dim};"));
    k.emit(format!("cvt.u64.u32 {d64}, {d};"));
    k.emit(format!("add.u64 {out_tot}, {out_el}, {d64};"));
    k.emit(format!("shl.b64 {out_boff}, {out_tot}, 1;"));
    k.emit(format!("add.u64 {min_p}, {k_min}, {out_boff};"));
    k.emit(format!("add.u64 {max_p}, {k_max}, {out_boff};"));

    let start_tok = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {start_tok}, {page_idx}, {page_tokens};"));
    let p_empty = k.reg(PtxType::Pred);
    let l_non_empty = k.label("qbnd_ne");
    k.emit(format!("setp.ge.u32 {p_empty}, {start_tok}, {seq_len};"));
    k.bra_if_not(p_empty, &l_non_empty);
    {
        let z_b16 = k.reg(PtxType::B16);
        k.emit(format!("mov.b16 {z_b16}, 0;"));
        k.emit(format!("st.global.b16 [{min_p}], {z_b16};"));
        k.emit(format!("st.global.b16 [{max_p}], {z_b16};"));
        k.bra(&l_done);
    }
    k.emit_label(&l_non_empty);

    let rem_tok = k.reg(PtxType::U32);
    let valid = k.reg(PtxType::U32);
    let ptp = k.addr_add_u32_elem(page_table, page_idx, 4);
    let phys_page = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {rem_tok}, {seq_len}, {start_tok};"));
    k.emit(format!("min.u32 {valid}, {page_tokens}, {rem_tok};"));
    k.emit(format!("ld.global.nc.u32 {phys_page}, [{ptp}];"));

    let pk_row = k.reg(PtxType::U32);
    let pt64 = k.reg(PtxType::U64);
    let hd64 = k.reg(PtxType::U64);
    let pk_el = k.reg(PtxType::U64);
    let pk_boff = k.reg(PtxType::U64);
    let page_kv_base = k.reg(PtxType::U64);
    let tok_stride_b = k.reg(PtxType::U64);
    k.emit(format!("mad.lo.u32 {pk_row}, {phys_page}, {num_kv_heads}, {kv_h};"));
    k.emit(format!("cvt.u64.u32 {pt64}, {page_tokens};"));
    k.emit(format!("cvt.u64.u32 {hd64}, {head_dim};"));
    k.emit(format!("mul.wide.u32 {pk_el}, {pk_row}, {page_tokens};"));
    k.emit(format!("mul.lo.u64 {pk_el}, {pk_el}, {hd64};"));
    k.emit(format!("shl.b64 {pk_boff}, {pk_el}, 1;"));
    k.emit(format!("add.u64 {page_kv_base}, {k_pool}, {pk_boff};"));
    k.emit(format!("shl.b64 {tok_stride_b}, {hd64}, 1;"));

    let kp0 = k.addr_add_u32_elem(page_kv_base, d, 2);
    let k0_raw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {k0_raw}, [{kp0}];"));
    let mn = k.bf16_to_f32(k0_raw);
    let mx = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {mx}, {mn};"));

    let t = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t}, 1;"));
    let kp_cur = k.reg(PtxType::U64);
    k.emit(format!("add.u64 {kp_cur}, {kp0}, {tok_stride_b};"));
    let l_tlp = k.label("qbnd_tlp");
    let l_tend = k.label("qbnd_tend");
    let p_t = k.reg(PtxType::Pred);
    k.emit_label(&l_tlp);
    k.emit(format!("setp.ge.u32 {p_t}, {t}, {valid};"));
    k.bra_if(p_t, &l_tend);
    {
        let kr = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {kr}, [{kp_cur}];"));
        let vf = k.bf16_to_f32(kr);
        k.emit(format!("min.f32 {mn}, {mn}, {vf};"));
        k.emit(format!("max.f32 {mx}, {mx}, {vf};"));
        k.emit(format!("add.u64 {kp_cur}, {kp_cur}, {tok_stride_b};"));
        k.emit(format!("add.u32 {t}, {t}, 1;"));
        k.bra(&l_tlp);
    }
    k.emit_label(&l_tend);

    let mn_bf = k.f32_to_bf16(mn);
    let mx_bf = k.f32_to_bf16(mx);
    k.emit(format!("st.global.b16 [{min_p}], {mn_bf};"));
    k.emit(format!("st.global.b16 [{max_p}], {mx_bf};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Computes Quest upper-bound page scores:
/// `page_scores[h, p] = sum_d max(q[h, d] * k_min[p, kv_h, d], q[h, d] * k_max[p, kv_h, d])`.
/// Grid: `(ceil(num_pages / 4), num_heads, 1)`, Block: `128`, Static SMEM: `0`.
fn emit_quest_score_pages_bf16(k: &mut PtxKernel) {
    let q_buf = k.param_u64("q_buf");
    let k_min = k.param_u64("k_min");
    let k_max = k.param_u64("k_max");
    let page_scores = k.param_u64("page_scores");
    let num_heads = k.param_u32("num_heads");
    let num_kv_heads = k.param_u32("num_kv_heads");
    let num_pages = k.param_u32("num_pages");
    let page_tokens = k.param_u32("page_tokens");
    let head_dim = k.param_u32("head_dim");
    let seq_len = k.param_u32("seq_len");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let h = k.ctaid_y();

    let page_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {page_idx}, {cid_x}, 4, {wid};"));
    let l_done = k.label("qsc_done");
    let p_h = k.reg(PtxType::Pred);
    let p_pg = k.reg(PtxType::Pred);
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_h}, {h}, {num_heads};"));
    k.emit(format!("setp.ge.u32 {p_pg}, {page_idx}, {num_pages};"));
    k.emit(format!("or.pred {p_oob}, {p_h}, {p_pg};"));
    k.bra_if(p_oob, &l_done);
    k.pdl_wait();

    let out_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {out_idx}, {h}, {num_pages}, {page_idx};"));
    let out_p = k.addr_add_u32_elem(page_scores, out_idx, 4);

    let start_tok = k.reg(PtxType::U32);
    let p_empty = k.reg(PtxType::Pred);
    let p_l0 = k.reg(PtxType::Pred);
    let l_active = k.label("qsc_act");
    k.emit(format!("mul.lo.u32 {start_tok}, {page_idx}, {page_tokens};"));
    k.emit(format!("setp.ge.u32 {p_empty}, {start_tok}, {seq_len};"));
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let neg_inf = format!("0f{:08x}", (-1e30_f32).to_bits());
    let neg_inf_r = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {neg_inf_r}, {neg_inf};"));
    k.bra_if_not(p_empty, &l_active);
    {
        k.emit(format!("@{p_l0} st.global.f32 [{out_p}], {neg_inf_r};"));
        k.bra(&l_done);
    }
    k.emit_label(&l_active);

    let kvh_safe = k.reg(PtxType::U32);
    let gqa_g = k.reg(PtxType::U32);
    let kv_h = k.reg(PtxType::U32);
    k.emit(format!("max.u32 {kvh_safe}, {num_kv_heads}, 1;"));
    k.emit(format!("div.u32 {gqa_g}, {num_heads}, {kvh_safe};"));
    k.emit(format!("max.u32 {gqa_g}, {gqa_g}, 1;"));
    k.emit(format!("div.u32 {kv_h}, {h}, {gqa_g};"));

    let q_el = k.reg(PtxType::U64);
    let q_b = k.reg(PtxType::U64);
    let q_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {q_el}, {h}, {head_dim};"));
    k.emit(format!("shl.b64 {q_b}, {q_el}, 1;"));
    k.emit(format!("add.u64 {q_base}, {q_buf}, {q_b};"));

    let k_row = k.reg(PtxType::U32);
    let k_el = k.reg(PtxType::U64);
    let k_b = k.reg(PtxType::U64);
    let kmn_base = k.reg(PtxType::U64);
    let kmx_base = k.reg(PtxType::U64);
    k.emit(format!("mad.lo.u32 {k_row}, {page_idx}, {num_kv_heads}, {kv_h};"));
    k.emit(format!("mul.wide.u32 {k_el}, {k_row}, {head_dim};"));
    k.emit(format!("shl.b64 {k_b}, {k_el}, 1;"));
    k.emit(format!("add.u64 {kmn_base}, {k_min}, {k_b};"));
    k.emit(format!("add.u64 {kmx_base}, {k_max}, {k_b};"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));
    let d = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d}, {lane};"));
    let l_dlp = k.label("qsc_dlp");
    let l_dend = k.label("qsc_dend");
    let p_d = k.reg(PtxType::Pred);
    k.emit_label(&l_dlp);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {head_dim};"));
    k.bra_if(p_d, &l_dend);
    {
        let qp = k.addr_add_u32_elem(q_base, d, 2);
        let mnp = k.addr_add_u32_elem(kmn_base, d, 2);
        let mxp = k.addr_add_u32_elem(kmx_base, d, 2);
        let qr = k.reg(PtxType::U16);
        let mnr = k.reg(PtxType::U16);
        let mxr = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {qr}, [{qp}];"));
        k.emit(format!("ld.global.nc.u16 {mnr}, [{mnp}];"));
        k.emit(format!("ld.global.nc.u16 {mxr}, [{mxp}];"));
        let qv = k.bf16_to_f32(qr);
        let kmn = k.bf16_to_f32(mnr);
        let kmx = k.bf16_to_f32(mxr);
        let p0 = k.reg(PtxType::F32);
        let p1 = k.reg(PtxType::F32);
        let bnd = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {p0}, {qv}, {kmn};"));
        k.emit(format!("mul.f32 {p1}, {qv}, {kmx};"));
        k.emit(format!("max.f32 {bnd}, {p0}, {p1};"));
        k.emit(format!("add.f32 {acc}, {acc}, {bnd};"));
        k.emit(format!("add.u32 {d}, {d}, 32;"));
        k.bra(&l_dlp);
    }
    k.emit_label(&l_dend);

    let tot = k.warp_reduce_sum_f32(acc);
    let abs_t = k.reg(PtxType::F32);
    let p_fin = k.reg(PtxType::Pred);
    let out_sc = k.reg(PtxType::F32);
    k.emit(format!("abs.f32 {abs_t}, {tot};"));
    k.emit(format!("setp.lt.f32 {p_fin}, {abs_t}, 0f7f800000;"));
    k.emit(format!("selp.f32 {out_sc}, {tot}, {neg_inf}, {p_fin};"));
    k.emit(format!("@{p_l0} st.global.f32 [{out_p}], {out_sc};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Paged GQA FlashAttention decode attending ONLY over
/// `selected_pages[h, 0..min(top_k_pages, num_pages)]` using `k_pool`/`v_pool` via `page_table`.
/// Grid: `(num_heads, 1, 1)`, Block: `128`, Static SMEM: `2592 B`.
fn emit_paged_gqa_quest_decode_bf16(k: &mut PtxKernel) {
    let q_buf = k.param_u64("q_buf");
    let k_pool = k.param_u64("k_pool");
    let v_pool = k.param_u64("v_pool");
    let page_table = k.param_u64("page_table");
    let selected_pages = k.param_u64("selected_pages");
    let out_buf = k.param_u64("out_buf");
    let num_heads = k.param_u32("num_heads");
    let num_kv_heads = k.param_u32("num_kv_heads");
    let num_pages = k.param_u32("num_pages");
    let top_k_pages = k.param_u32("top_k_pages");
    let page_tokens = k.param_u32("page_tokens");
    let head_dim = k.param_u32("head_dim");
    let seq_len = k.param_u32("seq_len");
    let scale = k.param_f32("scale");

    k.set_maxntid(128);
    // SMEM: sm_q[512] f32 (2048 B) + sm_m[4] f32 (16 B) + sm_l[4] f32 (16 B) + sm_o[128] f32 (512 B) = 2592 B.
    let smem = k.static_smem_u32(2592);
    let sm_m = k.reg(PtxType::U32);
    let sm_l = k.reg(PtxType::U32);
    let sm_o = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {sm_m}, {smem}, 2048;"));
    k.emit(format!("add.u32 {sm_l}, {smem}, 2064;"));
    k.emit(format!("add.u32 {sm_o}, {smem}, 2080;"));

    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let h = k.ctaid_x();

    let l_done = k.label("qdec_done");
    let p_h = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_h}, {h}, {num_heads};"));
    k.bra_if(p_h, &l_done);
    k.pdl_wait();

    let kvh_safe = k.reg(PtxType::U32);
    let gqa_g = k.reg(PtxType::U32);
    let kvh = k.reg(PtxType::U32);
    k.emit(format!("max.u32 {kvh_safe}, {num_kv_heads}, 1;"));
    k.emit(format!("div.u32 {gqa_g}, {num_heads}, {kvh_safe};"));
    k.emit(format!("max.u32 {gqa_g}, {gqa_g}, 1;"));
    k.emit(format!("div.u32 {kvh}, {h}, {gqa_g};"));

    let q_el = k.reg(PtxType::U64);
    let q_b = k.reg(PtxType::U64);
    let q_base = k.reg(PtxType::U64);
    let out_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {q_el}, {h}, {head_dim};"));
    k.emit(format!("shl.b64 {q_b}, {q_el}, 1;"));
    k.emit(format!("add.u64 {q_base}, {q_buf}, {q_b};"));
    k.emit(format!("add.u64 {out_base}, {out_buf}, {q_b};"));

    let q_tg_lim = k.reg(PtxType::U32);
    k.emit(format!("min.u32 {q_tg_lim}, {head_dim}, 512;"));
    let d_q = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d_q}, {tid};"));
    let l_qlp = k.label("qdec_qlp");
    let l_qend = k.label("qdec_qend");
    let p_q = k.reg(PtxType::Pred);
    k.emit_label(&l_qlp);
    k.emit(format!("setp.ge.u32 {p_q}, {d_q}, {q_tg_lim};"));
    k.bra_if(p_q, &l_qend);
    {
        let qp = k.addr_add_u32_elem(q_base, d_q, 2);
        let qraw = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {qraw}, [{qp}];"));
        let qf = k.bf16_to_f32(qraw);
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {d_q}, 4, {smem};"));
        k.emit(format!("st.shared.f32 [{sp}], {qf};"));
        k.emit(format!("add.u32 {d_q}, {d_q}, 128;"));
        k.bra(&l_qlp);
    }
    k.emit_label(&l_qend);
    k.bar_sync();

    let n_chunks_raw = k.reg(PtxType::U32);
    let n_chunks = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {n_chunks_raw}, {head_dim}, 31;"));
    k.emit(format!("shr.u32 {n_chunks_raw}, {n_chunks_raw}, 5;"));
    k.emit(format!("min.u32 {n_chunks}, {n_chunks_raw}, 16;"));

    let neg_inf = format!("0f{:08x}", (-1e30_f32).to_bits());
    let m_loc = k.reg(PtxType::F32);
    let l_loc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {m_loc}, {neg_inf};"));
    k.emit(format!("mov.f32 {l_loc}, 0f00000000;"));

    let o_loc = k.reg_array(PtxType::F32, 16);
    let d_idx = k.reg_array(PtxType::U32, 16);
    let p_d_in = k.reg_array(PtxType::Pred, 16);
    let p_c_in = k.reg_array(PtxType::Pred, 16);
    for c in 0..16usize {
        k.emit(format!("mov.f32 {}, 0f00000000;", o_loc[c]));
        k.emit(format!("add.u32 {}, {lane}, {};", d_idx[c], (c as u32) * 32));
        k.emit(format!("setp.lt.u32 {}, {}, {head_dim};", p_d_in[c], d_idx[c]));
        k.emit(format!("setp.lt.u32 {}, {}, {n_chunks};", p_c_in[c], c as u32));
    }

    let k_sel = k.reg(PtxType::U32);
    let sel_base_el = k.reg(PtxType::U64);
    let sel_base_b = k.reg(PtxType::U64);
    let sel_base = k.reg(PtxType::U64);
    k.emit(format!("min.u32 {k_sel}, {top_k_pages}, {num_pages};"));
    k.emit(format!("mul.wide.u32 {sel_base_el}, {h}, {top_k_pages};"));
    k.emit(format!("shl.b64 {sel_base_b}, {sel_base_el}, 2;"));
    k.emit(format!("add.u64 {sel_base}, {selected_pages}, {sel_base_b};"));

    let pt64 = k.reg(PtxType::U64);
    let hd64 = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {pt64}, {page_tokens};"));
    k.emit(format!("cvt.u64.u32 {hd64}, {head_dim};"));

    let s = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {s}, 0;"));
    let l_slp = k.label("qdec_slp");
    let l_send = k.label("qdec_send");
    let p_s = k.reg(PtxType::Pred);
    k.emit_label(&l_slp);
    k.emit(format!("setp.ge.u32 {p_s}, {s}, {k_sel};"));
    k.bra_if(p_s, &l_send);
    {
        let sp_sel = k.addr_add_u32_elem(sel_base, s, 4);
        let logical_page = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u32 {logical_page}, [{sp_sel}];"));

        let l_snext = k.label("qdec_snext");
        let p_pg_oob = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_pg_oob}, {logical_page}, {num_pages};"));
        k.bra_if(p_pg_oob, &l_snext);

        let start_tok = k.reg(PtxType::U32);
        let p_st_oob = k.reg(PtxType::Pred);
        k.emit(format!("mul.lo.u32 {start_tok}, {logical_page}, {page_tokens};"));
        k.emit(format!("setp.ge.u32 {p_st_oob}, {start_tok}, {seq_len};"));
        k.bra_if(p_st_oob, &l_snext);

        let rem_tok = k.reg(PtxType::U32);
        let valid = k.reg(PtxType::U32);
        let ptp = k.addr_add_u32_elem(page_table, logical_page, 4);
        let phys = k.reg(PtxType::U32);
        k.emit(format!("sub.u32 {rem_tok}, {seq_len}, {start_tok};"));
        k.emit(format!("min.u32 {valid}, {page_tokens}, {rem_tok};"));
        k.emit(format!("ld.global.nc.u32 {phys}, [{ptp}];"));

        let pk_row = k.reg(PtxType::U32);
        let pk_el = k.reg(PtxType::U64);
        let pk_b = k.reg(PtxType::U64);
        let pk_base = k.reg(PtxType::U64);
        let pv_base = k.reg(PtxType::U64);
        k.emit(format!("mad.lo.u32 {pk_row}, {phys}, {num_kv_heads}, {kvh};"));
        k.emit(format!("mul.wide.u32 {pk_el}, {pk_row}, {page_tokens};"));
        k.emit(format!("mul.lo.u64 {pk_el}, {pk_el}, {hd64};"));
        k.emit(format!("shl.b64 {pk_b}, {pk_el}, 1;"));
        k.emit(format!("add.u64 {pk_base}, {k_pool}, {pk_b};"));
        k.emit(format!("add.u64 {pv_base}, {v_pool}, {pk_b};"));

        let tok = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {tok}, {wid};"));
        let l_tlp = k.label("qdec_tlp");
        let l_tend = k.label("qdec_tend");
        let p_t = k.reg(PtxType::Pred);
        k.emit_label(&l_tlp);
        k.emit(format!("setp.ge.u32 {p_t}, {tok}, {valid};"));
        k.bra_if(p_t, &l_tend);
        {
            let tok_el = k.reg(PtxType::U64);
            let tok_b = k.reg(PtxType::U64);
            let kt_base = k.reg(PtxType::U64);
            let vt_base = k.reg(PtxType::U64);
            k.emit(format!("mul.wide.u32 {tok_el}, {tok}, {head_dim};"));
            k.emit(format!("shl.b64 {tok_b}, {tok_el}, 1;"));
            k.emit(format!("add.u64 {kt_base}, {pk_base}, {tok_b};"));
            k.emit(format!("add.u64 {vt_base}, {pv_base}, {tok_b};"));

            let dot = k.reg(PtxType::F32);
            k.emit(format!("mov.f32 {dot}, 0f00000000;"));
            let l_dot_end = k.label("qdec_dend");
            for c in 0..16usize {
                k.bra_if_not(p_c_in[c], &l_dot_end);
                let l_sk_d = k.label(&format!("qdec_skd_{c}"));
                k.bra_if_not(p_d_in[c], &l_sk_d);
                let kp = k.addr_add_u32_elem(kt_base, d_idx[c], 2);
                let kraw = k.reg(PtxType::U16);
                k.emit(format!("ld.global.nc.u16 {kraw}, [{kp}];"));
                let kv = k.bf16_to_f32(kraw);
                let qv = if c < 16 {
                    let p_sm = k.reg(PtxType::Pred);
                    let l_g = k.label(&format!("qdec_qg_{c}"));
                    let l_f = k.label(&format!("qdec_qf_{c}"));
                    let qreg = k.reg(PtxType::F32);
                    k.emit(format!("setp.lt.u32 {p_sm}, {}, 512;", d_idx[c]));
                    k.bra_if_not(p_sm, &l_g);
                    let sp = k.reg(PtxType::U32);
                    k.emit(format!("mad.lo.u32 {sp}, {}, 4, {smem};", d_idx[c]));
                    k.emit(format!("ld.shared.f32 {qreg}, [{sp}];"));
                    k.bra(&l_f);
                    k.emit_label(&l_g);
                    let qp = k.addr_add_u32_elem(q_base, d_idx[c], 2);
                    let qraw = k.reg(PtxType::U16);
                    k.emit(format!("ld.global.nc.u16 {qraw}, [{qp}];"));
                    let qf = k.bf16_to_f32(qraw);
                    k.emit(format!("mov.f32 {qreg}, {qf};"));
                    k.emit_label(&l_f);
                    qreg
                } else {
                    k.reg(PtxType::F32)
                };
                k.emit(format!("fma.rn.f32 {dot}, {qv}, {kv}, {dot};"));
                k.emit_label(&l_sk_d);
            }
            k.emit_label(&l_dot_end);

            let tot_dot = k.warp_reduce_sum_f32(dot);
            let score = k.reg(PtxType::F32);
            let abs_s = k.reg(PtxType::F32);
            let p_fin = k.reg(PtxType::Pred);
            let l_sk_sc = k.label("qdec_sksc");
            k.emit(format!("mul.f32 {score}, {tot_dot}, {scale};"));
            k.emit(format!("abs.f32 {abs_s}, {score};"));
            k.emit(format!("setp.lt.f32 {p_fin}, {abs_s}, 0f7f800000;"));
            k.bra_if_not(p_fin, &l_sk_sc);
            {
                let new_m = k.reg(PtxType::F32);
                let dm_old = k.reg(PtxType::F32);
                let dm_new = k.reg(PtxType::F32);
                let p_has = k.reg(PtxType::Pred);
                let alpha = k.reg(PtxType::F32);
                k.emit(format!("max.f32 {new_m}, {m_loc}, {score};"));
                k.emit(format!("setp.gt.f32 {p_has}, {l_loc}, 0f00000000;"));
                k.emit(format!("sub.f32 {dm_old}, {m_loc}, {new_m};"));
                k.emit(format!("sub.f32 {dm_new}, {score}, {new_m};"));
                let a_raw = k.exp_f32(dm_old);
                k.emit(format!("selp.f32 {alpha}, {a_raw}, 0f00000000, {p_has};"));
                let w_val = k.exp_f32(dm_new);
                k.emit(format!("mov.f32 {m_loc}, {new_m};"));
                k.emit(format!("fma.rn.f32 {l_loc}, {l_loc}, {alpha}, {w_val};"));

                let l_v_end = k.label("qdec_vend");
                for c in 0..16usize {
                    k.bra_if_not(p_c_in[c], &l_v_end);
                    let vp = k.addr_add_u32_elem(vt_base, d_idx[c], 2);
                    let vraw = k.reg(PtxType::U16);
                    k.emit(format!("mov.u16 {vraw}, 0;"));
                    k.emit(format!("@{} ld.global.nc.u16 {vraw}, [{vp}];", p_d_in[c]));
                    let vv = k.bf16_to_f32(vraw);
                    let scaled = k.reg(PtxType::F32);
                    k.emit(format!("mul.f32 {scaled}, {}, {alpha};", o_loc[c]));
                    k.emit(format!("fma.rn.f32 {}, {w_val}, {vv}, {scaled};", o_loc[c]));
                }
                k.emit_label(&l_v_end);
            }
            k.emit_label(&l_sk_sc);

            k.emit(format!("add.u32 {tok}, {tok}, 4;"));
            k.bra(&l_tlp);
        }
        k.emit_label(&l_tend);

        k.emit_label(&l_snext);
        k.emit(format!("add.u32 {s}, {s}, 1;"));
        k.bra(&l_slp);
    }
    k.emit_label(&l_send);

    // Merge 4 warps across sm_m, sm_l, sm_o.
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let mp = k.reg(PtxType::U32);
    let lp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {mp}, {wid}, 4, {sm_m};"));
    k.emit(format!("mad.lo.u32 {lp}, {wid}, 4, {sm_l};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{mp}], {m_loc};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{lp}], {l_loc};"));
    k.bar_sync();

    let mut wm = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    let mut wl = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    let mut p_wl = [PtxReg { id: 0, ty: PtxType::Pred }; 4];
    let mut wm_eff = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for st in 0..4u32 {
        let si = st as usize;
        wm[si] = k.reg(PtxType::F32);
        wl[si] = k.reg(PtxType::F32);
        p_wl[si] = k.reg(PtxType::Pred);
        wm_eff[si] = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {}, [{sm_m}+{}];", wm[si], st * 4));
        k.emit(format!("ld.shared.f32 {}, [{sm_l}+{}];", wl[si], st * 4));
        k.emit(format!("setp.gt.f32 {}, {}, 0f00000000;", p_wl[si], wl[si]));
        k.emit(format!("selp.f32 {}, {}, {neg_inf}, {};", wm_eff[si], wm[si], p_wl[si]));
    }
    let m01 = k.reg(PtxType::F32);
    let m23 = k.reg(PtxType::F32);
    let m_glob = k.reg(PtxType::F32);
    k.emit(format!("max.f32 {m01}, {}, {};", wm_eff[0], wm_eff[1]));
    k.emit(format!("max.f32 {m23}, {}, {};", wm_eff[2], wm_eff[3]));
    k.emit(format!("max.f32 {m_glob}, {m01}, {m23};"));

    let p_self_pos = k.reg(PtxType::Pred);
    let dm_self = k.reg(PtxType::F32);
    let scale_s = k.reg(PtxType::F32);
    k.emit(format!("setp.gt.f32 {p_self_pos}, {l_loc}, 0f00000000;"));
    k.emit(format!("sub.f32 {dm_self}, {m_loc}, {m_glob};"));
    let sc_s_raw = k.exp_f32(dm_self);
    k.emit(format!("selp.f32 {scale_s}, {sc_s_raw}, 0f00000000, {p_self_pos};"));
    let l_scaled = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {l_scaled}, {l_loc}, {scale_s};"));
    k.bar_sync();
    k.emit(format!("@{p_l0} st.shared.f32 [{lp}], {l_scaled};"));
    k.bar_sync();

    let l_glob = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {l_glob}, 0f00000000;"));
    for st in 0..4u32 {
        let lv = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {lv}, [{sm_l}+{}];", st * 4));
        k.emit(format!("add.f32 {l_glob}, {l_glob}, {lv};"));
    }
    let p_lg_pos = k.reg(PtxType::Pred);
    let p_lg_fin = k.reg(PtxType::Pred);
    let p_lg_ok = k.reg(PtxType::Pred);
    let inv_raw = k.reg(PtxType::F32);
    let inv_l = k.reg(PtxType::F32);
    k.emit(format!("setp.gt.f32 {p_lg_pos}, {l_glob}, 0f00000000;"));
    k.emit(format!("setp.lt.f32 {p_lg_fin}, {l_glob}, 0f7f800000;"));
    k.emit(format!("and.pred {p_lg_ok}, {p_lg_pos}, {p_lg_fin};"));
    k.emit(format!("div.rn.f32 {inv_raw}, 0f3f800000, {l_glob};"));
    k.emit(format!("selp.f32 {inv_l}, {inv_raw}, 0f00000000, {p_lg_ok};"));

    let p_w0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    let sm_o_el = k.reg(PtxType::U32);
    let sm_o_p = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {sm_o_el}, {wid}, 5;"));
    k.emit(format!("add.u32 {sm_o_el}, {sm_o_el}, {lane};"));
    k.emit(format!("mad.lo.u32 {sm_o_p}, {sm_o_el}, 4, {sm_o};"));
    let lane4 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {lane4}, {lane}, 4, {sm_o};"));

    let l_out_end = k.label("qdec_oend");
    for c in 0..16usize {
        k.bra_if_not(p_c_in[c], &l_out_end);
        let o_sc = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {o_sc}, {}, {scale_s};", o_loc[c]));
        k.emit(format!("st.shared.f32 [{sm_o_p}], {o_sc};"));
        k.bar_sync();

        let p_wr = k.reg(PtxType::Pred);
        let l_sk_w = k.label(&format!("qdec_skw_{c}"));
        k.emit(format!("and.pred {p_wr}, {p_w0}, {};", p_d_in[c]));
        k.bra_if_not(p_wr, &l_sk_w);
        {
            let tot_o = k.reg(PtxType::F32);
            k.emit(format!("mov.f32 {tot_o}, 0f00000000;"));
            for st in 0..4u32 {
                let ov = k.reg(PtxType::F32);
                k.emit(format!("ld.shared.f32 {ov}, [{lane4}+{}];", st * 128));
                k.emit(format!("add.f32 {tot_o}, {tot_o}, {ov};"));
            }
            let final_o = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {final_o}, {tot_o}, {inv_l};"));
            let bf = k.f32_to_bf16(final_o);
            let op = k.addr_add_u32_elem(out_base, d_idx[c], 2);
            k.emit(format!("st.global.b16 [{op}], {bf};"));
        }
        k.emit_label(&l_sk_w);
        k.bar_sync();
    }
    k.emit_label(&l_out_end);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

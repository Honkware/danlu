use super::builder::{PtxKernel, PtxModule, PtxReg, PtxTarget, PtxType};

pub fn build_gdn_module(target: PtxTarget) -> String {
    let mut m = PtxModule::new(target);

    m.add_kernel("gdn_conv4_silu", emit_gdn_conv4_silu);
    m.add_kernel("gdn_fused_frontend_bf16", emit_gdn_fused_frontend_bf16);
    m.add_kernel("gdn_gating", emit_gdn_gating);
    m.add_kernel("gdn_recurrent_chronostate16", |k| emit_gdn_recurrent(k, true, false));
    m.add_kernel("gdn_recurrent_fp32", |k| emit_gdn_recurrent(k, false, false));
    m.add_kernel("gdn_recurrent_chronostate16_fused", |k| emit_gdn_recurrent(k, true, true));
    m.add_kernel("gdn_recurrent_fp32_fused", |k| emit_gdn_recurrent(k, false, true));
    m.add_kernel("gdn_prefill_chunk32_chronostate16", |k| emit_gdn_prefill_chunk32(k, true));
    m.add_kernel("gdn_prefill_chunk32_fp32", |k| emit_gdn_prefill_chunk32(k, false));
    m.add_kernel("gdn_commit_all_layers", emit_gdn_commit_all_layers);
    m.add_kernel("gdn_out_norm_sigmoid", emit_gdn_out_norm_sigmoid);

    m.finish()
}

/// Depthwise causal conv (kernel 4, dilation 1) + SiLU over GDN QKV `[T, d_tot]`.
/// `conv_state` holds `[3, d_tot]` BF16 frames `[t-3, t-2, t-1]`.
/// Grid: `(ceil(d_tot / 256), 1, 1)`, Block: `256`.
fn emit_gdn_conv4_silu(k: &mut PtxKernel) {
    let qkv = k.param_u64("qkv");
    let conv_w = k.param_u64("conv_w");
    let conv_state = k.param_u64("conv_state");
    let out_qkv = k.param_u64("out_qkv");
    let trace_conv = k.param_u64("trace_conv");
    let t_count = k.param_u32("t_count");
    let d_tot = k.param_u32("d_tot");
    let write_in_place = k.param_u32("write_in_place");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let d = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {d}, {cid}, 256, {tid};"));
    let p_d = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {d_tot};"));
    let l_done = k.label("done");
    k.bra_if(p_d, &l_done);
    k.pdl_wait();

    let w_off = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w_off}, {d}, 2;"));
    let wp = k.addr_add_u32_elem(conv_w, w_off, 4);
    let w0 = k.reg(PtxType::F32);
    let w1 = k.reg(PtxType::F32);
    let w2 = k.reg(PtxType::F32);
    let w3 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.v4.f32 {{{w0}, {w1}, {w2}, {w3}}}, [{wp}];"));

    let mut h = [PtxReg { id: 0, ty: PtxType::F32 }; 3];
    for f in 0..3u32 {
        let idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {idx}, {f}, {d_tot}, {d};"));
        let hp = k.addr_add_u32_elem(conv_state, idx, 2);
        let hr = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {hr}, [{hp}];"));
        h[f as usize] = k.bf16_to_f32(hr);
    }

    let p_wip = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_wip}, {write_in_place}, 0;"));
    let p_trace = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_trace}, {trace_conv}, 0;"));

    let t = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t}, 0;"));
    let l_t = k.label("t");
    let l_t_end = k.label("t_end");
    let p_t = k.reg(PtxType::Pred);
    k.emit_label(&l_t);
    k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_count};"));
    k.bra_if(p_t, &l_t_end);

    let td = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {td}, {t}, {d_tot}, {d};"));
    let xp = k.addr_add_u32_elem(qkv, td, 2);
    let op = k.addr_add_u32_elem(out_qkv, td, 2);
    let xr = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {xr}, [{xp}];"));
    let xf = k.bf16_to_f32(xr);

    let tp = k.addr_add_u32_elem(trace_conv, td, 2);
    k.emit(format!("@{p_trace} st.global.u16 [{tp}], {xr};"));

    let conv = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {conv}, {w0}, {};", h[0]));
    k.emit(format!("fma.rn.f32 {conv}, {w1}, {}, {conv};", h[1]));
    k.emit(format!("fma.rn.f32 {conv}, {w2}, {}, {conv};", h[2]));
    k.emit(format!("fma.rn.f32 {conv}, {w3}, {xf}, {conv};"));
    let out_v = k.silu_f32(conv);
    let bf = k.f32_to_bf16(out_v);
    k.emit(format!("st.global.b16 [{op}], {bf};"));

    k.emit(format!("mov.f32 {}, {};", h[0], h[1]));
    k.emit(format!("mov.f32 {}, {};", h[1], h[2]));
    k.emit(format!("mov.f32 {}, {xf};", h[2]));
    k.emit(format!("add.u32 {t}, {t}, 1;"));
    k.bra(&l_t);
    k.emit_label(&l_t_end);

    k.bra_if_not(p_wip, &l_done);
    for f in 0..3u32 {
        let idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {idx}, {f}, {d_tot}, {d};"));
        let hp = k.addr_add_u32_elem(conv_state, idx, 2);
        let bf = k.f32_to_bf16(h[f as usize]);
        k.emit(format!("st.global.b16 [{hp}], {bf};"));
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Fused GDN front-end: causal depthwise conv4 + conv_state shift + SiLU + per-head Q/K L2 norm +
/// `out_g = -exp(a_log) * softplus(a + dt_bias)` + `out_beta = sigmoid(b)`.
/// Grid: `(2 * qk_heads + v_heads, 1, 1)`, Block: `256`.
fn emit_gdn_fused_frontend_bf16(k: &mut PtxKernel) {
    let qkv = k.param_u64("qkv");
    let conv_w = k.param_u64("conv_w");
    let conv_state = k.param_u64("conv_state");
    let a_in = k.param_u64("a_in");
    let b_in = k.param_u64("b_in");
    let dt_bias = k.param_u64("dt_bias");
    let a_log = k.param_u64("a_log");
    let out_g = k.param_u64("out_g");
    let out_beta = k.param_u64("out_beta");
    let t_count = k.param_u32("t_count");
    let qk_heads = k.param_u32("qk_heads");
    let v_heads = k.param_u32("v_heads");
    let head_dim = k.param_u32("head_dim");
    let write_in_place = k.param_u32("write_in_place");

    k.set_maxntid(256);
    let smem = k.static_smem_u32(1024);

    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let h = k.ctaid_x();

    let two_qk = k.reg(PtxType::U32);
    let tot_h = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {two_qk}, {qk_heads}, 1;"));
    k.emit(format!("add.u32 {tot_h}, {two_qk}, {v_heads};"));

    let p_oob_h = k.reg(PtxType::Pred);
    let p_oob_hd = k.reg(PtxType::Pred);
    let l_done = k.label("gfe_done");
    k.emit(format!("setp.ge.u32 {p_oob_h}, {h}, {tot_h};"));
    k.bra_if(p_oob_h, &l_done);
    k.emit(format!("setp.gt.u32 {p_oob_hd}, {head_dim}, 256;"));
    k.bra_if(p_oob_hd, &l_done);
    k.pdl_wait();

    let p_is_q = k.reg(PtxType::Pred);
    let p_is_qk = k.reg(PtxType::Pred);
    let p_act = k.reg(PtxType::Pred);
    let p_t0 = k.reg(PtxType::Pred);
    let p_wip = k.reg(PtxType::Pred);
    let p_l0 = k.reg(PtxType::Pred);
    let p_w0 = k.reg(PtxType::Pred);
    let p_l8 = k.reg(PtxType::Pred);
    let p_act8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_is_q}, {h}, {qk_heads};"));
    k.emit(format!("setp.lt.u32 {p_is_qk}, {h}, {two_qk};"));
    k.emit(format!("setp.lt.u32 {p_act}, {tid}, {head_dim};"));
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
    k.emit(format!("setp.ne.u32 {p_wip}, {write_in_place}, 0;"));
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.emit(format!("setp.lt.u32 {p_l8}, {lane}, 8;"));
    k.emit(format!("and.pred {p_act8}, {p_w0}, {p_l8};"));

    let vh = k.reg(PtxType::U32);
    let d_tot = k.reg(PtxType::U32);
    let d = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {vh}, {h}, {two_qk};"));
    k.emit(format!("mul.lo.u32 {d_tot}, {tot_h}, {head_dim};"));
    k.emit(format!("mad.lo.u32 {d}, {h}, {head_dim}, {tid};"));

    let w0 = k.reg(PtxType::F32);
    let w1 = k.reg(PtxType::F32);
    let w2 = k.reg(PtxType::F32);
    let w3 = k.reg(PtxType::F32);
    let mut c_st = [PtxReg { id: 0, ty: PtxType::F32 }; 3];
    for c in &mut c_st {
        *c = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {c}, 0f00000000;"));
    }
    for w in [w0, w1, w2, w3] {
        k.emit(format!("mov.f32 {w}, 0f00000000;"));
    }
    let l_skip_init = k.label("gfe_skip_init");
    k.bra_if_not(p_act, &l_skip_init);
    {
        let w_off = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {w_off}, {d}, 2;"));
        let wp = k.addr_add_u32_elem(conv_w, w_off, 4);
        k.emit(format!("ld.global.nc.v4.f32 {{{w0}, {w1}, {w2}, {w3}}}, [{wp}];"));
        for f in 0..3u32 {
            let idx = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {idx}, {f}, {d_tot}, {d};"));
            let hp = k.addr_add_u32_elem(conv_state, idx, 2);
            let hr = k.reg(PtxType::U16);
            k.emit(format!("ld.global.nc.u16 {hr}, [{hp}];"));
            let hf = k.bf16_to_f32(hr);
            k.emit(format!("mov.f32 {}, {hf};", c_st[f as usize]));
        }
    }
    k.emit_label(&l_skip_init);

    let hd_f = k.reg(PtxType::F32);
    let q_scale = k.reg(PtxType::F32);
    let q_mult = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {hd_f}, {head_dim};"));
    k.emit(format!("rsqrt.approx.ftz.f32 {q_scale}, {hd_f};"));
    k.emit(format!("selp.f32 {q_mult}, {q_scale}, 0f3f800000, {p_is_q};"));

    let dt_b = k.reg(PtxType::F32);
    let neg_ea = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {dt_b}, 0f00000000;"));
    k.emit(format!("mov.f32 {neg_ea}, 0f00000000;"));
    let l_skip_gate_init = k.label("gfe_skip_ginit");
    let p_gate_t0 = k.reg(PtxType::Pred);
    let not_qk = k.reg(PtxType::Pred);
    k.emit(format!("not.pred {not_qk}, {p_is_qk};"));
    k.emit(format!("and.pred {p_gate_t0}, {not_qk}, {p_t0};"));
    k.bra_if_not(p_gate_t0, &l_skip_gate_init);
    {
        let dtp = k.addr_add_u32_elem(dt_bias, vh, 4);
        let alp = k.addr_add_u32_elem(a_log, vh, 4);
        let al_f = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {dt_b}, [{dtp}];"));
        k.emit(format!("ld.global.nc.f32 {al_f}, [{alp}];"));
        k.emit(format!("min.f32 {al_f}, {al_f}, 0f42200000;"));
        k.emit(format!("max.f32 {al_f}, {al_f}, 0fc2200000;"));
        let ea = k.exp_f32(al_f);
        k.emit(format!("neg.f32 {neg_ea}, {ea};"));
    }
    k.emit_label(&l_skip_gate_init);

    let t = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t}, 0;"));
    let l_t = k.label("gfe_t");
    let l_t_end = k.label("gfe_t_end");
    let p_t = k.reg(PtxType::Pred);
    k.emit_label(&l_t);
    k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_count};"));
    k.bra_if(p_t, &l_t_end);

    let td = k.reg(PtxType::U32);
    let v = k.reg(PtxType::F32);
    k.emit(format!("mad.lo.u32 {td}, {t}, {d_tot}, {d};"));
    k.emit(format!("mov.f32 {v}, 0f00000000;"));

    let l_skip_conv = k.label("gfe_skip_conv");
    k.bra_if_not(p_act, &l_skip_conv);
    {
        let xp = k.addr_add_u32_elem(qkv, td, 2);
        let xr = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {xr}, [{xp}];"));
        let cur = k.bf16_to_f32(xr);
        let conv = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {conv}, {w0}, {};", c_st[0]));
        k.emit(format!("fma.rn.f32 {conv}, {w1}, {}, {conv};", c_st[1]));
        k.emit(format!("fma.rn.f32 {conv}, {w2}, {}, {conv};", c_st[2]));
        k.emit(format!("fma.rn.f32 {conv}, {w3}, {cur}, {conv};"));
        let out_v = k.silu_f32(conv);
        k.emit(format!("mov.f32 {v}, {out_v};"));
        k.emit(format!("mov.f32 {}, {};", c_st[0], c_st[1]));
        k.emit(format!("mov.f32 {}, {};", c_st[1], c_st[2]));
        k.emit(format!("mov.f32 {}, {cur};", c_st[2]));
    }
    k.emit_label(&l_skip_conv);

    let l_v_gate = k.label("gfe_v_gate");
    let l_after_qk_v = k.label("gfe_after_qkv");
    k.bra_if_not(p_is_qk, &l_v_gate);
    {
        let sq = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {sq}, {v}, {v};"));
        let w_sum = k.warp_reduce_sum_f32(sq);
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
        k.emit(format!("@{p_t0} st.shared.f32 [{smem}], {tot};"));
        k.bar_sync();
        let tot_b = k.reg(PtxType::F32);
        let inv = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {tot_b}, [{smem}];"));
        k.emit(format!("add.f32 {tot_b}, {tot_b}, 0f358637bd;"));
        k.emit(format!("rsqrt.approx.ftz.f32 {inv}, {tot_b};"));
        k.emit(format!("mul.f32 {inv}, {inv}, {q_mult};"));
        k.emit(format!("mul.f32 {v}, {v}, {inv};"));
        k.bra(&l_after_qk_v);
    }
    k.emit_label(&l_v_gate);
    k.bra_if_not(p_t0, &l_after_qk_v);
    {
        let tv = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {tv}, {t}, {v_heads}, {vh};"));
        let ap = k.addr_add_u32_elem(a_in, tv, 2);
        let bp = k.addr_add_u32_elem(b_in, tv, 2);
        let ar = k.reg(PtxType::U16);
        let br = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {ar}, [{ap}];"));
        k.emit(format!("ld.global.nc.u16 {br}, [{bp}];"));
        let af = k.bf16_to_f32(ar);
        let bf = k.bf16_to_f32(br);
        let sum_a = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {sum_a}, {af}, {dt_b};"));
        let sp = k.softplus_f32(sum_a);
        let g_val = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {g_val}, {neg_ea}, {sp};"));
        let beta_val = k.sigmoid_f32(bf);
        let ogp = k.addr_add_u32_elem(out_g, tv, 4);
        let obp = k.addr_add_u32_elem(out_beta, tv, 4);
        k.emit(format!("st.global.f32 [{ogp}], {g_val};"));
        k.emit(format!("st.global.f32 [{obp}], {beta_val};"));
    }
    k.emit_label(&l_after_qk_v);

    let l_skip_st = k.label("gfe_skip_st");
    k.bra_if_not(p_act, &l_skip_st);
    {
        let qkv_p = k.addr_add_u32_elem(qkv, td, 2);
        let bf_v = k.f32_to_bf16(v);
        k.emit(format!("st.global.b16 [{qkv_p}], {bf_v};"));
    }
    k.emit_label(&l_skip_st);

    k.emit(format!("add.u32 {t}, {t}, 1;"));
    k.bra(&l_t);
    k.emit_label(&l_t_end);

    k.bra_if_not(p_wip, &l_done);
    k.bra_if_not(p_act, &l_done);
    for f in 0..3u32 {
        let idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {idx}, {f}, {d_tot}, {d};"));
        let hp = k.addr_add_u32_elem(conv_state, idx, 2);
        let bf = k.f32_to_bf16(c_st[f as usize]);
        k.emit(format!("st.global.b16 [{hp}], {bf};"));
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Computes `g = -exp(A_log) * softplus(a + dt_bias)` and `beta = sigmoid(b)`.
/// Grid: `(ceil(t_count * v_heads / 256), 1, 1)`, Block: `256`.
fn emit_gdn_gating(k: &mut PtxKernel) {
    let a = k.param_u64("a");
    let b = k.param_u64("b");
    let dt_bias = k.param_u64("dt_bias");
    let a_log = k.param_u64("a_log");
    let out_g = k.param_u64("out_g");
    let out_beta = k.param_u64("out_beta");
    let t_count = k.param_u32("t_count");
    let v_heads = k.param_u32("v_heads");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {idx}, {cid}, 256, {tid};"));
    let n = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {n}, {t_count}, {v_heads};"));
    let p_done = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_done}, {idx}, {n};"));
    let l_done = k.label("done");
    k.bra_if(p_done, &l_done);
    k.pdl_wait();

    let h = k.reg(PtxType::U32);
    k.emit(format!("rem.u32 {h}, {idx}, {v_heads};"));
    let ap = k.addr_add_u32_elem(a, idx, 2);
    let bp = k.addr_add_u32_elem(b, idx, 2);
    let dtp = k.addr_add_u32_elem(dt_bias, h, 4);
    let alp = k.addr_add_u32_elem(a_log, h, 4);

    let ar = k.reg(PtxType::U16);
    let br = k.reg(PtxType::U16);
    let dtf = k.reg(PtxType::F32);
    let alf = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.u16 {ar}, [{ap}];"));
    k.emit(format!("ld.global.nc.u16 {br}, [{bp}];"));
    k.emit(format!("ld.global.nc.f32 {dtf}, [{dtp}];"));
    k.emit(format!("ld.global.nc.f32 {alf}, [{alp}];"));

    let af = k.bf16_to_f32(ar);
    let bf = k.bf16_to_f32(br);
    let sum_a = k.reg(PtxType::F32);
    k.emit(format!("add.f32 {sum_a}, {af}, {dtf};"));
    let sp = k.softplus_f32(sum_a);
    let ea = k.exp_f32(alf);
    let prod = k.reg(PtxType::F32);
    let g_val = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {prod}, {ea}, {sp};"));
    k.emit(format!("neg.f32 {g_val}, {prod};"));
    let beta_val = k.sigmoid_f32(bf);

    let ogp = k.addr_add_u32_elem(out_g, idx, 4);
    let obp = k.addr_add_u32_elem(out_beta, idx, 4);
    k.emit(format!("st.global.f32 [{ogp}], {g_val};"));
    k.emit(format!("st.global.f32 [{obp}], {beta_val};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// ChronoState-L2 DeltaNet recurrence with Scaled FP16 L2-resident state and ChronoFork SMEM snapshots:
/// - `state` `[v_heads, 128, 128]` in `[dk][dv=tid]` order (`f16` or `f32`).
///
/// ChronoState-L2 recurrence (`q[kh, 0..128], k[kh, 0..128], v[vh, 0..128]`), updating `state` in-place
/// (only when `write_in_place != 0`) or recording per-step traces for ChronoGraph-Verify exact rollback.
/// Split-GDN-16 tiles `dv in 0..128` across `ctaid.y in 0..16` (`8` columns/tile x `4` `dk` quarters = 32 lanes)
/// holding only `32` state registers per thread and reducing `kv_mem`/`y` in 2 butterfly shuffles!
/// Grid: `(v_heads, 16, 1)`, Block: `32`.
fn emit_gdn_recurrent(k: &mut PtxKernel, state_is_fp16: bool, fused_gating: bool) {
    let qkv = k.param_u64("qkv");
    let (g, beta, g_a, g_b, dt_bias, a_log) = if fused_gating {
        (
            None,
            None,
            Some(k.param_u64("g_a")),
            Some(k.param_u64("g_b")),
            Some(k.param_u64("dt_bias")),
            Some(k.param_u64("a_log")),
        )
    } else {
        (
            Some(k.param_u64("g")),
            Some(k.param_u64("beta")),
            None,
            None,
            None,
            None,
        )
    };
    let state = k.param_u64("state");
    let state_scale = k.param_u64("state_scale");
    let out_y = k.param_u64("out_y");
    let trace_decay = k.param_u64("trace_decay");
    let trace_k = k.param_u64("trace_k");
    let trace_delta = k.param_u64("trace_delta");
    let t_count = k.param_u32("t_count");
    let qk_heads = k.param_u32("qk_heads");
    let v_heads = k.param_u32("v_heads");
    let write_in_place = k.param_u32("write_in_place");
    let fork_pos = k.param_u32("fork_pos");
    let restore_at = k.param_u32("restore_at");

    k.set_maxntid(32);
    let smem = k.static_smem_u32(1024); // q_smem[0..512) + k_smem[512..1024)
    let snap_smem = k.dyn_smem_u32(); // Optional ChronoFork snapshot [32 * 32 * 2] = 2048 B
    let q_smem = smem;
    let k_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {k_smem}, {smem}, 512;"));

    let lane = k.tid_x();
    let vh = k.ctaid_x();
    let tile = k.ctaid_y();
    let col_in_tile = k.reg(PtxType::U32);
    let q_id = k.reg(PtxType::U32);
    let dv = k.reg(PtxType::U32);
    let dk_base = k.reg(PtxType::U32);
    k.emit(format!("and.b32 {col_in_tile}, {lane}, 7;"));
    k.emit(format!("shr.u32 {q_id}, {lane}, 3;"));
    k.emit(format!("mad.lo.u32 {dv}, {tile}, 8, {col_in_tile};"));
    k.emit(format!("shl.b32 {dk_base}, {q_id}, 5;"));

    let p_vh = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_vh}, {vh}, {v_heads};"));
    let l_done = k.label("done");
    k.bra_if(p_vh, &l_done);

    let v_per_k = k.reg(PtxType::U32);
    let kh = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {v_per_k}, {v_heads}, {qk_heads};"));
    k.emit(format!("div.u32 {kh}, {vh}, {v_per_k};"));

    let qk_dim = k.reg(PtxType::U32);
    let v_dim_tot = k.reg(PtxType::U32);
    let d_tot = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {qk_dim}, {qk_heads}, 128;"));
    k.emit(format!("mul.lo.u32 {v_dim_tot}, {v_heads}, 128;"));
    k.emit(format!("shl.b32 {d_tot}, {qk_dim}, 1;"));
    k.emit(format!("add.u32 {d_tot}, {d_tot}, {v_dim_tot};"));

    // Column segment st_col = state + ((vh * 16384) + dk_base * 128 + dv) * elem_sz (32B sector per quarter).
    let elem_sz = if state_is_fp16 { 2u32 } else { 4u32 };
    let head_off = k.reg(PtxType::U64);
    let dk_dv_u32 = k.reg(PtxType::U32);
    let dk_dv_u64 = k.reg(PtxType::U64);
    let st_col = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {head_off}, {vh}, 16384;"));
    k.emit(format!("mad.lo.u32 {dk_dv_u32}, {dk_base}, 128, {dv};"));
    k.emit(format!("cvt.u64.u32 {dk_dv_u64}, {dk_dv_u32};"));
    k.emit(format!("add.u64 {head_off}, {head_off}, {dk_dv_u64};"));
    if state_is_fp16 {
        k.emit(format!("shl.b64 {head_off}, {head_off}, 1;"));
    } else {
        k.emit(format!("shl.b64 {head_off}, {head_off}, 2;"));
    }
    k.emit(format!("add.u64 {st_col}, {state}, {head_off};"));

    let g_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {g_base}, {q_id}, 1;"));
    let sc_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sc_idx}, {vh}, 1024, {dv};"));
    k.emit(format!("mad.lo.u32 {sc_idx}, {g_base}, 128, {sc_idx};"));
    let sc_base = k.addr_add_u32_elem(state_scale, sc_idx, 4);
    let col_scale = k.reg(PtxType::F32);
    let p_has_scale = k.reg(PtxType::Pred);
    if state_is_fp16 {
        k.emit(format!("setp.ne.u64 {p_has_scale}, {state_scale}, 0;"));
    }

    let mut s_reg = [PtxReg { id: 0, ty: PtxType::F32 }; 32];
    let tmp_h16 = k.reg(PtxType::B16);
    let tmp_s32 = k.reg(PtxType::S32);
    let tmp_f0 = k.reg(PtxType::F32);
    let tk0 = k.reg(PtxType::F32);
    let tk1 = k.reg(PtxType::F32);
    let tk2 = k.reg(PtxType::F32);
    let tk3 = k.reg(PtxType::F32);
    let tq0 = k.reg(PtxType::F32);
    let tq1 = k.reg(PtxType::F32);
    let tq2 = k.reg(PtxType::F32);
    let tq3 = k.reg(PtxType::F32);
    let row_stride = 128 * elem_sz;
    k.pdl_wait();
    if state_is_fp16 {
        for lg in 0..2u32 {
            let sc_off = lg * 512;
            k.emit(format!("mov.f32 {col_scale}, 0f3f800000;"));
            k.emit(format!("@{p_has_scale} ld.global.f32 {col_scale}, [{sc_base}+{sc_off}];"));
            for j in 0..16u32 {
                let dk_local = lg * 16 + j;
                s_reg[dk_local as usize] = k.reg(PtxType::F32);
                let byte_off = dk_local * row_stride;
                k.emit(format!("ld.global.s16 {tmp_s32}, [{st_col}+{byte_off}];"));
                k.emit(format!("cvt.rn.f32.s32 {tmp_f0}, {tmp_s32};"));
                k.emit(format!("mul.f32 {}, {tmp_f0}, {col_scale};", s_reg[dk_local as usize]));
            }
        }
    } else {
        for dk_local in 0..32u32 {
            s_reg[dk_local as usize] = k.reg(PtxType::F32);
            let byte_off = dk_local * row_stride;
            k.emit(format!("ld.global.f32 {}, [{st_col}+{byte_off}];", s_reg[dk_local as usize]));
        }
    }

    let snap_col = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {snap_col}, {lane}, 2, {snap_smem};"));

    let s_k_ptr = k.reg(PtxType::U32);
    let s_q_ptr = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {s_k_ptr}, {dk_base}, 4, {k_smem};"));
    k.emit(format!("mad.lo.u32 {s_q_ptr}, {dk_base}, 4, {q_smem};"));

    let p_lane0 = k.reg(PtxType::Pred);
    let p_q0 = k.reg(PtxType::Pred);
    let p_tile0 = k.reg(PtxType::Pred);
    let p_trace = k.reg(PtxType::Pred);
    let p_wip = k.reg(PtxType::Pred);
    let p_wr_trk = k.reg(PtxType::Pred);
    let p_wr_trd = k.reg(PtxType::Pred);
    let p_wr_trdel = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_lane0}, {lane}, 0;"));
    k.emit(format!("setp.eq.u32 {p_q0}, {q_id}, 0;"));
    k.emit(format!("setp.eq.u32 {p_tile0}, {tile}, 0;"));
    k.emit(format!("setp.ne.u64 {p_trace}, {trace_decay}, 0;"));
    k.emit(format!("setp.ne.u32 {p_wip}, {write_in_place}, 0;"));
    k.emit(format!("and.pred {p_wr_trk}, {p_trace}, {p_tile0};"));
    k.emit(format!("and.pred {p_wr_trd}, {p_wr_trk}, {p_lane0};"));
    k.emit(format!("and.pred {p_wr_trdel}, {p_trace}, {p_q0};"));

    let tmp_abs = k.reg(PtxType::F32);
    let snap_scale = k.reg(PtxType::F32);
    let snap_inv = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {snap_scale}, 0f3f800000;"));

    let (fused_dtf, fused_ea) = if fused_gating {
        let dtp = k.addr_add_u32_elem(dt_bias.unwrap(), vh, 4);
        let alp = k.addr_add_u32_elem(a_log.unwrap(), vh, 4);
        let dtf = k.reg(PtxType::F32);
        let alf = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {dtf}, [{dtp}];"));
        k.emit(format!("ld.global.nc.f32 {alf}, [{alp}];"));
        let ea = k.exp_f32(alf);
        (Some(dtf), Some(ea))
    } else {
        (None, None)
    };

    let d_qk = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d_qk}, {lane}, 2;")); // 4 consecutive q/k dims per lane

    let t = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t}, 0;"));
    let l_t = k.label("t");
    let l_t_end = k.label("t_end");
    let p_t = k.reg(PtxType::Pred);
    k.emit_label(&l_t);
    k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_count};"));
    k.bra_if(p_t, &l_t_end);

    // Optional ChronoFork SMEM snapshot at t == fork_pos (32 threads * 2B = 64B row stride, 32 rows/lane = 2048 B).
    let p_snap = k.reg(PtxType::Pred);
    let l_after_snap = k.label("asnap");
    k.emit(format!("setp.eq.u32 {p_snap}, {t}, {fork_pos};"));
    k.bra_if_not(p_snap, &l_after_snap);
    k.emit(format!("mov.f32 {snap_scale}, 0f00000000;"));
    for dk_local in 0..32u32 {
        k.emit(format!("abs.f32 {tmp_abs}, {};", s_reg[dk_local as usize]));
        k.emit(format!("max.f32 {snap_scale}, {snap_scale}, {tmp_abs};"));
    }
    k.emit(format!("div.rn.f32 {snap_scale}, {snap_scale}, 0f47000000;"));
    k.emit(format!("max.f32 {snap_scale}, {snap_scale}, 0f358637bd;"));
    k.emit(format!("div.rn.f32 {snap_inv}, 0f3f800000, {snap_scale};"));
    for dk_local in 0..32u32 {
        let s_off = dk_local * 64;
        k.emit(format!("mul.f32 {tmp_f0}, {}, {snap_inv};", s_reg[dk_local as usize]));
        k.emit(format!("cvt.rn.f16.f32 {tmp_h16}, {tmp_f0};"));
        k.emit(format!("st.shared.b16 [{snap_col}+{s_off}], {tmp_h16};"));
    }
    k.emit_label(&l_after_snap);

    let p_rest = k.reg(PtxType::Pred);
    let l_after_rest = k.label("arest");
    k.emit(format!("setp.eq.u32 {p_rest}, {t}, {restore_at};"));
    k.bra_if_not(p_rest, &l_after_rest);
    for dk_local in 0..32u32 {
        let s_off = dk_local * 64;
        k.emit(format!("ld.shared.b16 {tmp_h16}, [{snap_col}+{s_off}];"));
        k.emit(format!("cvt.f32.f16 {tmp_f0}, {tmp_h16};"));
        k.emit(format!("mul.f32 {}, {tmp_f0}, {snap_scale};", s_reg[dk_local as usize]));
    }
    k.emit_label(&l_after_rest);

    let row_base = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {row_base}, {t}, {d_tot};"));
    let q_off = k.reg(PtxType::U32);
    let k_off = k.reg(PtxType::U32);
    let v_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {q_off}, {kh}, 128, {d_qk};"));
    k.emit(format!("add.u32 {q_off}, {row_base}, {q_off};"));
    k.emit(format!("add.u32 {k_off}, {q_off}, {qk_dim};"));
    k.emit(format!("mad.lo.u32 {v_off}, {vh}, 128, {dv};"));
    k.emit(format!("add.u32 {v_off}, {v_off}, {qk_dim};"));
    k.emit(format!("add.u32 {v_off}, {v_off}, {qk_dim};"));
    k.emit(format!("add.u32 {v_off}, {v_off}, {row_base};"));

    let qp = k.addr_add_u32_elem(qkv, q_off, 2);
    let kp = k.addr_add_u32_elem(qkv, k_off, 2);
    let vp = k.addr_add_u32_elem(qkv, v_off, 2);
    let qr0 = k.reg(PtxType::B32);
    let qr1 = k.reg(PtxType::B32);
    let kr0 = k.reg(PtxType::B32);
    let kr1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{qr0}, {qr1}}}, [{qp}];"));
    k.emit(format!("ld.global.nc.v2.b32 {{{kr0}, {kr1}}}, [{kp}];"));
    let v_r = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {v_r}, [{vp}];"));
    let (qf0, qf1) = k.bf16x2_to_f32_pair(qr0);
    let (qf2, qf3) = k.bf16x2_to_f32_pair(qr1);
    let (kf0, kf1) = k.bf16x2_to_f32_pair(kr0);
    let (kf2, kf3) = k.bf16x2_to_f32_pair(kr1);
    let v_f = k.bf16_to_f32(v_r);

    let q2 = k.reg(PtxType::F32);
    let k2 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {q2}, {qf0}, {qf0};"));
    k.emit(format!("fma.rn.f32 {q2}, {qf1}, {qf1}, {q2};"));
    k.emit(format!("fma.rn.f32 {q2}, {qf2}, {qf2}, {q2};"));
    k.emit(format!("fma.rn.f32 {q2}, {qf3}, {qf3}, {q2};"));
    k.emit(format!("mul.f32 {k2}, {kf0}, {kf0};"));
    k.emit(format!("fma.rn.f32 {k2}, {kf1}, {kf1}, {k2};"));
    k.emit(format!("fma.rn.f32 {k2}, {kf2}, {kf2}, {k2};"));
    k.emit(format!("fma.rn.f32 {k2}, {kf3}, {kf3}, {k2};"));

    let sq_q = k.warp_reduce_sum_f32(q2);
    let sq_k = k.warp_reduce_sum_f32(k2);
    let inv_q = k.reg(PtxType::F32);
    let inv_k = k.reg(PtxType::F32);
    k.emit(format!("add.f32 {sq_q}, {sq_q}, 0f358637bd;"));
    k.emit(format!("add.f32 {sq_k}, {sq_k}, 0f358637bd;"));
    k.emit(format!("rsqrt.approx.ftz.f32 {inv_q}, {sq_q};"));
    k.emit(format!("rsqrt.approx.ftz.f32 {inv_k}, {sq_k};"));
    k.emit(format!("mul.f32 {inv_q}, {inv_q}, 0f3db504f3;")); // * 1/sqrt(128)

    let qn0 = k.reg(PtxType::F32);
    let qn1 = k.reg(PtxType::F32);
    let qn2 = k.reg(PtxType::F32);
    let qn3 = k.reg(PtxType::F32);
    let kn0 = k.reg(PtxType::F32);
    let kn1 = k.reg(PtxType::F32);
    let kn2 = k.reg(PtxType::F32);
    let kn3 = k.reg(PtxType::F32);
    for (dst, src, sc) in [
        (qn0, qf0, inv_q),
        (qn1, qf1, inv_q),
        (qn2, qf2, inv_q),
        (qn3, qf3, inv_q),
        (kn0, kf0, inv_k),
        (kn1, kf1, inv_k),
        (kn2, kf2, inv_k),
        (kn3, kf3, inv_k),
    ] {
        k.emit(format!("mul.f32 {dst}, {src}, {sc};"));
    }

    let q_sp = k.reg(PtxType::U32);
    let k_sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {q_sp}, {d_qk}, 4, {q_smem};"));
    k.emit(format!("mad.lo.u32 {k_sp}, {d_qk}, 4, {k_smem};"));
    k.emit(format!("st.shared.v4.f32 [{q_sp}], {{{qn0}, {qn1}, {qn2}, {qn3}}};"));
    k.emit(format!("st.shared.v4.f32 [{k_sp}], {{{kn0}, {kn1}, {kn2}, {kn3}}};"));
    k.emit("bar.warp.sync 0xffffffff;");

    let gb_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {gb_idx}, {t}, {v_heads}, {vh};"));
    let g_v = k.reg(PtxType::F32);
    let beta_v = k.reg(PtxType::F32);
    if fused_gating {
        let ap = k.addr_add_u32_elem(g_a.unwrap(), gb_idx, 2);
        let bp = k.addr_add_u32_elem(g_b.unwrap(), gb_idx, 2);
        let ar = k.reg(PtxType::U16);
        let br = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {ar}, [{ap}];"));
        k.emit(format!("ld.global.nc.u16 {br}, [{bp}];"));
        let af = k.bf16_to_f32(ar);
        let bf = k.bf16_to_f32(br);
        let sum_a = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {sum_a}, {af}, {};", fused_dtf.unwrap()));
        let sp = k.softplus_f32(sum_a);
        let prod = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {prod}, {}, {sp};", fused_ea.unwrap()));
        k.emit(format!("neg.f32 {g_v}, {prod};"));
        let sig = k.sigmoid_f32(bf);
        k.emit(format!("mov.f32 {beta_v}, {sig};"));
    } else {
        let gp = k.addr_add_u32_elem(g.unwrap(), gb_idx, 4);
        let bp = k.addr_add_u32_elem(beta.unwrap(), gb_idx, 4);
        k.emit(format!("ld.global.nc.f32 {g_v}, [{gp}];"));
        k.emit(format!("ld.global.nc.f32 {beta_v}, [{bp}];"));
    }
    let decay = k.exp_f32(g_v);

    let kv_part = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {kv_part}, 0f00000000;"));
    for g_idx in 0..8u32 {
        let s_off = g_idx * 16;
        k.emit(format!("ld.shared.v4.f32 {{{tk0}, {tk1}, {tk2}, {tk3}}}, [{s_k_ptr}+{s_off}];"));
        for (j, tkr) in [tk0, tk1, tk2, tk3].into_iter().enumerate() {
            let sr = s_reg[(g_idx as usize) * 4 + j];
            k.emit(format!("mul.f32 {sr}, {sr}, {decay};"));
            k.emit(format!("fma.rn.f32 {kv_part}, {sr}, {tkr}, {kv_part};"));
        }
    }
    let sh_a = k.reg(PtxType::B32);
    let sh_b = k.reg(PtxType::B32);
    let sh_f = k.reg(PtxType::F32);
    for off in [16u32, 8u32] {
        k.emit(format!("mov.b32 {sh_a}, {kv_part};"));
        k.emit(format!("shfl.sync.bfly.b32 {sh_b}, {sh_a}, {off}, 31, -1;"));
        k.emit(format!("mov.b32 {sh_f}, {sh_b};"));
        k.emit(format!("add.f32 {kv_part}, {kv_part}, {sh_f};"));
    }

    let diff = k.reg(PtxType::F32);
    let delta = k.reg(PtxType::F32);
    k.emit(format!("sub.f32 {diff}, {v_f}, {kv_part};"));
    k.emit(format!("mul.f32 {delta}, {diff}, {beta_v};"));

    let t_head_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {t_head_idx}, {t}, {v_heads}, {vh};"));
    let tr_d_p = k.addr_add_u32_elem(trace_decay, t_head_idx, 4);
    k.emit(format!("@{p_wr_trd} st.global.f32 [{tr_d_p}], {decay};"));

    let tr_k_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {tr_k_off}, {t_head_idx}, 128, {d_qk};"));
    let tr_k_p = k.addr_add_u32_elem(trace_k, tr_k_off, 4);
    k.emit(format!("@{p_wr_trk} st.global.v4.f32 [{tr_k_p}], {{{kn0}, {kn1}, {kn2}, {kn3}}};"));

    let tr_del_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {tr_del_off}, {t_head_idx}, 128, {dv};"));
    let tr_del_p = k.addr_add_u32_elem(trace_delta, tr_del_off, 4);
    k.emit(format!("@{p_wr_trdel} st.global.f32 [{tr_del_p}], {delta};"));

    let y_part = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {y_part}, 0f00000000;"));
    for g_idx in 0..8u32 {
        let s_off = g_idx * 16;
        k.emit(format!("ld.shared.v4.f32 {{{tk0}, {tk1}, {tk2}, {tk3}}}, [{s_k_ptr}+{s_off}];"));
        k.emit(format!("ld.shared.v4.f32 {{{tq0}, {tq1}, {tq2}, {tq3}}}, [{s_q_ptr}+{s_off}];"));
        for (j, (tkr, tqr)) in [(tk0, tq0), (tk1, tq1), (tk2, tq2), (tk3, tq3)].into_iter().enumerate() {
            let sr = s_reg[(g_idx as usize) * 4 + j];
            k.emit(format!("fma.rn.f32 {sr}, {tkr}, {delta}, {sr};"));
            k.emit(format!("fma.rn.f32 {y_part}, {sr}, {tqr}, {y_part};"));
        }
    }
    for off in [16u32, 8u32] {
        k.emit(format!("mov.b32 {sh_a}, {y_part};"));
        k.emit(format!("shfl.sync.bfly.b32 {sh_b}, {sh_a}, {off}, 31, -1;"));
        k.emit(format!("mov.b32 {sh_f}, {sh_b};"));
        k.emit(format!("add.f32 {y_part}, {y_part}, {sh_f};"));
    }

    let yo_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {yo_idx}, {t_head_idx}, 128, {dv};"));
    let yop = k.addr_add_u32_elem(out_y, yo_idx, 2);
    let y_bf = k.f32_to_bf16(y_part);
    k.emit(format!("@{p_q0} st.global.b16 [{yop}], {y_bf};"));

    k.emit(format!("add.u32 {t}, {t}, 1;"));
    k.bra(&l_t);
    k.emit_label(&l_t_end);

    k.bra_if_not(p_wip, &l_done);
    if state_is_fp16 {
        let new_scale = k.reg(PtxType::F32);
        let inv_scale = k.reg(PtxType::F32);
        for lg in 0..2u32 {
            let sc_off = lg * 512;
            k.emit(format!("mov.f32 {new_scale}, 0f00000000;"));
            for j in 0..16u32 {
                let dk_local = lg * 16 + j;
                k.emit(format!("abs.f32 {tmp_abs}, {};", s_reg[dk_local as usize]));
                k.emit(format!("max.f32 {new_scale}, {new_scale}, {tmp_abs};"));
            }
            k.emit(format!("div.rn.f32 {new_scale}, {new_scale}, 0f46fffe00;"));
            k.emit(format!("max.f32 {new_scale}, {new_scale}, 0f2b8cbccc;"));
            k.emit(format!("@{p_has_scale} st.global.f32 [{sc_base}+{sc_off}], {new_scale};"));
            k.emit(format!("div.rn.f32 {inv_scale}, 0f3f800000, {new_scale};"));
            k.emit(format!("selp.f32 {inv_scale}, {inv_scale}, 0f3f800000, {p_has_scale};"));
            for j in 0..16u32 {
                let dk_local = lg * 16 + j;
                let byte_off = dk_local * row_stride;
                k.emit(format!("mul.f32 {tmp_f0}, {}, {inv_scale};", s_reg[dk_local as usize]));
                k.emit(format!("cvt.rni.s32.f32 {tmp_s32}, {tmp_f0};"));
                k.emit(format!("min.s32 {tmp_s32}, {tmp_s32}, 32767;"));
                k.emit(format!("max.s32 {tmp_s32}, {tmp_s32}, -32767;"));
                k.emit(format!("st.global.s16 [{st_col}+{byte_off}], {tmp_s32};"));
            }
        }
    } else {
        for dk_local in 0..32u32 {
            let byte_off = dk_local * row_stride;
            k.emit(format!("st.global.f32 [{st_col}+{byte_off}], {};", s_reg[dk_local as usize]));
        }
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Commits `accept_len` (read from GPU `scb_accept_ptr`!) steps across ALL `num_layers` GDN layers
/// in a single kernel launch (`num_layers * v_heads` blocks) updating ChronoState-L2 in-place
/// (supporting scaled FP16 & FP32) and advancing each layer's GDN conv ring state.
/// `layer_table` contains `num_layers` entries of 7 u64 pointers:
/// `[state_ptr, state_scale_ptr, trace_decay_ptr, trace_k_ptr, trace_delta_ptr, conv_state_ptr, trace_conv_ptr]`.
fn emit_gdn_commit_all_layers(k: &mut PtxKernel) {
    let layer_table = k.param_u64("layer_table");
    let scb_accept_ptr = k.param_u64("scb_accept_ptr");
    let num_layers = k.param_u32("num_layers");
    let v_heads = k.param_u32("v_heads");
    let d_tot = k.param_u32("d_tot");
    let state_is_fp16 = k.param_u32("state_is_fp16");

    k.set_maxntid(128);
    let smem = k.static_smem_u32(512); // k_norm f32[128]
    let tid = k.tid_x();
    let cid = k.ctaid_x();

    let total_blocks = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {total_blocks}, {num_layers}, {v_heads};"));
    let p_done = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_done}, {cid}, {total_blocks};"));
    let l_done = k.label("done");
    k.bra_if(p_done, &l_done);
    k.pdl_wait();

    let accept_len = k.reg(PtxType::U32);
    k.emit(format!("ld.global.u32 {accept_len}, [{scb_accept_ptr}];"));
    let p_z = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_z}, {accept_len}, 0;"));
    k.bra_if(p_z, &l_done);

    let layer = k.reg(PtxType::U32);
    let vh = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {layer}, {cid}, {v_heads};"));
    k.emit(format!("rem.u32 {vh}, {cid}, {v_heads};"));

    let tbl_idx = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {tbl_idx}, {layer}, 7;"));
    let load_tbl = |k: &mut PtxKernel, slot: u32| -> PtxReg {
        let idx = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {idx}, {tbl_idx}, {slot};"));
        let ptr = k.addr_add_u32_elem(layer_table, idx, 8);
        let r = k.reg(PtxType::U64);
        k.emit(format!("ld.global.nc.u64 {r}, [{ptr}];"));
        r
    };
    let state = load_tbl(k, 0);
    let state_scale = load_tbl(k, 1);
    let tr_decay = load_tbl(k, 2);
    let tr_k = load_tbl(k, 3);
    let tr_delta = load_tbl(k, 4);
    let conv_state = load_tbl(k, 5);
    let trace_conv = load_tbl(k, 6);

    // 1) Head `vh == 0` commits `conv_state` for this layer.
    let p_vh0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_vh0}, {vh}, 0;"));
    let l_after_conv = k.label("ac");
    k.bra_if_not(p_vh0, &l_after_conv);

    let d = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_c = k.label("conv");
    let l_c_end = k.label("conv_end");
    let p_c = k.reg(PtxType::Pred);
    k.emit_label(&l_c);
    k.emit(format!("setp.ge.u32 {p_c}, {d}, {d_tot};"));
    k.bra_if(p_c, &l_c_end);

    let mut ch = [PtxReg { id: 0, ty: PtxType::U16 }; 3];
    for f in 0..3u32 {
        let idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {idx}, {f}, {d_tot}, {d};"));
        let cp = k.addr_add_u32_elem(conv_state, idx, 2);
        ch[f as usize] = k.reg(PtxType::U16);
        k.emit(format!("ld.global.u16 {}, [{cp}];", ch[f as usize]));
    }
    let tc = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {tc}, 0;"));
    let l_tc = k.label("tc");
    let l_tc_end = k.label("tc_end");
    let p_tc = k.reg(PtxType::Pred);
    k.emit_label(&l_tc);
    k.emit(format!("setp.ge.u32 {p_tc}, {tc}, {accept_len};"));
    k.bra_if(p_tc, &l_tc_end);
    let td = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {td}, {tc}, {d_tot}, {d};"));
    let tp = k.addr_add_u32_elem(trace_conv, td, 2);
    let nxt = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {nxt}, [{tp}];"));
    k.emit(format!("mov.u16 {}, {};", ch[0], ch[1]));
    k.emit(format!("mov.u16 {}, {};", ch[1], ch[2]));
    k.emit(format!("mov.u16 {}, {nxt};", ch[2]));
    k.emit(format!("add.u32 {tc}, {tc}, 1;"));
    k.bra(&l_tc);
    k.emit_label(&l_tc_end);

    for f in 0..3u32 {
        let idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {idx}, {f}, {d_tot}, {d};"));
        let cp = k.addr_add_u32_elem(conv_state, idx, 2);
        k.emit(format!("st.global.u16 [{cp}], {};", ch[f as usize]));
    }

    k.emit(format!("add.u32 {d}, {d}, 128;"));
    k.bra(&l_c);
    k.emit_label(&l_c_end);
    k.emit_label(&l_after_conv);

    // 2) Load state column st_col16 / st_col32 once using constant offsets.
    let p_fp16 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_fp16}, {state_is_fp16}, 0;"));
    let p_has_scale = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_has_scale}, {state_scale}, 0;"));
    let p_use_scale = k.reg(PtxType::Pred);
    k.emit(format!("and.pred {p_use_scale}, {p_fp16}, {p_has_scale};"));

    let elem_off = k.reg(PtxType::U64);
    let tid64 = k.reg(PtxType::U64);
    let st_col16 = k.reg(PtxType::U64);
    let st_col32 = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {elem_off}, {vh}, 16384;"));
    k.emit(format!("cvt.u64.u32 {tid64}, {tid};"));
    k.emit(format!("add.u64 {elem_off}, {elem_off}, {tid64};"));
    let off_b16 = k.reg(PtxType::U64);
    let off_b32 = k.reg(PtxType::U64);
    k.emit(format!("shl.b64 {off_b16}, {elem_off}, 1;"));
    k.emit(format!("shl.b64 {off_b32}, {elem_off}, 2;"));
    k.emit(format!("add.u64 {st_col16}, {state}, {off_b16};"));
    k.emit(format!("add.u64 {st_col32}, {state}, {off_b32};"));

    let sc_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sc_idx}, {vh}, 1024, {tid};"));
    let sc_base = k.addr_add_u32_elem(state_scale, sc_idx, 4);
    let col_scale = k.reg(PtxType::F32);

    let mut s_reg = [PtxReg { id: 0, ty: PtxType::F32 }; 128];
    let tmp_s32 = k.reg(PtxType::S32);
    let tmp_f16 = k.reg(PtxType::F32);
    let tmp_f32 = k.reg(PtxType::F32);
    let tmp_k = k.reg(PtxType::F32);
    let tmp_abs = k.reg(PtxType::F32);
    for g in 0..8u32 {
        let sc_off = g * 512;
        k.emit(format!("mov.f32 {col_scale}, 0f3f800000;"));
        k.emit(format!("@{p_use_scale} ld.global.f32 {col_scale}, [{sc_base}+{sc_off}];"));
        for j in 0..16u32 {
            let dk = g * 16 + j;
            let b16 = dk * 256;
            let b32 = dk * 512;
            s_reg[dk as usize] = k.reg(PtxType::F32);
            k.emit(format!("@{p_fp16} ld.global.s16 {tmp_s32}, [{st_col16}+{b16}];"));
            k.emit(format!("@{p_fp16} cvt.rn.f32.s32 {tmp_f16}, {tmp_s32};"));
            k.emit(format!("@{p_fp16} mul.f32 {tmp_f16}, {tmp_f16}, {col_scale};"));
            k.emit(format!("@!{p_fp16} ld.global.f32 {tmp_f32}, [{st_col32}+{b32}];"));
            k.emit(format!("selp.f32 {}, {tmp_f16}, {tmp_f32}, {p_fp16};", s_reg[dk as usize]));
        }
    }

    let t = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t}, 0;"));
    let l_tr = k.label("tr");
    let l_tr_end = k.label("tr_end");
    let p_tr = k.reg(PtxType::Pred);
    k.emit_label(&l_tr);
    k.emit(format!("setp.ge.u32 {p_tr}, {t}, {accept_len};"));
    k.bra_if(p_tr, &l_tr_end);

    let th = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {th}, {t}, {v_heads}, {vh};"));
    let tdp = k.addr_add_u32_elem(tr_decay, th, 4);
    let decay = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {decay}, [{tdp}];"));

    let thd = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {thd}, {th}, 128, {tid};"));
    let tkp = k.addr_add_u32_elem(tr_k, thd, 4);
    let tdp2 = k.addr_add_u32_elem(tr_delta, thd, 4);
    let kf32 = k.reg(PtxType::F32);
    let delta = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {kf32}, [{tkp}];"));
    k.emit(format!("ld.global.nc.f32 {delta}, [{tdp2}];"));

    let k_s = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {k_s}, {tid}, 4, {smem};"));
    k.emit(format!("st.shared.f32 [{k_s}], {kf32};"));
    k.bar_sync();

    for dk in 0..128u32 {
        let s_off = dk * 4;
        k.emit(format!("ld.shared.f32 {tmp_k}, [{smem}+{s_off}];"));
        k.emit(format!("mul.f32 {}, {}, {decay};", s_reg[dk as usize], s_reg[dk as usize]));
        k.emit(format!("fma.rn.f32 {}, {tmp_k}, {delta}, {};", s_reg[dk as usize], s_reg[dk as usize]));
    }
    k.bar_sync();
    k.emit(format!("add.u32 {t}, {t}, 1;"));
    k.bra(&l_tr);
    k.emit_label(&l_tr_end);

    let new_scale = k.reg(PtxType::F32);
    let inv_scale = k.reg(PtxType::F32);
    for g in 0..8u32 {
        let sc_off = g * 512;
        k.emit(format!("mov.f32 {new_scale}, 0f00000000;"));
        for j in 0..16u32 {
            let dk = g * 16 + j;
            k.emit(format!("@{p_use_scale} abs.f32 {tmp_abs}, {};", s_reg[dk as usize]));
            k.emit(format!("@{p_use_scale} max.f32 {new_scale}, {new_scale}, {tmp_abs};"));
        }
        k.emit(format!("div.rn.f32 {new_scale}, {new_scale}, 0f46fffe00;"));
        k.emit(format!("max.f32 {new_scale}, {new_scale}, 0f2b8cbccc;"));
        k.emit(format!("@{p_use_scale} st.global.f32 [{sc_base}+{sc_off}], {new_scale};"));
        k.emit(format!("div.rn.f32 {inv_scale}, 0f3f800000, {new_scale};"));
        k.emit(format!("selp.f32 {inv_scale}, {inv_scale}, 0f3f800000, {p_use_scale};"));
        for j in 0..16u32 {
            let dk = g * 16 + j;
            let b16 = dk * 256;
            let b32 = dk * 512;
            k.emit(format!("@{p_fp16} mul.f32 {tmp_f16}, {}, {inv_scale};", s_reg[dk as usize]));
            k.emit(format!("@{p_fp16} cvt.rni.s32.f32 {tmp_s32}, {tmp_f16};"));
            k.emit(format!("@{p_fp16} min.s32 {tmp_s32}, {tmp_s32}, 32767;"));
            k.emit(format!("@{p_fp16} max.s32 {tmp_s32}, {tmp_s32}, -32767;"));
            k.emit(format!("@{p_fp16} st.global.s16 [{st_col16}+{b16}], {tmp_s32};"));
            k.emit(format!("@!{p_fp16} st.global.f32 [{st_col32}+{b32}], {};", s_reg[dk as usize]));
        }
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// GDN output norm with PLAIN weight (NO +1.0f) and sigmoid(z) gate:
/// `out = bf16((x / rms(x) * norm_w) * sigmoid(z))`.
/// Grid: `(t_count * v_heads, 1, 1)`, Block: `128`.
fn emit_gdn_out_norm_sigmoid(k: &mut PtxKernel) {
    let x = k.param_u64("x");
    let z = k.param_u64("z");
    let norm_w = k.param_u64("norm_w");
    let out = k.param_u64("out");
    let t_count = k.param_u32("t_count");
    let v_heads = k.param_u32("v_heads");
    let eps = k.param_f32("eps");

    k.set_maxntid(128);
    let smem = k.static_smem_u32(32);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let lane = k.lane_id(tid);
    let wid = k.warp_id(tid);

    let total_rows = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {total_rows}, {t_count}, {v_heads};"));
    let p_done = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_done}, {cid}, {total_rows};"));
    let l_done = k.label("done");
    k.bra_if(p_done, &l_done);
    k.pdl_wait();

    let idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {idx}, {cid}, 128, {tid};"));
    let xp = k.addr_add_u32_elem(x, idx, 2);
    let zp = k.addr_add_u32_elem(z, idx, 2);
    let wp = k.addr_add_u32_elem(norm_w, tid, 4);
    let op = k.addr_add_u32_elem(out, idx, 2);

    let xr = k.reg(PtxType::U16);
    let zr = k.reg(PtxType::U16);
    let wf = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.u16 {xr}, [{xp}];"));
    k.emit(format!("ld.global.nc.u16 {zr}, [{zp}];"));
    k.emit(format!("ld.global.nc.f32 {wf}, [{wp}];"));
    let xf = k.bf16_to_f32(xr);
    let zf = k.bf16_to_f32(zr);

    let x2 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {x2}, {xf}, {xf};"));
    let ws = k.warp_reduce_sum_f32(x2);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sp}, {wid}, 4, {smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{sp}], {ws};"));
    k.bar_sync();

    let p_w0 = k.reg(PtxType::Pred);
    let p_l4 = k.reg(PtxType::Pred);
    let p_act = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.emit(format!("setp.lt.u32 {p_l4}, {lane}, 4;"));
    k.emit(format!("and.pred {p_act}, {p_w0}, {p_l4};"));
    let bval = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {bval}, 0f00000000;"));
    let lp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {lp}, {lane}, 4, {smem};"));
    k.emit(format!("@{p_act} ld.shared.f32 {bval}, [{lp}];"));
    let tot = k.warp_reduce_sum_f32(bval);
    let mean = k.reg(PtxType::F32);
    let var = k.reg(PtxType::F32);
    let inv = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {mean}, {tot}, 0f43000000;"));
    k.emit(format!("add.f32 {var}, {mean}, {eps};"));
    k.emit(format!("rsqrt.approx.ftz.f32 {inv}, {var};"));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
    k.emit(format!("@{p_t0} st.shared.f32 [{smem}+16], {inv};"));
    k.bar_sync();
    let inv_b = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {inv_b}, [{smem}+16];"));

    let normed = k.reg(PtxType::F32);
    let wnorm = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {normed}, {xf}, {inv_b};"));
    k.emit(format!("mul.f32 {wnorm}, {normed}, {wf};"));
    let sig = k.sigmoid_f32(zf);
    let res = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {res}, {wnorm}, {sig};"));
    let bf = k.f32_to_bf16(res);
    k.emit(format!("st.global.b16 [{op}], {bf};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Chunkwise WY-form Gated DeltaNet prefill kernel (`C = 32`, exact FP32 arithmetic).
/// Preserves the exact recurrence:
///   `S_t = gamma_t * S_{t-1} + k_t * delta_t^T`
///   `delta_t = beta_t * (v_t - gamma_t * S_{t-1}^T k_t)`
///   `y_t = S_t^T q_t`
/// Parameter list is 100% identical to `gdn_recurrent_*_fused` for drop-in `launch_gdn_branch` dispatch.
/// Grid: `(v_heads, 8, 1)`, Block: `128` (4 warps; 16 `dv` columns x 128 `dk` rows per CTA, 16 state regs/thread).
/// Static SMEM: `40,320 B` (`0` dynamic SMEM required).
fn emit_gdn_prefill_chunk32(k: &mut PtxKernel, state_is_fp16: bool) {
    let qkv = k.param_u64("qkv");
    let g_a = k.param_u64("g_a");
    let g_b = k.param_u64("g_b");
    let dt_bias = k.param_u64("dt_bias");
    let a_log = k.param_u64("a_log");
    let state = k.param_u64("state");
    let state_scale = k.param_u64("state_scale");
    let out_y = k.param_u64("out_y");
    let trace_decay = k.param_u64("trace_decay");
    let trace_k = k.param_u64("trace_k");
    let trace_delta = k.param_u64("trace_delta");
    let t_count = k.param_u32("t_count");
    let qk_heads = k.param_u32("qk_heads");
    let v_heads = k.param_u32("v_heads");
    let write_in_place = k.param_u32("write_in_place");
    let _fork_pos = k.param_u32("fork_pos");
    let _restore_at = k.param_u32("restore_at");

    k.set_maxntid(128);
    // SMEM layout (40,320 B total, all 16B-aligned):
    //   0     .. 16384 : Q_smem     [32, 128] f32
    //   16384 .. 32768 : K_smem     [32, 128] f32
    //   32768 .. 36864 : MA_smem    [32,  32] f32 (M during solve, reused for A during Y)
    //   36864 .. 38912 : Delta_smem [32,  16] f32 (R -> Delta -> decayed Delta)
    //   38912 .. 39936 : Red_smem   [4, 4, 16] f32 (4 warps x 4 tokens x 16 dv)
    //   39936 .. 40064 : G_smem     [32] f32 (prefix sum G_i)
    //   40064 .. 40192 : Beta_smem  [32] f32
    //   40192 .. 40320 : ExpG_smem  [32] f32 (exp(G_i))
    let q_smem = k.static_smem_u32(40320);
    let k_smem = k.reg(PtxType::U32);
    let ma_smem = k.reg(PtxType::U32);
    let delta_smem = k.reg(PtxType::U32);
    let red_smem = k.reg(PtxType::U32);
    let g_smem = k.reg(PtxType::U32);
    let beta_smem = k.reg(PtxType::U32);
    let expg_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {k_smem}, {q_smem}, 16384;"));
    k.emit(format!("add.u32 {ma_smem}, {q_smem}, 32768;"));
    k.emit(format!("add.u32 {delta_smem}, {q_smem}, 36864;"));
    k.emit(format!("add.u32 {red_smem}, {q_smem}, 38912;"));
    k.emit(format!("add.u32 {g_smem}, {q_smem}, 39936;"));
    k.emit(format!("add.u32 {beta_smem}, {q_smem}, 40064;"));
    k.emit(format!("add.u32 {expg_smem}, {q_smem}, 40192;"));

    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let vh = k.ctaid_x();
    let tile = k.ctaid_y();

    let l_done = k.label("done");
    let p_vh = k.reg(PtxType::Pred);
    let p_zero_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_vh}, {vh}, {v_heads};"));
    k.bra_if(p_vh, &l_done);
    k.emit(format!("setp.eq.u32 {p_zero_t}, {t_count}, 0;"));
    k.bra_if(p_zero_t, &l_done);
    k.pdl_wait();

    // Thread mapping to S[128, 16]:
    //   dv_local = tid & 15 (0..15), dk_group = tid >> 4 (0..7)
    //   dv = tile * 16 + dv_local, dk_base = dk_group * 16
    let dv_local = k.reg(PtxType::U32);
    let dk_group = k.reg(PtxType::U32);
    let dv = k.reg(PtxType::U32);
    let dk_base = k.reg(PtxType::U32);
    let d_qk = k.reg(PtxType::U32);
    k.emit(format!("and.b32 {dv_local}, {tid}, 15;"));
    k.emit(format!("shr.u32 {dk_group}, {tid}, 4;"));
    k.emit(format!("mad.lo.u32 {dv}, {tile}, 16, {dv_local};"));
    k.emit(format!("shl.b32 {dk_base}, {dk_group}, 4;"));
    k.emit(format!("shl.b32 {d_qk}, {lane}, 2;")); // 4 consecutive q/k dims per lane

    let v_per_k = k.reg(PtxType::U32);
    let kh = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {v_per_k}, {v_heads}, {qk_heads};"));
    k.emit(format!("div.u32 {kh}, {vh}, {v_per_k};"));

    let qk_dim = k.reg(PtxType::U32);
    let v_dim_tot = k.reg(PtxType::U32);
    let d_tot = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {qk_dim}, {qk_heads}, 128;"));
    k.emit(format!("mul.lo.u32 {v_dim_tot}, {v_heads}, 128;"));
    k.emit(format!("shl.b32 {d_tot}, {qk_dim}, 1;"));
    k.emit(format!("add.u32 {d_tot}, {d_tot}, {v_dim_tot};"));

    // Load per-head gating constants dt_bias[vh] and exp(a_log[vh]).
    let dtp = k.addr_add_u32_elem(dt_bias, vh, 4);
    let alp = k.addr_add_u32_elem(a_log, vh, 4);
    let dtf = k.reg(PtxType::F32);
    let alf = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {dtf}, [{dtp}];"));
    k.emit(format!("ld.global.nc.f32 {alf}, [{alp}];"));
    let ea = k.exp_f32(alf);

    // State pointer st_col = state + ((vh * 16384) + dk_base * 128 + dv) * elem_sz.
    let elem_sz = if state_is_fp16 { 2u32 } else { 4u32 };
    let head_off = k.reg(PtxType::U64);
    let dk_dv_u32 = k.reg(PtxType::U32);
    let dk_dv_u64 = k.reg(PtxType::U64);
    let st_col = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {head_off}, {vh}, 16384;"));
    k.emit(format!("mad.lo.u32 {dk_dv_u32}, {dk_base}, 128, {dv};"));
    k.emit(format!("cvt.u64.u32 {dk_dv_u64}, {dk_dv_u32};"));
    k.emit(format!("add.u64 {head_off}, {head_off}, {dk_dv_u64};"));
    if state_is_fp16 {
        k.emit(format!("shl.b64 {head_off}, {head_off}, 1;"));
    } else {
        k.emit(format!("shl.b64 {head_off}, {head_off}, 2;"));
    }
    k.emit(format!("add.u64 {st_col}, {state}, {head_off};"));

    // ChronoState-16 scale pointer: each dk_group (0..7) is exactly one 16-row scale group.
    let sc_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sc_idx}, {vh}, 1024, {dv};"));
    k.emit(format!("mad.lo.u32 {sc_idx}, {dk_group}, 128, {sc_idx};"));
    let sc_base = k.addr_add_u32_elem(state_scale, sc_idx, 4);
    let p_has_scale = k.reg(PtxType::Pred);
    if state_is_fp16 {
        k.emit(format!("setp.ne.u64 {p_has_scale}, {state_scale}, 0;"));
    }

    // Load 16 state elements per thread into registers once for the entire prefill.
    let mut s_reg = [PtxReg { id: 0, ty: PtxType::F32 }; 16];
    let tmp_s32 = k.reg(PtxType::S32);
    let tmp_f0 = k.reg(PtxType::F32);
    let row_stride = 128 * elem_sz;
    if state_is_fp16 {
        let col_scale = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {col_scale}, 0f3f800000;"));
        k.emit(format!("@{p_has_scale} ld.global.f32 {col_scale}, [{sc_base}];"));
        for r in 0..16u32 {
            s_reg[r as usize] = k.reg(PtxType::F32);
            let byte_off = r * row_stride;
            k.emit(format!("ld.global.s16 {tmp_s32}, [{st_col}+{byte_off}];"));
            k.emit(format!("cvt.rn.f32.s32 {tmp_f0}, {tmp_s32};"));
            k.emit(format!("mul.f32 {}, {tmp_f0}, {col_scale};", s_reg[r as usize]));
        }
    } else {
        for r in 0..16u32 {
            s_reg[r as usize] = k.reg(PtxType::F32);
            let byte_off = r * row_stride;
            k.emit(format!("ld.global.f32 {}, [{st_col}+{byte_off}];", s_reg[r as usize]));
        }
    }

    // Common predicates & reusable temporaries.
    let p_lane0 = k.reg(PtxType::Pred);
    let p_w0 = k.reg(PtxType::Pred);
    let p_tile0 = k.reg(PtxType::Pred);
    let p_trace = k.reg(PtxType::Pred);
    let p_wip = k.reg(PtxType::Pred);
    let p_half0 = k.reg(PtxType::Pred);
    let p_t64 = k.reg(PtxType::Pred);
    let p_t16 = k.reg(PtxType::Pred);
    let half_bit = k.reg(PtxType::U32);
    k.emit(format!("setp.eq.u32 {p_lane0}, {lane}, 0;"));
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.emit(format!("setp.eq.u32 {p_tile0}, {tile}, 0;"));
    k.emit(format!("setp.ne.u64 {p_trace}, {trace_decay}, 0;"));
    k.emit(format!("setp.ne.u32 {p_wip}, {write_in_place}, 0;"));
    k.emit(format!("and.b32 {half_bit}, {tid}, 16;"));
    k.emit(format!("setp.eq.u32 {p_half0}, {half_bit}, 0;"));
    k.emit(format!("setp.lt.u32 {p_t64}, {tid}, 64;"));
    k.emit(format!("setp.lt.u32 {p_t16}, {tid}, 16;"));

    let tk0 = k.reg(PtxType::F32);
    let tk1 = k.reg(PtxType::F32);
    let tk2 = k.reg(PtxType::F32);
    let tk3 = k.reg(PtxType::F32);
    let sh_a = k.reg(PtxType::B32);
    let sh_b = k.reg(PtxType::B32);
    let sh_f = k.reg(PtxType::F32);
    let v_head_off = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {v_head_off}, {qk_dim}, 1;"));
    k.emit(format!("mad.lo.u32 {v_head_off}, {vh}, 128, {v_head_off};"));
    let q_head_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {q_head_off}, {kh}, 128, {d_qk};"));

    // SMEM base offsets for this thread's dk_base and lane's d_qk.
    let dk_byte_off = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {dk_byte_off}, {dk_base}, 2;"));
    let d_qk_byte_off = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d_qk_byte_off}, {d_qk}, 2;"));

    // Outer chunk loop: chunk_start = 0, 32, 64, ...
    let chunk_start = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {chunk_start}, 0;"));
    let l_chunk = k.label("chunk");
    let l_chunk_end = k.label("chunk_end");
    let p_chunk = k.reg(PtxType::Pred);
    k.emit_label(&l_chunk);
    k.emit(format!("setp.ge.u32 {p_chunk}, {chunk_start}, {t_count};"));
    k.bra_if(p_chunk, &l_chunk_end);

    let rem_t = k.reg(PtxType::U32);
    let chunk_len = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {rem_t}, {t_count}, {chunk_start};"));
    k.emit(format!("min.u32 {chunk_len}, {rem_t}, 32;"));

    // Phase 1: Load & L2-normalize Q[0..32, 128], K[0..32, 128] into SMEM,
    //          compute g[0..32], beta[0..32], and prefix-sum G[0..32] / exp(G).
    let p1_iter = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {p1_iter}, 0;"));
    let l_p1 = k.label("p1");
    let l_p1_end = k.label("p1_end");
    let p_p1 = k.reg(PtxType::Pred);
    k.emit_label(&l_p1);
    k.emit(format!("setp.ge.u32 {p_p1}, {p1_iter}, 8;"));
    k.bra_if(p_p1, &l_p1_end);

    let c_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {c_idx}, {p1_iter}, 4, {wid};"));
    let q_sp = k.reg(PtxType::U32);
    let k_sp = k.reg(PtxType::U32);
    let row_smem_off = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {row_smem_off}, {c_idx}, 9;")); // c_idx * 128 * 4
    k.emit(format!("add.u32 {row_smem_off}, {row_smem_off}, {d_qk_byte_off};"));
    k.emit(format!("add.u32 {q_sp}, {q_smem}, {row_smem_off};"));
    k.emit(format!("add.u32 {k_sp}, {k_smem}, {row_smem_off};"));
    let g_sp = k.reg(PtxType::U32);
    let b_sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {g_sp}, {c_idx}, 4, {g_smem};"));
    k.emit(format!("mad.lo.u32 {b_sp}, {c_idx}, 4, {beta_smem};"));

    let p_in_c = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_in_c}, {c_idx}, {chunk_len};"));
    let l_p1_zero = k.label("p1z");
    let l_p1_next = k.label("p1n");
    k.bra_if_not(p_in_c, &l_p1_zero);
    {
        let t_abs = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {t_abs}, {chunk_start}, {c_idx};"));
        let row_base = k.reg(PtxType::U32);
        k.emit(format!("mul.lo.u32 {row_base}, {t_abs}, {d_tot};"));
        let q_off = k.reg(PtxType::U32);
        let k_off = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {q_off}, {row_base}, {q_head_off};"));
        k.emit(format!("add.u32 {k_off}, {q_off}, {qk_dim};"));
        let qp = k.addr_add_u32_elem(qkv, q_off, 2);
        let kp = k.addr_add_u32_elem(qkv, k_off, 2);
        let qr0 = k.reg(PtxType::B32);
        let qr1 = k.reg(PtxType::B32);
        let kr0 = k.reg(PtxType::B32);
        let kr1 = k.reg(PtxType::B32);
        k.emit(format!("ld.global.nc.v2.b32 {{{qr0}, {qr1}}}, [{qp}];"));
        k.emit(format!("ld.global.nc.v2.b32 {{{kr0}, {kr1}}}, [{kp}];"));
        let (qf0, qf1) = k.bf16x2_to_f32_pair(qr0);
        let (qf2, qf3) = k.bf16x2_to_f32_pair(qr1);
        let (kf0, kf1) = k.bf16x2_to_f32_pair(kr0);
        let (kf2, kf3) = k.bf16x2_to_f32_pair(kr1);

        let q2 = k.reg(PtxType::F32);
        let k2 = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {q2}, {qf0}, {qf0};"));
        k.emit(format!("fma.rn.f32 {q2}, {qf1}, {qf1}, {q2};"));
        k.emit(format!("fma.rn.f32 {q2}, {qf2}, {qf2}, {q2};"));
        k.emit(format!("fma.rn.f32 {q2}, {qf3}, {qf3}, {q2};"));
        k.emit(format!("mul.f32 {k2}, {kf0}, {kf0};"));
        k.emit(format!("fma.rn.f32 {k2}, {kf1}, {kf1}, {k2};"));
        k.emit(format!("fma.rn.f32 {k2}, {kf2}, {kf2}, {k2};"));
        k.emit(format!("fma.rn.f32 {k2}, {kf3}, {kf3}, {k2};"));
        let sq_q = k.warp_reduce_sum_f32(q2);
        let sq_k = k.warp_reduce_sum_f32(k2);
        let inv_q = k.reg(PtxType::F32);
        let inv_k = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {sq_q}, {sq_q}, 0f358637bd;"));
        k.emit(format!("add.f32 {sq_k}, {sq_k}, 0f358637bd;"));
        k.emit(format!("rsqrt.approx.ftz.f32 {inv_q}, {sq_q};"));
        k.emit(format!("rsqrt.approx.ftz.f32 {inv_k}, {sq_k};"));
        k.emit(format!("mul.f32 {inv_q}, {inv_q}, 0f3db504f3;")); // * 1/sqrt(128)

        let qn0 = k.reg(PtxType::F32);
        let qn1 = k.reg(PtxType::F32);
        let qn2 = k.reg(PtxType::F32);
        let qn3 = k.reg(PtxType::F32);
        let kn0 = k.reg(PtxType::F32);
        let kn1 = k.reg(PtxType::F32);
        let kn2 = k.reg(PtxType::F32);
        let kn3 = k.reg(PtxType::F32);
        for (dst, src, sc) in [
            (qn0, qf0, inv_q),
            (qn1, qf1, inv_q),
            (qn2, qf2, inv_q),
            (qn3, qf3, inv_q),
            (kn0, kf0, inv_k),
            (kn1, kf1, inv_k),
            (kn2, kf2, inv_k),
            (kn3, kf3, inv_k),
        ] {
            k.emit(format!("mul.f32 {dst}, {src}, {sc};"));
        }
        k.emit(format!("st.shared.v4.f32 [{q_sp}], {{{qn0}, {qn1}, {qn2}, {qn3}}};"));
        k.emit(format!("st.shared.v4.f32 [{k_sp}], {{{kn0}, {kn1}, {kn2}, {kn3}}};"));

        // Optional trace_k store (tile == 0 && trace_decay != 0).
        let p_wr_trk = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_wr_trk}, {p_trace}, {p_tile0};"));
        let gb_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {gb_idx}, {t_abs}, {v_heads}, {vh};"));
        let tr_k_off = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {tr_k_off}, {gb_idx}, 128, {d_qk};"));
        let tr_k_p = k.addr_add_u32_elem(trace_k, tr_k_off, 4);
        k.emit(format!("@{p_wr_trk} st.global.v4.f32 [{tr_k_p}], {{{kn0}, {kn1}, {kn2}, {kn3}}};"));

        // Lane 0 computes g[c] and beta[c].
        let l_after_gb = k.label("agb");
        k.bra_if_not(p_lane0, &l_after_gb);
        let ap = k.addr_add_u32_elem(g_a, gb_idx, 2);
        let bp = k.addr_add_u32_elem(g_b, gb_idx, 2);
        let ar = k.reg(PtxType::U16);
        let br = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {ar}, [{ap}];"));
        k.emit(format!("ld.global.nc.u16 {br}, [{bp}];"));
        let af = k.bf16_to_f32(ar);
        let bf = k.bf16_to_f32(br);
        let sum_a = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {sum_a}, {af}, {dtf};"));
        let sp = k.softplus_f32(sum_a);
        let prod = k.reg(PtxType::F32);
        let g_v = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {prod}, {ea}, {sp};"));
        k.emit(format!("neg.f32 {g_v}, {prod};"));
        let beta_v = k.sigmoid_f32(bf);
        k.emit(format!("st.shared.f32 [{g_sp}], {g_v};"));
        k.emit(format!("st.shared.f32 [{b_sp}], {beta_v};"));
        k.emit_label(&l_after_gb);
        k.bra(&l_p1_next);
    }
    k.emit_label(&l_p1_zero);
    {
        let zf = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {zf}, 0f00000000;"));
        k.emit(format!("st.shared.v4.f32 [{q_sp}], {{{zf}, {zf}, {zf}, {zf}}};"));
        k.emit(format!("st.shared.v4.f32 [{k_sp}], {{{zf}, {zf}, {zf}, {zf}}};"));
        k.emit(format!("@{p_lane0} st.shared.f32 [{g_sp}], {zf};"));
        k.emit(format!("@{p_lane0} st.shared.f32 [{b_sp}], {zf};"));
    }
    k.emit_label(&l_p1_next);
    k.emit(format!("add.u32 {p1_iter}, {p1_iter}, 1;"));
    k.bra(&l_p1);
    k.emit_label(&l_p1_end);
    k.bar_sync();

    // Warp 0 computes inclusive prefix sum G[0..32] and ExpG[0..32], plus optional trace_decay.
    let l_after_scan = k.label("ascan");
    k.bra_if_not(p_w0, &l_after_scan);
    {
        let g_lp = k.reg(PtxType::U32);
        let eg_lp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {g_lp}, {lane}, 4, {g_smem};"));
        k.emit(format!("mad.lo.u32 {eg_lp}, {lane}, 4, {expg_smem};"));
        let g_cur = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {g_cur}, [{g_lp}];"));
        // Optional trace_decay store for lane < chunk_len (tile == 0 && trace_decay != 0).
        let p_in_l = k.reg(PtxType::Pred);
        let p_wr_trd = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_in_l}, {lane}, {chunk_len};"));
        k.emit(format!("and.pred {p_wr_trd}, {p_trace}, {p_tile0};"));
        k.emit(format!("and.pred {p_wr_trd}, {p_wr_trd}, {p_in_l};"));
        let l_skip_trd = k.label("sktrd");
        k.bra_if_not(p_wr_trd, &l_skip_trd);
        let dec_step = k.exp_f32(g_cur);
        let t_tr = k.reg(PtxType::U32);
        let th_tr = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {t_tr}, {chunk_start}, {lane};"));
        k.emit(format!("mad.lo.u32 {th_tr}, {t_tr}, {v_heads}, {vh};"));
        let tr_dp = k.addr_add_u32_elem(trace_decay, th_tr, 4);
        k.emit(format!("st.global.f32 [{tr_dp}], {dec_step};"));
        k.emit_label(&l_skip_trd);

        // 5-step Hillis-Steele inclusive prefix sum across 32 lanes.
        for off in [1u32, 2, 4, 8, 16] {
            let p_ge = k.reg(PtxType::Pred);
            k.emit(format!("setp.ge.u32 {p_ge}, {lane}, {off};"));
            k.emit(format!("mov.b32 {sh_a}, {g_cur};"));
            k.emit(format!("shfl.sync.up.b32 {sh_b}, {sh_a}, {off}, 0, -1;"));
            k.emit(format!("mov.b32 {sh_f}, {sh_b};"));
            k.emit(format!("@{p_ge} add.f32 {g_cur}, {g_cur}, {sh_f};"));
        }
        k.emit(format!("st.shared.f32 [{g_lp}], {g_cur};"));
        let eg = k.exp_f32(g_cur);
        k.emit(format!("st.shared.f32 [{eg_lp}], {eg};"));
    }
    k.emit_label(&l_after_scan);
    k.bar_sync();

    // Phase 2: Compute strictly lower-triangular M[i, j] = beta[i] * exp(G[i] - G[j]) * dot(k_i, k_j)
    //          into MA_smem[32, 32]. Balanced 124 pairs/warp across all 4 warps.
    let r_idx = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {r_idx}, 0;"));
    let l_p2_r = k.label("p2r");
    let l_p2_r_end = k.label("p2r_end");
    let p_p2_r = k.reg(PtxType::Pred);
    k.emit_label(&l_p2_r);
    k.emit(format!("setp.ge.u32 {p_p2_r}, {r_idx}, 8;"));
    k.bra_if(p_p2_r, &l_p2_r_end);

    let r_odd = k.reg(PtxType::U32);
    let p_odd = k.reg(PtxType::Pred);
    let inv_w = k.reg(PtxType::U32);
    let row_off_w = k.reg(PtxType::U32);
    let row_i = k.reg(PtxType::U32);
    k.emit(format!("and.b32 {r_odd}, {r_idx}, 1;"));
    k.emit(format!("setp.ne.u32 {p_odd}, {r_odd}, 0;"));
    k.emit(format!("sub.u32 {inv_w}, 3, {wid};"));
    k.emit(format!("selp.u32 {row_off_w}, {inv_w}, {wid}, {p_odd};"));
    k.emit(format!("mad.lo.u32 {row_i}, {r_idx}, 4, {row_off_w};"));

    let ki_sp = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {ki_sp}, {row_i}, 9;"));
    k.emit(format!("add.u32 {ki_sp}, {ki_sp}, {d_qk_byte_off};"));
    k.emit(format!("add.u32 {ki_sp}, {ki_sp}, {k_smem};"));
    let ki0 = k.reg(PtxType::F32);
    let ki1 = k.reg(PtxType::F32);
    let ki2 = k.reg(PtxType::F32);
    let ki3 = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.v4.f32 {{{ki0}, {ki1}, {ki2}, {ki3}}}, [{ki_sp}];"));
    let gi_sp = k.reg(PtxType::U32);
    let bi_sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {gi_sp}, {row_i}, 4, {g_smem};"));
    k.emit(format!("mad.lo.u32 {bi_sp}, {row_i}, 4, {beta_smem};"));
    let g_i = k.reg(PtxType::F32);
    let beta_i = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {g_i}, [{gi_sp}];"));
    k.emit(format!("ld.shared.f32 {beta_i}, [{bi_sp}];"));

    let col_j = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {col_j}, 0;"));
    let l_p2_j = k.label("p2j");
    let l_p2_j_end = k.label("p2j_end");
    let p_p2_j = k.reg(PtxType::Pred);
    k.emit_label(&l_p2_j);
    k.emit(format!("setp.ge.u32 {p_p2_j}, {col_j}, {row_i};"));
    k.bra_if(p_p2_j, &l_p2_j_end);

    let kj_sp = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {kj_sp}, {col_j}, 9;"));
    k.emit(format!("add.u32 {kj_sp}, {kj_sp}, {d_qk_byte_off};"));
    k.emit(format!("add.u32 {kj_sp}, {kj_sp}, {k_smem};"));
    k.emit(format!("ld.shared.v4.f32 {{{tk0}, {tk1}, {tk2}, {tk3}}}, [{kj_sp}];"));
    let dot_kk = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {dot_kk}, {ki0}, {tk0};"));
    k.emit(format!("fma.rn.f32 {dot_kk}, {ki1}, {tk1}, {dot_kk};"));
    k.emit(format!("fma.rn.f32 {dot_kk}, {ki2}, {tk2}, {dot_kk};"));
    k.emit(format!("fma.rn.f32 {dot_kk}, {ki3}, {tk3}, {dot_kk};"));
    let wdot_kk = k.warp_reduce_sum_f32(dot_kk);

    let gj_sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {gj_sp}, {col_j}, 4, {g_smem};"));
    let g_j = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {g_j}, [{gj_sp}];"));
    let dg = k.reg(PtxType::F32);
    k.emit(format!("sub.f32 {dg}, {g_i}, {g_j};"));
    let dec_ij = k.exp_f32(dg);
    let m_val = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {m_val}, {wdot_kk}, {dec_ij};"));
    k.emit(format!("mul.f32 {m_val}, {m_val}, {beta_i};"));
    let ma_idx = k.reg(PtxType::U32);
    let ma_p = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {ma_idx}, {row_i}, 32, {col_j};"));
    k.emit(format!("mad.lo.u32 {ma_p}, {ma_idx}, 4, {ma_smem};"));
    k.emit(format!("@{p_lane0} st.shared.f32 [{ma_p}], {m_val};"));

    k.emit(format!("add.u32 {col_j}, {col_j}, 1;"));
    k.bra(&l_p2_j);
    k.emit_label(&l_p2_j_end);

    k.emit(format!("add.u32 {r_idx}, {r_idx}, 1;"));
    k.bra(&l_p2_r);
    k.emit_label(&l_p2_r_end);
    k.bar_sync();

    // Phase 3: Compute P = K S_prev ([32, 16]) in 8 batches of 4 tokens,
    //          and R[c, dv] = beta[c] * (v[c, dv] - exp(G[c]) * P[c, dv]) -> Delta_smem[32, 16].
    let c_base = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {c_base}, 0;"));
    let l_p3 = k.label("p3");
    let l_p3_end = k.label("p3_end");
    let p_p3 = k.reg(PtxType::Pred);
    k.emit_label(&l_p3);
    k.emit(format!("setp.ge.u32 {p_p3}, {c_base}, 32;"));
    k.bra_if(p_p3, &l_p3_end);

    let p_acc = [
        k.reg(PtxType::F32),
        k.reg(PtxType::F32),
        k.reg(PtxType::F32),
        k.reg(PtxType::F32),
    ];
    for pa in p_acc {
        k.emit(format!("mov.f32 {pa}, 0f00000000;"));
    }
    let kb_row0 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {kb_row0}, {c_base}, 9;"));
    k.emit(format!("add.u32 {kb_row0}, {kb_row0}, {dk_byte_off};"));
    k.emit(format!("add.u32 {kb_row0}, {kb_row0}, {k_smem};"));
    for g_idx in 0..4u32 {
        let g_off = g_idx * 16;
        for b in 0..4u32 {
            let s_off = b * 512 + g_off;
            k.emit(format!("ld.shared.v4.f32 {{{tk0}, {tk1}, {tk2}, {tk3}}}, [{kb_row0}+{s_off}];"));
            for (j, tkr) in [tk0, tk1, tk2, tk3].into_iter().enumerate() {
                let sr = s_reg[(g_idx as usize) * 4 + j];
                k.emit(format!("fma.rn.f32 {}, {sr}, {tkr}, {};", p_acc[b as usize], p_acc[b as usize]));
            }
        }
    }
    for (b, pa) in p_acc.into_iter().enumerate() {
        k.emit(format!("mov.b32 {sh_a}, {pa};"));
        k.emit(format!("shfl.sync.bfly.b32 {sh_b}, {sh_a}, 16, 31, -1;"));
        k.emit(format!("mov.b32 {sh_f}, {sh_b};"));
        k.emit(format!("add.f32 {pa}, {pa}, {sh_f};"));
        let r_sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {r_sp}, {wid}, 64, {dv_local};"));
        k.emit(format!("add.u32 {r_sp}, {r_sp}, {};", (b as u32) * 16));
        k.emit(format!("mad.lo.u32 {r_sp}, {r_sp}, 4, {red_smem};"));
        k.emit(format!("@{p_half0} st.shared.f32 [{r_sp}], {pa};"));
    }
    k.bar_sync();

    let l_p3_after_r = k.label("p3ar");
    k.bra_if_not(p_t64, &l_p3_after_r);
    {
        let b_loc = k.reg(PtxType::U32);
        let c_loc = k.reg(PtxType::U32);
        k.emit(format!("shr.u32 {b_loc}, {tid}, 4;"));
        k.emit(format!("add.u32 {c_loc}, {c_base}, {b_loc};"));
        let r_base = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {r_base}, {b_loc}, 16, {dv_local};"));
        k.emit(format!("mad.lo.u32 {r_base}, {r_base}, 4, {red_smem};"));
        let w0v = k.reg(PtxType::F32);
        let w1v = k.reg(PtxType::F32);
        let w2v = k.reg(PtxType::F32);
        let w3v = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {w0v}, [{r_base}+0];"));
        k.emit(format!("ld.shared.f32 {w1v}, [{r_base}+256];"));
        k.emit(format!("ld.shared.f32 {w2v}, [{r_base}+512];"));
        k.emit(format!("ld.shared.f32 {w3v}, [{r_base}+768];"));
        k.emit(format!("add.f32 {w0v}, {w0v}, {w1v};"));
        k.emit(format!("add.f32 {w2v}, {w2v}, {w3v};"));
        k.emit(format!("add.f32 {w0v}, {w0v}, {w2v};")); // P[c_loc, dv]

        let p_inc = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_inc}, {c_loc}, {chunk_len};"));
        let t_abs = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {t_abs}, {chunk_start}, {c_loc};"));
        let v_off = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {v_off}, {t_abs}, {d_tot}, {v_head_off};"));
        k.emit(format!("add.u32 {v_off}, {v_off}, {dv};"));
        let vp = k.addr_add_u32_elem(qkv, v_off, 2);
        let vr = k.reg(PtxType::U16);
        k.emit(format!("mov.u16 {vr}, 0;"));
        k.emit(format!("@{p_inc} ld.global.nc.u16 {vr}, [{vp}];"));
        let vf = k.bf16_to_f32(vr);

        let eg_p = k.reg(PtxType::U32);
        let bt_p = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {eg_p}, {c_loc}, 4, {expg_smem};"));
        k.emit(format!("mad.lo.u32 {bt_p}, {c_loc}, 4, {beta_smem};"));
        let eg_v = k.reg(PtxType::F32);
        let bt_v = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {eg_v}, [{eg_p}];"));
        k.emit(format!("ld.shared.f32 {bt_v}, [{bt_p}];"));

        let kv_mem = k.reg(PtxType::F32);
        let diff = k.reg(PtxType::F32);
        let rhs = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {kv_mem}, {eg_v}, {w0v};"));
        k.emit(format!("sub.f32 {diff}, {vf}, {kv_mem};"));
        k.emit(format!("mul.f32 {rhs}, {diff}, {bt_v};"));
        let d_sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {d_sp}, {c_loc}, 16, {dv_local};"));
        k.emit(format!("mad.lo.u32 {d_sp}, {d_sp}, 4, {delta_smem};"));
        k.emit(format!("st.shared.f32 [{d_sp}], {rhs};"));
    }
    k.emit_label(&l_p3_after_r);
    k.bar_sync();

    k.emit(format!("add.u32 {c_base}, {c_base}, 4;"));
    k.bra(&l_p3);
    k.emit_label(&l_p3_end);

    // Phase 4: Unit lower-triangular solve (I + M) Delta = R in-place in Delta_smem[32, 16].
    //          Lanes 0..15 (1 thread per dv_local) run forward substitution with zero bar.sync!
    let l_after_solve = k.label("asolve");
    k.bra_if_not(p_t16, &l_after_solve);
    {
        let si = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {si}, 1;"));
        let l_si = k.label("si");
        let l_si_end = k.label("si_end");
        let p_si = k.reg(PtxType::Pred);
        k.emit_label(&l_si);
        k.emit(format!("setp.ge.u32 {p_si}, {si}, {chunk_len};"));
        k.bra_if(p_si, &l_si_end);

        let di_sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {di_sp}, {si}, 16, {dv_local};"));
        k.emit(format!("mad.lo.u32 {di_sp}, {di_sp}, 4, {delta_smem};"));
        let d_acc = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {d_acc}, [{di_sp}];"));

        let ma_row_p = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {ma_row_p}, {si}, 7;")); // si * 32 * 4
        k.emit(format!("add.u32 {ma_row_p}, {ma_row_p}, {ma_smem};"));
        let dj_sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {dj_sp}, {dv_local}, 4, {delta_smem};"));

        let sj = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {sj}, 0;"));
        let l_sj = k.label("sj");
        let l_sj_end = k.label("sj_end");
        let p_sj = k.reg(PtxType::Pred);
        let m_ij = k.reg(PtxType::F32);
        let nm_ij = k.reg(PtxType::F32);
        let d_j = k.reg(PtxType::F32);
        k.emit_label(&l_sj);
        k.emit(format!("setp.ge.u32 {p_sj}, {sj}, {si};"));
        k.bra_if(p_sj, &l_sj_end);
        k.emit(format!("ld.shared.f32 {m_ij}, [{ma_row_p}];"));
        k.emit(format!("ld.shared.f32 {d_j}, [{dj_sp}];"));
        k.emit(format!("neg.f32 {nm_ij}, {m_ij};"));
        k.emit(format!("fma.rn.f32 {d_acc}, {nm_ij}, {d_j}, {d_acc};"));
        k.emit(format!("add.u32 {ma_row_p}, {ma_row_p}, 4;"));
        k.emit(format!("add.u32 {dj_sp}, {dj_sp}, 64;")); // +16 floats
        k.emit(format!("add.u32 {sj}, {sj}, 1;"));
        k.bra(&l_sj);
        k.emit_label(&l_sj_end);

        k.emit(format!("st.shared.f32 [{di_sp}], {d_acc};"));
        k.emit(format!("add.u32 {si}, {si}, 1;"));
        k.bra(&l_si);
        k.emit_label(&l_si_end);
    }
    k.emit_label(&l_after_solve);
    k.bar_sync();

    // Optional trace_delta store (when trace_decay != 0).
    let l_after_trdel = k.label("atrdel");
    k.bra_if_not(p_trace, &l_after_trdel);
    {
        for step in 0..4u32 {
            let c_tr = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {c_tr}, {dk_group}, {};", step * 8));
            let p_in = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_in}, {c_tr}, {chunk_len};"));
            let d_sp = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {d_sp}, {c_tr}, 16, {dv_local};"));
            k.emit(format!("mad.lo.u32 {d_sp}, {d_sp}, 4, {delta_smem};"));
            let dv_val = k.reg(PtxType::F32);
            k.emit(format!("ld.shared.f32 {dv_val}, [{d_sp}];"));
            let t_abs = k.reg(PtxType::U32);
            let th_idx = k.reg(PtxType::U32);
            let td_off = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {t_abs}, {chunk_start}, {c_tr};"));
            k.emit(format!("mad.lo.u32 {th_idx}, {t_abs}, {v_heads}, {vh};"));
            k.emit(format!("mad.lo.u32 {td_off}, {th_idx}, 128, {dv};"));
            let td_p = k.addr_add_u32_elem(trace_delta, td_off, 4);
            k.emit(format!("@{p_in} st.global.f32 [{td_p}], {dv_val};"));
        }
    }
    k.emit_label(&l_after_trdel);

    // Phase 5: Compute lower-triangular A[i, j] = exp(G[i] - G[j]) * dot(q_i, k_j) (0 <= j <= i)
    //          into MA_smem[32, 32]. Balanced 132 pairs/warp across all 4 warps.
    k.emit(format!("mov.u32 {r_idx}, 0;"));
    let l_p5_r = k.label("p5r");
    let l_p5_r_end = k.label("p5r_end");
    let p_p5_r = k.reg(PtxType::Pred);
    k.emit_label(&l_p5_r);
    k.emit(format!("setp.ge.u32 {p_p5_r}, {r_idx}, 8;"));
    k.bra_if(p_p5_r, &l_p5_r_end);

    k.emit(format!("and.b32 {r_odd}, {r_idx}, 1;"));
    k.emit(format!("setp.ne.u32 {p_odd}, {r_odd}, 0;"));
    k.emit(format!("sub.u32 {inv_w}, 3, {wid};"));
    k.emit(format!("selp.u32 {row_off_w}, {inv_w}, {wid}, {p_odd};"));
    k.emit(format!("mad.lo.u32 {row_i}, {r_idx}, 4, {row_off_w};"));

    let qi_sp = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {qi_sp}, {row_i}, 9;"));
    k.emit(format!("add.u32 {qi_sp}, {qi_sp}, {d_qk_byte_off};"));
    k.emit(format!("add.u32 {qi_sp}, {qi_sp}, {q_smem};"));
    k.emit(format!("ld.shared.v4.f32 {{{ki0}, {ki1}, {ki2}, {ki3}}}, [{qi_sp}];"));
    k.emit(format!("mad.lo.u32 {gi_sp}, {row_i}, 4, {g_smem};"));
    k.emit(format!("ld.shared.f32 {g_i}, [{gi_sp}];"));

    k.emit(format!("mov.u32 {col_j}, 0;"));
    let l_p5_j = k.label("p5j");
    let l_p5_j_end = k.label("p5j_end");
    let p_p5_j = k.reg(PtxType::Pred);
    k.emit_label(&l_p5_j);
    k.emit(format!("setp.gt.u32 {p_p5_j}, {col_j}, {row_i};"));
    k.bra_if(p_p5_j, &l_p5_j_end);

    let kj_sp5 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {kj_sp5}, {col_j}, 9;"));
    k.emit(format!("add.u32 {kj_sp5}, {kj_sp5}, {d_qk_byte_off};"));
    k.emit(format!("add.u32 {kj_sp5}, {kj_sp5}, {k_smem};"));
    k.emit(format!("ld.shared.v4.f32 {{{tk0}, {tk1}, {tk2}, {tk3}}}, [{kj_sp5}];"));
    let dot_qk = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {dot_qk}, {ki0}, {tk0};"));
    k.emit(format!("fma.rn.f32 {dot_qk}, {ki1}, {tk1}, {dot_qk};"));
    k.emit(format!("fma.rn.f32 {dot_qk}, {ki2}, {tk2}, {dot_qk};"));
    k.emit(format!("fma.rn.f32 {dot_qk}, {ki3}, {tk3}, {dot_qk};"));
    let wdot_qk = k.warp_reduce_sum_f32(dot_qk);

    let gj_sp5 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {gj_sp5}, {col_j}, 4, {g_smem};"));
    let g_j5 = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {g_j5}, [{gj_sp5}];"));
    let dg5 = k.reg(PtxType::F32);
    k.emit(format!("sub.f32 {dg5}, {g_i}, {g_j5};"));
    let dec_ij5 = k.exp_f32(dg5);
    let a_val = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {a_val}, {wdot_qk}, {dec_ij5};"));
    let ma_idx5 = k.reg(PtxType::U32);
    let ma_p5 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {ma_idx5}, {row_i}, 32, {col_j};"));
    k.emit(format!("mad.lo.u32 {ma_p5}, {ma_idx5}, 4, {ma_smem};"));
    k.emit(format!("@{p_lane0} st.shared.f32 [{ma_p5}], {a_val};"));

    k.emit(format!("add.u32 {col_j}, {col_j}, 1;"));
    k.bra(&l_p5_j);
    k.emit_label(&l_p5_j_end);

    k.emit(format!("add.u32 {r_idx}, {r_idx}, 1;"));
    k.bra(&l_p5_r);
    k.emit_label(&l_p5_r_end);
    k.bar_sync();

    // Phase 6: Compute Y = exp(G) * (Q S_prev) + A Delta in 8 batches of 4 tokens,
    //          and store BF16 to out_y.
    k.emit(format!("mov.u32 {c_base}, 0;"));
    let l_p6 = k.label("p6");
    let l_p6_end = k.label("p6_end");
    let p_p6 = k.reg(PtxType::Pred);
    k.emit_label(&l_p6);
    k.emit(format!("setp.ge.u32 {p_p6}, {c_base}, 32;"));
    k.bra_if(p_p6, &l_p6_end);

    for pa in p_acc {
        k.emit(format!("mov.f32 {pa}, 0f00000000;"));
    }
    let qb_row0 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {qb_row0}, {c_base}, 9;"));
    k.emit(format!("add.u32 {qb_row0}, {qb_row0}, {dk_byte_off};"));
    k.emit(format!("add.u32 {qb_row0}, {qb_row0}, {q_smem};"));
    for g_idx in 0..4u32 {
        let g_off = g_idx * 16;
        for b in 0..4u32 {
            let s_off = b * 512 + g_off;
            k.emit(format!("ld.shared.v4.f32 {{{tk0}, {tk1}, {tk2}, {tk3}}}, [{qb_row0}+{s_off}];"));
            for (j, tkr) in [tk0, tk1, tk2, tk3].into_iter().enumerate() {
                let sr = s_reg[(g_idx as usize) * 4 + j];
                k.emit(format!("fma.rn.f32 {}, {sr}, {tkr}, {};", p_acc[b as usize], p_acc[b as usize]));
            }
        }
    }
    for (b, pa) in p_acc.into_iter().enumerate() {
        k.emit(format!("mov.b32 {sh_a}, {pa};"));
        k.emit(format!("shfl.sync.bfly.b32 {sh_b}, {sh_a}, 16, 31, -1;"));
        k.emit(format!("mov.b32 {sh_f}, {sh_b};"));
        k.emit(format!("add.f32 {pa}, {pa}, {sh_f};"));
        let r_sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {r_sp}, {wid}, 64, {dv_local};"));
        k.emit(format!("add.u32 {r_sp}, {r_sp}, {};", (b as u32) * 16));
        k.emit(format!("mad.lo.u32 {r_sp}, {r_sp}, 4, {red_smem};"));
        k.emit(format!("@{p_half0} st.shared.f32 [{r_sp}], {pa};"));
    }
    k.bar_sync();

    let l_p6_after_y = k.label("p6ay");
    k.bra_if_not(p_t64, &l_p6_after_y);
    {
        let b_loc = k.reg(PtxType::U32);
        let c_loc = k.reg(PtxType::U32);
        k.emit(format!("shr.u32 {b_loc}, {tid}, 4;"));
        k.emit(format!("add.u32 {c_loc}, {c_base}, {b_loc};"));
        let p_inc = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_inc}, {c_loc}, {chunk_len};"));
        k.bra_if_not(p_inc, &l_p6_after_y);

        let r_base = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {r_base}, {b_loc}, 16, {dv_local};"));
        k.emit(format!("mad.lo.u32 {r_base}, {r_base}, 4, {red_smem};"));
        let w0v = k.reg(PtxType::F32);
        let w1v = k.reg(PtxType::F32);
        let w2v = k.reg(PtxType::F32);
        let w3v = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {w0v}, [{r_base}+0];"));
        k.emit(format!("ld.shared.f32 {w1v}, [{r_base}+256];"));
        k.emit(format!("ld.shared.f32 {w2v}, [{r_base}+512];"));
        k.emit(format!("ld.shared.f32 {w3v}, [{r_base}+768];"));
        k.emit(format!("add.f32 {w0v}, {w0v}, {w1v};"));
        k.emit(format!("add.f32 {w2v}, {w2v}, {w3v};"));
        k.emit(format!("add.f32 {w0v}, {w0v}, {w2v};")); // (Q S_prev)[c_loc, dv]

        let eg_p = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {eg_p}, {c_loc}, 4, {expg_smem};"));
        let eg_v = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {eg_v}, [{eg_p}];"));
        let y_acc = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {y_acc}, {eg_v}, {w0v};"));

        let a_row_p = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {a_row_p}, {c_loc}, 7;")); // c_loc * 32 * 4
        k.emit(format!("add.u32 {a_row_p}, {a_row_p}, {ma_smem};"));
        let dj_sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {dj_sp}, {dv_local}, 4, {delta_smem};"));

        let yj = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {yj}, 0;"));
        let l_yj = k.label("yj");
        let l_yj_end = k.label("yj_end");
        let p_yj = k.reg(PtxType::Pred);
        let a_ij = k.reg(PtxType::F32);
        let d_j = k.reg(PtxType::F32);
        k.emit_label(&l_yj);
        k.emit(format!("setp.gt.u32 {p_yj}, {yj}, {c_loc};"));
        k.bra_if(p_yj, &l_yj_end);
        k.emit(format!("ld.shared.f32 {a_ij}, [{a_row_p}];"));
        k.emit(format!("ld.shared.f32 {d_j}, [{dj_sp}];"));
        k.emit(format!("fma.rn.f32 {y_acc}, {a_ij}, {d_j}, {y_acc};"));
        k.emit(format!("add.u32 {a_row_p}, {a_row_p}, 4;"));
        k.emit(format!("add.u32 {dj_sp}, {dj_sp}, 64;"));
        k.emit(format!("add.u32 {yj}, {yj}, 1;"));
        k.bra(&l_yj);
        k.emit_label(&l_yj_end);

        let t_abs = k.reg(PtxType::U32);
        let th_idx = k.reg(PtxType::U32);
        let yo_idx = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {t_abs}, {chunk_start}, {c_loc};"));
        k.emit(format!("mad.lo.u32 {th_idx}, {t_abs}, {v_heads}, {vh};"));
        k.emit(format!("mad.lo.u32 {yo_idx}, {th_idx}, 128, {dv};"));
        let yop = k.addr_add_u32_elem(out_y, yo_idx, 2);
        let y_bf = k.f32_to_bf16(y_acc);
        k.emit(format!("st.global.b16 [{yop}], {y_bf};"));
    }
    k.emit_label(&l_p6_after_y);
    k.bar_sync();

    k.emit(format!("add.u32 {c_base}, {c_base}, 4;"));
    k.bra(&l_p6);
    k.emit_label(&l_p6_end);

    // Phase 7: State Update:
    //   S_next = exp(G[31]) * S_prev + sum_{j=0..31} k_j * (exp(G[31] - G[j]) * Delta[j])^T
    let g_end = k.reg(PtxType::F32);
    let eg_end = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {g_end}, [{g_smem}+124];"));
    k.emit(format!("ld.shared.f32 {eg_end}, [{expg_smem}+124];"));
    for sr in s_reg {
        k.emit(format!("mul.f32 {sr}, {sr}, {eg_end};"));
    }
    // Pre-scale Delta_smem[c, dv_local] *= exp(G[31] - G[c]) (4 elements per thread).
    for step in 0..4u32 {
        let c_sc = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {c_sc}, {dk_group}, {};", step * 8));
        let gc_p = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {gc_p}, {c_sc}, 4, {g_smem};"));
        let gc_v = k.reg(PtxType::F32);
        let dg_v = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {gc_v}, [{gc_p}];"));
        k.emit(format!("sub.f32 {dg_v}, {g_end}, {gc_v};"));
        let sc_v = k.exp_f32(dg_v);
        let d_sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {d_sp}, {c_sc}, 16, {dv_local};"));
        k.emit(format!("mad.lo.u32 {d_sp}, {d_sp}, 4, {delta_smem};"));
        let d_v = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {d_v}, [{d_sp}];"));
        k.emit(format!("mul.f32 {d_v}, {d_v}, {sc_v};"));
        k.emit(format!("st.shared.f32 [{d_sp}], {d_v};"));
    }
    k.bar_sync();

    // Rank-32 outer product update into s_reg[0..16], unrolled by 2 tokens per iteration.
    let u_j = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {u_j}, 0;"));
    let k_up_p = k.reg(PtxType::U32);
    let d_up_p = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {k_up_p}, {k_smem}, {dk_byte_off};"));
    k.emit(format!("mad.lo.u32 {d_up_p}, {dv_local}, 4, {delta_smem};"));
    let l_p7 = k.label("p7");
    let l_p7_end = k.label("p7_end");
    let p_p7 = k.reg(PtxType::Pred);
    let dj0 = k.reg(PtxType::F32);
    let dj1 = k.reg(PtxType::F32);
    k.emit_label(&l_p7);
    k.emit(format!("setp.ge.u32 {p_p7}, {u_j}, {chunk_len};"));
    k.bra_if(p_p7, &l_p7_end);
    k.emit(format!("ld.shared.f32 {dj0}, [{d_up_p}+0];"));
    k.emit(format!("ld.shared.f32 {dj1}, [{d_up_p}+64];"));
    for g_idx in 0..4u32 {
        let g_off0 = g_idx * 16;
        let g_off1 = 512 + g_idx * 16;
        k.emit(format!("ld.shared.v4.f32 {{{tk0}, {tk1}, {tk2}, {tk3}}}, [{k_up_p}+{g_off0}];"));
        for (m, tkr) in [tk0, tk1, tk2, tk3].into_iter().enumerate() {
            let sr = s_reg[(g_idx as usize) * 4 + m];
            k.emit(format!("fma.rn.f32 {sr}, {tkr}, {dj0}, {sr};"));
        }
        k.emit(format!("ld.shared.v4.f32 {{{tk0}, {tk1}, {tk2}, {tk3}}}, [{k_up_p}+{g_off1}];"));
        for (m, tkr) in [tk0, tk1, tk2, tk3].into_iter().enumerate() {
            let sr = s_reg[(g_idx as usize) * 4 + m];
            k.emit(format!("fma.rn.f32 {sr}, {tkr}, {dj1}, {sr};"));
        }
    }
    k.emit(format!("add.u32 {k_up_p}, {k_up_p}, 1024;"));
    k.emit(format!("add.u32 {d_up_p}, {d_up_p}, 128;"));
    k.emit(format!("add.u32 {u_j}, {u_j}, 2;"));
    k.bra(&l_p7);
    k.emit_label(&l_p7_end);
    k.bar_sync();

    k.emit(format!("add.u32 {chunk_start}, {chunk_start}, 32;"));
    k.bra(&l_chunk);
    k.emit_label(&l_chunk_end);

    // Epilogue: store final state if write_in_place != 0.
    k.bra_if_not(p_wip, &l_done);
    if state_is_fp16 {
        let tmp_abs = k.reg(PtxType::F32);
        let new_scale = k.reg(PtxType::F32);
        let inv_scale = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {new_scale}, 0f00000000;"));
        for sr in s_reg {
            k.emit(format!("abs.f32 {tmp_abs}, {sr};"));
            k.emit(format!("max.f32 {new_scale}, {new_scale}, {tmp_abs};"));
        }
        k.emit(format!("div.rn.f32 {new_scale}, {new_scale}, 0f46fffe00;"));
        k.emit(format!("max.f32 {new_scale}, {new_scale}, 0f2b8cbccc;"));
        k.emit(format!("@{p_has_scale} st.global.f32 [{sc_base}], {new_scale};"));
        k.emit(format!("div.rn.f32 {inv_scale}, 0f3f800000, {new_scale};"));
        k.emit(format!("selp.f32 {inv_scale}, {inv_scale}, 0f3f800000, {p_has_scale};"));
        for (r, sr) in s_reg.into_iter().enumerate() {
            let byte_off = (r as u32) * row_stride;
            k.emit(format!("mul.f32 {tmp_f0}, {sr}, {inv_scale};"));
            k.emit(format!("cvt.rni.s32.f32 {tmp_s32}, {tmp_f0};"));
            k.emit(format!("min.s32 {tmp_s32}, {tmp_s32}, 32767;"));
            k.emit(format!("max.s32 {tmp_s32}, {tmp_s32}, -32767;"));
            k.emit(format!("st.global.s16 [{st_col}+{byte_off}], {tmp_s32};"));
        }
    } else {
        for (r, sr) in s_reg.into_iter().enumerate() {
            let byte_off = (r as u32) * row_stride;
            k.emit(format!("st.global.f32 [{st_col}+{byte_off}], {sr};"));
        }
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

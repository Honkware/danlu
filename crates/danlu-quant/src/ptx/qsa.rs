use super::builder::{PtxKernel, PtxModule, PtxReg, PtxTarget, PtxType};

pub fn build_qsa_module(target: PtxTarget) -> String {
    let mut m = PtxModule::new(target);

    m.add_kernel("qsa_qk_norm_rope_kv_append", emit_qsa_qk_norm_rope_kv_append);
    m.add_kernel("qsa_indexer_update_and_score", emit_qsa_indexer_update_and_score);
    m.add_kernel("qsa_indexer_top512", emit_qsa_indexer_top512);
    m.add_kernel("qsa_attention_splitk", emit_qsa_attention_splitk);
    m.add_kernel("qsa_attention_merge_sigmoid", emit_qsa_attention_merge_sigmoid);
    m.add_kernel("qsa_attention_prefill_tiled", emit_qsa_attention_prefill_tiled);

    m.finish()
}

/// De-interleaves `q_gate` `[T, n_q, 512]` into `Q [T, n_q, 256]` + `Gate [T, n_q, 256]`,
/// applies offset-RMSNorm (weights already +1.0f), partial NeoX RoPE on first `rotary_dim` (64),
/// appends K/V into cache (BF16 or IsoRotK8V8 int8+scale), appends `raw_ik_cache`, and
/// normalizes + RoPEs indexer query heads `iq [T, n_idx, 128]`.
/// Grid: `(n_q + n_kv + n_kv + n_idx + 1, t_count, 1)`, Block: `256`.
fn emit_qsa_qk_norm_rope_kv_append(k: &mut PtxKernel) {
    let q_gate = k.param_u64("q_gate");
    let k_in = k.param_u64("k_in");
    let v_in = k.param_u64("v_in");
    let iqk_in = k.param_u64("iqk_in");
    let q_norm = k.param_u64("q_norm");
    let k_norm = k.param_u64("k_norm");
    let iq_norm = k.param_u64("iq_norm");
    let rope_inv_freq = k.param_u64("rope_inv_freq");
    let out_q = k.param_u64("out_q");
    let out_gate = k.param_u64("out_gate");
    let kv_cache_k = k.param_u64("kv_cache_k");
    let kv_cache_v = k.param_u64("kv_cache_v");
    let kv_scale_k = k.param_u64("kv_scale_k");
    let kv_scale_v = k.param_u64("kv_scale_v");
    let out_iq = k.param_u64("out_iq");
    let raw_ik_cache = k.param_u64("raw_ik_cache");
    let scb_pos_ptr = k.param_u64("scb_pos_ptr");
    let t_count = k.param_u32("t_count");
    let start_pos = k.param_u32("start_pos");
    let n_q = k.param_u32("n_q");
    let n_kv = k.param_u32("n_kv");
    let n_idx = k.param_u32("n_idx");
    let rotary_dim = k.param_u32("rotary_dim");
    let kv_is_int8 = k.param_u32("kv_is_int8");
    let eps = k.param_u32("eps_bits");

    k.set_maxntid(256);
    // SMEM holds 256 f32 vector elements + 32 B warp reduction scratch = 1056 B.
    let smem = k.static_smem_u32(1056);
    let red_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {red_smem}, {smem}, 1024;"));

    let eps_f = k.reg(PtxType::F32);
    k.emit(format!("mov.b32 {eps_f}, {eps};"));

    let tid = k.tid_x();
    let blk = k.ctaid_x();
    let t_idx = k.ctaid_y();
    let lane = k.lane_id(tid);
    let wid = k.warp_id(tid);

    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    let l_done = k.label("done");
    k.bra_if(p_t, &l_done);

    let p_scb = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_scb}, {scb_pos_ptr}, 0;"));
    let base_pos = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {base_pos}, {start_pos};"));
    k.emit(format!("@{p_scb} ld.global.nc.u32 {base_pos}, [{scb_pos_ptr}];"));
    let pos = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {pos}, {base_pos}, {t_idx};"));

    let p_is_i8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_is_i8}, {kv_is_int8}, 0;"));
    let half_rot = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {half_rot}, {rotary_dim}, 1;"));

    // Task dispatch:
    // [0 .. n_q)                        -> Q + Gate head h
    // [n_q .. n_q + n_kv)               -> K head h
    // [n_q + n_kv .. n_q + 2*n_kv)      -> V append head h
    // [n_q + 2*n_kv .. n_q+2*n_kv+n_idx)-> IQ head h
    // last block                        -> raw_ik copy (dim 128)
    let cut_q = n_q;
    let cut_k = k.reg(PtxType::U32);
    let cut_v = k.reg(PtxType::U32);
    let cut_iq = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {cut_k}, {cut_q}, {n_kv};"));
    k.emit(format!("add.u32 {cut_v}, {cut_k}, {n_kv};"));
    k.emit(format!("add.u32 {cut_iq}, {cut_v}, {n_idx};"));

    let p_q = k.reg(PtxType::Pred);
    let p_k = k.reg(PtxType::Pred);
    let p_v = k.reg(PtxType::Pred);
    let p_iq = k.reg(PtxType::Pred);
    let p_ik = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_q}, {blk}, {cut_q};"));
    k.emit(format!("setp.lt.u32 {p_k}, {blk}, {cut_k};"));
    k.emit(format!("setp.lt.u32 {p_v}, {blk}, {cut_v};"));
    k.emit(format!("setp.lt.u32 {p_iq}, {blk}, {cut_iq};"));
    k.emit(format!("setp.eq.u32 {p_ik}, {blk}, {cut_iq};"));

    // Branch cleanly per plane (uniform across whole CTA!).
    let l_try_k = k.label("tk");
    let l_try_v = k.label("tv");
    let l_try_iq = k.label("tiq");
    let l_try_ik = k.label("tik");

    // 1) Q + Gate (head = blk, dim = 256).
    k.bra_if_not(p_q, &l_try_k);
    {
        let base_in = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {base_in}, {t_idx}, {n_q}, {blk};"));
        k.emit(format!("shl.b32 {base_in}, {base_in}, 9;")); // * 512
        let q_idx = k.reg(PtxType::U32);
        let g_idx = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {q_idx}, {base_in}, {tid};"));
        k.emit(format!("add.u32 {g_idx}, {q_idx}, 256;"));
        let qp = k.addr_add_u32_elem(q_gate, q_idx, 2);
        let gp = k.addr_add_u32_elem(q_gate, g_idx, 2);
        let qr = k.reg(PtxType::U16);
        let gr = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {qr}, [{qp}];"));
        k.emit(format!("ld.global.nc.u16 {gr}, [{gp}];"));

        let o_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {o_idx}, {t_idx}, {n_q}, {blk};"));
        k.emit(format!("mad.lo.u32 {o_idx}, {o_idx}, 256, {tid};"));
        let ogp = k.addr_add_u32_elem(out_gate, o_idx, 2);
        k.emit(format!("st.global.u16 [{ogp}], {gr};"));

        let qf = k.bf16_to_f32(qr);
        let np = k.addr_add_u32_elem(q_norm, tid, 4);
        let nf = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {nf}, [{np}];"));

        emit_cta_norm_and_neox_rope(
            k, qf, nf, eps_f, tid, lane, wid, smem, red_smem, pos, rotary_dim, half_rot,
            rope_inv_freq, 256,
        );
        let norm_rot = k.reg(PtxType::F32);
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {tid}, 4, {smem};"));
        k.emit(format!("ld.shared.f32 {norm_rot}, [{sp}];"));
        let oqp = k.addr_add_u32_elem(out_q, o_idx, 2);
        let qbf = k.f32_to_bf16(norm_rot);
        k.emit(format!("st.global.b16 [{oqp}], {qbf};"));
        k.bra(&l_done);
    }

    // 2) K norm + RoPE + append (head = blk - n_q, dim = 256).
    k.emit_label(&l_try_k);
    k.bra_if_not(p_k, &l_try_v);
    {
        let kh = k.reg(PtxType::U32);
        k.emit(format!("sub.u32 {kh}, {blk}, {cut_q};"));
        let in_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {in_idx}, {t_idx}, {n_kv}, {kh};"));
        k.emit(format!("mad.lo.u32 {in_idx}, {in_idx}, 256, {tid};"));
        let kp = k.addr_add_u32_elem(k_in, in_idx, 2);
        let kr = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {kr}, [{kp}];"));
        let kf = k.bf16_to_f32(kr);
        let np = k.addr_add_u32_elem(k_norm, tid, 4);
        let nf = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {nf}, [{np}];"));

        emit_cta_norm_and_neox_rope(
            k, kf, nf, eps_f, tid, lane, wid, smem, red_smem, pos, rotary_dim, half_rot,
            rope_inv_freq, 256,
        );
        let kval = k.reg(PtxType::F32);
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {tid}, 4, {smem};"));
        k.emit(format!("ld.shared.f32 {kval}, [{sp}];"));

        emit_kv_store(
            k, kval, pos, kh, n_kv, tid, lane, wid, smem, red_smem, p_is_i8, kv_cache_k,
            kv_scale_k,
        );
        k.bra(&l_done);
    }

    // 3) V append (head = blk - cut_k, dim = 256).
    k.emit_label(&l_try_v);
    k.bra_if_not(p_v, &l_try_iq);
    {
        let vh = k.reg(PtxType::U32);
        k.emit(format!("sub.u32 {vh}, {blk}, {cut_k};"));
        let in_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {in_idx}, {t_idx}, {n_kv}, {vh};"));
        k.emit(format!("mad.lo.u32 {in_idx}, {in_idx}, 256, {tid};"));
        let vp = k.addr_add_u32_elem(v_in, in_idx, 2);
        let vr = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {vr}, [{vp}];"));
        let vf = k.bf16_to_f32(vr);
        emit_kv_store(
            k, vf, pos, vh, n_kv, tid, lane, wid, smem, red_smem, p_is_i8, kv_cache_v,
            kv_scale_v,
        );
        k.bra(&l_done);
    }

    // 4) Indexer Q (head = blk - cut_v, dim = 128 -> active threads < 128).
    k.emit_label(&l_try_iq);
    k.bra_if_not(p_iq, &l_try_ik);
    {
        let p_128 = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_128}, {tid}, 128;"));
        let ih = k.reg(PtxType::U32);
        k.emit(format!("sub.u32 {ih}, {blk}, {cut_v};"));
        let stride_iqk = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {stride_iqk}, {n_idx}, 1;"));
        k.emit(format!("shl.b32 {stride_iqk}, {stride_iqk}, 7;")); // * 128
        let in_off = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {in_off}, {ih}, 128, {tid};"));
        let row_in = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {row_in}, {t_idx}, {stride_iqk}, {in_off};"));
        let ip = k.addr_add_u32_elem(iqk_in, row_in, 2);
        let ir = k.reg(PtxType::U16);
        k.emit(format!("mov.u16 {ir}, 0;"));
        k.emit(format!("@{p_128} ld.global.nc.u16 {ir}, [{ip}];"));
        let iv = k.bf16_to_f32(ir);
        let np = k.addr_add_u32_elem(iq_norm, tid, 4);
        let nf = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {nf}, 0f00000000;"));
        k.emit(format!("@{p_128} ld.global.nc.f32 {nf}, [{np}];"));

        emit_cta_norm_and_neox_rope(
            k, iv, nf, eps_f, tid, lane, wid, smem, red_smem, pos, rotary_dim, half_rot,
            rope_inv_freq, 128,
        );
        k.bra_if_not(p_128, &l_done);
        let out_v = k.reg(PtxType::F32);
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {tid}, 4, {smem};"));
        k.emit(format!("ld.shared.f32 {out_v}, [{sp}];"));
        let o_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {o_idx}, {t_idx}, {n_idx}, {ih};"));
        k.emit(format!("mad.lo.u32 {o_idx}, {o_idx}, 128, {tid};"));
        let op = k.addr_add_u32_elem(out_iq, o_idx, 2);
        let bf = k.f32_to_bf16(out_v);
        k.emit(format!("st.global.b16 [{op}], {bf};"));
        k.bra(&l_done);
    }

    // 5) Raw indexer K copy `[max_seq, 128]`.
    k.emit_label(&l_try_ik);
    k.bra_if_not(p_ik, &l_done);
    let p_128 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_128}, {tid}, 128;"));
    k.bra_if(p_128, &l_done);
    let stride_iqk = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {stride_iqk}, {n_idx}, 1;"));
    k.emit(format!("shl.b32 {stride_iqk}, {stride_iqk}, 7;"));
    let k_off = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {k_off}, {n_idx}, 7;"));
    let src_i = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {src_i}, {t_idx}, {stride_iqk}, {k_off};"));
    k.emit(format!("add.u32 {src_i}, {src_i}, {tid};"));
    let sp = k.addr_add_u32_elem(iqk_in, src_i, 2);
    let rv = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {rv}, [{sp}];"));
    let dst_i = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {dst_i}, {pos}, 128, {tid};"));
    let dp = k.addr_add_u32_elem(raw_ik_cache, dst_i, 2);
    k.emit(format!("st.global.u16 [{dp}], {rv};"));

    k.emit_label(&l_done);
    k.ret();
}

#[allow(clippy::too_many_arguments)]
fn emit_cta_norm_and_neox_rope(
    k: &mut PtxKernel,
    val: PtxReg,
    norm_w: PtxReg,
    eps_f: PtxReg,
    tid: PtxReg,
    lane: PtxReg,
    wid: PtxReg,
    smem: PtxReg,
    red_smem: PtxReg,
    pos: PtxReg,
    rotary_dim: PtxReg,
    half_rot: PtxReg,
    rope_inv_freq: PtxReg,
    dim: u32,
) {
    let p_active = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_active}, {tid}, {dim};"));
    let sq = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {sq}, {val}, {val};"));
    k.emit(format!("@!{p_active} mov.f32 {sq}, 0f00000000;"));
    let ws = k.warp_reduce_sum_f32(sq);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let wp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wp}, {wid}, 4, {red_smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{wp}], {ws};"));
    k.bar_sync();

    let p_w0 = k.reg(PtxType::Pred);
    let p_l8 = k.reg(PtxType::Pred);
    let p_act8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.emit(format!("setp.lt.u32 {p_l8}, {lane}, 8;"));
    k.emit(format!("and.pred {p_act8}, {p_w0}, {p_l8};"));
    let bv = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {bv}, 0f00000000;"));
    let lp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {lp}, {lane}, 4, {red_smem};"));
    k.emit(format!("@{p_act8} ld.shared.f32 {bv}, [{lp}];"));
    let tot = k.warp_reduce_sum_f32(bv);
    let inv = k.reg(PtxType::F32);
    let mean = k.reg(PtxType::F32);
    let var = k.reg(PtxType::F32);
    let dim_bits = format!("0f{:08x}", (dim as f32).to_bits());
    k.emit(format!("div.rn.f32 {mean}, {tot}, {dim_bits};"));
    k.emit(format!("add.f32 {var}, {mean}, {eps_f};"));
    k.emit(format!("rsqrt.approx.ftz.f32 {inv}, {var};"));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
    k.emit(format!("@{p_t0} st.shared.f32 [{red_smem}], {inv};"));
    k.bar_sync();

    let inv_b = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {inv_b}, [{red_smem}];"));
    let normed = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {normed}, {val}, {inv_b};"));
    k.emit(format!("mul.f32 {normed}, {normed}, {norm_w};"));
    let sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sp}, {tid}, 4, {smem};"));
    k.emit(format!("@{p_active} st.shared.f32 [{sp}], {normed};"));
    k.bar_sync();

    // NeoX RoPE on dims [0 .. rotary_dim): pairs (i, i + half_rot).
    let p_rot = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_rot}, {tid}, {half_rot};"));
    let l_after = k.label("arope");
    k.bra_if_not(p_rot, &l_after);

    let p_pair = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {p_pair}, {tid}, {half_rot};"));
    let sp_hi = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sp_hi}, {p_pair}, 4, {smem};"));
    let x0 = k.reg(PtxType::F32);
    let x1 = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {x0}, [{sp}];"));
    k.emit(format!("ld.shared.f32 {x1}, [{sp_hi}];"));

    let fp = k.addr_add_u32_elem(rope_inv_freq, tid, 4);
    let invf = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {invf}, [{fp}];"));
    let pos_f = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {pos_f}, {pos};"));
    let ang = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {ang}, {pos_f}, {invf};"));
    let cs = k.reg(PtxType::F32);
    let sn = k.reg(PtxType::F32);
    k.emit(format!("cos.approx.ftz.f32 {cs}, {ang};"));
    k.emit(format!("sin.approx.ftz.f32 {sn}, {ang};"));

    let y0 = k.reg(PtxType::F32);
    let y1 = k.reg(PtxType::F32);
    let n_x1_s = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {n_x1_s}, {x1}, {sn};"));
    k.emit(format!("mul.f32 {y0}, {x0}, {cs};"));
    k.emit(format!("sub.f32 {y0}, {y0}, {n_x1_s};"));
    k.emit(format!("mul.f32 {y1}, {x1}, {cs};"));
    k.emit(format!("fma.rn.f32 {y1}, {x0}, {sn}, {y1};"));
    k.emit(format!("st.shared.f32 [{sp}], {y0};"));
    k.emit(format!("st.shared.f32 [{sp_hi}], {y1};"));

    k.emit_label(&l_after);
    k.bar_sync();
    let _ = rotary_dim;
}

#[allow(clippy::too_many_arguments)]
fn emit_kv_store(
    k: &mut PtxKernel,
    val: PtxReg,
    pos: PtxReg,
    head: PtxReg,
    n_kv: PtxReg,
    tid: PtxReg,
    lane: PtxReg,
    wid: PtxReg,
    _smem: PtxReg,
    red_smem: PtxReg,
    p_is_i8: PtxReg,
    kv_cache: PtxReg,
    kv_scale: PtxReg,
) {
    let idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {idx}, {pos}, {n_kv}, {head};"));
    let el = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {el}, {idx}, 256, {tid};"));

    let l_i8 = k.label("kvi8");
    let l_done = k.label("kvd");
    k.bra_if(p_is_i8, &l_i8);
    let dst_bf = k.addr_add_u32_elem(kv_cache, el, 2);
    let bf = k.f32_to_bf16(val);
    k.emit(format!("st.global.b16 [{dst_bf}], {bf};"));
    k.bra(&l_done);

    k.emit_label(&l_i8);
    let av = k.reg(PtxType::F32);
    k.emit(format!("abs.f32 {av}, {val};"));
    let wm = k.warp_reduce_max_f32(av);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let wp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wp}, {wid}, 4, {red_smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{wp}], {wm};"));
    k.bar_sync();

    let p_w0 = k.reg(PtxType::Pred);
    let p_l8 = k.reg(PtxType::Pred);
    let p_act = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.emit(format!("setp.lt.u32 {p_l8}, {lane}, 8;"));
    k.emit(format!("and.pred {p_act}, {p_w0}, {p_l8};"));
    let mv = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {mv}, 0f00000000;"));
    let lp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {lp}, {lane}, 4, {red_smem};"));
    k.emit(format!("@{p_act} ld.shared.f32 {mv}, [{lp}];"));
    let mmax = k.warp_reduce_max_f32(mv);
    let scale = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {scale}, {mmax}, 0f42fe0000;")); // / 127.0
    k.emit(format!("max.f32 {scale}, {scale}, 0f358637bd;"));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
    let sc_p = k.addr_add_u32_elem(kv_scale, idx, 4);
    k.emit(format!("@{p_t0} st.global.f32 [{sc_p}], {scale};"));
    k.emit(format!("@{p_t0} st.shared.f32 [{red_smem}], {scale};"));
    k.bar_sync();

    let sc_b = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {sc_b}, [{red_smem}];"));
    let qf = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {qf}, {val}, {sc_b};"));
    k.emit(format!("min.f32 {qf}, {qf}, 0f42fe0000;"));
    k.emit(format!("max.f32 {qf}, {qf}, 0fc2fe0000;"));
    let qi = k.reg(PtxType::S32);
    k.emit(format!("cvt.rni.s32.f32 {qi}, {qf};"));
    let dst_i8 = k.addr_add_u32_elem(kv_cache, el, 1);
    k.emit(format!("st.global.s8 [{dst_i8}], {qi};"));
    k.emit_label(&l_done);
}

/// 1) Computes pooled normalized+RoPEd block keys `k_bar[b, 128]` for blocks in `[prev_blocks .. num_blocks)`.
/// 2) Scores all blocks `b in [0 .. num_blocks)` for each token `t in 0..t_count`:
///    `score[t, b] = sum_{h=0..n_idx} relu(dot(iq[t, h], k_bar[b])) * 0.088388348`.
///
/// Grid: `(ceil(max(num_blocks, 1) / 4), t_count, 1)`, Block: `128` (4 warps; 1 warp/block).
fn emit_qsa_indexer_update_and_score(k: &mut PtxKernel) {
    let raw_ik = k.param_u64("raw_ik");
    let k_ln_p1 = k.param_u64("k_ln_p1");
    let rope_inv_freq = k.param_u64("rope_inv_freq");
    let pooled_k = k.param_u64("pooled_k");
    let iq = k.param_u64("iq");
    let out_scores = k.param_u64("out_scores");
    let scb_pos_ptr = k.param_u64("scb_pos_ptr");
    let t_count = k.param_u32("t_count");
    let start_pos = k.param_u32("start_pos");
    let n_idx = k.param_u32("n_idx");
    let rotary_dim = k.param_u32("rotary_dim");
    let max_blocks = k.param_u32("max_blocks");
    let eps_bits = k.param_u32("eps_bits");

    k.set_maxntid(128);
    // SMEM holds 4 warps * 128 f32 pooled keys + warp reduce = 2112 B.
    let smem = k.static_smem_u32(2112);
    let red_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {red_smem}, {smem}, 2048;"));

    let eps_f = k.reg(PtxType::F32);
    k.emit(format!("mov.b32 {eps_f}, {eps_bits};"));

    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let t_idx = k.ctaid_y();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    let l_done = k.label("done");
    k.bra_if(p_t, &l_done);

    let p_scb = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_scb}, {scb_pos_ptr}, 0;"));
    let base_pos = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {base_pos}, {start_pos};"));
    k.emit(format!("@{p_scb} ld.global.nc.u32 {base_pos}, [{scb_pos_ptr}];"));
    let end_len = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {end_len}, {base_pos}, {t_idx};"));
    k.emit(format!("add.u32 {end_len}, {end_len}, 1;"));
    let num_blocks = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {num_blocks}, {end_len}, 2;"));

    // Skip all scoring when <= 512 blocks (entire history fits densely inside 2048 + 3 budget).
    let p_dense = k.reg(PtxType::Pred);
    k.emit(format!("setp.le.u32 {p_dense}, {num_blocks}, 512;"));
    k.bra_if(p_dense, &l_done);

    let half_rot = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {half_rot}, {rotary_dim}, 1;"));

    // Thread lane (0..31) in warp `wid` processes block `b` over 4 elements `[0..4)` * 32 = 128 dims!
    let b = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {b}, {cid}, 4, {wid};"));
    let p_b = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_b}, {b}, {num_blocks};"));
    k.bra_if(p_b, &l_done);

    let b_pos = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {b_pos}, {b}, 2;"));
    let prev_blocks = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {prev_blocks}, {base_pos}, 2;"));
    let p_need_pool = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_need_pool}, {b}, {prev_blocks};"));

    let w_smem = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {w_smem}, {wid}, 512, {smem};"));

    // Update pooled_k[b] if block b just closed in this step (`b >= prev_blocks`).
    let l_after_pool = k.label("apool");
    k.bra_if_not(p_need_pool, &l_after_pool);
    {
        let mut mean4 = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
        let mut sq = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {sq}, 0f00000000;"));
        for chunk in 0..4u32 {
            let d = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {d}, {lane}, {};", chunk * 32));
            let acc = k.reg(PtxType::F32);
            k.emit(format!("mov.f32 {acc}, 0f00000000;"));
            for sub in 0..4u32 {
                let row = k.reg(PtxType::U32);
                k.emit(format!("add.u32 {row}, {b_pos}, {sub};"));
                let idx = k.reg(PtxType::U32);
                k.emit(format!("mad.lo.u32 {idx}, {row}, 128, {d};"));
                let rp = k.addr_add_u32_elem(raw_ik, idx, 2);
                let rv = k.reg(PtxType::U16);
                k.emit(format!("ld.global.nc.u16 {rv}, [{rp}];"));
                let rf = k.bf16_to_f32(rv);
                k.emit(format!("add.f32 {acc}, {acc}, {rf};"));
            }
            k.emit(format!("mul.f32 {acc}, {acc}, 0f3e800000;")); // * 0.25
            mean4[chunk as usize] = acc;
            k.emit(format!("fma.rn.f32 {sq}, {acc}, {acc}, {sq};"));
        }
        sq = k.warp_reduce_sum_f32(sq);
        let mean_sq = k.reg(PtxType::F32);
        let var = k.reg(PtxType::F32);
        let inv = k.reg(PtxType::F32);
        k.emit(format!("div.rn.f32 {mean_sq}, {sq}, 0f43000000;"));
        k.emit(format!("add.f32 {var}, {mean_sq}, {eps_f};"));
        k.emit(format!("rsqrt.approx.ftz.f32 {inv}, {var};"));

        for chunk in 0..4u32 {
            let d = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {d}, {lane}, {};", chunk * 32));
            let np = k.addr_add_u32_elem(k_ln_p1, d, 4);
            let nw = k.reg(PtxType::F32);
            k.emit(format!("ld.global.nc.f32 {nw}, [{np}];"));
            let val = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {val}, {}, {inv};", mean4[chunk as usize]));
            k.emit(format!("mul.f32 {val}, {val}, {nw};"));
            let sp = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {sp}, {d}, 4, {w_smem};"));
            k.emit(format!("st.shared.f32 [{sp}], {val};"));
        }
        k.emit("bar.warp.sync -1;");
        // NeoX RoPE on pooled block key for dims 0..rotary_dim using lane < 32 == pair idx!
        let p_rot = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_rot}, {lane}, {half_rot};"));
        let l_rskip = k.label("prsk");
        k.bra_if_not(p_rot, &l_rskip);
        let sp0 = k.reg(PtxType::U32);
        let sp1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp0}, {lane}, 4, {w_smem};"));
        let hi_d = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {hi_d}, {lane}, {half_rot};"));
        k.emit(format!("mad.lo.u32 {sp1}, {hi_d}, 4, {w_smem};"));
        let x0 = k.reg(PtxType::F32);
        let x1 = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {x0}, [{sp0}];"));
        k.emit(format!("ld.shared.f32 {x1}, [{sp1}];"));
        let fp = k.addr_add_u32_elem(rope_inv_freq, lane, 4);
        let invf = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {invf}, [{fp}];"));
        let bf_pos = k.reg(PtxType::F32);
        k.emit(format!("cvt.rn.f32.u32 {bf_pos}, {b_pos};"));
        let ang = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {ang}, {bf_pos}, {invf};"));
        let cs = k.reg(PtxType::F32);
        let sn = k.reg(PtxType::F32);
        k.emit(format!("cos.approx.ftz.f32 {cs}, {ang};"));
        k.emit(format!("sin.approx.ftz.f32 {sn}, {ang};"));
        let y0 = k.reg(PtxType::F32);
        let y1 = k.reg(PtxType::F32);
        let nx1 = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {nx1}, {x1}, {sn};"));
        k.emit(format!("mul.f32 {y0}, {x0}, {cs};"));
        k.emit(format!("sub.f32 {y0}, {y0}, {nx1};"));
        k.emit(format!("mul.f32 {y1}, {x1}, {cs};"));
        k.emit(format!("fma.rn.f32 {y1}, {x0}, {sn}, {y1};"));
        k.emit(format!("st.shared.f32 [{sp0}], {y0};"));
        k.emit(format!("st.shared.f32 [{sp1}], {y1};"));
        k.emit_label(&l_rskip);
        k.emit("bar.warp.sync -1;");

        for chunk in 0..4u32 {
            let d = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {d}, {lane}, {};", chunk * 32));
            let sp = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {sp}, {d}, 4, {w_smem};"));
            let kv = k.reg(PtxType::F32);
            k.emit(format!("ld.shared.f32 {kv}, [{sp}];"));
            let oidx = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {oidx}, {b}, 128, {d};"));
            let op = k.addr_add_u32_elem(pooled_k, oidx, 2);
            let kbf = k.f32_to_bf16(kv);
            k.emit(format!("st.global.b16 [{op}], {kbf};"));
        }
        k.emit_label(&l_after_pool);
    }

    // Read pooled_k[b, 0..128] into 4 registers k0..k3 per lane and score all `n_idx` heads!
    let mut k_chunk = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for c in 0..4u32 {
        let d = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {d}, {lane}, {};", c * 32));
        let kidx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {kidx}, {b}, 128, {d};"));
        let kp = k.addr_add_u32_elem(pooled_k, kidx, 2);
        let kr = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {kr}, [{kp}];"));
        k_chunk[c as usize] = k.bf16_to_f32(kr);
    }

    let score = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {score}, 0f00000000;"));
    let h = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {h}, 0;"));
    let l_h = k.label("h");
    let l_h_end = k.label("h_end");
    let p_h = k.reg(PtxType::Pred);
    k.emit_label(&l_h);
    k.emit(format!("setp.ge.u32 {p_h}, {h}, {n_idx};"));
    k.bra_if(p_h, &l_h_end);

    let q_row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {q_row}, {t_idx}, {n_idx}, {h};"));
    let dot = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {dot}, 0f00000000;"));
    for c in 0..4u32 {
        let d = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {d}, {lane}, {};", c * 32));
        let qidx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {qidx}, {q_row}, 128, {d};"));
        let qp = k.addr_add_u32_elem(iq, qidx, 2);
        let qr = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {qr}, [{qp}];"));
        let qf = k.bf16_to_f32(qr);
        k.emit(format!("fma.rn.f32 {dot}, {qf}, {}, {dot};", k_chunk[c as usize]));
    }
    let wdot = k.warp_reduce_sum_f32(dot);
    let relu = k.reg(PtxType::F32);
    k.emit(format!("max.f32 {relu}, {wdot}, 0f00000000;"));
    k.emit(format!("add.f32 {score}, {score}, {relu};"));
    k.emit(format!("add.u32 {h}, {h}, 1;"));
    k.bra(&l_h);
    k.emit_label(&l_h_end);

    k.emit(format!("mul.f32 {score}, {score}, 0f3db504f3;")); // / sqrt(128)
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let o_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {o_idx}, {t_idx}, {max_blocks}, {b};"));
    let sp = k.addr_add_u32_elem(out_scores, o_idx, 4);
    k.emit(format!("@{p_l0} st.global.f32 [{sp}], {score};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Deterministic O(N) CTA radix selection of top-512 block indices (lower block index breaks exact score ties!).
/// Writes selected block IDs into `out_sel [T, 512]` and sets `out_count [T] = min(num_blocks, 512)`.
/// Grid: `(t_count, 1, 1)`, Block: `256`.
fn emit_qsa_indexer_top512(k: &mut PtxKernel) {
    let scores = k.param_u64("scores");
    let out_sel = k.param_u64("out_sel");
    let out_count = k.param_u64("out_count");
    let scb_pos_ptr = k.param_u64("scb_pos_ptr");
    let t_count = k.param_u32("t_count");
    let start_pos = k.param_u32("start_pos");
    let max_blocks = k.param_u32("max_blocks");

    k.set_maxntid(256);
    // SMEM: bins[16] u32 (64 B) + prefix[16] (64 B) + warp_bins[8*16] (512 B) + write_cnt (4 B) = 644 B.
    let smem = k.static_smem_u32(704);
    let prefix_smem = k.reg(PtxType::U32);
    let wb_smem = k.reg(PtxType::U32);
    let cnt_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {prefix_smem}, {smem}, 64;"));
    k.emit(format!("add.u32 {wb_smem}, {smem}, 128;"));
    k.emit(format!("add.u32 {cnt_smem}, {smem}, 640;"));

    let tid = k.tid_x();
    let t_idx = k.ctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    let l_done = k.label("done");
    k.bra_if(p_t, &l_done);

    let p_scb = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_scb}, {scb_pos_ptr}, 0;"));
    let base_pos = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {base_pos}, {start_pos};"));
    k.emit(format!("@{p_scb} ld.global.nc.u32 {base_pos}, [{scb_pos_ptr}];"));
    let end_len = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {end_len}, {base_pos}, {t_idx};"));
    k.emit(format!("add.u32 {end_len}, {end_len}, 1;"));
    let num_blocks = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {num_blocks}, {end_len}, 2;"));

    let sel_row = k.reg(PtxType::U64);
    let sel_off = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {sel_off}, {t_idx}, 2048;")); // 512 * 4
    k.emit(format!("add.u64 {sel_row}, {out_sel}, {sel_off};"));

    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));

    // Fast path: if num_blocks <= 512, write 0..num_blocks directly.
    let p_dense = k.reg(PtxType::Pred);
    let l_radix = k.label("radix");
    k.emit(format!("setp.le.u32 {p_dense}, {num_blocks}, 512;"));
    k.bra_if_not(p_dense, &l_radix);
    let c_p = k.addr_add_u32_elem(out_count, t_idx, 4);
    k.emit(format!("@{p_t0} st.global.u32 [{c_p}], {num_blocks};"));
    for iter in 0..2u32 {
        let b = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {b}, {tid}, {};", iter * 256));
        let p_in = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_in}, {b}, {num_blocks};"));
        let dp = k.addr_add_u32_elem(sel_row, b, 4);
        k.emit(format!("@{p_in} st.global.u32 [{dp}], {b};"));
    }
    k.bra(&l_done);

    // Non-negative scores -> float32 bits sort identically to u32!
    // Use 8 passes of 4-bit MSB radix descending count to find exact 512th key `thresh`.
    k.emit_label(&l_radix);
    let sc_row = k.reg(PtxType::U64);
    let sc_off = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {sc_off}, {t_idx}, {max_blocks};"));
    k.emit(format!("shl.b64 {sc_off}, {sc_off}, 2;"));
    k.emit(format!("add.u64 {sc_row}, {scores}, {sc_off};"));

    let prefix_val = k.reg(PtxType::U32);
    let rem_k = k.reg(PtxType::U32);
    let shift = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {prefix_val}, 0;"));
    k.emit(format!("mov.u32 {rem_k}, 512;"));
    k.emit(format!("mov.u32 {shift}, 28;"));

    let l_pass = k.label("rp");
    let l_pass_end = k.label("rp_end");
    k.emit_label(&l_pass);

    // Zero warp bins (`wid * 16 + lane` for lane < 16).
    let p_l16 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_l16}, {lane}, 16;"));
    let wb_p = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wb_p}, {wid}, 16, {lane};"));
    k.emit(format!("mad.lo.u32 {wb_p}, {wb_p}, 4, {wb_smem};"));
    k.emit(format!("@{p_l16} st.shared.u32 [{wb_p}], 0;"));
    let p_16 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_16}, {tid}, 16;"));
    let zp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {zp}, {tid}, 4, {smem};"));
    k.emit(format!("@{p_16} st.shared.u32 [{zp}], 0;"));
    k.bar_sync();

    let upper_shift = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {upper_shift}, {shift}, 4;"));
    let b = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {b}, {tid};"));
    let l_scan = k.label("scan");
    let l_scan_end = k.label("scan_end");
    let p_sc = k.reg(PtxType::Pred);
    k.emit_label(&l_scan);
    k.emit(format!("setp.ge.u32 {p_sc}, {b}, {num_blocks};"));
    k.bra_if(p_sc, &l_scan_end);
    let sp = k.addr_add_u32_elem(sc_row, b, 4);
    let key = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {key}, [{sp}];"));
    let up = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {up}, {key}, {upper_shift};"));
    let p_match = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_match}, {up}, {prefix_val};"));
    let p_s0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_s0}, {shift}, 28;"));
    k.emit(format!("@{p_s0} setp.eq.u32 {p_match}, 1, 1;"));
    let nib = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {nib}, {key}, {shift};"));
    k.emit(format!("and.b32 {nib}, {nib}, 15;"));
    let bin_addr = k.reg(PtxType::U32);
    let bin_sink = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {bin_addr}, {nib}, 4, {smem};"));
    k.emit(format!("@{p_match} atom.shared.add.u32 {bin_sink}, [{bin_addr}], 1;"));
    k.emit(format!("add.u32 {b}, {b}, 256;"));
    k.bra(&l_scan);
    k.emit_label(&l_scan_end);
    k.bar_sync();

    // Thread 0 picks winning nibble descending from 15 down to 0.
    let l_after_pick = k.label("apick");
    k.bra_if_not(p_t0, &l_after_pick);
    let nb = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {nb}, 15;"));
    let cur_rem = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {cur_rem}, {rem_k};"));
    let l_nb = k.label("nb");
    let l_nb_done = k.label("nb_done");
    k.emit_label(&l_nb);
    let bp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {bp}, {nb}, 4, {smem};"));
    let bcnt = k.reg(PtxType::U32);
    k.emit(format!("ld.shared.u32 {bcnt}, [{bp}];"));
    let p_take = k.reg(PtxType::Pred);
    k.emit(format!("setp.gt.u32 {p_take}, {cur_rem}, {bcnt};"));
    k.bra_if_not(p_take, &l_nb_done);
    k.emit(format!("sub.u32 {cur_rem}, {cur_rem}, {bcnt};"));
    let p_znb = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_znb}, {nb}, 0;"));
    k.bra_if(p_znb, &l_nb_done);
    k.emit(format!("sub.u32 {nb}, {nb}, 1;"));
    k.bra(&l_nb);
    k.emit_label(&l_nb_done);
    let next_pre = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {next_pre}, {prefix_val}, 4;"));
    k.emit(format!("or.b32 {next_pre}, {next_pre}, {nb};"));
    k.emit(format!("st.shared.u32 [{prefix_smem}], {next_pre};"));
    k.emit(format!("st.shared.u32 [{prefix_smem}+4], {cur_rem};"));
    k.emit_label(&l_after_pick);
    k.bar_sync();

    k.emit(format!("ld.shared.u32 {prefix_val}, [{prefix_smem}];"));
    k.emit(format!("ld.shared.u32 {rem_k}, [{prefix_smem}+4];"));
    let p_s_end = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_s_end}, {shift}, 0;"));
    k.bra_if(p_s_end, &l_pass_end);
    k.emit(format!("sub.u32 {shift}, {shift}, 4;"));
    k.bra(&l_pass);
    k.emit_label(&l_pass_end);

    // Emit all b with key > thresh (= prefix_val), then fill ties (key == thresh) up to 512.
    let thresh = prefix_val;
    k.emit(format!("@{p_t0} st.shared.u32 [{cnt_smem}], 0;"));
    k.bar_sync();

    k.emit(format!("mov.u32 {b}, {tid};"));
    let l_gt = k.label("gt");
    let l_gt_end = k.label("gt_end");
    let p_gt = k.reg(PtxType::Pred);
    k.emit_label(&l_gt);
    k.emit(format!("setp.ge.u32 {p_gt}, {b}, {num_blocks};"));
    k.bra_if(p_gt, &l_gt_end);
    let sp = k.addr_add_u32_elem(sc_row, b, 4);
    let key = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {key}, [{sp}];"));
    let p_strict = k.reg(PtxType::Pred);
    k.emit(format!("setp.gt.u32 {p_strict}, {key}, {thresh};"));
    let l_skip_w = k.label("skgt");
    k.bra_if_not(p_strict, &l_skip_w);
    let slot = k.reg(PtxType::U32);
    k.emit(format!("atom.shared.add.u32 {slot}, [{cnt_smem}], 1;"));
    let p_ok = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_ok}, {slot}, 512;"));
    let dp = k.addr_add_u32_elem(sel_row, slot, 4);
    k.emit(format!("@{p_ok} st.global.u32 [{dp}], {b};"));
    k.emit_label(&l_skip_w);
    k.emit(format!("add.u32 {b}, {b}, 256;"));
    k.bra(&l_gt);
    k.emit_label(&l_gt_end);
    k.bar_sync();

    // Thread 0 walks ties deterministically in ascending block order `0..num_blocks` to guarantee exact tie-break!
    let l_done_tie = k.label("dtie");
    k.bra_if_not(p_t0, &l_done_tie);
    let cur_cnt = k.reg(PtxType::U32);
    k.emit(format!("ld.shared.u32 {cur_cnt}, [{cnt_smem}];"));
    k.emit(format!("mov.u32 {b}, 0;"));
    let l_tie = k.label("tie");
    let p_tloop = k.reg(PtxType::Pred);
    let p_full = k.reg(PtxType::Pred);
    k.emit_label(&l_tie);
    k.emit(format!("setp.ge.u32 {p_full}, {cur_cnt}, 512;"));
    k.bra_if(p_full, &l_done_tie);
    k.emit(format!("setp.ge.u32 {p_tloop}, {b}, {num_blocks};"));
    k.bra_if(p_tloop, &l_done_tie);
    let sp = k.addr_add_u32_elem(sc_row, b, 4);
    let key = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {key}, [{sp}];"));
    let p_eq = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_eq}, {key}, {thresh};"));
    let dp = k.addr_add_u32_elem(sel_row, cur_cnt, 4);
    k.emit(format!("@{p_eq} st.global.u32 [{dp}], {b};"));
    let nxt_cnt = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {nxt_cnt}, {cur_cnt}, 1;"));
    k.emit(format!("selp.u32 {cur_cnt}, {nxt_cnt}, {cur_cnt}, {p_eq};"));
    k.emit(format!("add.u32 {b}, {b}, 1;"));
    k.bra(&l_tie);

    k.emit_label(&l_done_tie);
    let c_p = k.addr_add_u32_elem(out_count, t_idx, 4);
    k.emit(format!("@{p_t0} st.global.u32 [{c_p}], 512;"));

    k.emit_label(&l_done);
    k.ret();
}

/// Split-K QSA sparse GQA attention:
/// One CTA per `(split, q_head, t_idx)`, 256 threads (1 thread per head_dim d in 0..256!).
/// Iterates over visible KV keys (all [0..=pos] when blocks <= 512, else selected blocks * 4 + tail),
/// computing Q.K across the 256 threads via shared-memory warp reduction and maintaining exact
/// online softmax `(m, l, acc_d)` per dimension in registers!
/// Writes partial `(out_o [t, q_head, split, 256] f32, out_m [t, q_head, split] f32, out_l [t, q_head, split] f32)`.
fn emit_qsa_attention_splitk(k: &mut PtxKernel) {
    let q = k.param_u64("q");
    let kv_k = k.param_u64("kv_k");
    let kv_v = k.param_u64("kv_v");
    let kv_scale_k = k.param_u64("kv_scale_k");
    let kv_scale_v = k.param_u64("kv_scale_v");
    let sel_blocks = k.param_u64("sel_blocks");
    let sel_counts = k.param_u64("sel_counts");
    let out_o = k.param_u64("out_o");
    let out_m = k.param_u64("out_m");
    let out_l = k.param_u64("out_l");
    let scb_pos_ptr = k.param_u64("scb_pos_ptr");
    let t_count = k.param_u32("t_count");
    let start_pos = k.param_u32("start_pos");
    let n_q = k.param_u32("n_q");
    let n_kv = k.param_u32("n_kv");
    let num_splits = k.param_u32("num_splits");
    let kv_is_int8 = k.param_u32("kv_is_int8");
    let attn_scale = k.param_f32("attn_scale");

    k.set_maxntid(256);
    let smem = k.static_smem_u32(64); // 8 warps * 4 B + broadcast m/l/dot
    let tid = k.tid_x();
    let split = k.ctaid_x();
    let qh = k.ctaid_y();
    let t_idx = k.ctaid_z();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let p_bad = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_bad}, {t_idx}, {t_count};"));
    k.bra_if(p_bad, &l_done);

    let p_scb = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_scb}, {scb_pos_ptr}, 0;"));
    let base_pos = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {base_pos}, {start_pos};"));
    k.emit(format!("@{p_scb} ld.global.nc.u32 {base_pos}, [{scb_pos_ptr}];"));
    let pos_t = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {pos_t}, {base_pos}, {t_idx};"));
    let seq_len = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {seq_len}, {pos_t}, 1;"));
    let total_blocks = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {total_blocks}, {seq_len}, 2;"));
    let tail_start = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {tail_start}, {total_blocks}, 2;"));
    let tail_len = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {tail_len}, {seq_len}, {tail_start};"));

    let q_per_kv = k.reg(PtxType::U32);
    let kvh = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {q_per_kv}, {n_q}, {n_kv};"));
    k.emit(format!("div.u32 {kvh}, {qh}, {q_per_kv};"));

    let q_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {q_off}, {t_idx}, {n_q}, {qh};"));
    k.emit(format!("mad.lo.u32 {q_off}, {q_off}, 256, {tid};"));
    let qp = k.addr_add_u32_elem(q, q_off, 2);
    let qr = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {qr}, [{qp}];"));
    let q_f = k.bf16_to_f32(qr);

    let p_i8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_i8}, {kv_is_int8}, 0;"));
    let p_sparse = k.reg(PtxType::Pred);
    k.emit(format!("setp.gt.u32 {p_sparse}, {total_blocks}, 512;"));

    let sel_cnt = k.reg(PtxType::U32);
    let scp = k.addr_add_u32_elem(sel_counts, t_idx, 4);
    k.emit(format!("mov.u32 {sel_cnt}, {total_blocks};"));
    k.emit(format!("@{p_sparse} ld.global.nc.u32 {sel_cnt}, [{scp}];"));
    let block_tokens = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {block_tokens}, {sel_cnt}, 2;"));
    let n_vis = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {n_vis}, {block_tokens}, {tail_len};"));

    let sel_row = k.reg(PtxType::U64);
    let sel_r_off = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {sel_r_off}, {t_idx}, 2048;"));
    k.emit(format!("add.u64 {sel_row}, {sel_blocks}, {sel_r_off};"));

    let m_cur = k.reg(PtxType::F32);
    let l_cur = k.reg(PtxType::F32);
    let o_acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {m_cur}, 0fff800000;")); // -inf
    k.emit(format!("mov.f32 {l_cur}, 0f00000000;"));
    k.emit(format!("mov.f32 {o_acc}, 0f00000000;"));

    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
    let p_w0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    let p_l8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_l8}, {lane}, 8;"));
    let p_act8 = k.reg(PtxType::Pred);
    k.emit(format!("and.pred {p_act8}, {p_w0}, {p_l8};"));

    let vis = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {vis}, {split};"));
    let l_kv = k.label("kv");
    let l_kv_end = k.label("kv_end");
    let p_kv = k.reg(PtxType::Pred);
    k.emit_label(&l_kv);
    k.emit(format!("setp.ge.u32 {p_kv}, {vis}, {n_vis};"));
    k.bra_if(p_kv, &l_kv_end);

    // Resolve logical visible index -> physical kv_pos.
    let p_in_tail = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_in_tail}, {vis}, {block_tokens};"));
    let tail_off = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {tail_off}, {vis}, {block_tokens};"));
    let kv_tail = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {kv_tail}, {tail_start}, {tail_off};"));

    let blk_i = k.reg(PtxType::U32);
    let sub_i = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {blk_i}, {vis}, 2;"));
    k.emit(format!("and.b32 {sub_i}, {vis}, 3;"));
    let phys_blk = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {phys_blk}, {blk_i};"));
    let sbp = k.addr_add_u32_elem(sel_row, blk_i, 4);
    let p_read_sb = k.reg(PtxType::Pred);
    let p_not_tail = k.reg(PtxType::Pred);
    k.emit(format!("not.pred {p_not_tail}, {p_in_tail};"));
    k.emit(format!("and.pred {p_read_sb}, {p_sparse}, {p_not_tail};"));
    k.emit(format!("@{p_read_sb} ld.global.nc.u32 {phys_blk}, [{sbp}];"));
    let kv_blk_pos = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {kv_blk_pos}, {phys_blk}, 4, {sub_i};"));
    let kv_pos = k.reg(PtxType::U32);
    k.emit(format!("selp.u32 {kv_pos}, {kv_tail}, {kv_blk_pos}, {p_in_tail};"));

    // Load k[kv_pos, kvh, tid] & v[kv_pos, kvh, tid] in BF16 or scaled INT8.
    let kv_head_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {kv_head_idx}, {kv_pos}, {n_kv}, {kvh};"));
    let kv_el = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {kv_el}, {kv_head_idx}, 256, {tid};"));

    let k_f = k.reg(PtxType::F32);
    let v_f = k.reg(PtxType::F32);
    let l_ld_bf = k.label("kld_bf");
    let l_ld_done = k.label("kld_done");
    k.bra_if_not(p_i8, &l_ld_bf);
    {
        let kp8 = k.addr_add_u32_elem(kv_k, kv_el, 1);
        let vp8 = k.addr_add_u32_elem(kv_v, kv_el, 1);
        let skp = k.addr_add_u32_elem(kv_scale_k, kv_head_idx, 4);
        let svp = k.addr_add_u32_elem(kv_scale_v, kv_head_idx, 4);
        let ki = k.reg(PtxType::S32);
        let vi = k.reg(PtxType::S32);
        let ks = k.reg(PtxType::F32);
        let vs = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.s8 {ki}, [{kp8}];"));
        k.emit(format!("ld.global.nc.s8 {vi}, [{vp8}];"));
        k.emit(format!("ld.global.nc.f32 {ks}, [{skp}];"));
        k.emit(format!("ld.global.nc.f32 {vs}, [{svp}];"));
        let kf0 = k.reg(PtxType::F32);
        let vf0 = k.reg(PtxType::F32);
        k.emit(format!("cvt.rn.f32.s32 {kf0}, {ki};"));
        k.emit(format!("cvt.rn.f32.s32 {vf0}, {vi};"));
        k.emit(format!("mul.f32 {k_f}, {kf0}, {ks};"));
        k.emit(format!("mul.f32 {v_f}, {vf0}, {vs};"));
        k.bra(&l_ld_done);
    }
    k.emit_label(&l_ld_bf);
    {
        let kp16 = k.addr_add_u32_elem(kv_k, kv_el, 2);
        let vp16 = k.addr_add_u32_elem(kv_v, kv_el, 2);
        let kr16 = k.reg(PtxType::U16);
        let vr16 = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {kr16}, [{kp16}];"));
        k.emit(format!("ld.global.nc.u16 {vr16}, [{vp16}];"));
        let kf = k.bf16_to_f32(kr16);
        let vf = k.bf16_to_f32(vr16);
        k.emit(format!("mov.f32 {k_f}, {kf};"));
        k.emit(format!("mov.f32 {v_f}, {vf};"));
    }
    k.emit_label(&l_ld_done);

    // Compute Q.K across all 256 dims.
    let qk = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {qk}, {q_f}, {k_f};"));
    let wqk = k.warp_reduce_sum_f32(qk);
    let wp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wp}, {wid}, 4, {smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{wp}], {wqk};"));
    k.bar_sync();

    let bval = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {bval}, 0f00000000;"));
    let lp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {lp}, {lane}, 4, {smem};"));
    k.emit(format!("@{p_act8} ld.shared.f32 {bval}, [{lp}];"));
    let tot_dot = k.warp_reduce_sum_f32(bval);
    let s_logit = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {s_logit}, {tot_dot}, {attn_scale};"));
    k.emit(format!("@{p_t0} st.shared.f32 [{smem}+32], {s_logit};"));
    k.bar_sync();

    let s = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {s}, [{smem}+32];"));
    let m_next = k.reg(PtxType::F32);
    k.emit(format!("max.f32 {m_next}, {m_cur}, {s};"));
    let dm = k.reg(PtxType::F32);
    let ds = k.reg(PtxType::F32);
    k.emit(format!("sub.f32 {dm}, {m_cur}, {m_next};"));
    k.emit(format!("sub.f32 {ds}, {s}, {m_next};"));
    let alpha = k.exp_f32(dm);
    let beta = k.exp_f32(ds);
    let p_empty = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.f32 {p_empty}, {l_cur}, 0f00000000;"));
    k.emit(format!("selp.f32 {alpha}, 0f00000000, {alpha}, {p_empty};"));
    let l_scaled = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {l_scaled}, {l_cur}, {alpha};"));
    k.emit(format!("add.f32 {l_cur}, {l_scaled}, {beta};"));
    k.emit(format!("mul.f32 {o_acc}, {o_acc}, {alpha};"));
    k.emit(format!("fma.rn.f32 {o_acc}, {beta}, {v_f}, {o_acc};"));
    k.emit(format!("mov.f32 {m_cur}, {m_next};"));

    k.emit(format!("add.u32 {vis}, {vis}, {num_splits};"));
    k.bra(&l_kv);
    k.emit_label(&l_kv_end);

    // Store split partial `(out_o, out_m, out_l)`.
    let split_slot = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {split_slot}, {t_idx}, {n_q}, {qh};"));
    k.emit(format!("mad.lo.u32 {split_slot}, {split_slot}, {num_splits}, {split};"));
    let o_el = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {o_el}, {split_slot}, 256, {tid};"));
    let op = k.addr_add_u32_elem(out_o, o_el, 4);
    let mp = k.addr_add_u32_elem(out_m, split_slot, 4);
    let lp_g = k.addr_add_u32_elem(out_l, split_slot, 4);
    k.emit(format!("st.global.f32 [{op}], {o_acc};"));
    k.emit(format!("@{p_t0} st.global.f32 [{mp}], {m_cur};"));
    k.emit(format!("@{p_t0} st.global.f32 [{lp_g}], {l_cur};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Merges Split-K attention partials `(out_o, out_m, out_l)` across `num_splits`,
/// divides by sum_exp, and applies QSA output gate `* sigmoid(gate)`.
/// Grid: `(n_q, t_count, 1)`, Block: `256`.
fn emit_qsa_attention_merge_sigmoid(k: &mut PtxKernel) {
    let part_o = k.param_u64("part_o");
    let part_m = k.param_u64("part_m");
    let part_l = k.param_u64("part_l");
    let gate = k.param_u64("gate");
    let out_y = k.param_u64("out_y");
    let t_count = k.param_u32("t_count");
    let n_q = k.param_u32("n_q");
    let num_splits = k.param_u32("num_splits");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let qh = k.ctaid_x();
    let t_idx = k.ctaid_y();

    let l_done = k.label("done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);

    let base_slot = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {base_slot}, {t_idx}, {n_q}, {qh};"));
    k.emit(format!("mul.lo.u32 {base_slot}, {base_slot}, {num_splits};"));

    // Pass 1: find global max across non-empty splits.
    let g_m = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {g_m}, 0fff800000;"));
    let s = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {s}, 0;"));
    let l_m = k.label("m");
    let l_m_end = k.label("m_end");
    let p_m = k.reg(PtxType::Pred);
    k.emit_label(&l_m);
    k.emit(format!("setp.ge.u32 {p_m}, {s}, {num_splits};"));
    k.bra_if(p_m, &l_m_end);
    let ss = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {ss}, {base_slot}, {s};"));
    let mp = k.addr_add_u32_elem(part_m, ss, 4);
    let lp = k.addr_add_u32_elem(part_l, ss, 4);
    let mv = k.reg(PtxType::F32);
    let lv = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {mv}, [{mp}];"));
    k.emit(format!("ld.global.nc.f32 {lv}, [{lp}];"));
    let p_nz = k.reg(PtxType::Pred);
    k.emit(format!("setp.gt.f32 {p_nz}, {lv}, 0f00000000;"));
    let cand = k.reg(PtxType::F32);
    k.emit(format!("selp.f32 {cand}, {mv}, 0fff800000, {p_nz};"));
    k.emit(format!("max.f32 {g_m}, {g_m}, {cand};"));
    k.emit(format!("add.u32 {s}, {s}, 1;"));
    k.bra(&l_m);
    k.emit_label(&l_m_end);

    // Pass 2: sum rescaled o and l across splits.
    let sum_l = k.reg(PtxType::F32);
    let sum_o = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sum_l}, 0f00000000;"));
    k.emit(format!("mov.f32 {sum_o}, 0f00000000;"));
    k.emit(format!("mov.u32 {s}, 0;"));
    let l_s = k.label("s");
    let l_s_end = k.label("s_end");
    let p_s = k.reg(PtxType::Pred);
    k.emit_label(&l_s);
    k.emit(format!("setp.ge.u32 {p_s}, {s}, {num_splits};"));
    k.bra_if(p_s, &l_s_end);
    let ss = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {ss}, {base_slot}, {s};"));
    let mp = k.addr_add_u32_elem(part_m, ss, 4);
    let lp = k.addr_add_u32_elem(part_l, ss, 4);
    let oe = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {oe}, {ss}, 256, {tid};"));
    let op = k.addr_add_u32_elem(part_o, oe, 4);

    let mv = k.reg(PtxType::F32);
    let lv = k.reg(PtxType::F32);
    let ov = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {mv}, [{mp}];"));
    k.emit(format!("ld.global.nc.f32 {lv}, [{lp}];"));
    k.emit(format!("ld.global.nc.f32 {ov}, [{op}];"));
    let dm = k.reg(PtxType::F32);
    k.emit(format!("sub.f32 {dm}, {mv}, {g_m};"));
    let w = k.exp_f32(dm);
    let p_nz = k.reg(PtxType::Pred);
    k.emit(format!("setp.gt.f32 {p_nz}, {lv}, 0f00000000;"));
    k.emit(format!("selp.f32 {w}, {w}, 0f00000000, {p_nz};"));
    k.emit(format!("fma.rn.f32 {sum_l}, {lv}, {w}, {sum_l};"));
    k.emit(format!("fma.rn.f32 {sum_o}, {ov}, {w}, {sum_o};"));

    k.emit(format!("add.u32 {s}, {s}, 1;"));
    k.bra(&l_s);
    k.emit_label(&l_s_end);

    let safe_l = k.reg(PtxType::F32);
    k.emit(format!("max.f32 {safe_l}, {sum_l}, 0f2b8cbccc;"));
    let y = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {y}, {sum_o}, {safe_l};"));

    let yg_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {yg_idx}, {t_idx}, {n_q}, {qh};"));
    k.emit(format!("mad.lo.u32 {yg_idx}, {yg_idx}, 256, {tid};"));
    let gp = k.addr_add_u32_elem(gate, yg_idx, 2);
    let yp = k.addr_add_u32_elem(out_y, yg_idx, 2);
    let gr = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {gr}, [{gp}];"));
    let gf = k.bf16_to_f32(gr);
    let sig = k.sigmoid_f32(gf);
    k.emit(format!("mul.f32 {y}, {y}, {sig};"));
    let ybf = k.f32_to_bf16(y);
    k.emit(format!("st.global.b16 [{yp}], {ybf};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Fused tiled causal QSA prefill attention with integrated `* sigmoid(gate)` epilogue.
/// Replaces `qsa_attention_splitk` + `qsa_attention_merge_sigmoid` during prefill:
/// - 1 CTA per `(q_head, q_tile_16)` instead of `num_splits * n_q * t_count` CTAs.
/// - Loads each `16 x 256` KV tile once into SMEM and reuses it across all 16 queries in the CTA
///   (16x less KV global memory traffic, 16x fewer barriers, 0 intermediate split-K buffers).
/// - Exact FP32 online softmax (`max_abs_diff < 1e-5` vs `splitk + merge_sigmoid`).
/// - Supports both BF16 and IsoRotK8V8 (`kv_is_int8 != 0`) KV caches, and handles both dense
///   causal (`total_blocks <= 512`) and sparse top-512 block fallback (`total_blocks > 512`).
///
/// Grid: `(n_q, ceil(t_count / 16), 1)`, Block: `128` (4 warps; 4 queries/warp, 8 dims/lane).
/// Static SMEM: `32,768 B` (`0` dynamic SMEM required).
fn emit_qsa_attention_prefill_tiled(k: &mut PtxKernel) {
    let q = k.param_u64("q");
    let kv_k = k.param_u64("kv_k");
    let kv_v = k.param_u64("kv_v");
    let kv_scale_k = k.param_u64("kv_scale_k");
    let kv_scale_v = k.param_u64("kv_scale_v");
    let sel_blocks = k.param_u64("sel_blocks");
    let sel_counts = k.param_u64("sel_counts");
    let gate = k.param_u64("gate");
    let out_y = k.param_u64("out_y");
    let scb_pos_ptr = k.param_u64("scb_pos_ptr");
    let t_count = k.param_u32("t_count");
    let start_pos = k.param_u32("start_pos");
    let n_q = k.param_u32("n_q");
    let n_kv = k.param_u32("n_kv");
    let kv_is_int8 = k.param_u32("kv_is_int8");
    let attn_scale = k.param_f32("attn_scale");

    k.set_maxntid(128);
    // SMEM layout (32,768 B total, 16B-aligned, bank-conflict-free for lane*4 and 128+lane*4):
    //   0     .. 16384 : K_smem [16, 256] f32
    //   16384 .. 32768 : V_smem [16, 256] f32
    let k_smem = k.static_smem_u32(32768);
    let v_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {v_smem}, {k_smem}, 16384;"));

    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let qh = k.ctaid_x();
    let q_tile = k.ctaid_y();

    let l_done = k.label("done");
    let p_bad_h = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_bad_h}, {qh}, {n_q};"));
    k.bra_if(p_bad_h, &l_done);

    let q_start = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {q_start}, {q_tile}, 4;")); // q_tile * 16
    let p_bad_q = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_bad_q}, {q_start}, {t_count};"));
    k.bra_if(p_bad_q, &l_done);
    k.pdl_wait();

    let p_scb = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_scb}, {scb_pos_ptr}, 0;"));
    let base_pos = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {base_pos}, {start_pos};"));
    k.emit(format!("@{p_scb} ld.global.nc.u32 {base_pos}, [{scb_pos_ptr}];"));

    let q_per_kv = k.reg(PtxType::U32);
    let kvh = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {q_per_kv}, {n_q}, {n_kv};"));
    k.emit(format!("div.u32 {kvh}, {qh}, {q_per_kv};"));

    let p_i8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_i8}, {kv_is_int8}, 0;"));

    // Each lane owns 8 dims: d_lo = lane * 4 (0..127) and d_hi = 128 + lane * 4 (128..255).
    let d_lo = k.reg(PtxType::U32);
    let d_hi = k.reg(PtxType::U32);
    let d_lo_bytes = k.reg(PtxType::U32);
    let d_hi_bytes = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d_lo}, {lane}, 2;"));
    k.emit(format!("add.u32 {d_hi}, {d_lo}, 128;"));
    k.emit(format!("shl.b32 {d_lo_bytes}, {d_lo}, 2;")); // lane * 16 B
    k.emit(format!("add.u32 {d_hi_bytes}, {d_lo_bytes}, 512;"));

    // Each warp owns 4 queries: q_idx[r] = q_start + wid * 4 + r.
    let warp_q0 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {warp_q0}, {wid}, 4, {q_start};"));

    let mut q_idx_r = [PtxReg { id: 0, ty: PtxType::U32 }; 4];
    let mut q_pos_r = [PtxReg { id: 0, ty: PtxType::U32 }; 4];
    let mut p_q_ok = [PtxReg { id: 0, ty: PtxType::Pred }; 4];
    let mut q_reg = [[PtxReg { id: 0, ty: PtxType::F32 }; 8]; 4];
    let mut o_acc = [[PtxReg { id: 0, ty: PtxType::F32 }; 8]; 4];
    let mut m_cur = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    let mut l_cur = [PtxReg { id: 0, ty: PtxType::F32 }; 4];

    for r in 0..4usize {
        q_idx_r[r] = k.reg(PtxType::U32);
        q_pos_r[r] = k.reg(PtxType::U32);
        p_q_ok[r] = k.reg(PtxType::Pred);
        m_cur[r] = k.reg(PtxType::F32);
        l_cur[r] = k.reg(PtxType::F32);
        k.emit(format!("add.u32 {}, {warp_q0}, {r};", q_idx_r[r]));
        k.emit(format!("setp.lt.u32 {}, {}, {t_count};", p_q_ok[r], q_idx_r[r]));
        k.emit(format!("add.u32 {}, {base_pos}, {};", q_pos_r[r], q_idx_r[r]));
        k.emit(format!("mov.f32 {}, 0fff800000;", m_cur[r])); // -inf
        k.emit(format!("mov.f32 {}, 0f00000000;", l_cur[r]));

        let q_row = k.reg(PtxType::U32);
        let q_el_lo = k.reg(PtxType::U32);
        let q_el_hi = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {q_row}, {}, {n_q}, {qh};", q_idx_r[r]));
        k.emit(format!("mad.lo.u32 {q_el_lo}, {q_row}, 256, {d_lo};"));
        k.emit(format!("add.u32 {q_el_hi}, {q_el_lo}, 128;"));
        let qp_lo = k.addr_add_u32_elem(q, q_el_lo, 2);
        let qp_hi = k.addr_add_u32_elem(q, q_el_hi, 2);
        let qr0 = k.reg(PtxType::B32);
        let qr1 = k.reg(PtxType::B32);
        let qr2 = k.reg(PtxType::B32);
        let qr3 = k.reg(PtxType::B32);
        k.emit(format!("mov.b32 {qr0}, 0;"));
        k.emit(format!("mov.b32 {qr1}, 0;"));
        k.emit(format!("mov.b32 {qr2}, 0;"));
        k.emit(format!("mov.b32 {qr3}, 0;"));
        k.emit(format!("@{} ld.global.nc.v2.b32 {{{qr0}, {qr1}}}, [{qp_lo}];", p_q_ok[r]));
        k.emit(format!("@{} ld.global.nc.v2.b32 {{{qr2}, {qr3}}}, [{qp_hi}];", p_q_ok[r]));
        let (f0, f1) = k.bf16x2_to_f32_pair(qr0);
        let (f2, f3) = k.bf16x2_to_f32_pair(qr1);
        let (f4, f5) = k.bf16x2_to_f32_pair(qr2);
        let (f6, f7) = k.bf16x2_to_f32_pair(qr3);
        q_reg[r] = [f0, f1, f2, f3, f4, f5, f6, f7];
        for cell in &mut o_acc[r] {
            *cell = k.reg(PtxType::F32);
            k.emit(format!("mov.f32 {cell}, 0f00000000;"));
        }
    }

    // Determine max KV position visible to this 16-query tile and check dense vs sparse mode.
    let q_end_1 = k.reg(PtxType::U32);
    let t_last = k.reg(PtxType::U32);
    let max_q = k.reg(PtxType::U32);
    let max_pos = k.reg(PtxType::U32);
    let max_seq = k.reg(PtxType::U32);
    let max_blks = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {q_end_1}, {q_start}, 15;"));
    k.emit(format!("sub.u32 {t_last}, {t_count}, 1;"));
    k.emit(format!("min.u32 {max_q}, {q_end_1}, {t_last};"));
    k.emit(format!("add.u32 {max_pos}, {base_pos}, {max_q};"));
    k.emit(format!("add.u32 {max_seq}, {max_pos}, 1;"));
    k.emit(format!("shr.u32 {max_blks}, {max_seq}, 2;"));

    let p_sparse_tile = k.reg(PtxType::Pred);
    k.emit(format!("setp.gt.u32 {p_sparse_tile}, {max_blks}, 512;"));
    let l_sparse = k.label("sparse");
    let l_epilogue = k.label("epilogue");
    k.bra_if(p_sparse_tile, &l_sparse);

    // Reusable KV registers for both dense SMEM loads and sparse direct loads.
    let kv_k_reg = [
        k.reg(PtxType::F32),
        k.reg(PtxType::F32),
        k.reg(PtxType::F32),
        k.reg(PtxType::F32),
        k.reg(PtxType::F32),
        k.reg(PtxType::F32),
        k.reg(PtxType::F32),
        k.reg(PtxType::F32),
    ];
    let kv_v_reg = [
        k.reg(PtxType::F32),
        k.reg(PtxType::F32),
        k.reg(PtxType::F32),
        k.reg(PtxType::F32),
        k.reg(PtxType::F32),
        k.reg(PtxType::F32),
        k.reg(PtxType::F32),
        k.reg(PtxType::F32),
    ];

    // Dense Tiled Causal Path (BK = 16): all 16 queries share KV tile in SMEM!
    let kv_tile = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {kv_tile}, 0;"));
    let l_kvt = k.label("kvt");
    let l_kvt_end = k.label("kvt_end");
    let p_kvt = k.reg(PtxType::Pred);
    k.emit_label(&l_kvt);
    k.emit(format!("setp.gt.u32 {p_kvt}, {kv_tile}, {max_pos};"));
    k.bra_if(p_kvt, &l_kvt_end);

    // Cooperative load of 16 KV rows (4 rows per warp) into K_smem / V_smem.
    let ld_r = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {ld_r}, 0;"));
    let l_ld = k.label("kld");
    let l_ld_end = k.label("kld_end");
    let p_ld = k.reg(PtxType::Pred);
    k.emit_label(&l_ld);
    k.emit(format!("setp.ge.u32 {p_ld}, {ld_r}, 4;"));
    k.bra_if(p_ld, &l_ld_end);

    let kb_ld = k.reg(PtxType::U32);
    let kv_pos_ld = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {kb_ld}, {wid}, 4, {ld_r};"));
    k.emit(format!("add.u32 {kv_pos_ld}, {kv_tile}, {kb_ld};"));
    let p_ld_ok = k.reg(PtxType::Pred);
    k.emit(format!("setp.le.u32 {p_ld_ok}, {kv_pos_ld}, {max_pos};"));
    let l_ld_skip = k.label("kld_sk");
    k.bra_if_not(p_ld_ok, &l_ld_skip);
    {
        let kv_hidx = k.reg(PtxType::U32);
        let kv_el_lo = k.reg(PtxType::U32);
        let kv_el_hi = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {kv_hidx}, {kv_pos_ld}, {n_kv}, {kvh};"));
        k.emit(format!("mad.lo.u32 {kv_el_lo}, {kv_hidx}, 256, {d_lo};"));
        k.emit(format!("add.u32 {kv_el_hi}, {kv_el_lo}, 128;"));

        let row_b = k.reg(PtxType::U32);
        let ks_lo = k.reg(PtxType::U32);
        let ks_hi = k.reg(PtxType::U32);
        let vs_lo = k.reg(PtxType::U32);
        let vs_hi = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {row_b}, {kb_ld}, 10;")); // kb_ld * 256 * 4
        k.emit(format!("add.u32 {ks_lo}, {k_smem}, {row_b};"));
        k.emit(format!("add.u32 {ks_lo}, {ks_lo}, {d_lo_bytes};"));
        k.emit(format!("add.u32 {ks_hi}, {ks_lo}, 512;"));
        k.emit(format!("add.u32 {vs_lo}, {v_smem}, {row_b};"));
        k.emit(format!("add.u32 {vs_lo}, {vs_lo}, {d_lo_bytes};"));
        k.emit(format!("add.u32 {vs_hi}, {vs_lo}, 512;"));

        let l_ld_bf = k.label("t_bf");
        let l_ld_st = k.label("t_st");
        k.bra_if_not(p_i8, &l_ld_bf);
        {
            emit_load_kv8_x8(
                k, kv_k, kv_v, kv_scale_k, kv_scale_v, kv_hidx, kv_el_lo, kv_el_hi, &kv_k_reg,
                &kv_v_reg,
            );
            k.bra(&l_ld_st);
        }
        k.emit_label(&l_ld_bf);
        {
            emit_load_kvbf16_x8(k, kv_k, kv_v, kv_el_lo, kv_el_hi, &kv_k_reg, &kv_v_reg);
        }
        k.emit_label(&l_ld_st);
        k.emit(format!(
            "st.shared.v4.f32 [{ks_lo}], {{{}, {}, {}, {}}};",
            kv_k_reg[0], kv_k_reg[1], kv_k_reg[2], kv_k_reg[3]
        ));
        k.emit(format!(
            "st.shared.v4.f32 [{ks_hi}], {{{}, {}, {}, {}}};",
            kv_k_reg[4], kv_k_reg[5], kv_k_reg[6], kv_k_reg[7]
        ));
        k.emit(format!(
            "st.shared.v4.f32 [{vs_lo}], {{{}, {}, {}, {}}};",
            kv_v_reg[0], kv_v_reg[1], kv_v_reg[2], kv_v_reg[3]
        ));
        k.emit(format!(
            "st.shared.v4.f32 [{vs_hi}], {{{}, {}, {}, {}}};",
            kv_v_reg[4], kv_v_reg[5], kv_v_reg[6], kv_v_reg[7]
        ));
    }
    k.emit_label(&l_ld_skip);
    k.emit(format!("add.u32 {ld_r}, {ld_r}, 1;"));
    k.bra(&l_ld);
    k.emit_label(&l_ld_end);
    k.bar_sync();

    // Inner loop over the 16 KV tokens in SMEM, updating all 4 queries of this warp!
    let kb = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {kb}, 0;"));
    let l_kb = k.label("kb");
    let l_kb_end = k.label("kb_end");
    let p_kb = k.reg(PtxType::Pred);
    k.emit_label(&l_kb);
    k.emit(format!("setp.ge.u32 {p_kb}, {kb}, 16;"));
    k.bra_if(p_kb, &l_kb_end);
    let kv_pos = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {kv_pos}, {kv_tile}, {kb};"));
    let p_kv_gt = k.reg(PtxType::Pred);
    k.emit(format!("setp.gt.u32 {p_kv_gt}, {kv_pos}, {max_pos};"));
    k.bra_if(p_kv_gt, &l_kb_end);

    let row_b_in = k.reg(PtxType::U32);
    let ks_in_lo = k.reg(PtxType::U32);
    let ks_in_hi = k.reg(PtxType::U32);
    let vs_in_lo = k.reg(PtxType::U32);
    let vs_in_hi = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {row_b_in}, {kb}, 10;"));
    k.emit(format!("add.u32 {ks_in_lo}, {k_smem}, {row_b_in};"));
    k.emit(format!("add.u32 {ks_in_lo}, {ks_in_lo}, {d_lo_bytes};"));
    k.emit(format!("add.u32 {ks_in_hi}, {ks_in_lo}, 512;"));
    k.emit(format!("add.u32 {vs_in_lo}, {v_smem}, {row_b_in};"));
    k.emit(format!("add.u32 {vs_in_lo}, {vs_in_lo}, {d_lo_bytes};"));
    k.emit(format!("add.u32 {vs_in_hi}, {vs_in_lo}, 512;"));
    k.emit(format!(
        "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{ks_in_lo}];",
        kv_k_reg[0], kv_k_reg[1], kv_k_reg[2], kv_k_reg[3]
    ));
    k.emit(format!(
        "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{ks_in_hi}];",
        kv_k_reg[4], kv_k_reg[5], kv_k_reg[6], kv_k_reg[7]
    ));
    k.emit(format!(
        "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{vs_in_lo}];",
        kv_v_reg[0], kv_v_reg[1], kv_v_reg[2], kv_v_reg[3]
    ));
    k.emit(format!(
        "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{vs_in_hi}];",
        kv_v_reg[4], kv_v_reg[5], kv_v_reg[6], kv_v_reg[7]
    ));

    let dot_tmp = k.reg(PtxType::F32);
    let s_tmp = k.reg(PtxType::F32);
    let m_next = k.reg(PtxType::F32);
    let dm = k.reg(PtxType::F32);
    let ds = k.reg(PtxType::F32);
    let p_causal = k.reg(PtxType::Pred);
    let p_valid = k.reg(PtxType::Pred);
    let p_empty = k.reg(PtxType::Pred);
    let l_scaled = k.reg(PtxType::F32);
    for r in 0..4usize {
        k.emit(format!("mul.f32 {dot_tmp}, {}, {};", q_reg[r][0], kv_k_reg[0]));
        for c in 1..8usize {
            k.emit(format!("fma.rn.f32 {dot_tmp}, {}, {}, {dot_tmp};", q_reg[r][c], kv_k_reg[c]));
        }
        let wdot = k.warp_reduce_sum_f32(dot_tmp);
        k.emit(format!("mul.f32 {s_tmp}, {wdot}, {attn_scale};"));

        k.emit(format!("setp.le.u32 {p_causal}, {kv_pos}, {};", q_pos_r[r]));
        k.emit(format!("and.pred {p_valid}, {}, {p_causal};", p_q_ok[r]));

        k.emit(format!("max.f32 {m_next}, {}, {s_tmp};", m_cur[r]));
        k.emit(format!("sub.f32 {dm}, {}, {m_next};", m_cur[r]));
        k.emit(format!("sub.f32 {ds}, {s_tmp}, {m_next};"));
        let alpha = k.exp_f32(dm);
        let beta = k.exp_f32(ds);
        k.emit(format!("setp.eq.f32 {p_empty}, {}, 0f00000000;", l_cur[r]));
        k.emit(format!("selp.f32 {alpha}, 0f00000000, {alpha}, {p_empty};"));
        // Predicated mask: if !p_valid, alpha = 1.0, beta = 0.0, m_next = m_cur[r].
        k.emit(format!("selp.f32 {alpha}, {alpha}, 0f3f800000, {p_valid};"));
        k.emit(format!("selp.f32 {beta}, {beta}, 0f00000000, {p_valid};"));
        k.emit(format!("selp.f32 {}, {m_next}, {}, {p_valid};", m_cur[r], m_cur[r]));
        k.emit(format!("mul.f32 {l_scaled}, {}, {alpha};", l_cur[r]));
        k.emit(format!("add.f32 {}, {l_scaled}, {beta};", l_cur[r]));
        for c in 0..8usize {
            k.emit(format!("mul.f32 {}, {}, {alpha};", o_acc[r][c], o_acc[r][c]));
            k.emit(format!("fma.rn.f32 {}, {beta}, {}, {};", o_acc[r][c], kv_v_reg[c], o_acc[r][c]));
        }
    }

    k.emit(format!("add.u32 {kb}, {kb}, 1;"));
    k.bra(&l_kb);
    k.emit_label(&l_kb_end);
    k.bar_sync();

    k.emit(format!("add.u32 {kv_tile}, {kv_tile}, 16;"));
    k.bra(&l_kvt);
    k.emit_label(&l_kvt_end);
    k.bra(&l_epilogue);

    // Sparse Fallback Path (total_blocks > 512): per-query top-512 blocks + tail,
    // warp-only reductions (zero bar.sync) and fused gate epilogue!
    k.emit_label(&l_sparse);
    for r in 0..4usize {
        let l_sp_next = k.label("spn");
        k.bra_if_not(p_q_ok[r], &l_sp_next);

        let seq_len = k.reg(PtxType::U32);
        let total_blks = k.reg(PtxType::U32);
        let tail_start = k.reg(PtxType::U32);
        let tail_len = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {seq_len}, {}, 1;", q_pos_r[r]));
        k.emit(format!("shr.u32 {total_blks}, {seq_len}, 2;"));
        k.emit(format!("shl.b32 {tail_start}, {total_blks}, 2;"));
        k.emit(format!("sub.u32 {tail_len}, {seq_len}, {tail_start};"));

        let p_sp_q = k.reg(PtxType::Pred);
        k.emit(format!("setp.gt.u32 {p_sp_q}, {total_blks}, 512;"));
        let sel_cnt = k.reg(PtxType::U32);
        let scp = k.addr_add_u32_elem(sel_counts, q_idx_r[r], 4);
        k.emit(format!("mov.u32 {sel_cnt}, {total_blks};"));
        k.emit(format!("@{p_sp_q} ld.global.nc.u32 {sel_cnt}, [{scp}];"));
        let blk_toks = k.reg(PtxType::U32);
        let n_vis = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {blk_toks}, {sel_cnt}, 2;"));
        k.emit(format!("add.u32 {n_vis}, {blk_toks}, {tail_len};"));

        let sel_row = k.reg(PtxType::U64);
        let sel_r_off = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {sel_r_off}, {}, 2048;", q_idx_r[r]));
        k.emit(format!("add.u64 {sel_row}, {sel_blocks}, {sel_r_off};"));

        let vis = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {vis}, 0;"));
        let l_vis = k.label("svis");
        let l_vis_end = k.label("svis_end");
        let p_vis = k.reg(PtxType::Pred);
        k.emit_label(&l_vis);
        k.emit(format!("setp.ge.u32 {p_vis}, {vis}, {n_vis};"));
        k.bra_if(p_vis, &l_vis_end);

        let p_in_tail = k.reg(PtxType::Pred);
        let p_not_tail = k.reg(PtxType::Pred);
        let p_rd_sb = k.reg(PtxType::Pred);
        let tail_off = k.reg(PtxType::U32);
        let kv_tail = k.reg(PtxType::U32);
        let blk_i = k.reg(PtxType::U32);
        let sub_i = k.reg(PtxType::U32);
        let phys_blk = k.reg(PtxType::U32);
        let kv_blk_pos = k.reg(PtxType::U32);
        let kv_pos_s = k.reg(PtxType::U32);
        k.emit(format!("setp.ge.u32 {p_in_tail}, {vis}, {blk_toks};"));
        k.emit(format!("sub.u32 {tail_off}, {vis}, {blk_toks};"));
        k.emit(format!("add.u32 {kv_tail}, {tail_start}, {tail_off};"));
        k.emit(format!("shr.u32 {blk_i}, {vis}, 2;"));
        k.emit(format!("and.b32 {sub_i}, {vis}, 3;"));
        k.emit(format!("mov.u32 {phys_blk}, {blk_i};"));
        let sbp = k.addr_add_u32_elem(sel_row, blk_i, 4);
        k.emit(format!("not.pred {p_not_tail}, {p_in_tail};"));
        k.emit(format!("and.pred {p_rd_sb}, {p_sp_q}, {p_not_tail};"));
        k.emit(format!("@{p_rd_sb} ld.global.nc.u32 {phys_blk}, [{sbp}];"));
        k.emit(format!("mad.lo.u32 {kv_blk_pos}, {phys_blk}, 4, {sub_i};"));
        k.emit(format!("selp.u32 {kv_pos_s}, {kv_tail}, {kv_blk_pos}, {p_in_tail};"));

        let kv_hidx = k.reg(PtxType::U32);
        let kv_el_lo = k.reg(PtxType::U32);
        let kv_el_hi = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {kv_hidx}, {kv_pos_s}, {n_kv}, {kvh};"));
        k.emit(format!("mad.lo.u32 {kv_el_lo}, {kv_hidx}, 256, {d_lo};"));
        k.emit(format!("add.u32 {kv_el_hi}, {kv_el_lo}, 128;"));

        let l_sbf = k.label("sbf");
        let l_sdone = k.label("sdn");
        k.bra_if_not(p_i8, &l_sbf);
        {
            emit_load_kv8_x8(
                k, kv_k, kv_v, kv_scale_k, kv_scale_v, kv_hidx, kv_el_lo, kv_el_hi, &kv_k_reg,
                &kv_v_reg,
            );
            k.bra(&l_sdone);
        }
        k.emit_label(&l_sbf);
        {
            emit_load_kvbf16_x8(k, kv_k, kv_v, kv_el_lo, kv_el_hi, &kv_k_reg, &kv_v_reg);
        }
        k.emit_label(&l_sdone);

        k.emit(format!("mul.f32 {dot_tmp}, {}, {};", q_reg[r][0], kv_k_reg[0]));
        for c in 1..8usize {
            k.emit(format!("fma.rn.f32 {dot_tmp}, {}, {}, {dot_tmp};", q_reg[r][c], kv_k_reg[c]));
        }
        let wdot = k.warp_reduce_sum_f32(dot_tmp);
        k.emit(format!("mul.f32 {s_tmp}, {wdot}, {attn_scale};"));
        k.emit(format!("max.f32 {m_next}, {}, {s_tmp};", m_cur[r]));
        k.emit(format!("sub.f32 {dm}, {}, {m_next};", m_cur[r]));
        k.emit(format!("sub.f32 {ds}, {s_tmp}, {m_next};"));
        let alpha = k.exp_f32(dm);
        let beta = k.exp_f32(ds);
        k.emit(format!("setp.eq.f32 {p_empty}, {}, 0f00000000;", l_cur[r]));
        k.emit(format!("selp.f32 {alpha}, 0f00000000, {alpha}, {p_empty};"));
        k.emit(format!("mul.f32 {l_scaled}, {}, {alpha};", l_cur[r]));
        k.emit(format!("add.f32 {}, {l_scaled}, {beta};", l_cur[r]));
        k.emit(format!("mov.f32 {}, {m_next};", m_cur[r]));
        for c in 0..8usize {
            k.emit(format!("mul.f32 {}, {}, {alpha};", o_acc[r][c], o_acc[r][c]));
            k.emit(format!("fma.rn.f32 {}, {beta}, {}, {};", o_acc[r][c], kv_v_reg[c], o_acc[r][c]));
        }

        k.emit(format!("add.u32 {vis}, {vis}, 1;"));
        k.bra(&l_vis);
        k.emit_label(&l_vis_end);
        k.emit_label(&l_sp_next);
    }

    // Fused Epilogue: divide by sum_exp, multiply by sigmoid(gate), store BF16 out_y.
    k.emit_label(&l_epilogue);
    for r in 0..4usize {
        let l_ep_next = k.label("epn");
        k.bra_if_not(p_q_ok[r], &l_ep_next);

        let safe_l = k.reg(PtxType::F32);
        let inv_l = k.reg(PtxType::F32);
        k.emit(format!("max.f32 {safe_l}, {}, 0f2b8cbccc;", l_cur[r]));
        k.emit(format!("div.rn.f32 {inv_l}, 0f3f800000, {safe_l};"));

        let yg_row = k.reg(PtxType::U32);
        let yg_lo = k.reg(PtxType::U32);
        let yg_hi = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {yg_row}, {}, {n_q}, {qh};", q_idx_r[r]));
        k.emit(format!("mad.lo.u32 {yg_lo}, {yg_row}, 256, {d_lo};"));
        k.emit(format!("add.u32 {yg_hi}, {yg_lo}, 128;"));
        let gp_lo = k.addr_add_u32_elem(gate, yg_lo, 2);
        let gp_hi = k.addr_add_u32_elem(gate, yg_hi, 2);
        let yp_lo = k.addr_add_u32_elem(out_y, yg_lo, 2);
        let yp_hi = k.addr_add_u32_elem(out_y, yg_hi, 2);

        let gr0 = k.reg(PtxType::B32);
        let gr1 = k.reg(PtxType::B32);
        let gr2 = k.reg(PtxType::B32);
        let gr3 = k.reg(PtxType::B32);
        k.emit(format!("ld.global.nc.v2.b32 {{{gr0}, {gr1}}}, [{gp_lo}];"));
        k.emit(format!("ld.global.nc.v2.b32 {{{gr2}, {gr3}}}, [{gp_hi}];"));
        let (gf0, gf1) = k.bf16x2_to_f32_pair(gr0);
        let (gf2, gf3) = k.bf16x2_to_f32_pair(gr1);
        let (gf4, gf5) = k.bf16x2_to_f32_pair(gr2);
        let (gf6, gf7) = k.bf16x2_to_f32_pair(gr3);
        let g_arr = [gf0, gf1, gf2, gf3, gf4, gf5, gf6, gf7];
        let mut y_arr = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
        for c in 0..8usize {
            let norm_o = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {norm_o}, {}, {inv_l};", o_acc[r][c]));
            let sig = k.sigmoid_f32(g_arr[c]);
            let yv = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {yv}, {norm_o}, {sig};"));
            y_arr[c] = yv;
        }
        let yb0 = k.f32_pair_to_bf16x2(y_arr[0], y_arr[1]);
        let yb1 = k.f32_pair_to_bf16x2(y_arr[2], y_arr[3]);
        let yb2 = k.f32_pair_to_bf16x2(y_arr[4], y_arr[5]);
        let yb3 = k.f32_pair_to_bf16x2(y_arr[6], y_arr[7]);
        k.emit(format!("st.global.v2.b32 [{yp_lo}], {{{yb0}, {yb1}}};"));
        k.emit(format!("st.global.v2.b32 [{yp_hi}], {{{yb2}, {yb3}}};"));
        k.emit_label(&l_ep_next);
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Helper: loads 8 BF16 elements (4 at `el_lo`, 4 at `el_hi`) of K and V into FP32 `k_out`/`v_out`.
fn emit_load_kvbf16_x8(
    k: &mut PtxKernel,
    kv_k: PtxReg,
    kv_v: PtxReg,
    el_lo: PtxReg,
    el_hi: PtxReg,
    k_out: &[PtxReg; 8],
    v_out: &[PtxReg; 8],
) {
    let kp_lo = k.addr_add_u32_elem(kv_k, el_lo, 2);
    let kp_hi = k.addr_add_u32_elem(kv_k, el_hi, 2);
    let vp_lo = k.addr_add_u32_elem(kv_v, el_lo, 2);
    let vp_hi = k.addr_add_u32_elem(kv_v, el_hi, 2);
    let kr0 = k.reg(PtxType::B32);
    let kr1 = k.reg(PtxType::B32);
    let kr2 = k.reg(PtxType::B32);
    let kr3 = k.reg(PtxType::B32);
    let vr0 = k.reg(PtxType::B32);
    let vr1 = k.reg(PtxType::B32);
    let vr2 = k.reg(PtxType::B32);
    let vr3 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{kr0}, {kr1}}}, [{kp_lo}];"));
    k.emit(format!("ld.global.nc.v2.b32 {{{kr2}, {kr3}}}, [{kp_hi}];"));
    k.emit(format!("ld.global.nc.v2.b32 {{{vr0}, {vr1}}}, [{vp_lo}];"));
    k.emit(format!("ld.global.nc.v2.b32 {{{vr2}, {vr3}}}, [{vp_hi}];"));
    let (kf0, kf1) = k.bf16x2_to_f32_pair(kr0);
    let (kf2, kf3) = k.bf16x2_to_f32_pair(kr1);
    let (kf4, kf5) = k.bf16x2_to_f32_pair(kr2);
    let (kf6, kf7) = k.bf16x2_to_f32_pair(kr3);
    let (vf0, vf1) = k.bf16x2_to_f32_pair(vr0);
    let (vf2, vf3) = k.bf16x2_to_f32_pair(vr1);
    let (vf4, vf5) = k.bf16x2_to_f32_pair(vr2);
    let (vf6, vf7) = k.bf16x2_to_f32_pair(vr3);
    for (dst, src) in k_out.iter().zip([kf0, kf1, kf2, kf3, kf4, kf5, kf6, kf7]) {
        k.emit(format!("mov.f32 {dst}, {src};"));
    }
    for (dst, src) in v_out.iter().zip([vf0, vf1, vf2, vf3, vf4, vf5, vf6, vf7]) {
        k.emit(format!("mov.f32 {dst}, {src};"));
    }
}

/// Helper: loads 8 scaled INT8 elements (4 packed at `el_lo`, 4 packed at `el_hi`) of K and V into FP32 `k_out`/`v_out`.
#[allow(clippy::too_many_arguments)]
fn emit_load_kv8_x8(
    k: &mut PtxKernel,
    kv_k: PtxReg,
    kv_v: PtxReg,
    kv_scale_k: PtxReg,
    kv_scale_v: PtxReg,
    kv_hidx: PtxReg,
    el_lo: PtxReg,
    el_hi: PtxReg,
    k_out: &[PtxReg; 8],
    v_out: &[PtxReg; 8],
) {
    let kp_lo = k.addr_add_u32_elem(kv_k, el_lo, 1);
    let kp_hi = k.addr_add_u32_elem(kv_k, el_hi, 1);
    let vp_lo = k.addr_add_u32_elem(kv_v, el_lo, 1);
    let vp_hi = k.addr_add_u32_elem(kv_v, el_hi, 1);
    let skp = k.addr_add_u32_elem(kv_scale_k, kv_hidx, 4);
    let svp = k.addr_add_u32_elem(kv_scale_v, kv_hidx, 4);
    let kw0 = k.reg(PtxType::S32);
    let kw1 = k.reg(PtxType::S32);
    let vw0 = k.reg(PtxType::S32);
    let vw1 = k.reg(PtxType::S32);
    let ks = k.reg(PtxType::F32);
    let vs = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.s32 {kw0}, [{kp_lo}];"));
    k.emit(format!("ld.global.nc.s32 {kw1}, [{kp_hi}];"));
    k.emit(format!("ld.global.nc.s32 {vw0}, [{vp_lo}];"));
    k.emit(format!("ld.global.nc.s32 {vw1}, [{vp_hi}];"));
    k.emit(format!("ld.global.nc.f32 {ks}, [{skp}];"));
    k.emit(format!("ld.global.nc.f32 {vs}, [{svp}];"));
    let sb = k.reg(PtxType::S32);
    let sf = k.reg(PtxType::F32);
    for (half, (kw, vw)) in [(kw0, vw0), (kw1, vw1)].into_iter().enumerate() {
        for byte_i in 0..4usize {
            let bit_off = byte_i * 8;
            let idx = half * 4 + byte_i;
            k.emit(format!("bfe.s32 {sb}, {kw}, {bit_off}, 8;"));
            k.emit(format!("cvt.rn.f32.s32 {sf}, {sb};"));
            k.emit(format!("mul.f32 {}, {sf}, {ks};", k_out[idx]));
            k.emit(format!("bfe.s32 {sb}, {vw}, {bit_off}, 8;"));
            k.emit(format!("cvt.rn.f32.s32 {sf}, {sb};"));
            k.emit(format!("mul.f32 {}, {sf}, {vs};", v_out[idx]));
        }
    }
}

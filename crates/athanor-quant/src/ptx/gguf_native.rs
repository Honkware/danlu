use super::builder::{PtxKernel, PtxModule, PtxReg, PtxTarget, PtxType};

pub fn build_gguf_native_module(target: PtxTarget) -> String {
    let mut m = PtxModule::new(target);

    m.add_kernel("dequant_q4k_to_bf16", emit_dequant_q4k_to_bf16);
    m.add_kernel("gemv_q4k_t1_bf16", emit_gemv_q4k_t1_bf16);
    m.add_kernel("gemv_iq4xs_t1_bf16", emit_gemv_iq4xs_t1_bf16);

    m.finish()
}

/// Unpacks `(sc[j], m[j])` from the 12-byte `BlockQ4K::scales` loaded as `(sc0, sc1, sc2)` for `j in 0..8`.
fn unpack_q4k_scale_min_pair(
    k: &mut PtxKernel,
    sc0: PtxReg,
    sc1: PtxReg,
    sc2: PtxReg,
    sub_idx: PtxReg,
) -> (PtxReg, PtxReg) {
    // sub_idx is in [0..7].
    // For j < 4:  sc = (sc0 >> (j*8)) & 63,         m = (sc1 >> (j*8)) & 63
    // For j >= 4: k = j - 4,
    //             sc = ((sc2 >> (k*8)) & 15) | (((sc0 >> (k*8 + 6)) & 3) << 4)
    //             m  = ((sc2 >> (k*8 + 4)) & 15) | (((sc1 >> (k*8 + 6)) & 3) << 4)
    let p_hi = k.reg(PtxType::Pred);
    let k_idx = k.reg(PtxType::U32);
    let sh8 = k.reg(PtxType::U32);
    k.emit(format!("setp.ge.u32 {p_hi}, {sub_idx}, 4;"));
    k.emit(format!("and.b32 {k_idx}, {sub_idx}, 3;"));
    k.emit(format!("shl.b32 {sh8}, {k_idx}, 3;"));

    let b0 = k.reg(PtxType::U32);
    let b1 = k.reg(PtxType::U32);
    let b2 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {b0}, {sc0}, {sh8};"));
    k.emit(format!("shr.u32 {b1}, {sc1}, {sh8};"));
    k.emit(format!("shr.u32 {b2}, {sc2}, {sh8};"));

    let sc_lo = k.reg(PtxType::U32);
    let m_lo = k.reg(PtxType::U32);
    k.emit(format!("and.b32 {sc_lo}, {b0}, 63;"));
    k.emit(format!("and.b32 {m_lo}, {b1}, 63;"));

    let b2_lo = k.reg(PtxType::U32);
    let b2_hi = k.reg(PtxType::U32);
    let b0_top = k.reg(PtxType::U32);
    let b1_top = k.reg(PtxType::U32);
    let sc_hi = k.reg(PtxType::U32);
    let m_hi = k.reg(PtxType::U32);
    k.emit(format!("and.b32 {b2_lo}, {b2}, 15;"));
    k.emit(format!("shr.u32 {b2_hi}, {b2}, 4;"));
    k.emit(format!("and.b32 {b2_hi}, {b2_hi}, 15;"));
    k.emit(format!("shr.u32 {b0_top}, {b0}, 6;"));
    k.emit(format!("and.b32 {b0_top}, {b0_top}, 3;"));
    k.emit(format!("shl.b32 {b0_top}, {b0_top}, 4;"));
    k.emit(format!("or.b32 {sc_hi}, {b2_lo}, {b0_top};"));
    k.emit(format!("shr.u32 {b1_top}, {b1}, 6;"));
    k.emit(format!("and.b32 {b1_top}, {b1_top}, 3;"));
    k.emit(format!("shl.b32 {b1_top}, {b1_top}, 4;"));
    k.emit(format!("or.b32 {m_hi}, {b2_hi}, {b1_top};"));

    let sc = k.reg(PtxType::U32);
    let m = k.reg(PtxType::U32);
    k.emit(format!("selp.u32 {sc}, {sc_hi}, {sc_lo}, {p_hi};"));
    k.emit(format!("selp.u32 {m}, {m_hi}, {m_lo}, {p_hi};"));
    (sc, m)
}

/// GPU-side `Q4_K` (144 B / 256 weights) -> BF16 (512 B / 256 weights) dequantizer.
/// Eliminates CPU `Q4_K` dequantization and 3.55x PCIe bloat during GGUF weight loading.
/// Grid: `(ceil(num_blocks / 4), 1, 1)`, Block: `128` (4 warps, 1 warp = 1 `BlockQ4K`).
fn emit_dequant_q4k_to_bf16(k: &mut PtxKernel) {
    let src_q4k = k.param_u64("src_q4k");
    let dst_bf16 = k.param_u64("dst_bf16");
    let num_blocks = k.param_u32("num_blocks");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    let blk = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {blk}, {cid}, 4, {wid};"));
    let l_done = k.label("dq4k_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {blk}, {num_blocks};"));
    k.bra_if(p_oob, &l_done);

    // Block byte offset = blk * 144.
    let blk64 = k.reg(PtxType::U64);
    let src_off = k.reg(PtxType::U64);
    let blk_ptr = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {blk64}, {blk};"));
    k.emit(format!("mul.lo.u64 {src_off}, {blk64}, 144;"));
    k.emit(format!("add.u64 {blk_ptr}, {src_q4k}, {src_off};"));

    let dst_off = k.reg(PtxType::U64);
    let dst_ptr = k.reg(PtxType::U64);
    k.emit(format!("shl.b64 {dst_off}, {blk64}, 9;")); // 256 * 2 = 512 B
    k.emit(format!("add.u64 {dst_ptr}, {dst_bf16}, {dst_off};"));

    // Load d (f16), dmin (f16), scales[12] (3x u32) uniformly across warp.
    let d_h = k.reg(PtxType::B32);
    let sc0 = k.reg(PtxType::U32);
    let sc1 = k.reg(PtxType::U32);
    let sc2 = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.b32 {d_h}, [{blk_ptr}];"));
    k.emit(format!("ld.global.nc.u32 {sc0}, [{blk_ptr}+4];"));
    k.emit(format!("ld.global.nc.u32 {sc1}, [{blk_ptr}+8];"));
    k.emit(format!("ld.global.nc.u32 {sc2}, [{blk_ptr}+12];"));
    let (d_f, dmin_f) = k.f16x2_to_f32_pair(d_h);

    // Each lane owns il = lane >> 3 (0..3), sub_l = lane & 7 (0..7) -> 4 bytes of qs = 8 weights.
    let il = k.reg(PtxType::U32);
    let sub_l = k.reg(PtxType::U32);
    let is_lo = k.reg(PtxType::U32);
    let is_hi = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {il}, {lane}, 3;"));
    k.emit(format!("and.b32 {sub_l}, {lane}, 7;"));
    k.emit(format!("shl.b32 {is_lo}, {il}, 1;"));
    k.emit(format!("add.u32 {is_hi}, {is_lo}, 1;"));

    let (sc_lo_u, m_lo_u) = unpack_q4k_scale_min_pair(k, sc0, sc1, sc2, is_lo);
    let (sc_hi_u, m_hi_u) = unpack_q4k_scale_min_pair(k, sc0, sc1, sc2, is_hi);

    let sc_lo_f = k.reg(PtxType::F32);
    let m_lo_f = k.reg(PtxType::F32);
    let sc_hi_f = k.reg(PtxType::F32);
    let m_hi_f = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {sc_lo_f}, {sc_lo_u};"));
    k.emit(format!("cvt.rn.f32.u32 {m_lo_f}, {m_lo_u};"));
    k.emit(format!("cvt.rn.f32.u32 {sc_hi_f}, {sc_hi_u};"));
    k.emit(format!("cvt.rn.f32.u32 {m_hi_f}, {m_hi_u};"));
    let d1 = k.reg(PtxType::F32);
    let m1 = k.reg(PtxType::F32);
    let d2 = k.reg(PtxType::F32);
    let m2 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {d1}, {d_f}, {sc_lo_f};"));
    k.emit(format!("mul.f32 {m1}, {dmin_f}, {m_lo_f};"));
    k.emit(format!("mul.f32 {d2}, {d_f}, {sc_hi_f};"));
    k.emit(format!("mul.f32 {m2}, {dmin_f}, {m_hi_f};"));
    let neg_m1 = k.reg(PtxType::F32);
    let neg_m2 = k.reg(PtxType::F32);
    k.emit(format!("neg.f32 {neg_m1}, {m1};"));
    k.emit(format!("neg.f32 {neg_m2}, {m2};"));

    // Load 4 bytes of qs at blk_ptr + 16 + lane * 4.
    let qs_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {qs_off}, {lane}, 4, 16;"));
    let qs_ptr = k.addr_add_u32_elem(blk_ptr, qs_off, 1);
    let qs_w = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {qs_w}, [{qs_ptr}];"));

    let mut lo_f = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    let mut hi_f = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for c in 0..4u32 {
        let qlo = k.reg(PtxType::U32);
        let qhi = k.reg(PtxType::U32);
        let flo = k.reg(PtxType::F32);
        let fhi = k.reg(PtxType::F32);
        let wlo = k.reg(PtxType::F32);
        let whi = k.reg(PtxType::F32);
        k.emit(format!("bfe.u32 {qlo}, {qs_w}, {}, 4;", c * 8));
        k.emit(format!("bfe.u32 {qhi}, {qs_w}, {}, 4;", c * 8 + 4));
        k.emit(format!("cvt.rn.f32.u32 {flo}, {qlo};"));
        k.emit(format!("cvt.rn.f32.u32 {fhi}, {qhi};"));
        k.emit(format!("fma.rn.f32 {wlo}, {d1}, {flo}, {neg_m1};"));
        k.emit(format!("fma.rn.f32 {whi}, {d2}, {fhi}, {neg_m2};"));
        lo_f[c as usize] = wlo;
        hi_f[c as usize] = whi;
    }

    let lo_p0 = k.f32_pair_to_bf16x2(lo_f[0], lo_f[1]);
    let lo_p1 = k.f32_pair_to_bf16x2(lo_f[2], lo_f[3]);
    let hi_p0 = k.f32_pair_to_bf16x2(hi_f[0], hi_f[1]);
    let hi_p1 = k.f32_pair_to_bf16x2(hi_f[2], hi_f[3]);

    let out_el_lo = k.reg(PtxType::U32);
    let out_el_hi = k.reg(PtxType::U32);
    let il64 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {il64}, {il}, 6;"));
    k.emit(format!("mad.lo.u32 {out_el_lo}, {sub_l}, 4, {il64};"));
    k.emit(format!("add.u32 {out_el_hi}, {out_el_lo}, 32;"));
    let dst_lo = k.addr_add_u32_elem(dst_ptr, out_el_lo, 2);
    let dst_hi = k.addr_add_u32_elem(dst_ptr, out_el_hi, 2);
    k.emit(format!("st.global.v2.b32 [{dst_lo}], {{{lo_p0}, {lo_p1}}};"));
    k.emit(format!("st.global.v2.b32 [{dst_hi}], {{{hi_p0}, {hi_p1}}};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Shared helper: cooperatively quantize `x_bf16[0..cols]` into dynamic SMEM as Q8_1 blocks of 32:
/// - `smem_xq8`  (`cols` bytes): signed int8 values
/// - `smem_xsc`  (`cols/32 * 4` bytes): per-32-elem `f32` scale (`absmax / 127.0`)
/// - `smem_xsum` (`cols/32 * 4` bytes): per-32-elem `f32` sum (for Q4_K `-dmin * m * sum(x)`)
fn emit_stage_x_q8_1_smem(
    k: &mut PtxKernel,
    x_bf16: PtxReg,
    cols: PtxReg,
    smem_xq8: PtxReg,
    smem_xsc: PtxReg,
    smem_xsum: PtxReg,
    wid: PtxReg,
    lane: PtxReg,
    need_sum: bool,
) {
    let n_sb = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_sb}, {cols}, 5;")); // cols / 32
    let sb = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {sb}, {wid};"));
    let l_lp = k.label("xq8_lp");
    let l_end = k.label("xq8_end");
    let p_done = k.reg(PtxType::Pred);
    k.emit_label(&l_lp);
    k.emit(format!("setp.ge.u32 {p_done}, {sb}, {n_sb};"));
    k.bra_if(p_done, &l_end);

    let x_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {x_idx}, {sb}, 32, {lane};"));
    let xp = k.addr_add_u32_elem(x_bf16, x_idx, 2);
    let xb = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {xb}, [{xp}];"));
    let xu = k.reg(PtxType::U32);
    k.emit(format!("cvt.u32.u16 {xu}, {xb};"));
    k.emit(format!("shl.b32 {xu}, {xu}, 16;"));
    let xf = k.reg(PtxType::F32);
    k.emit(format!("mov.b32 {xf}, {xu};"));

    let ax = k.reg(PtxType::F32);
    k.emit(format!("abs.f32 {ax}, {xf};"));
    let amax = k.warp_reduce_max_f32(ax);
    let p_nz = k.reg(PtxType::Pred);
    k.emit(format!("setp.gt.f32 {p_nz}, {amax}, 0f358637bd;"));
    let inv_r = k.reg(PtxType::F32);
    let inv = k.reg(PtxType::F32);
    let sc = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {inv_r}, 0f42fe0000, {amax};")); // 127.0 / amax
    k.emit(format!("selp.f32 {inv}, {inv_r}, 0f00000000, {p_nz};"));
    k.emit(format!("mul.f32 {sc}, {amax}, 0f3c010204;")); // amax / 127.0

    let qf = k.reg(PtxType::F32);
    let qi = k.reg(PtxType::S32);
    let qc = k.reg(PtxType::S32);
    let qb = k.reg(PtxType::U32);
    k.emit(format!("mul.f32 {qf}, {xf}, {inv};"));
    k.emit(format!("cvt.rni.s32.f32 {qi}, {qf};"));
    k.emit(format!("min.s32 {qc}, {qi}, 127;"));
    k.emit(format!("max.s32 {qc}, {qc}, -127;"));
    k.emit(format!("and.b32 {qb}, {qc}, 255;"));

    let sm_q = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {sm_q}, {smem_xq8}, {x_idx};"));
    k.emit(format!("st.shared.u8 [{sm_q}], {qb};"));

    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let sm_s = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sm_s}, {sb}, 4, {smem_xsc};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{sm_s}], {sc};"));

    if need_sum {
        let sum_f = k.warp_reduce_sum_f32(xf);
        let sm_u = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sm_u}, {sb}, 4, {smem_xsum};"));
        k.emit(format!("@{p_l0} st.shared.f32 [{sm_u}], {sum_f};"));
    }

    k.emit(format!("add.u32 {sb}, {sb}, 4;"));
    k.bra(&l_lp);
    k.emit_label(&l_end);
    k.bar_sync();
}

/// Native PTX `dp4a.s32.s32` T=1 decode GEMV for GGUF `Q4_K` (`144 B / 256 wt`).
/// Grid: `(ceil(rows / 4), 1, 1)`, Block: `128` (4 warps, 1 warp = 1 output row).
/// Dynamic SMEM: `cols + (cols / 32) * 8` bytes.
fn emit_gemv_q4k_t1_bf16(k: &mut PtxKernel) {
    let x_bf16 = k.param_u64("x_bf16");
    let w_q4k = k.param_u64("w_q4k");
    let y_bf16 = k.param_u64("y_bf16");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");

    k.set_maxntid(128);
    let smem = k.dyn_smem_u32();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    let n_sb = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_sb}, {cols}, 5;"));
    let smem_xsc = k.reg(PtxType::U32);
    let smem_xsum = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {smem_xsc}, {smem}, {cols};"));
    k.emit(format!("mad.lo.u32 {smem_xsum}, {n_sb}, 4, {smem_xsc};"));

    emit_stage_x_q8_1_smem(k, x_bf16, cols, smem, smem_xsc, smem_xsum, wid, lane, true);

    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid}, 4, {wid};"));
    let l_done = k.label("gq4k_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {row}, {rows};"));
    k.bra_if(p_oob, &l_done);

    let n_blk = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_blk}, {cols}, 8;")); // cols / 256
    let row_blk_off = k.reg(PtxType::U64);
    let row_boff = k.reg(PtxType::U64);
    let row_ptr = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_blk_off}, {row}, {n_blk};"));
    k.emit(format!("mul.lo.u64 {row_boff}, {row_blk_off}, 144;"));
    k.emit(format!("add.u64 {row_ptr}, {w_q4k}, {row_boff};"));

    let il = k.reg(PtxType::U32);
    let sub_l = k.reg(PtxType::U32);
    let is_lo = k.reg(PtxType::U32);
    let is_hi = k.reg(PtxType::U32);
    let p_sub0 = k.reg(PtxType::Pred);
    k.emit(format!("shr.u32 {il}, {lane}, 3;"));
    k.emit(format!("and.b32 {sub_l}, {lane}, 7;"));
    k.emit(format!("shl.b32 {is_lo}, {il}, 1;"));
    k.emit(format!("add.u32 {is_hi}, {is_lo}, 1;"));
    k.emit(format!("setp.eq.u32 {p_sub0}, {sub_l}, 0;"));

    let qs_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {qs_off}, {lane}, 4, 16;"));
    let il64 = k.reg(PtxType::U32);
    let loc_lo = k.reg(PtxType::U32);
    let loc_hi = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {il64}, {il}, 6;"));
    k.emit(format!("mad.lo.u32 {loc_lo}, {sub_l}, 4, {il64};"));
    k.emit(format!("add.u32 {loc_hi}, {loc_lo}, 32;"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));

    let blk = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {blk}, 0;"));
    let l_blp = k.label("gq4k_blp");
    let l_bend = k.label("gq4k_bend");
    let p_blp = k.reg(PtxType::Pred);
    k.emit_label(&l_blp);
    k.emit(format!("setp.ge.u32 {p_blp}, {blk}, {n_blk};"));
    k.bra_if(p_blp, &l_bend);

    let b64 = k.reg(PtxType::U64);
    let boff = k.reg(PtxType::U64);
    let bp = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {b64}, {blk};"));
    k.emit(format!("mul.lo.u64 {boff}, {b64}, 144;"));
    k.emit(format!("add.u64 {bp}, {row_ptr}, {boff};"));

    let d_h = k.reg(PtxType::B32);
    let sc0 = k.reg(PtxType::U32);
    let sc1 = k.reg(PtxType::U32);
    let sc2 = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.b32 {d_h}, [{bp}];"));
    k.emit(format!("ld.global.nc.u32 {sc0}, [{bp}+4];"));
    k.emit(format!("ld.global.nc.u32 {sc1}, [{bp}+8];"));
    k.emit(format!("ld.global.nc.u32 {sc2}, [{bp}+12];"));
    let (d_f, dmin_f) = k.f16x2_to_f32_pair(d_h);

    let (sc_lo_u, m_lo_u) = unpack_q4k_scale_min_pair(k, sc0, sc1, sc2, is_lo);
    let (sc_hi_u, m_hi_u) = unpack_q4k_scale_min_pair(k, sc0, sc1, sc2, is_hi);

    let qp = k.addr_add_u32_elem(bp, qs_off, 1);
    let qs_w = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {qs_w}, [{qp}];"));
    let q_lo = k.reg(PtxType::B32);
    let q_hi_sh = k.reg(PtxType::B32);
    let q_hi = k.reg(PtxType::B32);
    k.emit(format!("and.b32 {q_lo}, {qs_w}, 0x0f0f0f0f;"));
    k.emit(format!("shr.b32 {q_hi_sh}, {qs_w}, 4;"));
    k.emit(format!("and.b32 {q_hi}, {q_hi_sh}, 0x0f0f0f0f;"));

    let blk256 = k.reg(PtxType::U32);
    let x_ptr_lo = k.reg(PtxType::U32);
    let x_ptr_hi = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {blk256}, {blk}, 8;"));
    k.emit(format!("add.u32 {x_ptr_lo}, {smem}, {blk256};"));
    k.emit(format!("add.u32 {x_ptr_lo}, {x_ptr_lo}, {loc_lo};"));
    k.emit(format!("add.u32 {x_ptr_hi}, {smem}, {blk256};"));
    k.emit(format!("add.u32 {x_ptr_hi}, {x_ptr_hi}, {loc_hi};"));
    let xq_lo = k.reg(PtxType::B32);
    let xq_hi = k.reg(PtxType::B32);
    k.emit(format!("ld.shared.b32 {xq_lo}, [{x_ptr_lo}];"));
    k.emit(format!("ld.shared.b32 {xq_hi}, [{x_ptr_hi}];"));

    let dot_lo = k.reg(PtxType::S32);
    let dot_hi = k.reg(PtxType::S32);
    k.emit(format!("dp4a.s32.s32 {dot_lo}, {q_lo}, {xq_lo}, 0;"));
    k.emit(format!("dp4a.s32.s32 {dot_hi}, {q_hi}, {xq_hi}, 0;"));

    let sb_lo = k.reg(PtxType::U32);
    let sb_hi = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sb_lo}, {blk}, 8, {is_lo};"));
    k.emit(format!("add.u32 {sb_hi}, {sb_lo}, 1;"));
    let xsc_p_lo = k.reg(PtxType::U32);
    let xsc_p_hi = k.reg(PtxType::U32);
    let xsc_lo = k.reg(PtxType::F32);
    let xsc_hi = k.reg(PtxType::F32);
    k.emit(format!("mad.lo.u32 {xsc_p_lo}, {sb_lo}, 4, {smem_xsc};"));
    k.emit(format!("mad.lo.u32 {xsc_p_hi}, {sb_hi}, 4, {smem_xsc};"));
    k.emit(format!("ld.shared.f32 {xsc_lo}, [{xsc_p_lo}];"));
    k.emit(format!("ld.shared.f32 {xsc_hi}, [{xsc_p_hi}];"));

    let dlo_f = k.reg(PtxType::F32);
    let dhi_f = k.reg(PtxType::F32);
    let sclo_f = k.reg(PtxType::F32);
    let schi_f = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.s32 {dlo_f}, {dot_lo};"));
    k.emit(format!("cvt.rn.f32.s32 {dhi_f}, {dot_hi};"));
    k.emit(format!("cvt.rn.f32.u32 {sclo_f}, {sc_lo_u};"));
    k.emit(format!("cvt.rn.f32.u32 {schi_f}, {sc_hi_u};"));

    let t_lo = k.reg(PtxType::F32);
    let t_hi = k.reg(PtxType::F32);
    let t_sum = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {t_lo}, {dlo_f}, {sclo_f};"));
    k.emit(format!("mul.f32 {t_lo}, {t_lo}, {xsc_lo};"));
    k.emit(format!("mul.f32 {t_hi}, {dhi_f}, {schi_f};"));
    k.emit(format!("mul.f32 {t_hi}, {t_hi}, {xsc_hi};"));
    k.emit(format!("add.f32 {t_sum}, {t_lo}, {t_hi};"));
    k.emit(format!("fma.rn.f32 {acc}, {d_f}, {t_sum}, {acc};"));

    // Subtract dmin * (m_lo * x_sum_lo + m_hi * x_sum_hi) once per 8-lane sub-block group.
    let xsum_p_lo = k.reg(PtxType::U32);
    let xsum_p_hi = k.reg(PtxType::U32);
    let xsum_lo = k.reg(PtxType::F32);
    let xsum_hi = k.reg(PtxType::F32);
    k.emit(format!("mad.lo.u32 {xsum_p_lo}, {sb_lo}, 4, {smem_xsum};"));
    k.emit(format!("mad.lo.u32 {xsum_p_hi}, {sb_hi}, 4, {smem_xsum};"));
    k.emit(format!("ld.shared.f32 {xsum_lo}, [{xsum_p_lo}];"));
    k.emit(format!("ld.shared.f32 {xsum_hi}, [{xsum_p_hi}];"));
    let mlo_f = k.reg(PtxType::F32);
    let mhi_f = k.reg(PtxType::F32);
    let m_term = k.reg(PtxType::F32);
    let neg_dmin = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {mlo_f}, {m_lo_u};"));
    k.emit(format!("cvt.rn.f32.u32 {mhi_f}, {m_hi_u};"));
    k.emit(format!("mul.f32 {m_term}, {mlo_f}, {xsum_lo};"));
    k.emit(format!("fma.rn.f32 {m_term}, {mhi_f}, {xsum_hi}, {m_term};"));
    k.emit(format!("neg.f32 {neg_dmin}, {dmin_f};"));
    k.emit(format!("@{p_sub0} fma.rn.f32 {acc}, {neg_dmin}, {m_term}, {acc};"));

    k.emit(format!("add.u32 {blk}, {blk}, 1;"));
    k.bra(&l_blp);
    k.emit_label(&l_bend);

    let total = k.warp_reduce_sum_f32(acc);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let bf_out = k.f32_to_bf16(total);
    let yp = k.addr_add_u32_elem(y_bf16, row, 2);
    k.emit(format!("@{p_l0} st.global.b16 [{yp}], {bf_out};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Native PTX `dp4a.s32.s32` T=1 decode GEMV for GGUF `IQ4_XS` (`136 B / 256 wt`, 4.25 bpw).
/// Grid: `(ceil(rows / 4), 1, 1)`, Block: `128` (4 warps, 1 warp = 1 output row).
/// Dynamic SMEM: `cols + (cols / 32) * 4` bytes.
fn emit_gemv_iq4xs_t1_bf16(k: &mut PtxKernel) {
    let x_bf16 = k.param_u64("x_bf16");
    let w_iq4xs = k.param_u64("w_iq4xs");
    let y_bf16 = k.param_u64("y_bf16");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");

    k.set_maxntid(128);
    let lut_smem = k.static_smem_u32(16);
    let smem = k.dyn_smem_u32();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    // Populate KVALUES_IQ4NL[16] in static SMEM (4 x u32 stores by threads 0..3).
    let kvals: [u32; 4] = [
        u32::from_le_bytes([-127i8 as u8, -104i8 as u8, -83i8 as u8, -65i8 as u8]),
        u32::from_le_bytes([-49i8 as u8, -35i8 as u8, -22i8 as u8, -10i8 as u8]),
        u32::from_le_bytes([1u8, 13u8, 25u8, 38u8]),
        u32::from_le_bytes([53u8, 69u8, 89u8, 113u8]),
    ];
    for (idx, word) in kvals.iter().enumerate() {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_t}, {tid}, {idx};"));
        k.emit(format!("@{p_t} st.shared.u32 [{lut_smem}+{}], {word};", idx * 4));
    }

    let smem_xsc = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {smem_xsc}, {smem}, {cols};"));
    emit_stage_x_q8_1_smem(k, x_bf16, cols, smem, smem_xsc, smem_xsc, wid, lane, false);

    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid}, 4, {wid};"));
    let l_done = k.label("giq4_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {row}, {rows};"));
    k.bra_if(p_oob, &l_done);

    let n_blk = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_blk}, {cols}, 8;")); // cols / 256
    let row_blk_off = k.reg(PtxType::U64);
    let row_boff = k.reg(PtxType::U64);
    let row_ptr = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_blk_off}, {row}, {n_blk};"));
    k.emit(format!("mul.lo.u64 {row_boff}, {row_blk_off}, 136;"));
    k.emit(format!("add.u64 {row_ptr}, {w_iq4xs}, {row_boff};"));

    // lane = 0..31 -> ib = lane >> 2 (0..7), sub_l = lane & 3 (0..3).
    let ib = k.reg(PtxType::U32);
    let sub_l = k.reg(PtxType::U32);
    let ib_sh4 = k.reg(PtxType::U32);
    let ib_sh2 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {ib}, {lane}, 2;"));
    k.emit(format!("and.b32 {sub_l}, {lane}, 3;"));
    k.emit(format!("shl.b32 {ib_sh4}, {ib}, 2;")); // ib * 4 bits in scales_l u32
    k.emit(format!("shl.b32 {ib_sh2}, {ib}, 1;")); // ib * 2 bits in scales_h u16

    let qs_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {qs_off}, {lane}, 4, 8;"));
    let ib32 = k.reg(PtxType::U32);
    let loc_lo = k.reg(PtxType::U32);
    let loc_hi = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {ib32}, {ib}, 5;"));
    k.emit(format!("mad.lo.u32 {loc_lo}, {sub_l}, 4, {ib32};"));
    k.emit(format!("add.u32 {loc_hi}, {loc_lo}, 16;"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));

    let blk = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {blk}, 0;"));
    let l_blp = k.label("giq4_blp");
    let l_bend = k.label("giq4_bend");
    let p_blp = k.reg(PtxType::Pred);
    k.emit_label(&l_blp);
    k.emit(format!("setp.ge.u32 {p_blp}, {blk}, {n_blk};"));
    k.bra_if(p_blp, &l_bend);

    let b64 = k.reg(PtxType::U64);
    let boff = k.reg(PtxType::U64);
    let bp = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {b64}, {blk};"));
    k.emit(format!("mul.lo.u64 {boff}, {b64}, 136;"));
    k.emit(format!("add.u64 {bp}, {row_ptr}, {boff};"));

    let hdr0 = k.reg(PtxType::B32);
    let sl_u32 = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.b32 {hdr0}, [{bp}];")); // lo16 = d (f16), hi16 = scales_h (u16)
    k.emit(format!("ld.global.nc.u32 {sl_u32}, [{bp}+4];"));
    let (d_f, _) = k.f16x2_to_f32_pair(hdr0);
    let sh_u32 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {sh_u32}, {hdr0}, 16;"));

    let ls_lo = k.reg(PtxType::U32);
    let ls_hi = k.reg(PtxType::U32);
    let ls_u = k.reg(PtxType::U32);
    let ls_s = k.reg(PtxType::S32);
    let ls_f = k.reg(PtxType::F32);
    let dl = k.reg(PtxType::F32);
    k.emit(format!("shr.u32 {ls_lo}, {sl_u32}, {ib_sh4};"));
    k.emit(format!("and.b32 {ls_lo}, {ls_lo}, 15;"));
    k.emit(format!("shr.u32 {ls_hi}, {sh_u32}, {ib_sh2};"));
    k.emit(format!("and.b32 {ls_hi}, {ls_hi}, 3;"));
    k.emit(format!("shl.b32 {ls_hi}, {ls_hi}, 4;"));
    k.emit(format!("or.b32 {ls_u}, {ls_lo}, {ls_hi};"));
    k.emit(format!("sub.s32 {ls_s}, {ls_u}, 32;"));
    k.emit(format!("cvt.rn.f32.s32 {ls_f}, {ls_s};"));
    k.emit(format!("mul.f32 {dl}, {d_f}, {ls_f};"));

    let qp = k.addr_add_u32_elem(bp, qs_off, 1);
    let qs_w = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {qs_w}, [{qp}];"));

    let w_lo = k.reg(PtxType::B32);
    let w_hi = k.reg(PtxType::B32);
    k.emit(format!("mov.b32 {w_lo}, 0;"));
    k.emit(format!("mov.b32 {w_hi}, 0;"));
    for c in 0..4u32 {
        let n_lo = k.reg(PtxType::U32);
        let n_hi = k.reg(PtxType::U32);
        let p_lo = k.reg(PtxType::U32);
        let p_hi = k.reg(PtxType::U32);
        let b_lo = k.reg(PtxType::U32);
        let b_hi = k.reg(PtxType::U32);
        k.emit(format!("bfe.u32 {n_lo}, {qs_w}, {}, 4;", c * 8));
        k.emit(format!("bfe.u32 {n_hi}, {qs_w}, {}, 4;", c * 8 + 4));
        k.emit(format!("add.u32 {p_lo}, {lut_smem}, {n_lo};"));
        k.emit(format!("add.u32 {p_hi}, {lut_smem}, {n_hi};"));
        k.emit(format!("ld.shared.u8 {b_lo}, [{p_lo}];"));
        k.emit(format!("ld.shared.u8 {b_hi}, [{p_hi}];"));
        if c > 0 {
            let s_lo = k.reg(PtxType::B32);
            let s_hi = k.reg(PtxType::B32);
            k.emit(format!("shl.b32 {s_lo}, {b_lo}, {};", c * 8));
            k.emit(format!("shl.b32 {s_hi}, {b_hi}, {};", c * 8));
            k.emit(format!("or.b32 {w_lo}, {w_lo}, {s_lo};"));
            k.emit(format!("or.b32 {w_hi}, {w_hi}, {s_hi};"));
        } else {
            k.emit(format!("mov.b32 {w_lo}, {b_lo};"));
            k.emit(format!("mov.b32 {w_hi}, {b_hi};"));
        }
    }

    let blk256 = k.reg(PtxType::U32);
    let x_ptr_lo = k.reg(PtxType::U32);
    let x_ptr_hi = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {blk256}, {blk}, 8;"));
    k.emit(format!("add.u32 {x_ptr_lo}, {smem}, {blk256};"));
    k.emit(format!("add.u32 {x_ptr_lo}, {x_ptr_lo}, {loc_lo};"));
    k.emit(format!("add.u32 {x_ptr_hi}, {smem}, {blk256};"));
    k.emit(format!("add.u32 {x_ptr_hi}, {x_ptr_hi}, {loc_hi};"));
    let xq_lo = k.reg(PtxType::B32);
    let xq_hi = k.reg(PtxType::B32);
    k.emit(format!("ld.shared.b32 {xq_lo}, [{x_ptr_lo}];"));
    k.emit(format!("ld.shared.b32 {xq_hi}, [{x_ptr_hi}];"));

    let dot = k.reg(PtxType::S32);
    k.emit(format!("dp4a.s32.s32 {dot}, {w_lo}, {xq_lo}, 0;"));
    k.emit(format!("dp4a.s32.s32 {dot}, {w_hi}, {xq_hi}, {dot};"));

    let sb_idx = k.reg(PtxType::U32);
    let xsc_p = k.reg(PtxType::U32);
    let xsc = k.reg(PtxType::F32);
    k.emit(format!("mad.lo.u32 {sb_idx}, {blk}, 8, {ib};"));
    k.emit(format!("mad.lo.u32 {xsc_p}, {sb_idx}, 4, {smem_xsc};"));
    k.emit(format!("ld.shared.f32 {xsc}, [{xsc_p}];"));

    let dot_f = k.reg(PtxType::F32);
    let sc_tot = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.s32 {dot_f}, {dot};"));
    k.emit(format!("mul.f32 {sc_tot}, {dl}, {xsc};"));
    k.emit(format!("fma.rn.f32 {acc}, {dot_f}, {sc_tot}, {acc};"));

    k.emit(format!("add.u32 {blk}, {blk}, 1;"));
    k.bra(&l_blp);
    k.emit_label(&l_bend);

    let total = k.warp_reduce_sum_f32(acc);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let bf_out = k.f32_to_bf16(total);
    let yp = k.addr_add_u32_elem(y_bf16, row, 2);
    k.emit(format!("@{p_l0} st.global.b16 [{yp}], {bf_out};"));

    k.emit_label(&l_done);
    k.ret();
}

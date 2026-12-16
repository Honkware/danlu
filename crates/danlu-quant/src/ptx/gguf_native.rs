use super::builder::{PtxKernel, PtxModule, PtxReg, PtxTarget, PtxType};

pub fn build_gguf_native_module(target: PtxTarget) -> String {
    let mut m = PtxModule::new(target);

    m.add_kernel("dequant_q4k_to_bf16", emit_dequant_q4k_to_bf16);
    m.add_kernel("gemv_q4k_t1_bf16", emit_gemv_q4k_t1_bf16);
    m.add_kernel("gemv_iq4xs_t1_bf16", emit_gemv_iq4xs_t1_bf16);
    m.add_kernel("dequant_q5k_to_bf16", emit_dequant_q5k_to_bf16);
    m.add_kernel("gemv_q5k_t1_bf16", emit_gemv_q5k_t1_bf16);
    m.add_kernel("dequant_q6k_to_bf16", emit_dequant_q6k_to_bf16);
    m.add_kernel("gemv_q6k_t1_bf16", emit_gemv_q6k_t1_bf16);
    m.add_kernel("dequant_q8_0_to_bf16", emit_dequant_q8_0_to_bf16);
    m.add_kernel("gemv_q8_0_t1_bf16", emit_gemv_q8_0_t1_bf16);
    m.add_kernel("quantize_x_bf16_to_q8_1", emit_quantize_x_bf16_to_q8_1);
    m.add_kernel("quantize_x_bf16_to_q8_1_batch", emit_quantize_x_bf16_to_q8_1_batch);
    m.add_kernel("gemv_q4k_q8_1_t1_bf16", emit_gemv_q4k_q8_1_t1_bf16);
    m.add_kernel("gemv_q4k_q8_1_swiglu_t1_bf16", emit_gemv_q4k_q8_1_swiglu_t1_bf16);
    m.add_kernel("gemv_q4k_q8_1_kway2_t1_bf16", emit_gemv_q4k_q8_1_kway2_t1_bf16);
    m.add_kernel("gemv_q6k_q8_1_t1_bf16", emit_gemv_q6k_q8_1_t1_bf16);
    m.add_kernel("gemm_q4k_q8_1_mt8_bf16", emit_gemm_q4k_q8_1_mt8_bf16);
    m.add_kernel("gemm_q6k_q8_1_mt8_bf16", emit_gemm_q6k_q8_1_mt8_bf16);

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
#[allow(clippy::too_many_arguments)]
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

/// GPU-side `Q5_K` (176 B / 256 weights) -> BF16 (512 B / 256 weights) dequantizer.
/// Matches `BlockQ5K::dequantize_block` bit-for-bit.
/// Grid: `(ceil(num_blocks / 4), 1, 1)`, Block: `128` (4 warps, 1 warp = 1 `BlockQ5K`).
fn emit_dequant_q5k_to_bf16(k: &mut PtxKernel) {
    let src_q5k = k.param_u64("src_q5k");
    let dst_bf16 = k.param_u64("dst_bf16");
    let num_blocks = k.param_u32("num_blocks");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    let blk = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {blk}, {cid}, 4, {wid};"));
    let l_done = k.label("dq5k_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {blk}, {num_blocks};"));
    k.bra_if(p_oob, &l_done);

    let blk64 = k.reg(PtxType::U64);
    let src_off = k.reg(PtxType::U64);
    let blk_ptr = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {blk64}, {blk};"));
    k.emit(format!("mul.lo.u64 {src_off}, {blk64}, 176;"));
    k.emit(format!("add.u64 {blk_ptr}, {src_q5k}, {src_off};"));

    let dst_off = k.reg(PtxType::U64);
    let dst_ptr = k.reg(PtxType::U64);
    k.emit(format!("shl.b64 {dst_off}, {blk64}, 9;"));
    k.emit(format!("add.u64 {dst_ptr}, {dst_bf16}, {dst_off};"));

    let d_h = k.reg(PtxType::B32);
    let sc0 = k.reg(PtxType::U32);
    let sc1 = k.reg(PtxType::U32);
    let sc2 = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.b32 {d_h}, [{blk_ptr}];"));
    k.emit(format!("ld.global.nc.u32 {sc0}, [{blk_ptr}+4];"));
    k.emit(format!("ld.global.nc.u32 {sc1}, [{blk_ptr}+8];"));
    k.emit(format!("ld.global.nc.u32 {sc2}, [{blk_ptr}+12];"));
    let (d_f, dmin_f) = k.f16x2_to_f32_pair(d_h);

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

    let qh_off = k.reg(PtxType::U32);
    let qs_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {qh_off}, {sub_l}, 4, 16;"));
    k.emit(format!("mad.lo.u32 {qs_off}, {lane}, 4, 48;"));
    let qh_ptr = k.addr_add_u32_elem(blk_ptr, qh_off, 1);
    let qs_ptr = k.addr_add_u32_elem(blk_ptr, qs_off, 1);
    let qh_w = k.reg(PtxType::U32);
    let qs_w = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {qh_w}, [{qh_ptr}];"));
    k.emit(format!("ld.global.nc.u32 {qs_w}, [{qs_ptr}];"));

    let sh_u1 = k.reg(PtxType::U32);
    let sh_u2 = k.reg(PtxType::U32);
    let qh_s1 = k.reg(PtxType::U32);
    let qh_s2 = k.reg(PtxType::U32);
    let qh_b1 = k.reg(PtxType::U32);
    let qh_b2 = k.reg(PtxType::U32);
    let q_lo_n = k.reg(PtxType::U32);
    let q_hi_s = k.reg(PtxType::U32);
    let q_hi_n = k.reg(PtxType::U32);
    let q_lo_5 = k.reg(PtxType::U32);
    let q_hi_5 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {sh_u1}, {il}, 1;"));
    k.emit(format!("add.u32 {sh_u2}, {sh_u1}, 1;"));
    k.emit(format!("shr.u32 {qh_s1}, {qh_w}, {sh_u1};"));
    k.emit(format!("shr.u32 {qh_s2}, {qh_w}, {sh_u2};"));
    k.emit(format!("and.b32 {qh_b1}, {qh_s1}, 0x01010101;"));
    k.emit(format!("and.b32 {qh_b2}, {qh_s2}, 0x01010101;"));
    k.emit(format!("shl.b32 {qh_b1}, {qh_b1}, 4;"));
    k.emit(format!("shl.b32 {qh_b2}, {qh_b2}, 4;"));
    k.emit(format!("and.b32 {q_lo_n}, {qs_w}, 0x0f0f0f0f;"));
    k.emit(format!("shr.u32 {q_hi_s}, {qs_w}, 4;"));
    k.emit(format!("and.b32 {q_hi_n}, {q_hi_s}, 0x0f0f0f0f;"));
    k.emit(format!("or.b32 {q_lo_5}, {q_lo_n}, {qh_b1};"));
    k.emit(format!("or.b32 {q_hi_5}, {q_hi_n}, {qh_b2};"));

    let mut lo_f = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    let mut hi_f = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for c in 0..4u32 {
        let qlo = k.reg(PtxType::U32);
        let qhi = k.reg(PtxType::U32);
        let flo = k.reg(PtxType::F32);
        let fhi = k.reg(PtxType::F32);
        let wlo = k.reg(PtxType::F32);
        let whi = k.reg(PtxType::F32);
        k.emit(format!("bfe.u32 {qlo}, {q_lo_5}, {}, 5;", c * 8));
        k.emit(format!("bfe.u32 {qhi}, {q_hi_5}, {}, 5;", c * 8));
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

/// Native PTX `dp4a.s32.s32` T=1 decode GEMV for GGUF `Q5_K` (`176 B / 256 wt`).
/// Grid: `(ceil(rows / 4), 1, 1)`, Block: `128` (4 warps, 1 warp = 1 output row).
/// Dynamic SMEM: `cols + (cols / 32) * 8` bytes.
fn emit_gemv_q5k_t1_bf16(k: &mut PtxKernel) {
    let x_bf16 = k.param_u64("x_bf16");
    let w_q5k = k.param_u64("w_q5k");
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
    let l_done = k.label("gq5k_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {row}, {rows};"));
    k.bra_if(p_oob, &l_done);

    let n_blk = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_blk}, {cols}, 8;"));
    let row_blk_off = k.reg(PtxType::U64);
    let row_boff = k.reg(PtxType::U64);
    let row_ptr = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_blk_off}, {row}, {n_blk};"));
    k.emit(format!("mul.lo.u64 {row_boff}, {row_blk_off}, 176;"));
    k.emit(format!("add.u64 {row_ptr}, {w_q5k}, {row_boff};"));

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

    let sh_u1 = k.reg(PtxType::U32);
    let sh_u2 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {sh_u1}, {il}, 1;"));
    k.emit(format!("add.u32 {sh_u2}, {sh_u1}, 1;"));

    let qh_off = k.reg(PtxType::U32);
    let qs_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {qh_off}, {sub_l}, 4, 16;"));
    k.emit(format!("mad.lo.u32 {qs_off}, {lane}, 4, 48;"));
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
    let l_blp = k.label("gq5k_blp");
    let l_bend = k.label("gq5k_bend");
    let p_blp = k.reg(PtxType::Pred);
    k.emit_label(&l_blp);
    k.emit(format!("setp.ge.u32 {p_blp}, {blk}, {n_blk};"));
    k.bra_if(p_blp, &l_bend);

    let b64 = k.reg(PtxType::U64);
    let boff = k.reg(PtxType::U64);
    let bp = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {b64}, {blk};"));
    k.emit(format!("mul.lo.u64 {boff}, {b64}, 176;"));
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

    let qhp = k.addr_add_u32_elem(bp, qh_off, 1);
    let qp = k.addr_add_u32_elem(bp, qs_off, 1);
    let qh_w = k.reg(PtxType::U32);
    let qs_w = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {qh_w}, [{qhp}];"));
    k.emit(format!("ld.global.nc.u32 {qs_w}, [{qp}];"));

    let qh_s1 = k.reg(PtxType::U32);
    let qh_s2 = k.reg(PtxType::U32);
    let qh_b1 = k.reg(PtxType::U32);
    let qh_b2 = k.reg(PtxType::U32);
    let q_lo_n = k.reg(PtxType::U32);
    let q_hi_s = k.reg(PtxType::U32);
    let q_hi_n = k.reg(PtxType::U32);
    let q_lo = k.reg(PtxType::B32);
    let q_hi = k.reg(PtxType::B32);
    k.emit(format!("shr.u32 {qh_s1}, {qh_w}, {sh_u1};"));
    k.emit(format!("shr.u32 {qh_s2}, {qh_w}, {sh_u2};"));
    k.emit(format!("and.b32 {qh_b1}, {qh_s1}, 0x01010101;"));
    k.emit(format!("and.b32 {qh_b2}, {qh_s2}, 0x01010101;"));
    k.emit(format!("shl.b32 {qh_b1}, {qh_b1}, 4;"));
    k.emit(format!("shl.b32 {qh_b2}, {qh_b2}, 4;"));
    k.emit(format!("and.b32 {q_lo_n}, {qs_w}, 0x0f0f0f0f;"));
    k.emit(format!("shr.u32 {q_hi_s}, {qs_w}, 4;"));
    k.emit(format!("and.b32 {q_hi_n}, {q_hi_s}, 0x0f0f0f0f;"));
    k.emit(format!("or.b32 {q_lo}, {q_lo_n}, {qh_b1};"));
    k.emit(format!("or.b32 {q_hi}, {q_hi_n}, {qh_b2};"));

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

/// GPU-side `Q6_K` (210 B / 256 weights) -> BF16 (512 B / 256 weights) dequantizer.
/// Matches `BlockQ6K::dequantize_block` bit-for-bit using 2-byte-aligned global loads.
/// Grid: `(ceil(num_blocks / 4), 1, 1)`, Block: `128` (4 warps, 1 warp = 1 `BlockQ6K`).
fn emit_dequant_q6k_to_bf16(k: &mut PtxKernel) {
    let src_q6k = k.param_u64("src_q6k");
    let dst_bf16 = k.param_u64("dst_bf16");
    let num_blocks = k.param_u32("num_blocks");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    let blk = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {blk}, {cid}, 4, {wid};"));
    let l_done = k.label("dq6k_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {blk}, {num_blocks};"));
    k.bra_if(p_oob, &l_done);

    let blk64 = k.reg(PtxType::U64);
    let src_off = k.reg(PtxType::U64);
    let blk_ptr = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {blk64}, {blk};"));
    k.emit(format!("mul.lo.u64 {src_off}, {blk64}, 210;"));
    k.emit(format!("add.u64 {blk_ptr}, {src_q6k}, {src_off};"));

    let dst_off = k.reg(PtxType::U64);
    let dst_ptr = k.reg(PtxType::U64);
    k.emit(format!("shl.b64 {dst_off}, {blk64}, 9;"));
    k.emit(format!("add.u64 {dst_ptr}, {dst_bf16}, {dst_off};"));

    let d_b16 = k.reg(PtxType::B16);
    let d_f = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.b16 {d_b16}, [{blk_ptr}+208];"));
    k.emit(format!("cvt.f32.f16 {d_f}, {d_b16};"));

    let n_idx = k.reg(PtxType::U32);
    let is_idx = k.reg(PtxType::U32);
    let sub_l = k.reg(PtxType::U32);
    let is16 = k.reg(PtxType::U32);
    let l0 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_idx}, {lane}, 4;"));
    k.emit(format!("shr.u32 {is_idx}, {lane}, 3;"));
    k.emit(format!("and.b32 {is_idx}, {is_idx}, 1;"));
    k.emit(format!("and.b32 {sub_l}, {lane}, 7;"));
    k.emit(format!("shl.b32 {is16}, {is_idx}, 4;"));
    k.emit(format!("mad.lo.u32 {l0}, {sub_l}, 2, {is16};"));

    let ql_off0 = k.reg(PtxType::U32);
    let ql_off1 = k.reg(PtxType::U32);
    let qh_off = k.reg(PtxType::U32);
    let sc_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {ql_off0}, {n_idx}, 64, {l0};"));
    k.emit(format!("add.u32 {ql_off1}, {ql_off0}, 32;"));
    k.emit(format!("mad.lo.u32 {qh_off}, {n_idx}, 32, {l0};"));
    k.emit(format!("add.u32 {qh_off}, {qh_off}, 128;"));
    k.emit(format!("mad.lo.u32 {sc_off}, {n_idx}, 8, {is_idx};"));
    k.emit(format!("add.u32 {sc_off}, {sc_off}, 192;"));

    let p_ql0 = k.addr_add_u32_elem(blk_ptr, ql_off0, 1);
    let p_ql1 = k.addr_add_u32_elem(blk_ptr, ql_off1, 1);
    let p_qh = k.addr_add_u32_elem(blk_ptr, qh_off, 1);
    let p_sc = k.addr_add_u32_elem(blk_ptr, sc_off, 1);
    let ql0_16 = k.reg(PtxType::U32);
    let ql1_16 = k.reg(PtxType::U32);
    let qh_16 = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u16 {ql0_16}, [{p_ql0}];"));
    k.emit(format!("ld.global.nc.u16 {ql1_16}, [{p_ql1}];"));
    k.emit(format!("ld.global.nc.u16 {qh_16}, [{p_qh}];"));

    let mut ds = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for q in 0..4u32 {
        let sc_s = k.reg(PtxType::S32);
        let sc_f = k.reg(PtxType::F32);
        let d_sc = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.s8 {sc_s}, [{p_sc}+{}];", q * 2));
        k.emit(format!("cvt.rn.f32.s32 {sc_f}, {sc_s};"));
        k.emit(format!("mul.f32 {d_sc}, {d_f}, {sc_f};"));
        ds[q as usize] = d_sc;
    }

    let y_base = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {y_base}, {n_idx}, 128, {l0};"));

    let mut quarter_packed = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
    for quarter in 0..4usize {
        let src_ql = if quarter % 2 == 0 { ql0_16 } else { ql1_16 };
        let ql_shift_base = if quarter < 2 { 0u32 } else { 4u32 };
        let qh_shift_base = (quarter as u32) * 2;
        let mut wf = [PtxReg { id: 0, ty: PtxType::F32 }; 2];
        for c in 0..2u32 {
            let ql_n = k.reg(PtxType::U32);
            let qh_b = k.reg(PtxType::U32);
            let qh_4 = k.reg(PtxType::U32);
            let q_u = k.reg(PtxType::U32);
            let q_s = k.reg(PtxType::S32);
            let q_f = k.reg(PtxType::F32);
            let w_val = k.reg(PtxType::F32);
            k.emit(format!("bfe.u32 {ql_n}, {src_ql}, {}, 4;", c * 8 + ql_shift_base));
            k.emit(format!("bfe.u32 {qh_b}, {qh_16}, {}, 2;", c * 8 + qh_shift_base));
            k.emit(format!("shl.b32 {qh_4}, {qh_b}, 4;"));
            k.emit(format!("or.b32 {q_u}, {ql_n}, {qh_4};"));
            k.emit(format!("sub.s32 {q_s}, {q_u}, 32;"));
            k.emit(format!("cvt.rn.f32.s32 {q_f}, {q_s};"));
            k.emit(format!("mul.f32 {w_val}, {}, {q_f};", ds[quarter]));
            wf[c as usize] = w_val;
        }
        quarter_packed[quarter] = k.f32_pair_to_bf16x2(wf[0], wf[1]);
    }

    for quarter in 0..4u32 {
        let y_el = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {y_el}, {y_base}, {};", quarter * 32));
        let yp = k.addr_add_u32_elem(dst_ptr, y_el, 2);
        k.emit(format!("st.global.b32 [{yp}], {};", quarter_packed[quarter as usize]));
    }

    k.emit_label(&l_done);
    k.ret();
}

/// Native PTX `dp4a.s32.s32` T=1 decode GEMV for GGUF `Q6_K` (`210 B / 256 wt`).
/// Grid: `(ceil(rows / 4), 1, 1)`, Block: `128` (4 warps, 1 warp = 1 output row).
/// Dynamic SMEM: `cols + (cols / 32) * 4` bytes.
fn emit_gemv_q6k_t1_bf16(k: &mut PtxKernel) {
    let x_bf16 = k.param_u64("x_bf16");
    let w_q6k = k.param_u64("w_q6k");
    let y_bf16 = k.param_u64("y_bf16");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");

    k.set_maxntid(128);
    let smem = k.dyn_smem_u32();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    let smem_xsc = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {smem_xsc}, {smem}, {cols};"));
    emit_stage_x_q8_1_smem(k, x_bf16, cols, smem, smem_xsc, smem_xsc, wid, lane, false);

    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid}, 4, {wid};"));
    let l_done = k.label("gq6k_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {row}, {rows};"));
    k.bra_if(p_oob, &l_done);

    let n_blk = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_blk}, {cols}, 8;"));
    let row_blk_off = k.reg(PtxType::U64);
    let row_boff = k.reg(PtxType::U64);
    let row_ptr = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_blk_off}, {row}, {n_blk};"));
    k.emit(format!("mul.lo.u64 {row_boff}, {row_blk_off}, 210;"));
    k.emit(format!("add.u64 {row_ptr}, {w_q6k}, {row_boff};"));

    let n_idx = k.reg(PtxType::U32);
    let is_idx = k.reg(PtxType::U32);
    let sub_l = k.reg(PtxType::U32);
    let is16 = k.reg(PtxType::U32);
    let l0 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_idx}, {lane}, 4;"));
    k.emit(format!("shr.u32 {is_idx}, {lane}, 3;"));
    k.emit(format!("and.b32 {is_idx}, {is_idx}, 1;"));
    k.emit(format!("and.b32 {sub_l}, {lane}, 7;"));
    k.emit(format!("shl.b32 {is16}, {is_idx}, 4;"));
    k.emit(format!("mad.lo.u32 {l0}, {sub_l}, 2, {is16};"));

    let ql_off0 = k.reg(PtxType::U32);
    let ql_off1 = k.reg(PtxType::U32);
    let qh_off = k.reg(PtxType::U32);
    let sc_off = k.reg(PtxType::U32);
    let y_loc = k.reg(PtxType::U32);
    let sb_base = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {ql_off0}, {n_idx}, 64, {l0};"));
    k.emit(format!("add.u32 {ql_off1}, {ql_off0}, 32;"));
    k.emit(format!("mad.lo.u32 {qh_off}, {n_idx}, 32, {l0};"));
    k.emit(format!("add.u32 {qh_off}, {qh_off}, 128;"));
    k.emit(format!("mad.lo.u32 {sc_off}, {n_idx}, 8, {is_idx};"));
    k.emit(format!("add.u32 {sc_off}, {sc_off}, 192;"));
    k.emit(format!("mad.lo.u32 {y_loc}, {n_idx}, 128, {l0};"));
    k.emit(format!("shl.b32 {sb_base}, {n_idx}, 2;"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));

    let blk = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {blk}, 0;"));
    let l_blp = k.label("gq6k_blp");
    let l_bend = k.label("gq6k_bend");
    let p_blp = k.reg(PtxType::Pred);
    k.emit_label(&l_blp);
    k.emit(format!("setp.ge.u32 {p_blp}, {blk}, {n_blk};"));
    k.bra_if(p_blp, &l_bend);

    let b64 = k.reg(PtxType::U64);
    let boff = k.reg(PtxType::U64);
    let bp = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {b64}, {blk};"));
    k.emit(format!("mul.lo.u64 {boff}, {b64}, 210;"));
    k.emit(format!("add.u64 {bp}, {row_ptr}, {boff};"));

    let d_b16 = k.reg(PtxType::B16);
    let d_f = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.b16 {d_b16}, [{bp}+208];"));
    k.emit(format!("cvt.f32.f16 {d_f}, {d_b16};"));

    let p_ql0 = k.addr_add_u32_elem(bp, ql_off0, 1);
    let p_ql1 = k.addr_add_u32_elem(bp, ql_off1, 1);
    let p_qh = k.addr_add_u32_elem(bp, qh_off, 1);
    let p_sc = k.addr_add_u32_elem(bp, sc_off, 1);
    let ql0_16 = k.reg(PtxType::U32);
    let ql1_16 = k.reg(PtxType::U32);
    let qh_16 = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u16 {ql0_16}, [{p_ql0}];"));
    k.emit(format!("ld.global.nc.u16 {ql1_16}, [{p_ql1}];"));
    k.emit(format!("ld.global.nc.u16 {qh_16}, [{p_qh}];"));

    let blk256 = k.reg(PtxType::U32);
    let x_blk_base = k.reg(PtxType::U32);
    let blk8 = k.reg(PtxType::U32);
    let sb_blk = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {blk256}, {blk}, 8;"));
    k.emit(format!("add.u32 {x_blk_base}, {smem}, {blk256};"));
    k.emit(format!("add.u32 {x_blk_base}, {x_blk_base}, {y_loc};"));
    k.emit(format!("shl.b32 {blk8}, {blk}, 3;"));
    k.emit(format!("add.u32 {sb_blk}, {blk8}, {sb_base};"));

    let blk_acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {blk_acc}, 0f00000000;"));

    for quarter in 0..4u32 {
        let src_ql = if quarter % 2 == 0 { ql0_16 } else { ql1_16 };
        let ql_shift_base = if quarter < 2 { 0u32 } else { 4u32 };
        let qh_shift_base = quarter * 2;

        let mut q_bytes = [PtxReg { id: 0, ty: PtxType::U32 }; 2];
        for c in 0..2u32 {
            let ql_n = k.reg(PtxType::U32);
            let qh_b = k.reg(PtxType::U32);
            let qh_4 = k.reg(PtxType::U32);
            let q_u = k.reg(PtxType::U32);
            let q_s = k.reg(PtxType::S32);
            let q_b = k.reg(PtxType::U32);
            k.emit(format!("bfe.u32 {ql_n}, {src_ql}, {}, 4;", c * 8 + ql_shift_base));
            k.emit(format!("bfe.u32 {qh_b}, {qh_16}, {}, 2;", c * 8 + qh_shift_base));
            k.emit(format!("shl.b32 {qh_4}, {qh_b}, 4;"));
            k.emit(format!("or.b32 {q_u}, {ql_n}, {qh_4};"));
            k.emit(format!("sub.s32 {q_s}, {q_u}, 32;"));
            k.emit(format!("and.b32 {q_b}, {q_s}, 0xff;"));
            q_bytes[c as usize] = q_b;
        }
        let q_b1_sh = k.reg(PtxType::U32);
        let q_pk = k.reg(PtxType::B32);
        k.emit(format!("shl.b32 {q_b1_sh}, {}, 8;", q_bytes[1]));
        k.emit(format!("or.b32 {q_pk}, {}, {q_b1_sh};", q_bytes[0]));

        let x_sp = k.reg(PtxType::U32);
        let x_u16 = k.reg(PtxType::B32);
        k.emit(format!("add.u32 {x_sp}, {x_blk_base}, {};", quarter * 32));
        k.emit(format!("ld.shared.u16 {x_u16}, [{x_sp}];"));

        let dot_q = k.reg(PtxType::S32);
        k.emit(format!("dp4a.s32.s32 {dot_q}, {q_pk}, {x_u16}, 0;"));

        let sc_s = k.reg(PtxType::S32);
        let sc_f = k.reg(PtxType::F32);
        let sb_q = k.reg(PtxType::U32);
        let xsc_p = k.reg(PtxType::U32);
        let xsc_q = k.reg(PtxType::F32);
        let dot_f = k.reg(PtxType::F32);
        let sc_tot = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.s8 {sc_s}, [{p_sc}+{}];", quarter * 2));
        k.emit(format!("cvt.rn.f32.s32 {sc_f}, {sc_s};"));
        k.emit(format!("add.u32 {sb_q}, {sb_blk}, {quarter};"));
        k.emit(format!("mad.lo.u32 {xsc_p}, {sb_q}, 4, {smem_xsc};"));
        k.emit(format!("ld.shared.f32 {xsc_q}, [{xsc_p}];"));
        k.emit(format!("cvt.rn.f32.s32 {dot_f}, {dot_q};"));
        k.emit(format!("mul.f32 {sc_tot}, {sc_f}, {xsc_q};"));
        k.emit(format!("fma.rn.f32 {blk_acc}, {dot_f}, {sc_tot}, {blk_acc};"));
    }

    k.emit(format!("fma.rn.f32 {acc}, {d_f}, {blk_acc}, {acc};"));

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

/// GPU-side `Q8_0` (34 B / 32 weights) -> BF16 (64 B / 32 weights) dequantizer.
/// Matches `BlockQ8_0::dequantize_block` bit-for-bit using 2-byte-aligned `d` and `s8` `qs` loads.
/// Grid: `(ceil(num_blocks / 4), 1, 1)`, Block: `128` (4 warps, 1 warp = 1 `BlockQ8_0`).
fn emit_dequant_q8_0_to_bf16(k: &mut PtxKernel) {
    let src_q8_0 = k.param_u64("src_q8_0");
    let dst_bf16 = k.param_u64("dst_bf16");
    let num_blocks = k.param_u32("num_blocks");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    let blk = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {blk}, {cid}, 4, {wid};"));
    let l_done = k.label("dq8_0_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {blk}, {num_blocks};"));
    k.bra_if(p_oob, &l_done);

    let blk64 = k.reg(PtxType::U64);
    let src_off = k.reg(PtxType::U64);
    let blk_ptr = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {blk64}, {blk};"));
    k.emit(format!("mul.lo.u64 {src_off}, {blk64}, 34;"));
    k.emit(format!("add.u64 {blk_ptr}, {src_q8_0}, {src_off};"));

    let dst_off = k.reg(PtxType::U64);
    let dst_ptr = k.reg(PtxType::U64);
    k.emit(format!("shl.b64 {dst_off}, {blk64}, 6;"));
    k.emit(format!("add.u64 {dst_ptr}, {dst_bf16}, {dst_off};"));

    let d_b16 = k.reg(PtxType::B16);
    let d_f = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.b16 {d_b16}, [{blk_ptr}];"));
    k.emit(format!("cvt.f32.f16 {d_f}, {d_b16};"));

    let q_off = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {q_off}, {lane}, 2;"));
    let qp = k.addr_add_u32_elem(blk_ptr, q_off, 1);
    let q_s = k.reg(PtxType::S32);
    let q_f = k.reg(PtxType::F32);
    let w_f = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.s8 {q_s}, [{qp}];"));
    k.emit(format!("cvt.rn.f32.s32 {q_f}, {q_s};"));
    k.emit(format!("mul.f32 {w_f}, {d_f}, {q_f};"));

    let bf_out = k.f32_to_bf16(w_f);
    let dp = k.addr_add_u32_elem(dst_ptr, lane, 2);
    k.emit(format!("st.global.b16 [{dp}], {bf_out};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Native PTX `dp4a.s32.s32` T=1 decode GEMV for GGUF `Q8_0` (`34 B / 32 wt`).
/// Grid: `(ceil(rows / 4), 1, 1)`, Block: `128` (4 warps, 1 warp = 1 output row).
/// Dynamic SMEM: `cols + (cols / 32) * 4` bytes.
fn emit_gemv_q8_0_t1_bf16(k: &mut PtxKernel) {
    let x_bf16 = k.param_u64("x_bf16");
    let w_q8_0 = k.param_u64("w_q8_0");
    let y_bf16 = k.param_u64("y_bf16");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");

    k.set_maxntid(128);
    let smem = k.dyn_smem_u32();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    let smem_xsc = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {smem_xsc}, {smem}, {cols};"));
    emit_stage_x_q8_1_smem(k, x_bf16, cols, smem, smem_xsc, smem_xsc, wid, lane, false);

    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid}, 4, {wid};"));
    let l_done = k.label("gq8_0_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {row}, {rows};"));
    k.bra_if(p_oob, &l_done);

    let n_blk = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_blk}, {cols}, 5;"));
    let row_blk_off = k.reg(PtxType::U64);
    let row_boff = k.reg(PtxType::U64);
    let row_ptr = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_blk_off}, {row}, {n_blk};"));
    k.emit(format!("mul.lo.u64 {row_boff}, {row_blk_off}, 34;"));
    k.emit(format!("add.u64 {row_ptr}, {w_q8_0}, {row_boff};"));

    let blk_in_w = k.reg(PtxType::U32);
    let j4 = k.reg(PtxType::U32);
    let qs_off = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {blk_in_w}, {lane}, 3;"));
    k.emit(format!("and.b32 {j4}, {lane}, 7;"));
    k.emit(format!("shl.b32 {j4}, {j4}, 2;"));
    k.emit(format!("add.u32 {qs_off}, {j4}, 2;"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));

    let blk_base = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {blk_base}, 0;"));
    let l_blp = k.label("gq8_0_blp");
    let l_bend = k.label("gq8_0_bend");
    let p_blp = k.reg(PtxType::Pred);
    k.emit_label(&l_blp);
    k.emit(format!("setp.ge.u32 {p_blp}, {blk_base}, {n_blk};"));
    k.bra_if(p_blp, &l_bend);

    let blk = k.reg(PtxType::U32);
    let p_blk = k.reg(PtxType::Pred);
    let l_skip = k.label("gq8_0_skip");
    k.emit(format!("add.u32 {blk}, {blk_base}, {blk_in_w};"));
    k.emit(format!("setp.lt.u32 {p_blk}, {blk}, {n_blk};"));
    k.bra_if_not(p_blk, &l_skip);
    {
        let b64 = k.reg(PtxType::U64);
        let boff = k.reg(PtxType::U64);
        let bp = k.reg(PtxType::U64);
        k.emit(format!("cvt.u64.u32 {b64}, {blk};"));
        k.emit(format!("mul.lo.u64 {boff}, {b64}, 34;"));
        k.emit(format!("add.u64 {bp}, {row_ptr}, {boff};"));

        let d_b16 = k.reg(PtxType::B16);
        let d_f = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.b16 {d_b16}, [{bp}];"));
        k.emit(format!("cvt.f32.f16 {d_f}, {d_b16};"));

        let qp = k.addr_add_u32_elem(bp, qs_off, 1);
        let q_lo16 = k.reg(PtxType::U32);
        let q_hi16 = k.reg(PtxType::U32);
        let q_hi_sh = k.reg(PtxType::U32);
        let q_b32 = k.reg(PtxType::B32);
        k.emit(format!("ld.global.nc.u16 {q_lo16}, [{qp}];"));
        k.emit(format!("ld.global.nc.u16 {q_hi16}, [{qp}+2];"));
        k.emit(format!("shl.b32 {q_hi_sh}, {q_hi16}, 16;"));
        k.emit(format!("or.b32 {q_b32}, {q_lo16}, {q_hi_sh};"));

        let x_idx = k.reg(PtxType::U32);
        let x_sp = k.reg(PtxType::U32);
        let x_b32 = k.reg(PtxType::B32);
        k.emit(format!("mad.lo.u32 {x_idx}, {blk}, 32, {j4};"));
        k.emit(format!("add.u32 {x_sp}, {smem}, {x_idx};"));
        k.emit(format!("ld.shared.b32 {x_b32}, [{x_sp}];"));

        let dot = k.reg(PtxType::S32);
        k.emit(format!("dp4a.s32.s32 {dot}, {q_b32}, {x_b32}, 0;"));

        let xsc_p = k.reg(PtxType::U32);
        let xsc = k.reg(PtxType::F32);
        k.emit(format!("mad.lo.u32 {xsc_p}, {blk}, 4, {smem_xsc};"));
        k.emit(format!("ld.shared.f32 {xsc}, [{xsc_p}];"));

        let dot_f = k.reg(PtxType::F32);
        let sc_tot = k.reg(PtxType::F32);
        k.emit(format!("cvt.rn.f32.s32 {dot_f}, {dot};"));
        k.emit(format!("mul.f32 {sc_tot}, {d_f}, {xsc};"));
        k.emit(format!("fma.rn.f32 {acc}, {dot_f}, {sc_tot}, {acc};"));
    }
    k.emit_label(&l_skip);

    k.emit(format!("add.u32 {blk_base}, {blk_base}, 4;"));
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

/// Pre-quantizes BF16 activation vector `x_bf16[cols]` ONCE into L2-cached `x_q8_1`:
/// `[0..cols]` = `i8` quantized values, `[cols..cols + (cols/32)*4]` = `f32` scales,
/// `[cols + (cols/32)*4..]` = `f32` sub-block sums.
/// Grid: `(ceil(cols / 128), 1, 1)`, Block: `128` (4 warps, 1 warp = 1 32-elem sub-block).
fn emit_quantize_x_bf16_to_q8_1(k: &mut PtxKernel) {
    let x_bf16 = k.param_u64("x_bf16");
    let x_q8_1 = k.param_u64("x_q8_1");
    let cols = k.param_u32("cols");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    let n_sb = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_sb}, {cols}, 5;"));
    let sb = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sb}, {cid}, 4, {wid};"));
    let l_done = k.label("qx81_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {sb}, {n_sb};"));
    k.bra_if(p_oob, &l_done);
    k.pdl_wait();

    let x_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {x_idx}, {sb}, 32, {lane};"));
    let xp = k.addr_add_u32_elem(x_bf16, x_idx, 2);
    let xb = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {xb}, [{xp}];"));
    let xf = k.bf16_to_f32(xb);

    let ax = k.reg(PtxType::F32);
    k.emit(format!("abs.f32 {ax}, {xf};"));
    let amax = k.warp_reduce_max_f32(ax);

    let sc = k.reg(PtxType::F32);
    let p_nz = k.reg(PtxType::Pred);
    let inv = k.reg(PtxType::F32);
    let inv_nz = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {sc}, {amax}, 0f3c010204;"));
    k.emit(format!("setp.gt.f32 {p_nz}, {amax}, 0f322bcc77;"));
    k.emit(format!("div.approx.f32 {inv_nz}, 0f42fe0000, {amax};"));
    k.emit(format!("selp.f32 {inv}, {inv_nz}, 0f00000000, {p_nz};"));

    let qf = k.reg(PtxType::F32);
    let qi = k.reg(PtxType::S32);
    let qc = k.reg(PtxType::S32);
    let qb = k.reg(PtxType::U32);
    k.emit(format!("mul.f32 {qf}, {xf}, {inv};"));
    k.emit(format!("cvt.rni.s32.f32 {qi}, {qf};"));
    k.emit(format!("min.s32 {qc}, {qi}, 127;"));
    k.emit(format!("max.s32 {qc}, {qc}, -127;"));
    k.emit(format!("and.b32 {qb}, {qc}, 255;"));

    let qp = k.addr_add_u32_elem(x_q8_1, x_idx, 1);
    k.emit(format!("st.global.u8 [{qp}], {qb};"));

    let sum_f = k.warp_reduce_sum_f32(xf);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let xsc_base = k.addr_add_u32_elem(x_q8_1, cols, 1);
    let xsum_base = k.addr_add_u32_elem(xsc_base, n_sb, 4);
    let scp = k.addr_add_u32_elem(xsc_base, sb, 4);
    let sump = k.addr_add_u32_elem(xsum_base, sb, 4);
    k.emit(format!("@{p_l0} st.global.f32 [{scp}], {sc};"));
    k.emit(format!("@{p_l0} st.global.f32 [{sump}], {sum_f};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Zero-SMEM, L2-cached `Q8_1`-x-`Q4_K` `dp4a` T=1 decode GEMV using 16-lane half-warps
/// with 64-bit `v2.u32` coalesced loads (128 B/sector per half-warp, 8 rows/CTA).
/// Grid: `(ceil(rows / 8), 1, 1)`, Block: `128`, Dynamic SMEM: `0`.
fn emit_gemv_q4k_q8_1_t1_bf16(k: &mut PtxKernel) {
    let x_q8_1 = k.param_u64("x_q8_1");
    let w_q4k = k.param_u64("w_q4k");
    let y_bf16 = k.param_u64("y_bf16");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let hw_id = k.reg(PtxType::U32);
    let hlane = k.reg(PtxType::U32);
    let cid = k.ctaid_x();
    k.emit(format!("shr.u32 {hw_id}, {tid}, 4;")); // 0..7
    k.emit(format!("and.b32 {hlane}, {tid}, 15;")); // 0..15

    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid}, 8, {hw_id};"));
    let l_done = k.label("gq4k2_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {row}, {rows};"));
    k.bra_if(p_oob, &l_done);
    k.pdl_wait();

    let n_sb = k.reg(PtxType::U32);
    let n_blk = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_sb}, {cols}, 5;"));
    k.emit(format!("shr.u32 {n_blk}, {cols}, 8;"));
    let xsc_base = k.addr_add_u32_elem(x_q8_1, cols, 1);
    let xsum_base = k.addr_add_u32_elem(xsc_base, n_sb, 4);

    let row_blk_off = k.reg(PtxType::U64);
    let row_boff = k.reg(PtxType::U64);
    let row_ptr = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_blk_off}, {row}, {n_blk};"));
    k.emit(format!("mul.lo.u64 {row_boff}, {row_blk_off}, 144;"));
    k.emit(format!("add.u64 {row_ptr}, {w_q4k}, {row_boff};"));

    // 16 lanes cover 128 bytes of qs: 8 bytes (2 x u32) per lane.
    // il = hlane >> 2 (0..3), sub_l = hlane & 3 (0..3, 4 lanes per 64-elem chunk).
    let il = k.reg(PtxType::U32);
    let sub_l = k.reg(PtxType::U32);
    let is_lo = k.reg(PtxType::U32);
    let is_hi = k.reg(PtxType::U32);
    let p_sub0 = k.reg(PtxType::Pred);
    k.emit(format!("shr.u32 {il}, {hlane}, 2;"));
    k.emit(format!("and.b32 {sub_l}, {hlane}, 3;"));
    k.emit(format!("shl.b32 {is_lo}, {il}, 1;"));
    k.emit(format!("add.u32 {is_hi}, {is_lo}, 1;"));
    k.emit(format!("setp.eq.u32 {p_sub0}, {sub_l}, 0;"));

    let qs_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {qs_off}, {hlane}, 8, 16;"));
    let il64 = k.reg(PtxType::U32);
    let loc_lo = k.reg(PtxType::U32);
    let loc_hi = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {il64}, {il}, 6;"));
    k.emit(format!("mad.lo.u32 {loc_lo}, {sub_l}, 8, {il64};"));
    k.emit(format!("add.u32 {loc_hi}, {loc_lo}, 32;"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));

    let blk = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {blk}, 0;"));
    let l_blp = k.label("gq4k2_blp");
    let l_bend = k.label("gq4k2_bend");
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

    let dh_u = k.reg(PtxType::U32);
    let sc0 = k.reg(PtxType::U32);
    let sc1 = k.reg(PtxType::U32);
    let sc2 = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.v4.u32 {{{dh_u}, {sc0}, {sc1}, {sc2}}}, [{bp}];"));
    let qp = k.addr_add_u32_elem(bp, qs_off, 1);
    let qs_w0 = k.reg(PtxType::B32);
    let qs_w1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{qs_w0}, {qs_w1}}}, [{qp}];"));

    let blk256 = k.reg(PtxType::U32);
    let x_off_lo = k.reg(PtxType::U32);
    let x_off_hi = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {blk256}, {blk}, 8;"));
    k.emit(format!("add.u32 {x_off_lo}, {blk256}, {loc_lo};"));
    k.emit(format!("add.u32 {x_off_hi}, {blk256}, {loc_hi};"));
    let xp_lo = k.addr_add_u32_elem(x_q8_1, x_off_lo, 1);
    let xp_hi = k.addr_add_u32_elem(x_q8_1, x_off_hi, 1);
    let xq_lo0 = k.reg(PtxType::B32);
    let xq_lo1 = k.reg(PtxType::B32);
    let xq_hi0 = k.reg(PtxType::B32);
    let xq_hi1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{xq_lo0}, {xq_lo1}}}, [{xp_lo}];"));
    k.emit(format!("ld.global.nc.v2.b32 {{{xq_hi0}, {xq_hi1}}}, [{xp_hi}];"));

    let sb_lo = k.reg(PtxType::U32);
    let sb_hi = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sb_lo}, {blk}, 8, {is_lo};"));
    k.emit(format!("add.u32 {sb_hi}, {sb_lo}, 1;"));
    let xsc_p_lo = k.addr_add_u32_elem(xsc_base, sb_lo, 4);
    let xsc_p_hi = k.addr_add_u32_elem(xsc_base, sb_hi, 4);
    let xsc_lo = k.reg(PtxType::F32);
    let xsc_hi = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {xsc_lo}, [{xsc_p_lo}];"));
    k.emit(format!("ld.global.nc.f32 {xsc_hi}, [{xsc_p_hi}];"));

    let xsum_p_lo = k.addr_add_u32_elem(xsum_base, sb_lo, 4);
    let xsum_p_hi = k.addr_add_u32_elem(xsum_base, sb_hi, 4);
    let xsum_lo = k.reg(PtxType::F32);
    let xsum_hi = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {xsum_lo}, [{xsum_p_lo}];"));
    k.emit(format!("ld.global.nc.f32 {xsum_hi}, [{xsum_p_hi}];"));

    let dh_b = k.reg(PtxType::B32);
    k.emit(format!("mov.b32 {dh_b}, {dh_u};"));
    let (d_f, dmin_f) = k.f16x2_to_f32_pair(dh_b);
    let (sc_lo_u, m_lo_u) = unpack_q4k_scale_min_pair(k, sc0, sc1, sc2, is_lo);
    let (sc_hi_u, m_hi_u) = unpack_q4k_scale_min_pair(k, sc0, sc1, sc2, is_hi);

    let q_lo0 = k.reg(PtxType::B32);
    let q_lo1 = k.reg(PtxType::B32);
    let q_hi0_sh = k.reg(PtxType::B32);
    let q_hi1_sh = k.reg(PtxType::B32);
    let q_hi0 = k.reg(PtxType::B32);
    let q_hi1 = k.reg(PtxType::B32);
    k.emit(format!("and.b32 {q_lo0}, {qs_w0}, 0x0f0f0f0f;"));
    k.emit(format!("and.b32 {q_lo1}, {qs_w1}, 0x0f0f0f0f;"));
    k.emit(format!("shr.b32 {q_hi0_sh}, {qs_w0}, 4;"));
    k.emit(format!("shr.b32 {q_hi1_sh}, {qs_w1}, 4;"));
    k.emit(format!("and.b32 {q_hi0}, {q_hi0_sh}, 0x0f0f0f0f;"));
    k.emit(format!("and.b32 {q_hi1}, {q_hi1_sh}, 0x0f0f0f0f;"));

    let dot_lo = k.reg(PtxType::S32);
    let dot_hi = k.reg(PtxType::S32);
    k.emit(format!("dp4a.s32.s32 {dot_lo}, {q_lo0}, {xq_lo0}, 0;"));
    k.emit(format!("dp4a.s32.s32 {dot_lo}, {q_lo1}, {xq_lo1}, {dot_lo};"));
    k.emit(format!("dp4a.s32.s32 {dot_hi}, {q_hi0}, {xq_hi0}, 0;"));
    k.emit(format!("dp4a.s32.s32 {dot_hi}, {q_hi1}, {xq_hi1}, {dot_hi};"));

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

    // 16-lane half-warp butterfly reduction.
    for offset in [8u32, 4, 2, 1] {
        let peer = k.reg(PtxType::F32);
        k.emit(format!("shfl.sync.bfly.b32 {peer}, {acc}, {offset}, 31, 0xffffffff;"));
        k.emit(format!("add.f32 {acc}, {acc}, {peer};"));
    }
    let p_h0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_h0}, {hlane}, 0;"));
    let bf = k.f32_to_bf16(acc);
    let yp = k.addr_add_u32_elem(y_bf16, row, 2);
    k.emit(format!("@{p_h0} st.global.b16 [{yp}], {bf};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Fused zero-SMEM L2-cached `Q8_1`-x-`Q4_K` SwiGLU (`SiLU(gate(x)) * up(x)`) T=1 GEMV.
/// Reads `x_q8_1` once per superblock across both `w_gate` and `w_up` with interleaved weight loads.
/// Grid: `(ceil(rows / 8), 1, 1)`, Block: `128`, Dynamic SMEM: `0`.
fn emit_gemv_q4k_q8_1_swiglu_t1_bf16(k: &mut PtxKernel) {
    let x_q8_1 = k.param_u64("x_q8_1");
    let w_gate = k.param_u64("w_gate");
    let w_up = k.param_u64("w_up");
    let y_bf16 = k.param_u64("y_bf16");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    let half = k.reg(PtxType::U32);
    let hlane = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {half}, {lane}, 4;"));
    k.emit(format!("and.b32 {hlane}, {lane}, 15;"));

    let row = k.reg(PtxType::U32);
    let wid2 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wid2}, {wid}, 2, {half};"));
    k.emit(format!("mad.lo.u32 {row}, {cid}, 8, {wid2};"));
    let l_done = k.label("gq4ksg_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {row}, {rows};"));
    k.bra_if(p_oob, &l_done);
    k.pdl_wait();

    let n_sb = k.reg(PtxType::U32);
    let n_blk = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_sb}, {cols}, 5;"));
    k.emit(format!("shr.u32 {n_blk}, {cols}, 8;"));
    let xsc_base = k.addr_add_u32_elem(x_q8_1, cols, 1);
    let xsum_base = k.addr_add_u32_elem(xsc_base, n_sb, 4);

    let row_blk_off = k.reg(PtxType::U64);
    let row_boff = k.reg(PtxType::U64);
    let row_ptr_g = k.reg(PtxType::U64);
    let row_ptr_u = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_blk_off}, {row}, {n_blk};"));
    k.emit(format!("mul.lo.u64 {row_boff}, {row_blk_off}, 144;"));
    k.emit(format!("add.u64 {row_ptr_g}, {w_gate}, {row_boff};"));
    k.emit(format!("add.u64 {row_ptr_u}, {w_up}, {row_boff};"));

    let il = k.reg(PtxType::U32);
    let sub_l = k.reg(PtxType::U32);
    let is_lo = k.reg(PtxType::U32);
    let is_hi = k.reg(PtxType::U32);
    let p_sub0 = k.reg(PtxType::Pred);
    k.emit(format!("shr.u32 {il}, {hlane}, 2;"));
    k.emit(format!("and.b32 {sub_l}, {hlane}, 3;"));
    k.emit(format!("shl.b32 {is_lo}, {il}, 1;"));
    k.emit(format!("add.u32 {is_hi}, {is_lo}, 1;"));
    k.emit(format!("setp.eq.u32 {p_sub0}, {sub_l}, 0;"));

    let qs_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {qs_off}, {hlane}, 8, 16;"));
    let il64 = k.reg(PtxType::U32);
    let loc_lo = k.reg(PtxType::U32);
    let loc_hi = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {il64}, {il}, 6;"));
    k.emit(format!("mad.lo.u32 {loc_lo}, {sub_l}, 8, {il64};"));
    k.emit(format!("add.u32 {loc_hi}, {loc_lo}, 32;"));

    let acc_g = k.reg(PtxType::F32);
    let acc_u = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc_g}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc_u}, 0f00000000;"));

    let blk = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {blk}, 0;"));
    let l_blp = k.label("gq4ksg_blp");
    let l_bend = k.label("gq4ksg_bend");
    let p_blp = k.reg(PtxType::Pred);
    k.emit_label(&l_blp);
    k.emit(format!("setp.ge.u32 {p_blp}, {blk}, {n_blk};"));
    k.bra_if(p_blp, &l_bend);

    let b64 = k.reg(PtxType::U64);
    let boff = k.reg(PtxType::U64);
    let bp_g = k.reg(PtxType::U64);
    let bp_u = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {b64}, {blk};"));
    k.emit(format!("mul.lo.u64 {boff}, {b64}, 144;"));
    k.emit(format!("add.u64 {bp_g}, {row_ptr_g}, {boff};"));
    k.emit(format!("add.u64 {bp_u}, {row_ptr_u}, {boff};"));

    // Load shared x_q8_1 once for both gate and up.
    let blk256 = k.reg(PtxType::U32);
    let x_off_lo = k.reg(PtxType::U32);
    let x_off_hi = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {blk256}, {blk}, 8;"));
    k.emit(format!("add.u32 {x_off_lo}, {blk256}, {loc_lo};"));
    k.emit(format!("add.u32 {x_off_hi}, {blk256}, {loc_hi};"));
    let xp_lo = k.addr_add_u32_elem(x_q8_1, x_off_lo, 1);
    let xp_hi = k.addr_add_u32_elem(x_q8_1, x_off_hi, 1);
    let xq_lo0 = k.reg(PtxType::B32);
    let xq_lo1 = k.reg(PtxType::B32);
    let xq_hi0 = k.reg(PtxType::B32);
    let xq_hi1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{xq_lo0}, {xq_lo1}}}, [{xp_lo}];"));
    k.emit(format!("ld.global.nc.v2.b32 {{{xq_hi0}, {xq_hi1}}}, [{xp_hi}];"));

    let sb_lo = k.reg(PtxType::U32);
    let sb_hi = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sb_lo}, {blk}, 8, {is_lo};"));
    k.emit(format!("add.u32 {sb_hi}, {sb_lo}, 1;"));
    let xsc_p_lo = k.addr_add_u32_elem(xsc_base, sb_lo, 4);
    let xsc_p_hi = k.addr_add_u32_elem(xsc_base, sb_hi, 4);
    let xsc_lo = k.reg(PtxType::F32);
    let xsc_hi = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {xsc_lo}, [{xsc_p_lo}];"));
    k.emit(format!("ld.global.nc.f32 {xsc_hi}, [{xsc_p_hi}];"));

    let xsum_p_lo = k.addr_add_u32_elem(xsum_base, sb_lo, 4);
    let xsum_p_hi = k.addr_add_u32_elem(xsum_base, sb_hi, 4);
    let xsum_lo = k.reg(PtxType::F32);
    let xsum_hi = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {xsum_lo}, [{xsum_p_lo}];"));
    k.emit(format!("ld.global.nc.f32 {xsum_hi}, [{xsum_p_hi}];"));

    // Interleaved gate + up Q4_K header & nibble loads.
    let dh_g = k.reg(PtxType::U32);
    let sc0_g = k.reg(PtxType::U32);
    let sc1_g = k.reg(PtxType::U32);
    let sc2_g = k.reg(PtxType::U32);
    let dh_u = k.reg(PtxType::U32);
    let sc0_u = k.reg(PtxType::U32);
    let sc1_u = k.reg(PtxType::U32);
    let sc2_u = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.v4.u32 {{{dh_g}, {sc0_g}, {sc1_g}, {sc2_g}}}, [{bp_g}];"));
    k.emit(format!("ld.global.nc.v4.u32 {{{dh_u}, {sc0_u}, {sc1_u}, {sc2_u}}}, [{bp_u}];"));
    let qp_g = k.addr_add_u32_elem(bp_g, qs_off, 1);
    let qp_u = k.addr_add_u32_elem(bp_u, qs_off, 1);
    let qsg0 = k.reg(PtxType::B32);
    let qsg1 = k.reg(PtxType::B32);
    let qsu0 = k.reg(PtxType::B32);
    let qsu1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{qsg0}, {qsg1}}}, [{qp_g}];"));
    k.emit(format!("ld.global.nc.v2.b32 {{{qsu0}, {qsu1}}}, [{qp_u}];"));

    let accum_one = |k: &mut PtxKernel,
                     dh: PtxReg,
                     sc0: PtxReg,
                     sc1: PtxReg,
                     sc2: PtxReg,
                     qs0: PtxReg,
                     qs1: PtxReg,
                     acc: PtxReg| {
        let dh_b = k.reg(PtxType::B32);
        k.emit(format!("mov.b32 {dh_b}, {dh};"));
        let (d_f, dmin_f) = k.f16x2_to_f32_pair(dh_b);
        let (sc_lo_u, m_lo_u) = unpack_q4k_scale_min_pair(k, sc0, sc1, sc2, is_lo);
        let (sc_hi_u, m_hi_u) = unpack_q4k_scale_min_pair(k, sc0, sc1, sc2, is_hi);

        let q_lo0 = k.reg(PtxType::B32);
        let q_lo1 = k.reg(PtxType::B32);
        let q_hi0_sh = k.reg(PtxType::B32);
        let q_hi1_sh = k.reg(PtxType::B32);
        let q_hi0 = k.reg(PtxType::B32);
        let q_hi1 = k.reg(PtxType::B32);
        k.emit(format!("and.b32 {q_lo0}, {qs0}, 0x0f0f0f0f;"));
        k.emit(format!("and.b32 {q_lo1}, {qs1}, 0x0f0f0f0f;"));
        k.emit(format!("shr.b32 {q_hi0_sh}, {qs0}, 4;"));
        k.emit(format!("shr.b32 {q_hi1_sh}, {qs1}, 4;"));
        k.emit(format!("and.b32 {q_hi0}, {q_hi0_sh}, 0x0f0f0f0f;"));
        k.emit(format!("and.b32 {q_hi1}, {q_hi1_sh}, 0x0f0f0f0f;"));

        let dot_lo = k.reg(PtxType::S32);
        let dot_hi = k.reg(PtxType::S32);
        k.emit(format!("dp4a.s32.s32 {dot_lo}, {q_lo0}, {xq_lo0}, 0;"));
        k.emit(format!("dp4a.s32.s32 {dot_lo}, {q_lo1}, {xq_lo1}, {dot_lo};"));
        k.emit(format!("dp4a.s32.s32 {dot_hi}, {q_hi0}, {xq_hi0}, 0;"));
        k.emit(format!("dp4a.s32.s32 {dot_hi}, {q_hi1}, {xq_hi1}, {dot_hi};"));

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
    };
    accum_one(k, dh_g, sc0_g, sc1_g, sc2_g, qsg0, qsg1, acc_g);
    accum_one(k, dh_u, sc0_u, sc1_u, sc2_u, qsu0, qsu1, acc_u);

    k.emit(format!("add.u32 {blk}, {blk}, 1;"));
    k.bra(&l_blp);
    k.emit_label(&l_bend);

    for offset in [8u32, 4, 2, 1] {
        let pg = k.reg(PtxType::F32);
        let pu = k.reg(PtxType::F32);
        k.emit(format!("shfl.sync.bfly.b32 {pg}, {acc_g}, {offset}, 31, 0xffffffff;"));
        k.emit(format!("shfl.sync.bfly.b32 {pu}, {acc_u}, {offset}, 31, 0xffffffff;"));
        k.emit(format!("add.f32 {acc_g}, {acc_g}, {pg};"));
        k.emit(format!("add.f32 {acc_u}, {acc_u}, {pu};"));
    }

    // SwiGLU: SiLU(acc_g) * acc_u = (acc_g / (1 + exp(-acc_g))) * acc_u.
    let neg_g = k.reg(PtxType::F32);
    let scaled = k.reg(PtxType::F32);
    let e_val = k.reg(PtxType::F32);
    let denom = k.reg(PtxType::F32);
    let sig = k.reg(PtxType::F32);
    let silu = k.reg(PtxType::F32);
    let out_f = k.reg(PtxType::F32);
    k.emit(format!("neg.f32 {neg_g}, {acc_g};"));
    k.emit(format!("mul.f32 {scaled}, {neg_g}, 0f3fb8aa3b;")); // log2(e)
    k.emit(format!("ex2.approx.f32 {e_val}, {scaled};"));
    k.emit(format!("add.f32 {denom}, {e_val}, 0f3f800000;"));
    k.emit(format!("rcp.approx.f32 {sig}, {denom};"));
    k.emit(format!("mul.f32 {silu}, {acc_g}, {sig};"));
    k.emit(format!("mul.f32 {out_f}, {silu}, {acc_u};"));

    let p_h0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_h0}, {hlane}, 0;"));
    let bf = k.f32_to_bf16(out_f);
    let yp = k.addr_add_u32_elem(y_bf16, row, 2);
    k.emit(format!("@{p_h0} st.global.b16 [{yp}], {bf};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Fused 2-way zero-SMEM L2-cached `Q8_1`-x-`Q4_K` T=1 GEMV (e.g., Q+K in one launch).
/// Grid: `(ceil(rows_a / 8) + ceil(rows_b / 8), 1, 1)`, Block: `128`, Dynamic SMEM: `0`.
fn emit_gemv_q4k_q8_1_kway2_t1_bf16(k: &mut PtxKernel) {
    let x_q8_1 = k.param_u64("x_q8_1");
    let w_a = k.param_u64("w_a");
    let y_a = k.param_u64("y_a");
    let rows_a = k.param_u32("rows_a");
    let cta_a = k.param_u32("cta_a");
    let w_b = k.param_u64("w_b");
    let y_b = k.param_u64("y_b");
    let rows_b = k.param_u32("rows_b");
    let cols = k.param_u32("cols");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    let p_is_a = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_is_a}, {cid}, {cta_a};"));
    let w_q4k = k.reg(PtxType::U64);
    let y_bf16 = k.reg(PtxType::U64);
    let rows = k.reg(PtxType::U32);
    let cid_b = k.reg(PtxType::U32);
    let loc_cid = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {cid_b}, {cid}, {cta_a};"));
    k.emit(format!("selp.u64 {w_q4k}, {w_a}, {w_b}, {p_is_a};"));
    k.emit(format!("selp.u64 {y_bf16}, {y_a}, {y_b}, {p_is_a};"));
    k.emit(format!("selp.u32 {rows}, {rows_a}, {rows_b}, {p_is_a};"));
    k.emit(format!("selp.u32 {loc_cid}, {cid}, {cid_b}, {p_is_a};"));

    let half = k.reg(PtxType::U32);
    let hlane = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {half}, {lane}, 4;"));
    k.emit(format!("and.b32 {hlane}, {lane}, 15;"));

    let row = k.reg(PtxType::U32);
    let wid2 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wid2}, {wid}, 2, {half};"));
    k.emit(format!("mad.lo.u32 {row}, {loc_cid}, 8, {wid2};"));
    let l_done = k.label("gq4kk2_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {row}, {rows};"));
    k.bra_if(p_oob, &l_done);
    k.pdl_wait();

    let n_sb = k.reg(PtxType::U32);
    let n_blk = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_sb}, {cols}, 5;"));
    k.emit(format!("shr.u32 {n_blk}, {cols}, 8;"));
    let xsc_base = k.addr_add_u32_elem(x_q8_1, cols, 1);
    let xsum_base = k.addr_add_u32_elem(xsc_base, n_sb, 4);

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
    k.emit(format!("shr.u32 {il}, {hlane}, 2;"));
    k.emit(format!("and.b32 {sub_l}, {hlane}, 3;"));
    k.emit(format!("shl.b32 {is_lo}, {il}, 1;"));
    k.emit(format!("add.u32 {is_hi}, {is_lo}, 1;"));
    k.emit(format!("setp.eq.u32 {p_sub0}, {sub_l}, 0;"));

    let qs_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {qs_off}, {hlane}, 8, 16;"));
    let il64 = k.reg(PtxType::U32);
    let loc_lo = k.reg(PtxType::U32);
    let loc_hi = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {il64}, {il}, 6;"));
    k.emit(format!("mad.lo.u32 {loc_lo}, {sub_l}, 8, {il64};"));
    k.emit(format!("add.u32 {loc_hi}, {loc_lo}, 32;"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));

    let blk = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {blk}, 0;"));
    let l_blp = k.label("gq4kk2_blp");
    let l_bend = k.label("gq4kk2_bend");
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

    let dh_u = k.reg(PtxType::U32);
    let sc0 = k.reg(PtxType::U32);
    let sc1 = k.reg(PtxType::U32);
    let sc2 = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.v4.u32 {{{dh_u}, {sc0}, {sc1}, {sc2}}}, [{bp}];"));
    let qp = k.addr_add_u32_elem(bp, qs_off, 1);
    let qs_w0 = k.reg(PtxType::B32);
    let qs_w1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{qs_w0}, {qs_w1}}}, [{qp}];"));

    let blk256 = k.reg(PtxType::U32);
    let x_off_lo = k.reg(PtxType::U32);
    let x_off_hi = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {blk256}, {blk}, 8;"));
    k.emit(format!("add.u32 {x_off_lo}, {blk256}, {loc_lo};"));
    k.emit(format!("add.u32 {x_off_hi}, {blk256}, {loc_hi};"));
    let xp_lo = k.addr_add_u32_elem(x_q8_1, x_off_lo, 1);
    let xp_hi = k.addr_add_u32_elem(x_q8_1, x_off_hi, 1);
    let xq_lo0 = k.reg(PtxType::B32);
    let xq_lo1 = k.reg(PtxType::B32);
    let xq_hi0 = k.reg(PtxType::B32);
    let xq_hi1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{xq_lo0}, {xq_lo1}}}, [{xp_lo}];"));
    k.emit(format!("ld.global.nc.v2.b32 {{{xq_hi0}, {xq_hi1}}}, [{xp_hi}];"));

    let sb_lo = k.reg(PtxType::U32);
    let sb_hi = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sb_lo}, {blk}, 8, {is_lo};"));
    k.emit(format!("add.u32 {sb_hi}, {sb_lo}, 1;"));
    let xsc_p_lo = k.addr_add_u32_elem(xsc_base, sb_lo, 4);
    let xsc_p_hi = k.addr_add_u32_elem(xsc_base, sb_hi, 4);
    let xsc_lo = k.reg(PtxType::F32);
    let xsc_hi = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {xsc_lo}, [{xsc_p_lo}];"));
    k.emit(format!("ld.global.nc.f32 {xsc_hi}, [{xsc_p_hi}];"));

    let xsum_p_lo = k.addr_add_u32_elem(xsum_base, sb_lo, 4);
    let xsum_p_hi = k.addr_add_u32_elem(xsum_base, sb_hi, 4);
    let xsum_lo = k.reg(PtxType::F32);
    let xsum_hi = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {xsum_lo}, [{xsum_p_lo}];"));
    k.emit(format!("ld.global.nc.f32 {xsum_hi}, [{xsum_p_hi}];"));

    let dh_b = k.reg(PtxType::B32);
    k.emit(format!("mov.b32 {dh_b}, {dh_u};"));
    let (d_f, dmin_f) = k.f16x2_to_f32_pair(dh_b);
    let (sc_lo_u, m_lo_u) = unpack_q4k_scale_min_pair(k, sc0, sc1, sc2, is_lo);
    let (sc_hi_u, m_hi_u) = unpack_q4k_scale_min_pair(k, sc0, sc1, sc2, is_hi);

    let q_lo0 = k.reg(PtxType::B32);
    let q_lo1 = k.reg(PtxType::B32);
    let q_hi0_sh = k.reg(PtxType::B32);
    let q_hi1_sh = k.reg(PtxType::B32);
    let q_hi0 = k.reg(PtxType::B32);
    let q_hi1 = k.reg(PtxType::B32);
    k.emit(format!("and.b32 {q_lo0}, {qs_w0}, 0x0f0f0f0f;"));
    k.emit(format!("and.b32 {q_lo1}, {qs_w1}, 0x0f0f0f0f;"));
    k.emit(format!("shr.b32 {q_hi0_sh}, {qs_w0}, 4;"));
    k.emit(format!("shr.b32 {q_hi1_sh}, {qs_w1}, 4;"));
    k.emit(format!("and.b32 {q_hi0}, {q_hi0_sh}, 0x0f0f0f0f;"));
    k.emit(format!("and.b32 {q_hi1}, {q_hi1_sh}, 0x0f0f0f0f;"));

    let dot_lo = k.reg(PtxType::S32);
    let dot_hi = k.reg(PtxType::S32);
    k.emit(format!("dp4a.s32.s32 {dot_lo}, {q_lo0}, {xq_lo0}, 0;"));
    k.emit(format!("dp4a.s32.s32 {dot_lo}, {q_lo1}, {xq_lo1}, {dot_lo};"));
    k.emit(format!("dp4a.s32.s32 {dot_hi}, {q_hi0}, {xq_hi0}, 0;"));
    k.emit(format!("dp4a.s32.s32 {dot_hi}, {q_hi1}, {xq_hi1}, {dot_hi};"));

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

    for offset in [8u32, 4, 2, 1] {
        let peer = k.reg(PtxType::F32);
        k.emit(format!("shfl.sync.bfly.b32 {peer}, {acc}, {offset}, 31, 0xffffffff;"));
        k.emit(format!("add.f32 {acc}, {acc}, {peer};"));
    }
    let p_h0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_h0}, {hlane}, 0;"));
    let bf = k.f32_to_bf16(acc);
    let yp = k.addr_add_u32_elem(y_bf16, row, 2);
    k.emit(format!("@{p_h0} st.global.b16 [{yp}], {bf};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Zero-SMEM, L2-cached `Q8_1`-x-`Q6_K` `dp4a` T=1 decode GEMV (8 rows/CTA, 16-lane half-warp = 1 row).
/// Each half-warp lane processes 4 contiguous elements per quarter (full 4-way `dp4a.s32.s32`),
/// using alignment-safe 16-bit loads for 210-byte `Q6_K` blocks and 32-bit loads for `x_q8_1`.
/// Grid: `(ceil(rows / 8), 1, 1)`, Block: `128`, Dynamic SMEM: `0`.
fn emit_gemv_q6k_q8_1_t1_bf16(k: &mut PtxKernel) {
    let x_q8_1 = k.param_u64("x_q8_1");
    let w_q6k = k.param_u64("w_q6k");
    let y_bf16 = k.param_u64("y_bf16");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    let half = k.reg(PtxType::U32);
    let hlane = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {half}, {lane}, 4;"));
    k.emit(format!("and.b32 {hlane}, {lane}, 15;"));

    let row = k.reg(PtxType::U32);
    let wid2 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wid2}, {wid}, 2, {half};"));
    k.emit(format!("mad.lo.u32 {row}, {cid}, 8, {wid2};"));
    let l_done = k.label("gq6k2_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {row}, {rows};"));
    k.bra_if(p_oob, &l_done);
    k.pdl_wait();

    let xsc_base = k.addr_add_u32_elem(x_q8_1, cols, 1);
    let n_blk = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_blk}, {cols}, 8;"));
    let row_blk_off = k.reg(PtxType::U64);
    let row_boff = k.reg(PtxType::U64);
    let row_ptr = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_blk_off}, {row}, {n_blk};"));
    k.emit(format!("mul.lo.u64 {row_boff}, {row_blk_off}, 210;"));
    k.emit(format!("add.u64 {row_ptr}, {w_q6k}, {row_boff};"));

    let n_idx = k.reg(PtxType::U32);
    let sub = k.reg(PtxType::U32);
    let l0 = k.reg(PtxType::U32);
    let is_idx = k.reg(PtxType::U32);
    let ql_off0 = k.reg(PtxType::U32);
    let ql_off1 = k.reg(PtxType::U32);
    let qh_off = k.reg(PtxType::U32);
    let sc_off = k.reg(PtxType::U32);
    let y_loc = k.reg(PtxType::U32);
    let sb_base = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_idx}, {hlane}, 3;"));
    k.emit(format!("and.b32 {sub}, {hlane}, 7;"));
    k.emit(format!("shl.b32 {l0}, {sub}, 2;"));
    k.emit(format!("shr.u32 {is_idx}, {l0}, 4;"));
    k.emit(format!("mad.lo.u32 {ql_off0}, {n_idx}, 64, {l0};"));
    k.emit(format!("add.u32 {ql_off1}, {ql_off0}, 32;"));
    k.emit(format!("mad.lo.u32 {qh_off}, {n_idx}, 32, {l0};"));
    k.emit(format!("add.u32 {qh_off}, {qh_off}, 128;"));
    k.emit(format!("mad.lo.u32 {sc_off}, {n_idx}, 8, {is_idx};"));
    k.emit(format!("add.u32 {sc_off}, {sc_off}, 192;"));
    k.emit(format!("mad.lo.u32 {y_loc}, {n_idx}, 128, {l0};"));
    k.emit(format!("shl.b32 {sb_base}, {n_idx}, 2;"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));

    let blk = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {blk}, 0;"));
    let l_blp = k.label("gq6k2_blp");
    let l_bend = k.label("gq6k2_bend");
    let p_blp = k.reg(PtxType::Pred);
    k.emit_label(&l_blp);
    k.emit(format!("setp.ge.u32 {p_blp}, {blk}, {n_blk};"));
    k.bra_if(p_blp, &l_bend);

    let b64 = k.reg(PtxType::U64);
    let boff = k.reg(PtxType::U64);
    let bp = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {b64}, {blk};"));
    k.emit(format!("mul.lo.u64 {boff}, {b64}, 210;"));
    k.emit(format!("add.u64 {bp}, {row_ptr}, {boff};"));

    let d_b16 = k.reg(PtxType::B16);
    let d_f = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.b16 {d_b16}, [{bp}+208];"));
    k.emit(format!("cvt.f32.f16 {d_f}, {d_b16};"));

    // Alignment-safe 4-byte loads (2 x u16 -> u32) for 210-byte Q6_K blocks.
    let p_ql0 = k.addr_add_u32_elem(bp, ql_off0, 1);
    let p_ql1 = k.addr_add_u32_elem(bp, ql_off1, 1);
    let p_qh = k.addr_add_u32_elem(bp, qh_off, 1);
    let p_sc = k.addr_add_u32_elem(bp, sc_off, 1);
    let ql0_lo = k.reg(PtxType::U32);
    let ql0_hi = k.reg(PtxType::U32);
    let ql1_lo = k.reg(PtxType::U32);
    let ql1_hi = k.reg(PtxType::U32);
    let qh_lo = k.reg(PtxType::U32);
    let qh_hi = k.reg(PtxType::U32);
    let ql0_32 = k.reg(PtxType::U32);
    let ql1_32 = k.reg(PtxType::U32);
    let qh_32 = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u16 {ql0_lo}, [{p_ql0}];"));
    k.emit(format!("ld.global.nc.u16 {ql0_hi}, [{p_ql0}+2];"));
    k.emit(format!("ld.global.nc.u16 {ql1_lo}, [{p_ql1}];"));
    k.emit(format!("ld.global.nc.u16 {ql1_hi}, [{p_ql1}+2];"));
    k.emit(format!("ld.global.nc.u16 {qh_lo}, [{p_qh}];"));
    k.emit(format!("ld.global.nc.u16 {qh_hi}, [{p_qh}+2];"));
    k.emit(format!("shl.b32 {ql0_hi}, {ql0_hi}, 16;"));
    k.emit(format!("or.b32 {ql0_32}, {ql0_lo}, {ql0_hi};"));
    k.emit(format!("shl.b32 {ql1_hi}, {ql1_hi}, 16;"));
    k.emit(format!("or.b32 {ql1_32}, {ql1_lo}, {ql1_hi};"));
    k.emit(format!("shl.b32 {qh_hi}, {qh_hi}, 16;"));
    k.emit(format!("or.b32 {qh_32}, {qh_lo}, {qh_hi};"));

    let blk256 = k.reg(PtxType::U32);
    let x_blk_off = k.reg(PtxType::U32);
    let blk8 = k.reg(PtxType::U32);
    let sb_blk = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {blk256}, {blk}, 8;"));
    k.emit(format!("add.u32 {x_blk_off}, {blk256}, {y_loc};"));
    k.emit(format!("shl.b32 {blk8}, {blk}, 3;"));
    k.emit(format!("add.u32 {sb_blk}, {blk8}, {sb_base};"));

    let blk_acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {blk_acc}, 0f00000000;"));

    for quarter in 0..4u32 {
        let src_ql = if quarter % 2 == 0 { ql0_32 } else { ql1_32 };
        let ql_shift = if quarter < 2 { 0u32 } else { 4u32 };
        let qh_shift = quarter * 2;

        // Vectorized 4-byte signed 6-bit unpack: q_s8 = (q_u6 & 0x1f) | (((~q_u6) & 0x20) * 7).
        let q_lo4 = k.reg(PtxType::U32);
        let q_hi_s = k.reg(PtxType::U32);
        let q_hi2 = k.reg(PtxType::U32);
        let q_u6 = k.reg(PtxType::U32);
        let not_q = k.reg(PtxType::U32);
        let b5 = k.reg(PtxType::U32);
        let sext = k.reg(PtxType::U32);
        let q_lo5 = k.reg(PtxType::U32);
        let q_pk = k.reg(PtxType::B32);
        if ql_shift == 0 {
            k.emit(format!("and.b32 {q_lo4}, {src_ql}, 0x0f0f0f0f;"));
        } else {
            let ql_s = k.reg(PtxType::U32);
            k.emit(format!("shr.u32 {ql_s}, {src_ql}, 4;"));
            k.emit(format!("and.b32 {q_lo4}, {ql_s}, 0x0f0f0f0f;"));
        }
        if qh_shift == 0 {
            k.emit(format!("and.b32 {q_hi_s}, {qh_32}, 0x03030303;"));
        } else {
            let qh_t = k.reg(PtxType::U32);
            k.emit(format!("shr.u32 {qh_t}, {qh_32}, {qh_shift};"));
            k.emit(format!("and.b32 {q_hi_s}, {qh_t}, 0x03030303;"));
        }
        k.emit(format!("shl.b32 {q_hi2}, {q_hi_s}, 4;"));
        k.emit(format!("or.b32 {q_u6}, {q_lo4}, {q_hi2};"));
        k.emit(format!("not.b32 {not_q}, {q_u6};"));
        k.emit(format!("and.b32 {b5}, {not_q}, 0x20202020;"));
        k.emit(format!("mul.lo.u32 {sext}, {b5}, 7;"));
        k.emit(format!("and.b32 {q_lo5}, {q_u6}, 0x1f1f1f1f;"));
        k.emit(format!("or.b32 {q_pk}, {q_lo5}, {sext};"));

        let x_off_q = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {x_off_q}, {x_blk_off}, {};", quarter * 32));
        let xp_q = k.addr_add_u32_elem(x_q8_1, x_off_q, 1);
        let x_u32 = k.reg(PtxType::B32);
        k.emit(format!("ld.global.nc.b32 {x_u32}, [{xp_q}];"));

        let dot_q = k.reg(PtxType::S32);
        k.emit(format!("dp4a.s32.s32 {dot_q}, {q_pk}, {x_u32}, 0;"));

        let sc_s = k.reg(PtxType::S32);
        let sc_f = k.reg(PtxType::F32);
        let sb_q = k.reg(PtxType::U32);
        let xsc_q = k.reg(PtxType::F32);
        let dot_f = k.reg(PtxType::F32);
        let sc_tot = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.s8 {sc_s}, [{p_sc}+{}];", quarter * 2));
        k.emit(format!("cvt.rn.f32.s32 {sc_f}, {sc_s};"));
        k.emit(format!("add.u32 {sb_q}, {sb_blk}, {quarter};"));
        let xsc_p = k.addr_add_u32_elem(xsc_base, sb_q, 4);
        k.emit(format!("ld.global.nc.f32 {xsc_q}, [{xsc_p}];"));
        k.emit(format!("cvt.rn.f32.s32 {dot_f}, {dot_q};"));
        k.emit(format!("mul.f32 {sc_tot}, {sc_f}, {xsc_q};"));
        k.emit(format!("fma.rn.f32 {blk_acc}, {dot_f}, {sc_tot}, {blk_acc};"));
    }

    k.emit(format!("fma.rn.f32 {acc}, {d_f}, {blk_acc}, {acc};"));

    k.emit(format!("add.u32 {blk}, {blk}, 1;"));
    k.bra(&l_blp);
    k.emit_label(&l_bend);

    // 16-lane half-warp butterfly reduction.
    for offset in [8u32, 4, 2, 1] {
        let peer = k.reg(PtxType::F32);
        k.emit(format!("shfl.sync.bfly.b32 {peer}, {acc}, {offset}, 31, 0xffffffff;"));
        k.emit(format!("add.f32 {acc}, {acc}, {peer};"));
    }
    let p_h0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_h0}, {hlane}, 0;"));
    let bf_out = k.f32_to_bf16(acc);
    let yp = k.addr_add_u32_elem(y_bf16, row, 2);
    k.emit(format!("@{p_h0} st.global.b16 [{yp}], {bf_out};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Batched BF16 -> `Q8_1` activation pre-quantizer across `t_count` tokens.
/// Grid: `(ceil(cols / 128), t_count, 1)`, Block: `128`.
fn emit_quantize_x_bf16_to_q8_1_batch(k: &mut PtxKernel) {
    let x_bf16 = k.param_u64("x_bf16");
    let x_q8_1 = k.param_u64("x_q8_1");
    let t_count = k.param_u32("t_count");
    let cols = k.param_u32("cols");
    let q8_stride = k.param_u32("q8_stride");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();
    let t_idx = k.ctaid_y();

    let n_sb = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_sb}, {cols}, 5;"));
    let sb = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sb}, {cid}, 4, {wid};"));
    let l_done = k.label("qx81b_done");
    let p_oob_s = k.reg(PtxType::Pred);
    let p_oob_t = k.reg(PtxType::Pred);
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob_s}, {sb}, {n_sb};"));
    k.emit(format!("setp.ge.u32 {p_oob_t}, {t_idx}, {t_count};"));
    k.emit(format!("or.pred {p_oob}, {p_oob_s}, {p_oob_t};"));
    k.bra_if(p_oob, &l_done);

    let x_tok_el = k.reg(PtxType::U64);
    let x_tok_b = k.reg(PtxType::U64);
    let x_t = k.reg(PtxType::U64);
    let q_tok_b = k.reg(PtxType::U64);
    let q_t = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {x_tok_el}, {t_idx}, {cols};"));
    k.emit(format!("shl.b64 {x_tok_b}, {x_tok_el}, 1;"));
    k.emit(format!("add.u64 {x_t}, {x_bf16}, {x_tok_b};"));
    k.emit(format!("mul.wide.u32 {q_tok_b}, {t_idx}, {q8_stride};"));
    k.emit(format!("add.u64 {q_t}, {x_q8_1}, {q_tok_b};"));

    let x_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {x_idx}, {sb}, 32, {lane};"));
    let xp = k.addr_add_u32_elem(x_t, x_idx, 2);
    let xb = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {xb}, [{xp}];"));
    let xf = k.bf16_to_f32(xb);

    let ax = k.reg(PtxType::F32);
    k.emit(format!("abs.f32 {ax}, {xf};"));
    let amax = k.warp_reduce_max_f32(ax);

    let sc = k.reg(PtxType::F32);
    let p_nz = k.reg(PtxType::Pred);
    let inv = k.reg(PtxType::F32);
    let inv_nz = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {sc}, {amax}, 0f3c010204;"));
    k.emit(format!("setp.gt.f32 {p_nz}, {amax}, 0f322bcc77;"));
    k.emit(format!("div.approx.f32 {inv_nz}, 0f42fe0000, {amax};"));
    k.emit(format!("selp.f32 {inv}, {inv_nz}, 0f00000000, {p_nz};"));

    let qf = k.reg(PtxType::F32);
    let qi = k.reg(PtxType::S32);
    let qc = k.reg(PtxType::S32);
    let qb = k.reg(PtxType::U32);
    k.emit(format!("mul.f32 {qf}, {xf}, {inv};"));
    k.emit(format!("cvt.rni.s32.f32 {qi}, {qf};"));
    k.emit(format!("min.s32 {qc}, {qi}, 127;"));
    k.emit(format!("max.s32 {qc}, {qc}, -127;"));
    k.emit(format!("and.b32 {qb}, {qc}, 255;"));

    let qp = k.addr_add_u32_elem(q_t, x_idx, 1);
    k.emit(format!("st.global.u8 [{qp}], {qb};"));

    let sum_f = k.warp_reduce_sum_f32(xf);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let xsc_base = k.addr_add_u32_elem(q_t, cols, 1);
    let xsum_base = k.addr_add_u32_elem(xsc_base, n_sb, 4);
    let scp = k.addr_add_u32_elem(xsc_base, sb, 4);
    let sump = k.addr_add_u32_elem(xsum_base, sb, 4);
    k.emit(format!("@{p_l0} st.global.f32 [{scp}], {sc};"));
    k.emit(format!("@{p_l0} st.global.f32 [{sump}], {sum_f};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Batched `MT=8` `Q8_1`-x-`Q4_K` `dp4a` prefill GEMM: loads and unpacks each `Q4_K` superblock
/// once and reuses it across up to 8 tokens (8x weight DRAM reduction).
/// Grid: `(ceil(rows / 8), ceil(t_count / 8), 1)`, Block: `128`, Dynamic SMEM: `0`.
fn emit_gemm_q4k_q8_1_mt8_bf16(k: &mut PtxKernel) {
    let x_q8_1 = k.param_u64("x_q8_1");
    let w_q4k = k.param_u64("w_q4k");
    let y_bf16 = k.param_u64("y_bf16");
    let t_count = k.param_u32("t_count");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");
    let q8_stride = k.param_u32("q8_stride");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let hw_id = k.reg(PtxType::U32);
    let hlane = k.reg(PtxType::U32);
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();
    k.emit(format!("shr.u32 {hw_id}, {tid}, 4;"));
    k.emit(format!("and.b32 {hlane}, {tid}, 15;"));

    let row = k.reg(PtxType::U32);
    let t_base = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid_x}, 8, {hw_id};"));
    k.emit(format!("shl.b32 {t_base}, {cid_y}, 3;"));
    let l_done = k.label("gmq4k8_done");
    let p_oob_r = k.reg(PtxType::Pred);
    let p_oob_t = k.reg(PtxType::Pred);
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob_r}, {row}, {rows};"));
    k.emit(format!("setp.ge.u32 {p_oob_t}, {t_base}, {t_count};"));
    k.emit(format!("or.pred {p_oob}, {p_oob_r}, {p_oob_t};"));
    k.bra_if(p_oob, &l_done);

    let n_sb = k.reg(PtxType::U32);
    let n_blk = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_sb}, {cols}, 5;"));
    k.emit(format!("shr.u32 {n_blk}, {cols}, 8;"));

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
    k.emit(format!("shr.u32 {il}, {hlane}, 2;"));
    k.emit(format!("and.b32 {sub_l}, {hlane}, 3;"));
    k.emit(format!("shl.b32 {is_lo}, {il}, 1;"));
    k.emit(format!("add.u32 {is_hi}, {is_lo}, 1;"));
    k.emit(format!("setp.eq.u32 {p_sub0}, {sub_l}, 0;"));

    let qs_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {qs_off}, {hlane}, 8, 16;"));
    let il64 = k.reg(PtxType::U32);
    let loc_lo = k.reg(PtxType::U32);
    let loc_hi = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {il64}, {il}, 6;"));
    k.emit(format!("mad.lo.u32 {loc_lo}, {sub_l}, 8, {il64};"));
    k.emit(format!("add.u32 {loc_hi}, {loc_lo}, 32;"));

    let mut accs = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
    let mut x_tok_ptrs = [PtxReg { id: 0, ty: PtxType::U64 }; 8];
    let mut t_valid = [PtxReg { id: 0, ty: PtxType::Pred }; 8];
    for mt in 0..8u32 {
        let a = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {a}, 0f00000000;"));
        accs[mt as usize] = a;
        let ti = k.reg(PtxType::U32);
        let pv = k.reg(PtxType::Pred);
        k.emit(format!("add.u32 {ti}, {t_base}, {mt};"));
        k.emit(format!("setp.lt.u32 {pv}, {ti}, {t_count};"));
        t_valid[mt as usize] = pv;
        let toff = k.reg(PtxType::U64);
        let xp = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {toff}, {ti}, {q8_stride};"));
        k.emit(format!("add.u64 {xp}, {x_q8_1}, {toff};"));
        x_tok_ptrs[mt as usize] = xp;
    }

    let blk = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {blk}, 0;"));
    let l_blp = k.label("gmq4k8_blp");
    let l_bend = k.label("gmq4k8_bend");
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

    let dh_u = k.reg(PtxType::U32);
    let sc0 = k.reg(PtxType::U32);
    let sc1 = k.reg(PtxType::U32);
    let sc2 = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.v4.u32 {{{dh_u}, {sc0}, {sc1}, {sc2}}}, [{bp}];"));
    let qp = k.addr_add_u32_elem(bp, qs_off, 1);
    let qs_w0 = k.reg(PtxType::B32);
    let qs_w1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{qs_w0}, {qs_w1}}}, [{qp}];"));

    let dh_b = k.reg(PtxType::B32);
    k.emit(format!("mov.b32 {dh_b}, {dh_u};"));
    let (d_f, dmin_f) = k.f16x2_to_f32_pair(dh_b);
    let (sc_lo_u, m_lo_u) = unpack_q4k_scale_min_pair(k, sc0, sc1, sc2, is_lo);
    let (sc_hi_u, m_hi_u) = unpack_q4k_scale_min_pair(k, sc0, sc1, sc2, is_hi);

    let d_sc_lo = k.reg(PtxType::F32);
    let d_sc_hi = k.reg(PtxType::F32);
    let neg_dm_lo = k.reg(PtxType::F32);
    let neg_dm_hi = k.reg(PtxType::F32);
    let sclo_f = k.reg(PtxType::F32);
    let schi_f = k.reg(PtxType::F32);
    let mlo_f = k.reg(PtxType::F32);
    let mhi_f = k.reg(PtxType::F32);
    let neg_dmin = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {sclo_f}, {sc_lo_u};"));
    k.emit(format!("cvt.rn.f32.u32 {schi_f}, {sc_hi_u};"));
    k.emit(format!("cvt.rn.f32.u32 {mlo_f}, {m_lo_u};"));
    k.emit(format!("cvt.rn.f32.u32 {mhi_f}, {m_hi_u};"));
    k.emit(format!("mul.f32 {d_sc_lo}, {d_f}, {sclo_f};"));
    k.emit(format!("mul.f32 {d_sc_hi}, {d_f}, {schi_f};"));
    k.emit(format!("neg.f32 {neg_dmin}, {dmin_f};"));
    k.emit(format!("mul.f32 {neg_dm_lo}, {neg_dmin}, {mlo_f};"));
    k.emit(format!("mul.f32 {neg_dm_hi}, {neg_dmin}, {mhi_f};"));

    let q_lo0 = k.reg(PtxType::B32);
    let q_lo1 = k.reg(PtxType::B32);
    let q_hi0_sh = k.reg(PtxType::B32);
    let q_hi1_sh = k.reg(PtxType::B32);
    let q_hi0 = k.reg(PtxType::B32);
    let q_hi1 = k.reg(PtxType::B32);
    k.emit(format!("and.b32 {q_lo0}, {qs_w0}, 0x0f0f0f0f;"));
    k.emit(format!("and.b32 {q_lo1}, {qs_w1}, 0x0f0f0f0f;"));
    k.emit(format!("shr.b32 {q_hi0_sh}, {qs_w0}, 4;"));
    k.emit(format!("shr.b32 {q_hi1_sh}, {qs_w1}, 4;"));
    k.emit(format!("and.b32 {q_hi0}, {q_hi0_sh}, 0x0f0f0f0f;"));
    k.emit(format!("and.b32 {q_hi1}, {q_hi1_sh}, 0x0f0f0f0f;"));

    let blk256 = k.reg(PtxType::U32);
    let x_off_lo = k.reg(PtxType::U32);
    let x_off_hi = k.reg(PtxType::U32);
    let sb_lo = k.reg(PtxType::U32);
    let sc_boff = k.reg(PtxType::U32);
    let sum_boff = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {blk256}, {blk}, 8;"));
    k.emit(format!("add.u32 {x_off_lo}, {blk256}, {loc_lo};"));
    k.emit(format!("add.u32 {x_off_hi}, {blk256}, {loc_hi};"));
    k.emit(format!("mad.lo.u32 {sb_lo}, {blk}, 8, {is_lo};"));
    k.emit(format!("mad.lo.u32 {sc_boff}, {sb_lo}, 4, {cols};"));
    k.emit(format!("mad.lo.u32 {sum_boff}, {n_sb}, 4, {sc_boff};"));

    for mt in 0..8usize {
        let l_skip = k.label(&format!("gmq4k8_sk{mt}"));
        k.bra_if_not(t_valid[mt], &l_skip);
        let xbase = x_tok_ptrs[mt];
        let xp_lo = k.addr_add_u32_elem(xbase, x_off_lo, 1);
        let xp_hi = k.addr_add_u32_elem(xbase, x_off_hi, 1);
        let xq_lo0 = k.reg(PtxType::B32);
        let xq_lo1 = k.reg(PtxType::B32);
        let xq_hi0 = k.reg(PtxType::B32);
        let xq_hi1 = k.reg(PtxType::B32);
        k.emit(format!("ld.global.nc.v2.b32 {{{xq_lo0}, {xq_lo1}}}, [{xp_lo}];"));
        k.emit(format!("ld.global.nc.v2.b32 {{{xq_hi0}, {xq_hi1}}}, [{xp_hi}];"));

        let xsc_p = k.addr_add_u32_elem(xbase, sc_boff, 1);
        let xsum_p = k.addr_add_u32_elem(xbase, sum_boff, 1);
        let xsc_lo = k.reg(PtxType::F32);
        let xsc_hi = k.reg(PtxType::F32);
        let xsum_lo = k.reg(PtxType::F32);
        let xsum_hi = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.v2.f32 {{{xsc_lo}, {xsc_hi}}}, [{xsc_p}];"));
        k.emit(format!("ld.global.nc.v2.f32 {{{xsum_lo}, {xsum_hi}}}, [{xsum_p}];"));

        let dot_lo = k.reg(PtxType::S32);
        let dot_hi = k.reg(PtxType::S32);
        k.emit(format!("dp4a.s32.s32 {dot_lo}, {q_lo0}, {xq_lo0}, 0;"));
        k.emit(format!("dp4a.s32.s32 {dot_lo}, {q_lo1}, {xq_lo1}, {dot_lo};"));
        k.emit(format!("dp4a.s32.s32 {dot_hi}, {q_hi0}, {xq_hi0}, 0;"));
        k.emit(format!("dp4a.s32.s32 {dot_hi}, {q_hi1}, {xq_hi1}, {dot_hi};"));

        let dlo_f = k.reg(PtxType::F32);
        let dhi_f = k.reg(PtxType::F32);
        let s_lo = k.reg(PtxType::F32);
        let s_hi = k.reg(PtxType::F32);
        k.emit(format!("cvt.rn.f32.s32 {dlo_f}, {dot_lo};"));
        k.emit(format!("cvt.rn.f32.s32 {dhi_f}, {dot_hi};"));
        k.emit(format!("mul.f32 {s_lo}, {d_sc_lo}, {xsc_lo};"));
        k.emit(format!("mul.f32 {s_hi}, {d_sc_hi}, {xsc_hi};"));
        let a = accs[mt];
        k.emit(format!("fma.rn.f32 {a}, {dlo_f}, {s_lo}, {a};"));
        k.emit(format!("fma.rn.f32 {a}, {dhi_f}, {s_hi}, {a};"));
        k.emit(format!("@{p_sub0} fma.rn.f32 {a}, {neg_dm_lo}, {xsum_lo}, {a};"));
        k.emit(format!("@{p_sub0} fma.rn.f32 {a}, {neg_dm_hi}, {xsum_hi}, {a};"));
        k.emit_label(&l_skip);
    }

    k.emit(format!("add.u32 {blk}, {blk}, 1;"));
    k.bra(&l_blp);
    k.emit_label(&l_bend);

    let p_h0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_h0}, {hlane}, 0;"));
    for mt in 0..8usize {
        let l_wskip = k.label(&format!("gmq4k8_wsk{mt}"));
        k.bra_if_not(t_valid[mt], &l_wskip);
        let a = accs[mt];
        for offset in [8u32, 4, 2, 1] {
            let peer = k.reg(PtxType::F32);
            k.emit(format!("shfl.sync.bfly.b32 {peer}, {a}, {offset}, 31, 0xffffffff;"));
            k.emit(format!("add.f32 {a}, {a}, {peer};"));
        }
        let bf = k.f32_to_bf16(a);
        let ti = k.reg(PtxType::U32);
        let y_el = k.reg(PtxType::U64);
        let y_b = k.reg(PtxType::U64);
        let yp = k.reg(PtxType::U64);
        k.emit(format!("add.u32 {ti}, {t_base}, {mt};"));
        k.emit(format!("mul.wide.u32 {y_el}, {ti}, {rows};"));
        k.emit(format!("add.u64 {y_el}, {y_el}, 0;"));
        let r64 = k.reg(PtxType::U64);
        k.emit(format!("cvt.u64.u32 {r64}, {row};"));
        k.emit(format!("add.u64 {y_el}, {y_el}, {r64};"));
        k.emit(format!("shl.b64 {y_b}, {y_el}, 1;"));
        k.emit(format!("add.u64 {yp}, {y_bf16}, {y_b};"));
        k.emit(format!("@{p_h0} st.global.b16 [{yp}], {bf};"));
        k.emit_label(&l_wskip);
    }

    k.emit_label(&l_done);
    k.ret();
}

/// Batched `MT=8` `Q8_1`-x-`Q6_K` `dp4a` prefill GEMM: unpacks each `Q6_K` superblock once
/// and reuses it across up to 8 tokens (8x weight DRAM reduction).
/// Grid: `(ceil(rows / 8), ceil(t_count / 8), 1)`, Block: `128`, Dynamic SMEM: `0`.
fn emit_gemm_q6k_q8_1_mt8_bf16(k: &mut PtxKernel) {
    let x_q8_1 = k.param_u64("x_q8_1");
    let w_q6k = k.param_u64("w_q6k");
    let y_bf16 = k.param_u64("y_bf16");
    let t_count = k.param_u32("t_count");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");
    let q8_stride = k.param_u32("q8_stride");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let hw_id = k.reg(PtxType::U32);
    let hlane = k.reg(PtxType::U32);
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();
    k.emit(format!("shr.u32 {hw_id}, {tid}, 4;"));
    k.emit(format!("and.b32 {hlane}, {tid}, 15;"));

    let row = k.reg(PtxType::U32);
    let t_base = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid_x}, 8, {hw_id};"));
    k.emit(format!("shl.b32 {t_base}, {cid_y}, 3;"));
    let l_done = k.label("gmq6k8_done");
    let p_oob_r = k.reg(PtxType::Pred);
    let p_oob_t = k.reg(PtxType::Pred);
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob_r}, {row}, {rows};"));
    k.emit(format!("setp.ge.u32 {p_oob_t}, {t_base}, {t_count};"));
    k.emit(format!("or.pred {p_oob}, {p_oob_r}, {p_oob_t};"));
    k.bra_if(p_oob, &l_done);

    let n_blk = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_blk}, {cols}, 8;"));
    let row_blk_off = k.reg(PtxType::U64);
    let row_boff = k.reg(PtxType::U64);
    let row_ptr = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_blk_off}, {row}, {n_blk};"));
    k.emit(format!("mul.lo.u64 {row_boff}, {row_blk_off}, 210;"));
    k.emit(format!("add.u64 {row_ptr}, {w_q6k}, {row_boff};"));

    let n_idx = k.reg(PtxType::U32);
    let sub = k.reg(PtxType::U32);
    let l0 = k.reg(PtxType::U32);
    let is_idx = k.reg(PtxType::U32);
    let ql_off0 = k.reg(PtxType::U32);
    let ql_off1 = k.reg(PtxType::U32);
    let qh_off = k.reg(PtxType::U32);
    let sc_off = k.reg(PtxType::U32);
    let y_loc = k.reg(PtxType::U32);
    let sb_base = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_idx}, {hlane}, 3;"));
    k.emit(format!("and.b32 {sub}, {hlane}, 7;"));
    k.emit(format!("shl.b32 {l0}, {sub}, 2;"));
    k.emit(format!("shr.u32 {is_idx}, {l0}, 4;"));
    k.emit(format!("mad.lo.u32 {ql_off0}, {n_idx}, 64, {l0};"));
    k.emit(format!("add.u32 {ql_off1}, {ql_off0}, 32;"));
    k.emit(format!("mad.lo.u32 {qh_off}, {n_idx}, 32, {l0};"));
    k.emit(format!("add.u32 {qh_off}, {qh_off}, 128;"));
    k.emit(format!("mad.lo.u32 {sc_off}, {n_idx}, 8, {is_idx};"));
    k.emit(format!("add.u32 {sc_off}, {sc_off}, 192;"));
    k.emit(format!("mad.lo.u32 {y_loc}, {n_idx}, 128, {l0};"));
    k.emit(format!("shl.b32 {sb_base}, {n_idx}, 2;"));

    let mut accs = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
    let mut x_tok_ptrs = [PtxReg { id: 0, ty: PtxType::U64 }; 8];
    let mut t_valid = [PtxReg { id: 0, ty: PtxType::Pred }; 8];
    for mt in 0..8u32 {
        let a = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {a}, 0f00000000;"));
        accs[mt as usize] = a;
        let ti = k.reg(PtxType::U32);
        let pv = k.reg(PtxType::Pred);
        k.emit(format!("add.u32 {ti}, {t_base}, {mt};"));
        k.emit(format!("setp.lt.u32 {pv}, {ti}, {t_count};"));
        t_valid[mt as usize] = pv;
        let toff = k.reg(PtxType::U64);
        let xp = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {toff}, {ti}, {q8_stride};"));
        k.emit(format!("add.u64 {xp}, {x_q8_1}, {toff};"));
        x_tok_ptrs[mt as usize] = xp;
    }

    let blk = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {blk}, 0;"));
    let l_blp = k.label("gmq6k8_blp");
    let l_bend = k.label("gmq6k8_bend");
    let p_blp = k.reg(PtxType::Pred);
    k.emit_label(&l_blp);
    k.emit(format!("setp.ge.u32 {p_blp}, {blk}, {n_blk};"));
    k.bra_if(p_blp, &l_bend);

    let b64 = k.reg(PtxType::U64);
    let boff = k.reg(PtxType::U64);
    let bp = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {b64}, {blk};"));
    k.emit(format!("mul.lo.u64 {boff}, {b64}, 210;"));
    k.emit(format!("add.u64 {bp}, {row_ptr}, {boff};"));

    let d_b16 = k.reg(PtxType::B16);
    let d_f = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.b16 {d_b16}, [{bp}+208];"));
    k.emit(format!("cvt.f32.f16 {d_f}, {d_b16};"));

    let p_ql0 = k.addr_add_u32_elem(bp, ql_off0, 1);
    let p_ql1 = k.addr_add_u32_elem(bp, ql_off1, 1);
    let p_qh = k.addr_add_u32_elem(bp, qh_off, 1);
    let p_sc = k.addr_add_u32_elem(bp, sc_off, 1);
    let ql0_lo = k.reg(PtxType::U32);
    let ql0_hi = k.reg(PtxType::U32);
    let ql1_lo = k.reg(PtxType::U32);
    let ql1_hi = k.reg(PtxType::U32);
    let qh_lo = k.reg(PtxType::U32);
    let qh_hi = k.reg(PtxType::U32);
    let ql0_32 = k.reg(PtxType::U32);
    let ql1_32 = k.reg(PtxType::U32);
    let qh_32 = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u16 {ql0_lo}, [{p_ql0}];"));
    k.emit(format!("ld.global.nc.u16 {ql0_hi}, [{p_ql0}+2];"));
    k.emit(format!("ld.global.nc.u16 {ql1_lo}, [{p_ql1}];"));
    k.emit(format!("ld.global.nc.u16 {ql1_hi}, [{p_ql1}+2];"));
    k.emit(format!("ld.global.nc.u16 {qh_lo}, [{p_qh}];"));
    k.emit(format!("ld.global.nc.u16 {qh_hi}, [{p_qh}+2];"));
    k.emit(format!("shl.b32 {ql0_hi}, {ql0_hi}, 16;"));
    k.emit(format!("or.b32 {ql0_32}, {ql0_lo}, {ql0_hi};"));
    k.emit(format!("shl.b32 {ql1_hi}, {ql1_hi}, 16;"));
    k.emit(format!("or.b32 {ql1_32}, {ql1_lo}, {ql1_hi};"));
    k.emit(format!("shl.b32 {qh_hi}, {qh_hi}, 16;"));
    k.emit(format!("or.b32 {qh_32}, {qh_lo}, {qh_hi};"));

    // Unpack 4 quarters of signed 6-bit weights and d*scale ONCE for all 8 tokens.
    let mut q_pks = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
    let mut d_scs = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for quarter in 0..4u32 {
        let src_ql = if quarter % 2 == 0 { ql0_32 } else { ql1_32 };
        let ql_shift = if quarter < 2 { 0u32 } else { 4u32 };
        let qh_shift = quarter * 2;
        let q_lo4 = k.reg(PtxType::U32);
        let q_hi_s = k.reg(PtxType::U32);
        let q_hi2 = k.reg(PtxType::U32);
        let q_u6 = k.reg(PtxType::U32);
        let not_q = k.reg(PtxType::U32);
        let b5 = k.reg(PtxType::U32);
        let sext = k.reg(PtxType::U32);
        let q_lo5 = k.reg(PtxType::U32);
        let q_pk = k.reg(PtxType::B32);
        if ql_shift == 0 {
            k.emit(format!("and.b32 {q_lo4}, {src_ql}, 0x0f0f0f0f;"));
        } else {
            let ql_s = k.reg(PtxType::U32);
            k.emit(format!("shr.u32 {ql_s}, {src_ql}, 4;"));
            k.emit(format!("and.b32 {q_lo4}, {ql_s}, 0x0f0f0f0f;"));
        }
        if qh_shift == 0 {
            k.emit(format!("and.b32 {q_hi_s}, {qh_32}, 0x03030303;"));
        } else {
            let qh_t = k.reg(PtxType::U32);
            k.emit(format!("shr.u32 {qh_t}, {qh_32}, {qh_shift};"));
            k.emit(format!("and.b32 {q_hi_s}, {qh_t}, 0x03030303;"));
        }
        k.emit(format!("shl.b32 {q_hi2}, {q_hi_s}, 4;"));
        k.emit(format!("or.b32 {q_u6}, {q_lo4}, {q_hi2};"));
        k.emit(format!("not.b32 {not_q}, {q_u6};"));
        k.emit(format!("and.b32 {b5}, {not_q}, 0x20202020;"));
        k.emit(format!("mul.lo.u32 {sext}, {b5}, 7;"));
        k.emit(format!("and.b32 {q_lo5}, {q_u6}, 0x1f1f1f1f;"));
        k.emit(format!("or.b32 {q_pk}, {q_lo5}, {sext};"));
        q_pks[quarter as usize] = q_pk;

        let sc_s = k.reg(PtxType::S32);
        let sc_f = k.reg(PtxType::F32);
        let d_sc = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.s8 {sc_s}, [{p_sc}+{}];", quarter * 2));
        k.emit(format!("cvt.rn.f32.s32 {sc_f}, {sc_s};"));
        k.emit(format!("mul.f32 {d_sc}, {d_f}, {sc_f};"));
        d_scs[quarter as usize] = d_sc;
    }

    let blk256 = k.reg(PtxType::U32);
    let x_blk_off = k.reg(PtxType::U32);
    let blk8 = k.reg(PtxType::U32);
    let sb_blk = k.reg(PtxType::U32);
    let sc_boff = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {blk256}, {blk}, 8;"));
    k.emit(format!("add.u32 {x_blk_off}, {blk256}, {y_loc};"));
    k.emit(format!("shl.b32 {blk8}, {blk}, 3;"));
    k.emit(format!("add.u32 {sb_blk}, {blk8}, {sb_base};"));
    k.emit(format!("mad.lo.u32 {sc_boff}, {sb_blk}, 4, {cols};"));

    for mt in 0..8usize {
        let l_skip = k.label(&format!("gmq6k8_sk{mt}"));
        k.bra_if_not(t_valid[mt], &l_skip);
        let xbase = x_tok_ptrs[mt];
        let x_p0 = k.addr_add_u32_elem(xbase, x_blk_off, 1);
        let xsc_p0 = k.addr_add_u32_elem(xbase, sc_boff, 1);
        let xsc0 = k.reg(PtxType::F32);
        let xsc1 = k.reg(PtxType::F32);
        let xsc2 = k.reg(PtxType::F32);
        let xsc3 = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.v4.f32 {{{xsc0}, {xsc1}, {xsc2}, {xsc3}}}, [{xsc_p0}];"));
        let xscs = [xsc0, xsc1, xsc2, xsc3];
        let a = accs[mt];
        for quarter in 0..4usize {
            let x_u32 = k.reg(PtxType::B32);
            let dot_q = k.reg(PtxType::S32);
            let dot_f = k.reg(PtxType::F32);
            let sc_tot = k.reg(PtxType::F32);
            k.emit(format!("ld.global.nc.b32 {x_u32}, [{x_p0}+{}];", quarter * 32));
            k.emit(format!("dp4a.s32.s32 {dot_q}, {}, {x_u32}, 0;", q_pks[quarter]));
            k.emit(format!("cvt.rn.f32.s32 {dot_f}, {dot_q};"));
            k.emit(format!("mul.f32 {sc_tot}, {}, {};", d_scs[quarter], xscs[quarter]));
            k.emit(format!("fma.rn.f32 {a}, {dot_f}, {sc_tot}, {a};"));
        }
        k.emit_label(&l_skip);
    }

    k.emit(format!("add.u32 {blk}, {blk}, 1;"));
    k.bra(&l_blp);
    k.emit_label(&l_bend);

    let p_h0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_h0}, {hlane}, 0;"));
    for mt in 0..8usize {
        let l_wskip = k.label(&format!("gmq6k8_wsk{mt}"));
        k.bra_if_not(t_valid[mt], &l_wskip);
        let a = accs[mt];
        for offset in [8u32, 4, 2, 1] {
            let peer = k.reg(PtxType::F32);
            k.emit(format!("shfl.sync.bfly.b32 {peer}, {a}, {offset}, 31, 0xffffffff;"));
            k.emit(format!("add.f32 {a}, {a}, {peer};"));
        }
        let bf = k.f32_to_bf16(a);
        let ti = k.reg(PtxType::U32);
        let y_el = k.reg(PtxType::U64);
        let r64 = k.reg(PtxType::U64);
        let y_b = k.reg(PtxType::U64);
        let yp = k.reg(PtxType::U64);
        k.emit(format!("add.u32 {ti}, {t_base}, {mt};"));
        k.emit(format!("mul.wide.u32 {y_el}, {ti}, {rows};"));
        k.emit(format!("cvt.u64.u32 {r64}, {row};"));
        k.emit(format!("add.u64 {y_el}, {y_el}, {r64};"));
        k.emit(format!("shl.b64 {y_b}, {y_el}, 1;"));
        k.emit(format!("add.u64 {yp}, {y_bf16}, {y_b};"));
        k.emit(format!("@{p_h0} st.global.b16 [{yp}], {bf};"));
        k.emit_label(&l_wskip);
    }

    k.emit_label(&l_done);
    k.ret();
}

use super::builder::{PtxKernel, PtxModule, PtxReg, PtxTarget, PtxType};

pub fn build_exl3_module(target: PtxTarget) -> String {
    let mut m = PtxModule::new(target);

    m.add_kernel("dequant_exl3_mul1_tiles_bf16", emit_dequant_exl3_mul1_tiles_bf16);
    m.add_kernel("exl3_wht128_rows_suh_bf16", emit_exl3_wht128_rows_suh_bf16);
    m.add_kernel("exl3_wht128_cols_svh_bf16", emit_exl3_wht128_cols_svh_bf16);
    m.add_kernel("gemv_exl3_4bit_t1_bf16", emit_gemv_exl3_4bit_t1_bf16);
    m.add_kernel("gemv_exl3_4bit_batch_bf16", emit_gemv_exl3_4bit_batch_bf16);
    m.add_kernel("gemv_exl3_kbit_batch_bf16", emit_gemv_exl3_kbit_batch_bf16);
    m.add_kernel("gemm_exl3_mt8_bf16", emit_gemm_exl3_mt8_bf16);
    m.add_kernel("exl3_4bit_splitk_part_f32", emit_exl3_4bit_splitk_part_f32);
    m.add_kernel("exl3_4bit_mul1_splitk_part_f32", emit_exl3_4bit_mul1_splitk_part_f32);
    m.add_kernel("exl3_3bit_splitk_part_f32", emit_exl3_3bit_splitk_part_f32);
    m.add_kernel("exl3_wht128_vec_f16", emit_exl3_wht128_vec_f16);
    m.add_kernel("exl3_3bit_lcg_splitk_part_f32", emit_exl3_3bit_lcg_splitk_part_f32);
    m.add_kernel("exl3_kbit_splitk_part_f32", emit_exl3_kbit_splitk_part_f32);
    m.add_kernel("exl3_splitk_wht128_svh_bf16", emit_exl3_splitk_wht128_svh_bf16);
    m.add_kernel("moe_up_act_exl3_t1", emit_moe_up_act_exl3_t1);
    m.add_kernel("moe_down_combine_exl3_t1", emit_moe_down_combine_exl3_t1);
    m.add_kernel("moe_up_act_exl3_dedup", emit_moe_up_act_exl3_dedup);
    m.add_kernel("moe_down_combine_exl3_dedup", emit_moe_down_combine_exl3_dedup);

    m.finish()
}

fn emit_decode_exl3_mul1_raw_f16x2(k: &mut PtxKernel, w0: PtxReg, w1: PtxReg) -> PtxReg {
    let m0 = k.reg(PtxType::U32);
    let m1 = k.reg(PtxType::U32);
    let x0 = k.reg(PtxType::U32);
    let x1 = k.reg(PtxType::U32);
    let s0 = k.reg(PtxType::U32);
    let s1 = k.reg(PtxType::U32);
    let h01 = k.reg(PtxType::B32);
    k.emit(format!("and.b32 {m0}, {w0}, 0xffff;"));
    k.emit(format!("and.b32 {m1}, {w1}, 0xffff;"));
    k.emit(format!("mul.lo.u32 {x0}, {m0}, 0x83DCD12D;"));
    k.emit(format!("mul.lo.u32 {x1}, {m1}, 0x83DCD12D;"));
    k.emit(format!("dp4a.u32.u32 {s0}, {x0}, 0x01010101, 0x6400;"));
    k.emit(format!("dp4a.u32.u32 {s1}, {x1}, 0x01010101, 0x6400;"));
    k.emit(format!("prmt.b32 {h01}, {s0}, {s1}, 0x5410;"));
    h01
}

/// Decodes two 16-bit EXL3 trellis states `(w0, w1)` into a packed `f16x2` (`b32`).
/// Supports all three official ExLlamaV3 codebooks via runtime `cb_id` (0=3inst, 1=mcg, 2=mul1).
fn emit_decode_exl3_pair_f16x2(k: &mut PtxKernel, w0: PtxReg, w1: PtxReg, cb_id: PtxReg) -> PtxReg {
    let m0 = k.reg(PtxType::U32);
    let m1 = k.reg(PtxType::U32);
    let out = k.reg(PtxType::B32);
    k.emit(format!("and.b32 {m0}, {w0}, 0xffff;"));
    k.emit(format!("and.b32 {m1}, {w1}, 0xffff;"));

    let p_mul1 = k.reg(PtxType::Pred);
    let l_non_mul1 = k.label("cb_non_mul1");
    let l_done = k.label("cb_done");
    k.emit(format!("setp.eq.u32 {p_mul1}, {cb_id}, 2;"));
    k.bra_if_not(p_mul1, &l_non_mul1);
    {
        let x0 = k.reg(PtxType::U32);
        let x1 = k.reg(PtxType::U32);
        let s0 = k.reg(PtxType::U32);
        let s1 = k.reg(PtxType::U32);
        let h01 = k.reg(PtxType::B32);
        let ki = k.reg(PtxType::B32);
        let kb = k.reg(PtxType::B32);
        k.emit(format!("mul.lo.u32 {x0}, {m0}, 0x83DCD12D;"));
        k.emit(format!("mul.lo.u32 {x1}, {m1}, 0x83DCD12D;"));
        k.emit(format!("dp4a.u32.u32 {s0}, {x0}, 0x01010101, 0x6400;"));
        k.emit(format!("dp4a.u32.u32 {s1}, {x1}, 0x01010101, 0x6400;"));
        k.emit(format!("prmt.b32 {h01}, {s0}, {s1}, 0x5410;"));
        k.emit(format!("mov.b32 {ki}, 0x1eee1eee;"));
        k.emit(format!("mov.b32 {kb}, 0xc931c931;"));
        k.emit(format!("fma.rn.f16x2 {out}, {h01}, {ki}, {kb};"));
        k.bra(&l_done);
    }
    k.emit_label(&l_non_mul1);
    {
        let p_mcg = k.reg(PtxType::Pred);
        let mul_c = k.reg(PtxType::U32);
        let add_c = k.reg(PtxType::U32);
        k.emit(format!("setp.eq.u32 {p_mcg}, {cb_id}, 1;"));
        k.emit(format!("selp.u32 {mul_c}, 0xCBAC1FED, 89226354, {p_mcg};"));
        k.emit(format!("selp.u32 {add_c}, 0, 64248484, {p_mcg};"));
        let x0 = k.reg(PtxType::U32);
        let x1 = k.reg(PtxType::U32);
        let d0 = k.reg(PtxType::B32);
        let d1 = k.reg(PtxType::B32);
        k.emit(format!("mad.lo.u32 {x0}, {m0}, {mul_c}, {add_c};"));
        k.emit(format!("mad.lo.u32 {x1}, {m1}, {mul_c}, {add_c};"));
        k.emit(format!("lop3.b32 {x0}, {x0}, 0x8fff8fff, 0x3b603b60, 0x6a;"));
        k.emit(format!("lop3.b32 {x1}, {x1}, 0x8fff8fff, 0x3b603b60, 0x6a;"));
        k.emit(format!("prmt.b32 {d0}, {x0}, {x1}, 0x5410;"));
        k.emit(format!("prmt.b32 {d1}, {x0}, {x1}, 0x7632;"));
        k.emit(format!("add.f16x2 {out}, {d0}, {d1};"));
    }
    k.emit_label(&l_done);
    out
}

/// Decodes 8 weights of a 16x16 4-bit EXL3 `mul1` tile (`32 x u32` = 128 B) for `lane`.
/// Returns `(f00, f01, f10, f11)` as 4 `f16x2` (`b32`):
/// - `f00`: `(n = lane>>2,     k = (lane&3)*2 .. +1)`
/// - `f01`: `(n = lane>>2,     k = (lane&3)*2 + 8 .. +9)`
/// - `f10`: `(n = lane>>2 + 8, k = (lane&3)*2 .. +1)`
/// - `f11`: `(n = lane>>2 + 8, k = (lane&3)*2 + 8 .. +9)`
fn emit_dq8_exl3_4bit(k: &mut PtxKernel, b: PtxReg, lane: PtxReg, cb_id: PtxReg) -> [PtxReg; 4] {
    let prev_l = k.reg(PtxType::U32);
    let a = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {prev_l}, {lane}, 31;"));
    k.emit(format!("and.b32 {prev_l}, {prev_l}, 31;"));
    k.emit(format!(
        "shfl.sync.idx.b32 {a}, {b}, {prev_l}, 31, 0xffffffff;"
    ));

    let s = k.reg(PtxType::U32);
    let b_sh4 = k.reg(PtxType::U32);
    k.emit(format!("shf.r.wrap.b32 {s}, {b}, {a}, 20;"));
    k.emit(format!("shr.u32 {b_sh4}, {b}, 4;"));

    let w7 = b;
    let w6 = b_sh4;
    let w5 = k.reg(PtxType::U32);
    let w4 = k.reg(PtxType::U32);
    let w3 = k.reg(PtxType::U32);
    let w2 = s;
    let w1 = k.reg(PtxType::U32);
    let w0 = k.reg(PtxType::U32);
    k.emit(format!("prmt.b32 {w5}, {b}, 0, 0x7721;"));
    k.emit(format!("prmt.b32 {w4}, {b_sh4}, 0, 0x7721;"));
    k.emit(format!("shr.u32 {w3}, {b}, 16;"));
    k.emit(format!("bfe.u32 {w1}, {s}, 4, 16;"));
    k.emit(format!("prmt.b32 {w0}, {s}, 0, 0x7721;"));

    let f00 = emit_decode_exl3_pair_f16x2(k, w0, w1, cb_id);
    let f01 = emit_decode_exl3_pair_f16x2(k, w2, w3, cb_id);
    let f10 = emit_decode_exl3_pair_f16x2(k, w4, w5, cb_id);
    let f11 = emit_decode_exl3_pair_f16x2(k, w6, w7, cb_id);
    [f00, f01, f10, f11]
}

fn emit_dq8_mul1_4bit_raw(k: &mut PtxKernel, b: PtxReg, lane: PtxReg) -> [PtxReg; 4] {
    let prev_l = k.reg(PtxType::U32);
    let a = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {prev_l}, {lane}, 31;"));
    k.emit(format!("and.b32 {prev_l}, {prev_l}, 31;"));
    k.emit(format!(
        "shfl.sync.idx.b32 {a}, {b}, {prev_l}, 31, 0xffffffff;"
    ));

    let s = k.reg(PtxType::U32);
    let b_hi20 = k.reg(PtxType::U32);
    let a_lo12 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {b_hi20}, {b}, 20;"));
    k.emit(format!("shl.b32 {a_lo12}, {a}, 12;"));
    k.emit(format!("or.b32 {s}, {b_hi20}, {a_lo12};"));

    let b_sh4 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {b_sh4}, {b}, 4;"));
    let w7 = b;
    let w6 = b_sh4;
    let w5 = k.reg(PtxType::U32);
    let w4 = k.reg(PtxType::U32);
    let w3 = k.reg(PtxType::U32);
    let w2 = s;
    let w1 = k.reg(PtxType::U32);
    let w0 = k.reg(PtxType::U32);
    k.emit(format!("prmt.b32 {w5}, {b}, 0, 0x7721;"));
    k.emit(format!("prmt.b32 {w4}, {b_sh4}, 0, 0x7721;"));
    k.emit(format!("shr.u32 {w3}, {b}, 16;"));
    k.emit(format!("bfe.u32 {w1}, {s}, 4, 16;"));
    k.emit(format!("prmt.b32 {w0}, {s}, 0, 0x7721;"));

    let f00 = emit_decode_exl3_mul1_raw_f16x2(k, w0, w1);
    let f01 = emit_decode_exl3_mul1_raw_f16x2(k, w2, w3);
    let f10 = emit_decode_exl3_mul1_raw_f16x2(k, w4, w5);
    let f11 = emit_decode_exl3_mul1_raw_f16x2(k, w6, w7);
    [f00, f01, f10, f11]
}

/// Decodes 8 weights of a 16x16 6-bit EXL3 tile (`48 x u32` = 192 B) for `lane`.
fn emit_dq8_exl3_6bit(k: &mut PtxKernel, tile_ptr: PtxReg, lane: PtxReg, cb_id: PtxReg) -> [PtxReg; 4] {
    let tmp = k.reg(PtxType::U32);
    let idx2 = k.reg(PtxType::U32);
    let idx1 = k.reg(PtxType::U32);
    let idx0_m = k.reg(PtxType::U32);
    let idx0 = k.reg(PtxType::U32);
    let p_nz = k.reg(PtxType::Pred);
    k.emit(format!("mad.lo.u32 {tmp}, {lane}, 48, 1583;"));
    k.emit(format!("shr.u32 {tmp}, {tmp}, 5;"));
    k.emit(format!("sub.u32 {idx2}, {tmp}, 48;"));
    k.emit(format!("sub.u32 {idx1}, {idx2}, 1;"));
    k.emit(format!("setp.ne.u32 {p_nz}, {idx1}, 0;"));
    k.emit(format!("sub.u32 {idx0_m}, {idx1}, 1;"));
    k.emit(format!("selp.u32 {idx0}, {idx0_m}, 47, {p_nz};"));

    let l_odd = k.reg(PtxType::U32);
    let p_odd = k.reg(PtxType::Pred);
    let sh = k.reg(PtxType::U32);
    k.emit(format!("and.b32 {l_odd}, {lane}, 1;"));
    k.emit(format!("setp.ne.u32 {p_odd}, {l_odd}, 0;"));
    k.emit(format!("selp.u32 {sh}, 0, 16, {p_odd};"));

    let p0 = k.addr_add_u32_elem(tile_ptr, idx0, 4);
    let p1 = k.addr_add_u32_elem(tile_ptr, idx1, 4);
    let p2 = k.addr_add_u32_elem(tile_ptr, idx2, 4);
    let u0 = k.reg(PtxType::U32);
    let u1 = k.reg(PtxType::U32);
    let u2 = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {u0}, [{p0}];"));
    k.emit(format!("ld.global.nc.u32 {u1}, [{p1}];"));
    k.emit(format!("ld.global.nc.u32 {u2}, [{p2}];"));

    let lo = k.reg(PtxType::U32);
    let mid = k.reg(PtxType::U32);
    let m0 = k.reg(PtxType::U32);
    k.emit(format!("shf.r.wrap.b32 {lo}, {u2}, {u1}, {sh};"));
    k.emit(format!("shf.r.wrap.b32 {mid}, {u1}, {u0}, {sh};"));
    k.emit(format!("shf.r.wrap.b32 {m0}, {lo}, {mid}, 18;"));

    let w7 = lo;
    let w6 = k.reg(PtxType::U32);
    let w5 = k.reg(PtxType::U32);
    let w4 = m0;
    let w3 = k.reg(PtxType::U32);
    let w2 = k.reg(PtxType::U32);
    let w1 = k.reg(PtxType::U32);
    let w0 = k.reg(PtxType::U32);
    k.emit(format!("bfe.u32 {w6}, {lo}, 6, 16;"));
    k.emit(format!("bfe.u32 {w5}, {lo}, 12, 16;"));
    k.emit(format!("bfe.u32 {w3}, {m0}, 6, 16;"));
    k.emit(format!("bfe.u32 {w2}, {m0}, 12, 16;"));
    k.emit(format!("bfe.u32 {w1}, {mid}, 4, 16;"));
    k.emit(format!("bfe.u32 {w0}, {mid}, 10, 16;"));

    let f00 = emit_decode_exl3_pair_f16x2(k, w0, w1, cb_id);
    let f01 = emit_decode_exl3_pair_f16x2(k, w2, w3, cb_id);
    let f10 = emit_decode_exl3_pair_f16x2(k, w4, w5, cb_id);
    let f11 = emit_decode_exl3_pair_f16x2(k, w6, w7, cb_id);
    [f00, f01, f10, f11]
}

/// Decodes 8 weights of a 16x16 EXL3 tile (`8*k_bits x u32` = `32*k_bits` B) for `lane`
/// for arbitrary `k_bits in 2..=8`.
fn emit_dq8_exl3_kbit(
    k: &mut PtxKernel,
    tile_ptr: PtxReg,
    lane: PtxReg,
    k_bits: PtxReg,
    cb_id: PtxReg,
) -> [PtxReg; 4] {
    let tile_words = k.reg(PtxType::U32);
    let tile_words_m1 = k.reg(PtxType::U32);
    let total_bits = k.reg(PtxType::U32);
    let lane_plus1 = k.reg(PtxType::U32);
    let lane_bits = k.reg(PtxType::U32);
    let c_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {tile_words}, {k_bits}, 3;"));
    k.emit(format!("sub.u32 {tile_words_m1}, {tile_words}, 1;"));
    k.emit(format!("shl.b32 {total_bits}, {k_bits}, 8;"));
    k.emit(format!("add.u32 {lane_plus1}, {lane}, 1;"));
    k.emit(format!("mul.lo.u32 {lane_bits}, {lane_plus1}, {tile_words};"));
    k.emit(format!("sub.u32 {c_base}, {total_bits}, {lane_bits};"));

    let mut w = [PtxReg { id: 0, ty: PtxType::U32 }; 8];
    for p in 0..8u32 {
        let c = if p == 0 {
            c_base
        } else {
            let r = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {r}, {k_bits}, {p}, {c_base};"));
            r
        };
        let rev_w = k.reg(PtxType::U32);
        let b_off = k.reg(PtxType::U32);
        let w_lo_idx = k.reg(PtxType::U32);
        let w_hi_dec = k.reg(PtxType::U32);
        let w_hi_idx = k.reg(PtxType::U32);
        let p_zero = k.reg(PtxType::Pred);
        k.emit(format!("shr.u32 {rev_w}, {c}, 5;"));
        k.emit(format!("and.b32 {b_off}, {c}, 31;"));
        k.emit(format!("sub.u32 {w_lo_idx}, {tile_words_m1}, {rev_w};"));
        k.emit(format!("setp.eq.u32 {p_zero}, {w_lo_idx}, 0;"));
        k.emit(format!("sub.u32 {w_hi_dec}, {w_lo_idx}, 1;"));
        k.emit(format!(
            "selp.u32 {w_hi_idx}, {tile_words_m1}, {w_hi_dec}, {p_zero};"
        ));

        let p_lo = k.addr_add_u32_elem(tile_ptr, w_lo_idx, 4);
        let p_hi = k.addr_add_u32_elem(tile_ptr, w_hi_idx, 4);
        let u_lo = k.reg(PtxType::U32);
        let u_hi = k.reg(PtxType::U32);
        let w_val = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u32 {u_lo}, [{p_lo}];"));
        k.emit(format!("ld.global.nc.u32 {u_hi}, [{p_hi}];"));
        k.emit(format!("shf.r.wrap.b32 {w_val}, {u_lo}, {u_hi}, {b_off};"));
        w[(7 - p) as usize] = w_val;
    }

    let f00 = emit_decode_exl3_pair_f16x2(k, w[0], w[1], cb_id);
    let f01 = emit_decode_exl3_pair_f16x2(k, w[2], w[3], cb_id);
    let f10 = emit_decode_exl3_pair_f16x2(k, w[4], w[5], cb_id);
    let f11 = emit_decode_exl3_pair_f16x2(k, w[6], w[7], cb_id);
    [f00, f01, f10, f11]
}

/// Decodes raw EXL3 trellis tiles `[K/16, N/16, 16*k_bits]` (i16) into row-major
/// BF16 `dst[N, K]` (pre-WHT-128). Supports any `k_bits in 2..=8` with fast paths for 4 and 6.
/// Grid: `(ceil((K/16)*(N/16) / 4), 1, 1)`, Block: `128` (4 warps, 1 warp = 1 16x16 tile).
fn emit_dequant_exl3_mul1_tiles_bf16(k: &mut PtxKernel) {
    let trellis = k.param_u64("trellis");
    let dst_bf16 = k.param_u64("dst_bf16");
    let rows = k.param_u32("rows"); // N
    let cols = k.param_u32("cols"); // K
    let k_bits = k.param_u32("k_bits"); // 2..=8
    let cb_id = k.param_u32("cb_id"); // 0=3inst, 1=mcg, 2=mul1

    k.set_maxntid(128);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    let n_tiles = k.reg(PtxType::U32);
    let k_tiles = k.reg(PtxType::U32);
    let tot_tiles = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_tiles}, {rows}, 4;"));
    k.emit(format!("shr.u32 {k_tiles}, {cols}, 4;"));
    k.emit(format!("mul.lo.u32 {tot_tiles}, {k_tiles}, {n_tiles};"));

    let tile_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {tile_idx}, {cid}, 4, {wid};"));
    let l_done = k.label("exl3_dq_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {tile_idx}, {tot_tiles};"));
    k.bra_if(p_oob, &l_done);

    // Tile coordinates: trellis is [K/16, N/16, 16*k_bits] i16 = 32*k_bits bytes/tile.
    let tk = k.reg(PtxType::U32);
    let tn = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {tk}, {tile_idx}, {n_tiles};"));
    k.emit(format!("rem.u32 {tn}, {tile_idx}, {n_tiles};"));

    let tile_bytes = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {tile_bytes}, {k_bits}, 5;")); // 32 * k_bits
    let tile_off = k.reg(PtxType::U64);
    let tile_ptr = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {tile_off}, {tile_idx}, {tile_bytes};"));
    k.emit(format!("add.u64 {tile_ptr}, {trellis}, {tile_off};"));

    let f00 = k.reg(PtxType::B32);
    let f01 = k.reg(PtxType::B32);
    let f10 = k.reg(PtxType::B32);
    let f11 = k.reg(PtxType::B32);
    let p_k4 = k.reg(PtxType::Pred);
    let l_not_k4 = k.label("exl3_not_k4");
    let l_kgen = k.label("exl3_kgen");
    let l_st = k.label("exl3_st");
    k.emit(format!("setp.eq.u32 {p_k4}, {k_bits}, 4;"));
    k.bra_if_not(p_k4, &l_not_k4);
    {
        let lp = k.addr_add_u32_elem(tile_ptr, lane, 4);
        let b = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u32 {b}, [{lp}];"));
        let [a0, a1, a2, a3] = emit_dq8_exl3_4bit(k, b, lane, cb_id);
        k.emit(format!("mov.b32 {f00}, {a0};"));
        k.emit(format!("mov.b32 {f01}, {a1};"));
        k.emit(format!("mov.b32 {f10}, {a2};"));
        k.emit(format!("mov.b32 {f11}, {a3};"));
        k.bra(&l_st);
    }
    k.emit_label(&l_not_k4);
    let p_k6 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_k6}, {k_bits}, 6;"));
    k.bra_if_not(p_k6, &l_kgen);
    {
        let [a0, a1, a2, a3] = emit_dq8_exl3_6bit(k, tile_ptr, lane, cb_id);
        k.emit(format!("mov.b32 {f00}, {a0};"));
        k.emit(format!("mov.b32 {f01}, {a1};"));
        k.emit(format!("mov.b32 {f10}, {a2};"));
        k.emit(format!("mov.b32 {f11}, {a3};"));
        k.bra(&l_st);
    }
    k.emit_label(&l_kgen);
    {
        let [a0, a1, a2, a3] = emit_dq8_exl3_kbit(k, tile_ptr, lane, k_bits, cb_id);
        k.emit(format!("mov.b32 {f00}, {a0};"));
        k.emit(format!("mov.b32 {f01}, {a1};"));
        k.emit(format!("mov.b32 {f10}, {a2};"));
        k.emit(format!("mov.b32 {f11}, {a3};"));
    }
    k.emit_label(&l_st);

    let g = k.reg(PtxType::U32);
    let t4 = k.reg(PtxType::U32);
    let n0 = k.reg(PtxType::U32);
    let n1 = k.reg(PtxType::U32);
    let k0 = k.reg(PtxType::U32);
    let k1 = k.reg(PtxType::U32);
    let tn16 = k.reg(PtxType::U32);
    let tk16 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {g}, {lane}, 2;"));
    k.emit(format!("and.b32 {t4}, {lane}, 3;"));
    k.emit(format!("shl.b32 {tn16}, {tn}, 4;"));
    k.emit(format!("shl.b32 {tk16}, {tk}, 4;"));
    k.emit(format!("add.u32 {n0}, {tn16}, {g};"));
    k.emit(format!("add.u32 {n1}, {n0}, 8;"));
    k.emit(format!("mad.lo.u32 {k0}, {t4}, 2, {tk16};"));
    k.emit(format!("add.u32 {k1}, {k0}, 8;"));

    for (n_reg, k_reg, h2) in [
        (n0, k0, f00),
        (n0, k1, f01),
        (n1, k0, f10),
        (n1, k1, f11),
    ] {
        let (v0, v1) = k.f16x2_to_f32_pair(h2);
        let bf2 = k.f32_pair_to_bf16x2(v0, v1);
        let row_off = k.reg(PtxType::U64);
        let k64 = k.reg(PtxType::U64);
        let el = k.reg(PtxType::U64);
        let boff = k.reg(PtxType::U64);
        let ptr = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {row_off}, {n_reg}, {cols};"));
        k.emit(format!("cvt.u64.u32 {k64}, {k_reg};"));
        k.emit(format!("add.u64 {el}, {row_off}, {k64};"));
        k.emit(format!("shl.b64 {boff}, {el}, 1;"));
        k.emit(format!("add.u64 {ptr}, {dst_bf16}, {boff};"));
        k.emit(format!("st.global.b32 [{ptr}], {bf2};"));
    }

    k.emit_label(&l_done);
    k.ret();
}

/// In-register 128-point orthonormal FWHT across 32 lanes (4 elements per lane: `d = lane*4 + c`).
fn emit_warp_fwht128_4x(k: &mut PtxKernel, lane: PtxReg, vals: &mut [PtxReg; 4]) {
    // Stage 0 (bit 0, stride 1): (0,1) and (2,3).
    for pair in [(0usize, 1usize), (2usize, 3usize)] {
        let s = k.reg(PtxType::F32);
        let d = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {s}, {}, {};", vals[pair.0], vals[pair.1]));
        k.emit(format!("sub.f32 {d}, {}, {};", vals[pair.0], vals[pair.1]));
        vals[pair.0] = s;
        vals[pair.1] = d;
    }
    // Stage 1 (bit 1, stride 2): (0,2) and (1,3).
    for pair in [(0usize, 2usize), (1usize, 3usize)] {
        let s = k.reg(PtxType::F32);
        let d = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {s}, {}, {};", vals[pair.0], vals[pair.1]));
        k.emit(format!("sub.f32 {d}, {}, {};", vals[pair.0], vals[pair.1]));
        vals[pair.0] = s;
        vals[pair.1] = d;
    }
    // Stages 2..6 (bits 2..6, strides 4..64): warp butterflies masks 1, 2, 4, 8, 16.
    for mask in [1u32, 2, 4, 8, 16] {
        let bit = k.reg(PtxType::U32);
        let p_hi = k.reg(PtxType::Pred);
        k.emit(format!("and.b32 {bit}, {lane}, {mask};"));
        k.emit(format!("setp.ne.u32 {p_hi}, {bit}, 0;"));
        for slot in vals.iter_mut() {
            let cur = *slot;
            let peer = k.reg(PtxType::F32);
            let s = k.reg(PtxType::F32);
            let d = k.reg(PtxType::F32);
            let nxt = k.reg(PtxType::F32);
            k.emit(format!(
                "shfl.sync.bfly.b32 {peer}, {cur}, {mask}, 31, 0xffffffff;"
            ));
            k.emit(format!("add.f32 {s}, {cur}, {peer};"));
            k.emit(format!("sub.f32 {d}, {peer}, {cur};"));
            k.emit(format!("selp.f32 {nxt}, {d}, {s}, {p_hi};"));
            *slot = nxt;
        }
    }
    // Orthonormal scale 1 / sqrt(128) = 0x3db504f3.
    for slot in vals.iter_mut() {
        k.emit(format!("mul.f32 {}, {}, 0f3db504f3;", *slot, *slot));
    }
}

/// Applies `W[:, c_blk] = (W[:, c_blk] @ H_128) * suh[c_blk]` in-place on `w_bf16[rows, cols]`.
/// Grid: `(ceil((rows * (cols/128)) / 4), 1, 1)`, Block: `128` (4 warps, 1 warp = 128 cols of 1 row).
fn emit_exl3_wht128_rows_suh_bf16(k: &mut PtxKernel) {
    let w_bf16 = k.param_u64("w_bf16");
    let suh_f16 = k.param_u64("suh_f16");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    let c_blks = k.reg(PtxType::U32);
    let tot = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {c_blks}, {cols}, 7;"));
    k.emit(format!("mul.lo.u32 {tot}, {rows}, {c_blks};"));

    let idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {idx}, {cid}, 4, {wid};"));
    let l_done = k.label("suh_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {idx}, {tot};"));
    k.bra_if(p_oob, &l_done);

    let r = k.reg(PtxType::U32);
    let cb = k.reg(PtxType::U32);
    let c_off = k.reg(PtxType::U32);
    let c_base = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {r}, {idx}, {c_blks};"));
    k.emit(format!("rem.u32 {cb}, {idx}, {c_blks};"));
    k.emit(format!("shl.b32 {c_base}, {cb}, 7;"));
    k.emit(format!("mad.lo.u32 {c_off}, {lane}, 4, {c_base};"));

    let row_off = k.reg(PtxType::U64);
    let c64 = k.reg(PtxType::U64);
    let el = k.reg(PtxType::U64);
    let boff = k.reg(PtxType::U64);
    let wp = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_off}, {r}, {cols};"));
    k.emit(format!("cvt.u64.u32 {c64}, {c_off};"));
    k.emit(format!("add.u64 {el}, {row_off}, {c64};"));
    k.emit(format!("shl.b64 {boff}, {el}, 1;"));
    k.emit(format!("add.u64 {wp}, {w_bf16}, {boff};"));

    let v0 = k.reg(PtxType::B32);
    let v1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.v2.b32 {{{v0}, {v1}}}, [{wp}];"));
    let (f0, f1) = k.bf16x2_to_f32_pair(v0);
    let (f2, f3) = k.bf16x2_to_f32_pair(v1);
    let mut vals = [f0, f1, f2, f3];
    emit_warp_fwht128_4x(k, lane, &mut vals);

    let sp = k.addr_add_u32_elem(suh_f16, c_off, 2);
    let sv0 = k.reg(PtxType::B32);
    let sv1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{sv0}, {sv1}}}, [{sp}];"));
    let (s0, s1) = k.f16x2_to_f32_pair(sv0);
    let (s2, s3) = k.f16x2_to_f32_pair(sv1);
    for (v, s) in vals.iter_mut().zip([s0, s1, s2, s3]) {
        k.emit(format!("mul.f32 {}, {}, {s};", *v, *v));
    }

    let o0 = k.f32_pair_to_bf16x2(vals[0], vals[1]);
    let o1 = k.f32_pair_to_bf16x2(vals[2], vals[3]);
    k.emit(format!("st.global.v2.b32 [{wp}], {{{o0}, {o1}}};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Applies `W[r_blk, c] = svh[r_blk] * (H_128 @ W[r_blk, c])` in-place on `w_bf16[rows, cols]`.
/// Grid: `(ceil(((rows/128) * cols) / 4), 1, 1)`, Block: `128` (4 warps, 1 warp = 128 rows at col c).
fn emit_exl3_wht128_cols_svh_bf16(k: &mut PtxKernel) {
    let w_bf16 = k.param_u64("w_bf16");
    let svh_f16 = k.param_u64("svh_f16");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    let r_blks = k.reg(PtxType::U32);
    let tot = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {r_blks}, {rows}, 7;"));
    k.emit(format!("mul.lo.u32 {tot}, {r_blks}, {cols};"));

    let idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {idx}, {cid}, 4, {wid};"));
    let l_done = k.label("svh_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {idx}, {tot};"));
    k.bra_if(p_oob, &l_done);

    let rb = k.reg(PtxType::U32);
    let col = k.reg(PtxType::U32);
    let r_base = k.reg(PtxType::U32);
    let r0 = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {rb}, {idx}, {cols};"));
    k.emit(format!("rem.u32 {col}, {idx}, {cols};"));
    k.emit(format!("shl.b32 {r_base}, {rb}, 7;"));
    k.emit(format!("mad.lo.u32 {r0}, {lane}, 4, {r_base};"));

    let mut vals = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    let mut ptrs = [PtxReg { id: 0, ty: PtxType::U64 }; 4];
    let col64 = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {col64}, {col};"));
    for c in 0..4u32 {
        let ri = k.reg(PtxType::U32);
        let roff = k.reg(PtxType::U64);
        let el = k.reg(PtxType::U64);
        let boff = k.reg(PtxType::U64);
        let wp = k.reg(PtxType::U64);
        k.emit(format!("add.u32 {ri}, {r0}, {c};"));
        k.emit(format!("mul.wide.u32 {roff}, {ri}, {cols};"));
        k.emit(format!("add.u64 {el}, {roff}, {col64};"));
        k.emit(format!("shl.b64 {boff}, {el}, 1;"));
        k.emit(format!("add.u64 {wp}, {w_bf16}, {boff};"));
        let b16 = k.reg(PtxType::U16);
        let u = k.reg(PtxType::U32);
        let f = k.reg(PtxType::F32);
        k.emit(format!("ld.global.u16 {b16}, [{wp}];"));
        k.emit(format!("cvt.u32.u16 {u}, {b16};"));
        k.emit(format!("shl.b32 {u}, {u}, 16;"));
        k.emit(format!("mov.b32 {f}, {u};"));
        vals[c as usize] = f;
        ptrs[c as usize] = wp;
    }

    emit_warp_fwht128_4x(k, lane, &mut vals);

    let sp = k.addr_add_u32_elem(svh_f16, r0, 2);
    let sv0 = k.reg(PtxType::B32);
    let sv1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{sv0}, {sv1}}}, [{sp}];"));
    let (s0, s1) = k.f16x2_to_f32_pair(sv0);
    let (s2, s3) = k.f16x2_to_f32_pair(sv1);
    for (c, s) in [s0, s1, s2, s3].into_iter().enumerate() {
        k.emit(format!("mul.f32 {}, {}, {s};", vals[c], vals[c]));
        let bf = k.f32_to_bf16(vals[c]);
        k.emit(format!("st.global.b16 [{}], {bf};", ptrs[c]));
    }

    k.emit_label(&l_done);
    k.ret();
}

/// Native zero-dequant-to-VRAM 4-bit EXL3 `mul1` T=1 decode GEMV with fused `suh` + `WHT-128`
/// input transform, streaming `L1::no_allocate/L2::256B` trellis loads, and fused `WHT-128` + `svh`
/// output transform.
/// Grid: `(ceil(rows / 128), 1, 1)`, Block: `128` (4 warps cooperatively compute 128 output rows).
/// Dynamic SMEM: `cols * 4 + 512` bytes (`x_rot[cols]` f32 + `y_tmp[128]` f32).
fn emit_gemv_exl3_4bit_t1_bf16(k: &mut PtxKernel) {
    let x_bf16 = k.param_u64("x_bf16");
    let trellis = k.param_u64("trellis");
    let suh_f16 = k.param_u64("suh_f16");
    let svh_f16 = k.param_u64("svh_f16");
    let y_bf16 = k.param_u64("y_bf16");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");

    k.set_maxntid(128);
    let smem = k.dyn_smem_u32();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    let r_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_base}, {cid}, 7;"));
    let l_done = k.label("gexl3_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {r_base}, {rows};"));
    k.bra_if(p_oob, &l_done);

    let y_smem = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {y_smem}, {cols}, 4, {smem};"));

    // 1) Cooperatively compute x_rot = H_128(x * suh) into dynamic SMEM[0..cols*4].
    let c_blks = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {c_blks}, {cols}, 7;"));
    let cb = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {cb}, {wid};"));
    let l_xlp = k.label("gexl3_xlp");
    let l_xend = k.label("gexl3_xend");
    let p_x = k.reg(PtxType::Pred);
    k.emit_label(&l_xlp);
    k.emit(format!("setp.ge.u32 {p_x}, {cb}, {c_blks};"));
    k.bra_if(p_x, &l_xend);
    {
        let c_base = k.reg(PtxType::U32);
        let c_off = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {c_base}, {cb}, 7;"));
        k.emit(format!("mad.lo.u32 {c_off}, {lane}, 4, {c_base};"));
        let xp = k.addr_add_u32_elem(x_bf16, c_off, 2);
        let sp = k.addr_add_u32_elem(suh_f16, c_off, 2);
        let xv0 = k.reg(PtxType::B32);
        let xv1 = k.reg(PtxType::B32);
        let sv0 = k.reg(PtxType::B32);
        let sv1 = k.reg(PtxType::B32);
        k.emit(format!("ld.global.nc.v2.b32 {{{xv0}, {xv1}}}, [{xp}];"));
        k.emit(format!("ld.global.nc.v2.b32 {{{sv0}, {sv1}}}, [{sp}];"));
        let (xf0, xf1) = k.bf16x2_to_f32_pair(xv0);
        let (xf2, xf3) = k.bf16x2_to_f32_pair(xv1);
        let (sf0, sf1) = k.f16x2_to_f32_pair(sv0);
        let (sf2, sf3) = k.f16x2_to_f32_pair(sv1);
        let mut vals = [xf0, xf1, xf2, xf3];
        for (v, s) in vals.iter_mut().zip([sf0, sf1, sf2, sf3]) {
            k.emit(format!("mul.f32 {}, {}, {s};", *v, *v));
        }
        emit_warp_fwht128_4x(k, lane, &mut vals);
        let sm_p = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sm_p}, {c_off}, 4, {smem};"));
        k.emit(format!(
            "st.shared.v4.f32 [{sm_p}], {{{}, {}, {}, {}}};",
            vals[0], vals[1], vals[2], vals[3]
        ));
        k.emit(format!("add.u32 {cb}, {cb}, 4;"));
        k.bra(&l_xlp);
    }
    k.emit_label(&l_xend);
    k.bar_sync();

    // 2) Each warp owns 2 N-tiles (32 rows) out of the 8 N-tiles (128 rows) in this CTA.
    let n_tiles = k.reg(PtxType::U32);
    let k_tiles = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_tiles}, {rows}, 4;"));
    k.emit(format!("shr.u32 {k_tiles}, {cols}, 4;"));

    let g = k.reg(PtxType::U32);
    let t4 = k.reg(PtxType::U32);
    let t4_x2 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {g}, {lane}, 2;"));
    k.emit(format!("and.b32 {t4}, {lane}, 3;"));
    k.emit(format!("shl.b32 {t4_x2}, {t4}, 1;"));

    for nt_loc in 0..2u32 {
        let tn_local = k.reg(PtxType::U32);
        let tn = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {tn_local}, {wid}, 2, {nt_loc};"));
        k.emit(format!("mad.lo.u32 {tn}, {cid}, 8, {tn_local};"));

        let acc0 = k.reg(PtxType::F32);
        let acc1 = k.reg(PtxType::F32);
        let x_sum = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {acc0}, 0f00000000;"));
        k.emit(format!("mov.f32 {acc1}, 0f00000000;"));
        k.emit(format!("mov.f32 {x_sum}, 0f00000000;"));

        let tk = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {tk}, 0;"));
        let l_klp = k.label("gexl3_klp");
        let l_kend = k.label("gexl3_kend");
        let p_k = k.reg(PtxType::Pred);
        k.emit_label(&l_klp);
        k.emit(format!("setp.ge.u32 {p_k}, {tk}, {k_tiles};"));
        k.bra_if(p_k, &l_kend);

        let tidx = k.reg(PtxType::U32);
        let toff = k.reg(PtxType::U64);
        let tptr = k.reg(PtxType::U64);
        k.emit(format!("mad.lo.u32 {tidx}, {tk}, {n_tiles}, {tn};"));
        k.emit(format!("mul.wide.u32 {toff}, {tidx}, 128;"));
        k.emit(format!("add.u64 {tptr}, {trellis}, {toff};"));

        let lp = k.addr_add_u32_elem(tptr, lane, 4);
        let b = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u32 {b}, [{lp}];"));
        let [f00, f01, f10, f11] = emit_dq8_mul1_4bit_raw(k, b, lane);

        let k_base = k.reg(PtxType::U32);
        let k_lo = k.reg(PtxType::U32);
        let k_hi = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {k_base}, {tk}, 4;"));
        k.emit(format!("add.u32 {k_lo}, {k_base}, {t4_x2};"));
        k.emit(format!("add.u32 {k_hi}, {k_lo}, 8;"));
        let xp_lo = k.reg(PtxType::U32);
        let xp_hi = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {xp_lo}, {k_lo}, 4, {smem};"));
        k.emit(format!("mad.lo.u32 {xp_hi}, {k_hi}, 4, {smem};"));
        let xl0 = k.reg(PtxType::F32);
        let xl1 = k.reg(PtxType::F32);
        let xh0 = k.reg(PtxType::F32);
        let xh1 = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.v2.f32 {{{xl0}, {xl1}}}, [{xp_lo}];"));
        k.emit(format!("ld.shared.v2.f32 {{{xh0}, {xh1}}}, [{xp_hi}];"));

        let s_lo = k.reg(PtxType::F32);
        let s_hi = k.reg(PtxType::F32);
        let s_tot = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {s_lo}, {xl0}, {xl1};"));
        k.emit(format!("add.f32 {s_hi}, {xh0}, {xh1};"));
        k.emit(format!("add.f32 {s_tot}, {s_lo}, {s_hi};"));
        k.emit(format!("add.f32 {x_sum}, {x_sum}, {s_tot};"));

        let (w00, w01) = k.f16x2_to_f32_pair(f00);
        let (w02, w03) = k.f16x2_to_f32_pair(f01);
        let (w10, w11) = k.f16x2_to_f32_pair(f10);
        let (w12, w13) = k.f16x2_to_f32_pair(f11);
        k.emit(format!("fma.rn.f32 {acc0}, {w00}, {xl0}, {acc0};"));
        k.emit(format!("fma.rn.f32 {acc0}, {w01}, {xl1}, {acc0};"));
        k.emit(format!("fma.rn.f32 {acc0}, {w02}, {xh0}, {acc0};"));
        k.emit(format!("fma.rn.f32 {acc0}, {w03}, {xh1}, {acc0};"));
        k.emit(format!("fma.rn.f32 {acc1}, {w10}, {xl0}, {acc1};"));
        k.emit(format!("fma.rn.f32 {acc1}, {w11}, {xl1}, {acc1};"));
        k.emit(format!("fma.rn.f32 {acc1}, {w12}, {xh0}, {acc1};"));
        k.emit(format!("fma.rn.f32 {acc1}, {w13}, {xh1}, {acc1};"));

        k.emit(format!("add.u32 {tk}, {tk}, 1;"));
        k.bra(&l_klp);
        k.emit_label(&l_kend);

        // Apply mul1 codebook affine constants once per output accumulator.
        let bias = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {bias}, {x_sum}, 0fc1262000;"));
        k.emit(format!("fma.rn.f32 {acc0}, {acc0}, 0f3bddc000, {bias};"));
        k.emit(format!("fma.rn.f32 {acc1}, {acc1}, 0f3bddc000, {bias};"));

        // Reduce across the 4 lanes t4 in [0..3].
        for mask in [1u32, 2] {
            let p0 = k.reg(PtxType::F32);
            let p1 = k.reg(PtxType::F32);
            k.emit(format!("shfl.sync.bfly.b32 {p0}, {acc0}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("shfl.sync.bfly.b32 {p1}, {acc1}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("add.f32 {acc0}, {acc0}, {p0};"));
            k.emit(format!("add.f32 {acc1}, {acc1}, {p1};"));
        }

        let p_t0 = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_t0}, {t4}, 0;"));
        let r_loc0 = k.reg(PtxType::U32);
        let r_loc1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {r_loc0}, {tn_local}, 16, {g};"));
        k.emit(format!("add.u32 {r_loc1}, {r_loc0}, 8;"));
        let yp0 = k.reg(PtxType::U32);
        let yp1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {yp0}, {r_loc0}, 4, {y_smem};"));
        k.emit(format!("mad.lo.u32 {yp1}, {r_loc1}, 4, {y_smem};"));
        k.emit(format!("@{p_t0} st.shared.f32 [{yp0}], {acc0};"));
        k.emit(format!("@{p_t0} st.shared.f32 [{yp1}], {acc1};"));
    }
    k.bar_sync();

    // 3) Warp 0 applies H_128 + svh to the 128 output rows in y_smem and stores BF16.
    let p_w0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.bra_if_not(p_w0, &l_done);

    let r_off = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_off}, {lane}, 2;"));
    let ysp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {ysp}, {r_off}, 4, {y_smem};"));
    let y0 = k.reg(PtxType::F32);
    let y1 = k.reg(PtxType::F32);
    let y2 = k.reg(PtxType::F32);
    let y3 = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.v4.f32 {{{y0}, {y1}, {y2}, {y3}}}, [{ysp}];"));
    let mut yv = [y0, y1, y2, y3];
    emit_warp_fwht128_4x(k, lane, &mut yv);

    let r_glob = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {r_glob}, {r_base}, {r_off};"));
    let sp = k.addr_add_u32_elem(svh_f16, r_glob, 2);
    let sv0 = k.reg(PtxType::B32);
    let sv1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{sv0}, {sv1}}}, [{sp}];"));
    let (s0, s1) = k.f16x2_to_f32_pair(sv0);
    let (s2, s3) = k.f16x2_to_f32_pair(sv1);
    for (v, s) in yv.iter_mut().zip([s0, s1, s2, s3]) {
        k.emit(format!("mul.f32 {}, {}, {s};", *v, *v));
    }
    let o0 = k.f32_pair_to_bf16x2(yv[0], yv[1]);
    let o1 = k.f32_pair_to_bf16x2(yv[2], yv[3]);
    let yp = k.addr_add_u32_elem(y_bf16, r_glob, 2);
    k.emit(format!("st.global.v2.b32 [{yp}], {{{o0}, {o1}}};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Native resident 4-bit EXL3 GEMV/batched-GEMV supporting all 3 codebooks (`cb_id`: 0=3inst,
/// 1=mcg, 2=mul1) and arbitrary `t_count >= 1` (`x_bf16[t_count, cols]` -> `y_bf16[t_count, rows]`).
/// Fuses `suh` + `WHT-128` input transform in 512-col tiles using constant 2560 B static SMEM,
/// reuses `x_rot` across 2 N-tiles/warp, and fuses `WHT-128` + `svh` output transform.
/// Grid: `(rows / 128, t_count, 1)`, Block: `128`, Dynamic SMEM: `0`.
/// Requires `rows % 128 == 0` and `cols % 128 == 0`.
fn emit_gemv_exl3_4bit_batch_bf16(k: &mut PtxKernel) {
    let x_bf16 = k.param_u64("x_bf16");
    let trellis = k.param_u64("trellis");
    let suh_f16 = k.param_u64("suh_f16");
    let svh_f16 = k.param_u64("svh_f16");
    let y_bf16 = k.param_u64("y_bf16");
    let t_count = k.param_u32("t_count");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");
    let cb_id = k.param_u32("cb_id");

    k.set_maxntid(128);
    // 2048 B for 512 f32 x_rot elements (4 WHT-128 blocks) + 512 B for 128 f32 y_inner rows.
    let smem = k.static_smem_u32(2560);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let t_idx = k.ctaid_y();

    let r_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_base}, {cid_x}, 7;"));
    let l_done = k.label("gexl3b_done");
    let p_oob_r = k.reg(PtxType::Pred);
    let p_oob_t = k.reg(PtxType::Pred);
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob_r}, {r_base}, {rows};"));
    k.emit(format!("setp.ge.u32 {p_oob_t}, {t_idx}, {t_count};"));
    k.emit(format!("or.pred {p_oob}, {p_oob_r}, {p_oob_t};"));
    k.bra_if(p_oob, &l_done);

    let x_tok_el = k.reg(PtxType::U64);
    let x_tok_bytes = k.reg(PtxType::U64);
    let x_t = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {x_tok_el}, {t_idx}, {cols};"));
    k.emit(format!("shl.b64 {x_tok_bytes}, {x_tok_el}, 1;"));
    k.emit(format!("add.u64 {x_t}, {x_bf16}, {x_tok_bytes};"));

    let y_tok_el = k.reg(PtxType::U64);
    let y_tok_bytes = k.reg(PtxType::U64);
    let y_t = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {y_tok_el}, {t_idx}, {rows};"));
    k.emit(format!("shl.b64 {y_tok_bytes}, {y_tok_el}, 1;"));
    k.emit(format!("add.u64 {y_t}, {y_bf16}, {y_tok_bytes};"));

    let n_tiles = k.reg(PtxType::U32);
    let k_tiles = k.reg(PtxType::U32);
    let c_blks = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_tiles}, {rows}, 4;"));
    k.emit(format!("shr.u32 {k_tiles}, {cols}, 4;"));
    k.emit(format!("shr.u32 {c_blks}, {cols}, 7;"));

    let g = k.reg(PtxType::U32);
    let t4 = k.reg(PtxType::U32);
    let t4_x2 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {g}, {lane}, 2;"));
    k.emit(format!("and.b32 {t4}, {lane}, 3;"));
    k.emit(format!("shl.b32 {t4_x2}, {t4}, 1;"));

    let tn_local0 = k.reg(PtxType::U32);
    let tn_local1 = k.reg(PtxType::U32);
    let tn0 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {tn_local0}, {wid}, 1;"));
    k.emit(format!("add.u32 {tn_local1}, {tn_local0}, 1;"));
    k.emit(format!("mad.lo.u32 {tn0}, {cid_x}, 8, {tn_local0};"));

    let acc00 = k.reg(PtxType::F32);
    let acc01 = k.reg(PtxType::F32);
    let acc10 = k.reg(PtxType::F32);
    let acc11 = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc00}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc01}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc10}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc11}, 0f00000000;"));

    let sm_w_base = k.reg(PtxType::U32);
    let sm_w_el = k.reg(PtxType::U32);
    let sm_w_ptr = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {sm_w_base}, {wid}, 7;"));
    k.emit(format!("mad.lo.u32 {sm_w_el}, {lane}, 4, {sm_w_base};"));
    k.emit(format!("mad.lo.u32 {sm_w_ptr}, {sm_w_el}, 4, {smem};"));

    // Stream K in 512-col (4 x WHT-128) tiles so SMEM stays constant regardless of cols.
    let cb_base = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {cb_base}, 0;"));
    let l_cblp = k.label("gexl3b_cblp");
    let l_cbend = k.label("gexl3b_cbend");
    let p_cb_outer = k.reg(PtxType::Pred);
    k.emit_label(&l_cblp);
    k.emit(format!("setp.ge.u32 {p_cb_outer}, {cb_base}, {c_blks};"));
    k.bra_if(p_cb_outer, &l_cbend);
    {
        let cb = k.reg(PtxType::U32);
        let p_cb = k.reg(PtxType::Pred);
        let l_skip_wht = k.label("gexl3b_skip_wht");
        k.emit(format!("add.u32 {cb}, {cb_base}, {wid};"));
        k.emit(format!("setp.lt.u32 {p_cb}, {cb}, {c_blks};"));
        k.bra_if_not(p_cb, &l_skip_wht);
        {
            let c_base = k.reg(PtxType::U32);
            let c_off = k.reg(PtxType::U32);
            k.emit(format!("shl.b32 {c_base}, {cb}, 7;"));
            k.emit(format!("mad.lo.u32 {c_off}, {lane}, 4, {c_base};"));
            let xp = k.addr_add_u32_elem(x_t, c_off, 2);
            let sp = k.addr_add_u32_elem(suh_f16, c_off, 2);
            let xv0 = k.reg(PtxType::B32);
            let xv1 = k.reg(PtxType::B32);
            let sv0 = k.reg(PtxType::B32);
            let sv1 = k.reg(PtxType::B32);
            k.emit(format!("ld.global.nc.v2.b32 {{{xv0}, {xv1}}}, [{xp}];"));
            k.emit(format!("ld.global.nc.v2.b32 {{{sv0}, {sv1}}}, [{sp}];"));
            let (xf0, xf1) = k.bf16x2_to_f32_pair(xv0);
            let (xf2, xf3) = k.bf16x2_to_f32_pair(xv1);
            let (sf0, sf1) = k.f16x2_to_f32_pair(sv0);
            let (sf2, sf3) = k.f16x2_to_f32_pair(sv1);
            let mut vals = [xf0, xf1, xf2, xf3];
            for (v, s) in vals.iter_mut().zip([sf0, sf1, sf2, sf3]) {
                k.emit(format!("mul.f32 {}, {}, {s};", *v, *v));
            }
            emit_warp_fwht128_4x(k, lane, &mut vals);
            k.emit(format!(
                "st.shared.v4.f32 [{sm_w_ptr}], {{{}, {}, {}, {}}};",
                vals[0], vals[1], vals[2], vals[3]
            ));
        }
        k.emit_label(&l_skip_wht);
        k.bar_sync();

        let tk = k.reg(PtxType::U32);
        let tk_end_raw = k.reg(PtxType::U32);
        let tk_end = k.reg(PtxType::U32);
        let sub_k = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {tk}, {cb_base}, 3;"));
        k.emit(format!("add.u32 {tk_end_raw}, {tk}, 32;"));
        k.emit(format!("min.u32 {tk_end}, {tk_end_raw}, {k_tiles};"));
        k.emit(format!("mov.u32 {sub_k}, 0;"));

        let l_klp = k.label("gexl3b_klp");
        let l_kend = k.label("gexl3b_kend");
        let p_k = k.reg(PtxType::Pred);
        k.emit_label(&l_klp);
        k.emit(format!("setp.ge.u32 {p_k}, {tk}, {tk_end};"));
        k.bra_if(p_k, &l_kend);

        let k_lo = k.reg(PtxType::U32);
        let k_hi = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {k_lo}, {sub_k}, {t4_x2};"));
        k.emit(format!("add.u32 {k_hi}, {k_lo}, 8;"));
        let xp_lo = k.reg(PtxType::U32);
        let xp_hi = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {xp_lo}, {k_lo}, 4, {smem};"));
        k.emit(format!("mad.lo.u32 {xp_hi}, {k_hi}, 4, {smem};"));
        let xl0 = k.reg(PtxType::F32);
        let xl1 = k.reg(PtxType::F32);
        let xh0 = k.reg(PtxType::F32);
        let xh1 = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.v2.f32 {{{xl0}, {xl1}}}, [{xp_lo}];"));
        k.emit(format!("ld.shared.v2.f32 {{{xh0}, {xh1}}}, [{xp_hi}];"));

        let tidx0 = k.reg(PtxType::U32);
        let toff0 = k.reg(PtxType::U64);
        let tptr0 = k.reg(PtxType::U64);
        k.emit(format!("mad.lo.u32 {tidx0}, {tk}, {n_tiles}, {tn0};"));
        k.emit(format!("mul.wide.u32 {toff0}, {tidx0}, 128;"));
        k.emit(format!("add.u64 {tptr0}, {trellis}, {toff0};"));

        let lp0 = k.addr_add_u32_elem(tptr0, lane, 4);
        let lp1 = k.reg(PtxType::U64);
        k.emit(format!("add.u64 {lp1}, {lp0}, 128;"));
        let b0 = k.reg(PtxType::U32);
        let b1 = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u32 {b0}, [{lp0}];"));
        k.emit(format!("ld.global.nc.u32 {b1}, [{lp1}];"));

        let [f00, f01, f10, f11] = emit_dq8_exl3_4bit(k, b0, lane, cb_id);
        let (w00, w01) = k.f16x2_to_f32_pair(f00);
        let (w02, w03) = k.f16x2_to_f32_pair(f01);
        let (w10, w11) = k.f16x2_to_f32_pair(f10);
        let (w12, w13) = k.f16x2_to_f32_pair(f11);
        k.emit(format!("fma.rn.f32 {acc00}, {w00}, {xl0}, {acc00};"));
        k.emit(format!("fma.rn.f32 {acc00}, {w01}, {xl1}, {acc00};"));
        k.emit(format!("fma.rn.f32 {acc00}, {w02}, {xh0}, {acc00};"));
        k.emit(format!("fma.rn.f32 {acc00}, {w03}, {xh1}, {acc00};"));
        k.emit(format!("fma.rn.f32 {acc01}, {w10}, {xl0}, {acc01};"));
        k.emit(format!("fma.rn.f32 {acc01}, {w11}, {xl1}, {acc01};"));
        k.emit(format!("fma.rn.f32 {acc01}, {w12}, {xh0}, {acc01};"));
        k.emit(format!("fma.rn.f32 {acc01}, {w13}, {xh1}, {acc01};"));

        let [g00, g01, g10, g11] = emit_dq8_exl3_4bit(k, b1, lane, cb_id);
        let (u00, u01) = k.f16x2_to_f32_pair(g00);
        let (u02, u03) = k.f16x2_to_f32_pair(g01);
        let (u10, u11) = k.f16x2_to_f32_pair(g10);
        let (u12, u13) = k.f16x2_to_f32_pair(g11);
        k.emit(format!("fma.rn.f32 {acc10}, {u00}, {xl0}, {acc10};"));
        k.emit(format!("fma.rn.f32 {acc10}, {u01}, {xl1}, {acc10};"));
        k.emit(format!("fma.rn.f32 {acc10}, {u02}, {xh0}, {acc10};"));
        k.emit(format!("fma.rn.f32 {acc10}, {u03}, {xh1}, {acc10};"));
        k.emit(format!("fma.rn.f32 {acc11}, {u10}, {xl0}, {acc11};"));
        k.emit(format!("fma.rn.f32 {acc11}, {u11}, {xl1}, {acc11};"));
        k.emit(format!("fma.rn.f32 {acc11}, {u12}, {xh0}, {acc11};"));
        k.emit(format!("fma.rn.f32 {acc11}, {u13}, {xh1}, {acc11};"));

        k.emit(format!("add.u32 {tk}, {tk}, 1;"));
        k.emit(format!("add.u32 {sub_k}, {sub_k}, 16;"));
        k.bra(&l_klp);
        k.emit_label(&l_kend);

        k.bar_sync();
        k.emit(format!("add.u32 {cb_base}, {cb_base}, 4;"));
        k.bra(&l_cblp);
    }
    k.emit_label(&l_cbend);

    let y_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {y_smem}, {smem}, 2048;"));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {t4}, 0;"));

    for (tn_loc, a0, a1) in [(tn_local0, acc00, acc01), (tn_local1, acc10, acc11)] {
        for mask in [1u32, 2] {
            let p0 = k.reg(PtxType::F32);
            let p1 = k.reg(PtxType::F32);
            k.emit(format!("shfl.sync.bfly.b32 {p0}, {a0}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("shfl.sync.bfly.b32 {p1}, {a1}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("add.f32 {a0}, {a0}, {p0};"));
            k.emit(format!("add.f32 {a1}, {a1}, {p1};"));
        }
        let r_loc0 = k.reg(PtxType::U32);
        let r_loc1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {r_loc0}, {tn_loc}, 16, {g};"));
        k.emit(format!("add.u32 {r_loc1}, {r_loc0}, 8;"));
        let yp0 = k.reg(PtxType::U32);
        let yp1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {yp0}, {r_loc0}, 4, {y_smem};"));
        k.emit(format!("mad.lo.u32 {yp1}, {r_loc1}, 4, {y_smem};"));
        k.emit(format!("@{p_t0} st.shared.f32 [{yp0}], {a0};"));
        k.emit(format!("@{p_t0} st.shared.f32 [{yp1}], {a1};"));
    }
    k.bar_sync();

    let p_w0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.bra_if_not(p_w0, &l_done);

    let r_off = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_off}, {lane}, 2;"));
    let ysp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {ysp}, {r_off}, 4, {y_smem};"));
    let y0 = k.reg(PtxType::F32);
    let y1 = k.reg(PtxType::F32);
    let y2 = k.reg(PtxType::F32);
    let y3 = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.v4.f32 {{{y0}, {y1}, {y2}, {y3}}}, [{ysp}];"));
    let mut yv = [y0, y1, y2, y3];
    emit_warp_fwht128_4x(k, lane, &mut yv);

    let r_glob = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {r_glob}, {r_base}, {r_off};"));
    let sp = k.addr_add_u32_elem(svh_f16, r_glob, 2);
    let sv0 = k.reg(PtxType::B32);
    let sv1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{sv0}, {sv1}}}, [{sp}];"));
    let (s0, s1) = k.f16x2_to_f32_pair(sv0);
    let (s2, s3) = k.f16x2_to_f32_pair(sv1);
    for (v, s) in yv.iter_mut().zip([s0, s1, s2, s3]) {
        k.emit(format!("mul.f32 {}, {}, {s};", *v, *v));
    }
    let o0 = k.f32_pair_to_bf16x2(yv[0], yv[1]);
    let o1 = k.f32_pair_to_bf16x2(yv[2], yv[3]);
    let yp = k.addr_add_u32_elem(y_t, r_glob, 2);
    k.emit(format!("st.global.v2.b32 [{yp}], {{{o0}, {o1}}};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Native resident arbitrary `k_bits in 2..=8` EXL3 GEMV/batched-GEMV supporting all 3 codebooks
/// (`cb_id`: 0=3inst, 1=mcg, 2=mul1) and arbitrary `t_count >= 1` (`x_bf16[t_count, cols]` ->
/// `y_bf16[t_count, rows]`). Fuses `suh` + `WHT-128` input transform in 512-col tiles using
/// constant 2560 B static SMEM, reuses `x_rot` across 2 N-tiles/warp, and fuses `WHT-128` + `svh`
/// output transform.
/// Grid: `(rows / 128, t_count, 1)`, Block: `128`, Dynamic SMEM: `0`.
/// Requires `rows % 128 == 0` and `cols % 128 == 0`.
fn emit_gemv_exl3_kbit_batch_bf16(k: &mut PtxKernel) {
    let x_bf16 = k.param_u64("x_bf16");
    let trellis = k.param_u64("trellis");
    let suh_f16 = k.param_u64("suh_f16");
    let svh_f16 = k.param_u64("svh_f16");
    let y_bf16 = k.param_u64("y_bf16");
    let t_count = k.param_u32("t_count");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");
    let k_bits = k.param_u32("k_bits");
    let cb_id = k.param_u32("cb_id");

    k.set_maxntid(128);
    let smem = k.static_smem_u32(2560);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let t_idx = k.ctaid_y();

    let r_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_base}, {cid_x}, 7;"));
    let l_done = k.label("gexl3kb_done");
    let p_oob_r = k.reg(PtxType::Pred);
    let p_oob_t = k.reg(PtxType::Pred);
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob_r}, {r_base}, {rows};"));
    k.emit(format!("setp.ge.u32 {p_oob_t}, {t_idx}, {t_count};"));
    k.emit(format!("or.pred {p_oob}, {p_oob_r}, {p_oob_t};"));
    k.bra_if(p_oob, &l_done);

    let x_tok_el = k.reg(PtxType::U64);
    let x_tok_bytes = k.reg(PtxType::U64);
    let x_t = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {x_tok_el}, {t_idx}, {cols};"));
    k.emit(format!("shl.b64 {x_tok_bytes}, {x_tok_el}, 1;"));
    k.emit(format!("add.u64 {x_t}, {x_bf16}, {x_tok_bytes};"));

    let y_tok_el = k.reg(PtxType::U64);
    let y_tok_bytes = k.reg(PtxType::U64);
    let y_t = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {y_tok_el}, {t_idx}, {rows};"));
    k.emit(format!("shl.b64 {y_tok_bytes}, {y_tok_el}, 1;"));
    k.emit(format!("add.u64 {y_t}, {y_bf16}, {y_tok_bytes};"));

    let n_tiles = k.reg(PtxType::U32);
    let k_tiles = k.reg(PtxType::U32);
    let c_blks = k.reg(PtxType::U32);
    let tile_bytes = k.reg(PtxType::U32);
    let tile_bytes64 = k.reg(PtxType::U64);
    k.emit(format!("shr.u32 {n_tiles}, {rows}, 4;"));
    k.emit(format!("shr.u32 {k_tiles}, {cols}, 4;"));
    k.emit(format!("shr.u32 {c_blks}, {cols}, 7;"));
    k.emit(format!("shl.b32 {tile_bytes}, {k_bits}, 5;"));
    k.emit(format!("cvt.u64.u32 {tile_bytes64}, {tile_bytes};"));

    let g = k.reg(PtxType::U32);
    let t4 = k.reg(PtxType::U32);
    let t4_x2 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {g}, {lane}, 2;"));
    k.emit(format!("and.b32 {t4}, {lane}, 3;"));
    k.emit(format!("shl.b32 {t4_x2}, {t4}, 1;"));

    let tn_local0 = k.reg(PtxType::U32);
    let tn_local1 = k.reg(PtxType::U32);
    let tn0 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {tn_local0}, {wid}, 1;"));
    k.emit(format!("add.u32 {tn_local1}, {tn_local0}, 1;"));
    k.emit(format!("mad.lo.u32 {tn0}, {cid_x}, 8, {tn_local0};"));

    let acc00 = k.reg(PtxType::F32);
    let acc01 = k.reg(PtxType::F32);
    let acc10 = k.reg(PtxType::F32);
    let acc11 = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc00}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc01}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc10}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc11}, 0f00000000;"));

    let sm_w_base = k.reg(PtxType::U32);
    let sm_w_el = k.reg(PtxType::U32);
    let sm_w_ptr = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {sm_w_base}, {wid}, 7;"));
    k.emit(format!("mad.lo.u32 {sm_w_el}, {lane}, 4, {sm_w_base};"));
    k.emit(format!("mad.lo.u32 {sm_w_ptr}, {sm_w_el}, 4, {smem};"));

    let cb_base = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {cb_base}, 0;"));
    let l_cblp = k.label("gexl3kb_cblp");
    let l_cbend = k.label("gexl3kb_cbend");
    let p_cb_outer = k.reg(PtxType::Pred);
    k.emit_label(&l_cblp);
    k.emit(format!("setp.ge.u32 {p_cb_outer}, {cb_base}, {c_blks};"));
    k.bra_if(p_cb_outer, &l_cbend);
    {
        let cb = k.reg(PtxType::U32);
        let p_cb = k.reg(PtxType::Pred);
        let l_skip_wht = k.label("gexl3kb_skip_wht");
        k.emit(format!("add.u32 {cb}, {cb_base}, {wid};"));
        k.emit(format!("setp.lt.u32 {p_cb}, {cb}, {c_blks};"));
        k.bra_if_not(p_cb, &l_skip_wht);
        {
            let c_base = k.reg(PtxType::U32);
            let c_off = k.reg(PtxType::U32);
            k.emit(format!("shl.b32 {c_base}, {cb}, 7;"));
            k.emit(format!("mad.lo.u32 {c_off}, {lane}, 4, {c_base};"));
            let xp = k.addr_add_u32_elem(x_t, c_off, 2);
            let sp = k.addr_add_u32_elem(suh_f16, c_off, 2);
            let xv0 = k.reg(PtxType::B32);
            let xv1 = k.reg(PtxType::B32);
            let sv0 = k.reg(PtxType::B32);
            let sv1 = k.reg(PtxType::B32);
            k.emit(format!("ld.global.nc.v2.b32 {{{xv0}, {xv1}}}, [{xp}];"));
            k.emit(format!("ld.global.nc.v2.b32 {{{sv0}, {sv1}}}, [{sp}];"));
            let (xf0, xf1) = k.bf16x2_to_f32_pair(xv0);
            let (xf2, xf3) = k.bf16x2_to_f32_pair(xv1);
            let (sf0, sf1) = k.f16x2_to_f32_pair(sv0);
            let (sf2, sf3) = k.f16x2_to_f32_pair(sv1);
            let mut vals = [xf0, xf1, xf2, xf3];
            for (v, s) in vals.iter_mut().zip([sf0, sf1, sf2, sf3]) {
                k.emit(format!("mul.f32 {}, {}, {s};", *v, *v));
            }
            emit_warp_fwht128_4x(k, lane, &mut vals);
            k.emit(format!(
                "st.shared.v4.f32 [{sm_w_ptr}], {{{}, {}, {}, {}}};",
                vals[0], vals[1], vals[2], vals[3]
            ));
        }
        k.emit_label(&l_skip_wht);
        k.bar_sync();

        let tk = k.reg(PtxType::U32);
        let tk_end_raw = k.reg(PtxType::U32);
        let tk_end = k.reg(PtxType::U32);
        let sub_k = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {tk}, {cb_base}, 3;"));
        k.emit(format!("add.u32 {tk_end_raw}, {tk}, 32;"));
        k.emit(format!("min.u32 {tk_end}, {tk_end_raw}, {k_tiles};"));
        k.emit(format!("mov.u32 {sub_k}, 0;"));

        let l_klp = k.label("gexl3kb_klp");
        let l_kend = k.label("gexl3kb_kend");
        let p_k = k.reg(PtxType::Pred);
        k.emit_label(&l_klp);
        k.emit(format!("setp.ge.u32 {p_k}, {tk}, {tk_end};"));
        k.bra_if(p_k, &l_kend);

        let k_lo = k.reg(PtxType::U32);
        let k_hi = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {k_lo}, {sub_k}, {t4_x2};"));
        k.emit(format!("add.u32 {k_hi}, {k_lo}, 8;"));
        let xp_lo = k.reg(PtxType::U32);
        let xp_hi = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {xp_lo}, {k_lo}, 4, {smem};"));
        k.emit(format!("mad.lo.u32 {xp_hi}, {k_hi}, 4, {smem};"));
        let xl0 = k.reg(PtxType::F32);
        let xl1 = k.reg(PtxType::F32);
        let xh0 = k.reg(PtxType::F32);
        let xh1 = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.v2.f32 {{{xl0}, {xl1}}}, [{xp_lo}];"));
        k.emit(format!("ld.shared.v2.f32 {{{xh0}, {xh1}}}, [{xp_hi}];"));

        let tidx0 = k.reg(PtxType::U32);
        let toff0 = k.reg(PtxType::U64);
        let tptr0 = k.reg(PtxType::U64);
        let tptr1 = k.reg(PtxType::U64);
        k.emit(format!("mad.lo.u32 {tidx0}, {tk}, {n_tiles}, {tn0};"));
        k.emit(format!("mul.wide.u32 {toff0}, {tidx0}, {tile_bytes};"));
        k.emit(format!("add.u64 {tptr0}, {trellis}, {toff0};"));
        k.emit(format!("add.u64 {tptr1}, {tptr0}, {tile_bytes64};"));

        let [f00, f01, f10, f11] = emit_dq8_exl3_kbit(k, tptr0, lane, k_bits, cb_id);
        let (w00, w01) = k.f16x2_to_f32_pair(f00);
        let (w02, w03) = k.f16x2_to_f32_pair(f01);
        let (w10, w11) = k.f16x2_to_f32_pair(f10);
        let (w12, w13) = k.f16x2_to_f32_pair(f11);
        k.emit(format!("fma.rn.f32 {acc00}, {w00}, {xl0}, {acc00};"));
        k.emit(format!("fma.rn.f32 {acc00}, {w01}, {xl1}, {acc00};"));
        k.emit(format!("fma.rn.f32 {acc00}, {w02}, {xh0}, {acc00};"));
        k.emit(format!("fma.rn.f32 {acc00}, {w03}, {xh1}, {acc00};"));
        k.emit(format!("fma.rn.f32 {acc01}, {w10}, {xl0}, {acc01};"));
        k.emit(format!("fma.rn.f32 {acc01}, {w11}, {xl1}, {acc01};"));
        k.emit(format!("fma.rn.f32 {acc01}, {w12}, {xh0}, {acc01};"));
        k.emit(format!("fma.rn.f32 {acc01}, {w13}, {xh1}, {acc01};"));

        let [g00, g01, g10, g11] = emit_dq8_exl3_kbit(k, tptr1, lane, k_bits, cb_id);
        let (u00, u01) = k.f16x2_to_f32_pair(g00);
        let (u02, u03) = k.f16x2_to_f32_pair(g01);
        let (u10, u11) = k.f16x2_to_f32_pair(g10);
        let (u12, u13) = k.f16x2_to_f32_pair(g11);
        k.emit(format!("fma.rn.f32 {acc10}, {u00}, {xl0}, {acc10};"));
        k.emit(format!("fma.rn.f32 {acc10}, {u01}, {xl1}, {acc10};"));
        k.emit(format!("fma.rn.f32 {acc10}, {u02}, {xh0}, {acc10};"));
        k.emit(format!("fma.rn.f32 {acc10}, {u03}, {xh1}, {acc10};"));
        k.emit(format!("fma.rn.f32 {acc11}, {u10}, {xl0}, {acc11};"));
        k.emit(format!("fma.rn.f32 {acc11}, {u11}, {xl1}, {acc11};"));
        k.emit(format!("fma.rn.f32 {acc11}, {u12}, {xh0}, {acc11};"));
        k.emit(format!("fma.rn.f32 {acc11}, {u13}, {xh1}, {acc11};"));

        k.emit(format!("add.u32 {tk}, {tk}, 1;"));
        k.emit(format!("add.u32 {sub_k}, {sub_k}, 16;"));
        k.bra(&l_klp);
        k.emit_label(&l_kend);

        k.bar_sync();
        k.emit(format!("add.u32 {cb_base}, {cb_base}, 4;"));
        k.bra(&l_cblp);
    }
    k.emit_label(&l_cbend);

    let y_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {y_smem}, {smem}, 2048;"));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {t4}, 0;"));

    for (tn_loc, a0, a1) in [(tn_local0, acc00, acc01), (tn_local1, acc10, acc11)] {
        for mask in [1u32, 2] {
            let p0 = k.reg(PtxType::F32);
            let p1 = k.reg(PtxType::F32);
            k.emit(format!("shfl.sync.bfly.b32 {p0}, {a0}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("shfl.sync.bfly.b32 {p1}, {a1}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("add.f32 {a0}, {a0}, {p0};"));
            k.emit(format!("add.f32 {a1}, {a1}, {p1};"));
        }
        let r_loc0 = k.reg(PtxType::U32);
        let r_loc1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {r_loc0}, {tn_loc}, 16, {g};"));
        k.emit(format!("add.u32 {r_loc1}, {r_loc0}, 8;"));
        let yp0 = k.reg(PtxType::U32);
        let yp1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {yp0}, {r_loc0}, 4, {y_smem};"));
        k.emit(format!("mad.lo.u32 {yp1}, {r_loc1}, 4, {y_smem};"));
        k.emit(format!("@{p_t0} st.shared.f32 [{yp0}], {a0};"));
        k.emit(format!("@{p_t0} st.shared.f32 [{yp1}], {a1};"));
    }
    k.bar_sync();

    let p_w0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.bra_if_not(p_w0, &l_done);

    let r_off = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_off}, {lane}, 2;"));
    let ysp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {ysp}, {r_off}, 4, {y_smem};"));
    let y0 = k.reg(PtxType::F32);
    let y1 = k.reg(PtxType::F32);
    let y2 = k.reg(PtxType::F32);
    let y3 = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.v4.f32 {{{y0}, {y1}, {y2}, {y3}}}, [{ysp}];"));
    let mut yv = [y0, y1, y2, y3];
    emit_warp_fwht128_4x(k, lane, &mut yv);

    let r_glob = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {r_glob}, {r_base}, {r_off};"));
    let sp = k.addr_add_u32_elem(svh_f16, r_glob, 2);
    let sv0 = k.reg(PtxType::B32);
    let sv1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{sv0}, {sv1}}}, [{sp}];"));
    let (s0, s1) = k.f16x2_to_f32_pair(sv0);
    let (s2, s3) = k.f16x2_to_f32_pair(sv1);
    for (v, s) in yv.iter_mut().zip([s0, s1, s2, s3]) {
        k.emit(format!("mul.f32 {}, {}, {s};", *v, *v));
    }
    let o0 = k.f32_pair_to_bf16x2(yv[0], yv[1]);
    let o1 = k.f32_pair_to_bf16x2(yv[2], yv[3]);
    let yp = k.addr_add_u32_elem(y_t, r_glob, 2);
    k.emit(format!("st.global.v2.b32 [{yp}], {{{o0}, {o1}}};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Split-K partial GEMV for native 4-bit EXL3 supporting all 3 codebooks (`cb_id`: 0=3inst,
/// 1=mcg, 2=mul1) and arbitrary `t_count >= 1`. Partitions `k_blocks = cols / 128` across
/// `k_splits`, fuses `suh` + `WHT-128` input transform in 512-col tiles using 2560 B static SMEM,
/// and writes pre-output-WHT F32 partials to `part_f32[((t * k_splits + ks) * rows) + row]`.
/// Grid: `(rows / 128, k_splits, t_count)`, Block: `(128, 1, 1)`, Static SMEM: `2560 B`, Dynamic SMEM: `0`.
/// Requires `rows % 128 == 0` and `cols % 128 == 0`.
fn emit_exl3_4bit_splitk_part_f32(k: &mut PtxKernel) {
    let x_bf16 = k.param_u64("x_bf16");
    let trellis = k.param_u64("trellis");
    let suh_f16 = k.param_u64("suh_f16");
    let part_f32 = k.param_u64("part_f32");
    let t_count = k.param_u32("t_count");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");
    let cb_id = k.param_u32("cb_id");
    let k_splits = k.param_u32("k_splits");

    k.set_maxntid(128);
    let smem = k.static_smem_u32(2560);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let ks = k.ctaid_y();
    let t_idx = k.ctaid_z();

    let r_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_base}, {cid_x}, 7;"));
    let l_done = k.label("exl3sk_done");
    let p_oob_r = k.reg(PtxType::Pred);
    let p_oob_k = k.reg(PtxType::Pred);
    let p_oob_t = k.reg(PtxType::Pred);
    let p_oob_rk = k.reg(PtxType::Pred);
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob_r}, {r_base}, {rows};"));
    k.emit(format!("setp.ge.u32 {p_oob_k}, {ks}, {k_splits};"));
    k.emit(format!("setp.ge.u32 {p_oob_t}, {t_idx}, {t_count};"));
    k.emit(format!("or.pred {p_oob_rk}, {p_oob_r}, {p_oob_k};"));
    k.emit(format!("or.pred {p_oob}, {p_oob_rk}, {p_oob_t};"));
    k.bra_if(p_oob, &l_done);

    let x_tok_el = k.reg(PtxType::U64);
    let x_tok_bytes = k.reg(PtxType::U64);
    let x_t = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {x_tok_el}, {t_idx}, {cols};"));
    k.emit(format!("shl.b64 {x_tok_bytes}, {x_tok_el}, 1;"));
    k.emit(format!("add.u64 {x_t}, {x_bf16}, {x_tok_bytes};"));

    let n_tiles = k.reg(PtxType::U32);
    let k_blocks = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_tiles}, {rows}, 4;"));
    k.emit(format!("shr.u32 {k_blocks}, {cols}, 7;"));

    let blk_num = k.reg(PtxType::U32);
    let blk_per_split = k.reg(PtxType::U32);
    let blk_start = k.reg(PtxType::U32);
    let blk_end_raw = k.reg(PtxType::U32);
    let blk_end = k.reg(PtxType::U32);
    let tk_end_split = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {blk_num}, {k_blocks}, {k_splits};"));
    k.emit(format!("sub.u32 {blk_num}, {blk_num}, 1;"));
    k.emit(format!("div.u32 {blk_per_split}, {blk_num}, {k_splits};"));
    k.emit(format!("mul.lo.u32 {blk_start}, {ks}, {blk_per_split};"));
    k.emit(format!("add.u32 {blk_end_raw}, {blk_start}, {blk_per_split};"));
    k.emit(format!("min.u32 {blk_end}, {blk_end_raw}, {k_blocks};"));
    k.emit(format!("shl.b32 {tk_end_split}, {blk_end}, 3;"));

    let g = k.reg(PtxType::U32);
    let t4 = k.reg(PtxType::U32);
    let t4_x2 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {g}, {lane}, 2;"));
    k.emit(format!("and.b32 {t4}, {lane}, 3;"));
    k.emit(format!("shl.b32 {t4_x2}, {t4}, 1;"));

    let tn_local0 = k.reg(PtxType::U32);
    let tn_local1 = k.reg(PtxType::U32);
    let tn0 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {tn_local0}, {wid}, 1;"));
    k.emit(format!("add.u32 {tn_local1}, {tn_local0}, 1;"));
    k.emit(format!("mad.lo.u32 {tn0}, {cid_x}, 8, {tn_local0};"));

    let acc00 = k.reg(PtxType::F32);
    let acc01 = k.reg(PtxType::F32);
    let acc10 = k.reg(PtxType::F32);
    let acc11 = k.reg(PtxType::F32);
    let x_sum = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc00}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc01}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc10}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc11}, 0f00000000;"));
    k.emit(format!("mov.f32 {x_sum}, 0f00000000;"));

    let sm_w_base = k.reg(PtxType::U32);
    let sm_w_el = k.reg(PtxType::U32);
    let sm_w_ptr = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {sm_w_base}, {wid}, 7;"));
    k.emit(format!("mad.lo.u32 {sm_w_el}, {lane}, 4, {sm_w_base};"));
    k.emit(format!("mad.lo.u32 {sm_w_ptr}, {sm_w_el}, 4, {smem};"));

    let p_mul1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_mul1}, {cb_id}, 2;"));

    let cb_base = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {cb_base}, {blk_start};"));
    let l_cblp = k.label("exl3sk_cblp");
    let l_cbend = k.label("exl3sk_cbend");
    let p_cb_outer = k.reg(PtxType::Pred);
    k.emit_label(&l_cblp);
    k.emit(format!("setp.ge.u32 {p_cb_outer}, {cb_base}, {blk_end};"));
    k.bra_if(p_cb_outer, &l_cbend);
    {
        let cb = k.reg(PtxType::U32);
        let p_cb = k.reg(PtxType::Pred);
        let l_skip_wht = k.label("exl3sk_skip_wht");
        k.emit(format!("add.u32 {cb}, {cb_base}, {wid};"));
        k.emit(format!("setp.lt.u32 {p_cb}, {cb}, {blk_end};"));
        k.bra_if_not(p_cb, &l_skip_wht);
        {
            let c_base = k.reg(PtxType::U32);
            let c_off = k.reg(PtxType::U32);
            k.emit(format!("shl.b32 {c_base}, {cb}, 7;"));
            k.emit(format!("mad.lo.u32 {c_off}, {lane}, 4, {c_base};"));
            let xp = k.addr_add_u32_elem(x_t, c_off, 2);
            let sp = k.addr_add_u32_elem(suh_f16, c_off, 2);
            let xv0 = k.reg(PtxType::B32);
            let xv1 = k.reg(PtxType::B32);
            let sv0 = k.reg(PtxType::B32);
            let sv1 = k.reg(PtxType::B32);
            k.emit(format!("ld.global.nc.v2.b32 {{{xv0}, {xv1}}}, [{xp}];"));
            k.emit(format!("ld.global.nc.v2.b32 {{{sv0}, {sv1}}}, [{sp}];"));
            let (xf0, xf1) = k.bf16x2_to_f32_pair(xv0);
            let (xf2, xf3) = k.bf16x2_to_f32_pair(xv1);
            let (sf0, sf1) = k.f16x2_to_f32_pair(sv0);
            let (sf2, sf3) = k.f16x2_to_f32_pair(sv1);
            let mut vals = [xf0, xf1, xf2, xf3];
            for (v, s) in vals.iter_mut().zip([sf0, sf1, sf2, sf3]) {
                k.emit(format!("mul.f32 {}, {}, {s};", *v, *v));
            }
            emit_warp_fwht128_4x(k, lane, &mut vals);
            k.emit(format!(
                "st.shared.v4.f32 [{sm_w_ptr}], {{{}, {}, {}, {}}};",
                vals[0], vals[1], vals[2], vals[3]
            ));
        }
        k.emit_label(&l_skip_wht);
        k.bar_sync();

        let tk = k.reg(PtxType::U32);
        let tk_end_raw = k.reg(PtxType::U32);
        let tk_end = k.reg(PtxType::U32);
        let sub_k = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {tk}, {cb_base}, 3;"));
        k.emit(format!("add.u32 {tk_end_raw}, {tk}, 32;"));
        k.emit(format!("min.u32 {tk_end}, {tk_end_raw}, {tk_end_split};"));
        k.emit(format!("mov.u32 {sub_k}, 0;"));

        let emit_k_loop = |k: &mut PtxKernel, tag: &str, raw_mul1: bool| {
            let l_klp = k.label(&format!("exl3sk_klp_{tag}"));
            let l_kend = k.label(&format!("exl3sk_kend_{tag}"));
            let p_k = k.reg(PtxType::Pred);
            k.emit_label(&l_klp);
            k.emit(format!("setp.ge.u32 {p_k}, {tk}, {tk_end};"));
            k.bra_if(p_k, &l_kend);

            let k_lo = k.reg(PtxType::U32);
            let k_hi = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {k_lo}, {sub_k}, {t4_x2};"));
            k.emit(format!("add.u32 {k_hi}, {k_lo}, 8;"));
            let xp_lo = k.reg(PtxType::U32);
            let xp_hi = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {xp_lo}, {k_lo}, 4, {smem};"));
            k.emit(format!("mad.lo.u32 {xp_hi}, {k_hi}, 4, {smem};"));
            let xl0 = k.reg(PtxType::F32);
            let xl1 = k.reg(PtxType::F32);
            let xh0 = k.reg(PtxType::F32);
            let xh1 = k.reg(PtxType::F32);
            k.emit(format!("ld.shared.v2.f32 {{{xl0}, {xl1}}}, [{xp_lo}];"));
            k.emit(format!("ld.shared.v2.f32 {{{xh0}, {xh1}}}, [{xp_hi}];"));
            if raw_mul1 {
                let s_lo = k.reg(PtxType::F32);
                let s_hi = k.reg(PtxType::F32);
                let s_tot = k.reg(PtxType::F32);
                k.emit(format!("add.f32 {s_lo}, {xl0}, {xl1};"));
                k.emit(format!("add.f32 {s_hi}, {xh0}, {xh1};"));
                k.emit(format!("add.f32 {s_tot}, {s_lo}, {s_hi};"));
                k.emit(format!("add.f32 {x_sum}, {x_sum}, {s_tot};"));
            }

            let tidx0 = k.reg(PtxType::U32);
            let toff0 = k.reg(PtxType::U64);
            let tptr0 = k.reg(PtxType::U64);
            k.emit(format!("mad.lo.u32 {tidx0}, {tk}, {n_tiles}, {tn0};"));
            k.emit(format!("mul.wide.u32 {toff0}, {tidx0}, 128;"));
            k.emit(format!("add.u64 {tptr0}, {trellis}, {toff0};"));

            let lp0 = k.addr_add_u32_elem(tptr0, lane, 4);
            let lp1 = k.reg(PtxType::U64);
            k.emit(format!("add.u64 {lp1}, {lp0}, 128;"));
            let b0 = k.reg(PtxType::U32);
            let b1 = k.reg(PtxType::U32);
            k.emit(format!("ld.global.nc.u32 {b0}, [{lp0}];"));
            k.emit(format!("ld.global.nc.u32 {b1}, [{lp1}];"));

            for (b_reg, acc_lo, acc_hi) in [(b0, acc00, acc01), (b1, acc10, acc11)] {
                let [f0, f1, f2, f3] = if raw_mul1 {
                    emit_dq8_mul1_4bit_raw(k, b_reg, lane)
                } else {
                    emit_dq8_exl3_4bit(k, b_reg, lane, cb_id)
                };
                let (w0, w1) = k.f16x2_to_f32_pair(f0);
                let (w2, w3) = k.f16x2_to_f32_pair(f1);
                let (w4, w5) = k.f16x2_to_f32_pair(f2);
                let (w6, w7) = k.f16x2_to_f32_pair(f3);
                k.emit(format!("fma.rn.f32 {acc_lo}, {w0}, {xl0}, {acc_lo};"));
                k.emit(format!("fma.rn.f32 {acc_lo}, {w1}, {xl1}, {acc_lo};"));
                k.emit(format!("fma.rn.f32 {acc_lo}, {w2}, {xh0}, {acc_lo};"));
                k.emit(format!("fma.rn.f32 {acc_lo}, {w3}, {xh1}, {acc_lo};"));
                k.emit(format!("fma.rn.f32 {acc_hi}, {w4}, {xl0}, {acc_hi};"));
                k.emit(format!("fma.rn.f32 {acc_hi}, {w5}, {xl1}, {acc_hi};"));
                k.emit(format!("fma.rn.f32 {acc_hi}, {w6}, {xh0}, {acc_hi};"));
                k.emit(format!("fma.rn.f32 {acc_hi}, {w7}, {xh1}, {acc_hi};"));
            }

            k.emit(format!("add.u32 {tk}, {tk}, 1;"));
            k.emit(format!("add.u32 {sub_k}, {sub_k}, 16;"));
            k.bra(&l_klp);
            k.emit_label(&l_kend);
        };
        let l_non_m1 = k.label("exl3sk_non_m1");
        let l_kdone = k.label("exl3sk_kdone");
        k.bra_if_not(p_mul1, &l_non_m1);
        emit_k_loop(k, "m1", true);
        k.bra(&l_kdone);
        k.emit_label(&l_non_m1);
        emit_k_loop(k, "other", false);
        k.emit_label(&l_kdone);

        k.bar_sync();
        k.emit(format!("add.u32 {cb_base}, {cb_base}, 4;"));
        k.bra(&l_cblp);
    }
    k.emit_label(&l_cbend);

    let l_skip_bias = k.label("exl3sk_skip_bias");
    k.bra_if_not(p_mul1, &l_skip_bias);
    {
        let bias = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {bias}, {x_sum}, 0fc1262000;"));
        for acc in [acc00, acc01, acc10, acc11] {
            k.emit(format!("fma.rn.f32 {acc}, {acc}, 0f3bddc000, {bias};"));
        }
    }
    k.emit_label(&l_skip_bias);

    let y_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {y_smem}, {smem}, 2048;"));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {t4}, 0;"));

    for (tn_loc, a0, a1) in [(tn_local0, acc00, acc01), (tn_local1, acc10, acc11)] {
        for mask in [1u32, 2] {
            let p0 = k.reg(PtxType::F32);
            let p1 = k.reg(PtxType::F32);
            k.emit(format!("shfl.sync.bfly.b32 {p0}, {a0}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("shfl.sync.bfly.b32 {p1}, {a1}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("add.f32 {a0}, {a0}, {p0};"));
            k.emit(format!("add.f32 {a1}, {a1}, {p1};"));
        }
        let r_loc0 = k.reg(PtxType::U32);
        let r_loc1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {r_loc0}, {tn_loc}, 16, {g};"));
        k.emit(format!("add.u32 {r_loc1}, {r_loc0}, 8;"));
        let yp0 = k.reg(PtxType::U32);
        let yp1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {yp0}, {r_loc0}, 4, {y_smem};"));
        k.emit(format!("mad.lo.u32 {yp1}, {r_loc1}, 4, {y_smem};"));
        k.emit(format!("@{p_t0} st.shared.f32 [{yp0}], {a0};"));
        k.emit(format!("@{p_t0} st.shared.f32 [{yp1}], {a1};"));
    }
    k.bar_sync();

    let part_slot = k.reg(PtxType::U32);
    let part_base_el = k.reg(PtxType::U64);
    let part_base_bytes = k.reg(PtxType::U64);
    let part_slice = k.reg(PtxType::U64);
    k.emit(format!("mad.lo.u32 {part_slot}, {t_idx}, {k_splits}, {ks};"));
    k.emit(format!("mul.wide.u32 {part_base_el}, {part_slot}, {rows};"));
    k.emit(format!("shl.b64 {part_base_bytes}, {part_base_el}, 2;"));
    k.emit(format!("add.u64 {part_slice}, {part_f32}, {part_base_bytes};"));

    let ysp = k.reg(PtxType::U32);
    let y_val = k.reg(PtxType::F32);
    let r_glob = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {ysp}, {tid}, 4, {y_smem};"));
    k.emit(format!("ld.shared.f32 {y_val}, [{ysp}];"));
    k.emit(format!("add.u32 {r_glob}, {r_base}, {tid};"));
    let gp = k.addr_add_u32_elem(part_slice, r_glob, 4);
    k.emit(format!("st.global.f32 [{gp}], {y_val};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Dedicated zero-spill 3-bit Split-K EXL3 stage 1 (1 coalesced load + 3 shuffles per 96 B tile,
/// supports all codebooks `cb_id = 0, 1, 2`). Paired with `exl3_splitk_wht128_svh_bf16`.
/// Grid: `(rows / 128, k_splits, t_count)`, Block: `128`, Static SMEM: `2560 B`.
fn emit_exl3_3bit_splitk_part_f32(k: &mut PtxKernel) {
    let x_bf16 = k.param_u64("x_bf16");
    let trellis = k.param_u64("trellis");
    let suh_f16 = k.param_u64("suh_f16");
    let part_f32 = k.param_u64("part_f32");
    let t_count = k.param_u32("t_count");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");
    let cb_id = k.param_u32("cb_id");
    let k_splits = k.param_u32("k_splits");

    k.set_maxntid(128);
    let smem = k.static_smem_u32(2560);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let ks = k.ctaid_y();
    let t_idx = k.ctaid_z();

    let r_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_base}, {cid_x}, 7;"));
    let l_done = k.label("exl33sk_done");
    let p_oob_r = k.reg(PtxType::Pred);
    let p_oob_k = k.reg(PtxType::Pred);
    let p_oob_t = k.reg(PtxType::Pred);
    let p_oob_rk = k.reg(PtxType::Pred);
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob_r}, {r_base}, {rows};"));
    k.emit(format!("setp.ge.u32 {p_oob_k}, {ks}, {k_splits};"));
    k.emit(format!("setp.ge.u32 {p_oob_t}, {t_idx}, {t_count};"));
    k.emit(format!("or.pred {p_oob_rk}, {p_oob_r}, {p_oob_k};"));
    k.emit(format!("or.pred {p_oob}, {p_oob_rk}, {p_oob_t};"));
    k.bra_if(p_oob, &l_done);

    let x_tok_el = k.reg(PtxType::U64);
    let x_tok_bytes = k.reg(PtxType::U64);
    let x_t = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {x_tok_el}, {t_idx}, {cols};"));
    k.emit(format!("shl.b64 {x_tok_bytes}, {x_tok_el}, 1;"));
    k.emit(format!("add.u64 {x_t}, {x_bf16}, {x_tok_bytes};"));

    let n_tiles = k.reg(PtxType::U32);
    let k_blocks = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_tiles}, {rows}, 4;"));
    k.emit(format!("shr.u32 {k_blocks}, {cols}, 7;"));

    let blk_num = k.reg(PtxType::U32);
    let blk_per_split = k.reg(PtxType::U32);
    let blk_start = k.reg(PtxType::U32);
    let blk_end_raw = k.reg(PtxType::U32);
    let blk_end = k.reg(PtxType::U32);
    let tk_end_split = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {blk_num}, {k_blocks}, {k_splits};"));
    k.emit(format!("sub.u32 {blk_num}, {blk_num}, 1;"));
    k.emit(format!("div.u32 {blk_per_split}, {blk_num}, {k_splits};"));
    k.emit(format!("mul.lo.u32 {blk_start}, {ks}, {blk_per_split};"));
    k.emit(format!("add.u32 {blk_end_raw}, {blk_start}, {blk_per_split};"));
    k.emit(format!("min.u32 {blk_end}, {blk_end_raw}, {k_blocks};"));
    k.emit(format!("shl.b32 {tk_end_split}, {blk_end}, 3;"));

    let g = k.reg(PtxType::U32);
    let t4 = k.reg(PtxType::U32);
    let t4_x2 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {g}, {lane}, 2;"));
    k.emit(format!("and.b32 {t4}, {lane}, 3;"));
    k.emit(format!("shl.b32 {t4_x2}, {t4}, 1;"));

    let tn_local0 = k.reg(PtxType::U32);
    let tn_local1 = k.reg(PtxType::U32);
    let tn0 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {tn_local0}, {wid}, 1;"));
    k.emit(format!("add.u32 {tn_local1}, {tn_local0}, 1;"));
    k.emit(format!("mad.lo.u32 {tn0}, {cid_x}, 8, {tn_local0};"));

    let p_ld24 = k.reg(PtxType::Pred);
    let l1_3 = k.reg(PtxType::U32);
    let lbits_3 = k.reg(PtxType::U32);
    let cbase_3 = k.reg(PtxType::U32);
    let revw_3 = k.reg(PtxType::U32);
    let boff_3 = k.reg(PtxType::U32);
    let idx0_3 = k.reg(PtxType::U32);
    let idx1_3 = k.reg(PtxType::U32);
    let idx2_3 = k.reg(PtxType::U32);
    let d1_3 = k.reg(PtxType::U32);
    let d2_3 = k.reg(PtxType::U32);
    let pz0_3 = k.reg(PtxType::Pred);
    let pz1_3 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_ld24}, {lane}, 24;"));
    k.emit(format!("add.u32 {l1_3}, {lane}, 1;"));
    k.emit(format!("mul.lo.u32 {lbits_3}, {l1_3}, 24;"));
    k.emit(format!("sub.u32 {cbase_3}, 768, {lbits_3};"));
    k.emit(format!("shr.u32 {revw_3}, {cbase_3}, 5;"));
    k.emit(format!("and.b32 {boff_3}, {cbase_3}, 31;"));
    k.emit(format!("sub.u32 {idx0_3}, 23, {revw_3};"));
    k.emit(format!("setp.eq.u32 {pz0_3}, {idx0_3}, 0;"));
    k.emit(format!("sub.u32 {d1_3}, {idx0_3}, 1;"));
    k.emit(format!("selp.u32 {idx1_3}, 23, {d1_3}, {pz0_3};"));
    k.emit(format!("setp.eq.u32 {pz1_3}, {idx1_3}, 0;"));
    k.emit(format!("sub.u32 {d2_3}, {idx1_3}, 1;"));
    k.emit(format!("selp.u32 {idx2_3}, 23, {d2_3}, {pz1_3};"));

    let acc00 = k.reg(PtxType::F32);
    let acc01 = k.reg(PtxType::F32);
    let acc10 = k.reg(PtxType::F32);
    let acc11 = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc00}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc01}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc10}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc11}, 0f00000000;"));

    let sm_w_base = k.reg(PtxType::U32);
    let sm_w_el = k.reg(PtxType::U32);
    let sm_w_ptr = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {sm_w_base}, {wid}, 7;"));
    k.emit(format!("mad.lo.u32 {sm_w_el}, {lane}, 4, {sm_w_base};"));
    k.emit(format!("mad.lo.u32 {sm_w_ptr}, {sm_w_el}, 4, {smem};"));

    let cb_base = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {cb_base}, {blk_start};"));
    let l_cblp = k.label("exl33sk_cblp");
    let l_cbend = k.label("exl33sk_cbend");
    let p_cb_outer = k.reg(PtxType::Pred);
    k.emit_label(&l_cblp);
    k.emit(format!("setp.ge.u32 {p_cb_outer}, {cb_base}, {blk_end};"));
    k.bra_if(p_cb_outer, &l_cbend);
    {
        let cb = k.reg(PtxType::U32);
        let p_cb = k.reg(PtxType::Pred);
        let l_skip_wht = k.label("exl33sk_skip_wht");
        k.emit(format!("add.u32 {cb}, {cb_base}, {wid};"));
        k.emit(format!("setp.lt.u32 {p_cb}, {cb}, {blk_end};"));
        k.bra_if_not(p_cb, &l_skip_wht);
        {
            let c_base = k.reg(PtxType::U32);
            let c_off = k.reg(PtxType::U32);
            k.emit(format!("shl.b32 {c_base}, {cb}, 7;"));
            k.emit(format!("mad.lo.u32 {c_off}, {lane}, 4, {c_base};"));
            let xp = k.addr_add_u32_elem(x_t, c_off, 2);
            let sp = k.addr_add_u32_elem(suh_f16, c_off, 2);
            let xv0 = k.reg(PtxType::B32);
            let xv1 = k.reg(PtxType::B32);
            let sv0 = k.reg(PtxType::B32);
            let sv1 = k.reg(PtxType::B32);
            k.emit(format!("ld.global.nc.v2.b32 {{{xv0}, {xv1}}}, [{xp}];"));
            k.emit(format!("ld.global.nc.v2.b32 {{{sv0}, {sv1}}}, [{sp}];"));
            let (xf0, xf1) = k.bf16x2_to_f32_pair(xv0);
            let (xf2, xf3) = k.bf16x2_to_f32_pair(xv1);
            let (sf0, sf1) = k.f16x2_to_f32_pair(sv0);
            let (sf2, sf3) = k.f16x2_to_f32_pair(sv1);
            let mut vals = [xf0, xf1, xf2, xf3];
            for (v, s) in vals.iter_mut().zip([sf0, sf1, sf2, sf3]) {
                k.emit(format!("mul.f32 {}, {}, {s};", *v, *v));
            }
            emit_warp_fwht128_4x(k, lane, &mut vals);
            k.emit(format!(
                "st.shared.v4.f32 [{sm_w_ptr}], {{{}, {}, {}, {}}};",
                vals[0], vals[1], vals[2], vals[3]
            ));
        }
        k.emit_label(&l_skip_wht);
        k.bar_sync();

        let tk = k.reg(PtxType::U32);
        let tk_end_raw = k.reg(PtxType::U32);
        let tk_end = k.reg(PtxType::U32);
        let sub_k = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {tk}, {cb_base}, 3;"));
        k.emit(format!("add.u32 {tk_end_raw}, {tk}, 32;"));
        k.emit(format!("min.u32 {tk_end}, {tk_end_raw}, {tk_end_split};"));
        k.emit(format!("mov.u32 {sub_k}, 0;"));

        let l_klp = k.label("exl33sk_klp");
        let l_kend = k.label("exl33sk_kend");
        let p_k = k.reg(PtxType::Pred);
        k.emit_label(&l_klp);
        k.emit(format!("setp.ge.u32 {p_k}, {tk}, {tk_end};"));
        k.bra_if(p_k, &l_kend);

        let k_lo = k.reg(PtxType::U32);
        let k_hi = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {k_lo}, {sub_k}, {t4_x2};"));
        k.emit(format!("add.u32 {k_hi}, {k_lo}, 8;"));
        let xp_lo = k.reg(PtxType::U32);
        let xp_hi = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {xp_lo}, {k_lo}, 4, {smem};"));
        k.emit(format!("mad.lo.u32 {xp_hi}, {k_hi}, 4, {smem};"));
        let xl0 = k.reg(PtxType::F32);
        let xl1 = k.reg(PtxType::F32);
        let xh0 = k.reg(PtxType::F32);
        let xh1 = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.v2.f32 {{{xl0}, {xl1}}}, [{xp_lo}];"));
        k.emit(format!("ld.shared.v2.f32 {{{xh0}, {xh1}}}, [{xp_hi}];"));

        let tidx0 = k.reg(PtxType::U32);
        let toff0 = k.reg(PtxType::U64);
        let tptr0 = k.reg(PtxType::U64);
        let tptr1 = k.reg(PtxType::U64);
        k.emit(format!("mad.lo.u32 {tidx0}, {tk}, {n_tiles}, {tn0};"));
        k.emit(format!("mul.wide.u32 {toff0}, {tidx0}, 96;"));
        k.emit(format!("add.u64 {tptr0}, {trellis}, {toff0};"));
        k.emit(format!("add.u64 {tptr1}, {tptr0}, 96;"));

        let emit_tile3 = |k: &mut PtxKernel, tptr: PtxReg, a0: PtxReg, a1: PtxReg| {
            let w_ld = k.reg(PtxType::U32);
            k.emit(format!("mov.u32 {w_ld}, 0;"));
            let tp_l = k.addr_add_u32_elem(tptr, lane, 4);
            k.emit(format!("@{p_ld24} ld.global.nc.u32 {w_ld}, [{tp_l}];"));
            let u0 = k.reg(PtxType::U32);
            let u1 = k.reg(PtxType::U32);
            let u2 = k.reg(PtxType::U32);
            k.emit(format!("shfl.sync.idx.b32 {u0}, {w_ld}, {idx0_3}, 31, 0xffffffff;"));
            k.emit(format!("shfl.sync.idx.b32 {u1}, {w_ld}, {idx1_3}, 31, 0xffffffff;"));
            k.emit(format!("shfl.sync.idx.b32 {u2}, {w_ld}, {idx2_3}, 31, 0xffffffff;"));
            let lo = k.reg(PtxType::U32);
            let hi = k.reg(PtxType::U32);
            k.emit(format!("shf.r.wrap.b32 {lo}, {u0}, {u1}, {boff_3};"));
            k.emit(format!("shf.r.wrap.b32 {hi}, {u1}, {u2}, {boff_3};"));

            let w7 = lo;
            let w6 = k.reg(PtxType::U32);
            let w5 = k.reg(PtxType::U32);
            let w4 = k.reg(PtxType::U32);
            let w3 = k.reg(PtxType::U32);
            let w2 = k.reg(PtxType::U32);
            let w1 = k.reg(PtxType::U32);
            let w0 = k.reg(PtxType::U32);
            k.emit(format!("shr.u32 {w6}, {lo}, 3;"));
            k.emit(format!("shr.u32 {w5}, {lo}, 6;"));
            k.emit(format!("shr.u32 {w4}, {lo}, 9;"));
            k.emit(format!("shr.u32 {w3}, {lo}, 12;"));
            k.emit(format!("shr.u32 {w2}, {lo}, 15;"));
            k.emit(format!("shf.r.wrap.b32 {w1}, {lo}, {hi}, 18;"));
            k.emit(format!("shf.r.wrap.b32 {w0}, {lo}, {hi}, 21;"));

            let f00 = emit_decode_exl3_pair_f16x2(k, w0, w1, cb_id);
            let f01 = emit_decode_exl3_pair_f16x2(k, w2, w3, cb_id);
            let f10 = emit_decode_exl3_pair_f16x2(k, w4, w5, cb_id);
            let f11 = emit_decode_exl3_pair_f16x2(k, w6, w7, cb_id);
            let (v00, v01) = k.f16x2_to_f32_pair(f00);
            let (v02, v03) = k.f16x2_to_f32_pair(f01);
            let (v10, v11) = k.f16x2_to_f32_pair(f10);
            let (v12, v13) = k.f16x2_to_f32_pair(f11);
            k.emit(format!("fma.rn.f32 {a0}, {v00}, {xl0}, {a0};"));
            k.emit(format!("fma.rn.f32 {a0}, {v01}, {xl1}, {a0};"));
            k.emit(format!("fma.rn.f32 {a0}, {v02}, {xh0}, {a0};"));
            k.emit(format!("fma.rn.f32 {a0}, {v03}, {xh1}, {a0};"));
            k.emit(format!("fma.rn.f32 {a1}, {v10}, {xl0}, {a1};"));
            k.emit(format!("fma.rn.f32 {a1}, {v11}, {xl1}, {a1};"));
            k.emit(format!("fma.rn.f32 {a1}, {v12}, {xh0}, {a1};"));
            k.emit(format!("fma.rn.f32 {a1}, {v13}, {xh1}, {a1};"));
        };
        emit_tile3(k, tptr0, acc00, acc01);
        emit_tile3(k, tptr1, acc10, acc11);

        k.emit(format!("add.u32 {tk}, {tk}, 1;"));
        k.emit(format!("add.u32 {sub_k}, {sub_k}, 16;"));
        k.bra(&l_klp);
        k.emit_label(&l_kend);

        k.bar_sync();
        k.emit(format!("add.u32 {cb_base}, {cb_base}, 4;"));
        k.bra(&l_cblp);
    }
    k.emit_label(&l_cbend);

    let y_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {y_smem}, {smem}, 2048;"));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {t4}, 0;"));

    for (tn_loc, a0, a1) in [(tn_local0, acc00, acc01), (tn_local1, acc10, acc11)] {
        for mask in [1u32, 2] {
            let p0 = k.reg(PtxType::F32);
            let p1 = k.reg(PtxType::F32);
            k.emit(format!("shfl.sync.bfly.b32 {p0}, {a0}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("shfl.sync.bfly.b32 {p1}, {a1}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("add.f32 {a0}, {a0}, {p0};"));
            k.emit(format!("add.f32 {a1}, {a1}, {p1};"));
        }
        let r_loc0 = k.reg(PtxType::U32);
        let r_loc1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {r_loc0}, {tn_loc}, 16, {g};"));
        k.emit(format!("add.u32 {r_loc1}, {r_loc0}, 8;"));
        let yp0 = k.reg(PtxType::U32);
        let yp1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {yp0}, {r_loc0}, 4, {y_smem};"));
        k.emit(format!("mad.lo.u32 {yp1}, {r_loc1}, 4, {y_smem};"));
        k.emit(format!("@{p_t0} st.shared.f32 [{yp0}], {a0};"));
        k.emit(format!("@{p_t0} st.shared.f32 [{yp1}], {a1};"));
    }
    k.bar_sync();

    let part_slot = k.reg(PtxType::U32);
    let part_base_el = k.reg(PtxType::U64);
    let part_base_bytes = k.reg(PtxType::U64);
    let part_slice = k.reg(PtxType::U64);
    k.emit(format!("mad.lo.u32 {part_slot}, {t_idx}, {k_splits}, {ks};"));
    k.emit(format!("mul.wide.u32 {part_base_el}, {part_slot}, {rows};"));
    k.emit(format!("shl.b64 {part_base_bytes}, {part_base_el}, 2;"));
    k.emit(format!("add.u64 {part_slice}, {part_f32}, {part_base_bytes};"));

    let ysp = k.reg(PtxType::U32);
    let y_val = k.reg(PtxType::F32);
    let r_glob = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {ysp}, {tid}, 4, {y_smem};"));
    k.emit(format!("ld.shared.f32 {y_val}, [{ysp}];"));
    k.emit(format!("add.u32 {r_glob}, {r_base}, {tid};"));
    let gp = k.addr_add_u32_elem(part_slice, r_glob, 4);
    k.emit(format!("st.global.f32 [{gp}], {y_val};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Pre-transforms `out_f16[0..cols] = WHT-128(x_bf16 * suh_f16)` once into L2 cache for T=1 EXL3 GEMV.
/// Grid: `(ceil((cols / 128) / 4), 1, 1)`, Block: `128` (4 warps, 1 warp = 128 elements).
fn emit_exl3_wht128_vec_f16(k: &mut PtxKernel) {
    let x_bf16 = k.param_u64("x_bf16");
    let suh_f16 = k.param_u64("suh_f16");
    let out_f16 = k.param_u64("out_f16");
    let cols = k.param_u32("cols");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    let k_blocks = k.reg(PtxType::U32);
    let cb = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {k_blocks}, {cols}, 7;"));
    k.emit(format!("mad.lo.u32 {cb}, {cid}, 4, {wid};"));
    let l_done = k.label("exl3whtv_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {cb}, {k_blocks};"));
    k.bra_if(p_oob, &l_done);

    let c_base = k.reg(PtxType::U32);
    let c_off = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {c_base}, {cb}, 7;"));
    k.emit(format!("mad.lo.u32 {c_off}, {lane}, 4, {c_base};"));
    let xp = k.addr_add_u32_elem(x_bf16, c_off, 2);
    let sp = k.addr_add_u32_elem(suh_f16, c_off, 2);
    let op = k.addr_add_u32_elem(out_f16, c_off, 2);
    let xv0 = k.reg(PtxType::B32);
    let xv1 = k.reg(PtxType::B32);
    let sv0 = k.reg(PtxType::B32);
    let sv1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{xv0}, {xv1}}}, [{xp}];"));
    k.emit(format!("ld.global.nc.v2.b32 {{{sv0}, {sv1}}}, [{sp}];"));
    let (xf0, xf1) = k.bf16x2_to_f32_pair(xv0);
    let (xf2, xf3) = k.bf16x2_to_f32_pair(xv1);
    let (sf0, sf1) = k.f16x2_to_f32_pair(sv0);
    let (sf2, sf3) = k.f16x2_to_f32_pair(sv1);
    let mut vals = [xf0, xf1, xf2, xf3];
    for (v, s) in vals.iter_mut().zip([sf0, sf1, sf2, sf3]) {
        k.emit(format!("mul.f32 {}, {}, {s};", *v, *v));
    }
    emit_warp_fwht128_4x(k, lane, &mut vals);
    let h01 = k.f32_pair_to_f16x2(vals[0], vals[1]);
    let h23 = k.f32_pair_to_f16x2(vals[2], vals[3]);
    k.emit(format!("st.global.v2.b32 [{op}], {{{h01}, {h23}}};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Branch-free, zero-WHT, zero-loop-barrier 3-bit EXL3 LCG (`cb_id` 0=3inst, 1=mcg) Split-K stage 1.
/// Reads pre-transformed `x_wht_f16` from L2 cache, uses `mul.f16x2` + `fma.rn.f16x2` before FP32
/// accumulation, and writes F32 partial sums `[k_splits, rows]`.
/// Grid: `(rows / 128, k_splits, 1)`, Block: `128`, Static SMEM: `512 B`.
fn emit_exl3_3bit_lcg_splitk_part_f32(k: &mut PtxKernel) {
    let x_wht_f16 = k.param_u64("x_wht_f16");
    let trellis = k.param_u64("trellis");
    let part_f32 = k.param_u64("part_f32");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");
    let cb_id = k.param_u32("cb_id");
    let k_splits = k.param_u32("k_splits");

    k.set_maxntid(128);
    let y_smem = k.static_smem_u32(512);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let ks = k.ctaid_y();

    let r_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_base}, {cid_x}, 7;"));
    let l_done = k.label("exl33lcg_done");
    let p_oob_r = k.reg(PtxType::Pred);
    let p_oob_k = k.reg(PtxType::Pred);
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob_r}, {r_base}, {rows};"));
    k.emit(format!("setp.ge.u32 {p_oob_k}, {ks}, {k_splits};"));
    k.emit(format!("or.pred {p_oob}, {p_oob_r}, {p_oob_k};"));
    k.bra_if(p_oob, &l_done);

    // Precompute LCG codebook constants once before the K-loop (0=3inst, 1=mcg).
    let p_mcg = k.reg(PtxType::Pred);
    let mul_c = k.reg(PtxType::U32);
    let add_c = k.reg(PtxType::U32);
    k.emit(format!("setp.eq.u32 {p_mcg}, {cb_id}, 1;"));
    k.emit(format!("selp.u32 {mul_c}, 0xCBAC1FED, 89226354, {p_mcg};"));
    k.emit(format!("selp.u32 {add_c}, 0, 64248484, {p_mcg};"));

    let n_tiles = k.reg(PtxType::U32);
    let k_blocks = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_tiles}, {rows}, 4;"));
    k.emit(format!("shr.u32 {k_blocks}, {cols}, 7;"));

    let blk_num = k.reg(PtxType::U32);
    let blk_per_split = k.reg(PtxType::U32);
    let blk_start = k.reg(PtxType::U32);
    let blk_end_raw = k.reg(PtxType::U32);
    let blk_end = k.reg(PtxType::U32);
    let tk_start = k.reg(PtxType::U32);
    let tk_end = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {blk_num}, {k_blocks}, {k_splits};"));
    k.emit(format!("sub.u32 {blk_num}, {blk_num}, 1;"));
    k.emit(format!("div.u32 {blk_per_split}, {blk_num}, {k_splits};"));
    k.emit(format!("mul.lo.u32 {blk_start}, {ks}, {blk_per_split};"));
    k.emit(format!("add.u32 {blk_end_raw}, {blk_start}, {blk_per_split};"));
    k.emit(format!("min.u32 {blk_end}, {blk_end_raw}, {k_blocks};"));
    k.emit(format!("shl.b32 {tk_start}, {blk_start}, 3;"));
    k.emit(format!("shl.b32 {tk_end}, {blk_end}, 3;"));

    let g = k.reg(PtxType::U32);
    let t4 = k.reg(PtxType::U32);
    let t4_x2 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {g}, {lane}, 2;"));
    k.emit(format!("and.b32 {t4}, {lane}, 3;"));
    k.emit(format!("shl.b32 {t4_x2}, {t4}, 1;"));

    let tn_local0 = k.reg(PtxType::U32);
    let tn_local1 = k.reg(PtxType::U32);
    let tn0 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {tn_local0}, {wid}, 1;"));
    k.emit(format!("add.u32 {tn_local1}, {tn_local0}, 1;"));
    k.emit(format!("mad.lo.u32 {tn0}, {cid_x}, 8, {tn_local0};"));

    let p_ld24 = k.reg(PtxType::Pred);
    let l1_3 = k.reg(PtxType::U32);
    let lbits_3 = k.reg(PtxType::U32);
    let cbase_3 = k.reg(PtxType::U32);
    let revw_3 = k.reg(PtxType::U32);
    let boff_3 = k.reg(PtxType::U32);
    let idx0_3 = k.reg(PtxType::U32);
    let idx1_3 = k.reg(PtxType::U32);
    let idx2_3 = k.reg(PtxType::U32);
    let d1_3 = k.reg(PtxType::U32);
    let d2_3 = k.reg(PtxType::U32);
    let pz0_3 = k.reg(PtxType::Pred);
    let pz1_3 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_ld24}, {lane}, 24;"));
    k.emit(format!("add.u32 {l1_3}, {lane}, 1;"));
    k.emit(format!("mul.lo.u32 {lbits_3}, {l1_3}, 24;"));
    k.emit(format!("sub.u32 {cbase_3}, 768, {lbits_3};"));
    k.emit(format!("shr.u32 {revw_3}, {cbase_3}, 5;"));
    k.emit(format!("and.b32 {boff_3}, {cbase_3}, 31;"));
    k.emit(format!("sub.u32 {idx0_3}, 23, {revw_3};"));
    k.emit(format!("setp.eq.u32 {pz0_3}, {idx0_3}, 0;"));
    k.emit(format!("sub.u32 {d1_3}, {idx0_3}, 1;"));
    k.emit(format!("selp.u32 {idx1_3}, 23, {d1_3}, {pz0_3};"));
    k.emit(format!("setp.eq.u32 {pz1_3}, {idx1_3}, 0;"));
    k.emit(format!("sub.u32 {d2_3}, {idx1_3}, 1;"));
    k.emit(format!("selp.u32 {idx2_3}, 23, {d2_3}, {pz1_3};"));

    let acc00_h2 = k.reg(PtxType::B32);
    let acc01_h2 = k.reg(PtxType::B32);
    let acc10_h2 = k.reg(PtxType::B32);
    let acc11_h2 = k.reg(PtxType::B32);
    k.emit(format!("mov.b32 {acc00_h2}, 0;"));
    k.emit(format!("mov.b32 {acc01_h2}, 0;"));
    k.emit(format!("mov.b32 {acc10_h2}, 0;"));
    k.emit(format!("mov.b32 {acc11_h2}, 0;"));

    let tk = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {tk}, {tk_start};"));
    let l_klp = k.label("exl33lcg_klp");
    let l_kend = k.label("exl33lcg_kend");
    let p_k = k.reg(PtxType::Pred);
    k.emit_label(&l_klp);
    k.emit(format!("setp.ge.u32 {p_k}, {tk}, {tk_end};"));
    k.bra_if(p_k, &l_kend);

    let k_lo = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {k_lo}, {tk}, 4;"));
    k.emit(format!("add.u32 {k_lo}, {k_lo}, {t4_x2};"));
    let xp_lo = k.addr_add_u32_elem(x_wht_f16, k_lo, 2);
    let x_lo_h2 = k.reg(PtxType::B32);
    let x_hi_h2 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {x_lo_h2}, [{xp_lo}];"));
    k.emit(format!("ld.global.nc.b32 {x_hi_h2}, [{xp_lo}+16];"));

    let tidx0 = k.reg(PtxType::U32);
    let toff0 = k.reg(PtxType::U64);
    let tptr0 = k.reg(PtxType::U64);
    let tptr1 = k.reg(PtxType::U64);
    k.emit(format!("mad.lo.u32 {tidx0}, {tk}, {n_tiles}, {tn0};"));
    k.emit(format!("mul.wide.u32 {toff0}, {tidx0}, 96;"));
    k.emit(format!("add.u64 {tptr0}, {trellis}, {toff0};"));
    k.emit(format!("add.u64 {tptr1}, {tptr0}, 96;"));

    let decode_lcg_pair = |k: &mut PtxKernel, w0: PtxReg, w1: PtxReg| -> PtxReg {
        let m0 = k.reg(PtxType::U32);
        let m1 = k.reg(PtxType::U32);
        let x0 = k.reg(PtxType::U32);
        let x1 = k.reg(PtxType::U32);
        let d0 = k.reg(PtxType::B32);
        let d1 = k.reg(PtxType::B32);
        let out = k.reg(PtxType::B32);
        k.emit(format!("and.b32 {m0}, {w0}, 0xffff;"));
        k.emit(format!("and.b32 {m1}, {w1}, 0xffff;"));
        k.emit(format!("mad.lo.u32 {x0}, {m0}, {mul_c}, {add_c};"));
        k.emit(format!("mad.lo.u32 {x1}, {m1}, {mul_c}, {add_c};"));
        k.emit(format!("lop3.b32 {x0}, {x0}, 0x8fff8fff, 0x3b603b60, 0x6a;"));
        k.emit(format!("lop3.b32 {x1}, {x1}, 0x8fff8fff, 0x3b603b60, 0x6a;"));
        k.emit(format!("prmt.b32 {d0}, {x0}, {x1}, 0x5410;"));
        k.emit(format!("prmt.b32 {d1}, {x0}, {x1}, 0x7632;"));
        k.emit(format!("add.f16x2 {out}, {d0}, {d1};"));
        out
    };

    let w_ld0 = k.reg(PtxType::U32);
    let w_ld1 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {w_ld0}, 0;"));
    k.emit(format!("mov.u32 {w_ld1}, 0;"));
    let tp_l0 = k.addr_add_u32_elem(tptr0, lane, 4);
    let tp_l1 = k.addr_add_u32_elem(tptr1, lane, 4);
    k.emit(format!("@{p_ld24} ld.global.nc.u32 {w_ld0}, [{tp_l0}];"));
    k.emit(format!("@{p_ld24} ld.global.nc.u32 {w_ld1}, [{tp_l1}];"));

    let emit_tile3_lcg = |k: &mut PtxKernel, w_ld: PtxReg, a0: PtxReg, a1: PtxReg| {
        let u0 = k.reg(PtxType::U32);
        let u1 = k.reg(PtxType::U32);
        let u2 = k.reg(PtxType::U32);
        k.emit(format!("shfl.sync.idx.b32 {u0}, {w_ld}, {idx0_3}, 31, 0xffffffff;"));
        k.emit(format!("shfl.sync.idx.b32 {u1}, {w_ld}, {idx1_3}, 31, 0xffffffff;"));
        k.emit(format!("shfl.sync.idx.b32 {u2}, {w_ld}, {idx2_3}, 31, 0xffffffff;"));
        let lo = k.reg(PtxType::U32);
        let hi = k.reg(PtxType::U32);
        k.emit(format!("shf.r.wrap.b32 {lo}, {u0}, {u1}, {boff_3};"));
        k.emit(format!("shf.r.wrap.b32 {hi}, {u1}, {u2}, {boff_3};"));

        let w7 = lo;
        let w6 = k.reg(PtxType::U32);
        let w5 = k.reg(PtxType::U32);
        let w4 = k.reg(PtxType::U32);
        let w3 = k.reg(PtxType::U32);
        let w2 = k.reg(PtxType::U32);
        let w1 = k.reg(PtxType::U32);
        let w0 = k.reg(PtxType::U32);
        k.emit(format!("shr.u32 {w6}, {lo}, 3;"));
        k.emit(format!("shr.u32 {w5}, {lo}, 6;"));
        k.emit(format!("shr.u32 {w4}, {lo}, 9;"));
        k.emit(format!("shr.u32 {w3}, {lo}, 12;"));
        k.emit(format!("shr.u32 {w2}, {lo}, 15;"));
        k.emit(format!("shf.r.wrap.b32 {w1}, {lo}, {hi}, 18;"));
        k.emit(format!("shf.r.wrap.b32 {w0}, {lo}, {hi}, 21;"));

        let f00 = decode_lcg_pair(k, w0, w1);
        let f01 = decode_lcg_pair(k, w2, w3);
        let f10 = decode_lcg_pair(k, w4, w5);
        let f11 = decode_lcg_pair(k, w6, w7);

        k.emit(format!("fma.rn.f16x2 {a0}, {f00}, {x_lo_h2}, {a0};"));
        k.emit(format!("fma.rn.f16x2 {a0}, {f01}, {x_hi_h2}, {a0};"));
        k.emit(format!("fma.rn.f16x2 {a1}, {f10}, {x_lo_h2}, {a1};"));
        k.emit(format!("fma.rn.f16x2 {a1}, {f11}, {x_hi_h2}, {a1};"));
    };
    emit_tile3_lcg(k, w_ld0, acc00_h2, acc01_h2);
    emit_tile3_lcg(k, w_ld1, acc10_h2, acc11_h2);

    k.emit(format!("add.u32 {tk}, {tk}, 1;"));
    k.bra(&l_klp);
    k.emit_label(&l_kend);

    let h2_to_sum_f32 = |k: &mut PtxKernel, h2: PtxReg| -> PtxReg {
        let (lo, hi) = k.f16x2_to_f32_pair(h2);
        let s = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {s}, {lo}, {hi};"));
        s
    };
    let acc00 = h2_to_sum_f32(k, acc00_h2);
    let acc01 = h2_to_sum_f32(k, acc01_h2);
    let acc10 = h2_to_sum_f32(k, acc10_h2);
    let acc11 = h2_to_sum_f32(k, acc11_h2);

    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {t4}, 0;"));
    for (tn_loc, a0, a1) in [(tn_local0, acc00, acc01), (tn_local1, acc10, acc11)] {
        for mask in [1u32, 2] {
            let p0 = k.reg(PtxType::F32);
            let p1 = k.reg(PtxType::F32);
            k.emit(format!("shfl.sync.bfly.b32 {p0}, {a0}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("shfl.sync.bfly.b32 {p1}, {a1}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("add.f32 {a0}, {a0}, {p0};"));
            k.emit(format!("add.f32 {a1}, {a1}, {p1};"));
        }
        let r_loc0 = k.reg(PtxType::U32);
        let r_loc1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {r_loc0}, {tn_loc}, 16, {g};"));
        k.emit(format!("add.u32 {r_loc1}, {r_loc0}, 8;"));
        let yp0 = k.reg(PtxType::U32);
        let yp1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {yp0}, {r_loc0}, 4, {y_smem};"));
        k.emit(format!("mad.lo.u32 {yp1}, {r_loc1}, 4, {y_smem};"));
        k.emit(format!("@{p_t0} st.shared.f32 [{yp0}], {a0};"));
        k.emit(format!("@{p_t0} st.shared.f32 [{yp1}], {a1};"));
    }
    k.bar_sync();

    let part_base_el = k.reg(PtxType::U64);
    let part_base_bytes = k.reg(PtxType::U64);
    let part_slice = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {part_base_el}, {ks}, {rows};"));
    k.emit(format!("shl.b64 {part_base_bytes}, {part_base_el}, 2;"));
    k.emit(format!("add.u64 {part_slice}, {part_f32}, {part_base_bytes};"));

    let ysp = k.reg(PtxType::U32);
    let y_val = k.reg(PtxType::F32);
    let r_glob = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {ysp}, {tid}, 4, {y_smem};"));
    k.emit(format!("ld.shared.f32 {y_val}, [{ysp}];"));
    k.emit(format!("add.u32 {r_glob}, {r_base}, {tid};"));
    let gp = k.addr_add_u32_elem(part_slice, r_glob, 4);
    k.emit(format!("st.global.f32 [{gp}], {y_val};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Branch-free, zero-WHT, zero-loop-barrier 4-bit EXL3 `mul1` (`cb_id == 2`) Split-K stage 1.
/// Reads pre-transformed `x_wht_f16` from L2 cache, interleaves two N-tile loads, accumulates
/// in `f16x2`, and writes F32 partial sums `[k_splits, rows]`.
/// Grid: `(rows / 128, k_splits, 1)`, Block: `128`, Static SMEM: `512 B`.
fn emit_exl3_4bit_mul1_splitk_part_f32(k: &mut PtxKernel) {
    let x_wht_f16 = k.param_u64("x_wht_f16");
    let trellis = k.param_u64("trellis");
    let part_f32 = k.param_u64("part_f32");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");
    let k_splits = k.param_u32("k_splits");

    k.set_maxntid(128);
    let y_smem = k.static_smem_u32(512);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let ks = k.ctaid_y();

    let r_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_base}, {cid_x}, 7;"));
    let l_done = k.label("exl34m1_done");
    let p_oob_r = k.reg(PtxType::Pred);
    let p_oob_k = k.reg(PtxType::Pred);
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob_r}, {r_base}, {rows};"));
    k.emit(format!("setp.ge.u32 {p_oob_k}, {ks}, {k_splits};"));
    k.emit(format!("or.pred {p_oob}, {p_oob_r}, {p_oob_k};"));
    k.bra_if(p_oob, &l_done);

    let ki = k.reg(PtxType::B32);
    let kb = k.reg(PtxType::B32);
    k.emit(format!("mov.b32 {ki}, 0x1eee1eee;"));
    k.emit(format!("mov.b32 {kb}, 0xc931c931;"));

    let n_tiles = k.reg(PtxType::U32);
    let k_blocks = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_tiles}, {rows}, 4;"));
    k.emit(format!("shr.u32 {k_blocks}, {cols}, 7;"));

    let blk_num = k.reg(PtxType::U32);
    let blk_per_split = k.reg(PtxType::U32);
    let blk_start = k.reg(PtxType::U32);
    let blk_end_raw = k.reg(PtxType::U32);
    let blk_end = k.reg(PtxType::U32);
    let tk_start = k.reg(PtxType::U32);
    let tk_end = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {blk_num}, {k_blocks}, {k_splits};"));
    k.emit(format!("sub.u32 {blk_num}, {blk_num}, 1;"));
    k.emit(format!("div.u32 {blk_per_split}, {blk_num}, {k_splits};"));
    k.emit(format!("mul.lo.u32 {blk_start}, {ks}, {blk_per_split};"));
    k.emit(format!("add.u32 {blk_end_raw}, {blk_start}, {blk_per_split};"));
    k.emit(format!("min.u32 {blk_end}, {blk_end_raw}, {k_blocks};"));
    k.emit(format!("shl.b32 {tk_start}, {blk_start}, 3;"));
    k.emit(format!("shl.b32 {tk_end}, {blk_end}, 3;"));

    let g = k.reg(PtxType::U32);
    let t4 = k.reg(PtxType::U32);
    let t4_x2 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {g}, {lane}, 2;"));
    k.emit(format!("and.b32 {t4}, {lane}, 3;"));
    k.emit(format!("shl.b32 {t4_x2}, {t4}, 1;"));

    let tn_local0 = k.reg(PtxType::U32);
    let tn_local1 = k.reg(PtxType::U32);
    let tn0 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {tn_local0}, {wid}, 1;"));
    k.emit(format!("add.u32 {tn_local1}, {tn_local0}, 1;"));
    k.emit(format!("mad.lo.u32 {tn0}, {cid_x}, 8, {tn_local0};"));

    let acc00_h2 = k.reg(PtxType::B32);
    let acc01_h2 = k.reg(PtxType::B32);
    let acc10_h2 = k.reg(PtxType::B32);
    let acc11_h2 = k.reg(PtxType::B32);
    k.emit(format!("mov.b32 {acc00_h2}, 0;"));
    k.emit(format!("mov.b32 {acc01_h2}, 0;"));
    k.emit(format!("mov.b32 {acc10_h2}, 0;"));
    k.emit(format!("mov.b32 {acc11_h2}, 0;"));

    let tk = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {tk}, {tk_start};"));
    let l_klp = k.label("exl34m1_klp");
    let l_kend = k.label("exl34m1_kend");
    let p_k = k.reg(PtxType::Pred);
    k.emit_label(&l_klp);
    k.emit(format!("setp.ge.u32 {p_k}, {tk}, {tk_end};"));
    k.bra_if(p_k, &l_kend);

    let k_lo = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {k_lo}, {tk}, 4;"));
    k.emit(format!("add.u32 {k_lo}, {k_lo}, {t4_x2};"));
    let xp_lo = k.addr_add_u32_elem(x_wht_f16, k_lo, 2);
    let x_lo_h2 = k.reg(PtxType::B32);
    let x_hi_h2 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {x_lo_h2}, [{xp_lo}];"));
    k.emit(format!("ld.global.nc.b32 {x_hi_h2}, [{xp_lo}+16];"));

    let tidx0 = k.reg(PtxType::U32);
    let toff0 = k.reg(PtxType::U64);
    let tptr0 = k.reg(PtxType::U64);
    k.emit(format!("mad.lo.u32 {tidx0}, {tk}, {n_tiles}, {tn0};"));
    k.emit(format!("mul.wide.u32 {toff0}, {tidx0}, 128;"));
    k.emit(format!("add.u64 {tptr0}, {trellis}, {toff0};"));

    let lp0 = k.addr_add_u32_elem(tptr0, lane, 4);
    let lp1 = k.reg(PtxType::U64);
    k.emit(format!("add.u64 {lp1}, {lp0}, 128;"));
    let b0 = k.reg(PtxType::U32);
    let b1 = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {b0}, [{lp0}];"));
    k.emit(format!("ld.global.nc.u32 {b1}, [{lp1}];"));

    for (b_reg, a0, a1) in [(b0, acc00_h2, acc01_h2), (b1, acc10_h2, acc11_h2)] {
        let [r0, r1, r2, r3] = emit_dq8_mul1_4bit_raw(k, b_reg, lane);
        let f0 = k.reg(PtxType::B32);
        let f1 = k.reg(PtxType::B32);
        let f2 = k.reg(PtxType::B32);
        let f3 = k.reg(PtxType::B32);
        k.emit(format!("fma.rn.f16x2 {f0}, {r0}, {ki}, {kb};"));
        k.emit(format!("fma.rn.f16x2 {f1}, {r1}, {ki}, {kb};"));
        k.emit(format!("fma.rn.f16x2 {f2}, {r2}, {ki}, {kb};"));
        k.emit(format!("fma.rn.f16x2 {f3}, {r3}, {ki}, {kb};"));
        k.emit(format!("fma.rn.f16x2 {a0}, {f0}, {x_lo_h2}, {a0};"));
        k.emit(format!("fma.rn.f16x2 {a0}, {f1}, {x_hi_h2}, {a0};"));
        k.emit(format!("fma.rn.f16x2 {a1}, {f2}, {x_lo_h2}, {a1};"));
        k.emit(format!("fma.rn.f16x2 {a1}, {f3}, {x_hi_h2}, {a1};"));
    }

    k.emit(format!("add.u32 {tk}, {tk}, 1;"));
    k.bra(&l_klp);
    k.emit_label(&l_kend);

    let h2_to_sum_f32 = |k: &mut PtxKernel, h2: PtxReg| -> PtxReg {
        let (lo, hi) = k.f16x2_to_f32_pair(h2);
        let s = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {s}, {lo}, {hi};"));
        s
    };
    let acc00 = h2_to_sum_f32(k, acc00_h2);
    let acc01 = h2_to_sum_f32(k, acc01_h2);
    let acc10 = h2_to_sum_f32(k, acc10_h2);
    let acc11 = h2_to_sum_f32(k, acc11_h2);

    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {t4}, 0;"));
    for (tn_loc, a0, a1) in [(tn_local0, acc00, acc01), (tn_local1, acc10, acc11)] {
        for mask in [1u32, 2] {
            let p0 = k.reg(PtxType::F32);
            let p1 = k.reg(PtxType::F32);
            k.emit(format!("shfl.sync.bfly.b32 {p0}, {a0}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("shfl.sync.bfly.b32 {p1}, {a1}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("add.f32 {a0}, {a0}, {p0};"));
            k.emit(format!("add.f32 {a1}, {a1}, {p1};"));
        }
        let r_loc0 = k.reg(PtxType::U32);
        let r_loc1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {r_loc0}, {tn_loc}, 16, {g};"));
        k.emit(format!("add.u32 {r_loc1}, {r_loc0}, 8;"));
        let yp0 = k.reg(PtxType::U32);
        let yp1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {yp0}, {r_loc0}, 4, {y_smem};"));
        k.emit(format!("mad.lo.u32 {yp1}, {r_loc1}, 4, {y_smem};"));
        k.emit(format!("@{p_t0} st.shared.f32 [{yp0}], {a0};"));
        k.emit(format!("@{p_t0} st.shared.f32 [{yp1}], {a1};"));
    }
    k.bar_sync();

    let part_base_el = k.reg(PtxType::U64);
    let part_base_bytes = k.reg(PtxType::U64);
    let part_slice = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {part_base_el}, {ks}, {rows};"));
    k.emit(format!("shl.b64 {part_base_bytes}, {part_base_el}, 2;"));
    k.emit(format!("add.u64 {part_slice}, {part_f32}, {part_base_bytes};"));

    let ysp = k.reg(PtxType::U32);
    let y_val = k.reg(PtxType::F32);
    let r_glob = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {ysp}, {tid}, 4, {y_smem};"));
    k.emit(format!("ld.shared.f32 {y_val}, [{ysp}];"));
    k.emit(format!("add.u32 {r_glob}, {r_base}, {tid};"));
    let gp = k.addr_add_u32_elem(part_slice, r_glob, 4);
    k.emit(format!("st.global.f32 [{gp}], {y_val};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Dynamic 2-8 bpw Split-K EXL3 stage 1: computes F32 partial sums over K-slices
/// `[t_count, k_splits, rows]` for any `k_bits in 2..=8`, paired with `exl3_splitk_wht128_svh_bf16`.
/// Grid: `(rows / 128, k_splits, t_count)`, Block: `128`, Static SMEM: `2560 B`.
fn emit_exl3_kbit_splitk_part_f32(k: &mut PtxKernel) {
    let x_bf16 = k.param_u64("x_bf16");
    let trellis = k.param_u64("trellis");
    let suh_f16 = k.param_u64("suh_f16");
    let part_f32 = k.param_u64("part_f32");
    let t_count = k.param_u32("t_count");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");
    let k_bits = k.param_u32("k_bits");
    let cb_id = k.param_u32("cb_id");
    let k_splits = k.param_u32("k_splits");

    k.set_maxntid(128);
    let smem = k.static_smem_u32(2560);
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let ks = k.ctaid_y();
    let t_idx = k.ctaid_z();

    let r_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_base}, {cid_x}, 7;"));
    let l_done = k.label("exl3ksk_done");
    let p_oob_r = k.reg(PtxType::Pred);
    let p_oob_k = k.reg(PtxType::Pred);
    let p_oob_t = k.reg(PtxType::Pred);
    let p_oob_rk = k.reg(PtxType::Pred);
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob_r}, {r_base}, {rows};"));
    k.emit(format!("setp.ge.u32 {p_oob_k}, {ks}, {k_splits};"));
    k.emit(format!("setp.ge.u32 {p_oob_t}, {t_idx}, {t_count};"));
    k.emit(format!("or.pred {p_oob_rk}, {p_oob_r}, {p_oob_k};"));
    k.emit(format!("or.pred {p_oob}, {p_oob_rk}, {p_oob_t};"));
    k.bra_if(p_oob, &l_done);

    let x_tok_el = k.reg(PtxType::U64);
    let x_tok_bytes = k.reg(PtxType::U64);
    let x_t = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {x_tok_el}, {t_idx}, {cols};"));
    k.emit(format!("shl.b64 {x_tok_bytes}, {x_tok_el}, 1;"));
    k.emit(format!("add.u64 {x_t}, {x_bf16}, {x_tok_bytes};"));

    let n_tiles = k.reg(PtxType::U32);
    let k_blocks = k.reg(PtxType::U32);
    let tile_bytes = k.reg(PtxType::U32);
    let tile_bytes64 = k.reg(PtxType::U64);
    k.emit(format!("shr.u32 {n_tiles}, {rows}, 4;"));
    k.emit(format!("shr.u32 {k_blocks}, {cols}, 7;"));
    k.emit(format!("shl.b32 {tile_bytes}, {k_bits}, 5;"));
    k.emit(format!("cvt.u64.u32 {tile_bytes64}, {tile_bytes};"));

    let blk_num = k.reg(PtxType::U32);
    let blk_per_split = k.reg(PtxType::U32);
    let blk_start = k.reg(PtxType::U32);
    let blk_end_raw = k.reg(PtxType::U32);
    let blk_end = k.reg(PtxType::U32);
    let tk_end_split = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {blk_num}, {k_blocks}, {k_splits};"));
    k.emit(format!("sub.u32 {blk_num}, {blk_num}, 1;"));
    k.emit(format!("div.u32 {blk_per_split}, {blk_num}, {k_splits};"));
    k.emit(format!("mul.lo.u32 {blk_start}, {ks}, {blk_per_split};"));
    k.emit(format!("add.u32 {blk_end_raw}, {blk_start}, {blk_per_split};"));
    k.emit(format!("min.u32 {blk_end}, {blk_end_raw}, {k_blocks};"));
    k.emit(format!("shl.b32 {tk_end_split}, {blk_end}, 3;"));

    let g = k.reg(PtxType::U32);
    let t4 = k.reg(PtxType::U32);
    let t4_x2 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {g}, {lane}, 2;"));
    k.emit(format!("and.b32 {t4}, {lane}, 3;"));
    k.emit(format!("shl.b32 {t4_x2}, {t4}, 1;"));

    let tn_local0 = k.reg(PtxType::U32);
    let tn_local1 = k.reg(PtxType::U32);
    let tn0 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {tn_local0}, {wid}, 1;"));
    k.emit(format!("add.u32 {tn_local1}, {tn_local0}, 1;"));
    k.emit(format!("mad.lo.u32 {tn0}, {cid_x}, 8, {tn_local0};"));

    let acc00 = k.reg(PtxType::F32);
    let acc01 = k.reg(PtxType::F32);
    let acc10 = k.reg(PtxType::F32);
    let acc11 = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc00}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc01}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc10}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc11}, 0f00000000;"));

    let sm_w_base = k.reg(PtxType::U32);
    let sm_w_el = k.reg(PtxType::U32);
    let sm_w_ptr = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {sm_w_base}, {wid}, 7;"));
    k.emit(format!("mad.lo.u32 {sm_w_el}, {lane}, 4, {sm_w_base};"));
    k.emit(format!("mad.lo.u32 {sm_w_ptr}, {sm_w_el}, 4, {smem};"));

    let cb_base = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {cb_base}, {blk_start};"));
    let l_cblp = k.label("exl3ksk_cblp");
    let l_cbend = k.label("exl3ksk_cbend");
    let p_cb_outer = k.reg(PtxType::Pred);
    k.emit_label(&l_cblp);
    k.emit(format!("setp.ge.u32 {p_cb_outer}, {cb_base}, {blk_end};"));
    k.bra_if(p_cb_outer, &l_cbend);
    {
        let cb = k.reg(PtxType::U32);
        let p_cb = k.reg(PtxType::Pred);
        let l_skip_wht = k.label("exl3ksk_skip_wht");
        k.emit(format!("add.u32 {cb}, {cb_base}, {wid};"));
        k.emit(format!("setp.lt.u32 {p_cb}, {cb}, {blk_end};"));
        k.bra_if_not(p_cb, &l_skip_wht);
        {
            let c_base = k.reg(PtxType::U32);
            let c_off = k.reg(PtxType::U32);
            k.emit(format!("shl.b32 {c_base}, {cb}, 7;"));
            k.emit(format!("mad.lo.u32 {c_off}, {lane}, 4, {c_base};"));
            let xp = k.addr_add_u32_elem(x_t, c_off, 2);
            let sp = k.addr_add_u32_elem(suh_f16, c_off, 2);
            let xv0 = k.reg(PtxType::B32);
            let xv1 = k.reg(PtxType::B32);
            let sv0 = k.reg(PtxType::B32);
            let sv1 = k.reg(PtxType::B32);
            k.emit(format!("ld.global.nc.v2.b32 {{{xv0}, {xv1}}}, [{xp}];"));
            k.emit(format!("ld.global.nc.v2.b32 {{{sv0}, {sv1}}}, [{sp}];"));
            let (xf0, xf1) = k.bf16x2_to_f32_pair(xv0);
            let (xf2, xf3) = k.bf16x2_to_f32_pair(xv1);
            let (sf0, sf1) = k.f16x2_to_f32_pair(sv0);
            let (sf2, sf3) = k.f16x2_to_f32_pair(sv1);
            let mut vals = [xf0, xf1, xf2, xf3];
            for (v, s) in vals.iter_mut().zip([sf0, sf1, sf2, sf3]) {
                k.emit(format!("mul.f32 {}, {}, {s};", *v, *v));
            }
            emit_warp_fwht128_4x(k, lane, &mut vals);
            k.emit(format!(
                "st.shared.v4.f32 [{sm_w_ptr}], {{{}, {}, {}, {}}};",
                vals[0], vals[1], vals[2], vals[3]
            ));
        }
        k.emit_label(&l_skip_wht);
        k.bar_sync();

        let tk = k.reg(PtxType::U32);
        let tk_end_raw = k.reg(PtxType::U32);
        let tk_end = k.reg(PtxType::U32);
        let sub_k = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {tk}, {cb_base}, 3;"));
        k.emit(format!("add.u32 {tk_end_raw}, {tk}, 32;"));
        k.emit(format!("min.u32 {tk_end}, {tk_end_raw}, {tk_end_split};"));
        k.emit(format!("mov.u32 {sub_k}, 0;"));

        let l_klp = k.label("exl3ksk_klp");
        let l_kend = k.label("exl3ksk_kend");
        let p_k = k.reg(PtxType::Pred);
        k.emit_label(&l_klp);
        k.emit(format!("setp.ge.u32 {p_k}, {tk}, {tk_end};"));
        k.bra_if(p_k, &l_kend);

        let k_lo = k.reg(PtxType::U32);
        let k_hi = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {k_lo}, {sub_k}, {t4_x2};"));
        k.emit(format!("add.u32 {k_hi}, {k_lo}, 8;"));
        let xp_lo = k.reg(PtxType::U32);
        let xp_hi = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {xp_lo}, {k_lo}, 4, {smem};"));
        k.emit(format!("mad.lo.u32 {xp_hi}, {k_hi}, 4, {smem};"));
        let xl0 = k.reg(PtxType::F32);
        let xl1 = k.reg(PtxType::F32);
        let xh0 = k.reg(PtxType::F32);
        let xh1 = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.v2.f32 {{{xl0}, {xl1}}}, [{xp_lo}];"));
        k.emit(format!("ld.shared.v2.f32 {{{xh0}, {xh1}}}, [{xp_hi}];"));

        let tidx0 = k.reg(PtxType::U32);
        let toff0 = k.reg(PtxType::U64);
        let tptr0 = k.reg(PtxType::U64);
        let tptr1 = k.reg(PtxType::U64);
        k.emit(format!("mad.lo.u32 {tidx0}, {tk}, {n_tiles}, {tn0};"));
        k.emit(format!("mul.wide.u32 {toff0}, {tidx0}, {tile_bytes};"));
        k.emit(format!("add.u64 {tptr0}, {trellis}, {toff0};"));
        k.emit(format!("add.u64 {tptr1}, {tptr0}, {tile_bytes64};"));

        let [f00, f01, f10, f11] = emit_dq8_exl3_kbit(k, tptr0, lane, k_bits, cb_id);
        let (w00, w01) = k.f16x2_to_f32_pair(f00);
        let (w02, w03) = k.f16x2_to_f32_pair(f01);
        let (w10, w11) = k.f16x2_to_f32_pair(f10);
        let (w12, w13) = k.f16x2_to_f32_pair(f11);
        k.emit(format!("fma.rn.f32 {acc00}, {w00}, {xl0}, {acc00};"));
        k.emit(format!("fma.rn.f32 {acc00}, {w01}, {xl1}, {acc00};"));
        k.emit(format!("fma.rn.f32 {acc00}, {w02}, {xh0}, {acc00};"));
        k.emit(format!("fma.rn.f32 {acc00}, {w03}, {xh1}, {acc00};"));
        k.emit(format!("fma.rn.f32 {acc01}, {w10}, {xl0}, {acc01};"));
        k.emit(format!("fma.rn.f32 {acc01}, {w11}, {xl1}, {acc01};"));
        k.emit(format!("fma.rn.f32 {acc01}, {w12}, {xh0}, {acc01};"));
        k.emit(format!("fma.rn.f32 {acc01}, {w13}, {xh1}, {acc01};"));

        let [g00, g01, g10, g11] = emit_dq8_exl3_kbit(k, tptr1, lane, k_bits, cb_id);
        let (u00, u01) = k.f16x2_to_f32_pair(g00);
        let (u02, u03) = k.f16x2_to_f32_pair(g01);
        let (u10, u11) = k.f16x2_to_f32_pair(g10);
        let (u12, u13) = k.f16x2_to_f32_pair(g11);
        k.emit(format!("fma.rn.f32 {acc10}, {u00}, {xl0}, {acc10};"));
        k.emit(format!("fma.rn.f32 {acc10}, {u01}, {xl1}, {acc10};"));
        k.emit(format!("fma.rn.f32 {acc10}, {u02}, {xh0}, {acc10};"));
        k.emit(format!("fma.rn.f32 {acc10}, {u03}, {xh1}, {acc10};"));
        k.emit(format!("fma.rn.f32 {acc11}, {u10}, {xl0}, {acc11};"));
        k.emit(format!("fma.rn.f32 {acc11}, {u11}, {xl1}, {acc11};"));
        k.emit(format!("fma.rn.f32 {acc11}, {u12}, {xh0}, {acc11};"));
        k.emit(format!("fma.rn.f32 {acc11}, {u13}, {xh1}, {acc11};"));

        k.emit(format!("add.u32 {tk}, {tk}, 1;"));
        k.emit(format!("add.u32 {sub_k}, {sub_k}, 16;"));
        k.bra(&l_klp);
        k.emit_label(&l_kend);

        k.bar_sync();
        k.emit(format!("add.u32 {cb_base}, {cb_base}, 4;"));
        k.bra(&l_cblp);
    }
    k.emit_label(&l_cbend);

    let y_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {y_smem}, {smem}, 2048;"));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {t4}, 0;"));

    for (tn_loc, a0, a1) in [(tn_local0, acc00, acc01), (tn_local1, acc10, acc11)] {
        for mask in [1u32, 2] {
            let p0 = k.reg(PtxType::F32);
            let p1 = k.reg(PtxType::F32);
            k.emit(format!("shfl.sync.bfly.b32 {p0}, {a0}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("shfl.sync.bfly.b32 {p1}, {a1}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("add.f32 {a0}, {a0}, {p0};"));
            k.emit(format!("add.f32 {a1}, {a1}, {p1};"));
        }
        let r_loc0 = k.reg(PtxType::U32);
        let r_loc1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {r_loc0}, {tn_loc}, 16, {g};"));
        k.emit(format!("add.u32 {r_loc1}, {r_loc0}, 8;"));
        let yp0 = k.reg(PtxType::U32);
        let yp1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {yp0}, {r_loc0}, 4, {y_smem};"));
        k.emit(format!("mad.lo.u32 {yp1}, {r_loc1}, 4, {y_smem};"));
        k.emit(format!("@{p_t0} st.shared.f32 [{yp0}], {a0};"));
        k.emit(format!("@{p_t0} st.shared.f32 [{yp1}], {a1};"));
    }
    k.bar_sync();

    let part_slot = k.reg(PtxType::U32);
    let part_base_el = k.reg(PtxType::U64);
    let part_base_bytes = k.reg(PtxType::U64);
    let part_slice = k.reg(PtxType::U64);
    k.emit(format!("mad.lo.u32 {part_slot}, {t_idx}, {k_splits}, {ks};"));
    k.emit(format!("mul.wide.u32 {part_base_el}, {part_slot}, {rows};"));
    k.emit(format!("shl.b64 {part_base_bytes}, {part_base_el}, 2;"));
    k.emit(format!("add.u64 {part_slice}, {part_f32}, {part_base_bytes};"));

    let ysp = k.reg(PtxType::U32);
    let y_val = k.reg(PtxType::F32);
    let r_glob = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {ysp}, {tid}, 4, {y_smem};"));
    k.emit(format!("ld.shared.f32 {y_val}, [{ysp}];"));
    k.emit(format!("add.u32 {r_glob}, {r_base}, {tid};"));
    let gp = k.addr_add_u32_elem(part_slice, r_glob, 4);
    k.emit(format!("st.global.f32 [{gp}], {y_val};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Reduces split-K F32 partials `part_f32[t_count, k_splits, rows]` across `k_splits`,
/// applies in-register `WHT-128` + `svh_f16` scaling, and stores BF16 to `y_bf16[t_count, rows]`.
/// Grid: `(rows / 128, t_count, 1)`, Block: `(32, 1, 1)`, Static SMEM: `0`, Dynamic SMEM: `0`.
/// Requires `rows % 128 == 0`.
fn emit_exl3_splitk_wht128_svh_bf16(k: &mut PtxKernel) {
    let part_f32 = k.param_u64("part_f32");
    let svh_f16 = k.param_u64("svh_f16");
    let y_bf16 = k.param_u64("y_bf16");
    let t_count = k.param_u32("t_count");
    let rows = k.param_u32("rows");
    let k_splits = k.param_u32("k_splits");

    k.set_maxntid(32);
    let lane = k.tid_x();
    let cid_x = k.ctaid_x();
    let t_idx = k.ctaid_y();

    let r_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_base}, {cid_x}, 7;"));
    let l_done = k.label("exl3skr_done");
    let p_oob_r = k.reg(PtxType::Pred);
    let p_oob_t = k.reg(PtxType::Pred);
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob_r}, {r_base}, {rows};"));
    k.emit(format!("setp.ge.u32 {p_oob_t}, {t_idx}, {t_count};"));
    k.emit(format!("or.pred {p_oob}, {p_oob_r}, {p_oob_t};"));
    k.bra_if(p_oob, &l_done);

    let r_off = k.reg(PtxType::U32);
    let r_glob = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_off}, {lane}, 2;"));
    k.emit(format!("add.u32 {r_glob}, {r_base}, {r_off};"));

    let slot0 = k.reg(PtxType::U32);
    let base_el = k.reg(PtxType::U64);
    let r_glob64 = k.reg(PtxType::U64);
    let el0 = k.reg(PtxType::U64);
    let boff0 = k.reg(PtxType::U64);
    let p_ptr = k.reg(PtxType::U64);
    let row_stride_bytes = k.reg(PtxType::U64);
    k.emit(format!("mul.lo.u32 {slot0}, {t_idx}, {k_splits};"));
    k.emit(format!("mul.wide.u32 {base_el}, {slot0}, {rows};"));
    k.emit(format!("cvt.u64.u32 {r_glob64}, {r_glob};"));
    k.emit(format!("add.u64 {el0}, {base_el}, {r_glob64};"));
    k.emit(format!("shl.b64 {boff0}, {el0}, 2;"));
    k.emit(format!("add.u64 {p_ptr}, {part_f32}, {boff0};"));
    k.emit(format!("mul.wide.u32 {row_stride_bytes}, {rows}, 4;"));

    let a0 = k.reg(PtxType::F32);
    let a1 = k.reg(PtxType::F32);
    let a2 = k.reg(PtxType::F32);
    let a3 = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {a0}, 0f00000000;"));
    k.emit(format!("mov.f32 {a1}, 0f00000000;"));
    k.emit(format!("mov.f32 {a2}, 0f00000000;"));
    k.emit(format!("mov.f32 {a3}, 0f00000000;"));

    let ks = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {ks}, 0;"));
    let l_kslp = k.label("exl3skr_kslp");
    let l_ksend = k.label("exl3skr_ksend");
    let p_ks = k.reg(PtxType::Pred);
    k.emit_label(&l_kslp);
    k.emit(format!("setp.ge.u32 {p_ks}, {ks}, {k_splits};"));
    k.bra_if(p_ks, &l_ksend);
    {
        let v0 = k.reg(PtxType::F32);
        let v1 = k.reg(PtxType::F32);
        let v2 = k.reg(PtxType::F32);
        let v3 = k.reg(PtxType::F32);
        k.emit(format!("ld.global.v4.f32 {{{v0}, {v1}, {v2}, {v3}}}, [{p_ptr}];"));
        k.emit(format!("add.f32 {a0}, {a0}, {v0};"));
        k.emit(format!("add.f32 {a1}, {a1}, {v1};"));
        k.emit(format!("add.f32 {a2}, {a2}, {v2};"));
        k.emit(format!("add.f32 {a3}, {a3}, {v3};"));
        k.emit(format!("add.u64 {p_ptr}, {p_ptr}, {row_stride_bytes};"));
        k.emit(format!("add.u32 {ks}, {ks}, 1;"));
        k.bra(&l_kslp);
    }
    k.emit_label(&l_ksend);

    let mut vals = [a0, a1, a2, a3];
    emit_warp_fwht128_4x(k, lane, &mut vals);

    let sp = k.addr_add_u32_elem(svh_f16, r_glob, 2);
    let sv0 = k.reg(PtxType::B32);
    let sv1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{sv0}, {sv1}}}, [{sp}];"));
    let (s0, s1) = k.f16x2_to_f32_pair(sv0);
    let (s2, s3) = k.f16x2_to_f32_pair(sv1);
    for (v, s) in vals.iter_mut().zip([s0, s1, s2, s3]) {
        k.emit(format!("mul.f32 {}, {}, {s};", *v, *v));
    }
    let o0 = k.f32_pair_to_bf16x2(vals[0], vals[1]);
    let o1 = k.f32_pair_to_bf16x2(vals[2], vals[3]);

    let y_tok_el = k.reg(PtxType::U64);
    let y_tok_bytes = k.reg(PtxType::U64);
    let y_t = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {y_tok_el}, {t_idx}, {rows};"));
    k.emit(format!("shl.b64 {y_tok_bytes}, {y_tok_el}, 1;"));
    k.emit(format!("add.u64 {y_t}, {y_bf16}, {y_tok_bytes};"));
    let yp = k.addr_add_u32_elem(y_t, r_glob, 2);
    k.emit(format!("st.global.v2.b32 [{yp}], {{{o0}, {o1}}};"));

    k.emit_label(&l_done);
    k.ret();
}

fn emit_exl3_expert_ptrs(
    k: &mut PtxKernel,
    trellis: PtxReg,
    suh: PtxReg,
    svh: PtxReg,
    eid: PtxReg,
    rows: PtxReg,
    cols: PtxReg,
) -> (PtxReg, PtxReg, PtxReg) {
    let elems_per_e = k.reg(PtxType::U64);
    let bytes_per_e = k.reg(PtxType::U64);
    let eid64 = k.reg(PtxType::U64);
    let t_off = k.reg(PtxType::U64);
    let trellis_e = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {elems_per_e}, {rows}, {cols};"));
    k.emit(format!("shr.b64 {bytes_per_e}, {elems_per_e}, 1;"));
    k.emit(format!("cvt.u64.u32 {eid64}, {eid};"));
    k.emit(format!("mul.lo.u64 {t_off}, {eid64}, {bytes_per_e};"));
    k.emit(format!("add.u64 {trellis_e}, {trellis}, {t_off};"));

    let suh_el = k.reg(PtxType::U64);
    let suh_off = k.reg(PtxType::U64);
    let suh_e = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {suh_el}, {eid}, {cols};"));
    k.emit(format!("shl.b64 {suh_off}, {suh_el}, 1;"));
    k.emit(format!("add.u64 {suh_e}, {suh}, {suh_off};"));

    let svh_el = k.reg(PtxType::U64);
    let svh_off = k.reg(PtxType::U64);
    let svh_e = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {svh_el}, {eid}, {rows};"));
    k.emit(format!("shl.b64 {svh_off}, {svh_el}, 1;"));
    k.emit(format!("add.u64 {svh_e}, {svh}, {svh_off};"));

    (trellis_e, suh_e, svh_e)
}

#[allow(clippy::too_many_arguments)]
fn emit_exl3_4bit_gemv_128rows_to_smem(
    k: &mut PtxKernel,
    x_t: PtxReg,
    trellis_e: PtxReg,
    suh_e: PtxReg,
    rows: PtxReg,
    cols: PtxReg,
    cb_id: PtxReg,
    cid_x: PtxReg,
    wid: PtxReg,
    lane: PtxReg,
    smem: PtxReg,
    y_smem: PtxReg,
) {
    let n_tiles = k.reg(PtxType::U32);
    let k_tiles = k.reg(PtxType::U32);
    let c_blks = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {n_tiles}, {rows}, 4;"));
    k.emit(format!("shr.u32 {k_tiles}, {cols}, 4;"));
    k.emit(format!("shr.u32 {c_blks}, {cols}, 7;"));

    let g = k.reg(PtxType::U32);
    let t4 = k.reg(PtxType::U32);
    let t4_x2 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {g}, {lane}, 2;"));
    k.emit(format!("and.b32 {t4}, {lane}, 3;"));
    k.emit(format!("shl.b32 {t4_x2}, {t4}, 1;"));

    let tn_local0 = k.reg(PtxType::U32);
    let tn_local1 = k.reg(PtxType::U32);
    let tn0 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {tn_local0}, {wid}, 1;"));
    k.emit(format!("add.u32 {tn_local1}, {tn_local0}, 1;"));
    k.emit(format!("mad.lo.u32 {tn0}, {cid_x}, 8, {tn_local0};"));

    let acc00 = k.reg(PtxType::F32);
    let acc01 = k.reg(PtxType::F32);
    let acc10 = k.reg(PtxType::F32);
    let acc11 = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc00}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc01}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc10}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc11}, 0f00000000;"));

    let sm_w_base = k.reg(PtxType::U32);
    let sm_w_el = k.reg(PtxType::U32);
    let sm_w_ptr = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {sm_w_base}, {wid}, 7;"));
    k.emit(format!("mad.lo.u32 {sm_w_el}, {lane}, 4, {sm_w_base};"));
    k.emit(format!("mad.lo.u32 {sm_w_ptr}, {sm_w_el}, 4, {smem};"));

    let cb_base = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {cb_base}, 0;"));
    let l_cblp = k.label("exl3m_cblp");
    let l_cbend = k.label("exl3m_cbend");
    let p_cb_outer = k.reg(PtxType::Pred);
    k.emit_label(&l_cblp);
    k.emit(format!("setp.ge.u32 {p_cb_outer}, {cb_base}, {c_blks};"));
    k.bra_if(p_cb_outer, &l_cbend);
    {
        let cb = k.reg(PtxType::U32);
        let p_cb = k.reg(PtxType::Pred);
        let l_skip_wht = k.label("exl3m_skip_wht");
        k.emit(format!("add.u32 {cb}, {cb_base}, {wid};"));
        k.emit(format!("setp.lt.u32 {p_cb}, {cb}, {c_blks};"));
        k.bra_if_not(p_cb, &l_skip_wht);
        {
            let c_base = k.reg(PtxType::U32);
            let c_off = k.reg(PtxType::U32);
            k.emit(format!("shl.b32 {c_base}, {cb}, 7;"));
            k.emit(format!("mad.lo.u32 {c_off}, {lane}, 4, {c_base};"));
            let xp = k.addr_add_u32_elem(x_t, c_off, 2);
            let sp = k.addr_add_u32_elem(suh_e, c_off, 2);
            let xv0 = k.reg(PtxType::B32);
            let xv1 = k.reg(PtxType::B32);
            let sv0 = k.reg(PtxType::B32);
            let sv1 = k.reg(PtxType::B32);
            k.emit(format!("ld.global.nc.v2.b32 {{{xv0}, {xv1}}}, [{xp}];"));
            k.emit(format!("ld.global.nc.v2.b32 {{{sv0}, {sv1}}}, [{sp}];"));
            let (xf0, xf1) = k.bf16x2_to_f32_pair(xv0);
            let (xf2, xf3) = k.bf16x2_to_f32_pair(xv1);
            let (sf0, sf1) = k.f16x2_to_f32_pair(sv0);
            let (sf2, sf3) = k.f16x2_to_f32_pair(sv1);
            let mut vals = [xf0, xf1, xf2, xf3];
            for (v, s) in vals.iter_mut().zip([sf0, sf1, sf2, sf3]) {
                k.emit(format!("mul.f32 {}, {}, {s};", *v, *v));
            }
            emit_warp_fwht128_4x(k, lane, &mut vals);
            k.emit(format!(
                "st.shared.v4.f32 [{sm_w_ptr}], {{{}, {}, {}, {}}};",
                vals[0], vals[1], vals[2], vals[3]
            ));
        }
        k.emit_label(&l_skip_wht);
        k.bar_sync();

        let tk = k.reg(PtxType::U32);
        let tk_end_raw = k.reg(PtxType::U32);
        let tk_end = k.reg(PtxType::U32);
        let sub_k = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {tk}, {cb_base}, 3;"));
        k.emit(format!("add.u32 {tk_end_raw}, {tk}, 32;"));
        k.emit(format!("min.u32 {tk_end}, {tk_end_raw}, {k_tiles};"));
        k.emit(format!("mov.u32 {sub_k}, 0;"));

        let l_klp = k.label("exl3m_klp");
        let l_kend = k.label("exl3m_kend");
        let p_k = k.reg(PtxType::Pred);
        k.emit_label(&l_klp);
        k.emit(format!("setp.ge.u32 {p_k}, {tk}, {tk_end};"));
        k.bra_if(p_k, &l_kend);

        let k_lo = k.reg(PtxType::U32);
        let k_hi = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {k_lo}, {sub_k}, {t4_x2};"));
        k.emit(format!("add.u32 {k_hi}, {k_lo}, 8;"));
        let xp_lo = k.reg(PtxType::U32);
        let xp_hi = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {xp_lo}, {k_lo}, 4, {smem};"));
        k.emit(format!("mad.lo.u32 {xp_hi}, {k_hi}, 4, {smem};"));
        let xl0 = k.reg(PtxType::F32);
        let xl1 = k.reg(PtxType::F32);
        let xh0 = k.reg(PtxType::F32);
        let xh1 = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.v2.f32 {{{xl0}, {xl1}}}, [{xp_lo}];"));
        k.emit(format!("ld.shared.v2.f32 {{{xh0}, {xh1}}}, [{xp_hi}];"));

        let tidx0 = k.reg(PtxType::U32);
        let toff0 = k.reg(PtxType::U64);
        let tptr0 = k.reg(PtxType::U64);
        k.emit(format!("mad.lo.u32 {tidx0}, {tk}, {n_tiles}, {tn0};"));
        k.emit(format!("mul.wide.u32 {toff0}, {tidx0}, 128;"));
        k.emit(format!("add.u64 {tptr0}, {trellis_e}, {toff0};"));

        let lp0 = k.addr_add_u32_elem(tptr0, lane, 4);
        let lp1 = k.reg(PtxType::U64);
        k.emit(format!("add.u64 {lp1}, {lp0}, 128;"));
        let b0 = k.reg(PtxType::U32);
        let b1 = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u32 {b0}, [{lp0}];"));
        k.emit(format!("ld.global.nc.u32 {b1}, [{lp1}];"));

        let [f00, f01, f10, f11] = emit_dq8_exl3_4bit(k, b0, lane, cb_id);
        let (w00, w01) = k.f16x2_to_f32_pair(f00);
        let (w02, w03) = k.f16x2_to_f32_pair(f01);
        let (w10, w11) = k.f16x2_to_f32_pair(f10);
        let (w12, w13) = k.f16x2_to_f32_pair(f11);
        k.emit(format!("fma.rn.f32 {acc00}, {w00}, {xl0}, {acc00};"));
        k.emit(format!("fma.rn.f32 {acc00}, {w01}, {xl1}, {acc00};"));
        k.emit(format!("fma.rn.f32 {acc00}, {w02}, {xh0}, {acc00};"));
        k.emit(format!("fma.rn.f32 {acc00}, {w03}, {xh1}, {acc00};"));
        k.emit(format!("fma.rn.f32 {acc01}, {w10}, {xl0}, {acc01};"));
        k.emit(format!("fma.rn.f32 {acc01}, {w11}, {xl1}, {acc01};"));
        k.emit(format!("fma.rn.f32 {acc01}, {w12}, {xh0}, {acc01};"));
        k.emit(format!("fma.rn.f32 {acc01}, {w13}, {xh1}, {acc01};"));

        let [g00, g01, g10, g11] = emit_dq8_exl3_4bit(k, b1, lane, cb_id);
        let (u00, u01) = k.f16x2_to_f32_pair(g00);
        let (u02, u03) = k.f16x2_to_f32_pair(g01);
        let (u10, u11) = k.f16x2_to_f32_pair(g10);
        let (u12, u13) = k.f16x2_to_f32_pair(g11);
        k.emit(format!("fma.rn.f32 {acc10}, {u00}, {xl0}, {acc10};"));
        k.emit(format!("fma.rn.f32 {acc10}, {u01}, {xl1}, {acc10};"));
        k.emit(format!("fma.rn.f32 {acc10}, {u02}, {xh0}, {acc10};"));
        k.emit(format!("fma.rn.f32 {acc10}, {u03}, {xh1}, {acc10};"));
        k.emit(format!("fma.rn.f32 {acc11}, {u10}, {xl0}, {acc11};"));
        k.emit(format!("fma.rn.f32 {acc11}, {u11}, {xl1}, {acc11};"));
        k.emit(format!("fma.rn.f32 {acc11}, {u12}, {xh0}, {acc11};"));
        k.emit(format!("fma.rn.f32 {acc11}, {u13}, {xh1}, {acc11};"));

        k.emit(format!("add.u32 {tk}, {tk}, 1;"));
        k.emit(format!("add.u32 {sub_k}, {sub_k}, 16;"));
        k.bra(&l_klp);
        k.emit_label(&l_kend);

        k.bar_sync();
        k.emit(format!("add.u32 {cb_base}, {cb_base}, 4;"));
        k.bra(&l_cblp);
    }
    k.emit_label(&l_cbend);

    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {t4}, 0;"));
    for (tn_loc, a0, a1) in [(tn_local0, acc00, acc01), (tn_local1, acc10, acc11)] {
        for mask in [1u32, 2] {
            let p0 = k.reg(PtxType::F32);
            let p1 = k.reg(PtxType::F32);
            k.emit(format!("shfl.sync.bfly.b32 {p0}, {a0}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("shfl.sync.bfly.b32 {p1}, {a1}, {mask}, 31, 0xffffffff;"));
            k.emit(format!("add.f32 {a0}, {a0}, {p0};"));
            k.emit(format!("add.f32 {a1}, {a1}, {p1};"));
        }
        let r_loc0 = k.reg(PtxType::U32);
        let r_loc1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {r_loc0}, {tn_loc}, 16, {g};"));
        k.emit(format!("add.u32 {r_loc1}, {r_loc0}, 8;"));
        let yp0 = k.reg(PtxType::U32);
        let yp1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {yp0}, {r_loc0}, 4, {y_smem};"));
        k.emit(format!("mad.lo.u32 {yp1}, {r_loc1}, 4, {y_smem};"));
        k.emit(format!("@{p_t0} st.shared.f32 [{yp0}], {a0};"));
        k.emit(format!("@{p_t0} st.shared.f32 [{yp1}], {a1};"));
    }
    k.bar_sync();
}

fn emit_wht128_svh_4x(
    k: &mut PtxKernel,
    lane: PtxReg,
    r_base: PtxReg,
    y_smem: PtxReg,
    svh_e: PtxReg,
) -> [PtxReg; 4] {
    let r_off = k.reg(PtxType::U32);
    let ysp = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_off}, {lane}, 2;"));
    k.emit(format!("mad.lo.u32 {ysp}, {r_off}, 4, {y_smem};"));
    let y0 = k.reg(PtxType::F32);
    let y1 = k.reg(PtxType::F32);
    let y2 = k.reg(PtxType::F32);
    let y3 = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.v4.f32 {{{y0}, {y1}, {y2}, {y3}}}, [{ysp}];"));
    let mut yv = [y0, y1, y2, y3];
    emit_warp_fwht128_4x(k, lane, &mut yv);

    let r_glob = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {r_glob}, {r_base}, {r_off};"));
    let sp = k.addr_add_u32_elem(svh_e, r_glob, 2);
    let sv0 = k.reg(PtxType::B32);
    let sv1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{sv0}, {sv1}}}, [{sp}];"));
    let (s0, s1) = k.f16x2_to_f32_pair(sv0);
    let (s2, s3) = k.f16x2_to_f32_pair(sv1);
    for (v, s) in yv.iter_mut().zip([s0, s1, s2, s3]) {
        k.emit(format!("mul.f32 {}, {}, {s};", *v, *v));
    }
    yv
}

fn emit_exl3_moe_act_4x(k: &mut PtxKernel, vals: &[PtxReg; 4], act_kind: PtxReg) {
    let p_silu = k.reg(PtxType::Pred);
    let p_gtanh = k.reg(PtxType::Pred);
    let l_gtanh = k.label("exl3_act_gtanh");
    let l_gexact = k.label("exl3_act_gexact");
    let l_done = k.label("exl3_act_done");

    k.emit(format!("setp.eq.u32 {p_silu}, {act_kind}, 0;"));
    k.bra_if_not(p_silu, &l_gtanh);
    {
        for &v in vals {
            let r = k.silu_f32(v);
            k.emit(format!("mov.f32 {v}, {r};"));
        }
        k.bra(&l_done);
    }
    k.emit_label(&l_gtanh);
    k.emit(format!("setp.eq.u32 {p_gtanh}, {act_kind}, 1;"));
    k.bra_if_not(p_gtanh, &l_gexact);
    {
        for &v in vals {
            let r = k.gelu_tanh_f32(v);
            k.emit(format!("mov.f32 {v}, {r};"));
        }
        k.bra(&l_done);
    }
    k.emit_label(&l_gexact);
    {
        for &v in vals {
            let r = k.gelu_exact_f32(v);
            k.emit(format!("mov.f32 {v}, {r};"));
        }
    }
    k.emit_label(&l_done);
}

/// Fused 4-bit EXL3 MoE gate+up+activation kernel for T=1 decode.
/// Supports all 3 codebooks (`cb_id`: 0=3inst, 1=mcg, 2=mul1) and activations
/// (`act_kind`: 0=SiLu, 1=GeLuTanh, 2=GeLu).
/// Grid: `(inter / 128, top_k, 1)`, Block: `(128, 1, 1)`, Static SMEM: `3072 B`.
fn emit_moe_up_act_exl3_t1(k: &mut PtxKernel) {
    let x_bf16 = k.param_u64("x_bf16");
    let topk_ids = k.param_u64("topk_ids");
    let gate_trellis = k.param_u64("gate_trellis");
    let gate_suh = k.param_u64("gate_suh");
    let gate_svh = k.param_u64("gate_svh");
    let up_trellis = k.param_u64("up_trellis");
    let up_suh = k.param_u64("up_suh");
    let up_svh = k.param_u64("up_svh");
    let moe_h_bf16 = k.param_u64("moe_h_bf16");
    let hidden = k.param_u32("hidden");
    let inter = k.param_u32("inter");
    let act_kind = k.param_u32("act_kind");
    let cb_id = k.param_u32("cb_id");

    k.set_maxntid(128);
    // 2048 B x_rot[512] + 512 B y_gate[128] + 512 B y_up[128] = 3072 B.
    let smem = k.static_smem_u32(3072);
    let y_gate_smem = k.reg(PtxType::U32);
    let y_up_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {y_gate_smem}, {smem}, 2048;"));
    k.emit(format!("add.u32 {y_up_smem}, {smem}, 2560;"));

    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let k_slot = k.ctaid_y();

    let r_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_base}, {cid_x}, 7;"));
    let l_done = k.label("exl3_up_t1_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {r_base}, {inter};"));
    k.bra_if(p_oob, &l_done);

    let ep = k.addr_add_u32_elem(topk_ids, k_slot, 4);
    let eid = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {eid}, [{ep}];"));

    let (gate_trellis_e, gate_suh_e, gate_svh_e) =
        emit_exl3_expert_ptrs(k, gate_trellis, gate_suh, gate_svh, eid, inter, hidden);
    let (up_trellis_e, up_suh_e, up_svh_e) =
        emit_exl3_expert_ptrs(k, up_trellis, up_suh, up_svh, eid, inter, hidden);

    emit_exl3_4bit_gemv_128rows_to_smem(
        k, x_bf16, gate_trellis_e, gate_suh_e, inter, hidden, cb_id, cid_x, wid, lane, smem,
        y_gate_smem,
    );
    emit_exl3_4bit_gemv_128rows_to_smem(
        k, x_bf16, up_trellis_e, up_suh_e, inter, hidden, cb_id, cid_x, wid, lane, smem,
        y_up_smem,
    );

    let p_w0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.bra_if_not(p_w0, &l_done);

    let yg = emit_wht128_svh_4x(k, lane, r_base, y_gate_smem, gate_svh_e);
    let yu = emit_wht128_svh_4x(k, lane, r_base, y_up_smem, up_svh_e);
    emit_exl3_moe_act_4x(k, &yg, act_kind);
    for i in 0..4 {
        k.emit(format!("mul.f32 {}, {}, {};", yg[i], yg[i], yu[i]));
    }
    let o0 = k.f32_pair_to_bf16x2(yg[0], yg[1]);
    let o1 = k.f32_pair_to_bf16x2(yg[2], yg[3]);

    let r_off = k.reg(PtxType::U32);
    let r_glob = k.reg(PtxType::U32);
    let row_el = k.reg(PtxType::U64);
    let rg64 = k.reg(PtxType::U64);
    let el = k.reg(PtxType::U64);
    let boff = k.reg(PtxType::U64);
    let out_p = k.reg(PtxType::U64);
    k.emit(format!("shl.b32 {r_off}, {lane}, 2;"));
    k.emit(format!("add.u32 {r_glob}, {r_base}, {r_off};"));
    k.emit(format!("mul.wide.u32 {row_el}, {k_slot}, {inter};"));
    k.emit(format!("cvt.u64.u32 {rg64}, {r_glob};"));
    k.emit(format!("add.u64 {el}, {row_el}, {rg64};"));
    k.emit(format!("shl.b64 {boff}, {el}, 1;"));
    k.emit(format!("add.u64 {out_p}, {moe_h_bf16}, {boff};"));
    k.emit(format!("st.global.v2.b32 [{out_p}], {{{o0}, {o1}}};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Fused 4-bit EXL3 MoE down-projection and weighted combine kernel for T=1 decode.
/// Writes F32 to `y_accum_f32[k_slot * hidden + r_glob]`.
/// Grid: `(hidden / 128, top_k, 1)`, Block: `(128, 1, 1)`, Static SMEM: `2560 B`.
fn emit_moe_down_combine_exl3_t1(k: &mut PtxKernel) {
    let moe_h_bf16 = k.param_u64("moe_h_bf16");
    let topk_ids = k.param_u64("topk_ids");
    let topk_weights = k.param_u64("topk_weights");
    let down_trellis = k.param_u64("down_trellis");
    let down_suh = k.param_u64("down_suh");
    let down_svh = k.param_u64("down_svh");
    let y_accum_f32 = k.param_u64("y_accum_f32");
    let hidden = k.param_u32("hidden");
    let inter = k.param_u32("inter");
    let cb_id = k.param_u32("cb_id");

    k.set_maxntid(128);
    // 2048 B x_rot[512] + 512 B y_inner[128] = 2560 B.
    let smem = k.static_smem_u32(2560);
    let y_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {y_smem}, {smem}, 2048;"));

    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let k_slot = k.ctaid_y();

    let r_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_base}, {cid_x}, 7;"));
    let l_done = k.label("exl3_dn_t1_done");
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {r_base}, {hidden};"));
    k.bra_if(p_oob, &l_done);

    let ep = k.addr_add_u32_elem(topk_ids, k_slot, 4);
    let wp = k.addr_add_u32_elem(topk_weights, k_slot, 4);
    let eid = k.reg(PtxType::U32);
    let rw = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.u32 {eid}, [{ep}];"));
    k.emit(format!("ld.global.nc.f32 {rw}, [{wp}];"));

    let h_el = k.reg(PtxType::U64);
    let h_boff = k.reg(PtxType::U64);
    let x_in = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {h_el}, {k_slot}, {inter};"));
    k.emit(format!("shl.b64 {h_boff}, {h_el}, 1;"));
    k.emit(format!("add.u64 {x_in}, {moe_h_bf16}, {h_boff};"));

    let (down_trellis_e, down_suh_e, down_svh_e) =
        emit_exl3_expert_ptrs(k, down_trellis, down_suh, down_svh, eid, hidden, inter);

    emit_exl3_4bit_gemv_128rows_to_smem(
        k, x_in, down_trellis_e, down_suh_e, hidden, inter, cb_id, cid_x, wid, lane, smem, y_smem,
    );

    let p_w0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.bra_if_not(p_w0, &l_done);

    let yv = emit_wht128_svh_4x(k, lane, r_base, y_smem, down_svh_e);
    for v in yv {
        k.emit(format!("mul.f32 {v}, {v}, {rw};"));
    }

    let r_off = k.reg(PtxType::U32);
    let r_glob = k.reg(PtxType::U32);
    let row_el = k.reg(PtxType::U64);
    let rg64 = k.reg(PtxType::U64);
    let el = k.reg(PtxType::U64);
    let boff = k.reg(PtxType::U64);
    let out_p = k.reg(PtxType::U64);
    k.emit(format!("shl.b32 {r_off}, {lane}, 2;"));
    k.emit(format!("add.u32 {r_glob}, {r_base}, {r_off};"));
    k.emit(format!("mul.wide.u32 {row_el}, {k_slot}, {hidden};"));
    k.emit(format!("cvt.u64.u32 {rg64}, {r_glob};"));
    k.emit(format!("add.u64 {el}, {row_el}, {rg64};"));
    k.emit(format!("shl.b64 {boff}, {el}, 2;"));
    k.emit(format!("add.u64 {out_p}, {y_accum_f32}, {boff};"));
    k.emit(format!(
        "st.global.v4.f32 [{out_p}], {{{}, {}, {}, {}}};",
        yv[0], yv[1], yv[2], yv[3]
    ));

    k.emit_label(&l_done);
    k.ret();
}

/// Fused 4-bit EXL3 MoE gate+up+activation kernel for deduplicated multi-token batches (`T <= 16`).
/// Matches `moe_up_act_bf16_dedup` layout: `moe_h_bf16[(u * 16 + t) * inter + r_glob]`.
/// Grid: `(inter / 128, max_unique, 1)`, Block: `(128, 1, 1)`, Static SMEM: `3072 B`.
fn emit_moe_up_act_exl3_dedup(k: &mut PtxKernel) {
    const T_STRIDE: u32 = 16;

    let x_bf16 = k.param_u64("x_bf16");
    let uniq_ids = k.param_u64("uniq_ids");
    let tok_mask = k.param_u64("tok_mask");
    let uniq_count = k.param_u64("uniq_count");
    let gate_trellis = k.param_u64("gate_trellis");
    let gate_suh = k.param_u64("gate_suh");
    let gate_svh = k.param_u64("gate_svh");
    let up_trellis = k.param_u64("up_trellis");
    let up_suh = k.param_u64("up_suh");
    let up_svh = k.param_u64("up_svh");
    let moe_h_bf16 = k.param_u64("moe_h_bf16");
    let t_count = k.param_u32("t_count");
    let hidden = k.param_u32("hidden");
    let inter = k.param_u32("inter");
    let act_kind = k.param_u32("act_kind");
    let cb_id = k.param_u32("cb_id");

    k.set_maxntid(128);
    let smem = k.static_smem_u32(3072);
    let y_gate_smem = k.reg(PtxType::U32);
    let y_up_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {y_gate_smem}, {smem}, 2048;"));
    k.emit(format!("add.u32 {y_up_smem}, {smem}, 2560;"));

    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let u = k.ctaid_y();

    let r_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_base}, {cid_x}, 7;"));
    let l_done = k.label("exl3_up_ded_done");
    let p_oob_r = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob_r}, {r_base}, {inter};"));
    k.bra_if(p_oob_r, &l_done);

    let uniq_cnt = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {uniq_cnt}, [{uniq_count}];"));
    let p_oob_u = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob_u}, {u}, {uniq_cnt};"));
    k.bra_if(p_oob_u, &l_done);

    let ep = k.addr_add_u32_elem(uniq_ids, u, 4);
    let mp = k.addr_add_u32_elem(tok_mask, u, 4);
    let eid = k.reg(PtxType::U32);
    let mask = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {eid}, [{ep}];"));
    k.emit(format!("ld.global.nc.u32 {mask}, [{mp}];"));
    let p_mask0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_mask0}, {mask}, 0;"));
    k.bra_if(p_mask0, &l_done);

    let (gate_trellis_e, gate_suh_e, gate_svh_e) =
        emit_exl3_expert_ptrs(k, gate_trellis, gate_suh, gate_svh, eid, inter, hidden);
    let (up_trellis_e, up_suh_e, up_svh_e) =
        emit_exl3_expert_ptrs(k, up_trellis, up_suh, up_svh, eid, inter, hidden);

    let p_w0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    let r_off = k.reg(PtxType::U32);
    let r_glob = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_off}, {lane}, 2;"));
    k.emit(format!("add.u32 {r_glob}, {r_base}, {r_off};"));

    let t = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t}, 0;"));
    let l_tlp = k.label("exl3_up_ded_tlp");
    let l_tend = k.label("exl3_up_ded_tend");
    let p_t = k.reg(PtxType::Pred);
    k.emit_label(&l_tlp);
    k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_count};"));
    k.bra_if(p_t, &l_tend);
    {
        let bit = k.reg(PtxType::U32);
        let p_skip = k.reg(PtxType::Pred);
        let l_tnext = k.label("exl3_up_ded_tnext");
        k.emit(format!("shr.b32 {bit}, {mask}, {t};"));
        k.emit(format!("and.b32 {bit}, {bit}, 1;"));
        k.emit(format!("setp.eq.u32 {p_skip}, {bit}, 0;"));
        k.bra_if(p_skip, &l_tnext);

        let x_el = k.reg(PtxType::U64);
        let x_boff = k.reg(PtxType::U64);
        let x_t = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {x_el}, {t}, {hidden};"));
        k.emit(format!("shl.b64 {x_boff}, {x_el}, 1;"));
        k.emit(format!("add.u64 {x_t}, {x_bf16}, {x_boff};"));

        emit_exl3_4bit_gemv_128rows_to_smem(
            k, x_t, gate_trellis_e, gate_suh_e, inter, hidden, cb_id, cid_x, wid, lane, smem,
            y_gate_smem,
        );
        emit_exl3_4bit_gemv_128rows_to_smem(
            k, x_t, up_trellis_e, up_suh_e, inter, hidden, cb_id, cid_x, wid, lane, smem,
            y_up_smem,
        );

        let l_after_w0 = k.label("exl3_up_ded_aw0");
        k.bra_if_not(p_w0, &l_after_w0);
        {
            let yg = emit_wht128_svh_4x(k, lane, r_base, y_gate_smem, gate_svh_e);
            let yu = emit_wht128_svh_4x(k, lane, r_base, y_up_smem, up_svh_e);
            emit_exl3_moe_act_4x(k, &yg, act_kind);
            for i in 0..4 {
                k.emit(format!("mul.f32 {}, {}, {};", yg[i], yg[i], yu[i]));
            }
            let o0 = k.f32_pair_to_bf16x2(yg[0], yg[1]);
            let o1 = k.f32_pair_to_bf16x2(yg[2], yg[3]);

            let o_row = k.reg(PtxType::U32);
            let row_el = k.reg(PtxType::U64);
            let rg64 = k.reg(PtxType::U64);
            let el = k.reg(PtxType::U64);
            let boff = k.reg(PtxType::U64);
            let out_p = k.reg(PtxType::U64);
            k.emit(format!("mad.lo.u32 {o_row}, {u}, {T_STRIDE}, {t};"));
            k.emit(format!("mul.wide.u32 {row_el}, {o_row}, {inter};"));
            k.emit(format!("cvt.u64.u32 {rg64}, {r_glob};"));
            k.emit(format!("add.u64 {el}, {row_el}, {rg64};"));
            k.emit(format!("shl.b64 {boff}, {el}, 1;"));
            k.emit(format!("add.u64 {out_p}, {moe_h_bf16}, {boff};"));
            k.emit(format!("st.global.v2.b32 [{out_p}], {{{o0}, {o1}}};"));
        }
        k.emit_label(&l_after_w0);
        k.bar_sync();

        k.emit_label(&l_tnext);
        k.emit(format!("add.u32 {t}, {t}, 1;"));
        k.bra(&l_tlp);
    }
    k.emit_label(&l_tend);

    k.emit_label(&l_done);
    k.ret();
}

/// Fused 4-bit EXL3 MoE down-projection and weighted combine for deduplicated batches (`T <= 16`).
/// Matches `moe_down_combine_bf16_dedup` layout: reads `moe_h_bf16[(u * 16 + t) * inter + ..]`,
/// `tok_weights[u * t_count + t]`, `tok_kslots[u * t_count + t]`, and stores F32 to
/// `y_accum_f32[(t * top_k + ks) * hidden + r_glob]`.
/// Grid: `(hidden / 128, max_unique, 1)`, Block: `(128, 1, 1)`, Static SMEM: `2560 B`.
fn emit_moe_down_combine_exl3_dedup(k: &mut PtxKernel) {
    const T_STRIDE: u32 = 16;

    let moe_h_bf16 = k.param_u64("moe_h_bf16");
    let uniq_ids = k.param_u64("uniq_ids");
    let tok_mask = k.param_u64("tok_mask");
    let tok_weights = k.param_u64("tok_weights");
    let tok_kslots = k.param_u64("tok_kslots");
    let uniq_count = k.param_u64("uniq_count");
    let down_trellis = k.param_u64("down_trellis");
    let down_suh = k.param_u64("down_suh");
    let down_svh = k.param_u64("down_svh");
    let y_accum_f32 = k.param_u64("y_accum_f32");
    let t_count = k.param_u32("t_count");
    let hidden = k.param_u32("hidden");
    let inter = k.param_u32("inter");
    let top_k = k.param_u32("top_k");
    let cb_id = k.param_u32("cb_id");

    k.set_maxntid(128);
    let smem = k.static_smem_u32(2560);
    let y_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {y_smem}, {smem}, 2048;"));

    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let u = k.ctaid_y();

    let r_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_base}, {cid_x}, 7;"));
    let l_done = k.label("exl3_dn_ded_done");
    let p_oob_r = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob_r}, {r_base}, {hidden};"));
    k.bra_if(p_oob_r, &l_done);

    let uniq_cnt = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {uniq_cnt}, [{uniq_count}];"));
    let p_oob_u = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob_u}, {u}, {uniq_cnt};"));
    k.bra_if(p_oob_u, &l_done);

    let ep = k.addr_add_u32_elem(uniq_ids, u, 4);
    let mp = k.addr_add_u32_elem(tok_mask, u, 4);
    let eid = k.reg(PtxType::U32);
    let mask = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {eid}, [{ep}];"));
    k.emit(format!("ld.global.nc.u32 {mask}, [{mp}];"));
    let p_mask0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_mask0}, {mask}, 0;"));
    k.bra_if(p_mask0, &l_done);

    let (down_trellis_e, down_suh_e, down_svh_e) =
        emit_exl3_expert_ptrs(k, down_trellis, down_suh, down_svh, eid, hidden, inter);

    let p_w0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    let r_off = k.reg(PtxType::U32);
    let r_glob = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_off}, {lane}, 2;"));
    k.emit(format!("add.u32 {r_glob}, {r_base}, {r_off};"));

    let t = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t}, 0;"));
    let l_tlp = k.label("exl3_dn_ded_tlp");
    let l_tend = k.label("exl3_dn_ded_tend");
    let p_t = k.reg(PtxType::Pred);
    k.emit_label(&l_tlp);
    k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_count};"));
    k.bra_if(p_t, &l_tend);
    {
        let bit = k.reg(PtxType::U32);
        let p_skip = k.reg(PtxType::Pred);
        let l_tnext = k.label("exl3_dn_ded_tnext");
        k.emit(format!("shr.b32 {bit}, {mask}, {t};"));
        k.emit(format!("and.b32 {bit}, {bit}, 1;"));
        k.emit(format!("setp.eq.u32 {p_skip}, {bit}, 0;"));
        k.bra_if(p_skip, &l_tnext);

        let h_row = k.reg(PtxType::U32);
        let h_el = k.reg(PtxType::U64);
        let h_boff = k.reg(PtxType::U64);
        let x_in = k.reg(PtxType::U64);
        k.emit(format!("mad.lo.u32 {h_row}, {u}, {T_STRIDE}, {t};"));
        k.emit(format!("mul.wide.u32 {h_el}, {h_row}, {inter};"));
        k.emit(format!("shl.b64 {h_boff}, {h_el}, 1;"));
        k.emit(format!("add.u64 {x_in}, {moe_h_bf16}, {h_boff};"));

        emit_exl3_4bit_gemv_128rows_to_smem(
            k, x_in, down_trellis_e, down_suh_e, hidden, inter, cb_id, cid_x, wid, lane, smem,
            y_smem,
        );

        let l_after_w0 = k.label("exl3_dn_ded_aw0");
        k.bra_if_not(p_w0, &l_after_w0);
        {
            let yv = emit_wht128_svh_4x(k, lane, r_base, y_smem, down_svh_e);
            let w_idx = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {w_idx}, {u}, {t_count}, {t};"));
            let wp = k.addr_add_u32_elem(tok_weights, w_idx, 4);
            let kp = k.addr_add_u32_elem(tok_kslots, w_idx, 4);
            let rw = k.reg(PtxType::F32);
            let ks = k.reg(PtxType::U32);
            k.emit(format!("ld.global.nc.f32 {rw}, [{wp}];"));
            k.emit(format!("ld.global.nc.u32 {ks}, [{kp}];"));
            for v in yv {
                k.emit(format!("mul.f32 {v}, {v}, {rw};"));
            }

            let y_slot = k.reg(PtxType::U32);
            let row_el = k.reg(PtxType::U64);
            let rg64 = k.reg(PtxType::U64);
            let el = k.reg(PtxType::U64);
            let boff = k.reg(PtxType::U64);
            let out_p = k.reg(PtxType::U64);
            k.emit(format!("mad.lo.u32 {y_slot}, {t}, {top_k}, {ks};"));
            k.emit(format!("mul.wide.u32 {row_el}, {y_slot}, {hidden};"));
            k.emit(format!("cvt.u64.u32 {rg64}, {r_glob};"));
            k.emit(format!("add.u64 {el}, {row_el}, {rg64};"));
            k.emit(format!("shl.b64 {boff}, {el}, 2;"));
            k.emit(format!("add.u64 {out_p}, {y_accum_f32}, {boff};"));
            k.emit(format!(
                "st.global.v4.f32 [{out_p}], {{{}, {}, {}, {}}};",
                yv[0], yv[1], yv[2], yv[3]
            ));
        }
        k.emit_label(&l_after_w0);
        k.bar_sync();

        k.emit_label(&l_tnext);
        k.emit(format!("add.u32 {t}, {t}, 1;"));
        k.bra(&l_tlp);
    }
    k.emit_label(&l_tend);

    k.emit_label(&l_done);
    k.ret();
}

/// Separate monomorphic MT=8 weight-reusing EXL3 micro-GEMM (`x_bf16[t_count, cols]` ->
/// `y_bf16[t_count, rows]`). Reads each EXL3 trellis weight tile ONCE per 8-token tile via
/// `L2::evict_first` streaming, fuses `suh + WHT-128` input and `WHT-128 + svh` output in
/// 4096 B static SMEM, and enforces fixed-K deterministic reduction order (`tk = 0..k_tiles`).
/// Grid: `(rows / 128, ceil(t_count / 8), 1)`, Block: `128`, Static SMEM: `4096 B`.
fn emit_gemm_exl3_mt8_bf16(k: &mut PtxKernel) {
    let x_bf16 = k.param_u64("x_bf16");
    let trellis = k.param_u64("trellis");
    let suh_f16 = k.param_u64("suh_f16");
    let svh_f16 = k.param_u64("svh_f16");
    let y_bf16 = k.param_u64("y_bf16");
    let t_count = k.param_u32("t_count");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");
    let k_bits = k.param_u32("k_bits");
    let cb_id = k.param_u32("cb_id");

    k.set_maxntid(128);
    let smem = k.static_smem_u32(4096);
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();

    let r_base = k.reg(PtxType::U32);
    let t0 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_base}, {cid_x}, 7;"));
    k.emit(format!("shl.b32 {t0}, {cid_y}, 3;"));
    let l_done = k.label("exl3_mt8_done");
    let p_oob_r = k.reg(PtxType::Pred);
    let p_oob_t = k.reg(PtxType::Pred);
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob_r}, {r_base}, {rows};"));
    k.emit(format!("setp.ge.u32 {p_oob_t}, {t0}, {t_count};"));
    k.emit(format!("or.pred {p_oob}, {p_oob_r}, {p_oob_t};"));
    k.bra_if(p_oob, &l_done);
    k.pdl_wait();

    let n_tiles = k.reg(PtxType::U32);
    let c_blks = k.reg(PtxType::U32);
    let tile_bytes = k.reg(PtxType::U32);
    let tile_bytes64 = k.reg(PtxType::U64);
    k.emit(format!("shr.u32 {n_tiles}, {rows}, 4;"));
    k.emit(format!("shr.u32 {c_blks}, {cols}, 7;"));
    k.emit(format!("shl.b32 {tile_bytes}, {k_bits}, 5;"));
    k.emit(format!("cvt.u64.u32 {tile_bytes64}, {tile_bytes};"));

    let g = k.reg(PtxType::U32);
    let t4 = k.reg(PtxType::U32);
    let t4_x2 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {g}, {lane}, 2;"));
    k.emit(format!("and.b32 {t4}, {lane}, 3;"));
    k.emit(format!("shl.b32 {t4_x2}, {t4}, 1;"));

    let tn_local0 = k.reg(PtxType::U32);
    let tn_local1 = k.reg(PtxType::U32);
    let tn0 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {tn_local0}, {wid}, 1;"));
    k.emit(format!("add.u32 {tn_local1}, {tn_local0}, 1;"));
    k.emit(format!("mad.lo.u32 {tn0}, {cid_x}, 8, {tn_local0};"));

    let mut acc00 = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
    let mut acc01 = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
    let mut acc10 = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
    let mut acc11 = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
    for m in 0..8usize {
        acc00[m] = k.reg(PtxType::F32);
        acc01[m] = k.reg(PtxType::F32);
        acc10[m] = k.reg(PtxType::F32);
        acc11[m] = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {}, 0f00000000;", acc00[m]));
        k.emit(format!("mov.f32 {}, 0f00000000;", acc01[m]));
        k.emit(format!("mov.f32 {}, 0f00000000;", acc10[m]));
        k.emit(format!("mov.f32 {}, 0f00000000;", acc11[m]));
    }

    let p_k4 = k.reg(PtxType::Pred);
    let p_k6 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_k4}, {k_bits}, 4;"));
    k.emit(format!("setp.eq.u32 {p_k6}, {k_bits}, 6;"));

    let cb = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {cb}, 0;"));
    let l_cblp = k.label("exl3_mt8_cblp");
    let l_cbend = k.label("exl3_mt8_cbend");
    let p_cb = k.reg(PtxType::Pred);
    k.emit_label(&l_cblp);
    k.emit(format!("setp.ge.u32 {p_cb}, {cb}, {c_blks};"));
    k.bra_if(p_cb, &l_cbend);
    {
        let c_base = k.reg(PtxType::U32);
        let c_off = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {c_base}, {cb}, 7;"));
        k.emit(format!("mad.lo.u32 {c_off}, {lane}, 4, {c_base};"));

        let sp = k.addr_add_u32_elem(suh_f16, c_off, 2);
        let sv0 = k.reg(PtxType::B32);
        let sv1 = k.reg(PtxType::B32);
        k.emit(format!("ld.global.nc.v2.b32 {{{sv0}, {sv1}}}, [{sp}];"));
        let (sf0, sf1) = k.f16x2_to_f32_pair(sv0);
        let (sf2, sf3) = k.f16x2_to_f32_pair(sv1);

        for m_step in [0u32, 4u32] {
            let m = k.reg(PtxType::U32);
            let t_idx = k.reg(PtxType::U32);
            let p_tok = k.reg(PtxType::Pred);
            let l_tok_zero = k.label(&format!("exl3_mt8_tz_{m_step}"));
            let l_tok_st = k.label(&format!("exl3_mt8_ts_{m_step}"));
            k.emit(format!("add.u32 {m}, {wid}, {m_step};"));
            k.emit(format!("add.u32 {t_idx}, {t0}, {m};"));
            k.emit(format!("setp.lt.u32 {p_tok}, {t_idx}, {t_count};"));

            let out_v = k.reg_array(PtxType::F32, 4);
            k.bra_if_not(p_tok, &l_tok_zero);
            {
                let x_el = k.reg(PtxType::U64);
                let c64 = k.reg(PtxType::U64);
                let x_tot = k.reg(PtxType::U64);
                let x_boff = k.reg(PtxType::U64);
                let xp = k.reg(PtxType::U64);
                k.emit(format!("mul.wide.u32 {x_el}, {t_idx}, {cols};"));
                k.emit(format!("cvt.u64.u32 {c64}, {c_off};"));
                k.emit(format!("add.u64 {x_tot}, {x_el}, {c64};"));
                k.emit(format!("shl.b64 {x_boff}, {x_tot}, 1;"));
                k.emit(format!("add.u64 {xp}, {x_bf16}, {x_boff};"));
                let xv0 = k.reg(PtxType::B32);
                let xv1 = k.reg(PtxType::B32);
                k.emit(format!("ld.global.nc.v2.b32 {{{xv0}, {xv1}}}, [{xp}];"));
                let (xf0, xf1) = k.bf16x2_to_f32_pair(xv0);
                let (xf2, xf3) = k.bf16x2_to_f32_pair(xv1);
                let mut vals = [xf0, xf1, xf2, xf3];
                for (v, s) in vals.iter_mut().zip([sf0, sf1, sf2, sf3]) {
                    k.emit(format!("mul.f32 {}, {}, {s};", *v, *v));
                }
                emit_warp_fwht128_4x(k, lane, &mut vals);
                for c in 0..4usize {
                    k.emit(format!("mov.f32 {}, {};", out_v[c], vals[c]));
                }
                k.bra(&l_tok_st);
            }
            k.emit_label(&l_tok_zero);
            {
                for &out_reg in &out_v {
                    k.emit(format!("mov.f32 {out_reg}, 0f00000000;"));
                }
            }
            k.emit_label(&l_tok_st);
            for c in 0..4u32 {
                let k_in = k.reg(PtxType::U32);
                let sm_el = k.reg(PtxType::U32);
                let sm_p = k.reg(PtxType::U32);
                k.emit(format!("mad.lo.u32 {k_in}, {lane}, 4, {c};"));
                k.emit(format!("mad.lo.u32 {sm_el}, {k_in}, 8, {m};"));
                k.emit(format!("mad.lo.u32 {sm_p}, {sm_el}, 4, {smem};"));
                k.emit(format!("st.shared.f32 [{sm_p}], {};", out_v[c as usize]));
            }
        }
        k.bar_sync();

        let tk_base = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {tk_base}, {cb}, 3;"));
        let sub_tk = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {sub_tk}, 0;"));
        let l_klp = k.label("exl3_mt8_klp");
        let l_kend = k.label("exl3_mt8_kend");
        let p_k = k.reg(PtxType::Pred);
        k.emit_label(&l_klp);
        k.emit(format!("setp.ge.u32 {p_k}, {sub_tk}, 8;"));
        k.bra_if(p_k, &l_kend);

        let tk = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {tk}, {tk_base}, {sub_tk};"));

        let tidx0 = k.reg(PtxType::U32);
        let toff0 = k.reg(PtxType::U64);
        let tptr0 = k.reg(PtxType::U64);
        let tptr1 = k.reg(PtxType::U64);
        k.emit(format!("mad.lo.u32 {tidx0}, {tk}, {n_tiles}, {tn0};"));
        k.emit(format!("mul.wide.u32 {toff0}, {tidx0}, {tile_bytes};"));
        k.emit(format!("add.u64 {tptr0}, {trellis}, {toff0};"));
        k.emit(format!("add.u64 {tptr1}, {tptr0}, {tile_bytes64};"));

        let f00 = k.reg(PtxType::B32);
        let f01 = k.reg(PtxType::B32);
        let f10 = k.reg(PtxType::B32);
        let f11 = k.reg(PtxType::B32);
        let g00 = k.reg(PtxType::B32);
        let g01 = k.reg(PtxType::B32);
        let g10 = k.reg(PtxType::B32);
        let g11 = k.reg(PtxType::B32);
        let l_not_k4 = k.label("exl3_mt8_nk4");
        let l_kgen = k.label("exl3_mt8_kgen");
        let l_dq_done = k.label("exl3_mt8_dq_dn");
        k.bra_if_not(p_k4, &l_not_k4);
        {
            let lp0 = k.addr_add_u32_elem(tptr0, lane, 4);
            let lp1 = k.addr_add_u32_elem(tptr1, lane, 4);
            let b0 = k.ld_global_nc_evict_first_u32(lp0, pol);
            let b1 = k.ld_global_nc_evict_first_u32(lp1, pol);
            let [a0, a1, a2, a3] = emit_dq8_exl3_4bit(k, b0, lane, cb_id);
            let [c0, c1, c2, c3] = emit_dq8_exl3_4bit(k, b1, lane, cb_id);
            k.emit(format!("mov.b32 {f00}, {a0};"));
            k.emit(format!("mov.b32 {f01}, {a1};"));
            k.emit(format!("mov.b32 {f10}, {a2};"));
            k.emit(format!("mov.b32 {f11}, {a3};"));
            k.emit(format!("mov.b32 {g00}, {c0};"));
            k.emit(format!("mov.b32 {g01}, {c1};"));
            k.emit(format!("mov.b32 {g10}, {c2};"));
            k.emit(format!("mov.b32 {g11}, {c3};"));
            k.bra(&l_dq_done);
        }
        k.emit_label(&l_not_k4);
        k.bra_if_not(p_k6, &l_kgen);
        {
            let [a0, a1, a2, a3] = emit_dq8_exl3_6bit(k, tptr0, lane, cb_id);
            let [c0, c1, c2, c3] = emit_dq8_exl3_6bit(k, tptr1, lane, cb_id);
            k.emit(format!("mov.b32 {f00}, {a0};"));
            k.emit(format!("mov.b32 {f01}, {a1};"));
            k.emit(format!("mov.b32 {f10}, {a2};"));
            k.emit(format!("mov.b32 {f11}, {a3};"));
            k.emit(format!("mov.b32 {g00}, {c0};"));
            k.emit(format!("mov.b32 {g01}, {c1};"));
            k.emit(format!("mov.b32 {g10}, {c2};"));
            k.emit(format!("mov.b32 {g11}, {c3};"));
            k.bra(&l_dq_done);
        }
        k.emit_label(&l_kgen);
        {
            let [a0, a1, a2, a3] = emit_dq8_exl3_kbit(k, tptr0, lane, k_bits, cb_id);
            let [c0, c1, c2, c3] = emit_dq8_exl3_kbit(k, tptr1, lane, k_bits, cb_id);
            k.emit(format!("mov.b32 {f00}, {a0};"));
            k.emit(format!("mov.b32 {f01}, {a1};"));
            k.emit(format!("mov.b32 {f10}, {a2};"));
            k.emit(format!("mov.b32 {f11}, {a3};"));
            k.emit(format!("mov.b32 {g00}, {c0};"));
            k.emit(format!("mov.b32 {g01}, {c1};"));
            k.emit(format!("mov.b32 {g10}, {c2};"));
            k.emit(format!("mov.b32 {g11}, {c3};"));
        }
        k.emit_label(&l_dq_done);

        let (w00, w01) = k.f16x2_to_f32_pair(f00);
        let (w02, w03) = k.f16x2_to_f32_pair(f01);
        let (w10, w11) = k.f16x2_to_f32_pair(f10);
        let (w12, w13) = k.f16x2_to_f32_pair(f11);
        let (u00, u01) = k.f16x2_to_f32_pair(g00);
        let (u02, u03) = k.f16x2_to_f32_pair(g01);
        let (u10, u11) = k.f16x2_to_f32_pair(g10);
        let (u12, u13) = k.f16x2_to_f32_pair(g11);

        let k_sub_base = k.reg(PtxType::U32);
        let k_lo = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {k_sub_base}, {sub_tk}, 4;"));
        k.emit(format!("add.u32 {k_lo}, {k_sub_base}, {t4_x2};"));

        let k_offsets = [0u32, 1u32, 8u32, 9u32];
        let w_tile0 = [(w00, w10), (w01, w11), (w02, w12), (w03, w13)];
        let w_tile1 = [(u00, u10), (u01, u11), (u02, u12), (u03, u13)];

        for step in 0..4usize {
            let k_cur = k.reg(PtxType::U32);
            let xp_base = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {k_cur}, {k_lo}, {};", k_offsets[step]));
            k.emit(format!("mad.lo.u32 {xp_base}, {k_cur}, 32, {smem};"));
            let xm = k.reg_array(PtxType::F32, 8);
            k.emit(format!(
                "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{xp_base}];",
                xm[0], xm[1], xm[2], xm[3]
            ));
            k.emit(format!(
                "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{xp_base}+16];",
                xm[4], xm[5], xm[6], xm[7]
            ));
            let (wt0_r0, wt0_r1) = w_tile0[step];
            let (wt1_r0, wt1_r1) = w_tile1[step];
            for m in 0..8usize {
                k.emit(format!("fma.rn.f32 {}, {wt0_r0}, {}, {};", acc00[m], xm[m], acc00[m]));
                k.emit(format!("fma.rn.f32 {}, {wt0_r1}, {}, {};", acc01[m], xm[m], acc01[m]));
                k.emit(format!("fma.rn.f32 {}, {wt1_r0}, {}, {};", acc10[m], xm[m], acc10[m]));
                k.emit(format!("fma.rn.f32 {}, {wt1_r1}, {}, {};", acc11[m], xm[m], acc11[m]));
            }
        }

        k.emit(format!("add.u32 {sub_tk}, {sub_tk}, 1;"));
        k.bra(&l_klp);
        k.emit_label(&l_kend);

        k.bar_sync();
        k.emit(format!("add.u32 {cb}, {cb}, 1;"));
        k.bra(&l_cblp);
    }
    k.emit_label(&l_cbend);

    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {t4}, 0;"));
    let r_loc0 = k.reg(PtxType::U32);
    let r_loc1 = k.reg(PtxType::U32);
    let r_loc2 = k.reg(PtxType::U32);
    let r_loc3 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {r_loc0}, {tn_local0}, 16, {g};"));
    k.emit(format!("add.u32 {r_loc1}, {r_loc0}, 8;"));
    k.emit(format!("mad.lo.u32 {r_loc2}, {tn_local1}, 16, {g};"));
    k.emit(format!("add.u32 {r_loc3}, {r_loc2}, 8;"));

    for m in 0..8usize {
        for mask in [1u32, 2] {
            for acc in [&acc00[m], &acc01[m], &acc10[m], &acc11[m]] {
                let peer = k.reg(PtxType::F32);
                k.emit(format!("shfl.sync.bfly.b32 {peer}, {acc}, {mask}, 31, 0xffffffff;"));
                k.emit(format!("add.f32 {acc}, {acc}, {peer};"));
            }
        }
        let m_off = (m as u32) * 128;
        for (r_loc, acc) in [
            (r_loc0, acc00[m]),
            (r_loc1, acc01[m]),
            (r_loc2, acc10[m]),
            (r_loc3, acc11[m]),
        ] {
            let el = k.reg(PtxType::U32);
            let yp = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {el}, {r_loc}, {m_off};"));
            k.emit(format!("mad.lo.u32 {yp}, {el}, 4, {smem};"));
            k.emit(format!("@{p_t0} st.shared.f32 [{yp}], {acc};"));
        }
    }
    k.bar_sync();

    let r_off = k.reg(PtxType::U32);
    let r_glob = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r_off}, {lane}, 2;"));
    k.emit(format!("add.u32 {r_glob}, {r_base}, {r_off};"));
    let sp = k.addr_add_u32_elem(svh_f16, r_glob, 2);
    let sv0 = k.reg(PtxType::B32);
    let sv1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{sv0}, {sv1}}}, [{sp}];"));
    let (s0, s1) = k.f16x2_to_f32_pair(sv0);
    let (s2, s3) = k.f16x2_to_f32_pair(sv1);

    for m_step in [0u32, 4u32] {
        let m = k.reg(PtxType::U32);
        let t_idx = k.reg(PtxType::U32);
        let p_tok = k.reg(PtxType::Pred);
        let l_skip = k.label(&format!("exl3_mt8_out_sk_{m_step}"));
        k.emit(format!("add.u32 {m}, {wid}, {m_step};"));
        k.emit(format!("add.u32 {t_idx}, {t0}, {m};"));
        k.emit(format!("setp.lt.u32 {p_tok}, {t_idx}, {t_count};"));
        k.bra_if_not(p_tok, &l_skip);
        {
            let m_el = k.reg(PtxType::U32);
            let ysp = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {m_el}, {m}, 128, {r_off};"));
            k.emit(format!("mad.lo.u32 {ysp}, {m_el}, 4, {smem};"));
            let y0 = k.reg(PtxType::F32);
            let y1 = k.reg(PtxType::F32);
            let y2 = k.reg(PtxType::F32);
            let y3 = k.reg(PtxType::F32);
            k.emit(format!("ld.shared.v4.f32 {{{y0}, {y1}, {y2}, {y3}}}, [{ysp}];"));
            let mut yv = [y0, y1, y2, y3];
            emit_warp_fwht128_4x(k, lane, &mut yv);
            for (v, s) in yv.iter_mut().zip([s0, s1, s2, s3]) {
                k.emit(format!("mul.f32 {}, {}, {s};", *v, *v));
            }
            let o0 = k.f32_pair_to_bf16x2(yv[0], yv[1]);
            let o1 = k.f32_pair_to_bf16x2(yv[2], yv[3]);
            let y_row_el = k.reg(PtxType::U64);
            let rg64 = k.reg(PtxType::U64);
            let el = k.reg(PtxType::U64);
            let boff = k.reg(PtxType::U64);
            let yp = k.reg(PtxType::U64);
            k.emit(format!("mul.wide.u32 {y_row_el}, {t_idx}, {rows};"));
            k.emit(format!("cvt.u64.u32 {rg64}, {r_glob};"));
            k.emit(format!("add.u64 {el}, {y_row_el}, {rg64};"));
            k.emit(format!("shl.b64 {boff}, {el}, 1;"));
            k.emit(format!("add.u64 {yp}, {y_bf16}, {boff};"));
            k.emit(format!("st.global.v2.b32 [{yp}], {{{o0}, {o1}}};"));
        }
        k.emit_label(&l_skip);
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

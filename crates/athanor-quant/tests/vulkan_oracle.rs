use athanor_ir::quant::WeightFormat;
use athanor_quant::blocks::{BlockIq4Nl, KVALUES_IQ4NL, QuantFormat, dequantize_iq4_nl, dequantize_tensor_to_f32};
use athanor_quant::vulkan_driver::{
    SPIRV_GENERATOR_ATHANOR, SPIRV_MAGIC, SPIRV_VERSION_1_6, SPV_OP_COOP_MATRIX_LOAD_KHR,
    SPV_OP_COOP_MATRIX_MUL_ADD_KHR, SPV_OP_COOP_MATRIX_STORE_KHR, SPV_OP_SDOT_KHR,
    SPV_OP_TYPE_COOP_MATRIX_KHR, VulkanContext, emit_gemm_coopmat_f16_spirv,
    emit_gemv_q8_0_dp4a_spirv, emit_vec_add_f32_spirv, probe_vulkan_device, spv_cap,
    validate_spirv_module, vulkan_device_count,
};

fn contains_opcode(words: &[u32], target_op: u16) -> bool {
    let mut pos = 5usize;
    while pos < words.len() {
        let head = words[pos];
        let wc = (head >> 16) as usize;
        let op = (head & 0xFFFF) as u16;
        if op == target_op {
            return true;
        }
        pos += wc.max(1);
    }
    false
}

#[test]
fn oracle_spirv_emitter_headers_capabilities_and_ssa_bounds() {
    // 1. vec_add_f32 SPIR-V module.
    let add_spv = emit_vec_add_f32_spirv(64);
    assert_eq!(add_spv[0], SPIRV_MAGIC);
    assert_eq!(add_spv[1], SPIRV_VERSION_1_6);
    assert_eq!(add_spv[2], SPIRV_GENERATOR_ATHANOR);
    assert_eq!(add_spv[4], 0);
    let add_sum = validate_spirv_module(&add_spv).unwrap();
    assert_eq!(add_sum.entry_points, 1);
    assert_eq!(add_sum.function_count, 1);
    assert!(add_sum.capabilities.contains(&spv_cap::SHADER));
    assert!(add_sum.bound > 10);

    // 2. gemv_q8_0_dp4a SPIR-V module (Int8, Float16, BDA, DotProductKHR + OpSDotKHR).
    let dp4a_spv = emit_gemv_q8_0_dp4a_spirv(128);
    assert_eq!(dp4a_spv[0], SPIRV_MAGIC);
    let dp4a_sum = validate_spirv_module(&dp4a_spv).unwrap();
    assert_eq!(dp4a_sum.entry_points, 1);
    assert_eq!(dp4a_sum.function_count, 1);
    for cap in [
        spv_cap::SHADER,
        spv_cap::INT8,
        spv_cap::FLOAT16,
        spv_cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES,
        spv_cap::DOT_PRODUCT_KHR,
        spv_cap::DOT_PRODUCT_INPUT_4X8BIT_PACKED_KHR,
    ] {
        assert!(
            dp4a_sum.capabilities.contains(&cap),
            "missing capability {cap} in gemv_q8_0_dp4a"
        );
    }
    assert!(contains_opcode(&dp4a_spv, SPV_OP_SDOT_KHR));

    // 3. gemm_coopmat_f16 SPIR-V module (CooperativeMatrixKHR + load/muladd/store).
    let cm_spv = emit_gemm_coopmat_f16_spirv(16, 16, 16);
    assert_eq!(cm_spv[0], SPIRV_MAGIC);
    let cm_sum = validate_spirv_module(&cm_spv).unwrap();
    assert_eq!(cm_sum.entry_points, 1);
    assert_eq!(cm_sum.function_count, 1);
    assert!(cm_sum.capabilities.contains(&spv_cap::COOPERATIVE_MATRIX_KHR));
    assert!(cm_sum.capabilities.contains(&spv_cap::FLOAT16));
    assert!(cm_sum.capabilities.contains(&spv_cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES));
    assert!(contains_opcode(&cm_spv, SPV_OP_TYPE_COOP_MATRIX_KHR));
    assert!(contains_opcode(&cm_spv, SPV_OP_COOP_MATRIX_LOAD_KHR));
    assert!(contains_opcode(&cm_spv, SPV_OP_COOP_MATRIX_MUL_ADD_KHR));
    assert!(contains_opcode(&cm_spv, SPV_OP_COOP_MATRIX_STORE_KHR));

    // Validator rejects corrupted magic or truncated instruction.
    let mut bad_magic = add_spv.clone();
    bad_magic[0] = 0xDEAD_BEEF;
    assert!(validate_spirv_module(&bad_magic).is_err());
    assert!(validate_spirv_module(&add_spv[..4]).is_err());
}

#[test]
fn oracle_vulkan_runtime_probe_and_optional_execution() {
    let count = vulkan_device_count();
    if count == 0 {
        assert!(probe_vulkan_device(0).is_err());
        assert!(VulkanContext::new(0).is_err());
        return;
    }

    let info = probe_vulkan_device(0).unwrap();
    assert!(!info.name.is_empty());
    assert!(probe_vulkan_device(count + 10).is_err());

    let ctx = VulkanContext::new(0).unwrap();
    let n = 256usize;
    let a_vals: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let b_vals: Vec<f32> = (0..n).map(|i| (n - i) as f32 * 0.25).collect();

    let buf_a = ctx.alloc_buffer(n * 4, true).unwrap();
    let buf_b = ctx.alloc_buffer(n * 4, true).unwrap();
    let buf_out = ctx.alloc_buffer(n * 4, true).unwrap();
    buf_a.write_bytes(bytemuck::cast_slice(&a_vals)).unwrap();
    buf_b.write_bytes(bytemuck::cast_slice(&b_vals)).unwrap();

    let spv = emit_vec_add_f32_spirv(64);
    let pipe = ctx
        .create_compute_pipeline(&spv, "vec_add_f32", 3, 4)
        .unwrap();
    let n_u32 = n as u32;
    ctx.dispatch_compute(
        &pipe,
        &[&buf_a, &buf_b, &buf_out],
        &n_u32.to_le_bytes(),
        [(n as u32).div_ceil(64), 1, 1],
    )
    .unwrap();

    let mut out_bytes = vec![0u8; n * 4];
    buf_out.read_bytes(&mut out_bytes).unwrap();
    let out_f32: &[f32] = bytemuck::cast_slice(&out_bytes);
    for i in 0..n {
        let exp = a_vals[i] + b_vals[i];
        assert!(
            (out_f32[i] - exp).abs() < 1e-5,
            "idx {i}: got {} expected {exp}",
            out_f32[i]
        );
    }
}

#[test]
fn oracle_block_iq4_nl_dequant_parity() {
    let mut qs = [0u8; 16];
    for (j, slot) in qs.iter_mut().enumerate() {
        *slot = ((j as u8) & 0x0F) | ((((15 - j) as u8) & 0x0F) << 4);
    }
    let blk = BlockIq4Nl {
        d: half::f16::from_f32(0.5).to_bits(),
        qs,
    };
    assert_eq!(core::mem::size_of::<BlockIq4Nl>(), 18);
    assert_eq!(BlockIq4Nl::BLOCK_ELEMS, 32);

    let mut out = [0.0f32; 32];
    dequantize_iq4_nl(&[blk], &mut out).unwrap();
    for j in 0..16 {
        assert!((out[j] - 0.5 * (KVALUES_IQ4NL[j] as f32)).abs() < 1e-6);
        assert!((out[j + 16] - 0.5 * (KVALUES_IQ4NL[15 - j] as f32)).abs() < 1e-6);
    }

    let raw = bytemuck::bytes_of(&blk);
    let tensor = dequantize_tensor_to_f32(WeightFormat::Iq4Nl, raw, &[1, 32]).unwrap();
    assert_eq!(tensor, out);
}

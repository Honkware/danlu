pub mod blocks;
pub mod checkpoint;
pub mod cuda_driver;
pub mod kv_codec;
pub mod matmul;
pub mod metal_driver;
pub mod msl;
pub mod ple;
pub mod ptx;
pub mod tokenizer;
pub mod tq;
pub mod vocab_trim;
pub mod vulkan_driver;

pub use blocks::{
    BlockIq4Ks, BlockIq4KsR4, BlockIq4Nl, BlockIq4Xs, BlockNvfp4Gguf, BlockQ4_0, BlockQ4K,
    BlockQ4KR4, BlockQ5_0, BlockQ5K, BlockQ6K, BlockQ8_0, BlockQ8K, Exl3Trellis, KVALUES_IQ4NL,
    KVALUES_MXFP4, Nvfp4RowMajor, QuantFormat, UE4M3_LUT, decode_ue4m3, dequantize_iq4_nl,
    dequantize_tensor_to_f32, encode_ue4m3, exl3_mul1_codebook, had_128_inplace, repack_iq4ks_to_r4,
    repack_nvfp4_gguf_to_row_major, repack_q4k_to_r4,
};
pub use checkpoint::{
    FileByteRange, GgmlType, GgufArchive, MappedTensorRef, QuantError, SafetensorsArchive,
    TensorMeta, TensorSource, write_gguf_file, write_gguf_file_with_arrays, write_safetensors_file,
};
pub use cuda_driver::{
    CudaBuffer, CudaDriverContext, CudaDriverDeviceInfo, CudaEvent, CudaFunction, CudaGraphExec,
    CudaModule, CudaPinnedBuf, CudaStream, cuda_device_count, probe_cuda_device,
};
pub use kv_codec::{
    Bf16KvCodec, HqE8KvCodec, IsoQuantKvCodec, KvCodec, KvRingWords, Nvfp4Row144KvCodec,
    invalidate_ring_bits,
};
pub use matmul::{
    Avx2Matmul, MatmulScratch, QuantizedMatmul, ScalarMatmul, default_matmul,
    dot_q4k_f32_with_scratch,
};
pub use metal_driver::{
    MetalBinaryArchive, MetalBuffer, MetalCommandBuffer, MetalComputeEncoder, MetalContext,
    MetalDeviceInfo, MetalEncodeQosGuard, MetalLibrary, MetalPipeline, MetalResidencyGuard,
    MtlSize, current_thread_qos_class, metal_device_count, probe_metal_device,
};
pub use ple::{HostPleStore, NgramHistory, PLE_NGRAM_HEADS, PLE_SHARDS, PLE_TOKEN_BYTES, PleParams};
pub use ptx::{PtxTarget, pack_bf16_mma_16x32};
pub use tokenizer::Tokenizer;
pub use tq::{
    TQ_SIGN_WORDS, TQ_SINK_TOKENS, TQ_WINDOW_TOKENS, TQ5_CENTROIDS, TQ6_CENTROIDS,
    tq_dequantize_vec, tq_quantize_vec, tq_rotate_vec, tq_rotated_attention_oracle, tq_sign,
    tq_supported_head_dim, tq_tables_u32_words, tq_unrotate_vec,
};
pub use vocab_trim::{
    HyperConeBounds, HyperConeIndex, LmHeadClusterCert, VocabTrimMap, build_hot_vocab_ids,
};
pub use vulkan_driver::{
    SpirvBuilder, SpirvModuleSummary, VulkanBuffer, VulkanContext, VulkanDeviceInfo, VulkanPipeline,
    emit_gemm_coopmat_f16_spirv, emit_gemv_q8_0_dp4a_spirv, emit_vec_add_f32_spirv,
    probe_vulkan_device, validate_spirv_module, vulkan_device_count,
};

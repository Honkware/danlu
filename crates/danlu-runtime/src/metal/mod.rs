pub mod dflash2;
pub mod forward;
pub mod mtp;
pub mod qwen4;
pub mod weights;

use crate::qwen4::DenseQuantMode;
use crate::unified::{
    UnifiedOptions, UnifiedQuantPref, estimate_kv_cache_bytes, estimate_model_param_count,
};
use danlu_ir::model::ModelConfig;
use danlu_quant::msl::{
    build_msl_exl3_module, build_msl_gguf_native_module, build_msl_linear_module,
    build_msl_mla_quest_module, build_msl_moe_lmhead_module, build_msl_nax_module,
    build_msl_transformer_module,
};
use danlu_quant::{
    MetalBinaryArchive, MetalContext, MetalLibrary, MetalPipeline, QuantError,
};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

pub use dflash2::{
    METAL_DFLASH_DEFAULT_BLOCK_SIZE, METAL_DFLASH_KV_CAP, METAL_DFLASH_TOPK_PARTS_CAP,
    MetalDFlash2DraftOutput, MetalDFlash2DynConvWeights, MetalDFlash2LayerWeights,
    MetalDFlash2Module, MetalDFlash2SelectorWeights, MetalDFlashSourcePaths,
    load_metal_dflash2_if_present, resolve_metal_dflash_paths,
};
pub use forward::{MetalScratch, UnifiedMetalEngine};
pub use mtp::MetalMtpEagleHead;
pub use qwen4::{Qwen4MetalEngine, Qwen4MetalKernels};
pub use weights::{
    MetalExperts, MetalFfnWeights, MetalGatedPair, MetalGdnWeights, MetalGgufExpertFormat,
    MetalLayerWeights, MetalLinear, MetalMlaWeights, MetalMoeWeights, MetalTokenMixerWeights,
    MetalUnifiedWeights, load_metal_unified_weights, quantize_bf16_to_fp8_host,
    quantize_bf16_to_nvfp4_host,
};

pub fn resolve_auto_quant_metal(
    cfg: &ModelConfig,
    opts: &UnifiedOptions,
    working_set_bytes: u64,
) -> DenseQuantMode {
    match opts.quant {
        UnifiedQuantPref::Bf16 => DenseQuantMode::Bf16,
        UnifiedQuantPref::Fp8 => DenseQuantMode::Fp8,
        UnifiedQuantPref::Nvfp4 => DenseQuantMode::Nvfp4,
        UnifiedQuantPref::Auto => {
            let params = estimate_model_param_count(cfg);
            let kv_bytes = estimate_kv_cache_bytes(cfg, opts.max_seq_len);
            let scratch_bytes = 256u64 << 20;
            let headroom = (working_set_bytes / 7).max(512 << 20);
            let avail = working_set_bytes.saturating_sub(kv_bytes + scratch_bytes + headroom);

            let bf16_bytes = params * 2;
            if bf16_bytes <= avail {
                return DenseQuantMode::Bf16;
            }
            let fp8_bytes = params.saturating_mul(11) / 10;
            if fp8_bytes <= avail {
                return DenseQuantMode::Fp8;
            }
            DenseQuantMode::Nvfp4
        }
    }
}

fn fnv1a_64_hex(s: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")
}

fn sanitize_cache_token(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "metal".to_string()
    } else {
        trimmed.to_string()
    }
}

fn metal_binary_cache_dir() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("DANLU_METAL_CACHE_DIR") {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || matches!(
                trimmed.to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "none"
            )
        {
            return None;
        }
        return Some(PathBuf::from(trimmed));
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("danlu").join("metal"));
        }
    }
    std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache").join("danlu").join("metal"))
}

pub(crate) fn open_module_binary_archive(
    ctx: &Arc<MetalContext>,
    module_name: &str,
    src: &str,
) -> Option<Arc<MetalBinaryArchive>> {
    let dir = metal_binary_cache_dir()?;
    let gpu_tok = sanitize_cache_token(&ctx.info.name);
    let src_hash = fnv1a_64_hex(src);
    let file_name = format!(
        "{gpu_tok}_g{}_v1_{module_name}_{src_hash}.metallib_bin",
        ctx.info.apple_gpu_family
    );
    ctx.open_binary_archive(dir.join(file_name))
}

fn flush_archive_best_effort(archive: Option<&Arc<MetalBinaryArchive>>) {
    if let Some(arch) = archive
        && arch.cache_misses() > 0
        && let Err(err) = arch.flush()
    {
        eprintln!("danlu: warning: failed to persist Metal pipeline cache: {err}");
    }
}

pub struct GgufNativeKernels {
    _lib: Arc<MetalLibrary>,
    pub gemv_q4k_t1_bf16: MetalPipeline,
    pub gemv_q4k_vec: MetalPipeline,
    pub linear_q4k_bf16: MetalPipeline,
    pub gemm_mma_q4k: MetalPipeline,
    pub gemv_iq4xs_t1_bf16: MetalPipeline,
    pub gemv_iq4xs_vec: MetalPipeline,
    pub linear_iq4xs_bf16: MetalPipeline,
    pub gemm_mma_iq4xs: MetalPipeline,
    pub gemm_mma_few_iq4xs: MetalPipeline,
    pub gemv_q5k_t1_bf16: MetalPipeline,
    pub gemv_q5k_vec: MetalPipeline,
    pub linear_q5k_bf16: MetalPipeline,
    pub gemm_mma_q5k: MetalPipeline,
    pub gemv_q6k_t1_bf16: MetalPipeline,
    pub gemv_q6k_vec: MetalPipeline,
    pub linear_q6k_bf16: MetalPipeline,
    pub gemm_mma_q6k: MetalPipeline,
    pub gemv_q8_0_t1_bf16: MetalPipeline,
    pub gemv_q8_0_vec: MetalPipeline,
    pub gemv_q8_0_multi: MetalPipeline,
    pub linear_q8_0_bf16: MetalPipeline,
    pub gemm_mma_q8_0: MetalPipeline,
    pub gemv_iq4nl_t1_bf16: MetalPipeline,
    pub gemv_iq4nl_vec: MetalPipeline,
    pub linear_iq4nl_bf16: MetalPipeline,
    pub gemm_mma_iq4nl: MetalPipeline,
    pub gemv_mlx_affine_vec: MetalPipeline,
    pub linear_mlx_affine_bf16: MetalPipeline,
    pub gemm_mma_mlx_affine: MetalPipeline,
    pub gemm_mma_few_mlx_affine: MetalPipeline,
    pub gemm_mma_few_iq4nl: MetalPipeline,
    pub gemm_mma_few_q4k: MetalPipeline,
    pub gemm_mma_few_q5k: MetalPipeline,
    pub gemm_mma_few_q6k: MetalPipeline,
    pub gemm_mma_few_q8_0: MetalPipeline,
    pub moe_up_act_q4k: MetalPipeline,
    pub moe_up_act_q5k: MetalPipeline,
    pub moe_up_act_q6k: MetalPipeline,
    pub moe_up_act_q8_0: MetalPipeline,
    pub moe_up_act_iq4xs: MetalPipeline,
    pub moe_up_act_iq4nl: MetalPipeline,
    pub moe_down_combine_q4k: MetalPipeline,
    pub moe_down_combine_q5k: MetalPipeline,
    pub moe_down_combine_q6k: MetalPipeline,
    pub moe_down_combine_q8_0: MetalPipeline,
    pub moe_down_combine_iq4xs: MetalPipeline,
    pub moe_down_combine_iq4nl: MetalPipeline,
    pub moe_up_act_q4k_grouped: MetalPipeline,
    pub moe_up_act_q5k_grouped: MetalPipeline,
    pub moe_up_act_q6k_grouped: MetalPipeline,
    pub moe_up_act_q8_0_grouped: MetalPipeline,
    pub moe_up_act_iq4xs_grouped: MetalPipeline,
    pub moe_up_act_iq4nl_grouped: MetalPipeline,
    pub moe_down_combine_q4k_grouped: MetalPipeline,
    pub moe_down_combine_q5k_grouped: MetalPipeline,
    pub moe_down_combine_q6k_grouped: MetalPipeline,
    pub moe_down_combine_q8_0_grouped: MetalPipeline,
    pub moe_down_combine_iq4xs_grouped: MetalPipeline,
    pub moe_down_combine_iq4nl_grouped: MetalPipeline,
}

impl GgufNativeKernels {
    fn compile_and_load(ctx: &Arc<MetalContext>) -> Result<Self, QuantError> {
        let src = build_msl_gguf_native_module();
        let archive = open_module_binary_archive(ctx, "msl_gguf_native", &src);
        let m = ctx.compile_library(&src)?;
        let arch = archive.as_deref();
        let p = |name: &str| m.pipeline_cached(name, arch);

        let out = Self {
            gemv_q4k_t1_bf16: p("gemv_q4k_t1_bf16")?,
            gemv_q4k_vec: p("gemv_q4k_vec")?,
            linear_q4k_bf16: p("linear_q4k_bf16")?,
            gemm_mma_q4k: p("gemm_mma_q4k")?,
            gemv_iq4xs_t1_bf16: p("gemv_iq4xs_t1_bf16")?,
            gemv_iq4xs_vec: p("gemv_iq4xs_vec")?,
            linear_iq4xs_bf16: p("linear_iq4xs_bf16")?,
            gemm_mma_iq4xs: p("gemm_mma_iq4xs")?,
            gemm_mma_few_iq4xs: p("gemm_mma_few_iq4xs")?,
            gemv_q5k_t1_bf16: p("gemv_q5k_t1_bf16")?,
            gemv_q5k_vec: p("gemv_q5k_vec")?,
            linear_q5k_bf16: p("linear_q5k_bf16")?,
            gemm_mma_q5k: p("gemm_mma_q5k")?,
            gemv_q6k_t1_bf16: p("gemv_q6k_t1_bf16")?,
            gemv_q6k_vec: p("gemv_q6k_vec")?,
            linear_q6k_bf16: p("linear_q6k_bf16")?,
            gemm_mma_q6k: p("gemm_mma_q6k")?,
            gemv_q8_0_t1_bf16: p("gemv_q8_0_t1_bf16")?,
            gemv_q8_0_vec: p("gemv_q8_0_vec")?,
            gemv_q8_0_multi: p("gemv_q8_0_multi")?,
            linear_q8_0_bf16: p("linear_q8_0_bf16")?,
            gemm_mma_q8_0: p("gemm_mma_q8_0")?,
            gemv_iq4nl_t1_bf16: p("gemv_iq4nl_t1_bf16")?,
            gemv_iq4nl_vec: p("gemv_iq4nl_vec")?,
            linear_iq4nl_bf16: p("linear_iq4nl_bf16")?,
            gemm_mma_iq4nl: p("gemm_mma_iq4nl")?,
            gemv_mlx_affine_vec: p("gemv_mlx_affine_vec")?,
            linear_mlx_affine_bf16: p("linear_mlx_affine_bf16")?,
            gemm_mma_mlx_affine: p("gemm_mma_mlx_affine")?,
            gemm_mma_few_mlx_affine: p("gemm_mma_few_mlx_affine")?,
            gemm_mma_few_iq4nl: p("gemm_mma_few_iq4nl")?,
            gemm_mma_few_q4k: p("gemm_mma_few_q4k")?,
            gemm_mma_few_q5k: p("gemm_mma_few_q5k")?,
            gemm_mma_few_q6k: p("gemm_mma_few_q6k")?,
            gemm_mma_few_q8_0: p("gemm_mma_few_q8_0")?,
            moe_up_act_q4k: p("moe_up_act_q4k")?,
            moe_up_act_q5k: p("moe_up_act_q5k")?,
            moe_up_act_q6k: p("moe_up_act_q6k")?,
            moe_up_act_q8_0: p("moe_up_act_q8_0")?,
            moe_up_act_iq4xs: p("moe_up_act_iq4xs")?,
            moe_up_act_iq4nl: p("moe_up_act_iq4nl")?,
            moe_down_combine_q4k: p("moe_down_combine_q4k")?,
            moe_down_combine_q5k: p("moe_down_combine_q5k")?,
            moe_down_combine_q6k: p("moe_down_combine_q6k")?,
            moe_down_combine_q8_0: p("moe_down_combine_q8_0")?,
            moe_down_combine_iq4xs: p("moe_down_combine_iq4xs")?,
            moe_down_combine_iq4nl: p("moe_down_combine_iq4nl")?,
            moe_up_act_q4k_grouped: p("moe_up_act_q4k_grouped")?,
            moe_up_act_q5k_grouped: p("moe_up_act_q5k_grouped")?,
            moe_up_act_q6k_grouped: p("moe_up_act_q6k_grouped")?,
            moe_up_act_q8_0_grouped: p("moe_up_act_q8_0_grouped")?,
            moe_up_act_iq4xs_grouped: p("moe_up_act_iq4xs_grouped")?,
            moe_up_act_iq4nl_grouped: p("moe_up_act_iq4nl_grouped")?,
            moe_down_combine_q4k_grouped: p("moe_down_combine_q4k_grouped")?,
            moe_down_combine_q5k_grouped: p("moe_down_combine_q5k_grouped")?,
            moe_down_combine_q6k_grouped: p("moe_down_combine_q6k_grouped")?,
            moe_down_combine_q8_0_grouped: p("moe_down_combine_q8_0_grouped")?,
            moe_down_combine_iq4xs_grouped: p("moe_down_combine_iq4xs_grouped")?,
            moe_down_combine_iq4nl_grouped: p("moe_down_combine_iq4nl_grouped")?,
            _lib: m,
        };
        flush_archive_best_effort(archive.as_ref());
        Ok(out)
    }
}

pub struct Exl3Kernels {
    _lib: Arc<MetalLibrary>,
    pub exl3_lm_head_topk_stage1: [[MetalPipeline; 2]; 6],
    pub exl3_lm_head_topk_stage1_generic: MetalPipeline,
    pub exl3_lm_head_topk_stage1_tg256: [[MetalPipeline; 2]; 6],
    pub exl3_lm_head_topk_stage1_mt: [[MetalPipeline; 2]; 6],
    pub dequant_exl3_tiles_bf16: MetalPipeline,
    pub exl3_wht128_rows_suh_bf16: MetalPipeline,
    pub exl3_wht128_cols_svh_bf16: MetalPipeline,
    pub exl3_prep_wht128_bf16: MetalPipeline,
    pub exl3_prep_wht128_pair_bf16: MetalPipeline,
    pub exl3_prep_wht128_triple_bf16: MetalPipeline,
    pub exl3_prep_wht128_h16: MetalPipeline,
    pub exl3_prep_wht128_pair_h16: MetalPipeline,
    pub exl3_prep_wht128_triple_h16: MetalPipeline,
    pub rmsnorm_exl3_prep_wht128_h16: MetalPipeline,
    pub rmsnorm_exl3_prep_wht128_pair_h16: MetalPipeline,
    pub rmsnorm_exl3_prep_wht128_pair_xsum_h16: MetalPipeline,
    pub exl3_finish_wht128_svh: MetalPipeline,
    pub exl3_finish_wht128_svh_xsum: MetalPipeline,
    pub exl3_finish_gated_wht128_svh: MetalPipeline,
    pub exl3_finish_gated_silu_prep_down_h16: MetalPipeline,
    pub exl3_finish_gated_silu_prep_down_xsum_h16: MetalPipeline,
    pub exl3_v12_gemv: [[MetalPipeline; 2]; 6],
    pub exl3_v12_gemv_generic: MetalPipeline,
    pub exl3_v12_gemv_coal: [[MetalPipeline; 2]; 6],
    pub exl3_v12_gemv_coal_generic: MetalPipeline,
    pub exl3_v12_gemv_coal_h16: [[MetalPipeline; 2]; 6],
    pub exl3_v12_gemv_coal_h16_generic: MetalPipeline,
    pub exl3_v12_gemv_u4_1nt: [[MetalPipeline; 2]; 6],
    pub exl3_v12_gemv_1nt_128_nox: [MetalPipeline; 6],
    pub exl3_gated_coal: MetalPipeline,
    pub exl3_gated_coal_t1: [[MetalPipeline; 2]; 6],
    pub exl3_gated_coal_t1_generic: MetalPipeline,
    pub exl3_gated_coal_t1_interleaved: [[MetalPipeline; 2]; 6],
    pub exl3_gated_u4_1nt: [[MetalPipeline; 2]; 6],
    pub exl3_gated_pk_nox: [MetalPipeline; 6],
    pub exl3_mma_few_coal: MetalPipeline,
    pub exl3_mma_few_coal_h16: MetalPipeline,
    pub exl3_gated_coal_interleaved_mt: MetalPipeline,
    pub exl3_v12_gemm_coal_h16_t4: [[MetalPipeline; 2]; 6],
    pub exl3_v12_gemm_coal_h16_t4_generic: MetalPipeline,
    pub exl3_v12_gemm_coal_h16_t8: [[MetalPipeline; 2]; 6],
    pub exl3_v12_gemm_coal_h16_t8_generic: MetalPipeline,
    pub exl3_v12_gemm_nox_t4: [MetalPipeline; 6],
    pub exl3_v12_gemm_nox_t8: [MetalPipeline; 6],
    pub exl3_v12_gemm_1nt_nox_t16: [MetalPipeline; 6],
    pub exl3_gated_coal_interleaved_t4: [[MetalPipeline; 2]; 6],
    pub exl3_gated_coal_interleaved_t4_generic: MetalPipeline,
    pub exl3_gated_coal_interleaved_t8: [[MetalPipeline; 2]; 6],
    pub exl3_gated_coal_interleaved_t8_generic: MetalPipeline,
    pub exl3_gated_pk_nox_t4: [MetalPipeline; 6],
    pub exl3_gated_pk_nox_t8: [MetalPipeline; 6],
    pub exl3_gemm_mt8: MetalPipeline,
    pub exl3_mma_gemm_8x8: MetalPipeline,
    pub exl3_mma_gemm_mt32: MetalPipeline,
    pub exl3_moe_prep_wht128: MetalPipeline,
    pub moe_up_exl3_a2: MetalPipeline,
    pub moe_down_combine_exl3_b2: MetalPipeline,
    pub exl3_moe_glu_prep_down: MetalPipeline,
    pub moe_down_combine_exl3_wide: MetalPipeline,
}

impl Exl3Kernels {
    fn compile_and_load(ctx: &Arc<MetalContext>) -> Result<Self, QuantError> {
        let src = build_msl_exl3_module();
        let archive = open_module_binary_archive(ctx, "msl_exl3", &src);
        let m_exl3 = ctx.compile_library(&src)?;
        let arch = archive.as_deref();
        let p = |name: &str| m_exl3.pipeline_cached(name, arch);

        let load_exl3_grid = |prefix: &str| -> Result<[[MetalPipeline; 2]; 6], QuantError> {
            Ok([
                [p(&format!("{prefix}_k2_m0"))?, p(&format!("{prefix}_k2_m1"))?],
                [p(&format!("{prefix}_k3_m0"))?, p(&format!("{prefix}_k3_m1"))?],
                [p(&format!("{prefix}_k4_m0"))?, p(&format!("{prefix}_k4_m1"))?],
                [p(&format!("{prefix}_k5_m0"))?, p(&format!("{prefix}_k5_m1"))?],
                [p(&format!("{prefix}_k6_m0"))?, p(&format!("{prefix}_k6_m1"))?],
                [p(&format!("{prefix}_k8_m0"))?, p(&format!("{prefix}_k8_m1"))?],
            ])
        };
        let load_exl3_k6 = |prefix: &str| -> Result<[MetalPipeline; 6], QuantError> {
            Ok([
                p(&format!("{prefix}_k2"))?,
                p(&format!("{prefix}_k3"))?,
                p(&format!("{prefix}_k4"))?,
                p(&format!("{prefix}_k5"))?,
                p(&format!("{prefix}_k6"))?,
                p(&format!("{prefix}_k8"))?,
            ])
        };

        let out = Self {
            exl3_v12_gemv: load_exl3_grid("exl3_v12_gemv")?,
            exl3_v12_gemv_coal: load_exl3_grid("exl3_v12_gemv_coal")?,
            exl3_gated_coal_t1: load_exl3_grid("exl3_gated_coal_t1")?,
            exl3_v12_gemv_coal_h16: load_exl3_grid("exl3_v12_gemv_coal_h16")?,
            exl3_gated_coal_t1_interleaved: load_exl3_grid("exl3_gated_coal_t1_interleaved")?,
            exl3_v12_gemm_coal_h16_t4: load_exl3_grid("exl3_v12_gemm_coal_h16_t4")?,
            exl3_v12_gemm_coal_h16_t8: load_exl3_grid("exl3_v12_gemm_coal_h16_t8")?,
            exl3_gated_coal_interleaved_t4: load_exl3_grid("exl3_gated_coal_interleaved_t4")?,
            exl3_gated_coal_interleaved_t8: load_exl3_grid("exl3_gated_coal_interleaved_t8")?,
            exl3_lm_head_topk_stage1: load_exl3_grid("exl3_lm_head_topk_stage1")?,
            exl3_lm_head_topk_stage1_tg256: load_exl3_grid("exl3_lm_head_topk_stage1_tg256")?,
            exl3_lm_head_topk_stage1_mt: load_exl3_grid("exl3_lm_head_topk_stage1_mt")?,
            exl3_v12_gemv_u4_1nt: load_exl3_grid("exl3_v12_gemv_u4_1nt")?,
            exl3_gated_u4_1nt: load_exl3_grid("exl3_gated_u4_1nt")?,
            exl3_v12_gemv_1nt_128_nox: load_exl3_k6("exl3_v12_gemv_1nt_128_nox")?,
            exl3_gated_pk_nox: load_exl3_k6("exl3_gated_pk_nox")?,
            exl3_v12_gemm_nox_t4: load_exl3_k6("exl3_v12_gemm_nox_t4")?,
            exl3_v12_gemm_nox_t8: load_exl3_k6("exl3_v12_gemm_nox_t8")?,
            exl3_v12_gemm_1nt_nox_t16: load_exl3_k6("exl3_v12_gemm_1nt_nox_t16")?,
            exl3_gated_pk_nox_t4: load_exl3_k6("exl3_gated_pk_nox_t4")?,
            exl3_gated_pk_nox_t8: load_exl3_k6("exl3_gated_pk_nox_t8")?,
            dequant_exl3_tiles_bf16: p("dequant_exl3_tiles_bf16")?,
            exl3_wht128_rows_suh_bf16: p("exl3_wht128_rows_suh_bf16")?,
            exl3_wht128_cols_svh_bf16: p("exl3_wht128_cols_svh_bf16")?,
            exl3_prep_wht128_bf16: p("exl3_prep_wht128_bf16")?,
            exl3_prep_wht128_pair_bf16: p("exl3_prep_wht128_pair_bf16")?,
            exl3_prep_wht128_triple_bf16: p("exl3_prep_wht128_triple_bf16")?,
            exl3_prep_wht128_h16: p("exl3_prep_wht128_h16")?,
            exl3_prep_wht128_pair_h16: p("exl3_prep_wht128_pair_h16")?,
            exl3_prep_wht128_triple_h16: p("exl3_prep_wht128_triple_h16")?,
            rmsnorm_exl3_prep_wht128_h16: p("rmsnorm_exl3_prep_wht128_h16")?,
            rmsnorm_exl3_prep_wht128_pair_h16: p("rmsnorm_exl3_prep_wht128_pair_h16")?,
            rmsnorm_exl3_prep_wht128_pair_xsum_h16: p("rmsnorm_exl3_prep_wht128_pair_xsum_h16")?,
            exl3_finish_wht128_svh: p("exl3_finish_wht128_svh")?,
            exl3_finish_wht128_svh_xsum: p("exl3_finish_wht128_svh_xsum")?,
            exl3_finish_gated_wht128_svh: p("exl3_finish_gated_wht128_svh")?,
            exl3_finish_gated_silu_prep_down_h16: p("exl3_finish_gated_silu_prep_down_h16")?,
            exl3_finish_gated_silu_prep_down_xsum_h16: p(
                "exl3_finish_gated_silu_prep_down_xsum_h16",
            )?,
            exl3_v12_gemv_generic: p("exl3_v12_gemv_generic")?,
            exl3_v12_gemv_coal_generic: p("exl3_v12_gemv_coal_generic")?,
            exl3_v12_gemv_coal_h16_generic: p("exl3_v12_gemv_coal_h16_generic")?,
            exl3_lm_head_topk_stage1_generic: p("exl3_lm_head_topk_stage1_generic")?,
            exl3_gated_coal: p("exl3_gated_coal")?,
            exl3_gated_coal_t1_generic: p("exl3_gated_coal_t1_generic")?,
            exl3_mma_few_coal: p("exl3_mma_few_coal")?,
            exl3_mma_few_coal_h16: p("exl3_mma_few_coal_h16")?,
            exl3_gated_coal_interleaved_mt: p("exl3_gated_coal_interleaved_mt")?,
            exl3_v12_gemm_coal_h16_t4_generic: p("exl3_v12_gemm_coal_h16_t4_generic")?,
            exl3_v12_gemm_coal_h16_t8_generic: p("exl3_v12_gemm_coal_h16_t8_generic")?,
            exl3_gated_coal_interleaved_t4_generic: p("exl3_gated_coal_interleaved_t4_generic")?,
            exl3_gated_coal_interleaved_t8_generic: p("exl3_gated_coal_interleaved_t8_generic")?,
            exl3_gemm_mt8: p("exl3_gemm_mt8")?,
            exl3_mma_gemm_8x8: p("exl3_mma_gemm_8x8")?,
            exl3_mma_gemm_mt32: p("exl3_mma_gemm_mt32")?,
            exl3_moe_prep_wht128: p("exl3_moe_prep_wht128")?,
            moe_up_exl3_a2: p("moe_up_exl3_a2")?,
            moe_down_combine_exl3_b2: p("moe_down_combine_exl3_b2")?,
            exl3_moe_glu_prep_down: p("exl3_moe_glu_prep_down")?,
            moe_down_combine_exl3_wide: p("moe_down_combine_exl3_wide")?,
            _lib: m_exl3,
        };
        flush_archive_best_effort(archive.as_ref());
        Ok(out)
    }
}

pub struct MlaQuestKernels {
    _lib: Arc<MetalLibrary>,
    pub mla_absorb_q_bf16: MetalPipeline,
    pub mla_latent_decode_bf16: MetalPipeline,
    pub mla_latent_decode_splitk_stage1: MetalPipeline,
    pub mla_latent_decode_splitk_reduce: MetalPipeline,
    pub mla_project_v_bf16: MetalPipeline,
    pub quest_update_page_bounds_bf16: MetalPipeline,
    pub quest_append_unrotated_bounds_bf16: MetalPipeline,
    pub quest_score_pages_bf16: MetalPipeline,
    pub quest_select_gqa_shared_pages: MetalPipeline,
    pub paged_gqa_quest_decode_bf16: MetalPipeline,
    pub swa_qk_norm_rope_ring_write_bf16: MetalPipeline,
    pub paged_gqa_swa_ring_decode: MetalPipeline,
    pub paged_gqa_swa_ring_decode_splitk_stage1: MetalPipeline,
    pub paged_gqa_swa_ring_prefill: MetalPipeline,
    pub mla_kv_rope_append_bf16: MetalPipeline,
    pub mla_kv_rope_tree_append_bf16: MetalPipeline,
    pub mla_split_q_bf16: MetalPipeline,
    pub mla_absorb_q_batch_bf16: MetalPipeline,
    pub mla_latent_prefill_bf16: MetalPipeline,
    pub mla_latent_tree_verify_bf16: MetalPipeline,
    pub mla_project_v_batch_bf16: MetalPipeline,
    pub swa_qk_norm_rope_tree_write_bf16: MetalPipeline,
    pub paged_gqa_swa_ring_tree_verify: MetalPipeline,
}

impl MlaQuestKernels {
    fn compile_and_load(ctx: &Arc<MetalContext>) -> Result<Self, QuantError> {
        let src = build_msl_mla_quest_module();
        let archive = open_module_binary_archive(ctx, "msl_mla_quest", &src);
        let m = ctx.compile_library(&src)?;
        let arch = archive.as_deref();
        let p = |name: &str| m.pipeline_cached(name, arch);

        let out = Self {
            mla_absorb_q_bf16: p("mla_absorb_q_bf16")?,
            mla_latent_decode_bf16: p("mla_latent_decode_bf16")?,
            mla_latent_decode_splitk_stage1: p("mla_latent_decode_splitk_stage1")?,
            mla_latent_decode_splitk_reduce: p("mla_latent_decode_splitk_reduce")?,
            mla_project_v_bf16: p("mla_project_v_bf16")?,
            quest_update_page_bounds_bf16: p("quest_update_page_bounds_bf16")?,
            quest_append_unrotated_bounds_bf16: p("quest_append_unrotated_bounds_bf16")?,
            quest_score_pages_bf16: p("quest_score_pages_bf16")?,
            quest_select_gqa_shared_pages: p("quest_select_gqa_shared_pages")?,
            paged_gqa_quest_decode_bf16: p("paged_gqa_quest_decode_bf16")?,
            swa_qk_norm_rope_ring_write_bf16: p("swa_qk_norm_rope_ring_write_bf16")?,
            paged_gqa_swa_ring_decode: p("paged_gqa_swa_ring_decode")?,
            paged_gqa_swa_ring_decode_splitk_stage1: p("paged_gqa_swa_ring_decode_splitk_stage1")?,
            paged_gqa_swa_ring_prefill: p("paged_gqa_swa_ring_prefill")?,
            mla_kv_rope_append_bf16: p("mla_kv_rope_append_bf16")?,
            mla_kv_rope_tree_append_bf16: p("mla_kv_rope_tree_append_bf16")?,
            mla_split_q_bf16: p("mla_split_q_bf16")?,
            mla_absorb_q_batch_bf16: p("mla_absorb_q_batch_bf16")?,
            mla_latent_prefill_bf16: p("mla_latent_prefill_bf16")?,
            mla_latent_tree_verify_bf16: p("mla_latent_tree_verify_bf16")?,
            mla_project_v_batch_bf16: p("mla_project_v_batch_bf16")?,
            swa_qk_norm_rope_tree_write_bf16: p("swa_qk_norm_rope_tree_write_bf16")?,
            paged_gqa_swa_ring_tree_verify: p("paged_gqa_swa_ring_tree_verify")?,
            _lib: m,
        };
        flush_archive_best_effort(archive.as_ref());
        Ok(out)
    }
}

pub struct MetalKernels {
    ctx: Arc<MetalContext>,
    _libs: Vec<Arc<MetalLibrary>>,
    gguf_native: OnceLock<GgufNativeKernels>,
    exl3: OnceLock<Exl3Kernels>,
    mla_quest: OnceLock<MlaQuestKernels>,
    pub supports_simdgroup_matrix: bool,
    pub gemv_bf16: MetalPipeline,
    pub linear_bf16: MetalPipeline,
    pub gemm_mma_bf16: MetalPipeline,
    pub gemv_fp8: MetalPipeline,
    pub linear_fp8: MetalPipeline,
    pub gemm_mma_fp8: MetalPipeline,
    pub gemv_nvfp4: MetalPipeline,
    pub gemv_nvfp4_vec: MetalPipeline,
    pub gemv_nvfp4_had: MetalPipeline,
    pub linear_nvfp4: MetalPipeline,
    pub gemm_mma_nvfp4: MetalPipeline,
    pub gemm_mma_few_nvfp4: MetalPipeline,
    pub gemm_mma_few_bf16: MetalPipeline,
    pub gemm_mma_few_fp8: MetalPipeline,
    pub splitk_reduce_bf16: MetalPipeline,
    pub gemm_nax_bf16: Option<MetalPipeline>,
    pub embed_gather_scaled_bf16: MetalPipeline,
    pub rmsnorm_bf16: MetalPipeline,
    pub residual_add_rmsnorm_bf16: MetalPipeline,
    pub post_norm_residual_pre_norm_bf16: MetalPipeline,
    pub qk_norm_rope_paged_kv_append: MetalPipeline,
    pub qk_norm_rope_paged_kv_append_batch: MetalPipeline,
    pub paged_gqa_flash_decode: MetalPipeline,
    pub paged_gqa_flash_decode_batch: MetalPipeline,
    pub paged_gqa_prefill_causal: MetalPipeline,
    pub paged_gqa_steel_prefill_causal: MetalPipeline,
    pub paged_gqa_steel_prefill: MetalPipeline,
    pub sdpa_vector_2pass_stage1: MetalPipeline,
    pub sdpa_vector_2pass_reduce: MetalPipeline,
    pub qk_norm_rope_tq_kv_append: MetalPipeline,
    pub qk_norm_rope_tq_kv_append_batch: MetalPipeline,
    pub paged_gqa_tq_decode: MetalPipeline,
    pub paged_gqa_tq_decode_batch: MetalPipeline,
    pub paged_gqa_tq_prefill: MetalPipeline,
    pub logit_softcap_f32: MetalPipeline,
    pub mul_sigmoid_inplace_bf16: MetalPipeline,
    pub hadamard16_bf16: MetalPipeline,
    pub moe_route_and_shared_gate: MetalPipeline,
    pub moe_route_sigmoid_and_shared_gate: MetalPipeline,
    pub moe_group_active_experts: MetalPipeline,
    pub moe_up_act_bf16: MetalPipeline,
    pub moe_up_act_fp8: MetalPipeline,
    pub moe_up_act_nvfp4: MetalPipeline,
    pub moe_down_combine_bf16: MetalPipeline,
    pub moe_down_combine_fp8: MetalPipeline,
    pub moe_down_combine_nvfp4: MetalPipeline,
    pub moe_up_act_bf16_nr16: MetalPipeline,
    pub moe_up_act_fp8_nr16: MetalPipeline,
    pub moe_up_act_nvfp4_nr16: MetalPipeline,
    pub moe_down_combine_bf16_nr16: MetalPipeline,
    pub moe_down_combine_fp8_nr16: MetalPipeline,
    pub moe_down_combine_nvfp4_nr16: MetalPipeline,
    pub moe_reduce_bf16: MetalPipeline,
    pub lm_head_logits_bf16: MetalPipeline,
    pub lm_head_logits_fp8: MetalPipeline,
    pub lm_head_logits_nvfp4: MetalPipeline,
    pub lm_head_topk_stage1_bf16: MetalPipeline,
    pub lm_head_topk_stage1_fp8: MetalPipeline,
    pub lm_head_topk_stage1_nvfp4: MetalPipeline,
    pub lm_head_topk_reduce: MetalPipeline,
    pub qk_norm_rope_tree_kv_append: MetalPipeline,
    pub paged_gqa_tree_verify: MetalPipeline,
    pub spec_verify_reject_sample: MetalPipeline,
}

fn exl3_kbits_slot(k_bits: u32) -> Option<usize> {
    match k_bits {
        2 => Some(0),
        3 => Some(1),
        4 => Some(2),
        5 => Some(3),
        6 => Some(4),
        8 => Some(5),
        _ => None,
    }
}

impl MetalKernels {
    pub fn ensure_gguf_native(&self) -> Result<&GgufNativeKernels, QuantError> {
        if let Some(k) = self.gguf_native.get() {
            return Ok(k);
        }
        let compiled = GgufNativeKernels::compile_and_load(&self.ctx)?;
        drop(self.gguf_native.set(compiled));
        Ok(self.gguf_native.get().expect("initialized above"))
    }

    pub fn ensure_exl3(&self) -> Result<&Exl3Kernels, QuantError> {
        if let Some(k) = self.exl3.get() {
            return Ok(k);
        }
        let compiled = Exl3Kernels::compile_and_load(&self.ctx)?;
        drop(self.exl3.set(compiled));
        Ok(self.exl3.get().expect("initialized above"))
    }

    pub fn ensure_mla_quest(&self) -> Result<&MlaQuestKernels, QuantError> {
        if let Some(k) = self.mla_quest.get() {
            return Ok(k);
        }
        let compiled = MlaQuestKernels::compile_and_load(&self.ctx)?;
        drop(self.mla_quest.set(compiled));
        Ok(self.mla_quest.get().expect("initialized above"))
    }

    pub fn gguf(&self) -> &GgufNativeKernels {
        self.ensure_gguf_native()
            .expect("msl_gguf_native lazy Metal compile failed")
    }

    pub fn exl3(&self) -> &Exl3Kernels {
        self.ensure_exl3()
            .expect("msl_exl3 lazy Metal compile failed")
    }

    pub fn mla_quest(&self) -> &MlaQuestKernels {
        self.ensure_mla_quest()
            .expect("msl_mla_quest lazy Metal compile failed")
    }

    pub fn exl3_v12_pipeline(&self, k_bits: u32, cb_id: u32) -> &MetalPipeline {
        let exl = self.exl3();
        let is_mul1 = usize::from(cb_id == 2);
        match k_bits {
            2 => &exl.exl3_v12_gemv[0][is_mul1],
            3 => &exl.exl3_v12_gemv[1][is_mul1],
            4 => &exl.exl3_v12_gemv[2][is_mul1],
            5 => &exl.exl3_v12_gemv[3][is_mul1],
            6 => &exl.exl3_v12_gemv[4][is_mul1],
            8 => &exl.exl3_v12_gemv[5][is_mul1],
            _ => &exl.exl3_v12_gemv_generic,
        }
    }

    pub fn exl3_v12_coal_pipeline(&self, k_bits: u32, cb_id: u32) -> &MetalPipeline {
        let exl = self.exl3();
        let is_mul1 = usize::from(cb_id == 2);
        match k_bits {
            2 => &exl.exl3_v12_gemv_coal[0][is_mul1],
            3 => &exl.exl3_v12_gemv_coal[1][is_mul1],
            4 => &exl.exl3_v12_gemv_coal[2][is_mul1],
            5 => &exl.exl3_v12_gemv_coal[3][is_mul1],
            6 => &exl.exl3_v12_gemv_coal[4][is_mul1],
            8 => &exl.exl3_v12_gemv_coal[5][is_mul1],
            _ => &exl.exl3_v12_gemv_coal_generic,
        }
    }

    pub fn exl3_v12_coal_h16_pipeline(&self, k_bits: u32, cb_id: u32) -> &MetalPipeline {
        let exl = self.exl3();
        let is_mul1 = usize::from(cb_id == 2);
        match k_bits {
            2 => &exl.exl3_v12_gemv_coal_h16[0][is_mul1],
            3 => &exl.exl3_v12_gemv_coal_h16[1][is_mul1],
            4 => &exl.exl3_v12_gemv_coal_h16[2][is_mul1],
            5 => &exl.exl3_v12_gemv_coal_h16[3][is_mul1],
            6 => &exl.exl3_v12_gemv_coal_h16[4][is_mul1],
            8 => &exl.exl3_v12_gemv_coal_h16[5][is_mul1],
            _ => &exl.exl3_v12_gemv_coal_h16_generic,
        }
    }

    pub fn exl3_v12_u4_1nt_pipeline(&self, k_bits: u32, cb_id: u32) -> Option<&MetalPipeline> {
        let exl = self.exl3();
        let is_mul1 = usize::from(cb_id == 2);
        match k_bits {
            2 => Some(&exl.exl3_v12_gemv_u4_1nt[0][is_mul1]),
            3 => Some(&exl.exl3_v12_gemv_u4_1nt[1][is_mul1]),
            4 => Some(&exl.exl3_v12_gemv_u4_1nt[2][is_mul1]),
            5 => Some(&exl.exl3_v12_gemv_u4_1nt[3][is_mul1]),
            6 => Some(&exl.exl3_v12_gemv_u4_1nt[4][is_mul1]),
            8 => Some(&exl.exl3_v12_gemv_u4_1nt[5][is_mul1]),
            _ => None,
        }
    }

    pub fn exl3_v12_1nt_128_nox_pipeline(
        &self,
        k_bits: u32,
        cb_id: u32,
    ) -> Option<&MetalPipeline> {
        if cb_id != 2 {
            return None;
        }
        let exl = self.exl3();
        match k_bits {
            2 => Some(&exl.exl3_v12_gemv_1nt_128_nox[0]),
            3 => Some(&exl.exl3_v12_gemv_1nt_128_nox[1]),
            4 => Some(&exl.exl3_v12_gemv_1nt_128_nox[2]),
            5 => Some(&exl.exl3_v12_gemv_1nt_128_nox[3]),
            6 => Some(&exl.exl3_v12_gemv_1nt_128_nox[4]),
            8 => Some(&exl.exl3_v12_gemv_1nt_128_nox[5]),
            _ => None,
        }
    }

    pub fn exl3_gated_pk_nox_pipeline(
        &self,
        k_bits: u32,
        cb_id: u32,
    ) -> Option<&MetalPipeline> {
        if cb_id != 2 {
            return None;
        }
        let exl = self.exl3();
        match k_bits {
            2 => Some(&exl.exl3_gated_pk_nox[0]),
            3 => Some(&exl.exl3_gated_pk_nox[1]),
            4 => Some(&exl.exl3_gated_pk_nox[2]),
            5 => Some(&exl.exl3_gated_pk_nox[3]),
            6 => Some(&exl.exl3_gated_pk_nox[4]),
            8 => Some(&exl.exl3_gated_pk_nox[5]),
            _ => None,
        }
    }

    pub fn exl3_lm_head_topk_stage1_pipeline(&self, k_bits: u32, cb_id: u32) -> &MetalPipeline {
        let exl = self.exl3();
        let is_mul1 = usize::from(cb_id == 2);
        match k_bits {
            2 => &exl.exl3_lm_head_topk_stage1[0][is_mul1],
            3 => &exl.exl3_lm_head_topk_stage1[1][is_mul1],
            4 => &exl.exl3_lm_head_topk_stage1[2][is_mul1],
            5 => &exl.exl3_lm_head_topk_stage1[3][is_mul1],
            6 => &exl.exl3_lm_head_topk_stage1[4][is_mul1],
            8 => &exl.exl3_lm_head_topk_stage1[5][is_mul1],
            _ => &exl.exl3_lm_head_topk_stage1_generic,
        }
    }

    pub fn exl3_lm_head_topk_stage1_tg256_pipeline(
        &self,
        k_bits: u32,
        cb_id: u32,
    ) -> Option<&MetalPipeline> {
        let exl = self.exl3();
        let is_mul1 = usize::from(cb_id == 2);
        exl3_kbits_slot(k_bits).map(|s| &exl.exl3_lm_head_topk_stage1_tg256[s][is_mul1])
    }

    pub fn exl3_lm_head_topk_stage1_mt_pipeline(
        &self,
        k_bits: u32,
        cb_id: u32,
    ) -> Option<&MetalPipeline> {
        let exl = self.exl3();
        let is_mul1 = usize::from(cb_id == 2);
        exl3_kbits_slot(k_bits).map(|s| &exl.exl3_lm_head_topk_stage1_mt[s][is_mul1])
    }

    pub fn exl3_v12_gemm_nox_pipeline(
        &self,
        t_count: usize,
        k_bits: u32,
        cb_id: u32,
    ) -> Option<&MetalPipeline> {
        if cb_id != 2 {
            return None;
        }
        let exl = self.exl3();
        let table = if t_count <= 4 {
            &exl.exl3_v12_gemm_nox_t4
        } else {
            &exl.exl3_v12_gemm_nox_t8
        };
        exl3_kbits_slot(k_bits).map(|s| &table[s])
    }

    pub fn exl3_v12_gemm_1nt_nox_t16_pipeline(
        &self,
        k_bits: u32,
        cb_id: u32,
    ) -> Option<&MetalPipeline> {
        if cb_id != 2 {
            return None;
        }
        let exl = self.exl3();
        exl3_kbits_slot(k_bits).map(|s| &exl.exl3_v12_gemm_1nt_nox_t16[s])
    }

    pub fn exl3_gated_pk_nox_mt_pipeline(
        &self,
        t_count: usize,
        k_bits: u32,
        cb_id: u32,
    ) -> Option<&MetalPipeline> {
        if cb_id != 2 {
            return None;
        }
        let exl = self.exl3();
        let table = if t_count <= 4 {
            &exl.exl3_gated_pk_nox_t4
        } else {
            &exl.exl3_gated_pk_nox_t8
        };
        exl3_kbits_slot(k_bits).map(|s| &table[s])
    }

    pub fn exl3_gated_t1_interleaved_pipeline(
        &self,
        k_bits: u32,
        cb_id: u32,
    ) -> Option<&MetalPipeline> {
        let exl = self.exl3();
        let is_mul1 = usize::from(cb_id == 2);
        match k_bits {
            2 => Some(&exl.exl3_gated_coal_t1_interleaved[0][is_mul1]),
            3 => Some(&exl.exl3_gated_coal_t1_interleaved[1][is_mul1]),
            4 => Some(&exl.exl3_gated_coal_t1_interleaved[2][is_mul1]),
            5 => Some(&exl.exl3_gated_coal_t1_interleaved[3][is_mul1]),
            6 => Some(&exl.exl3_gated_coal_t1_interleaved[4][is_mul1]),
            8 => Some(&exl.exl3_gated_coal_t1_interleaved[5][is_mul1]),
            _ => None,
        }
    }

    pub fn exl3_gated_u4_1nt_pipeline(
        &self,
        k_bits: u32,
        cb_id: u32,
    ) -> Option<&MetalPipeline> {
        let exl = self.exl3();
        let is_mul1 = usize::from(cb_id == 2);
        match k_bits {
            2 => Some(&exl.exl3_gated_u4_1nt[0][is_mul1]),
            3 => Some(&exl.exl3_gated_u4_1nt[1][is_mul1]),
            4 => Some(&exl.exl3_gated_u4_1nt[2][is_mul1]),
            5 => Some(&exl.exl3_gated_u4_1nt[3][is_mul1]),
            6 => Some(&exl.exl3_gated_u4_1nt[4][is_mul1]),
            8 => Some(&exl.exl3_gated_u4_1nt[5][is_mul1]),
            _ => None,
        }
    }

    pub fn exl3_v12_gemm_h16_pipeline(
        &self,
        t_count: usize,
        k_bits: u32,
        cb_id: u32,
    ) -> &MetalPipeline {
        let exl = self.exl3();
        let is_mul1 = usize::from(cb_id == 2);
        let (table, generic) = if t_count <= 4 {
            (
                &exl.exl3_v12_gemm_coal_h16_t4,
                &exl.exl3_v12_gemm_coal_h16_t4_generic,
            )
        } else {
            (
                &exl.exl3_v12_gemm_coal_h16_t8,
                &exl.exl3_v12_gemm_coal_h16_t8_generic,
            )
        };
        match k_bits {
            2 => &table[0][is_mul1],
            3 => &table[1][is_mul1],
            4 => &table[2][is_mul1],
            5 => &table[3][is_mul1],
            6 => &table[4][is_mul1],
            8 => &table[5][is_mul1],
            _ => generic,
        }
    }

    pub fn exl3_gated_interleaved_mt_reg_pipeline(
        &self,
        t_count: usize,
        k_bits: u32,
        cb_id: u32,
    ) -> &MetalPipeline {
        let exl = self.exl3();
        let is_mul1 = usize::from(cb_id == 2);
        let (table, generic) = if t_count <= 4 {
            (
                &exl.exl3_gated_coal_interleaved_t4,
                &exl.exl3_gated_coal_interleaved_t4_generic,
            )
        } else {
            (
                &exl.exl3_gated_coal_interleaved_t8,
                &exl.exl3_gated_coal_interleaved_t8_generic,
            )
        };
        match k_bits {
            2 => &table[0][is_mul1],
            3 => &table[1][is_mul1],
            4 => &table[2][is_mul1],
            5 => &table[3][is_mul1],
            6 => &table[4][is_mul1],
            8 => &table[5][is_mul1],
            _ => generic,
        }
    }

    pub fn exl3_gated_t1_pipeline(
        &self,
        gate_k_bits: u32,
        gate_cb_id: u32,
        up_k_bits: u32,
        up_cb_id: u32,
    ) -> &MetalPipeline {
        let exl = self.exl3();
        if gate_k_bits == up_k_bits && (gate_cb_id == 2) == (up_cb_id == 2) {
            let is_mul1 = usize::from(gate_cb_id == 2);
            match gate_k_bits {
                2 => &exl.exl3_gated_coal_t1[0][is_mul1],
                3 => &exl.exl3_gated_coal_t1[1][is_mul1],
                4 => &exl.exl3_gated_coal_t1[2][is_mul1],
                5 => &exl.exl3_gated_coal_t1[3][is_mul1],
                6 => &exl.exl3_gated_coal_t1[4][is_mul1],
                8 => &exl.exl3_gated_coal_t1[5][is_mul1],
                _ => &exl.exl3_gated_coal_t1_generic,
            }
        } else {
            &exl.exl3_gated_coal_t1_generic
        }
    }

    pub fn compile_all_eager(ctx: &Arc<MetalContext>) -> Result<Self, QuantError> {
        let kernels = Self::compile_and_load(ctx)?;
        let (r_gguf, r_exl3, r_mla) = std::thread::scope(|scope| {
            let h_gguf = scope.spawn(|| kernels.ensure_gguf_native().map(|_| ()));
            let h_exl3 = scope.spawn(|| kernels.ensure_exl3().map(|_| ()));
            let h_mla = scope.spawn(|| kernels.ensure_mla_quest().map(|_| ()));
            (
                h_gguf.join().unwrap_or_else(|_| {
                    Err(QuantError::CodecError("msl_gguf_native worker panicked".into()))
                }),
                h_exl3.join().unwrap_or_else(|_| {
                    Err(QuantError::CodecError("msl_exl3 worker panicked".into()))
                }),
                h_mla.join().unwrap_or_else(|_| {
                    Err(QuantError::CodecError("msl_mla_quest worker panicked".into()))
                }),
            )
        });
        r_gguf?;
        r_exl3?;
        r_mla?;
        Ok(kernels)
    }

    pub fn compile_and_load(ctx: &Arc<MetalContext>) -> Result<Self, QuantError> {
        let (lin_res, tr_res, moe_res, nax_res) = std::thread::scope(|scope| {
            let h_lin = scope.spawn(|| -> Result<_, QuantError> {
                let src = build_msl_linear_module();
                let archive = open_module_binary_archive(ctx, "msl_linear", &src);
                let lib = ctx.compile_library(&src)?;
                let a = archive.as_deref();
                let p = |name: &str| lib.pipeline_cached(name, a);
                let pipes = (
                    p("gemv_bf16")?,
                    p("linear_bf16")?,
                    p("gemm_mma_bf16")?,
                    p("gemv_fp8")?,
                    p("linear_fp8")?,
                    p("gemm_mma_fp8")?,
                    p("gemv_nvfp4")?,
                    p("gemv_nvfp4_vec")?,
                    p("gemv_nvfp4_had")?,
                    p("linear_nvfp4")?,
                    p("gemm_mma_nvfp4")?,
                    p("gemm_mma_few_nvfp4")?,
                    p("gemm_mma_few_bf16")?,
                    p("gemm_mma_few_fp8")?,
                    p("splitk_reduce_bf16")?,
                );
                flush_archive_best_effort(archive.as_ref());
                Ok((lib, pipes))
            });
            let h_tr = scope.spawn(|| -> Result<_, QuantError> {
                let src = build_msl_transformer_module();
                let archive = open_module_binary_archive(ctx, "msl_transformer", &src);
                let lib = ctx.compile_library(&src)?;
                let a = archive.as_deref();
                let p = |name: &str| lib.pipeline_cached(name, a);
                let pipes = (
                    p("embed_gather_scaled_bf16")?,
                    p("rmsnorm_bf16")?,
                    p("residual_add_rmsnorm_bf16")?,
                    p("post_norm_residual_pre_norm_bf16")?,
                    p("qk_norm_rope_paged_kv_append")?,
                    p("qk_norm_rope_paged_kv_append_batch")?,
                    p("paged_gqa_flash_decode")?,
                    p("paged_gqa_flash_decode_batch")?,
                    p("paged_gqa_prefill_causal")?,
                    lib.pipeline_with_constants_cached("paged_gqa_steel_prefill", &[(0, true)], a)?,
                    lib.pipeline_with_constants_cached(
                        "paged_gqa_steel_prefill",
                        &[(0, false)],
                        a,
                    )?,
                    p("sdpa_vector_2pass_stage1")?,
                    p("sdpa_vector_2pass_reduce")?,
                    p("qk_norm_rope_tq_kv_append")?,
                    p("qk_norm_rope_tq_kv_append_batch")?,
                    p("paged_gqa_tq_decode")?,
                    p("paged_gqa_tq_decode_batch")?,
                    p("paged_gqa_tq_prefill")?,
                    p("logit_softcap_f32")?,
                    p("mul_sigmoid_inplace_bf16")?,
                    p("hadamard16_bf16")?,
                    p("qk_norm_rope_tree_kv_append")?,
                    p("paged_gqa_tree_verify")?,
                );
                flush_archive_best_effort(archive.as_ref());
                Ok((lib, pipes))
            });
            let h_moe = scope.spawn(|| -> Result<_, QuantError> {
                let src = build_msl_moe_lmhead_module();
                let archive = open_module_binary_archive(ctx, "msl_moe_lmhead", &src);
                let lib = ctx.compile_library(&src)?;
                let a = archive.as_deref();
                let p = |name: &str| lib.pipeline_cached(name, a);
                let pipes = (
                    p("moe_route_and_shared_gate")?,
                    p("moe_route_sigmoid_and_shared_gate")?,
                    p("moe_group_active_experts")?,
                    p("moe_up_act_bf16")?,
                    p("moe_up_act_fp8")?,
                    p("moe_up_act_nvfp4")?,
                    p("moe_down_combine_bf16")?,
                    p("moe_down_combine_fp8")?,
                    p("moe_down_combine_nvfp4")?,
                    p("moe_up_act_bf16_nr16")?,
                    p("moe_up_act_fp8_nr16")?,
                    p("moe_up_act_nvfp4_nr16")?,
                    p("moe_down_combine_bf16_nr16")?,
                    p("moe_down_combine_fp8_nr16")?,
                    p("moe_down_combine_nvfp4_nr16")?,
                    p("moe_reduce_bf16")?,
                    p("lm_head_logits_bf16")?,
                    p("lm_head_logits_fp8")?,
                    p("lm_head_logits_nvfp4")?,
                    p("lm_head_topk_stage1_bf16")?,
                    p("lm_head_topk_stage1_fp8")?,
                    p("lm_head_topk_stage1_nvfp4")?,
                    p("lm_head_topk_reduce")?,
                    p("spec_verify_reject_sample")?,
                );
                flush_archive_best_effort(archive.as_ref());
                Ok((lib, pipes))
            });
            let h_nax = scope.spawn(|| -> Result<Option<(Arc<MetalLibrary>, MetalPipeline)>, QuantError> {
                let src = build_msl_nax_module();
                if let Some(lib) = ctx.compile_library_nax(&src)? {
                    let archive = open_module_binary_archive(ctx, "msl_nax", &src);
                    let pipe = lib.pipeline_cached("gemm_nax_bf16", archive.as_deref())?;
                    flush_archive_best_effort(archive.as_ref());
                    Ok(Some((lib, pipe)))
                } else {
                    Ok(None)
                }
            });
            (
                h_lin.join().unwrap_or_else(|_| {
                    Err(QuantError::CodecError("msl_linear compile worker panicked".into()))
                }),
                h_tr.join().unwrap_or_else(|_| {
                    Err(QuantError::CodecError(
                        "msl_transformer compile worker panicked".into(),
                    ))
                }),
                h_moe.join().unwrap_or_else(|_| {
                    Err(QuantError::CodecError(
                        "msl_moe_lmhead compile worker panicked".into(),
                    ))
                }),
                h_nax.join().unwrap_or_else(|_| {
                    Err(QuantError::CodecError("msl_nax compile worker panicked".into()))
                }),
            )
        });

        let (
            m_lin,
            (
                gemv_bf16,
                linear_bf16,
                gemm_mma_bf16,
                gemv_fp8,
                linear_fp8,
                gemm_mma_fp8,
                gemv_nvfp4,
                gemv_nvfp4_vec,
                gemv_nvfp4_had,
                linear_nvfp4,
                gemm_mma_nvfp4,
                gemm_mma_few_nvfp4,
                gemm_mma_few_bf16,
                gemm_mma_few_fp8,
                splitk_reduce_bf16,
            ),
        ) = lin_res?;
        let (
            m_tr,
            (
                embed_gather_scaled_bf16,
                rmsnorm_bf16,
                residual_add_rmsnorm_bf16,
                post_norm_residual_pre_norm_bf16,
                qk_norm_rope_paged_kv_append,
                qk_norm_rope_paged_kv_append_batch,
                paged_gqa_flash_decode,
                paged_gqa_flash_decode_batch,
                paged_gqa_prefill_causal,
                paged_gqa_steel_prefill_causal,
                paged_gqa_steel_prefill,
                sdpa_vector_2pass_stage1,
                sdpa_vector_2pass_reduce,
                qk_norm_rope_tq_kv_append,
                qk_norm_rope_tq_kv_append_batch,
                paged_gqa_tq_decode,
                paged_gqa_tq_decode_batch,
                paged_gqa_tq_prefill,
                logit_softcap_f32,
                mul_sigmoid_inplace_bf16,
                hadamard16_bf16,
                qk_norm_rope_tree_kv_append,
                paged_gqa_tree_verify,
            ),
        ) = tr_res?;
        let (
            m_moe,
            (
                moe_route_and_shared_gate,
                moe_route_sigmoid_and_shared_gate,
                moe_group_active_experts,
                moe_up_act_bf16,
                moe_up_act_fp8,
                moe_up_act_nvfp4,
                moe_down_combine_bf16,
                moe_down_combine_fp8,
                moe_down_combine_nvfp4,
                moe_up_act_bf16_nr16,
                moe_up_act_fp8_nr16,
                moe_up_act_nvfp4_nr16,
                moe_down_combine_bf16_nr16,
                moe_down_combine_fp8_nr16,
                moe_down_combine_nvfp4_nr16,
                moe_reduce_bf16,
                lm_head_logits_bf16,
                lm_head_logits_fp8,
                lm_head_logits_nvfp4,
                lm_head_topk_stage1_bf16,
                lm_head_topk_stage1_fp8,
                lm_head_topk_stage1_nvfp4,
                lm_head_topk_reduce,
                spec_verify_reject_sample,
            ),
        ) = moe_res?;

        let mut libs = vec![m_lin, m_tr, m_moe];
        let gemm_nax_bf16 = if let Some((lib, pipe)) = nax_res? {
            libs.push(lib);
            Some(pipe)
        } else {
            None
        };

        let mma_enabled = ctx.info.supports_simdgroup_matrix
            && !matches!(
                std::env::var("DANLU_METAL_MMA")
                    .ok()
                    .as_deref()
                    .map(str::trim),
                Some("0" | "false" | "FALSE" | "off" | "OFF")
            );

        Ok(Self {
            ctx: Arc::clone(ctx),
            _libs: libs,
            gguf_native: OnceLock::new(),
            exl3: OnceLock::new(),
            mla_quest: OnceLock::new(),
            supports_simdgroup_matrix: mma_enabled,
            gemv_bf16,
            linear_bf16,
            gemm_mma_bf16,
            gemv_fp8,
            linear_fp8,
            gemm_mma_fp8,
            gemv_nvfp4,
            gemv_nvfp4_vec,
            gemv_nvfp4_had,
            linear_nvfp4,
            gemm_mma_nvfp4,
            gemm_mma_few_nvfp4,
            gemm_mma_few_bf16,
            gemm_mma_few_fp8,
            splitk_reduce_bf16,
            gemm_nax_bf16,
            embed_gather_scaled_bf16,
            rmsnorm_bf16,
            residual_add_rmsnorm_bf16,
            post_norm_residual_pre_norm_bf16,
            qk_norm_rope_paged_kv_append,
            qk_norm_rope_paged_kv_append_batch,
            paged_gqa_flash_decode,
            paged_gqa_flash_decode_batch,
            paged_gqa_prefill_causal,
            paged_gqa_steel_prefill_causal,
            paged_gqa_steel_prefill,
            sdpa_vector_2pass_stage1,
            sdpa_vector_2pass_reduce,
            qk_norm_rope_tq_kv_append,
            qk_norm_rope_tq_kv_append_batch,
            paged_gqa_tq_decode,
            paged_gqa_tq_decode_batch,
            paged_gqa_tq_prefill,
            logit_softcap_f32,
            mul_sigmoid_inplace_bf16,
            hadamard16_bf16,
            moe_route_and_shared_gate,
            moe_route_sigmoid_and_shared_gate,
            moe_group_active_experts,
            moe_up_act_bf16,
            moe_up_act_fp8,
            moe_up_act_nvfp4,
            moe_down_combine_bf16,
            moe_down_combine_fp8,
            moe_down_combine_nvfp4,
            moe_up_act_bf16_nr16,
            moe_up_act_fp8_nr16,
            moe_up_act_nvfp4_nr16,
            moe_down_combine_bf16_nr16,
            moe_down_combine_fp8_nr16,
            moe_down_combine_nvfp4_nr16,
            moe_reduce_bf16,
            lm_head_logits_bf16,
            lm_head_logits_fp8,
            lm_head_logits_nvfp4,
            lm_head_topk_stage1_bf16,
            lm_head_topk_stage1_fp8,
            lm_head_topk_stage1_nvfp4,
            lm_head_topk_reduce,
            qk_norm_rope_tree_kv_append,
            paged_gqa_tree_verify,
            spec_verify_reject_sample,
        })
    }
}

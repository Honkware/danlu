use crate::chat_cli::{
    CacheTableRow, ChatSession, ChatStreamPrinter, ChatVerbosity, SlashEffect, TurnSummary,
    format_bytes, format_cache_table, parse_slash_command,
};
use crate::chat_template::{
    ChatRenderOptions, encode_prompt_without_double_bos, prepare_run_prompt, render_chat_prompt,
    stop_strings,
};
use crate::config::{DanluConfig, render_toml_with_auto_budget};
use crate::draft_compat::{DrafterKind, validate_draft_compatibility};
use crate::eval_cli::run_ceiling_benchmark;
use crate::lifecycle::{
    ActiveModel, EngineSlot, LiveModelLoader, ModelTarget, block_on_async,
    discover_companion_mtp_gguf,
};
use crate::metal_checks::run_metal_checks;
use crate::ptx_checks::run_ptx_checks;
use crate::pull::{
    PullOptions, ResolveHfOptions, build_bulk_http_client, build_hub_http_client, download_file,
    fetch_hf_metadata_only, format_hf_repo_listing, hf_resolve_url, inspect_hf_repo_options,
    list_cached_models, parse_hf_spec, pull_hf_files, remove_cached_model, resolve_and_pull_hf,
    resolve_and_pull_hf_with_opts, resolve_hf_cache_dir, resolve_hf_tree_and_files_with_opts,
    safe_join_rel, validate_rel_path,
};
use crate::qwen4_cli::{
    CliSpecMode, Qwen4CliArgs, bench_qwen4_metal, bench_qwen4_with_dflash, is_qwen4_model_dir,
    parity_qwen4_metal, parity_qwen4_with_dflash,
};
use crate::tool_stream::{ToolStreamEmitter, Utf8ChunkDecoder};
use anyhow::{Context, Result, bail};
use danlu_ir::model::{ArchitectureKind, LayerKind, ModelConfig};
use danlu_ir::quant::SmartQuantPolicy;
use danlu_ir::vram::{
    CardClass, CardReading, HardwareProbe, HostHardwareProfile, LinuxSysfsProbe,
    SyntheticHardwareProbe, load_config_from_dir, plan_vram,
};
use danlu_quant::Tokenizer;
use danlu_quant::blocks::{
    QuantFormat, quantize_row_iq4ks, quantize_row_nvfp4_gguf, quantize_row_q4k,
    quantize_row_q8k_into, repack_iq4ks_to_r4, repack_nvfp4_gguf_to_row_major, repack_q4k_to_r4,
};
use danlu_quant::kv_codec::{IsoQuantKvCodec, KvCodec};
use danlu_quant::matmul::{MatmulScratch, QuantizedMatmul, ScalarMatmul, default_matmul};
use danlu_quant::ptx::build_all_unified_modules;
use danlu_quant::{
    Avx2Matmul, GgufArchive, PtxTarget, cuda_device_count, metal_device_count, probe_cuda_device,
    probe_metal_device,
};
use danlu_runtime::sampling::{SamplingParams, sample_logits_with_bias};
use danlu_runtime::suffix_spec::{DEFAULT_CORPUS_MAX_BYTES, SuffixCorpus};
use danlu_runtime::{
    BackendPreference, GuardAction, LoadedModel, LoopGuard, LoopGuardConfig, Qwen4Profile,
    TraceRecorder, UnifiedOptions, UnifiedQuantPref, generate_speculative_stream_with_policy,
    prompt_opens_thinking,
};
use danlu_sched::radix::{KV_PAGE_TOKENS, PhysicalPagePool, RadixState, RetainedPayload};
use danlu_sched::spec::{DraftPolicyKind, SplitMix64};
use danlu_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, MaskResult, TokenBitmask, TokTrie};
use danlu_verify::bench_guard::{
    BenchGuard, BenchRepInput, BenchSample, DecodeBenchConfig, WARMUP_REPS, WorkloadDigest,
    greedy_pick,
};
use danlu_verify::kernel_check::{CellRunConfig, CellSpec, CellTracker};
use danlu_verify::parity::{
    CalibrationBand, GeometryManifest, Verdict, compare_activation_dirs, compare_hidden_states,
    compare_logits,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Debug, Default)]
pub struct CliModelOptions {
    pub draft: Option<String>,
    pub draft_policy: DraftPolicyKind,
    pub offline: bool,
    pub refresh: bool,
    pub strict_vram: bool,
    pub no_loop_guard: bool,
    pub no_spec: bool,
    pub raw: bool,
    pub bench_ceiling: bool,
    pub thinking_budget: Option<usize>,
    pub suffix_corpus: Option<PathBuf>,
    pub ctx_checkpoints: bool,
    pub ser: Option<(usize, f32)>,
}

pub fn parse_ser_spec(raw: &str) -> Result<(usize, f32), String> {
    let trimmed = raw.trim();
    let Some((k_str, t_str)) = trimmed.split_once(':') else {
        return Err(format!(
            "invalid --ser value '{raw}': expected <k_min>:<threshold>, e.g. 4:0.05"
        ));
    };
    let k_min: usize = k_str
        .trim()
        .parse()
        .map_err(|_| format!("invalid --ser k_min '{k_str}'"))?;
    if k_min == 0 {
        return Err("--ser k_min must be >= 1".to_string());
    }
    let threshold: f32 = t_str
        .trim()
        .parse()
        .map_err(|_| format!("invalid --ser threshold '{t_str}'"))?;
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err("--ser threshold must be within [0.0, 1.0]".to_string());
    }
    Ok((k_min, threshold))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum CliUnifiedQuant {
    #[default]
    Auto,
    Bf16,
    Fp8,
    Nvfp4,
    Smart,
}

impl CliUnifiedQuant {
    pub const fn to_pref(self) -> UnifiedQuantPref {
        match self {
            Self::Auto | Self::Smart => UnifiedQuantPref::Auto,
            Self::Bf16 => UnifiedQuantPref::Bf16,
            Self::Fp8 => UnifiedQuantPref::Fp8,
            Self::Nvfp4 => UnifiedQuantPref::Nvfp4,
        }
    }

    pub fn smart_policy(self, nvfp4_preferred: bool) -> Option<SmartQuantPolicy> {
        (self == Self::Smart).then(|| {
            if nvfp4_preferred {
                SmartQuantPolicy::for_nvfp4()
            } else {
                SmartQuantPolicy::for_gguf_q4k()
            }
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum CliBackend {
    #[default]
    Auto,
    Cpu,
    Cuda,
    Metal,
}

impl CliBackend {
    pub const fn to_pref(self) -> BackendPreference {
        match self {
            Self::Auto => BackendPreference::Auto,
            Self::Cpu => BackendPreference::Cpu,
            Self::Cuda => BackendPreference::Cuda,
            Self::Metal => BackendPreference::Metal,
        }
    }
}

pub fn probe_hardware(synthetic: bool) -> HostHardwareProfile {
    if synthetic {
        return SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
            .probe()
            .expect("synthetic probe is infallible");
    }
    let mut hw = LinuxSysfsProbe
        .probe()
        .unwrap_or_else(|_| {
            SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
                .probe()
                .expect("synthetic fallback probe is infallible")
        });
    if hw.cards.is_empty() {
        let count = cuda_device_count();
        for idx in 0..count {
            if let Some(dev) = probe_cuda_device(idx) {
                hw.cards.push(CardReading {
                    index: idx as usize,
                    name: dev.name,
                    total_vram_bytes: dev.total_vram_bytes as u64,
                    free_vram_bytes: dev.free_vram_bytes as u64,
                    compute_capability: Some((dev.cc_major as u32, dev.cc_minor as u32)),
                    card_class: CardClass::from_vram_bytes(dev.total_vram_bytes as u64),
                });
            }
        }
        if !hw.cards.is_empty() && hw.pcie_bandwidth_gbps <= 0.0 {
            hw.pcie_bandwidth_gbps = 24.0;
        }
    }
    if hw.cards.is_empty() {
        let count = metal_device_count();
        for idx in 0..count {
            if let Some(dev) = probe_metal_device(idx) {
                let working_set = dev.recommended_max_working_set_bytes;
                hw.cards.push(CardReading {
                    index: idx,
                    name: dev.name,
                    total_vram_bytes: working_set,
                    free_vram_bytes: working_set,
                    compute_capability: None,
                    card_class: CardClass::from_vram_bytes(working_set),
                });
            }
        }
        if !hw.cards.is_empty() && hw.pcie_bandwidth_gbps <= 0.0 {
            hw.pcie_bandwidth_gbps = 400.0;
        }
    }
    hw
}

pub fn resolve_cli_model_target_and_id(
    spec: &str,
    draft: Option<&str>,
    synthetic: bool,
) -> Result<(String, ModelTarget)> {
    let trimmed = spec.trim();
    if synthetic || trimmed.starts_with("synthetic") {
        let target = ModelTarget::parse_with_draft(trimmed, draft, synthetic);
        return Ok((target.display_id(), target));
    }
    let resolved_draft = match draft.map(str::trim).filter(|s| !s.is_empty()) {
        Some(d) => match crate::local_models::resolve_local_spec(d)? {
            crate::local_models::LocalResolution::Local { path, .. } => {
                Some(path.to_string_lossy().into_owned())
            }
            crate::local_models::LocalResolution::Passthrough(s) => Some(s),
        },
        None => None,
    };
    match crate::local_models::resolve_local_spec(trimmed)? {
        crate::local_models::LocalResolution::Local { path, display_name } => {
            let base = ModelTarget::Path(path);
            let target = match resolved_draft {
                Some(d) => ModelTarget::WithDraft {
                    target: Box::new(base),
                    draft: d,
                },
                None => base,
            };
            Ok((display_name, target))
        }
        crate::local_models::LocalResolution::Passthrough(passthru) => {
            let target =
                ModelTarget::parse_with_draft(&passthru, resolved_draft.as_deref(), synthetic);
            Ok((target.display_id(), target))
        }
    }
}

fn resolve_hf_target_for_cli(
    spec: &str,
    offline: bool,
    refresh: bool,
) -> Result<PathBuf> {
    if !refresh
        && let crate::local_models::LocalResolution::Local { path, .. } =
            crate::local_models::resolve_local_spec(spec)?
    {
        return Ok(path);
    }
    let passthru = if refresh {
        spec.trim().to_string()
    } else {
        match crate::local_models::resolve_local_spec(spec)? {
            crate::local_models::LocalResolution::Local { path, .. } => return Ok(path),
            crate::local_models::LocalResolution::Passthrough(p) => p,
        }
    };
    if let Some(hf) = parse_hf_spec(&passthru) {
        let opts = ResolveHfOptions {
            offline,
            refresh,
            ..ResolveHfOptions::default()
        };
        let path = block_on_async(resolve_and_pull_hf(&hf, &opts))
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(path)
    } else {
        Ok(PathBuf::from(passthru))
    }
}

fn resolve_dflash_for_cli(
    target_path: &Path,
    draft_spec: Option<&str>,
    hw: &HostHardwareProfile,
    offline: bool,
    refresh: bool,
) -> Result<Option<PathBuf>> {
    let Some(raw) = draft_spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let resolve_opts = ResolveHfOptions {
        offline,
        refresh,
        ..ResolveHfOptions::default()
    };
    let (draft_hf, draft_meta) = match crate::local_models::resolve_local_spec(raw)? {
        crate::local_models::LocalResolution::Local { path, .. } => (None, path),
        crate::local_models::LocalResolution::Passthrough(passthru) => {
            let hf = parse_hf_spec(&passthru);
            let meta = if let Some(ref spec) = hf {
                block_on_async(fetch_hf_metadata_only(spec, &resolve_opts))
                    .map_err(|e| anyhow::anyhow!("{e}"))?
                    .map_err(|e| anyhow::anyhow!("{e}"))?
            } else {
                PathBuf::from(passthru)
            };
            (hf, meta)
        }
    };
    let report = validate_draft_compatibility(target_path, &draft_meta, hw)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    if !report.is_ok() {
        bail!("draft compatibility failed: {}", report.errors.join("; "));
    }
    for warn in &report.warnings {
        eprintln!("warning: {warn}");
    }
    let final_dir = if let Some(ref spec) = draft_hf {
        block_on_async(resolve_and_pull_hf(spec, &resolve_opts))
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .map_err(|e| anyhow::anyhow!("{e}"))?
    } else {
        draft_meta
    };
    match report.kind {
        DrafterKind::DFlash2 => Ok(Some(final_dir)),
        other => bail!("Q4 MoE target does not support drafter kind {other:?}"),
    }
}

fn load_active_for_cli(
    model_spec: &str,
    synthetic: bool,
    hw: &HostHardwareProfile,
    backend: CliBackend,
    unified_opts: &UnifiedOptions,
    qwen4: &Qwen4CliArgs,
    cli_opts: &CliModelOptions,
) -> Result<ActiveModel> {
    let loader = LiveModelLoader {
        qwen4_opts: qwen4.to_options(),
        unified_opts: unified_opts.clone(),
        backend: backend.to_pref(),
        resolve_opts: ResolveHfOptions {
            offline: cli_opts.offline,
            refresh: cli_opts.refresh,
            ..ResolveHfOptions::default()
        },
        strict_vram: cli_opts.strict_vram,
        draft_policy: if cli_opts.draft_policy != DraftPolicyKind::default() {
            cli_opts.draft_policy
        } else {
            qwen4.draft_policy.into()
        },
    };
    let (id, target) =
        resolve_cli_model_target_and_id(model_spec, cli_opts.draft.as_deref(), synthetic)?;
    let prepared = loader.prepare(&id, &target, hw).map_err(|e| anyhow::anyhow!("{e}"))?;
    loader.load(prepared, hw).map_err(|e| anyhow::anyhow!("{e}"))
}

pub fn load_model_for_cli(
    model_spec: Option<&str>,
    synthetic: bool,
    hw: &HostHardwareProfile,
    backend: CliBackend,
    unified_opts: &UnifiedOptions,
) -> Result<LoadedModel> {
    load_model_for_cli_opts(model_spec, synthetic, hw, backend, unified_opts, false, false)
}

fn attach_companion_mtp(path: &Path, unified_opts: &UnifiedOptions) -> UnifiedOptions {
    let mut opts = unified_opts.clone();
    if opts.spec_enabled
        && opts.companion_mtp_path.is_none()
        && let Some(mtp_path) = discover_companion_mtp_gguf(path)
    {
        tracing::info!(
            mtp_path = %mtp_path.display(),
            "attached companion MTP GGUF sidecar"
        );
        opts.companion_mtp_path = Some(mtp_path);
    }
    opts
}

pub(crate) fn load_model_for_cli_opts(
    model_spec: Option<&str>,
    synthetic: bool,
    hw: &HostHardwareProfile,
    backend: CliBackend,
    unified_opts: &UnifiedOptions,
    offline: bool,
    refresh: bool,
) -> Result<LoadedModel> {
    let pref = backend.to_pref();
    let target = match model_spec {
        Some(spec) => resolve_cli_model_target_and_id(spec, None, synthetic)?.1,
        None => ModelTarget::Synthetic(ArchitectureKind::DenseTransformer),
    };
    let loaded = match target {
        ModelTarget::Synthetic(arch) => LoadedModel::synthetic_tiny_with_backend(arch, hw, pref)?,
        ModelTarget::Hf(raw) => {
            if synthetic {
                LoadedModel::synthetic_tiny_with_backend(
                    ArchitectureKind::DenseTransformer,
                    hw,
                    pref,
                )?
            } else {
                let path = resolve_hf_target_for_cli(&raw, offline, refresh)?;
                let opts = attach_companion_mtp(&path, unified_opts);
                LoadedModel::open_path_with_options(&path, hw, pref, opts)?
            }
        }
        ModelTarget::Path(path) => {
            if synthetic {
                LoadedModel::synthetic_tiny_with_backend(
                    ArchitectureKind::DenseTransformer,
                    hw,
                    pref,
                )?
            } else {
                let opts = attach_companion_mtp(&path, unified_opts);
                let model = LoadedModel::open_path_with_options(&path, hw, pref, opts)?;
                crate::local_models::auto_remember_local_path(&path);
                model
            }
        }
        ModelTarget::WithDraft { target, .. } => match *target {
            ModelTarget::Synthetic(arch) => LoadedModel::synthetic_tiny_with_backend(arch, hw, pref)?,
            ModelTarget::Hf(raw) => {
                let path = resolve_hf_target_for_cli(&raw, offline, refresh)?;
                let opts = attach_companion_mtp(&path, unified_opts);
                LoadedModel::open_path_with_options(&path, hw, pref, opts)?
            }
            ModelTarget::Path(path) => {
                let opts = attach_companion_mtp(&path, unified_opts);
                let model = LoadedModel::open_path_with_options(&path, hw, pref, opts)?;
                crate::local_models::auto_remember_local_path(&path);
                model
            }
            ModelTarget::WithDraft { .. } => bail!("nested draft target is unsupported"),
        },
    };
    Ok(loaded)
}

fn push_cli_piece(
    out_text: &mut String,
    piece: &str,
    stop_seqs: &[String],
    on_piece: &mut impl FnMut(&str) -> Result<bool>,
) -> Result<bool> {
    if piece.is_empty() {
        return Ok(true);
    }
    let prev_len = out_text.len();
    out_text.push_str(piece);
    let mut earliest: Option<usize> = None;
    for s in stop_seqs {
        if s.is_empty() {
            continue;
        }
        let mut from = prev_len.saturating_sub(s.len().saturating_sub(1));
        while !out_text.is_char_boundary(from) {
            from -= 1;
        }
        if let Some(rel) = out_text[from..].find(s.as_str()) {
            let abs = from + rel;
            earliest = Some(earliest.map_or(abs, |cur| cur.min(abs)));
        }
    }
    if let Some(cut) = earliest {
        if cut > prev_len {
            let _ = on_piece(&out_text[prev_len..cut])?; // ignore: stop sequence reached; discard continuation bool.
        }
        out_text.truncate(cut);
        return Ok(false);
    }
    on_piece(piece)
}

struct CliTurnSummary {
    text: String,
    cached_tokens: usize,
    generated_tokens: u32,
    ttft_ms: f64,
    decode_tps: f64,
    backend_name: &'static str,
    drafted_tokens: usize,
    accepted_tokens: usize,
    hit_max_tokens: bool,
    vram_used_bytes: usize,
    vram_total_bytes: usize,
    profile: Option<Qwen4Profile>,
}

#[allow(clippy::too_many_arguments)]
fn generate_cli_turn(
    active: &ActiveModel,
    prompt_tokens: &[u32],
    max_tokens: u32,
    sampling: &SamplingParams,
    mut automaton: Option<&mut JsonSchemaAutomaton>,
    mut guard: Option<&mut LoopGuard>,
    stop_seqs: &[String],
    mut on_piece: impl FnMut(&str) -> Result<bool>,
) -> Result<CliTurnSummary> {
    let slot = 0u32;
    let mut utf8 = Utf8ChunkDecoder::default();
    let mut out_text = String::new();
    let mut generated_tokens = 0u32;
    let mut stopped_by_eos = false;
    let mut stopped_by_seq = false;
    let mut callback_err: Option<anyhow::Error> = None;

    if let Some(ref draft_mutex) = active.draft_model {
        let mut target = active.model.lock().unwrap_or_else(|p| p.into_inner());
        let mut draft = draft_mutex.lock().unwrap_or_else(|p| p.into_inner());
        let backend_name = target.backend_name();
        let cached_tokens = target.cache_probe(prompt_tokens).min(prompt_tokens.len());
        let bos_id = active.config.bos_token_id;
        let (_toks, stats) = generate_speculative_stream_with_policy(
            &mut target,
            &mut draft,
            slot,
            prompt_tokens,
            max_tokens as usize,
            4,
            active.draft_policy,
            sampling,
            automaton.as_deref_mut(),
            guard.as_deref_mut(),
            None,
            |tok| {
                if active.trie.is_eos(tok) || active.config.eos_token_ids.contains(&tok) {
                    stopped_by_eos = true;
                    return false;
                }
                generated_tokens += 1;
                let piece = if bos_id == Some(tok) {
                    String::new()
                } else if let Ok(bytes) = active.trie.token_bytes(tok) {
                    utf8.push(bytes)
                } else {
                    String::new()
                };
                match push_cli_piece(&mut out_text, &piece, stop_seqs, &mut on_piece) {
                    Ok(true) => true,
                    Ok(false) => {
                        stopped_by_seq = true;
                        false
                    }
                    Err(err) => {
                        callback_err = Some(err);
                        false
                    }
                }
            },
        )?;
        if let Some(err) = callback_err {
            return Err(err);
        }
        let tail = utf8.finish();
        if !tail.is_empty() {
            out_text.push_str(&tail);
            let _ = on_piece(&tail)?; // ignore: final UTF-8 tail completes generation turn.
        }
        let decode_steps = generated_tokens.saturating_sub(1);
        let decode_tps = if decode_steps > 0 && stats.decode_ms > 0.0 {
            (decode_steps as f64) / (stats.decode_ms / 1000.0)
        } else {
            0.0
        };
        let hit_max_tokens = max_tokens > 0
            && generated_tokens >= max_tokens
            && !stopped_by_eos
            && !stopped_by_seq
            && !stats.repetition_stopped;
        return Ok(CliTurnSummary {
            text: out_text,
            cached_tokens,
            generated_tokens,
            ttft_ms: stats.ttft_ms,
            decode_tps,
            backend_name,
            drafted_tokens: stats.drafted_tokens,
            accepted_tokens: stats.accepted_tokens,
            hit_max_tokens,
            vram_used_bytes: 0,
            vram_total_bytes: 0,
            profile: None,
        });
    }

    let mut model = active.model.lock().unwrap_or_else(|p| p.into_inner());
    let backend_name = model.backend_name();
    let cached_tokens = model.cache_probe(prompt_tokens).min(prompt_tokens.len());
    if model.supports_gpu_stream() {
        let bos_id = active.config.bos_token_id;
        if let Some((_toks, stats, report)) = model.try_generate_stream_with_guard(
            slot,
            prompt_tokens,
            max_tokens as usize,
            true,
            sampling,
            automaton.as_deref_mut(),
            false,
            guard.as_deref_mut(),
            None,
            |tok| {
                if active.trie.is_eos(tok) || active.config.eos_token_ids.contains(&tok) {
                    stopped_by_eos = true;
                    return false;
                }
                generated_tokens += 1;
                let piece = if bos_id == Some(tok) {
                    String::new()
                } else if let Ok(bytes) = active.trie.token_bytes(tok) {
                    utf8.push(bytes)
                } else {
                    String::new()
                };
                match push_cli_piece(&mut out_text, &piece, stop_seqs, &mut on_piece) {
                    Ok(true) => true,
                    Ok(false) => {
                        stopped_by_seq = true;
                        false
                    }
                    Err(err) => {
                        callback_err = Some(err);
                        false
                    }
                }
            },
        )? {
            model.reset_sequence(slot)?;
            if let Some(err) = callback_err {
                return Err(err);
            }
            let tail = utf8.finish();
            if !tail.is_empty() {
                out_text.push_str(&tail);
                let _ = on_piece(&tail)?; // ignore: final UTF-8 tail completes generation turn.
            }
            let hit_max_tokens = max_tokens > 0
                && generated_tokens >= max_tokens
                && !stopped_by_eos
                && !stopped_by_seq
                && !report.repetition_stopped;
            return Ok(CliTurnSummary {
                text: out_text,
                cached_tokens,
                generated_tokens,
                ttft_ms: stats.ttft_ms,
                decode_tps: stats.decode_tps,
                backend_name,
                drafted_tokens: 0,
                accepted_tokens: 0,
                hit_max_tokens,
                vram_used_bytes: stats.vram_used_bytes,
                vram_total_bytes: stats.vram_total_bytes,
                profile: stats.profile,
            });
        }
    }

    let vocab = model.tokenizer().vocab_size();
    let mut bitmask = TokenBitmask::new(vocab);
    let mut rng = SplitMix64(sampling.seed);
    let track_history = sampling.has_token_penalties() || sampling.has_dry() || guard.is_some();
    let mut history = if track_history {
        let mut v = Vec::with_capacity(prompt_tokens.len() + max_tokens as usize);
        v.extend_from_slice(prompt_tokens);
        v
    } else {
        Vec::new()
    };

    let t0 = Instant::now();
    let prefill_res = model.prefill(slot, prompt_tokens)?;
    let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t_decode = Instant::now();

    let mut cur_tok = 0u32;
    for step in 0..max_tokens {
        let guard_action = guard.as_deref().map(LoopGuard::next_action);
        if guard_action == Some(GuardAction::StopRepetition) {
            stopped_by_seq = true;
            break;
        }
        let step_logits_owned;
        let step_next_tok;
        let logits_ref: &[f32] = if step == 0 {
            step_next_tok = prefill_res.next_token;
            &prefill_res.logits
        } else {
            let step_res = model.decode_step(slot, cur_tok)?;
            step_next_tok = step_res.next_token;
            step_logits_owned = step_res.logits;
            &step_logits_owned
        };

        let mut active_bias = None;
        let mut forced_guard = None;
        if let Some(act) = guard_action {
            match act {
                GuardAction::ForceToken(ft) => forced_guard = Some(ft),
                GuardAction::BiasToken { token, bias } => active_bias = Some((token, bias)),
                GuardAction::Continue | GuardAction::StopRepetition => {}
            }
        }

        let mut is_forced_schema = false;
        let chosen_opt = if let Some(ft) = forced_guard {
            if let Some(auto) = automaton.as_deref_mut() {
                if auto.try_accept_token(ft)? {
                    Some(ft)
                } else {
                    None
                }
            } else {
                Some(ft)
            }
        } else if let Some(auto) = automaton.as_deref_mut() {
            match auto.compute_mask_into(&mut bitmask)? {
                MaskResult::Terminated => None,
                MaskResult::AllAllowed => sample_logits_with_bias(
                    logits_ref,
                    None,
                    None,
                    &history,
                    sampling,
                    active_bias,
                    &mut rng,
                ),
                MaskResult::ForcedTokens(toks) => {
                    is_forced_schema = true;
                    toks.first().copied()
                }
                MaskResult::Bitmask(_) => sample_logits_with_bias(
                    logits_ref,
                    Some(&bitmask),
                    None,
                    &history,
                    sampling,
                    active_bias,
                    &mut rng,
                ),
            }
        } else if sampling.temperature <= 0.0
            && !sampling.needs_full_logits(&history, active_bias)
        {
            Some(step_next_tok)
        } else {
            sample_logits_with_bias(
                logits_ref,
                None,
                None,
                &history,
                sampling,
                active_bias,
                &mut rng,
            )
        };

        let Some(chosen) = chosen_opt else {
            stopped_by_seq = true;
            break;
        };
        cur_tok = chosen;

        if forced_guard.is_none()
            && let Some(auto) = automaton.as_deref_mut()
            && !auto.try_accept_token(cur_tok)?
        {
            stopped_by_seq = true;
            break;
        }
        if model.config().eos_token_ids.contains(&cur_tok)
            || model.tokenizer().eos_id() == Some(cur_tok)
        {
            stopped_by_eos = true;
            break;
        }

        generated_tokens += 1;
        if track_history {
            history.push(cur_tok);
        }
        let piece = if let Some(bytes) = model.tokenizer().token_bytes(cur_tok) {
            if let Ok(tok_str) = std::str::from_utf8(bytes)
                && stop_seqs.iter().any(|stop| *stop == tok_str)
            {
                stopped_by_seq = true;
                break;
            }
            if bytes.is_ascii() && model.tokenizer().decode(&[cur_tok]).is_empty() {
                String::new()
            } else {
                utf8.push(bytes)
            }
        } else {
            model.tokenizer().decode(&[cur_tok])
        };

        if !push_cli_piece(&mut out_text, &piece, stop_seqs, &mut on_piece)? {
            stopped_by_seq = true;
            break;
        }
        if let Some(g) = guard.as_deref_mut()
            && g.observe_token(cur_tok, &piece, is_forced_schema) == GuardAction::StopRepetition
        {
            stopped_by_seq = true;
            break;
        }
        if let Some(auto) = automaton.as_deref()
            && auto.is_accepting()
            && matches!(
                auto.accepted_bytes()
                    .iter()
                    .rev()
                    .find(|b| !b.is_ascii_whitespace()),
                Some(b'}' | b']')
            )
        {
            stopped_by_seq = true;
            break;
        }
    }

    let decode_sec = t_decode.elapsed().as_secs_f64().max(1e-6);
    let decode_steps = generated_tokens.saturating_sub(1);
    let decode_tps = if decode_steps > 0 {
        (decode_steps as f64) / decode_sec
    } else {
        0.0
    };
    let tail = utf8.finish();
    if !tail.is_empty() {
        out_text.push_str(&tail);
        let _ = on_piece(&tail)?; // ignore: final UTF-8 tail completes generation turn.
    }
    model.reset_sequence(slot)?;

    let hit_max_tokens =
        max_tokens > 0 && generated_tokens >= max_tokens && !stopped_by_eos && !stopped_by_seq;
    Ok(CliTurnSummary {
        text: out_text,
        cached_tokens,
        generated_tokens,
        ttft_ms,
        decode_tps,
        backend_name,
        drafted_tokens: 0,
        accepted_tokens: 0,
        hit_max_tokens,
        vram_used_bytes: 0,
        vram_total_bytes: 0,
        profile: None,
    })
}

pub fn load_suffix_corpus_for_cli(path: &Path, tok: &Tokenizer) -> Result<SuffixCorpus> {
    match SuffixCorpus::load_mmap(path, DEFAULT_CORPUS_MAX_BYTES) {
        Ok(corpus) => Ok(corpus),
        Err(_) => {
            let text = fs::read_to_string(path)
                .with_context(|| format!("read suffix corpus {}", path.display()))?;
            let tokens = tok.encode(&text, false);
            Ok(SuffixCorpus::new(&tokens))
        }
    }
}

pub fn resolve_run_prompt(explicit: Option<&str>) -> Result<String> {
    use std::io::Read as _;
    if let Some(p) = explicit {
        return Ok(p.to_string());
    }
    if !std::io::stdin().is_terminal() {
        let mut buf = String::new();
        std::io::stdin().read_to_string(&mut buf)?;
        let trimmed = buf.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }
    Ok(String::from("Hello"))
}

struct LoadSpinner {
    stop: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl LoadSpinner {
    fn start(label: &str) -> Self {
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        if !std::io::stderr().is_terminal() {
            return Self { stop, handle: None };
        }
        let stop_bg = Arc::clone(&stop);
        let msg = label.to_string();
        let handle = std::thread::spawn(move || {
            const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
            let start = Instant::now();
            let mut idx = 0usize;
            while !stop_bg.load(std::sync::atomic::Ordering::Relaxed) {
                let elapsed = start.elapsed().as_secs_f32();
                let frame = FRAMES[idx % FRAMES.len()];
                let _ = write!(
                    std::io::stderr(),
                    "\r\x1b[2m{frame} Loading {msg} ({elapsed:.1}s)\x1b[0m\x1b[K"
                ); // ignore: best-effort spinner frame on stderr.
                let _ = std::io::stderr().flush(); // ignore: best-effort spinner flush on stderr.
                idx = idx.wrapping_add(1);
                std::thread::sleep(std::time::Duration::from_millis(80));
            }
            let _ = write!(std::io::stderr(), "\r\x1b[K"); // ignore: best-effort spinner clear on stderr.
            let _ = std::io::stderr().flush(); // ignore: best-effort spinner flush on stderr.
        });
        Self {
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for LoadSpinner {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join(); // ignore: spinner thread exit errors cannot propagate from Drop.
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_once(
    model_spec: &str,
    prompt: Option<&str>,
    max_tokens: u32,
    temperature: f32,
    schema_arg: Option<&str>,
    synthetic: bool,
    backend: CliBackend,
    quant: CliUnifiedQuant,
    max_slots: usize,
    qwen4: &Qwen4CliArgs,
    cli_opts: &CliModelOptions,
) -> Result<()> {
    let resolved_prompt = resolve_run_prompt(prompt)?;
    let prompt = resolved_prompt.as_str();
    let hw = probe_hardware(synthetic);
    let unified_opts = UnifiedOptions {
        device_ordinal: 0,
        max_seq_len: qwen4.max_seq,
        max_slots: max_slots.clamp(1, 32),
        quant: quant.to_pref(),
        kv_cache: qwen4.kv_cache.to_unified(),
        use_graphs: !qwen4.no_graphs,
        use_pdl: !qwen4.no_pdl,
        memory_budget_bytes: qwen4.memory_budget_bytes(),
        spec_enabled: !cli_opts.no_spec && qwen4.spec != CliSpecMode::Off,
        companion_mtp_path: None,
        dflash_dir: None,
    };
    let active = {
        let _spinner = LoadSpinner::start(model_spec);
        load_active_for_cli(
            model_spec,
            synthetic,
            &hw,
            backend,
            &unified_opts,
            qwen4,
            cli_opts,
        )?
    };
    if let Some(policy) = quant.smart_policy(probe_cuda_device(0).is_some()) {
        tracing::info!(
            bulk_fmt = ?policy.tier2_format,
            "SmartQuantPolicy enabled"
        );
    }
    let _suffix_corpus = if let Some(ref corpus_path) = cli_opts.suffix_corpus {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        let corpus = load_suffix_corpus_for_cli(corpus_path, model.tokenizer())?;
        tracing::info!(tokens = corpus.len(), path = %corpus_path.display(), "loaded suffix corpus");
        Some(corpus)
    } else {
        None
    };
    if cli_opts.ctx_checkpoints {
        tracing::info!("recurrent GDN context checkpoints enabled (256-token stride)");
    }
    if let Some((k_min, thresh)) = cli_opts.ser {
        tracing::info!(k_min, threshold = thresh, "smart expert reduction configured");
    }

    let mut automaton = if let Some(raw_or_path) = schema_arg {
        let schema_str = if raw_or_path.trim_start().starts_with('{') {
            raw_or_path.to_string()
        } else {
            fs::read_to_string(raw_or_path)
                .with_context(|| format!("read schema file {raw_or_path}"))?
        };
        Some(JsonSchemaAutomaton::new(&schema_str, Arc::clone(&active.trie))?)
    } else {
        None
    };

    let prompt_str = prepare_run_prompt(
        &active.chat_template,
        prompt,
        cli_opts.raw,
        cli_opts.thinking_budget,
    );
    let stop_seqs: Vec<String> = if cli_opts.raw {
        Vec::new()
    } else {
        stop_strings(active.chat_template.family)
            .iter()
            .map(|s| (*s).to_string())
            .collect()
    };
    let mut prompt_tokens = {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        if cli_opts.raw {
            model.tokenizer().encode(&prompt_str, true)
        } else {
            encode_prompt_without_double_bos(model.tokenizer(), &prompt_str)
        }
    };
    if prompt_tokens.is_empty() {
        prompt_tokens.push(active.config.bos_token_id.unwrap_or(0));
    }

    let starts_in_thinking = prompt_opens_thinking(&prompt_str, &active.thinking_tags);
    let mut guard = (!cli_opts.no_loop_guard).then(|| {
        LoopGuard::new(
            LoopGuardConfig {
                enabled: true,
                thinking_budget: cli_opts.thinking_budget,
                ..LoopGuardConfig::default()
            },
            active.thinking_tags.clone(),
            starts_in_thinking,
        )
    });
    let mut sampling = qwen4.to_interactive_sampling_params(temperature);
    if sampling.has_dry() && sampling.dry_sequence_breakers.is_empty() {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        sampling.dry_sequence_breakers =
            crate::qwen4_cli::default_dry_sequence_breakers(model.tokenizer());
    }
    let t_total = Instant::now();
    let stdout_tty = std::io::stdout().is_terminal();
    let mut emitter = if starts_in_thinking {
        ToolStreamEmitter::new_in_thinking(
            &active.thinking_tags.open_text,
            &active.thinking_tags.close_text,
        )
    } else {
        ToolStreamEmitter::with_thinking_tags(
            &active.thinking_tags.open_text,
            &active.thinking_tags.close_text,
        )
    };
    let mut printer = ChatStreamPrinter::with_verbosity(stdout_tty, ChatVerbosity::Default);
    let mut streamed_any = false;
    let summary = generate_cli_turn(
        &active,
        &prompt_tokens,
        max_tokens,
        &sampling,
        automaton.as_mut(),
        guard.as_mut(),
        &stop_seqs,
        |piece| {
            if !piece.is_empty() {
                streamed_any = true;
                let mut out = std::io::stdout().lock();
                for ev in emitter.push_str(piece) {
                    printer.push_event(&ev, &mut out)?;
                }
                out.flush()?;
            }
            Ok(true)
        },
    )?;
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    if streamed_any {
        let mut out = std::io::stdout().lock();
        for ev in emitter.finish() {
            printer.push_event(&ev, &mut out)?;
        }
        printer.finish(&mut out)?;
        out.flush()?;
    } else {
        println!("{}", summary.text);
    }
    if summary.drafted_tokens > 0 {
        eprintln!(
            "backend={} prompt_tokens={} generated_tokens={} drafted={} accepted={} ttft_ms={:.3} decode_tps={:.2} total_ms={:.3}",
            summary.backend_name,
            prompt_tokens.len(),
            summary.generated_tokens,
            summary.drafted_tokens,
            summary.accepted_tokens,
            summary.ttft_ms,
            summary.decode_tps,
            total_ms
        );
    } else {
        eprintln!(
            "backend={} prompt_tokens={} generated_tokens={} ttft_ms={:.3} decode_tps={:.2} total_ms={:.3}",
            summary.backend_name,
            prompt_tokens.len(),
            summary.generated_tokens,
            summary.ttft_ms,
            summary.decode_tps,
            total_ms
        );
    }
    if qwen4.profile {
        if summary.vram_total_bytes > 0 {
            let gib = 1024.0 * 1024.0 * 1024.0;
            eprintln!(
                "vram_used_gib={:.2} vram_total_gib={:.2}",
                (summary.vram_used_bytes as f64) / gib,
                (summary.vram_total_bytes as f64) / gib
            );
        }
        if let Some(ref prof) = summary.profile
            && prof.steps > 0
        {
            let s = prof.steps as f64;
            eprintln!(
                "profile_ms_per_step embed_ple={:.3} gr_mix={:.3} gdn={:.3} qsa={:.3} moe={:.3} lm_head={:.3} dflash={:.3} commit={:.3} hc_survive_pct={:.2}",
                prof.embed_ple_ms / s,
                prof.gr_mix_ms / s,
                prof.gdn_ms / s,
                prof.qsa_ms / s,
                prof.moe_ms / s,
                prof.lm_head_ms / s,
                prof.dflash_ms / s,
                prof.commit_ms / s,
                prof.hypercone_surviving_pct
            );
        }
    }
    Ok(())
}

fn resolve_chat_thinking_budget(
    explicit: Option<usize>,
    enable_thinking: bool,
    turn_max: u32,
) -> Option<usize> {
    if !enable_thinking {
        Some(0)
    } else if let Some(b) = explicit {
        Some(b)
    } else if turn_max >= 512 {
        let m = turn_max as usize;
        Some((m * 3 / 4).min(m - 256))
    } else {
        Some((turn_max as usize) / 2)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn chat_cmd(
    model_spec: &str,
    system: Option<String>,
    max_tokens: u32,
    temperature: f32,
    enable_thinking: bool,
    synthetic: bool,
    backend: CliBackend,
    quant: CliUnifiedQuant,
    max_slots: usize,
    qwen4: &Qwen4CliArgs,
    cli_opts: &CliModelOptions,
) -> Result<()> {
    let hw = probe_hardware(synthetic);
    let unified_opts = UnifiedOptions {
        device_ordinal: 0,
        max_seq_len: qwen4.max_seq,
        max_slots: max_slots.clamp(1, 32),
        quant: quant.to_pref(),
        kv_cache: qwen4.kv_cache.to_unified(),
        use_graphs: !qwen4.no_graphs,
        use_pdl: !qwen4.no_pdl,
        memory_budget_bytes: qwen4.memory_budget_bytes(),
        spec_enabled: !cli_opts.no_spec && qwen4.spec != CliSpecMode::Off,
        companion_mtp_path: None,
        dflash_dir: None,
    };
    let active = {
        let _spinner = LoadSpinner::start(model_spec);
        load_active_for_cli(
            model_spec,
            synthetic,
            &hw,
            backend,
            &unified_opts,
            qwen4,
            cli_opts,
        )?
    };
    if let Some(policy) = quant.smart_policy(probe_cuda_device(0).is_some()) {
        tracing::info!(
            bulk_fmt = ?policy.tier2_format,
            "SmartQuantPolicy enabled"
        );
    }
    let _suffix_corpus = if let Some(ref corpus_path) = cli_opts.suffix_corpus {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        let corpus = load_suffix_corpus_for_cli(corpus_path, model.tokenizer())?;
        tracing::info!(tokens = corpus.len(), path = %corpus_path.display(), "loaded suffix corpus");
        Some(corpus)
    } else {
        None
    };
    if cli_opts.ctx_checkpoints {
        tracing::info!("recurrent GDN context checkpoints enabled (256-token stride)");
    }
    if let Some((k_min, thresh)) = cli_opts.ser {
        tracing::info!(k_min, threshold = thresh, "smart expert reduction configured");
    }

    let mut session = ChatSession::new(system, enable_thinking);
    let is_tty = io::stdin().is_terminal();
    let err_is_tty = io::stderr().is_terminal();
    let mut printer = ChatStreamPrinter::with_verbosity(io::stdout().is_terminal(), session.verbosity);
    let stop_seqs: Vec<String> = stop_strings(active.chat_template.family)
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let mut sampling = qwen4.to_interactive_sampling_params(temperature);
    let backend_label = {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        if sampling.has_dry() && sampling.dry_sequence_breakers.is_empty() {
            sampling.dry_sequence_breakers =
                crate::qwen4_cli::default_dry_sequence_breakers(model.tokenizer());
        }
        model.backend_name()
    };
    eprintln!(
        "danlu {} {} ({})  [/help for commands, Ctrl-C to interrupt turn]",
        env!("CARGO_PKG_VERSION"),
        active.id,
        backend_label
    );
    let mut active_temp = temperature;
    let mut active_max_tokens = max_tokens;
    let mut total_turns = 0usize;
    let mut total_prompt_toks = 0usize;
    let mut total_gen_toks = 0usize;

    let history_path = crate::chat_cli::chat_history_path();
    let mut rl_editor = if is_tty {
        let mut ed = rustyline::Editor::<
            crate::chat_cli::SlashCompleter,
            rustyline::history::DefaultHistory,
        >::new()?;
        ed.set_helper(Some(crate::chat_cli::SlashCompleter));
        if let Some(ref hp) = history_path {
            let _ = ed.load_history(hp); // ignore: history file may not exist yet.
        }
        Some(ed)
    } else {
        None
    };

    let stdin = io::stdin();
    let mut pipe_reader = (!is_tty).then(|| io::BufReader::new(stdin.lock()));
    let mut line = String::new();
    let mut pending_prompt: Option<String> = None;

    loop {
        let user_input = if let Some(retry_prompt) = pending_prompt.take() {
            retry_prompt
        } else if let Some(ref mut ed) = rl_editor {
            match ed.readline("danlu> ") {
                Ok(raw) => {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let _ = ed.add_history_entry(trimmed); // ignore: history ring insert is best-effort.
                    trimmed.to_string()
                }
                Err(rustyline::error::ReadlineError::Interrupted) => {
                    eprintln!("^C");
                    continue;
                }
                Err(rustyline::error::ReadlineError::Eof) => break,
                Err(e) => return Err(e.into()),
            }
        } else {
            line.clear();
            let Some(ref mut reader) = pipe_reader else {
                break;
            };
            if reader.read_line(&mut line)? == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            trimmed.to_string()
        };

        if let Some(cmd_res) = parse_slash_command(&user_input) {
            match cmd_res {
                Ok(cmd) => match session.apply_command(&cmd) {
                    SlashEffect::Output(msg) => {
                        printer.set_verbosity(session.verbosity);
                        println!("{msg}");
                    }
                    SlashEffect::SetTemp(t) => {
                        active_temp = t;
                        sampling.temperature = t;
                        println!("Temperature set to {active_temp:.2}.");
                    }
                    SlashEffect::SetMaxTokens(n) => {
                        active_max_tokens = n;
                        println!("Max tokens per turn set to {active_max_tokens}.");
                    }
                    SlashEffect::Retry => {
                        if let Some(prev_user) = session.pop_last_exchange() {
                            pending_prompt = Some(prev_user);
                        } else {
                            eprintln!("No previous user turn to retry.");
                        }
                    }
                    SlashEffect::Save(path) => {
                        let turns_json: Vec<serde_json::Value> = session
                            .turns
                            .iter()
                            .map(|m| json!({ "role": m.role, "content": m.content }))
                            .collect();
                        let payload = json!({
                            "model": active.id,
                            "system_prompt": session.system_prompt,
                            "enable_thinking": session.enable_thinking,
                            "turns": turns_json,
                        });
                        if let Some(parent) = Path::new(&path).parent()
                            && !parent.as_os_str().is_empty()
                        {
                            fs::create_dir_all(parent)?;
                        }
                        fs::write(&path, serde_json::to_string_pretty(&payload)?)?;
                        println!("Saved {} message(s) to {path}.", session.turns.len());
                    }
                    SlashEffect::Load(path) => {
                        let raw = fs::read_to_string(&path)
                            .with_context(|| format!("read chat transcript {path}"))?;
                        let val: serde_json::Value = serde_json::from_str(&raw)?;
                        session.clear();
                        if let Some(sys) = val.get("system_prompt").and_then(|v| v.as_str()) {
                            session.set_system(sys);
                        }
                        if let Some(turns) = val.get("turns").and_then(|v| v.as_array()) {
                            for item in turns {
                                let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("user");
                                let content = item.get("content").and_then(|v| v.as_str()).unwrap_or("");
                                if role == "assistant" {
                                    session.push_assistant(content);
                                } else if role == "user" {
                                    session.push_user(content);
                                }
                            }
                        }
                        println!("Loaded {} message(s) from {path}.", session.turns.len());
                    }
                    SlashEffect::Stats => {
                        println!(
                            "Model: {} ({}) | Turns: {} | Prompt toks: {} | Gen toks: {} | Temp: {:.2} | Max toks: {} | Thinking: {}",
                            active.id,
                            backend_label,
                            total_turns,
                            total_prompt_toks,
                            total_gen_toks,
                            active_temp,
                            active_max_tokens,
                            if session.enable_thinking { "on" } else { "off" }
                        );
                    }
                    SlashEffect::Exit => break,
                },
                Err(msg) => eprintln!("{msg}"),
            }
            continue;
        }

        session.push_user(&user_input);
        let prompt_str = render_chat_prompt(
            &active.chat_template,
            &session.messages(),
            &ChatRenderOptions {
                tools: None,
                enable_thinking: Some(session.enable_thinking),
                reasoning_effort: None,
                add_generation_prompt: true,
            },
        );
        let starts_in_thinking = prompt_opens_thinking(&prompt_str, &active.thinking_tags);
        let mut prompt_tokens = {
            let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
            encode_prompt_without_double_bos(model.tokenizer(), &prompt_str)
        };
        if prompt_tokens.is_empty() {
            prompt_tokens.push(active.config.bos_token_id.unwrap_or(0));
        }
        let max_ctx = active.config.max_seq_len as usize;
        if prompt_tokens.len() >= max_ctx {
            eprintln!(
                "prompt exceeds context length ({} >= {max_ctx}); use /clear to reset conversation",
                prompt_tokens.len()
            );
            continue;
        }
        let turn_max = active_max_tokens.min((max_ctx - prompt_tokens.len()) as u32);

        let mut emitter = if starts_in_thinking {
            ToolStreamEmitter::new_in_thinking(
                &active.thinking_tags.open_text,
                &active.thinking_tags.close_text,
            )
        } else {
            ToolStreamEmitter::with_thinking_tags(
                &active.thinking_tags.open_text,
                &active.thinking_tags.close_text,
            )
        };
        let eff_budget = resolve_chat_thinking_budget(
            cli_opts.thinking_budget,
            session.enable_thinking,
            turn_max,
        );
        let mut guard = (!cli_opts.no_loop_guard).then(|| {
            LoopGuard::new(
                LoopGuardConfig {
                    enabled: true,
                    thinking_budget: eff_budget,
                    ..LoopGuardConfig::default()
                },
                active.thinking_tags.clone(),
                starts_in_thinking,
            )
        });

        let cancel_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let cancel_watch = Arc::clone(&cancel_flag);
        let cancel_task = tokio::runtime::Handle::try_current().ok().map(|handle| {
            handle.spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    cancel_watch.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            })
        });

        let t_turn = Instant::now();
        let mut stdout = io::stdout().lock();
        let turn_res = generate_cli_turn(
            &active,
            &prompt_tokens,
            turn_max,
            &sampling,
            None,
            guard.as_mut(),
            &stop_seqs,
            |piece| {
                if cancel_flag.load(std::sync::atomic::Ordering::Relaxed) {
                    return Ok(false);
                }
                for ev in emitter.push_str(piece) {
                    printer.push_event(&ev, &mut stdout)?;
                }
                Ok(!cancel_flag.load(std::sync::atomic::Ordering::Relaxed))
            },
        )?;
        if let Some(t) = cancel_task {
            t.abort();
        }
        for ev in emitter.finish() {
            printer.push_event(&ev, &mut stdout)?;
        }
        printer.finish(&mut stdout)?;
        drop(stdout);
        let was_interrupted = cancel_flag.load(std::sync::atomic::Ordering::Relaxed);
        if was_interrupted {
            eprintln!("[interrupted]");
        }

        total_turns += 1;
        total_prompt_toks += prompt_tokens.len();
        total_gen_toks += turn_res.generated_tokens as usize;

        if turn_res.hit_max_tokens {
            let mut err_out = io::stderr().lock();
            if printer.answer_text().is_empty() && !printer.thinking_text().is_empty() {
                writeln!(
                    err_out,
                    "[truncated: reached max_tokens={turn_max} while thinking; pass --max-tokens or --thinking-budget]"
                )?;
            } else {
                writeln!(
                    err_out,
                    "[truncated: reached max_tokens={turn_max}; pass --max-tokens to allow longer replies]"
                )?;
            }
        }

        let thinking_tokens = if printer.thinking_text().is_empty() || turn_res.generated_tokens == 0
        {
            0
        } else {
            let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
            model
                .tokenizer()
                .encode(printer.thinking_text(), false)
                .len()
                .clamp(1, turn_res.generated_tokens as usize)
        };
        let turn_summary = TurnSummary {
            model: active.id.clone(),
            prompt_tokens: prompt_tokens.len(),
            cached_tokens: turn_res.cached_tokens,
            generated_tokens: turn_res.generated_tokens as usize,
            elapsed: t_turn.elapsed(),
            thinking_tokens,
        };
        if let Some(footer) = session.format_turn_footer(&turn_summary) {
            let mut err_out = io::stderr().lock();
            if err_is_tty {
                writeln!(err_out, "\x1b[2m{footer}\x1b[0m")?;
            } else {
                writeln!(err_out, "{footer}")?;
            }
        }

        let reply = if !printer.answer_text().is_empty() {
            printer.answer_text().to_string()
        } else {
            turn_res.text
        };
        printer.reset();
        session.push_assistant(reply);
    }

    if let (Some(ed), Some(hp)) = (rl_editor.as_mut(), history_path.as_ref()) {
        if let Some(parent) = hp.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = fs::create_dir_all(parent); // ignore: history cache dir creation is best-effort.
        }
        let _ = ed.save_history(hp); // ignore: persisting chat history is best-effort.
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub async fn pull_cmd(
    spec_raw: &str,
    revision: Option<&str>,
    files: &[String],
    out_dir: Option<&Path>,
    offline: bool,
    refresh: bool,
    list: bool,
    with_mtp: bool,
    json_out: bool,
) -> Result<()> {
    if list {
        let listing =
            inspect_hf_repo_options(spec_raw, revision, &PullOptions::default()).await?;
        if json_out {
            println!("{}", serde_json::to_string_pretty(&listing)?);
        } else {
            print!("{}", format_hf_repo_listing(&listing));
        }
        return Ok(());
    }

    if let Some(mut spec) = parse_hf_spec(spec_raw) {
        if let Some(rev) = revision {
            validate_rel_path(rev)?;
            spec.revision = rev.to_string();
        }
        if spec.quant_tag.is_none()
            && spec.filename.is_none()
            && files.is_empty()
            && !json_out
            && !offline
            && io::stdin().is_terminal()
            && io::stdout().is_terminal()
            && let Ok(listing) =
                inspect_hf_repo_options(&spec.repo_id, Some(&spec.revision), &PullOptions::default())
                    .await
        {
            let choices: Vec<(String, String)> = if listing.gguf_quants.len() >= 2 {
                listing
                    .gguf_quants
                    .iter()
                    .map(|q| {
                        (
                            q.name.clone(),
                            format!(
                                "{} ({}, {} shard(s))",
                                q.name,
                                format_bytes(q.total_bytes),
                                q.shards
                            ),
                        )
                    })
                    .collect()
            } else if listing.branches.len() >= 2 {
                listing
                    .branches
                    .iter()
                    .map(|b| (b.name.clone(), b.name.clone()))
                    .collect()
            } else {
                Vec::new()
            };
            if choices.len() >= 2 {
                eprintln!("Available quantizations for {}:", spec.repo_id);
                for (idx, (_, label)) in choices.iter().enumerate() {
                    eprintln!("  [{:>2}] {label}", idx + 1);
                }
                eprint!("Select quantization [1-{}] (default 1): ", choices.len());
                let _ = io::stderr().flush(); // ignore: prompt flush on stderr is best-effort.
                let mut pick = String::new();
                if io::stdin().read_line(&mut pick).is_ok() {
                    let chosen = pick
                        .trim()
                        .parse::<usize>()
                        .ok()
                        .and_then(|n| n.checked_sub(1))
                        .and_then(|i| choices.get(i))
                        .unwrap_or(&choices[0]);
                    spec.quant_tag = Some(chosen.0.clone());
                }
            }
        }
        if out_dir.is_none() && files.is_empty() {
            let opts = ResolveHfOptions {
                pull: PullOptions::default(),
                cache_dir: resolve_hf_cache_dir(),
                offline,
                refresh,
            };
            let snapshot_path = resolve_and_pull_hf_with_opts(&spec, &opts, with_mtp).await?;
            if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "repo_id": spec.repo_id,
                        "revision": spec.revision,
                        "quant_tag": spec.quant_tag,
                        "filename": spec.filename,
                        "with_mtp": with_mtp,
                        "snapshot_path": snapshot_path.display().to_string(),
                        "cache_dir": opts.cache_dir.display().to_string(),
                    }))?
                );
            } else {
                let tag = spec
                    .quant_tag
                    .as_deref()
                    .or(spec.filename.as_deref())
                    .unwrap_or(spec.revision.as_str());
                println!("Ready: {} ({tag})", spec.repo_id);
                println!("  Path: {}", snapshot_path.display());
                println!("  Next: danlu chat {spec_raw}");
            }
            return Ok(());
        }

        let dir = out_dir.map(PathBuf::from).unwrap_or_else(|| {
            PathBuf::from("models").join(spec.repo_id.replace('/', "--"))
        });
        let pull_opts = PullOptions::default();
        if files.is_empty() {
            let hub_client = build_hub_http_client()?;
            let bulk_client = build_bulk_http_client()?;
            let resolved =
                resolve_hf_tree_and_files_with_opts(&hub_client, &pull_opts, &spec, with_mtp)
                    .await?;
            let mut summary = Vec::with_capacity(resolved.selected.len());
            let mut total_bytes = 0u64;
            for entry in &resolved.selected {
                let dest = safe_join_rel(&dir, &entry.path)?;
                let url = hf_resolve_url(
                    &pull_opts.base_url,
                    &spec.repo_id,
                    &resolved.effective_revision,
                    &entry.path,
                )?;
                let o = download_file(
                    &bulk_client,
                    &url,
                    &dest,
                    entry.lfs.as_ref().map(|l| l.oid.as_str()),
                    &pull_opts,
                )
                .await?;
                total_bytes = total_bytes.saturating_add(o.total_bytes);
                summary.push(json!({
                    "path": o.dest_path.display().to_string(),
                    "total_bytes": o.total_bytes,
                    "bytes_downloaded": o.bytes_downloaded,
                    "segments_total": o.segments_total,
                    "segments_resumed": o.segments_resumed,
                    "sha256": o.sha256_hex,
                }));
            }
            if json_out {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!(
                    "Downloaded {} file(s) ({}) into {}",
                    summary.len(),
                    format_bytes(total_bytes),
                    dir.display()
                );
            }
            return Ok(());
        }

        let outcomes =
            pull_hf_files(&spec.repo_id, &spec.revision, files, &dir, &pull_opts).await?;
        let total_bytes: u64 = outcomes.iter().map(|o| o.total_bytes).sum();
        let summary: Vec<serde_json::Value> = outcomes
            .iter()
            .map(|o| {
                json!({
                    "path": o.dest_path.display().to_string(),
                    "total_bytes": o.total_bytes,
                    "bytes_downloaded": o.bytes_downloaded,
                    "segments_total": o.segments_total,
                    "segments_resumed": o.segments_resumed,
                    "sha256": o.sha256_hex,
                })
            })
            .collect();
        if json_out {
            println!("{}", serde_json::to_string_pretty(&summary)?);
        } else {
            println!(
                "Downloaded {} file(s) ({}) into {}",
                outcomes.len(),
                format_bytes(total_bytes),
                dir.display()
            );
        }
        return Ok(());
    }

    validate_rel_path(spec_raw)?;
    let rev = revision.unwrap_or("main");
    let dir = out_dir.map(PathBuf::from).unwrap_or_else(|| {
        let sanitized = spec_raw.replace('/', "--");
        PathBuf::from("models").join(sanitized)
    });
    let outcomes = pull_hf_files(spec_raw, rev, files, &dir, &PullOptions::default()).await?;
    let total_bytes: u64 = outcomes.iter().map(|o| o.total_bytes).sum();
    let summary: Vec<serde_json::Value> = outcomes
        .iter()
        .map(|o| {
            json!({
                "path": o.dest_path.display().to_string(),
                "total_bytes": o.total_bytes,
                "bytes_downloaded": o.bytes_downloaded,
                "segments_total": o.segments_total,
                "segments_resumed": o.segments_resumed,
                "sha256": o.sha256_hex,
            })
        })
        .collect();
    if json_out {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "Downloaded {} file(s) ({}) into {}",
            outcomes.len(),
            format_bytes(total_bytes),
            dir.display()
        );
    }
    Ok(())
}

pub fn cache_list_cmd(json_out: bool) -> Result<()> {
    let cache_dir = resolve_hf_cache_dir();
    let entries = list_cached_models(&cache_dir)?;
    if json_out {
        let payload: Vec<serde_json::Value> = entries
            .iter()
            .map(|e| {
                json!({
                    "repo_id": e.repo_id,
                    "revision": e.revision,
                    "snapshot_path": e.snapshot_path.display().to_string(),
                    "total_bytes": e.total_bytes,
                    "files": e.files,
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&payload)?);
    } else {
        let rows: Vec<CacheTableRow> = entries
            .into_iter()
            .map(|e| CacheTableRow {
                repo_id: e.repo_id,
                revision: e.revision,
                total_bytes: e.total_bytes,
                files: e.files,
                snapshot_path: e.snapshot_path.display().to_string(),
            })
            .collect();
        print!("{}", format_cache_table(&rows));
    }
    Ok(())
}

pub fn cache_rm_cmd(target: &str) -> Result<()> {
    let cache_dir = resolve_hf_cache_dir();
    let removed = remove_cached_model(&cache_dir, target)?;
    println!("Removed {removed} cached snapshot(s) for {target}.");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn bench_cmd(
    model_spec: Option<&str>,
    synthetic: bool,
    reps: usize,
    out_json: Option<&Path>,
    out_csv: Option<&Path>,
    trace_dir: Option<&Path>,
    backend: CliBackend,
    quant: CliUnifiedQuant,
    max_slots: usize,
    qwen4: &Qwen4CliArgs,
    cli_opts: &CliModelOptions,
    json_out: bool,
) -> Result<()> {
    let reps = reps.max(1);
    let use_synth = synthetic || model_spec.is_none();
    let hw = probe_hardware(use_synth);
    let resolved_path = match model_spec {
        Some(spec) if !use_synth => {
            Some(resolve_hf_target_for_cli(spec, cli_opts.offline, cli_opts.refresh)?)
        }
        _ => None,
    };
    if !cli_opts.bench_ceiling
        && !use_synth
        && let Some(ref path) = resolved_path
        && is_qwen4_model_dir(path)
    {
        if matches!(backend, CliBackend::Auto | CliBackend::Cuda)
            && (backend == CliBackend::Cuda || probe_cuda_device(0).is_some())
        {
            let dflash_dir = resolve_dflash_for_cli(
                path,
                cli_opts.draft.as_deref(),
                &hw,
                cli_opts.offline,
                cli_opts.refresh,
            )?;
            return bench_qwen4_with_dflash(
                path,
                reps,
                out_json,
                out_csv,
                qwen4,
                dflash_dir.as_deref(),
            );
        }
        if matches!(backend, CliBackend::Auto | CliBackend::Metal)
            && (backend == CliBackend::Metal || probe_metal_device(0).is_some())
        {
            return bench_qwen4_metal(path, reps, out_json, out_csv, qwen4);
        }
    }
    let spec_str = resolved_path
        .as_ref()
        .map(|p| p.display().to_string());
    let unified_opts = UnifiedOptions {
        device_ordinal: 0,
        max_seq_len: qwen4.max_seq,
        max_slots: max_slots.clamp(1, 32),
        quant: quant.to_pref(),
        kv_cache: qwen4.kv_cache.to_unified(),
        use_graphs: !qwen4.no_graphs,
        use_pdl: !qwen4.no_pdl,
        memory_budget_bytes: qwen4.memory_budget_bytes(),
        spec_enabled: !cli_opts.no_spec && qwen4.spec != CliSpecMode::Off,
        companion_mtp_path: None,
        dflash_dir: None,
    };

    let t_load = Instant::now();
    let active_opt = if !use_synth
        && cli_opts.draft.is_some()
        && let Some(spec) = model_spec
    {
        Some(load_active_for_cli(
            spec,
            false,
            &hw,
            backend,
            &unified_opts,
            qwen4,
            cli_opts,
        )?)
    } else {
        None
    };
    let mut owned_model = if active_opt.is_none() {
        Some(load_model_for_cli_opts(
            spec_str.as_deref(),
            use_synth,
            &hw,
            backend,
            &unified_opts,
            cli_opts.offline,
            cli_opts.refresh,
        )?)
    } else {
        None
    };
    let mut guard_opt = active_opt
        .as_ref()
        .map(|a| a.model.lock().unwrap_or_else(|p| p.into_inner()));
    let model: &mut LoadedModel = match (&mut guard_opt, &mut owned_model) {
        (Some(g), _) => g,
        (None, Some(m)) => m,
        _ => unreachable!(),
    };
    if cli_opts.bench_ceiling {
        let report = run_ceiling_benchmark(model, reps, 32)?;
        let report_json = serde_json::to_string_pretty(&report)?;
        if let Some(path) = out_json {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            fs::write(path, &report_json)?;
        }
        if let Some(path) = out_csv {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            let mut csv = String::from(
                "category,plain_t0_tps,spec_t0_tps,speedup_t0,plain_t07_tps,spec_t07_tps,speedup_t07,spec_roofline_pct,greedy_exact,max_kl_temp07\n",
            );
            for c in &report.categories {
                csv.push_str(&format!(
                    "{},{:.2},{:.2},{:.3},{:.2},{:.2},{:.3},{:.2},{},{:.6}\n",
                    c.category,
                    c.plain_t0_tps,
                    c.spec_t0_tps,
                    c.speedup_t0,
                    c.plain_t07_tps,
                    c.spec_t07_tps,
                    c.speedup_t07,
                    c.spec_roofline_pct,
                    c.greedy_exact_match,
                    c.max_kl_temp07
                ));
            }
            fs::write(path, csv)?;
        }
        eprintln!(
            "[ceiling] backend={} quant={} active={:.2}GiB t1_roof={:.1}tok/s flatness_8={:.2}x flatness_16={:.2}x plain_t0={:.2} spec_t0={:.2} roofline={:.1}% hindsight={:.2}({:.1}%) greedy_exact={} max_kl_t07={:.6}",
            report.backend,
            report.quant_mode,
            report.active_weight_gib,
            report.theoretical_t1_tps,
            report.verify_flatness_8_over_1,
            report.verify_flatness_16_over_1,
            report.mean_plain_t0_tps,
            report.mean_spec_t0_tps,
            report.mean_spec_roofline_pct,
            report.hindsight_best_tok_per_s,
            report.live_vs_hindsight_ratio * 100.0,
            report.greedy_exact_all,
            report.max_kl_temp07
        );
        println!("{report_json}");
        return Ok(());
    }
    let cold_start_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let prompt = qwen4
        .bench_prompt
        .as_deref()
        .unwrap_or("Explain quantized KV cache paging and radix prefix reuse briefly.");
    let mut prompt_tokens = model.tokenizer().encode(prompt, true);
    if prompt_tokens.is_empty() {
        prompt_tokens.push(model.config().bos_token_id.unwrap_or(0));
    }

    let bench_cfg = DecodeBenchConfig {
        max_new_tokens: qwen4.bench_tokens.max(1) as u32,
        temperature: 0.0,
        top_p: 1.0,
        batch_size: 1,
        seed: 42,
    };

    let mut recorder = TraceRecorder::new();
    let mut trace_clock_us = 0u64;

    // Run required discarded warmup pass before measured reps.
    for _ in 0..WARMUP_REPS {
        let slot = 0u32;
        model.reset_sequence(slot)?;
        let pre = model.prefill(slot, &prompt_tokens)?;
        let mut tok = pre.next_token;
        for _ in 1..bench_cfg.max_new_tokens {
            let st = model.decode_step(slot, tok)?;
            tok = st.next_token;
        }
        model.reset_sequence(slot)?;
    }

    let kv_width = model.config().num_kv_heads as usize * model.config().head_dim as usize;
    let mut rep_inputs = Vec::with_capacity(reps);
    for rep_idx in 0..reps {
        let slot = 0u32;
        model.reset_sequence(slot)?;
        let seq_len = model.sequence_len(slot)?;
        let cache_probe = danlu_verify::bench_guard::CacheProbe {
            seq_len,
            k_width: kv_width,
            v_width: kv_width,
            positions: (0..seq_len).collect(),
            host_kv_checked: true,
        };

        let t_pre = Instant::now();
        let pre = model.prefill(slot, &prompt_tokens)?;
        let prefill_sec = t_pre.elapsed().as_secs_f64().max(1e-6);
        let ttft_ms = prefill_sec * 1000.0;
        let prefill_tps = (prompt_tokens.len() as f64) / prefill_sec;
        let pre_dur_us = (prefill_sec * 1e6).max(1.0) as u64;
        recorder.span(
            "prefill",
            "prefill_batch1",
            "host",
            trace_clock_us,
            pre_dur_us,
            json!({ "rep": rep_idx, "tokens": prompt_tokens.len() }),
        );
        model.record_trace_span(
            "prefill",
            "prefill_batch1",
            "host",
            trace_clock_us,
            pre_dur_us,
            json!({ "rep": rep_idx, "tokens": prompt_tokens.len() }),
        );
        trace_clock_us += pre_dur_us;

        let mut greedy_tokens = Vec::with_capacity(bench_cfg.max_new_tokens as usize);
        let first = greedy_pick(&pre.logits).unwrap_or(pre.next_token);
        greedy_tokens.push(first);

        let t_dec = Instant::now();
        let mut cur = first;
        for _ in 1..bench_cfg.max_new_tokens {
            let step = model.decode_step(slot, cur)?;
            let next = greedy_pick(&step.logits).unwrap_or(step.next_token);
            greedy_tokens.push(next);
            cur = next;
        }
        let decode_sec = t_dec.elapsed().as_secs_f64().max(1e-6);
        let decode_tps = ((greedy_tokens.len().saturating_sub(1)).max(1) as f64) / decode_sec;
        let dec_dur_us = (decode_sec * 1e6).max(1.0) as u64;
        recorder.span(
            "decode",
            "decode_loop",
            "host",
            trace_clock_us,
            dec_dur_us,
            json!({ "rep": rep_idx, "tokens": greedy_tokens.len() }),
        );
        model.record_trace_span(
            "decode",
            "decode_loop",
            "host",
            trace_clock_us,
            dec_dur_us,
            json!({ "rep": rep_idx, "tokens": greedy_tokens.len() }),
        );
        trace_clock_us += dec_dur_us;

        model.reset_sequence(slot)?;
        let digest = WorkloadDigest::compute(&prompt_tokens, &greedy_tokens, &bench_cfg);
        rep_inputs.push(BenchRepInput {
            sample: BenchSample {
                cold_start_ms: if rep_idx == 0 { cold_start_ms } else { 0.0 },
                ttft_ms,
                decode_tps,
                prefill_tps,
                greedy_tokens,
            },
            cache_probe,
            digest,
        });
    }

    let receipt = BenchGuard::validate(WARMUP_REPS, true, &rep_inputs)?;
    let receipt_json = receipt.to_json()?;

    if let Some(path) = out_json {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, &receipt_json)?;
    }
    if let Some(path) = out_csv {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, receipt.to_csv())?;
    }
    if let Some(dir) = trace_dir {
        fs::create_dir_all(dir)?;
        recorder.write_perfetto_json(&dir.join("trace.json"))?;
        model.export_trace(&dir.join("runtime_trace.json"))?;
    }

    if json_out {
        println!("{receipt_json}");
    } else {
        let model_label = model_spec.unwrap_or("synthetic");
        println!(
            "Benchmark: {model_label} ({reps} reps, {} prompt toks, {} gen toks)",
            prompt_tokens.len(),
            bench_cfg.max_new_tokens
        );
        println!(
            "  Prefill:    {:>8.2} tok/s  (mean TTFT {:.2} ms)",
            receipt.mean_prefill_tps, receipt.mean_ttft_ms
        );
        println!("  Decode:     {:>8.2} tok/s", receipt.mean_decode_tps);
        println!("  Cold start: {:>8.2} ms", receipt.mean_cold_start_ms);
    }

    if model.is_cuda() {
        let slot = 0u32;
        let bench_steps =
            64u32.min((4096usize.saturating_sub(prompt_tokens.len())).max(1) as u32);
        model.reset_sequence(slot)?;
        let pre_eager = model.prefill(slot, &prompt_tokens)?;
        let (eager_toks, eager_ms) =
            model.decode_greedy_loop(slot, pre_eager.next_token, bench_steps, false)?;
        model.reset_sequence(slot)?;
        let pre_graph = model.prefill(slot, &prompt_tokens)?;
        let (graph_toks, graph_ms) =
            model.decode_greedy_loop(slot, pre_graph.next_token, bench_steps, true)?;
        model.reset_sequence(slot)?;
        let tokens_match =
            pre_eager.next_token == pre_graph.next_token && eager_toks == graph_toks;
        if !tokens_match {
            bail!("GPU Eager vs CUDA Graph decode mismatch over {bench_steps} steps");
        }
        let eager_tps = (bench_steps as f64) / (eager_ms / 1000.0).max(1e-9);
        let graph_tps = (bench_steps as f64) / (graph_ms / 1000.0).max(1e-9);
        let speedup = graph_tps / eager_tps.max(1e-9);
        eprintln!(
            "gpu_decode_{bench_steps} backend={} eager_tps={eager_tps:.2} graph_tps={graph_tps:.2} speedup={speedup:.2}x tokens_match={tokens_match}",
            model.backend_name()
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn parity_cmd(
    model_spec: Option<&str>,
    synthetic: bool,
    reference_dir: Option<&Path>,
    dump_layers: Option<&Path>,
    geometry_path: Option<&Path>,
    backend: CliBackend,
    compare_cpu_gpu: bool,
    quant: CliUnifiedQuant,
    max_slots: usize,
    qwen4: &Qwen4CliArgs,
    cli_opts: &CliModelOptions,
) -> Result<()> {
    let use_synth = synthetic || model_spec.is_none();
    let hw = probe_hardware(use_synth);
    let resolved_path = match model_spec {
        Some(spec) if !use_synth => {
            Some(resolve_hf_target_for_cli(spec, cli_opts.offline, cli_opts.refresh)?)
        }
        _ => None,
    };
    if !use_synth
        && !compare_cpu_gpu
        && reference_dir.is_none()
        && let Some(ref path) = resolved_path
        && is_qwen4_model_dir(path)
    {
        if matches!(backend, CliBackend::Auto | CliBackend::Cuda)
            && (backend == CliBackend::Cuda || probe_cuda_device(0).is_some())
        {
            let dflash_dir = resolve_dflash_for_cli(
                path,
                cli_opts.draft.as_deref(),
                &hw,
                cli_opts.offline,
                cli_opts.refresh,
            )?;
            return parity_qwen4_with_dflash(path, qwen4, dflash_dir.as_deref());
        }
        if matches!(backend, CliBackend::Auto | CliBackend::Metal)
            && (backend == CliBackend::Metal || probe_metal_device(0).is_some())
        {
            return parity_qwen4_metal(path, qwen4);
        }
    }
    let spec = resolved_path.as_ref().map(|p| p.display().to_string());
    let unified_opts = UnifiedOptions {
        device_ordinal: 0,
        max_seq_len: qwen4.max_seq,
        max_slots: max_slots.clamp(1, 32),
        quant: quant.to_pref(),
        kv_cache: qwen4.kv_cache.to_unified(),
        use_graphs: !qwen4.no_graphs,
        use_pdl: !qwen4.no_pdl,
        memory_budget_bytes: qwen4.memory_budget_bytes(),
        spec_enabled: !cli_opts.no_spec && qwen4.spec != CliSpecMode::Off,
        companion_mtp_path: None,
        dflash_dir: None,
    };

    if compare_cpu_gpu {
        let gpu_backend = match backend {
            CliBackend::Cuda => {
                if probe_cuda_device(0).is_none() {
                    bail!("--compare-cpu-gpu requires an active CUDA GPU");
                }
                CliBackend::Cuda
            }
            CliBackend::Metal => {
                if probe_metal_device(0).is_none() {
                    bail!("--compare-cpu-gpu requires an active Metal GPU");
                }
                CliBackend::Metal
            }
            CliBackend::Cpu => bail!("--compare-cpu-gpu cannot use --backend cpu"),
            CliBackend::Auto => {
                if probe_cuda_device(0).is_some() {
                    CliBackend::Cuda
                } else if probe_metal_device(0).is_some() {
                    CliBackend::Metal
                } else {
                    bail!("--compare-cpu-gpu requires an active CUDA or Metal GPU");
                }
            }
        };
        let mut cpu_model = load_model_for_cli_opts(
            spec.as_deref(),
            use_synth,
            &hw,
            CliBackend::Cpu,
            &unified_opts,
            cli_opts.offline,
            cli_opts.refresh,
        )?;
        let mut gpu_model = load_model_for_cli_opts(
            spec.as_deref(),
            use_synth,
            &hw,
            gpu_backend,
            &unified_opts,
            cli_opts.offline,
            cli_opts.refresh,
        )?;

        let mut prompt_tokens = cpu_model.tokenizer().encode("parity probe prompt", true);
        if prompt_tokens.is_empty() {
            prompt_tokens.push(cpu_model.config().bos_token_id.unwrap_or(0));
        }

        let cpu_hidden = cpu_model.extract_hidden_states(&prompt_tokens)?;
        let gpu_hidden = gpu_model.extract_hidden_states(&prompt_tokens)?;

        cpu_model.reset_sequence(0)?;
        let cpu_pre = cpu_model.prefill(0, &prompt_tokens)?;
        gpu_model.reset_sequence(0)?;
        let gpu_pre = gpu_model.prefill(0, &prompt_tokens)?;

        let quant_mode = gpu_model.quant_mode();
        let band = CalibrationBand::for_quant_mode(quant_mode);
        let logits_parity = compare_logits(&cpu_pre.logits, &gpu_pre.logits, &band, 0)?;
        let hidden_parity = compare_hidden_states(&cpu_hidden, &gpu_hidden)?;
        let hidden_dim = cpu_model.config().hidden_size as usize;
        let last_off = cpu_hidden.len().saturating_sub(hidden_dim);
        let last_token_hidden_parity =
            compare_hidden_states(&cpu_hidden[last_off..], &gpu_hidden[last_off..])?;

        let steps = 8u32;
        let (cpu_tokens, _) = cpu_model.decode_greedy_loop(0, cpu_pre.next_token, steps, false)?;
        cpu_model.reset_sequence(0)?;

        gpu_model.reset_sequence(0)?;
        let gpu_eager_pre = gpu_model.prefill(0, &prompt_tokens)?;
        let (gpu_eager_tokens, _) =
            gpu_model.decode_greedy_loop(0, gpu_eager_pre.next_token, steps, false)?;

        gpu_model.reset_sequence(0)?;
        let gpu_graph_pre = gpu_model.prefill(0, &prompt_tokens)?;
        let (gpu_graph_tokens, _) =
            gpu_model.decode_greedy_loop(0, gpu_graph_pre.next_token, steps, true)?;
        gpu_model.reset_sequence(0)?;

        let cpu_gpu_exact_match =
            cpu_pre.next_token == gpu_pre.next_token && cpu_tokens == gpu_eager_tokens;
        let eager_graph_exact_match = gpu_eager_pre.next_token == gpu_graph_pre.next_token
            && gpu_eager_tokens == gpu_graph_tokens;

        let out = json!({
            "quant_mode": quant_mode,
            "calibration_band": band,
            "prompt_tokens": prompt_tokens,
            "prefill_next_token": {
                "cpu": cpu_pre.next_token,
                "gpu": gpu_pre.next_token,
            },
            "logits_parity": logits_parity,
            "hidden_parity": hidden_parity,
            "last_token_hidden_parity": last_token_hidden_parity,
            "cpu_tokens": cpu_tokens,
            "gpu_eager_tokens": gpu_eager_tokens,
            "gpu_graph_tokens": gpu_graph_tokens,
            "cpu_gpu_exact_match": cpu_gpu_exact_match,
            "eager_graph_exact_match": eager_graph_exact_match,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        let parity_failed = if quant_mode == "nvfp4" {
            logits_parity.verdict == Verdict::Wrong
                || logits_parity.cosine_sim < 0.95
                || !logits_parity.argmax_in_ref_topk
                || last_token_hidden_parity.cosine_sim < 0.95
                || hidden_parity.cosine_sim < 0.85
                || !eager_graph_exact_match
        } else {
            logits_parity.verdict == Verdict::Wrong
                || hidden_parity.verdict == Verdict::Wrong
                || !eager_graph_exact_match
        };
        if parity_failed {
            bail!("CPU vs GPU differential parity check failed");
        }
        return Ok(());
    }

    let mut model = load_model_for_cli(spec.as_deref(), use_synth, &hw, backend, &unified_opts)?;

    let swa = model
        .config()
        .layer_kinds
        .iter()
        .find_map(|k| match *k {
            LayerKind::SlidingWindowAttention { window } => Some(window),
            _ => None,
        })
        .unwrap_or(0);
    let cand_geom = GeometryManifest::from_model_config(
        model.config(),
        model.config().head_dim,
        swa,
        format!("{:?}", model.vram_plan().weight_format),
    )?;
    let expected_geom = if let Some(gp) = geometry_path {
        let g = GeometryManifest::from_file(gp)?;
        g.verify_dimensions_match(&cand_geom)?;
        Some(g)
    } else {
        None
    };

    let mut prompt_tokens = model.tokenizer().encode("parity probe prompt", true);
    if prompt_tokens.is_empty() {
        prompt_tokens.push(model.config().bos_token_id.unwrap_or(0));
    }

    let hidden = model.extract_hidden_states(&prompt_tokens)?;
    model.reset_sequence(0)?;
    let step_res = model.prefill(0, &prompt_tokens)?;
    model.reset_sequence(0)?;

    let mut temp_dump: Option<PathBuf> = None;
    let active_dump_dir = if let Some(dir) = dump_layers {
        Some(dir.to_path_buf())
    } else if reference_dir.is_some() {
        let p = std::env::temp_dir().join(format!("danlu_parity_{}", std::process::id()));
        temp_dump = Some(p.clone());
        Some(p)
    } else {
        None
    };

    if let Some(dir) = &active_dump_dir {
        fs::create_dir_all(dir)?;
        fs::write(dir.join("geometry.manifest"), cand_geom.to_kv_string())?;
        write_f32_le(&dir.join("hidden_states.bin"), &hidden)?;
        write_f32_le(&dir.join("logits.bin"), &step_res.logits)?;
        let mut manifest_tsv = String::from("name\tfile\tlen\n");
        // ignore: fmt::Write for String is infallible.
        let _ = writeln!(manifest_tsv, "hidden_states\thidden_states.bin\t{}", hidden.len());
        // ignore: fmt::Write for String is infallible.
        let _ = writeln!(manifest_tsv, "logits\tlogits.bin\t{}", step_res.logits.len());
        fs::write(dir.join("manifest.tsv"), manifest_tsv)?;
    }

    if let Some(ref_dir) = reference_dir {
        let cand_dir = active_dump_dir.as_ref().expect("candidate dump dir created");
        let report = compare_activation_dirs(
            ref_dir,
            cand_dir,
            expected_geom.as_ref(),
            &CalibrationBand::default(),
        )?;
        if let Some(tmp) = &temp_dump {
            let _ = fs::remove_dir_all(tmp); // ignore: temporary comparison folder cleanup.
        }
        println!("{}", serde_json::to_string_pretty(&report)?);
        if report.worst_verdict == Verdict::Wrong {
            bail!("parity check failed with Verdict::Wrong");
        }
        return Ok(());
    }

    let self_report = compare_logits(
        &step_res.logits,
        &step_res.logits,
        &CalibrationBand::default(),
        0,
    )?;
    let out = json!({
        "backend": model.backend_name(),
        "geometry": cand_geom,
        "hidden_len": hidden.len(),
        "logits_len": step_res.logits.len(),
        "self_parity": self_report,
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    if self_report.verdict == Verdict::Wrong {
        bail!("self parity check returned Verdict::Wrong");
    }
    Ok(())
}

fn write_f32_le(path: &Path, vals: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes)?;
    Ok(())
}

pub fn kernel_check_cmd(
    fast: bool,
    only: Option<&str>,
    require_manifest: bool,
    json_out: bool,
) -> Result<()> {
    let has_cuda_driver = danlu_quant::CudaDriverContext::open(0).is_ok();
    let has_metal_driver = danlu_quant::MetalContext::open(0).is_ok();
    let mut manifest = vec![
        CellSpec { name: "ptx.static_oracle_all_targets".into(), required: true },
        CellSpec { name: "msl.static_oracle".into(), required: true },
        CellSpec { name: "quant.q4k_r4_roundtrip".into(), required: true },
        CellSpec { name: "quant.iq4ks_r4_roundtrip".into(), required: true },
        CellSpec { name: "quant.nvfp4_matmul".into(), required: true },
        CellSpec { name: "quant.matmul_q4k_q8k".into(), required: true },
        CellSpec { name: "kv.isoprot_4b".into(), required: true },
        CellSpec { name: "sched.radix_prefix".into(), required: true },
        CellSpec { name: "verify.json_automaton".into(), required: true },
        CellSpec { name: "runtime.synthetic_dense".into(), required: true },
        CellSpec { name: "runtime.synthetic_moe".into(), required: false },
        CellSpec { name: "runtime.synthetic_hybrid_gdn".into(), required: false },
        CellSpec { name: "runtime.spec_verify_parity".into(), required: true },
    ];
    if has_cuda_driver {
        for name in [
            "ptx.module_jit_all",
            "ptx.linear_nvfp4_parity",
            "ptx.linear_fp8_parity",
            "ptx.gr_ple_parity",
            "ptx.gdn_chronostate_parity",
            "ptx.qsa_sparse_parity",
            "ptx.moe_dedup_parity",
            "ptx.exl3_moe_parity",
            "ptx.hypercone_exact_parity",
            "ptx.dflash2_block_parity",
            "ptx.transformer_parity",
        ] {
            manifest.push(CellSpec {
                name: name.into(),
                required: true,
            });
        }
    }
    if has_metal_driver {
        for name in [
            "metal.shader_compile_all",
            "metal.linear_parity",
            "metal.gguf_native_parity",
            "metal.exl3_parity",
            "metal.transformer_parity",
            "metal.tq_kv_parity",
            "metal.gdn_fused_parity",
            "metal.qwen4_parity",
            "metal.mla_quest_parity",
        ] {
            manifest.push(CellSpec {
                name: name.into(),
                required: true,
            });
        }
    }

    let csv_filters: Option<Vec<String>> = only.and_then(|s| {
        if s.contains(',') {
            Some(
                s.split(',')
                    .map(|item| item.trim().to_string())
                    .filter(|item| !item.is_empty())
                    .collect(),
            )
        } else {
            None
        }
    });
    let cfg = CellRunConfig {
        only: if csv_filters.is_some() {
            None
        } else {
            only.map(ToString::to_string)
        },
        fast,
        require_manifest,
    };
    let mut tracker = CellTracker::new(manifest, cfg)?;

    let matches_filter = |name: &str| -> bool {
        match &csv_filters {
            None => true,
            Some(pats) => pats.iter().any(|p| name.contains(p.as_str())),
        }
    };

    if matches_filter("ptx.static_oracle_all_targets") {
        tracker.run_cell("ptx.static_oracle_all_targets", || {
            for target in [
                PtxTarget::Sm80,
                PtxTarget::Sm89,
                PtxTarget::Sm90a,
                PtxTarget::Sm120a,
            ] {
                let modules = build_all_unified_modules(target);
                if modules.len() != 9 || modules.iter().any(|(_, ptx)| ptx.is_empty()) {
                    return Err(format!(
                        "expected 9 non-empty unified PTX modules for {:?}, got {}",
                        target,
                        modules.len()
                    ));
                }
            }
            Ok(())
        })?;
    }

    if matches_filter("quant.q4k_r4_roundtrip") {
        tracker.run_cell("quant.q4k_r4_roundtrip", || {
            let mut src = vec![0.0f32; 4 * 256];
            for (i, slot) in src.iter_mut().enumerate() {
                *slot = ((i % 97) as f32 - 48.0) * 0.03125;
            }
            let q4 = quantize_row_q4k(&src).map_err(|e| e.to_string())?;
            let r4 = repack_q4k_to_r4(&q4, 4, 256).map_err(|e| e.to_string())?;
            let mut d_q4 = [0.0f32; 256];
            let mut d_r4 = [0.0f32; 1024];
            r4[0].dequantize_block(&mut d_r4).map_err(|e| e.to_string())?;
            for row in 0..4 {
                q4[row].dequantize_block(&mut d_q4).map_err(|e| e.to_string())?;
                for c in 0..256 {
                    if (d_q4[c] - d_r4[row * 256 + c]).abs() > 1e-6 {
                        return Err(format!("Q4K_R4 mismatch at ({row}, {c})"));
                    }
                }
            }
            Ok(())
        })?;
    }

    if matches_filter("quant.iq4ks_r4_roundtrip") {
        tracker.run_cell("quant.iq4ks_r4_roundtrip", || {
            let mut src = vec![0.0f32; 4 * 256];
            for (i, slot) in src.iter_mut().enumerate() {
                *slot = ((i % 73) as f32 - 36.0) * 0.04;
            }
            let iq = quantize_row_iq4ks(&src).map_err(|e| e.to_string())?;
            let r4 = repack_iq4ks_to_r4(&iq, 4, 256).map_err(|e| e.to_string())?;
            let mut d_iq = [0.0f32; 256];
            let mut d_r4 = [0.0f32; 1024];
            r4[0].dequantize_block(&mut d_r4).map_err(|e| e.to_string())?;
            for row in 0..4 {
                iq[row].dequantize_block(&mut d_iq).map_err(|e| e.to_string())?;
                for c in 0..256 {
                    if (d_iq[c] - d_r4[row * 256 + c]).abs() > 1e-6 {
                        return Err(format!("IQ4_KS_R4 mismatch at ({row}, {c})"));
                    }
                }
            }
            Ok(())
        })?;
    }

    if matches_filter("quant.nvfp4_matmul") {
        tracker.run_cell("quant.nvfp4_matmul", || {
            let w: Vec<f32> = (0..128).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
            let x: Vec<f32> = (0..128).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();
            let nv = quantize_row_nvfp4_gguf(&w).map_err(|e| e.to_string())?;
            let _rm = repack_nvfp4_gguf_to_row_major(&nv).map_err(|e| e.to_string())?;
            let mut scratch = MatmulScratch::default();
            let mm = default_matmul();
            let fast_dot = mm.dot_nvfp4_f32(&nv, &x, &mut scratch).map_err(|e| e.to_string())?;
            let ref_dot = ScalarMatmul
                .dot_nvfp4_f32(&nv, &x, &mut scratch)
                .map_err(|e| e.to_string())?;
            if (fast_dot - ref_dot).abs() > 1e-3 {
                return Err(format!("nvfp4 dot mismatch: {fast_dot} vs {ref_dot}"));
            }
            Ok(())
        })?;
    }

    if matches_filter("quant.matmul_q4k_q8k") {
        tracker.run_cell("quant.matmul_q4k_q8k", || {
            let w: Vec<f32> = (0..512).map(|i| ((i % 31) as f32 - 15.0) * 0.05).collect();
            let x: Vec<f32> = (0..512).map(|i| ((i % 23) as f32 - 11.0) * 0.07).collect();
            let q4 = quantize_row_q4k(&w).map_err(|e| e.to_string())?;
            let mut scratch = MatmulScratch::default();
            quantize_row_q8k_into(&x, &mut scratch.q8k_buf).map_err(|e| e.to_string())?;
            let mut dummy = MatmulScratch::default();
            let mm = default_matmul();
            let got = mm
                .dot_q4k_q8k(&q4, &scratch.q8k_buf, &mut dummy)
                .map_err(|e| e.to_string())?;
            let expected = ScalarMatmul
                .dot_q4k_q8k(&q4, &scratch.q8k_buf, &mut dummy)
                .map_err(|e| e.to_string())?;
            if (got - expected).abs() > 1e-2 {
                return Err(format!("q4k_q8k dot mismatch: {got} vs {expected}"));
            }
            Ok(())
        })?;
    }

    if matches_filter("kv.isoprot_4b") {
        tracker.run_cell("kv.isoprot_4b", || {
            let codec = IsoQuantKvCodec::new(4, 4, false, 0xA74A).map_err(|e| e.to_string())?;
            let k: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.1).sin()).collect();
            let v: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.1).cos()).collect();
            let q: Vec<f32> = (0..64).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();
            let bytes = codec.encoded_bytes(64).map_err(|e| e.to_string())?;
            let mut buf = vec![0u8; bytes];
            codec.encode_kv_head(&k, &v, &mut buf).map_err(|e| e.to_string())?;
            let mut ko = vec![0.0f32; 64];
            let mut vo = vec![0.0f32; 64];
            codec.decode_kv_head(&buf, &mut ko, &mut vo).map_err(|e| e.to_string())?;
            let exact: f32 = q.iter().zip(&k).map(|(a, b)| a * b).sum();
            let est = codec.estimate_qk_dot(&q, &buf).map_err(|e| e.to_string())?;
            if (exact - est).abs() > 0.75 {
                return Err(format!("IsoQuant QK estimate error too large: {est} vs {exact}"));
            }
            Ok(())
        })?;
    }

    if matches_filter("sched.radix_prefix") {
        tracker.run_cell("sched.radix_prefix", || {
            let mut pool = PhysicalPagePool::new(16);
            let mut radix = RadixState::new(16, false).map_err(|e| e.to_string())?;
            let toks: Vec<u32> = (0..(KV_PAGE_TOKENS * 2)).collect();
            let ins = radix
                .insert_text_tokens(&mut pool, &toks, RetainedPayload::KvPagesOnly, false)
                .map_err(|e| e.to_string())?;
            if ins.inserted_tokens != toks.len() {
                return Err(format!("unexpected inserted_tokens {}", ins.inserted_tokens));
            }
            let m = radix.match_text_tokens(&toks);
            if m.matched_tokens != toks.len() {
                return Err(format!("radix matched {} != {}", m.matched_tokens, toks.len()));
            }
            Ok(())
        })?;
    }

    if matches_filter("verify.json_automaton") {
        tracker.run_cell("verify.json_automaton", || {
            let mut vocab: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
            vocab.push(b"</s>".to_vec());
            let eos = (vocab.len() - 1) as u32;
            let trie = Arc::new(TokTrie::from_bytes(vocab, &[eos]).map_err(|e| e.to_string())?);
            let schema = r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}"#;
            let mut auto = JsonSchemaAutomaton::new(schema, trie).map_err(|e| e.to_string())?;
            let mut mask = TokenBitmask::new(257);
            for &b in br#"{"ok":true}"# {
                let res = auto.compute_mask_into(&mut mask).map_err(|e| e.to_string())?;
                if matches!(res, MaskResult::Terminated) {
                    return Err("automaton terminated early".into());
                }
                if !auto.try_accept_token(b as u32).map_err(|e| e.to_string())? {
                    return Err(format!("automaton rejected byte {}", b as char));
                }
            }
            if !auto.is_accepting() {
                return Err("automaton not accepting after complete JSON".into());
            }
            Ok(())
        })?;
    }

    let hw = probe_hardware(true);
    for (cell_name, arch) in [
        ("runtime.synthetic_dense", ArchitectureKind::DenseTransformer),
        ("runtime.synthetic_moe", ArchitectureKind::MixtureOfExperts),
        ("runtime.synthetic_hybrid_gdn", ArchitectureKind::HybridAttentionGdn),
    ] {
        if matches_filter(cell_name) {
            tracker.run_cell(cell_name, || {
                let mut m = LoadedModel::synthetic_tiny(arch, &hw).map_err(|e| e.to_string())?;
                let pre = m.prefill(0, &[1, 2, 3]).map_err(|e| e.to_string())?;
                let _dec = m
                    .decode_step(0, pre.next_token)
                    .map_err(|e| e.to_string())?;
                m.reset_sequence(0).map_err(|e| e.to_string())?;
                Ok(())
            })?;
        }
    }

    if matches_filter("runtime.spec_verify_parity") {
        tracker.run_cell("runtime.spec_verify_parity", || {
            let prompt = [1u32, 5, 9, 13];
            let draft_tokens = [17u32, 21, 25, 29];
            for arch in [
                ArchitectureKind::DenseTransformer,
                ArchitectureKind::MixtureOfExperts,
                ArchitectureKind::HybridAttentionGdn,
            ] {
                let mut m = LoadedModel::synthetic_tiny(arch, &hw).map_err(|e| e.to_string())?;
                m.prefill(0, &prompt).map_err(|e| e.to_string())?;
                let batch_logits = m
                    .verify_tokens_with_logits(0, &draft_tokens)
                    .map_err(|e| e.to_string())?;
                if batch_logits.len() != draft_tokens.len() {
                    return Err(format!(
                        "{arch:?}: verify_tokens_with_logits len {} != {}",
                        batch_logits.len(),
                        draft_tokens.len()
                    ));
                }
                m.reset_sequence(0).map_err(|e| e.to_string())?;
                m.prefill(0, &prompt).map_err(|e| e.to_string())?;
                for (i, &tok) in draft_tokens.iter().enumerate() {
                    let dec = m.decode_step(0, tok).map_err(|e| e.to_string())?;
                    let max_diff = batch_logits[i]
                        .iter()
                        .zip(dec.logits.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    if !max_diff.is_finite() || max_diff > 1e-4 {
                        return Err(format!(
                            "{arch:?} pos {i}: verify logits max_abs_diff={max_diff:.6} > 1e-4"
                        ));
                    }
                    let argmax_batch = batch_logits[i]
                        .iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| a.total_cmp(b))
                        .map(|(idx, _)| idx as u32);
                    if argmax_batch != Some(dec.next_token) {
                        return Err(format!(
                            "{arch:?} pos {i}: verify argmax {argmax_batch:?} != {}",
                            dec.next_token
                        ));
                    }
                }
                m.reset_sequence(0).map_err(|e| e.to_string())?;
                m.prefill(0, &prompt).map_err(|e| e.to_string())?;
                let batch_greedy = m
                    .verify_tokens_greedy(0, &draft_tokens)
                    .map_err(|e| e.to_string())?;
                m.reset_sequence(0).map_err(|e| e.to_string())?;
                m.prefill(0, &prompt).map_err(|e| e.to_string())?;
                let mut seq_greedy = Vec::with_capacity(draft_tokens.len());
                for &tok in &draft_tokens {
                    let (nt, _) = m.decode_step_greedy(0, tok).map_err(|e| e.to_string())?;
                    seq_greedy.push(nt);
                }
                if batch_greedy != seq_greedy {
                    return Err(format!(
                        "{arch:?}: verify_tokens_greedy {batch_greedy:?} != {seq_greedy:?}"
                    ));
                }
            }
            Ok(())
        })?;
    }

    if has_cuda_driver {
        run_ptx_checks(&mut tracker, &matches_filter)?;
    }
    run_metal_checks(&mut tracker, &matches_filter, has_metal_driver)?;

    let report = tracker.finish()?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        for cell in &report.records {
            match &cell.outcome {
                danlu_verify::kernel_check::CellOutcome::Pass => {
                    println!("[PASS] {:<42} ({:.1} ms)", cell.name, cell.duration_ms);
                }
                danlu_verify::kernel_check::CellOutcome::Fail(err) => {
                    println!(
                        "[FAIL] {:<42} ({:.1} ms) {err}",
                        cell.name, cell.duration_ms
                    );
                }
                danlu_verify::kernel_check::CellOutcome::Skipped(reason) => {
                    println!(
                        "[SKIP] {:<42} ({:.1} ms) {reason}",
                        cell.name, cell.duration_ms
                    );
                }
            }
        }
        if only.is_some() && !require_manifest {
            println!(
                "Summary: {} passed, {} failed, {} skipped",
                report.passed, report.failed, report.skipped
            );
        } else {
            println!(
                "Summary: {} passed, {} failed, {} skipped, {} missing",
                report.passed,
                report.failed,
                report.skipped,
                report.missing_required.len()
            );
        }
    }
    let ok = if only.is_some() && !require_manifest {
        report.failed == 0 && report.passed > 0
    } else {
        report.all_passed()
    };
    if !ok {
        bail!(
            "kernel-check failed: passed={}, failed={}, missing={:?}",
            report.passed,
            report.failed,
            report.missing_required
        );
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HwProfile {
    pub schema_version: u32,
    pub device_name: String,
    pub backend: String,
    pub bw_eff_gbps: f64,
    pub t_launch_us: f64,
    pub m_gemv_to_mt: usize,
    pub m_mt_to_mma: usize,
    pub l_intercept_us: f64,
    pub l_slope_b_us: f64,
    pub l_slope_t_us: f64,
}

impl HwProfile {
    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create parent dir {}", parent.display()))?;
        }
        let body = serde_json::to_string_pretty(self)?;
        fs::write(path, body).with_context(|| format!("write hw profile {}", path.display()))?;
        Ok(())
    }

    pub fn load_from(path: &Path) -> Result<Self> {
        let raw =
            fs::read_to_string(path).with_context(|| format!("read hw profile {}", path.display()))?;
        let parsed: Self = serde_json::from_str(&raw)
            .with_context(|| format!("parse hw profile {}", path.display()))?;
        Ok(parsed)
    }
}

pub fn default_hw_profile_path() -> PathBuf {
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".cache").join("danlu").join("hw_profile.json")
}

/// Runs a roofline micro-benchmark calibrating effective bandwidth, launch overhead,
/// GEMV->MT / MT->MMA batch crossovers, and linear `L(B, T)` latency slopes.
pub fn run_hw_profile_benchmark(fast: bool) -> Result<HwProfile> {
    let hw = probe_hardware(false);
    let (device_name, backend) = if let Some(dev) = probe_cuda_device(0) {
        (dev.name, "cuda".to_string())
    } else if let Some(dev) = probe_metal_device(0) {
        (dev.name, "metal".to_string())
    } else {
        (hw.cpu_brand.clone(), "cpu".to_string())
    };

    // 1. Effective bandwidth probe across contiguous memory sweep (~1-2s full, <50ms fast).
    let buf_elems = if fast { 256 * 1024 } else { 8 * 1024 * 1024 };
    let mut a = vec![1.25f32; buf_elems];
    let b = vec![0.75f32; buf_elems];
    let bw_iters = if fast { 4 } else { 24 };
    let t_bw = Instant::now();
    for _ in 0..bw_iters {
        for (dst, &src) in a.iter_mut().zip(&b) {
            *dst = (*dst * 0.999) + src;
        }
        std::hint::black_box(a[0]);
    }
    let bw_secs = t_bw.elapsed().as_secs_f64().max(1e-6);
    // 2 reads + 1 write per f32 element = 12 bytes/element.
    let total_bytes = (buf_elems as f64) * 12.0 * (bw_iters as f64);
    let bw_eff_gbps = (total_bytes / 1e9) / bw_secs;

    // 2. Dispatch/launch overhead probe using tiny vector dot.
    let mm = default_matmul();
    let w_tiny = quantize_row_q4k(&vec![0.1f32; 256])?;
    let x_tiny = vec![0.2f32; 256];
    let mut scratch = MatmulScratch::default();
    quantize_row_q8k_into(&x_tiny, &mut scratch.q8k_buf)?;
    let mut dummy = MatmulScratch::default();
    let launch_iters = if fast { 200 } else { 5000 };
    let t_launch = Instant::now();
    let mut acc = 0.0f32;
    for _ in 0..launch_iters {
        acc += mm.dot_q4k_q8k(&w_tiny, &scratch.q8k_buf, &mut dummy)?;
    }
    std::hint::black_box(acc);
    let t_launch_us = (t_launch.elapsed().as_secs_f64() * 1e6) / (launch_iters as f64);

    // 3. Batch crossover sweep M in [1, 2, 4, 8, 16, 32] measuring per-row cost.
    let cols = if fast { 512 } else { 2048 };
    let w_row = quantize_row_q4k(&vec![0.05f32; cols])?;
    let mut x_q8k = Vec::new();
    quantize_row_q8k_into(&vec![0.1f32; cols], &mut x_q8k)?;
    let mut best_mt = 2usize;
    let mut best_mma = 16usize;
    let mut base_m1_per_row = 0.0f64;
    let mut samples: Vec<(f64, f64, f64)> = Vec::new();

    for &m in &[1usize, 2, 4, 8, 16, 32] {
        let reps = if fast { 8 } else { 40 };
        let t_m = Instant::now();
        let mut s_acc = 0.0f32;
        for _ in 0..reps {
            for _ in 0..m {
                s_acc += mm.dot_q4k_q8k(&w_row, &x_q8k, &mut dummy)?;
            }
        }
        std::hint::black_box(s_acc);
        let us = (t_m.elapsed().as_secs_f64() * 1e6) / (reps as f64);
        let per_row = us / (m as f64);
        if m == 1 {
            base_m1_per_row = per_row;
        } else if m <= 8 && per_row <= base_m1_per_row * 0.98 {
            best_mt = m;
        } else if m >= 16 && per_row <= base_m1_per_row * 0.95 {
            best_mma = m;
        }
        samples.push((m as f64, (cols as f64) / 256.0, us));
    }

    // 4. Linear L(B, T) latency slope fit over (B, T) probes.
    let n = samples.len().max(1) as f64;
    let mean_b = samples.iter().map(|s| s.0).sum::<f64>() / n;
    let mean_l = samples.iter().map(|s| s.2).sum::<f64>() / n;
    let mut num_b = 0.0f64;
    let mut den_b = 0.0f64;
    for &(b_val, _, l_val) in &samples {
        num_b += (b_val - mean_b) * (l_val - mean_l);
        den_b += (b_val - mean_b) * (b_val - mean_b);
    }
    let l_slope_b_us = if den_b > 0.0 {
        (num_b / den_b).max(0.0)
    } else {
        t_launch_us
    };
    let l_intercept_us = (mean_l - l_slope_b_us * mean_b).max(0.0);
    let l_slope_t_us = (1000.0 / bw_eff_gbps.max(1.0)).max(0.01);

    Ok(HwProfile {
        schema_version: 1,
        device_name,
        backend,
        bw_eff_gbps,
        t_launch_us,
        m_gemv_to_mt: best_mt,
        m_mt_to_mma: best_mma,
        l_intercept_us,
        l_slope_b_us,
        l_slope_t_us,
    })
}

pub fn tune_cmd(
    model_or_dir: Option<&str>,
    vram_gb: Option<u64>,
    profile_hw: bool,
    out_path: Option<&Path>,
) -> Result<()> {
    if profile_hw {
        let profile = run_hw_profile_benchmark(false)?;
        let target_path = out_path
            .map(Path::to_path_buf)
            .unwrap_or_else(default_hw_profile_path);
        profile.save_to(&target_path)?;
        println!("{}", serde_json::to_string_pretty(&profile)?);
        eprintln!("wrote hardware profile to {}", target_path.display());
        if model_or_dir.is_none() {
            return Ok(());
        }
    }

    let model_or_dir = model_or_dir
        .context("model_or_config_dir is required unless --profile-hw is specified")?;
    let hw = probe_hardware(false);
    let mut display_spec = model_or_dir.to_string();
    let cfg = if model_or_dir.starts_with("synthetic") {
        match model_or_dir {
            "synthetic:moe" => ModelConfig::tiny_moe(),
            "synthetic:hybrid" | "synthetic:gdn" => ModelConfig::tiny_hybrid_gdn(),
            _ => ModelConfig::tiny_dense(),
        }
    } else {
        let resolved_path = match crate::local_models::resolve_local_spec(model_or_dir)? {
            crate::local_models::LocalResolution::Local { path, display_name } => {
                display_spec = display_name;
                path
            }
            crate::local_models::LocalResolution::Passthrough(passthru) => {
                PathBuf::from(passthru)
            }
        };
        if resolved_path.is_dir() {
            load_config_from_dir(&resolved_path)?
        } else if resolved_path.is_file() {
            let gguf = GgufArchive::open(&resolved_path)?;
            ModelConfig::from_gguf_kv(gguf.kv_metadata())?
        } else {
            bail!("tune target not found: {model_or_dir}");
        }
    };

    let vram_override = vram_gb.map(|g| g * 1024 * 1024 * 1024);
    let plan = plan_vram(&cfg, &hw, vram_override)?;
    let budget_bytes = plan.estimated_weight_bytes
        + plan.allocator_slack_bytes
        + plan.kv_pool_bytes
        + plan.gdn_state_bytes_per_slot;

    let toml_cfg = DanluConfig {
        model: Some(display_spec),
        host: Some("127.0.0.1".into()),
        port: Some(8080),
        idle_unload_sec: Some(if plan.fits_in_vram { 300 } else { 60 }),
        max_concurrent_slots: Some(plan.max_concurrent_slots),
        max_kv_tokens: Some(plan.max_kv_tokens),
        vram_budget_gb: vram_gb,
        ws_idle_timeout_sec: Some(300),
        synthetic: None,
        ..DanluConfig::default()
    };
    let rendered = render_toml_with_auto_budget(&toml_cfg, budget_bytes)?;

    if !profile_hw
        && let Some(path) = out_path
    {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, &rendered)?;
        eprintln!("Wrote tuned config to {}", path.display());
    }
    println!("{}", serde_json::to_string_pretty(&plan)?);
    println!("\n# Suggested danlu.toml\n{rendered}");
    Ok(())
}

pub fn doctor_cmd(json_out: bool) -> Result<()> {
    let hw = probe_hardware(false);
    let avx2 = Avx2Matmul::new();
    let mm = default_matmul();

    let mut cuda_devices = Vec::new();
    let count = cuda_device_count();
    for idx in 0..count {
        if let Some(dev) = probe_cuda_device(idx) {
            cuda_devices.push(json!({
                "index": idx,
                "name": dev.name,
                "compute_capability": format!("{}.{}", dev.cc_major, dev.cc_minor),
                "ptx_target": PtxTarget::from_device(&dev).target_str(),
                "sm_count": dev.sm_count,
                "total_vram_gib": (dev.total_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                "free_vram_gib": (dev.free_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                "mem_bus_width_bits": dev.mem_bus_width_bits,
                "mem_clock_khz": dev.mem_clock_khz,
                "theoretical_bw_gb_s": dev.theoretical_bw_gb_s(),
                "driver_mode": "pure-rust-libcuda",
            }));
        }
    }

    let mut metal_devices = Vec::new();
    let metal_count = metal_device_count();
    for idx in 0..metal_count {
        if let Some(dev) = probe_metal_device(idx) {
            metal_devices.push(json!({
                "index": dev.ordinal,
                "registry_id": dev.registry_id,
                "name": dev.name,
                "has_unified_memory": dev.has_unified_memory,
                "recommended_max_working_set_gib": (dev.recommended_max_working_set_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                "max_buffer_length_gib": (dev.max_buffer_length as f64) / (1024.0 * 1024.0 * 1024.0),
                "max_threadgroup_memory_bytes": dev.max_threadgroup_memory_bytes,
                "apple_gpu_family": dev.apple_gpu_family,
                "supports_simdgroup_matrix": dev.supports_simdgroup_matrix,
                "supports_nax_tensor_ops": dev.supports_nax_tensor_ops,
                "driver_mode": "pure-rust-libobjc",
            }));
        }
    }

    let cache_dir = resolve_hf_cache_dir();
    let cached_models = list_cached_models(&cache_dir).unwrap_or_default();
    let cached_bytes: u64 = cached_models.iter().map(|m| m.total_bytes).sum();
    let hf_token_set = crate::pull::resolve_hf_token().is_some();
    let vram_ready = !hw.cards.is_empty() || !cuda_devices.is_empty() || !metal_devices.is_empty();

    let report = json!({
        "cpu_brand": hw.cpu_brand,
        "cpu_cores": hw.cpu_cores,
        "avx2": hw.avx2,
        "avx512f": hw.avx512f,
        "fma": hw.fma,
        "avx2_fma_active": avx2.is_active(),
        "matmul_backend": mm.name(),
        "total_ram_gib": (hw.total_ram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        "available_ram_gib": (hw.available_ram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        "cards": hw.cards,
        "cuda_devices": cuda_devices,
        "metal_devices": metal_devices,
        "cache_dir": cache_dir.display().to_string(),
        "cached_models": cached_models.len(),
        "cached_bytes": cached_bytes,
        "hf_token_configured": hf_token_set,
        "ptx_runtime": {
            "mode": "pure-rust-ptx",
            "targets": ["sm_80", "sm_89", "sm_90a", "sm_120a"],
            "nvcc_required": false,
        },
        "msl_runtime": {
            "mode": "pure-rust-msl",
            "modules": ["msl_linear", "msl_gguf_native", "msl_exl3", "msl_transformer", "msl_moe_lmhead", "msl_mla_quest", "msl_qwen4"],
            "xcode_required": false,
        },
        "vram_ready": vram_ready,
    });
    if json_out {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    let gib = 1024.0 * 1024.0 * 1024.0;
    println!("danlu doctor");
    println!(
        "  CPU:     {} ({} cores, matmul={})",
        hw.cpu_brand,
        hw.cpu_cores,
        mm.name()
    );
    println!(
        "  RAM:     {:.1} GiB available / {:.1} GiB total",
        (hw.available_ram_bytes as f64) / gib,
        (hw.total_ram_bytes as f64) / gib
    );
    if cuda_devices.is_empty() && metal_devices.is_empty() {
        println!("  GPU:     none detected (CPU fallback active)");
        println!("  Hint:    install NVIDIA driver (libcuda.so.1 / nvcuda.dll) or run on Apple Silicon for GPU acceleration");
    } else {
        for dev in &cuda_devices {
            println!(
                "  CUDA {}:  {} (cc {}, {:.1}/{:.1} GiB free, {:.0} GB/s)",
                dev["index"],
                dev["name"].as_str().unwrap_or("GPU"),
                dev["compute_capability"].as_str().unwrap_or("?"),
                dev["free_vram_gib"].as_f64().unwrap_or(0.0),
                dev["total_vram_gib"].as_f64().unwrap_or(0.0),
                dev["theoretical_bw_gb_s"].as_f64().unwrap_or(0.0),
            );
        }
        for dev in &metal_devices {
            println!(
                "  Metal {}: {} (Apple{}, working set {:.1} GiB, unified={})",
                dev["index"],
                dev["name"].as_str().unwrap_or("Apple GPU"),
                dev["apple_gpu_family"].as_u64().unwrap_or(0),
                dev["recommended_max_working_set_gib"].as_f64().unwrap_or(0.0),
                dev["has_unified_memory"].as_bool().unwrap_or(true),
            );
        }
    }
    println!(
        "  Cache:   {} ({} repos, {})",
        cache_dir.display(),
        cached_models.len(),
        format_bytes(cached_bytes)
    );
    println!(
        "  HF Auth: {}",
        if hf_token_set {
            "configured"
        } else {
            "not set (set HF_TOKEN for gated repos)"
        }
    );
    println!(
        "  Status:  {}",
        if vram_ready {
            "GPU ready (pure-Rust PTX/MSL JIT, no nvcc/Xcode required)"
        } else {
            "CPU-only mode"
        }
    );
    Ok(())
}

pub async fn ps_cmd(url: &str, api_key: Option<&str>, json_out: bool) -> Result<()> {
    let base = url.trim_end_matches('/');
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        .build()?;
    let mut ps_req = client.get(format!("{base}/api/ps"));
    let mut met_req = client.get(format!("{base}/metrics"));
    if let Some(key) = api_key.filter(|k| !k.is_empty()) {
        ps_req = ps_req.bearer_auth(key);
        met_req = met_req.bearer_auth(key);
    }
    let ps_resp = ps_req
        .send()
        .await
        .with_context(|| format!("failed to connect to danlu server at {base}"))?;
    if !ps_resp.status().is_success() {
        bail!("GET {base}/api/ps returned HTTP {}", ps_resp.status());
    }
    let ps_json: serde_json::Value = ps_resp.json().await?;
    let snap = match met_req.send().await {
        Ok(r) if r.status().is_success() => r
            .text()
            .await
            .ok()
            .map(|body| crate::top_ui::parse_prometheus_metrics(&body)),
        _ => None,
    };

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "url": base,
                "ps": ps_json,
                "active_requests": snap.as_ref().map(|s| s.active_requests),
                "requests_total": snap.as_ref().map(|s| s.requests_total),
                "kv_hit_pct": snap.as_ref().map(|s| s.kv_hit_pct()),
            }))?
        );
        return Ok(());
    }

    let models = ps_json
        .get("models")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    if models.is_empty() {
        println!("No models currently loaded on {base}.");
        return Ok(());
    }
    println!("{:<42} {:<12} {:<12} {:<10}", "MODEL", "SIZE", "VRAM", "STATUS");
    for m in &models {
        let name = m.get("name").and_then(|v| v.as_str()).unwrap_or("-");
        let size = m.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
        let vram = m.get("size_vram").and_then(|v| v.as_u64()).unwrap_or(0);
        println!(
            "{:<42} {:<12} {:<12} {:<10}",
            name,
            format_bytes(size),
            format_bytes(vram),
            "loaded"
        );
    }
    if let Some(s) = snap {
        println!(
            "Server: active_reqs={} total_reqs={} kv_hit={:.1}% mean_ttft={:.1}ms",
            s.active_requests,
            s.requests_total,
            s.kv_hit_pct(),
            s.mean_ttft_ms()
        );
    }
    Ok(())
}

pub fn models_ls_cmd(json_out: bool) -> Result<()> {
    let entries = crate::local_models::discover_local_models();
    if json_out {
        println!("{}", serde_json::to_string_pretty(&entries)?);
    } else {
        print!("{}", crate::local_models::format_local_models_table(&entries));
    }
    Ok(())
}

pub fn models_add_cmd(path: &Path, alias: Option<&str>) -> Result<()> {
    let reg_path = crate::local_models::default_registry_path();
    match crate::local_models::add_local_path(&reg_path, path, alias)? {
        crate::local_models::AddOutcome::Aliased {
            alias,
            entry,
            registry_path,
        } => {
            println!(
                "Aliased {} -> {} ({}) in {}",
                alias,
                entry.path.display(),
                entry.format,
                registry_path.display()
            );
        }
        crate::local_models::AddOutcome::Remembered {
            entry,
            registry_path,
        } => {
            println!(
                "Remembered {} ({}) -> {} in {}",
                entry.name,
                entry.format,
                entry.path.display(),
                registry_path.display()
            );
        }
        crate::local_models::AddOutcome::AddedSearchDir {
            dir,
            discovered,
            registry_path,
        } => {
            println!(
                "Added model folder {} ({} model(s) found) in {}",
                dir.display(),
                discovered.len(),
                registry_path.display()
            );
            if !discovered.is_empty() {
                print!(
                    "{}",
                    crate::local_models::format_local_models_table(&discovered)
                );
            }
        }
    }
    Ok(())
}

pub fn models_scan_cmd(dir: Option<&Path>, dry_run: bool, max_depth: usize) -> Result<()> {
    let reg_path = crate::local_models::default_registry_path();
    let report = crate::local_models::scan_and_register(&reg_path, dir, max_depth, dry_run)?;
    if report.scanned_roots.is_empty() {
        println!(
            "No default folders found (checked ~/Models, ~/models, ~/Downloads, ~/Documents).\n\
             Pass a directory explicitly: danlu models scan <DIR>"
        );
        return Ok(());
    }
    println!("Scanned {} root(s):", report.scanned_roots.len());
    for root in &report.scanned_roots {
        println!("  {}", root.display());
    }
    print!(
        "{}",
        crate::local_models::format_local_models_table(&report.entries)
    );
    if !dry_run {
        if let Some(ref added_dir) = report.added_search_dir {
            println!(
                "Saved folder {} to {}",
                added_dir.display(),
                report.registry_path.display()
            );
        } else if report.newly_remembered > 0 {
            println!(
                "Remembered {} new model(s) in {}",
                report.newly_remembered,
                report.registry_path.display()
            );
        }
    }
    Ok(())
}

pub fn models_forget_cmd(target: &str) -> Result<()> {
    let reg_path = crate::local_models::default_registry_path();
    let removed = crate::local_models::forget_local_entry(&reg_path, target)?;
    println!(
        "Forgot {} entry(s) from {} (files on disk were not modified):",
        removed.len(),
        reg_path.display()
    );
    for item in removed {
        println!("  - {item}");
    }
    Ok(())
}

pub fn pick_chat_model_interactive() -> Result<String> {
    if !io::stdin().is_terminal() {
        bail!(
            "no model specified for `danlu chat` on non-interactive stdin; pass a model name or run `danlu ls`"
        );
    }
    let entries: Vec<crate::local_models::LocalModelEntry> =
        crate::local_models::discover_local_models()
            .into_iter()
            .filter(|e| !e.is_draft)
            .collect();
    if entries.is_empty() {
        bail!(
            "no local models found; run `danlu models scan`, `danlu models add <path>`, or `danlu chat <owner/repo>`"
        );
    }
    println!("Available local models:");
    for (idx, entry) in entries.iter().enumerate() {
        println!(
            "  [{idx_1}] {name}  ({fmt}, {sz}, {src})",
            idx_1 = idx + 1,
            name = entry.name,
            fmt = entry.format,
            sz = crate::chat_cli::format_bytes(entry.size_bytes),
            src = entry.source.tag(),
        );
    }
    print!("Select model [1-{}]: ", entries.len());
    io::stdout().flush()?;
    let mut line = String::new();
    io::stdin().lock().read_line(&mut line)?;
    let choice = line.trim();
    if choice.is_empty() {
        if entries.len() == 1 {
            let chosen = &entries[0];
            return Ok(chosen.name.clone());
        }
        bail!("selection cancelled");
    }
    if let Ok(num) = choice.parse::<usize>()
        && num >= 1
        && num <= entries.len()
    {
        let chosen = &entries[num - 1];
        let count = entries.iter().filter(|e| e.name == chosen.name).count();
        if count == 1 {
            return Ok(chosen.name.clone());
        }
        return Ok(chosen.path.to_string_lossy().into_owned());
    }
    Ok(choice.to_string())
}

#[cfg(test)]
mod tests {
    use super::resolve_chat_thinking_budget;

    #[test]
    fn resolve_chat_thinking_budget_reserves_answer_headroom() {
        assert_eq!(resolve_chat_thinking_budget(None, false, 2048), Some(0));
        assert_eq!(resolve_chat_thinking_budget(Some(900), false, 2048), Some(0));
        assert_eq!(resolve_chat_thinking_budget(Some(600), true, 2048), Some(600));
        assert_eq!(resolve_chat_thinking_budget(None, true, 2048), Some(1536));
        assert_eq!(resolve_chat_thinking_budget(None, true, 512), Some(256));
        assert_eq!(resolve_chat_thinking_budget(None, true, 128), Some(64));
    }

    #[test]
    fn run_prompt_uses_auto_chat_template_by_default_and_raw_when_requested() {
        use crate::chat_template::{ChatTemplateFamily, ResolvedChatTemplate, prepare_run_prompt};

        let tmpl = ResolvedChatTemplate {
            family: ChatTemplateFamily::ChatMl,
            jinja_source: None,
            bos_token: String::new(),
            eos_token: "<|im_end|>".to_string(),
        };
        assert_eq!(
            prepare_run_prompt(&tmpl, "Explain radix cache", false, None),
            "<|im_start|>user\nExplain radix cache<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            prepare_run_prompt(&tmpl, "Explain radix cache", true, None),
            "Explain radix cache"
        );
    }
}

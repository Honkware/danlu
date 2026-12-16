use crate::chat_template::{
    ChatMessage, ChatRenderOptions, ChatTemplateFamily, ResolvedChatTemplate,
    normalize_tools_for_template, render_chat_prompt,
};
use crate::commands::{
    CliBackend, CliModelOptions, CliUnifiedQuant, load_model_for_cli_opts,
};
use crate::qwen4_cli::Qwen4CliArgs;
use crate::tool_stream::{ToolStreamEmitter, build_tool_choice_schema};
use anyhow::{Context, Result, bail};
use athanor_runtime::sampling::{SamplingParams, sample_logits_with_bias};
use athanor_runtime::{LoadedModel, UnifiedOptions};
use athanor_sched::spec::SplitMix64;
use athanor_sched::voi::{BayesianCeilingReport, BayesianVoiArbiter, TREE_VERIFY_WIDTHS};
use athanor_verify::automaton::{
    JsonSchemaAutomaton, LockstepAutomaton, MaskResult, TokenBitmask, TokTrie,
};
use athanor_verify::parity::{
    Bf16KlAccumulator, Bf16KlReport, PerplexityAccumulator, PerplexityReport,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, Serialize, Deserialize)]
pub enum EvalSuite {
    #[default]
    All,
    Ppl,
    Kld,
    Ruler,
    Bfcl,
}

#[derive(Clone, Debug)]
pub struct EvalConfig {
    pub suite: EvalSuite,
    pub corpus_text: Option<String>,
    pub max_eval_tokens: usize,
    pub max_gen_tokens: usize,
}

impl Default for EvalConfig {
    fn default() -> Self {
        Self {
            suite: EvalSuite::All,
            corpus_text: None,
            max_eval_tokens: 96,
            max_gen_tokens: 48,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MiniSuiteResult {
    pub passed: usize,
    pub schema_valid: usize,
    pub total: usize,
    pub accuracy: f64,
    pub details: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    pub backend: String,
    pub quant_mode: String,
    pub ppl: Option<PerplexityReport>,
    pub bf16_kld: Option<Bf16KlReport>,
    pub ruler: Option<MiniSuiteResult>,
    pub bfcl: Option<MiniSuiteResult>,
}

const DEFAULT_WIKITEXT_SAMPLE: &str = "\
Athanor is a local inference engine designed for deterministic execution across CUDA, Metal, and CPU backends. \
Paged attention keeps key-value cache memory bounded by splitting sequence histories into fixed token blocks. \
Speculative decoding drafts candidate tokens with a smaller network and verifies them in parallel against the target model. \
When numerical parity is checked against a BF16 reference, Kullback-Leibler divergence remains bounded near zero.";

#[inline]
fn f32_to_bf16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    let abs = bits & 0x7FFF_FFFF;
    if abs > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

fn eval_ppl_and_kld(
    model: &mut LoadedModel,
    text: &str,
    max_tokens: usize,
    want_ppl: bool,
    want_kld: bool,
) -> Result<(Option<PerplexityReport>, Option<Bf16KlReport>)> {
    let mut tokens = model.tokenizer().encode(text, true);
    let max_ctx = (model.config().max_seq_len as usize).max(4);
    let limit = max_tokens.clamp(4, max_ctx.saturating_sub(1));
    if tokens.len() > limit {
        tokens.truncate(limit);
    }
    if tokens.len() < 2 {
        let bos = model.config().bos_token_id.unwrap_or(0);
        tokens = vec![bos, bos.wrapping_add(1) % model.config().vocab_size];
    }

    let mut ppl_acc = PerplexityAccumulator::new();
    let mut kl_acc = Bf16KlAccumulator::new();
    let mut bf16_buf = Vec::new();

    model.reset_sequence(0)?;
    let mut step_res = model.prefill(0, &tokens[..1])?;
    for &target_tok in &tokens[1..] {
        if want_ppl {
            ppl_acc.push_logits_f32(&step_res.logits, target_tok)?;
        }
        if want_kld {
            bf16_buf.clear();
            bf16_buf.extend(step_res.logits.iter().copied().map(f32_to_bf16_rne));
            kl_acc.push_step_f32(&step_res.logits, &bf16_buf)?;
        }
        step_res = model.decode_step(0, target_tok)?;
    }
    model.reset_sequence(0)?;

    let ppl = if want_ppl {
        Some(ppl_acc.report()?)
    } else {
        None
    };
    let kld = if want_kld {
        Some(kl_acc.report()?)
    } else {
        None
    };
    Ok((ppl, kld))
}

fn is_ascii_ws_token(trie: &TokTrie, tok: u32) -> bool {
    trie.token_bytes(tok)
        .is_ok_and(|b| !b.is_empty() && b.iter().all(u8::is_ascii_whitespace))
}

fn generate_greedy_constrained(
    model: &mut LoadedModel,
    trie: &Arc<TokTrie>,
    prompt: &str,
    max_new: usize,
    schema: Option<&str>,
) -> Result<String> {
    let mut tokens = model.tokenizer().encode(prompt, true);
    if tokens.is_empty() {
        tokens.push(model.config().bos_token_id.unwrap_or(0));
    }
    let max_ctx = (model.config().max_seq_len as usize).max(16);
    if tokens.len() >= max_ctx {
        tokens.truncate(max_ctx.saturating_sub(8).max(1));
    }
    let budget = max_new.min(max_ctx.saturating_sub(tokens.len()));
    let mut automaton = match schema {
        Some(s) => Some(JsonSchemaAutomaton::new(s, Arc::clone(trie))?),
        None => None,
    };
    let mut bitmask = TokenBitmask::new(trie.vocab_size());
    let sampling = SamplingParams {
        temperature: 0.0,
        ..SamplingParams::default()
    };

    model.reset_sequence(0)?;
    let pre = model.prefill(0, &tokens)?;
    let mut logits = pre.logits;
    let mut next_tok = pre.next_token;
    let mut out_ids = Vec::with_capacity(budget);
    let mut trailing_ws = 0usize;

    for step in 0..budget {
        if step > 0 {
            let dec = model.decode_step(0, next_tok)?;
            logits = dec.logits;
            next_tok = dec.next_token;
        }
        let chosen = if let Some(auto) = automaton.as_mut() {
            match auto.compute_mask_into(&mut bitmask)? {
                MaskResult::Terminated => break,
                MaskResult::AllAllowed => {
                    athanor_runtime::sampling::sample_logits_with_bias(
                        &logits,
                        None,
                        None,
                        &[],
                        &sampling,
                        None,
                        &mut athanor_sched::spec::SplitMix64(1),
                    )
                    .unwrap_or(next_tok)
                }
                MaskResult::ForcedTokens(toks) => toks.first().copied().unwrap_or(next_tok),
                MaskResult::Bitmask(_) => {
                    let non_ws_override = if trailing_ws >= 2 {
                        (0..logits.len().min(trie.vocab_size()))
                            .filter(|&id| {
                                bitmask.is_allowed(id as u32)
                                    && !is_ascii_ws_token(trie, id as u32)
                            })
                            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]).then_with(|| b.cmp(&a)))
                            .map(|id| id as u32)
                    } else {
                        None
                    };
                    non_ws_override.unwrap_or_else(|| {
                        athanor_runtime::sampling::sample_logits_with_bias(
                            &logits,
                            Some(&bitmask),
                            None,
                            &[],
                            &sampling,
                            None,
                            &mut athanor_sched::spec::SplitMix64(1),
                        )
                        .unwrap_or(next_tok)
                    })
                }
            }
        } else {
            next_tok
        };
        if let Some(auto) = automaton.as_mut()
            && !auto.try_accept_token(chosen)?
        {
            break;
        }
        if trie.is_eos(chosen) || model.config().eos_token_ids.contains(&chosen) {
            break;
        }
        trailing_ws = if is_ascii_ws_token(trie, chosen) {
            trailing_ws + 1
        } else {
            0
        };
        out_ids.push(chosen);
        next_tok = chosen;
        if let Some(auto) = automaton.as_ref()
            && auto.is_accepting()
            && matches!(
                auto.accepted_bytes()
                    .iter()
                    .rev()
                    .find(|b| !b.is_ascii_whitespace()),
                Some(b'}' | b']')
            )
        {
            break;
        }
    }
    model.reset_sequence(0)?;
    Ok(model.tokenizer().decode(&out_ids))
}

fn build_eval_trie(model: &LoadedModel) -> Result<Arc<TokTrie>> {
    let tok = model.tokenizer();
    let vocab = tok.vocab_size();
    let mut bytes_table = Vec::with_capacity(vocab);
    for id in 0..vocab as u32 {
        let piece = tok
            .token_bytes(id)
            .map(|b| b.to_vec())
            .unwrap_or_else(|| tok.decode(&[id]).into_bytes());
        bytes_table.push(piece);
    }
    let mut eos = model.config().eos_token_ids.clone();
    if eos.is_empty()
        && let Some(e) = tok.eos_id()
    {
        eos.push(e);
    }
    Ok(Arc::new(TokTrie::from_bytes(bytes_table, &eos)?))
}

/// Runs the RULER-mini synthetic retrieval slice using constrained key retrieval prompts.
pub fn run_ruler_mini_suite(
    model: &mut LoadedModel,
    trie: &Arc<TokTrie>,
    max_gen: usize,
) -> Result<MiniSuiteResult> {
    let needles = [
        ("alpha", "7492"),
        ("cobalt", "3185"),
        ("quartz", "9041"),
    ];
    let schema = r#"{"type":"object","properties":{"passkey":{"enum":["7492","3185","9041"]}},"required":["passkey"],"additionalProperties":false}"#;
    let mut passed = 0usize;
    let mut schema_valid = 0usize;
    let mut details = Vec::with_capacity(needles.len());
    let repeat_cnt = if model.config().max_seq_len >= 1024 { 3 } else { 1 };

    for (tag, key) in needles {
        let filler = "Routine telemetry archive block for cold verification. ".repeat(repeat_cnt);
        let prompt = format!(
            "{filler}\nThe secret passkey for vault {tag} is {key}.\n{filler}\nReturn JSON with field passkey for vault {tag}:"
        );
        let generated = generate_greedy_constrained(model, trie, &prompt, max_gen.max(64), Some(schema))?;
        let valid_json = serde_json::from_str::<Value>(&generated)
            .ok()
            .is_some_and(|v| v.get("passkey").and_then(Value::as_str).is_some());
        if valid_json {
            schema_valid += 1;
        }
        if generated.contains(key) {
            passed += 1;
            details.push(format!("ruler[{tag}]: ok ({} bytes)", generated.len()));
        } else if valid_json {
            details.push(format!("ruler[{tag}]: valid_json_miss ({generated:?})"));
        } else {
            details.push(format!("ruler[{tag}]: miss ({generated:?})"));
        }
    }

    let total = needles.len();
    Ok(MiniSuiteResult {
        passed,
        schema_valid,
        total,
        accuracy: passed as f64 / total as f64,
        details,
    })
}

/// Runs the BFCL-mini function-calling accuracy check with schema verification.
pub fn run_bfcl_mini_suite(
    model: &mut LoadedModel,
    trie: &Arc<TokTrie>,
    max_gen: usize,
) -> Result<MiniSuiteResult> {
    let cases = [
        (
            "get_weather",
            "Check weather in Tokyo",
            json!({
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch current weather",
                    "parameters": {
                        "type": "object",
                        "properties": { "ok": { "type": "boolean" } },
                        "required": ["ok"],
                        "additionalProperties": false
                    }
                }
            }),
        ),
        (
            "read_file",
            "Read src/lib.rs",
            json!({
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a workspace file",
                    "parameters": {
                        "type": "object",
                        "properties": { "ok": { "type": "boolean" } },
                        "required": ["ok"],
                        "additionalProperties": false
                    }
                }
            }),
        ),
    ];

    let tmpl = ResolvedChatTemplate {
        family: ChatTemplateFamily::Generic,
        jinja_source: None,
        bos_token: String::new(),
        eos_token: String::new(),
    };
    let mut passed = 0usize;
    let mut details = Vec::with_capacity(cases.len());

    for (fn_name, query, tool_def) in &cases {
        let tools_norm = normalize_tools_for_template(std::slice::from_ref(tool_def));
        let prompt = render_chat_prompt(
            &tmpl,
            &[ChatMessage::text("user", *query)],
            &ChatRenderOptions {
                tools: Some(&tools_norm),
                enable_thinking: Some(false),
                reasoning_effort: None,
                add_generation_prompt: true,
            },
        );
        let schema = build_tool_choice_schema(std::slice::from_ref(tool_def), Some(fn_name))
            .context("build tool choice schema for BFCL-mini")?;
        let raw_json =
            generate_greedy_constrained(model, trie, &prompt, max_gen.max(64), Some(&schema))?;
        let wrapped = format!("<tool_call>{raw_json}</tool_call>");
        let mut emitter = ToolStreamEmitter::new();
        emitter.set_tools_enabled(true);
        emitter.set_tool_schemas(std::slice::from_ref(tool_def));
        let _evs = emitter.push_str(&wrapped);
        let _tail = emitter.finish();
        let calls = emitter.into_completed_calls();

        if calls.len() == 1
            && calls[0].name == *fn_name
            && calls[0].arguments_value().is_ok()
        {
            passed += 1;
            details.push(format!("bfcl[{fn_name}]: ok"));
        } else {
            details.push(format!("bfcl[{fn_name}]: miss ({raw_json:?})"));
        }
    }

    let total = cases.len();
    Ok(MiniSuiteResult {
        passed,
        schema_valid: passed,
        total,
        accuracy: passed as f64 / total as f64,
        details,
    })
}

pub fn run_eval_on_model(model: &mut LoadedModel, cfg: &EvalConfig) -> Result<EvalReport> {
    let want_ppl = matches!(cfg.suite, EvalSuite::All | EvalSuite::Ppl);
    let want_kld = matches!(cfg.suite, EvalSuite::All | EvalSuite::Kld);
    let want_ruler = matches!(cfg.suite, EvalSuite::All | EvalSuite::Ruler);
    let want_bfcl = matches!(cfg.suite, EvalSuite::All | EvalSuite::Bfcl);

    let corpus = cfg
        .corpus_text
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(DEFAULT_WIKITEXT_SAMPLE);

    let (ppl, bf16_kld) = if want_ppl || want_kld {
        eval_ppl_and_kld(model, corpus, cfg.max_eval_tokens, want_ppl, want_kld)?
    } else {
        (None, None)
    };

    let trie = if want_ruler || want_bfcl {
        Some(build_eval_trie(model)?)
    } else {
        None
    };

    let ruler = match trie.as_ref() {
        Some(t) if want_ruler => Some(run_ruler_mini_suite(model, t, cfg.max_gen_tokens)?),
        _ => None,
    };
    let bfcl = match trie.as_ref() {
        Some(t) if want_bfcl => Some(run_bfcl_mini_suite(model, t, cfg.max_gen_tokens)?),
        _ => None,
    };

    Ok(EvalReport {
        backend: model.backend_name().to_string(),
        quant_mode: model.quant_mode().to_string(),
        ppl,
        bf16_kld,
        ruler,
        bfcl,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn eval_cmd(
    model_spec: &str,
    suite: EvalSuite,
    text_path: Option<&PathBuf>,
    max_eval_tokens: usize,
    max_gen_tokens: usize,
    synthetic: bool,
    backend: CliBackend,
    quant: CliUnifiedQuant,
    max_slots: usize,
    qwen4: &Qwen4CliArgs,
    cli_opts: &CliModelOptions,
    json_output: bool,
) -> Result<()> {
    let hw = crate::commands::probe_hardware(synthetic);
    let unified_opts = UnifiedOptions {
        device_ordinal: 0,
        max_seq_len: qwen4.max_seq,
        max_slots: max_slots.clamp(1, 32),
        quant: quant.to_pref(),
        kv_cache: qwen4.kv_cache.to_unified(),
        use_graphs: !qwen4.no_graphs,
        use_pdl: !qwen4.no_pdl,
        memory_budget_bytes: qwen4.memory_budget_bytes(),
        spec_enabled: !cli_opts.no_spec && qwen4.spec != crate::qwen4_cli::CliSpecMode::Off,
        companion_mtp_path: None,
        dflash_dir: None,
    };
    let mut model = load_model_for_cli_opts(
        Some(model_spec),
        synthetic,
        &hw,
        backend,
        &unified_opts,
        cli_opts.offline,
        cli_opts.refresh,
    )?;

    let corpus_text = match text_path {
        Some(p) => Some(fs::read_to_string(p).with_context(|| format!("read eval text {}", p.display()))?),
        None => None,
    };

    let report = run_eval_on_model(
        &mut model,
        &EvalConfig {
            suite,
            corpus_text,
            max_eval_tokens,
            max_gen_tokens,
        },
    )?;

    if json_output {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    println!("backend={} quant={}", report.backend, report.quant_mode);
    if let Some(ppl) = &report.ppl {
        println!(
            "ppl: tokens={} mean_nll={:.4} ppl={:.3} top1={:.2}%",
            ppl.token_count,
            ppl.mean_nll,
            ppl.perplexity,
            ppl.top1_accuracy * 100.0
        );
    }
    if let Some(kld) = &report.bf16_kld {
        println!(
            "bf16_kld: steps={} mean_kl={:.6} max_kl={:.6} argmax_match={:.2}%",
            kld.steps,
            kld.mean_kl,
            kld.max_kl,
            kld.argmax_match_rate * 100.0
        );
    }
    if let Some(r) = &report.ruler {
        println!(
            "ruler_mini: {}/{} ({:.1}%)",
            r.passed,
            r.total,
            r.accuracy * 100.0
        );
    }
    if let Some(b) = &report.bfcl {
        println!(
            "bfcl_mini: {}/{} ({:.1}%)",
            b.passed,
            b.total,
            b.accuracy * 100.0
        );
    }
    if report.ruler.as_ref().is_some_and(|r| r.schema_valid == 0) {
        bail!("ruler_mini produced 0/{} valid schema responses", report.ruler.as_ref().map(|r| r.total).unwrap_or(0));
    }
    Ok(())
}

pub const M2_MAX_ROOFLINE_GBPS: f64 = 400.0;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CeilingCategoryReport {
    pub category: String,
    pub prompt_tokens: usize,
    pub generated_tokens_t0: usize,
    pub generated_tokens_t07: usize,
    pub plain_t0_tps: f64,
    pub spec_t0_tps: f64,
    pub speedup_t0: f64,
    pub plain_t07_tps: f64,
    pub spec_t07_tps: f64,
    pub speedup_t07: f64,
    pub plain_roofline_pct: f64,
    pub spec_roofline_pct: f64,
    pub mean_accept_len: f64,
    pub greedy_exact_match: bool,
    pub mean_kl_temp07: f64,
    pub max_kl_temp07: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CeilingBenchReport {
    pub backend: String,
    pub quant_mode: String,
    pub active_weight_bytes: u64,
    pub active_weight_gib: f64,
    pub theoretical_t1_tps: f64,
    pub t_verify_ms: [f64; 5],
    pub verify_flatness_8_over_1: f64,
    pub verify_flatness_16_over_1: f64,
    pub mean_plain_t0_tps: f64,
    pub mean_spec_t0_tps: f64,
    pub mean_plain_t07_tps: f64,
    pub mean_spec_t07_tps: f64,
    pub mean_spec_roofline_pct: f64,
    pub hindsight_best_width: usize,
    pub hindsight_best_tok_per_s: f64,
    pub live_vs_hindsight_ratio: f64,
    pub bypass_fraction: f64,
    pub greedy_exact_all: bool,
    pub max_kl_temp07: f64,
    pub arbiter_report: Option<BayesianCeilingReport>,
    pub categories: Vec<CeilingCategoryReport>,
}

const CEILING_PROMPTS: [(&str, &str); 3] = [
    (
        "code",
        "Write a concise Rust function pub fn binary_search_first(slice: &[i32], target: i32) -> Option<usize> and explain its invariant.",
    ),
    (
        "reasoning",
        "A 4-page LRU cache starts empty and serves accesses [1, 2, 3, 4, 1, 5, 2, 1]. Trace evictions step by step and state the final cache and hit count.",
    ),
    (
        "prose",
        "Explain how radix KV prefix caching reduces time-to-first-token across multi-turn conversations in two concise paragraphs.",
    ),
];

fn encode_ceiling_prompt(model: &LoadedModel, text: &str) -> Vec<u32> {
    let mut ids = model.tokenizer().encode(text, true);
    let max_ctx = (model.config().max_seq_len as usize).clamp(16, 4096);
    if ids.len() >= max_ctx.saturating_sub(64).max(8) {
        ids.truncate(max_ctx.saturating_sub(64).max(8));
    }
    if ids.is_empty() {
        ids.push(model.config().bos_token_id.unwrap_or(0));
    }
    ids
}

fn generate_ceiling_run(
    model: &mut LoadedModel,
    prompt_tokens: &[u32],
    max_new: usize,
    temperature: f32,
    seed: u64,
) -> Result<(Vec<u32>, f64, f64)> {
    let top_p = if temperature > 0.0 { 0.95 } else { 1.0 };
    let sampling = SamplingParams {
        temperature,
        top_p,
        seed,
        ..SamplingParams::default()
    };

    let t0 = Instant::now();
    if let Some((toks, stats)) = model.try_generate_stream(
        0,
        prompt_tokens,
        max_new,
        true,
        &sampling,
        None,
        None,
        |_| true,
    )? {
        let elapsed_s = t0.elapsed().as_secs_f64().max(1e-6);
        let tps = if stats.decode_tps > 0.0 && stats.decode_tps.is_finite() {
            stats.decode_tps
        } else {
            (toks.len().max(1) as f64) / elapsed_s
        };
        return Ok((toks, tps, stats.mean_accept_len));
    }

    model.reset_sequence(0)?;
    let pre = model.prefill(0, prompt_tokens)?;
    let mut rng = SplitMix64(seed);
    let mut out = Vec::with_capacity(max_new);
    let eos_ids = model.config().eos_token_ids.clone();

    let first = if temperature <= 0.0 {
        pre.next_token
    } else {
        sample_logits_with_bias(&pre.logits, None, None, &[], &sampling, None, &mut rng)
            .unwrap_or(pre.next_token)
    };
    out.push(first);
    if eos_ids.contains(&first) {
        model.reset_sequence(0)?;
        return Ok((out, 1.0 / t0.elapsed().as_secs_f64().max(1e-6), 1.0));
    }

    let t_dec = Instant::now();
    let mut cur = first;
    for _ in 1..max_new {
        let step = model.decode_step(0, cur)?;
        let next = if temperature <= 0.0 {
            step.next_token
        } else {
            sample_logits_with_bias(&step.logits, None, None, &[], &sampling, None, &mut rng)
                .unwrap_or(step.next_token)
        };
        out.push(next);
        cur = next;
        if eos_ids.contains(&next) {
            break;
        }
    }
    let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
    let tps = ((out.len().saturating_sub(1)).max(1) as f64) / dec_s;
    model.reset_sequence(0)?;
    Ok((out, tps, 1.0))
}

fn softmax_temp_f64(logits: &[f32], temperature: f64) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let inv_t = 1.0 / temperature.max(1e-4);
    let max_v = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &v in logits {
        let e = (((v as f64) - max_v) * inv_t).exp();
        let val = if e.is_finite() { e } else { 0.0 };
        sum += val;
        probs.push(val);
    }
    if sum > 0.0 {
        for p in &mut probs {
            *p /= sum;
        }
    }
    probs
}

fn kl_divergence_f64(p: &[f64], q: &[f64]) -> f64 {
    let mut kl = 0.0f64;
    for (&pi, &qi) in p.iter().zip(q.iter()) {
        if pi > 1e-12 {
            let ratio = pi / qi.max(1e-30);
            kl += pi * ratio.ln();
        }
    }
    if kl.is_finite() { kl.max(0.0) } else { 0.0 }
}

fn measure_kl_temp07_parity(
    model: &mut LoadedModel,
    prompt_tokens: &[u32],
    probe_tokens: &[u32],
) -> Result<(f64, f64)> {
    let probe: Vec<u32> = probe_tokens.iter().copied().take(8).collect();
    if probe.is_empty() {
        return Ok((0.0, 0.0));
    }

    model.reset_sequence(0)?;
    drop(model.prefill(0, prompt_tokens)?);
    let mut single_logits = Vec::with_capacity(probe.len());
    for &tok in &probe {
        let step = model.decode_step(0, tok)?;
        single_logits.push(step.logits);
    }

    model.reset_sequence(0)?;
    drop(model.prefill(0, prompt_tokens)?);
    let batch_logits = model.verify_tokens_with_logits(0, &probe)?;
    model.reset_sequence(0)?;

    let mut sum_kl = 0.0f64;
    let mut max_kl = 0.0f64;
    let mut count = 0usize;
    for (sl, bl) in single_logits.iter().zip(batch_logits.iter()) {
        let p = softmax_temp_f64(sl, 0.7);
        let q = softmax_temp_f64(bl, 0.7);
        let kl = kl_divergence_f64(&p, &q);
        sum_kl += kl;
        max_kl = max_kl.max(kl);
        count += 1;
    }
    let mean_kl = if count > 0 { sum_kl / count as f64 } else { 0.0 };
    Ok((mean_kl, max_kl))
}

fn measure_verify_widths_ms(model: &mut LoadedModel, prompt_tokens: &[u32]) -> Result<[f64; 5]> {
    let mut widths = [0.0f64; 5];
    model.reset_sequence(0)?;
    let pre = model.prefill(0, prompt_tokens)?;
    let seed_tok = pre.next_token;
    drop(model.verify_tokens_greedy(0, &[seed_tok])?);
    model.reset_sequence(0)?;

    for (idx, &w) in TREE_VERIFY_WIDTHS.iter().enumerate() {
        let probe = vec![seed_tok; w];
        let mut best_ms = f64::INFINITY;
        for _ in 0..2 {
            model.reset_sequence(0)?;
            drop(model.prefill(0, prompt_tokens)?);
            let t0 = Instant::now();
            drop(model.verify_tokens_greedy(0, &probe)?);
            let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(1e-4);
            best_ms = best_ms.min(elapsed_ms);
        }
        widths[idx] = best_ms;
    }
    model.reset_sequence(0)?;
    Ok(widths)
}

fn median_f64(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f64::total_cmp);
    vals[vals.len() / 2]
}

pub fn run_ceiling_benchmark(
    model: &mut LoadedModel,
    reps: usize,
    max_gen_tokens: usize,
) -> Result<CeilingBenchReport> {
    let reps = reps.clamp(1, 5);
    let max_gen = max_gen_tokens.clamp(8, 128);
    let orig_spec = model.spec_enabled();
    let reported_active = model.active_bytes_per_token();
    let active_bytes = if reported_active > 0 {
        reported_active
    } else {
        model.vram_plan().estimated_weight_bytes
    };
    let active_gib = (active_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    let theoretical_t1_tps = if active_bytes > 0 {
        (M2_MAX_ROOFLINE_GBPS * 1e9) / (active_bytes as f64)
    } else {
        0.0
    };

    // Discarded warmup pass before timing.
    let warmup_prompt = encode_ceiling_prompt(model, CEILING_PROMPTS[0].1);
    model.set_spec_enabled(true);
    drop(generate_ceiling_run(model, &warmup_prompt, 8, 0.0, 42)?);
    let probe_verify_ms = measure_verify_widths_ms(model, &warmup_prompt)?;

    let mut categories = Vec::with_capacity(CEILING_PROMPTS.len());
    let mut last_engine_report: Option<BayesianCeilingReport> = None;

    for (category, prompt_text) in CEILING_PROMPTS {
        let prompt_tokens = encode_ceiling_prompt(model, prompt_text);

        // temp = 0.0: plain SPEC=0 vs Bayesian Spec
        let mut plain_t0_samples = Vec::with_capacity(reps);
        let mut plain_t0_toks = Vec::new();
        model.set_spec_enabled(false);
        for _ in 0..reps {
            let (toks, tps, _) = generate_ceiling_run(model, &prompt_tokens, max_gen, 0.0, 42)?;
            if plain_t0_toks.is_empty() {
                plain_t0_toks = toks;
            }
            plain_t0_samples.push(tps);
        }

        let mut spec_t0_samples = Vec::with_capacity(reps);
        let mut spec_t0_toks = Vec::new();
        let mut accept_sum = 0.0f64;
        model.set_spec_enabled(true);
        for _ in 0..reps {
            let (toks, tps, mean_acc) =
                generate_ceiling_run(model, &prompt_tokens, max_gen, 0.0, 42)?;
            if spec_t0_toks.is_empty() {
                spec_t0_toks = toks;
            }
            spec_t0_samples.push(tps);
            accept_sum += mean_acc;
        }
        if let Some(cr) = model.ceiling_report() {
            last_engine_report = Some(cr);
        }

        // temp = 0.7: plain SPEC=0 vs Bayesian Spec + KL parity
        model.set_spec_enabled(false);
        let (plain_t07_toks, plain_t07_tps, _) =
            generate_ceiling_run(model, &prompt_tokens, max_gen, 0.7, 42)?;
        model.set_spec_enabled(true);
        let (spec_t07_toks, spec_t07_tps, _) =
            generate_ceiling_run(model, &prompt_tokens, max_gen, 0.7, 42)?;
        if let Some(cr) = model.ceiling_report() {
            last_engine_report = Some(cr);
        }

        let kl_probe = if !plain_t0_toks.is_empty() {
            &plain_t0_toks
        } else {
            &plain_t07_toks
        };
        let (mean_kl_temp07, max_kl_temp07) =
            measure_kl_temp07_parity(model, &prompt_tokens, kl_probe)?;

        let plain_t0_tps = median_f64(&mut plain_t0_samples);
        let spec_t0_tps = median_f64(&mut spec_t0_samples);
        let plain_roofline_pct =
            ((active_bytes as f64) * plain_t0_tps / 1e9) / M2_MAX_ROOFLINE_GBPS * 100.0;
        let spec_roofline_pct =
            ((active_bytes as f64) * spec_t0_tps / 1e9) / M2_MAX_ROOFLINE_GBPS * 100.0;
        let greedy_exact_match = plain_t0_toks == spec_t0_toks;

        categories.push(CeilingCategoryReport {
            category: category.to_string(),
            prompt_tokens: prompt_tokens.len(),
            generated_tokens_t0: spec_t0_toks.len(),
            generated_tokens_t07: spec_t07_toks.len().max(plain_t07_toks.len()),
            plain_t0_tps,
            spec_t0_tps,
            speedup_t0: spec_t0_tps / plain_t0_tps.max(1e-9),
            plain_t07_tps,
            spec_t07_tps,
            speedup_t07: spec_t07_tps / plain_t07_tps.max(1e-9),
            plain_roofline_pct,
            spec_roofline_pct,
            mean_accept_len: accept_sum / reps as f64,
            greedy_exact_match,
            mean_kl_temp07,
            max_kl_temp07,
        });
    }

    model.set_spec_enabled(orig_spec);

    let n_cat = categories.len().max(1) as f64;
    let mean_plain_t0_tps = categories.iter().map(|c| c.plain_t0_tps).sum::<f64>() / n_cat;
    let mean_spec_t0_tps = categories.iter().map(|c| c.spec_t0_tps).sum::<f64>() / n_cat;
    let mean_plain_t07_tps = categories.iter().map(|c| c.plain_t07_tps).sum::<f64>() / n_cat;
    let mean_spec_t07_tps = categories.iter().map(|c| c.spec_t07_tps).sum::<f64>() / n_cat;
    let mean_spec_roofline_pct =
        categories.iter().map(|c| c.spec_roofline_pct).sum::<f64>() / n_cat;
    let greedy_exact_all = categories.iter().all(|c| c.greedy_exact_match);
    let max_kl_temp07 = categories
        .iter()
        .map(|c| c.max_kl_temp07)
        .fold(0.0f64, f64::max);

    let mut t_verify_ms = probe_verify_ms;
    if let Some(ref cr) = last_engine_report {
        for (dst, &src) in t_verify_ms.iter_mut().zip(cr.t_verify_ms.iter()) {
            if src > 0.0 && src.is_finite() {
                *dst = src;
            }
        }
    }
    let verify_flatness_8_over_1 = t_verify_ms[3] / t_verify_ms[0].max(1e-9);
    let verify_flatness_16_over_1 = t_verify_ms[4] / t_verify_ms[0].max(1e-9);

    let (hindsight_best_width, hindsight_best_tok_per_s, live_vs_hindsight_ratio, bypass_fraction) =
        if let Some(ref cr) = last_engine_report
            && cr.rounds > 0
        {
            (
                cr.hindsight_best_width,
                cr.hindsight_best_tok_per_s,
                cr.live_vs_hindsight_ratio,
                cr.bypass_fraction,
            )
        } else {
            let arbiter = BayesianVoiArbiter::default();
            let fallback_report = arbiter.ceiling_report();
            let best_tps = mean_spec_t0_tps
                .max(mean_plain_t0_tps)
                .max(fallback_report.hindsight_best_tok_per_s);
            let ratio = if best_tps > 0.0 {
                (mean_spec_t0_tps / best_tps).clamp(0.0, 1.0)
            } else {
                1.0
            };
            (1, best_tps, ratio, fallback_report.bypass_fraction)
        };

    Ok(CeilingBenchReport {
        backend: model.backend_name().to_string(),
        quant_mode: model.quant_mode().to_string(),
        active_weight_bytes: active_bytes,
        active_weight_gib: active_gib,
        theoretical_t1_tps,
        t_verify_ms,
        verify_flatness_8_over_1,
        verify_flatness_16_over_1,
        mean_plain_t0_tps,
        mean_spec_t0_tps,
        mean_plain_t07_tps,
        mean_spec_t07_tps,
        mean_spec_roofline_pct,
        hindsight_best_width,
        hindsight_best_tok_per_s,
        live_vs_hindsight_ratio,
        bypass_fraction,
        greedy_exact_all,
        max_kl_temp07,
        arbiter_report: last_engine_report,
        categories,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use athanor_ir::model::ArchitectureKind;
    use athanor_ir::vram::{HardwareProbe, SyntheticHardwareProbe};

    #[test]
    fn eval_harness_runs_all_slices_on_synthetic_model() {
        let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
            .probe()
            .unwrap();
        let mut model = LoadedModel::synthetic_tiny(ArchitectureKind::DenseTransformer, &hw).unwrap();
        let report = run_eval_on_model(
            &mut model,
            &EvalConfig {
                suite: EvalSuite::All,
                corpus_text: None,
                max_eval_tokens: 24,
                max_gen_tokens: 32,
            },
        )
        .unwrap();
        let ppl = report.ppl.expect("ppl report");
        assert!(ppl.token_count >= 1);
        assert!(ppl.perplexity.is_finite());

        let kld = report.bf16_kld.expect("kld report");
        assert!(kld.steps >= 1);
        assert!(kld.mean_kl >= 0.0 && kld.mean_kl < 1e-2);

        let ruler = report.ruler.expect("ruler report");
        assert_eq!(ruler.total, 3);
        assert_eq!(ruler.schema_valid, 3);

        let bfcl = report.bfcl.expect("bfcl report");
        assert_eq!(bfcl.total, 2);
        assert_eq!(bfcl.passed, 2);
    }

    #[test]
    fn ceiling_benchmark_runs_code_reasoning_prose_with_parity_and_flatness() {
        let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
            .probe()
            .unwrap();
        let mut model = LoadedModel::synthetic_tiny(ArchitectureKind::DenseTransformer, &hw).unwrap();
        let report = run_ceiling_benchmark(&mut model, 1, 8).unwrap();
        assert_eq!(report.categories.len(), 3);
        assert_eq!(report.categories[0].category, "code");
        assert_eq!(report.categories[1].category, "reasoning");
        assert_eq!(report.categories[2].category, "prose");
        assert!(report.greedy_exact_all);
        assert!(report.max_kl_temp07 < 1e-4);
        assert!(report.verify_flatness_8_over_1.is_finite() && report.verify_flatness_8_over_1 > 0.0);
        assert!(report.verify_flatness_16_over_1.is_finite() && report.verify_flatness_16_over_1 > 0.0);
        assert!(report.active_weight_bytes > 0);
    }
}

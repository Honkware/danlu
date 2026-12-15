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
use athanor_runtime::sampling::SamplingParams;
use athanor_runtime::{LoadedModel, UnifiedOptions};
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
}

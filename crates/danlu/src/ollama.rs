use crate::chat_template::{ChatMessage, ChatRenderOptions, render_chat_prompt, stop_strings};
use crate::lifecycle::{ActiveModel, CountedBody, ModelPool};
use crate::server::{
    AppState, CancelStream, ChatMessageInput, DEFAULT_MAX_TOKENS, GenerationRequestCfg,
    MetricsRequestGuard, SamplingOverrides, StopReason, StringOrVec, ToolFeed,
    compute_embeddings_batch, format_openai_prompt, json_error, lifecycle_err_response,
    record_outcome_metrics, run_generation_sync,
};
use crate::tool_stream::ToolStreamEvent;
use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{Json, State};
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde::Deserialize;
use serde_json::{Value, json};
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::StreamExt as _;
use tokio_stream::wrappers::ReceiverStream;

const NDJSON_CONTENT_TYPE: HeaderValue = HeaderValue::from_static("application/x-ndjson");

pub fn ollama_routes() -> Router<AppState> {
    Router::new()
        .route("/api/tags", get(ollama_tags_handler))
        .route("/api/ps", get(ollama_ps_handler))
        .route("/api/version", get(ollama_version_handler))
        .route("/api/show", post(ollama_show_handler))
        .route("/api/chat", post(ollama_chat_handler))
        .route("/api/generate", post(ollama_generate_handler))
        .route("/api/embed", post(ollama_embed_handler))
}

#[derive(Clone, Debug, Default, Deserialize)]
struct OllamaOptions {
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    num_predict: Option<i64>,
    #[serde(default)]
    stop: Option<StringOrVec>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    num_ctx: Option<usize>,
}

#[derive(Clone, Debug, Deserialize)]
struct OllamaShowRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct OllamaChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessageInput>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    format: Option<Value>,
    #[serde(default)]
    options: Option<OllamaOptions>,
    #[serde(default)]
    think: Option<bool>,
    #[serde(default)]
    keep_alive: Option<Value>,
}

#[derive(Clone, Debug, Deserialize)]
struct OllamaGenerateRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    suffix: Option<String>,
    #[serde(default)]
    raw: Option<bool>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    format: Option<Value>,
    #[serde(default)]
    options: Option<OllamaOptions>,
    #[serde(default)]
    think: Option<bool>,
    #[serde(default)]
    keep_alive: Option<Value>,
}

#[derive(Clone, Debug, Deserialize)]
struct OllamaEmbedRequest {
    #[serde(default)]
    model: Option<String>,
    input: StringOrVec,
    #[serde(default)]
    truncate: Option<bool>,
    #[serde(default)]
    dimensions: Option<usize>,
    #[serde(default)]
    keep_alive: Option<Value>,
}

/// Formats a `SystemTime` as UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`) without external crates.
pub fn format_utc_iso8601(ts: SystemTime) -> String {
    let secs = ts
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;

    // Howard Hinnant civil-from-days conversion.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Parses Ollama's `keep_alive` field (`0`, `-1`, `"5m"`, `"10s"`, `"2h"`) into seconds.
/// Returns `Some(0)` when immediate unload is requested.
pub fn parse_keep_alive_secs(val: Option<&Value>) -> Option<i64> {
    let v = val?;
    match v {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)),
        Value::String(s) => {
            let t = s.trim();
            if t.is_empty() {
                return None;
            }
            if let Ok(raw_num) = t.parse::<i64>() {
                return Some(raw_num);
            }
            let (digits, mul) = if let Some(num) = t.strip_suffix("ms") {
                return num.trim().parse::<i64>().ok().map(|ms| if ms <= 0 { 0 } else { 1 });
            } else if let Some(num) = t.strip_suffix('s') {
                (num, 1i64)
            } else if let Some(num) = t.strip_suffix('m') {
                (num, 60i64)
            } else {
                (t.strip_suffix('h')?, 3600i64)
            };
            digits.trim().parse::<i64>().ok().map(|n| n.saturating_mul(mul))
        }
        _ => None,
    }
}

fn should_unload_after(keep_alive: Option<&Value>) -> bool {
    matches!(parse_keep_alive_secs(keep_alive), Some(0))
}

fn extract_ollama_format_schema(format: Option<&Value>) -> Result<Option<String>, String> {
    let Some(val) = format else {
        return Ok(None);
    };
    match val {
        Value::Null => Ok(None),
        Value::String(s) => {
            if s.eq_ignore_ascii_case("json") {
                Ok(Some("{\"type\":\"object\"}".to_string()))
            } else if s.trim().is_empty() {
                Ok(None)
            } else {
                Err(format!("unsupported ollama format string {s:?}"))
            }
        }
        Value::Object(_) => Ok(Some(val.to_string())),
        _ => Err("ollama format must be \"json\" or a JSON schema object".to_string()),
    }
}

fn map_ollama_sampling(opts: Option<&OllamaOptions>) -> (f32, SamplingOverrides, Vec<String>, Option<u32>) {
    let Some(o) = opts else {
        return (0.0, SamplingOverrides::default(), Vec::new(), None);
    };
    let temp = o.temperature.unwrap_or(0.0);
    let sampling = SamplingOverrides {
        top_p: o.top_p,
        top_k: o.top_k,
        seed: o.seed,
        repetition_penalty: o.repeat_penalty,
        presence_penalty: o.presence_penalty,
        frequency_penalty: o.frequency_penalty,
        min_p: o.min_p,
        ..SamplingOverrides::default()
    };
    let stops = o.stop.clone().map(StringOrVec::into_vec).unwrap_or_default();
    let max_pred = o.num_predict.and_then(|n| {
        if n < 0 {
            None
        } else {
            u32::try_from(n).ok()
        }
    });
    (temp, sampling, stops, max_pred)
}

fn model_digest_hex(id: &str) -> String {
    // Deterministic 64-hex synthetic digest derived from model id when GGUF digest is unavailable.
    let mut h1 = 0xcbf2_9ce4_8422_2325u64;
    let mut h2 = 0x8422_2325_cbf2_9ce4u64;
    for &b in id.as_bytes() {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x0100_0000_01b3);
        h2 ^= u64::from(b).wrapping_add(0x9e);
        h2 = h2.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    format!("{h1:016x}{h2:016x}{h1:016x}{h2:016x}")
}

fn format_param_size(active: &ActiveModel) -> String {
    let cfg = &active.config;
    let h = cfg.hidden_size as u64;
    let l = cfg.num_layers as u64;
    let v = cfg.vocab_size as u64;
    let i = cfg.intermediate_size as u64;
    let approx = v * h + l * (4 * h * h + 3 * h * i);
    if approx >= 1_000_000_000 {
        format!("{:.1}B", (approx as f64) / 1e9)
    } else if approx >= 1_000_000 {
        format!("{:.0}M", (approx as f64) / 1e6)
    } else {
        format!("{:.1}K", (approx as f64) / 1e3)
    }
}

fn model_details_json(active: &ActiveModel) -> Value {
    let family = format!("{:?}", active.config.arch);
    let quant = {
        let m = active.model.lock().unwrap_or_else(|p| p.into_inner());
        m.quant_mode().to_ascii_uppercase()
    };
    json!({
        "parent_model": "",
        "format": "gguf",
        "family": family,
        "families": [family],
        "parameter_size": format_param_size(active),
        "quantization_level": quant,
    })
}

fn send_ndjson_line(tx: &mpsc::Sender<Bytes>, value: &Value) -> bool {
    let Ok(mut raw) = serde_json::to_vec(value) else {
        return false;
    };
    raw.push(b'\n');
    tx.blocking_send(Bytes::from(raw)).is_ok()
}

fn ndjson_response(rx: mpsc::Receiver<Bytes>, cancel: Arc<AtomicBool>, guard: crate::lifecycle::InUseGuard) -> Response {
    let byte_stream = ReceiverStream::new(rx).map(Ok::<Bytes, Infallible>);
    let counted = CountedBody::new(CancelStream::new(byte_stream, cancel), guard);
    let mut resp = Response::new(Body::from_stream(counted));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(CONTENT_TYPE, NDJSON_CONTENT_TYPE);
    resp
}

fn schedule_keep_alive_unload(pool: &Arc<ModelPool>, model_name: Option<String>, keep_alive: Option<&Value>) {
    if !should_unload_after(keep_alive) {
        return;
    }
    let sup = pool.supervisor_for(model_name.as_deref());
    tokio::spawn(async move {
        // Yield briefly so the active response guard drops first before unload drains.
        tokio::task::yield_now().await;
        if let Err(err) = sup.unload().await {
            tracing::warn!(error = %err, "ollama keep_alive=0 unload failed");
        }
    });
}

async fn ollama_version_handler() -> impl IntoResponse {
    Json(json!({ "version": env!("CARGO_PKG_VERSION") }))
}

async fn ollama_tags_handler(State(state): State<AppState>) -> impl IntoResponse {
    let now = format_utc_iso8601(SystemTime::now());
    let expose_local = state.model_pool.exposes_discovered_local();
    let discovered = if expose_local {
        crate::local_models::discover_local_models()
    } else {
        Vec::new()
    };
    let has_discovered_primary = discovered.iter().any(|e| !e.is_draft);
    let pool_models = state.model_pool.list_models();
    let mut seen_ids = std::collections::HashSet::with_capacity(pool_models.len() + discovered.len());
    let mut models = Vec::with_capacity(pool_models.len() + discovered.len());

    for info in pool_models {
        if expose_local && has_discovered_primary && info.id == "danlu-unloaded" {
            continue;
        }
        seen_ids.insert(info.id.clone());
        let sup = state.model_pool.supervisor_for(Some(&info.id));
        if let Some((active, _guard)) = sup.try_acquire_if_serving() {
            models.push(json!({
                "name": info.id,
                "model": info.id,
                "modified_at": now,
                "size": active.vram_plan.estimated_weight_bytes,
                "digest": model_digest_hex(&info.id),
                "details": model_details_json(&active),
            }));
        } else {
            models.push(json!({
                "name": info.id,
                "model": info.id,
                "modified_at": now,
                "size": info.estimated_bytes.unwrap_or(0),
                "digest": model_digest_hex(&info.id),
                "details": {
                    "parent_model": "",
                    "format": "gguf",
                    "family": "danlu",
                    "families": ["danlu"],
                    "parameter_size": "unknown",
                    "quantization_level": "AUTO",
                },
            }));
        }
    }

    if expose_local {
        for entry in discovered {
            if entry.is_draft || !seen_ids.insert(entry.name.clone()) {
                continue;
            }
            models.push(json!({
                "name": entry.name,
                "model": entry.name,
                "modified_at": now,
                "size": entry.size_bytes,
                "digest": model_digest_hex(&entry.name),
                "details": {
                    "parent_model": "",
                    "format": entry.format,
                    "family": "danlu",
                    "families": ["danlu"],
                    "parameter_size": "unknown",
                    "quantization_level": entry.format,
                },
            }));
        }
    }

    Json(json!({ "models": models }))
}

async fn ollama_ps_handler(State(state): State<AppState>) -> impl IntoResponse {
    let now = format_utc_iso8601(SystemTime::now());
    let expires_at = format_utc_iso8601(
        SystemTime::now() + std::time::Duration::from_secs(state.config.idle_unload_after.as_secs().max(300)),
    );
    let pool_models = state.model_pool.list_models();
    let mut running = Vec::new();
    for info in pool_models {
        let sup = state.model_pool.supervisor_for(Some(&info.id));
        if let Some((active, _guard)) = sup.try_acquire_if_serving() {
            let total_bytes = active.vram_plan.estimated_weight_bytes
                + active.vram_plan.kv_pool_bytes
                + active.vram_plan.gdn_state_bytes_per_slot;
            running.push(json!({
                "name": info.id,
                "model": info.id,
                "modified_at": now,
                "size": total_bytes,
                "digest": model_digest_hex(&info.id),
                "details": model_details_json(&active),
                "expires_at": expires_at,
                "size_vram": total_bytes,
                "context_length": active.config.max_seq_len,
            }));
        }
    }
    Json(json!({ "models": running }))
}

async fn ollama_show_handler(
    State(state): State<AppState>,
    Json(req): Json<OllamaShowRequest>,
) -> Response {
    let requested = req.model.or(req.name);
    let (active, _guard) = match state.model_pool.acquire_for_model(requested.as_deref()).await {
        Ok(pair) => pair,
        Err(err) => return lifecycle_err_response(err, false),
    };

    let arch = format!("{:?}", active.config.arch).to_ascii_lowercase();
    let template = active
        .chat_template
        .jinja_source
        .clone()
        .unwrap_or_else(|| "{{ .Prompt }}".to_string());
    let details = model_details_json(&active);
    let mut model_info = serde_json::Map::new();
    model_info.insert("general.architecture".into(), Value::String(arch.clone()));
    model_info.insert(
        format!("{arch}.context_length"),
        json!(active.config.max_seq_len),
    );
    model_info.insert(
        format!("{arch}.embedding_length"),
        json!(active.config.hidden_size),
    );
    model_info.insert(
        format!("{arch}.block_count"),
        json!(active.config.num_layers),
    );
    model_info.insert(
        format!("{arch}.attention.head_count"),
        json!(active.config.num_heads),
    );
    model_info.insert(
        format!("{arch}.attention.head_count_kv"),
        json!(active.config.num_kv_heads),
    );
    model_info.insert(
        format!("{arch}.vocab_size"),
        json!(active.config.vocab_size),
    );

    (
        StatusCode::OK,
        Json(json!({
            "modelfile": format!("FROM {}", active.id),
            "parameters": "temperature 0.6\nnum_ctx 8192",
            "template": template,
            "details": details,
            "model_info": Value::Object(model_info),
            "capabilities": ["completion", "tools", "thinking"],
            "modified_at": format_utc_iso8601(SystemTime::now()),
        })),
    )
        .into_response()
}

fn ollama_tool_calls_json(calls: &[crate::tool_stream::ParsedToolCall]) -> Vec<Value> {
    calls
        .iter()
        .map(|c| {
            let args: Value = serde_json::from_str(&c.arguments)
                .unwrap_or_else(|_| Value::String(c.arguments.clone()));
            json!({
                "function": {
                    "name": c.name,
                    "arguments": args,
                }
            })
        })
        .collect()
}

async fn ollama_chat_handler(
    State(state): State<AppState>,
    Json(req): Json<OllamaChatRequest>,
) -> Response {
    let mut req_metrics = MetricsRequestGuard::start(&state.metrics);
    let requested_model = req.model.clone();
    let (active, in_use_guard) = match state
        .model_pool
        .acquire_for_model(requested_model.as_deref())
        .await
    {
        Ok(pair) => pair,
        Err(err) => {
            req_metrics.mark_error();
            return lifecycle_err_response(err, false);
        }
    };

    let schema_json = match extract_ollama_format_schema(req.format.as_ref()) {
        Ok(s) => s,
        Err(msg) => {
            req_metrics.mark_error();
            return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
    };

    let effective_tools = req.tools.as_deref().filter(|t| !t.is_empty());
    let tools_enabled = effective_tools.is_some();
    let prompt_str = format_openai_prompt(
        &active,
        &req.messages,
        effective_tools,
        req.think,
        None,
    );
    let starts_in_thinking = danlu_runtime::prompt_opens_thinking(&prompt_str, &active.thinking_tags);
    let prompt_tokens = {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        model.tokenizer().encode(&prompt_str, true)
    };
    let max_ctx = req
        .options
        .as_ref()
        .and_then(|o| o.num_ctx)
        .map(|c| c.min(active.config.max_seq_len as usize))
        .unwrap_or(active.config.max_seq_len as usize);
    if prompt_tokens.len() > max_ctx {
        req_metrics.mark_error();
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("prompt is too long: {} > {max_ctx}", prompt_tokens.len()),
        );
    }

    let (temperature, sampling, mut stop_seqs, opt_max) = map_ollama_sampling(req.options.as_ref());
    for stop in stop_strings(active.template_family) {
        if !stop_seqs.iter().any(|s| s == stop) {
            stop_seqs.push((*stop).to_string());
        }
    }
    let max_new = opt_max
        .unwrap_or(DEFAULT_MAX_TOKENS)
        .min((max_ctx - prompt_tokens.len()) as u32);
    let loop_guard_enabled = state.config.default_loop_guard;
    let thinking_budget = (req.think == Some(false))
        .then_some(0)
        .or(state.config.default_thinking_budget);
    let model_name = req.model.unwrap_or_else(|| active.id.clone());
    let tools_owned = effective_tools.map(|t| t.to_vec());
    let stream_mode = req.stream.unwrap_or(true);
    let unload_after = should_unload_after(req.keep_alive.as_ref());

    if stream_mode {
        let (tx, rx) = mpsc::channel::<Bytes>(64);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let active_c = Arc::clone(&active);
        let model_c = model_name.clone();
        let metrics_c = Arc::clone(&state.metrics);
        let pool_c = Arc::clone(&state.model_pool);

        tokio::task::spawn_blocking(move || {
            let mut req_guard = req_metrics;
            let t_start = Instant::now();
            let mut feed = ToolFeed::new(
                &active_c,
                starts_in_thinking,
                tools_enabled,
                false,
                tools_owned.as_deref(),
            );
            let cfg = GenerationRequestCfg {
                prompt_tokens: &prompt_tokens,
                max_new_tokens: max_new,
                temperature,
                sampling,
                stop_sequences: &stop_seqs,
                schema_json: schema_json.as_deref(),
                defer_schema_until_answer: false,
                loop_guard_enabled,
                thinking_budget,
                starts_in_thinking,
                cancel: Some(cancel_worker.as_ref()),
                ephemeral: false,
            };

            let gen_res = run_generation_sync(&active_c, &cfg, |piece| {
                let evs = feed.push_str(piece);
                for ev in evs {
                    let msg_val = match ev {
                        ToolStreamEvent::TextDelta(t) => Some(json!({
                            "role": "assistant",
                            "content": t,
                        })),
                        ToolStreamEvent::ReasoningDelta(r) => Some(json!({
                            "role": "assistant",
                            "content": "",
                            "thinking": r,
                        })),
                        ToolStreamEvent::ToolCallError(ref err) => {
                            let name = err.name.as_deref().unwrap_or("unknown");
                            tracing::warn!(tool = name, reason = %err.reason, "ollama stream tool call error");
                            None
                        }
                        _ => None,
                    };
                    if let Some(m) = msg_val {
                        let chunk = json!({
                            "model": model_c,
                            "created_at": format_utc_iso8601(SystemTime::now()),
                            "message": m,
                            "done": false,
                        });
                        if !send_ndjson_line(&tx, &chunk) {
                            return false;
                        }
                    }
                }
                true
            });

            let (tail_evs, completed_calls, _tool_errors) = feed.finish();
            for ev in tail_evs {
                let msg_val = match ev {
                    ToolStreamEvent::TextDelta(t) => Some(json!({
                        "role": "assistant",
                        "content": t,
                    })),
                    ToolStreamEvent::ReasoningDelta(r) => Some(json!({
                        "role": "assistant",
                        "content": "",
                        "thinking": r,
                    })),
                    _ => None,
                };
                if let Some(m) = msg_val {
                    let chunk = json!({
                        "model": model_c,
                        "created_at": format_utc_iso8601(SystemTime::now()),
                        "message": m,
                        "done": false,
                    });
                    if !send_ndjson_line(&tx, &chunk) {
                        break;
                    }
                }
            }

            let total_ns = t_start.elapsed().as_nanos() as u64;
            let (done_reason, p_cnt, c_cnt, p_ns, e_ns) = match &gen_res {
                Ok(out) => {
                    record_outcome_metrics(&metrics_c, out);
                    let prompt_ns = ((out.ttft_ms.max(0.0)) * 1_000_000.0).round() as u64;
                    let prompt_ns = prompt_ns.min(total_ns);
                    let eval_ns = total_ns.saturating_sub(prompt_ns);
                    let reason = if out.stop_reason == StopReason::Length {
                        "length"
                    } else {
                        "stop"
                    };
                    (reason, out.prompt_tokens, out.completion_tokens, prompt_ns, eval_ns)
                }
                Err(_) => {
                    req_guard.mark_error();
                    ("error", prompt_tokens.len(), 0, 0, total_ns)
                }
            };

            let mut final_msg = serde_json::Map::new();
            final_msg.insert("role".into(), Value::String("assistant".into()));
            final_msg.insert("content".into(), Value::String(String::new()));
            if !completed_calls.is_empty() {
                final_msg.insert(
                    "tool_calls".into(),
                    Value::Array(ollama_tool_calls_json(&completed_calls)),
                );
            }
            let done_chunk = json!({
                "model": model_c,
                "created_at": format_utc_iso8601(SystemTime::now()),
                "message": Value::Object(final_msg),
                "done": true,
                "done_reason": done_reason,
                "total_duration": total_ns,
                "load_duration": 0u64,
                "prompt_eval_count": p_cnt,
                "prompt_eval_duration": p_ns,
                "eval_count": c_cnt,
                "eval_duration": e_ns,
            });
            let _ = send_ndjson_line(&tx, &done_chunk); // ignore: client disconnect on terminal chunk.
            if unload_after {
                let sup = pool_c.supervisor_for(Some(&model_c));
                if let Ok(handle) = tokio::runtime::Handle::try_current() {
                    handle.spawn(async move {
                        tokio::task::yield_now().await;
                        if let Err(err) = sup.unload().await {
                            tracing::warn!(error = %err, "ollama keep_alive=0 unload failed");
                        }
                    });
                }
            }
        });

        return ndjson_response(rx, cancel, in_use_guard);
    }

    let active_c = Arc::clone(&active);
    let t_start = Instant::now();
    let gen_res = tokio::task::spawn_blocking(move || {
        let _hold = in_use_guard;
        let cfg = GenerationRequestCfg {
            prompt_tokens: &prompt_tokens,
            max_new_tokens: max_new,
            temperature,
            sampling,
            stop_sequences: &stop_seqs,
            schema_json: schema_json.as_deref(),
            defer_schema_until_answer: false,
            loop_guard_enabled,
            thinking_budget,
            starts_in_thinking,
            cancel: None,
            ephemeral: false,
        };
        run_generation_sync(&active_c, &cfg, |_| true)
    })
    .await;

    let outcome = match gen_res {
        Ok(Ok(out)) => out,
        Ok(Err(msg)) => {
            req_metrics.mark_error();
            return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
        Err(err) => {
            req_metrics.mark_error();
            return json_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", err.to_string());
        }
    };
    record_outcome_metrics(&state.metrics, &outcome);
    let total_ns = t_start.elapsed().as_nanos() as u64;
    let prompt_ns = ((outcome.ttft_ms.max(0.0)) * 1_000_000.0)
        .round()
        .min(total_ns as f64) as u64;
    let eval_ns = total_ns.saturating_sub(prompt_ns);

    let mut feed = ToolFeed::new(
        &active,
        starts_in_thinking,
        tools_enabled,
        false,
        tools_owned.as_deref(),
    );
    let mut text = String::new();
    let mut thinking = String::new();
    for ev in feed.push_str(&outcome.text) {
        match ev {
            ToolStreamEvent::TextDelta(t) => text.push_str(&t),
            ToolStreamEvent::ReasoningDelta(r) => thinking.push_str(&r),
            _ => {}
        }
    }
    let (tail_evs, completed_calls, _tool_errors) = feed.finish();
    for ev in tail_evs {
        match ev {
            ToolStreamEvent::TextDelta(t) => text.push_str(&t),
            ToolStreamEvent::ReasoningDelta(r) => thinking.push_str(&r),
            _ => {}
        }
    }

    let mut msg_obj = serde_json::Map::new();
    msg_obj.insert("role".into(), Value::String("assistant".into()));
    msg_obj.insert("content".into(), Value::String(text));
    if !thinking.is_empty() {
        msg_obj.insert("thinking".into(), Value::String(thinking));
    }
    if !completed_calls.is_empty() {
        msg_obj.insert(
            "tool_calls".into(),
            Value::Array(ollama_tool_calls_json(&completed_calls)),
        );
    }

    schedule_keep_alive_unload(&state.model_pool, Some(model_name.clone()), req.keep_alive.as_ref());

    (
        StatusCode::OK,
        Json(json!({
            "model": model_name,
            "created_at": format_utc_iso8601(SystemTime::now()),
            "message": Value::Object(msg_obj),
            "done": true,
            "done_reason": if outcome.stop_reason == StopReason::Length { "length" } else { "stop" },
            "total_duration": total_ns,
            "load_duration": 0u64,
            "prompt_eval_count": outcome.prompt_tokens,
            "prompt_eval_duration": prompt_ns,
            "eval_count": outcome.completion_tokens,
            "eval_duration": eval_ns,
        })),
    )
        .into_response()
}

async fn ollama_generate_handler(
    State(state): State<AppState>,
    Json(req): Json<OllamaGenerateRequest>,
) -> Response {
    let mut req_metrics = MetricsRequestGuard::start(&state.metrics);
    let requested_model = req.model.clone();
    let (active, in_use_guard) = match state
        .model_pool
        .acquire_for_model(requested_model.as_deref())
        .await
    {
        Ok(pair) => pair,
        Err(err) => {
            req_metrics.mark_error();
            return lifecycle_err_response(err, false);
        }
    };

    let schema_json = match extract_ollama_format_schema(req.format.as_ref()) {
        Ok(s) => s,
        Err(msg) => {
            req_metrics.mark_error();
            return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
    };

    let raw_prompt = req.prompt.unwrap_or_default();
    let prompt_str = if req.raw.unwrap_or(false) {
        if let Some(sfx) = req.suffix.as_deref() {
            format!("{raw_prompt}{sfx}")
        } else {
            raw_prompt
        }
    } else {
        let mut msgs = Vec::new();
        if let Some(sys) = req.system.as_deref().filter(|s| !s.trim().is_empty()) {
            msgs.push(ChatMessage::text("system", sys));
        }
        msgs.push(ChatMessage::text("user", raw_prompt));
        render_chat_prompt(
            &active.chat_template,
            &msgs,
            &ChatRenderOptions {
                tools: None,
                enable_thinking: req.think,
                reasoning_effort: None,
                add_generation_prompt: true,
            },
        )
    };
    let starts_in_thinking = danlu_runtime::prompt_opens_thinking(&prompt_str, &active.thinking_tags);
    let prompt_tokens = {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        model.tokenizer().encode(&prompt_str, true)
    };
    let max_ctx = req
        .options
        .as_ref()
        .and_then(|o| o.num_ctx)
        .map(|c| c.min(active.config.max_seq_len as usize))
        .unwrap_or(active.config.max_seq_len as usize);
    if prompt_tokens.len() > max_ctx {
        req_metrics.mark_error();
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("prompt is too long: {} > {max_ctx}", prompt_tokens.len()),
        );
    }

    let (temperature, sampling, mut stop_seqs, opt_max) = map_ollama_sampling(req.options.as_ref());
    if !req.raw.unwrap_or(false) {
        for stop in stop_strings(active.template_family) {
            if !stop_seqs.iter().any(|s| s == stop) {
                stop_seqs.push((*stop).to_string());
            }
        }
    }
    let max_new = opt_max
        .unwrap_or(DEFAULT_MAX_TOKENS)
        .min((max_ctx - prompt_tokens.len()) as u32);
    let loop_guard_enabled = state.config.default_loop_guard;
    let thinking_budget = (req.think == Some(false))
        .then_some(0)
        .or(state.config.default_thinking_budget);
    let model_name = req.model.unwrap_or_else(|| active.id.clone());
    let stream_mode = req.stream.unwrap_or(true);
    let unload_after = should_unload_after(req.keep_alive.as_ref());

    if stream_mode {
        let (tx, rx) = mpsc::channel::<Bytes>(64);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let active_c = Arc::clone(&active);
        let model_c = model_name.clone();
        let metrics_c = Arc::clone(&state.metrics);
        let pool_c = Arc::clone(&state.model_pool);

        tokio::task::spawn_blocking(move || {
            let mut req_guard = req_metrics;
            let t_start = Instant::now();
            let mut feed = ToolFeed::new(&active_c, starts_in_thinking, false, false, None);
            let cfg = GenerationRequestCfg {
                prompt_tokens: &prompt_tokens,
                max_new_tokens: max_new,
                temperature,
                sampling,
                stop_sequences: &stop_seqs,
                schema_json: schema_json.as_deref(),
                defer_schema_until_answer: false,
                loop_guard_enabled,
                thinking_budget,
                starts_in_thinking,
                cancel: Some(cancel_worker.as_ref()),
                ephemeral: false,
            };

            let gen_res = run_generation_sync(&active_c, &cfg, |piece| {
                for ev in feed.push_str(piece) {
                    let chunk_opt = match ev {
                        ToolStreamEvent::TextDelta(t) => Some(json!({
                            "model": model_c,
                            "created_at": format_utc_iso8601(SystemTime::now()),
                            "response": t,
                            "done": false,
                        })),
                        ToolStreamEvent::ReasoningDelta(r) => Some(json!({
                            "model": model_c,
                            "created_at": format_utc_iso8601(SystemTime::now()),
                            "response": "",
                            "thinking": r,
                            "done": false,
                        })),
                        _ => None,
                    };
                    if let Some(chunk) = chunk_opt
                        && !send_ndjson_line(&tx, &chunk)
                    {
                        return false;
                    }
                }
                true
            });

            let (tail_evs, _, _) = feed.finish();
            for ev in tail_evs {
                let chunk_opt = match ev {
                    ToolStreamEvent::TextDelta(t) => Some(json!({
                        "model": model_c,
                        "created_at": format_utc_iso8601(SystemTime::now()),
                        "response": t,
                        "done": false,
                    })),
                    ToolStreamEvent::ReasoningDelta(r) => Some(json!({
                        "model": model_c,
                        "created_at": format_utc_iso8601(SystemTime::now()),
                        "response": "",
                        "thinking": r,
                        "done": false,
                    })),
                    _ => None,
                };
                if let Some(chunk) = chunk_opt
                    && !send_ndjson_line(&tx, &chunk)
                {
                    break;
                }
            }

            let total_ns = t_start.elapsed().as_nanos() as u64;
            let (done_reason, p_cnt, c_cnt, p_ns, e_ns) = match &gen_res {
                Ok(out) => {
                    record_outcome_metrics(&metrics_c, out);
                    let prompt_ns = ((out.ttft_ms.max(0.0)) * 1_000_000.0).round() as u64;
                    let prompt_ns = prompt_ns.min(total_ns);
                    let eval_ns = total_ns.saturating_sub(prompt_ns);
                    let reason = if out.stop_reason == StopReason::Length {
                        "length"
                    } else {
                        "stop"
                    };
                    (reason, out.prompt_tokens, out.completion_tokens, prompt_ns, eval_ns)
                }
                Err(_) => {
                    req_guard.mark_error();
                    ("error", prompt_tokens.len(), 0, 0, total_ns)
                }
            };
            let done_chunk = json!({
                "model": model_c,
                "created_at": format_utc_iso8601(SystemTime::now()),
                "response": "",
                "done": true,
                "done_reason": done_reason,
                "total_duration": total_ns,
                "load_duration": 0u64,
                "prompt_eval_count": p_cnt,
                "prompt_eval_duration": p_ns,
                "eval_count": c_cnt,
                "eval_duration": e_ns,
            });
            let _ = send_ndjson_line(&tx, &done_chunk); // ignore: client disconnect on terminal chunk.
            if unload_after {
                let sup = pool_c.supervisor_for(Some(&model_c));
                if let Ok(handle) = tokio::runtime::Handle::try_current() {
                    handle.spawn(async move {
                        tokio::task::yield_now().await;
                        if let Err(err) = sup.unload().await {
                            tracing::warn!(error = %err, "ollama keep_alive=0 unload failed");
                        }
                    });
                }
            }
        });

        return ndjson_response(rx, cancel, in_use_guard);
    }

    let active_c = Arc::clone(&active);
    let t_start = Instant::now();
    let gen_res = tokio::task::spawn_blocking(move || {
        let _hold = in_use_guard;
        let cfg = GenerationRequestCfg {
            prompt_tokens: &prompt_tokens,
            max_new_tokens: max_new,
            temperature,
            sampling,
            stop_sequences: &stop_seqs,
            schema_json: schema_json.as_deref(),
            defer_schema_until_answer: false,
            loop_guard_enabled,
            thinking_budget,
            starts_in_thinking,
            cancel: None,
            ephemeral: false,
        };
        run_generation_sync(&active_c, &cfg, |_| true)
    })
    .await;

    let outcome = match gen_res {
        Ok(Ok(out)) => out,
        Ok(Err(msg)) => {
            req_metrics.mark_error();
            return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
        Err(err) => {
            req_metrics.mark_error();
            return json_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", err.to_string());
        }
    };
    record_outcome_metrics(&state.metrics, &outcome);
    let total_ns = t_start.elapsed().as_nanos() as u64;
    let prompt_ns = ((outcome.ttft_ms.max(0.0)) * 1_000_000.0)
        .round()
        .min(total_ns as f64) as u64;
    let eval_ns = total_ns.saturating_sub(prompt_ns);

    let mut feed = ToolFeed::new(&active, starts_in_thinking, false, false, None);
    let mut text = String::new();
    let mut thinking = String::new();
    for ev in feed.push_str(&outcome.text) {
        match ev {
            ToolStreamEvent::TextDelta(t) => text.push_str(&t),
            ToolStreamEvent::ReasoningDelta(r) => thinking.push_str(&r),
            _ => {}
        }
    }
    let (tail_evs, _, _) = feed.finish();
    for ev in tail_evs {
        match ev {
            ToolStreamEvent::TextDelta(t) => text.push_str(&t),
            ToolStreamEvent::ReasoningDelta(r) => thinking.push_str(&r),
            _ => {}
        }
    }

    schedule_keep_alive_unload(&state.model_pool, Some(model_name.clone()), req.keep_alive.as_ref());

    let mut body = serde_json::Map::new();
    body.insert("model".into(), Value::String(model_name));
    body.insert(
        "created_at".into(),
        Value::String(format_utc_iso8601(SystemTime::now())),
    );
    body.insert("response".into(), Value::String(text));
    if !thinking.is_empty() {
        body.insert("thinking".into(), Value::String(thinking));
    }
    body.insert("done".into(), Value::Bool(true));
    body.insert(
        "done_reason".into(),
        Value::String(
            if outcome.stop_reason == StopReason::Length {
                "length"
            } else {
                "stop"
            }
            .to_string(),
        ),
    );
    body.insert("total_duration".into(), json!(total_ns));
    body.insert("load_duration".into(), json!(0u64));
    body.insert("prompt_eval_count".into(), json!(outcome.prompt_tokens));
    body.insert("prompt_eval_duration".into(), json!(prompt_ns));
    body.insert("eval_count".into(), json!(outcome.completion_tokens));
    body.insert("eval_duration".into(), json!(eval_ns));

    (StatusCode::OK, Json(Value::Object(body))).into_response()
}

async fn ollama_embed_handler(
    State(state): State<AppState>,
    Json(req): Json<OllamaEmbedRequest>,
) -> Response {
    let mut req_metrics = MetricsRequestGuard::start(&state.metrics);
    let requested_model = req.model.clone();
    let (active, in_use_guard) = match state
        .model_pool
        .acquire_for_model(requested_model.as_deref())
        .await
    {
        Ok(pair) => pair,
        Err(err) => {
            req_metrics.mark_error();
            return lifecycle_err_response(err, false);
        }
    };

    let inputs = req.input.into_vec();
    if inputs.is_empty() {
        req_metrics.mark_error();
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "input must contain at least one string".to_string(),
        );
    }

    let model_name = req.model.unwrap_or_else(|| active.id.clone());
    let truncate = req.truncate.unwrap_or(true);
    let dimensions = req.dimensions;
    let active_c = Arc::clone(&active);
    let t_start = Instant::now();
    let res = tokio::task::spawn_blocking(move || {
        let _hold = in_use_guard;
        compute_embeddings_batch(&active_c, &inputs, dimensions, truncate)
    })
    .await;

    let (embeddings, total_tokens) = match res {
        Ok(Ok(pair)) => pair,
        Ok(Err(msg)) => {
            req_metrics.mark_error();
            return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
        Err(err) => {
            req_metrics.mark_error();
            return json_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", err.to_string());
        }
    };

    let total_ns = t_start.elapsed().as_nanos() as u64;
    schedule_keep_alive_unload(&state.model_pool, Some(model_name.clone()), req.keep_alive.as_ref());

    (
        StatusCode::OK,
        Json(json!({
            "model": model_name,
            "embeddings": embeddings,
            "total_duration": total_ns,
            "load_duration": 0u64,
            "prompt_eval_count": total_tokens,
        })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_iso8601_formats_epoch_and_known_date() {
        assert_eq!(format_utc_iso8601(UNIX_EPOCH), "1970-01-01T00:00:00Z");
        let t = UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        assert_eq!(format_utc_iso8601(t), "2023-11-14T22:13:20Z");
    }

    #[test]
    fn keep_alive_parses_numbers_and_duration_strings() {
        assert_eq!(parse_keep_alive_secs(Some(&json!(0))), Some(0));
        assert_eq!(parse_keep_alive_secs(Some(&json!(-1))), Some(-1));
        assert_eq!(parse_keep_alive_secs(Some(&json!("0s"))), Some(0));
        assert_eq!(parse_keep_alive_secs(Some(&json!("5m"))), Some(300));
        assert_eq!(parse_keep_alive_secs(Some(&json!("2h"))), Some(7200));
        assert!(should_unload_after(Some(&json!("0m"))));
        assert!(!should_unload_after(Some(&json!("5m"))));
    }
}

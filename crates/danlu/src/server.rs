use crate::chat_template::{
    ChatMessage, ChatRenderOptions, ChatToolCall, normalize_tools_for_template, render_chat_prompt,
    stop_strings,
};
use crate::lifecycle::{
    ActiveModel, CountedBody, LifecycleError, ModelPool, ModelSupervisor, ModelTarget,
};
use crate::metrics::{ServerMetrics, apply_cors_headers, check_api_key};
use crate::tool_stream::{
    ToolCallError, ToolStreamEmitter, ToolStreamEvent, Utf8ChunkDecoder, build_tool_choice_schema,
};
use crate::turn_cache::TurnTokenCache;
use crate::top_ui::serve_ui_html;
use danlu_quant::Tokenizer;
use danlu_runtime::disk_checkpoint::DiskCheckpointStore;
use danlu_runtime::loop_guard::{
    GuardAction, LoopEvent, LoopGuard, LoopGuardConfig, prompt_opens_thinking,
};
use danlu_runtime::sampling::{
    SamplingParams, TopKAdjustedOutcome, sample_logits_with_bias, sample_topk_candidates,
    sample_topk_candidates_with_adjustments,
};
use danlu_runtime::speculative::generate_speculative_stream_deferred_with_policy;
use danlu_sched::radix::{
    CacheDiffDiag, CacheMissReason, CachePriority, KV_PAGE_TOKENS, PhysicalPagePool, RadixState,
    RetainedPayload,
};
use danlu_sched::spec::SplitMix64;
use danlu_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, MaskResult, TokenBitmask};
use axum::Router;
use axum::body::Body;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Json, Path, State};
use axum::http::header::{HeaderMap, HeaderName, HeaderValue, ORIGIN};
use axum::http::{Method, Request, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use futures_util::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::convert::Infallible;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

pub const DEFAULT_MAX_WS_ACTIVE_RESPONSES: usize = 16;
pub const DEFAULT_MAX_WS_STREAM_SLOTS: usize = 32;
pub const DEFAULT_MAX_TOKENS: u32 = 4096;
pub const WS_MAX_MESSAGE_BYTES: usize = 64 * 1024 * 1024;
const LOOP_EVENT_HEADER: HeaderName = HeaderName::from_static("x-danlu-loop-event");
const X_SHOULD_RETRY_HEADER: HeaderName = HeaderName::from_static("x-should-retry");
const RETRY_AFTER_HEADER: HeaderName = HeaderName::from_static("retry-after");
const CACHE_HIT_TOKENS_HEADER: HeaderName = HeaderName::from_static("x-danlu-cache-hit-tokens");
const CACHE_MISS_POS_HEADER: HeaderName = HeaderName::from_static("x-danlu-cache-miss-pos");
const CACHE_MISS_REASON_HEADER: HeaderName = HeaderName::from_static("x-danlu-cache-miss-reason");
const CACHE_SECTION_HEADER: HeaderName = HeaderName::from_static("x-danlu-cache-section");
const TURN_CACHE_HEADER: HeaderName = HeaderName::from_static("x-danlu-turn-cache");
const CACHE_CLASS_HEADER: HeaderName = HeaderName::from_static("x-danlu-cache-class");

/// Stream wrapper that sets `cancel` to `true` when dropped (for example on HTTP client disconnect).
pub struct CancelStream<S> {
    inner: Pin<Box<S>>,
    cancel: Arc<AtomicBool>,
}

impl<S> CancelStream<S> {
    pub fn new(stream: S, cancel: Arc<AtomicBool>) -> Self {
        Self {
            inner: Box::pin(stream),
            cancel,
        }
    }
}

impl<S: Stream> Stream for CancelStream<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(cx)
    }
}

impl<S> Drop for CancelStream<S> {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub ws_idle_timeout: Duration,
    pub idle_unload_after: Duration,
    pub max_ws_active_responses: usize,
    pub max_ws_stream_slots: usize,
    pub api_key: Option<String>,
    pub cors_enabled: bool,
    pub cors_origins: Vec<String>,
    pub default_loop_guard: bool,
    pub default_thinking_budget: Option<usize>,
    pub ui_enabled: bool,
    pub ctx_checkpoints: bool,
    pub ser_config: Option<(usize, f32)>,
    pub disk_cache_gb: u64,
    pub disk_cache_dir: Option<PathBuf>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            ws_idle_timeout: Duration::from_secs(300),
            idle_unload_after: Duration::ZERO,
            max_ws_active_responses: DEFAULT_MAX_WS_ACTIVE_RESPONSES,
            max_ws_stream_slots: DEFAULT_MAX_WS_STREAM_SLOTS,
            api_key: None,
            cors_enabled: false,
            cors_origins: Vec::new(),
            default_loop_guard: true,
            default_thinking_budget: None,
            ui_enabled: false,
            ctx_checkpoints: false,
            ser_config: None,
            disk_cache_gb: 0,
            disk_cache_dir: None,
        }
    }
}

pub(crate) fn default_disk_cache_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(local_app) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
            return PathBuf::from(local_app).join("danlu").join("kv");
        }
        if let Some(profile) = std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()) {
            return PathBuf::from(profile)
                .join(".cache")
                .join("danlu")
                .join("kv");
        }
        std::env::temp_dir().join("danlu-kv")
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(xdg).join("danlu").join("kv");
        }
        if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(home).join(".cache").join("danlu").join("kv");
        }
        std::env::temp_dir().join("danlu-kv")
    }
}

struct ModelCacheTree {
    is_hybrid: bool,
    pool: PhysicalPagePool,
    radix: RadixState,
}

#[derive(Default)]
pub struct ServerCacheTracker {
    trees: HashMap<String, ModelCacheTree>,
    pub cache_hits_total: u64,
    pub cache_misses_total: u64,
    pub cache_hit_tokens_total: u64,
    pub cache_prompt_tokens_total: u64,
}

impl ServerCacheTracker {
    pub fn has_warm_prefix(&self, model_id: &str, min_tokens: usize) -> bool {
        self.trees
            .get(model_id)
            .is_some_and(|tree| tree.radix.max_cached_prefix_tokens() >= min_tokens)
    }

    pub fn cached_prefix_tokens(&self, model_id: &str) -> usize {
        self.trees
            .get(model_id)
            .map_or(0, |tree| tree.radix.max_cached_prefix_tokens())
    }

    pub fn diagnose_and_record(
        &mut self,
        model_id: &str,
        is_hybrid: bool,
        tokens: &[u32],
        priority: CachePriority,
        session_id: Option<&str>,
    ) -> CacheDiffDiag {
        let tree = self
            .trees
            .entry(model_id.to_string())
            .or_insert_with(|| {
                let cap_pages = 4096usize;
                let radix = RadixState::new(cap_pages * 2, is_hybrid)
                    .expect("valid radix capacity for server cache tracker");
                ModelCacheTree {
                    is_hybrid,
                    pool: PhysicalPagePool::new(cap_pages),
                    radix,
                }
            });
        if tree.is_hybrid != is_hybrid {
            let cap_pages = 4096usize;
            if let Ok(radix) = RadixState::new(cap_pages * 2, is_hybrid) {
                tree.is_hybrid = is_hybrid;
                tree.pool = PhysicalPagePool::new(cap_pages);
                tree.radix = radix;
            }
        }

        let diag = tree.radix.diagnose_text_prefix(tokens);
        if priority == CachePriority::Ephemeral {
            return diag;
        }
        let page_toks = KV_PAGE_TOKENS as usize;
        let need_pages = tokens.len() / page_toks;
        if need_pages > 0 {
            if tree.pool.counts().free < need_pages {
                let _ = tree.radix.evict_pages(&mut tree.pool, need_pages); // ignore: best-effort tracker eviction.
            }
            if tree.pool.counts().free >= need_pages {
                let payload = if is_hybrid {
                    RetainedPayload::HybridCheckpoint {
                        state_slot: 0,
                        tail_page: None,
                    }
                } else {
                    RetainedPayload::KvPagesOnly
                };
                if let Err(err) = tree.radix.insert_text_with_priority(
                    &mut tree.pool,
                    tokens,
                    payload,
                    false,
                    priority,
                    session_id,
                ) {
                    tracing::debug!(error = %err, "cache diagnostics insertion skipped");
                }
            }
        }
        diag
    }
}

fn cache_miss_reason_slug(reason: CacheMissReason) -> &'static str {
    match reason {
        CacheMissReason::FullHit => "full_hit",
        CacheMissReason::EmptyPrompt => "empty_prompt",
        CacheMissReason::TreeEmpty => "tree_empty",
        CacheMissReason::TokenMismatch { .. } => "token_mismatch",
        CacheMissReason::MropePosMismatch { .. } => "mrope_pos_mismatch",
        CacheMissReason::MediaDigestMismatch => "media_digest_mismatch",
        CacheMissReason::HybridGdnBoundary => "hybrid_gdn_boundary",
        CacheMissReason::TailUnaligned => "tail_unaligned",
        CacheMissReason::EvictedOrMissingPage => "evicted_or_missing_page",
    }
}

fn classify_ephemeral(
    headers: &HeaderMap,
    prompt_len: usize,
    has_tools: bool,
    has_cache_hint: bool,
    warm_session_present: bool,
) -> bool {
    if let Some(raw) = headers.get(CACHE_CLASS_HEADER).and_then(|v| v.to_str().ok()) {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("ephemeral") {
            return true;
        }
        if trimmed.eq_ignore_ascii_case("normal") || trimmed.eq_ignore_ascii_case("pinned") {
            return false;
        }
    }
    warm_session_present && prompt_len < 512 && !has_tools && !has_cache_hint
}

fn resolve_cache_priority(
    prompt_cache_key: Option<&str>,
    has_cache_control: bool,
    is_ephemeral: bool,
) -> (CachePriority, Option<&str>) {
    if is_ephemeral {
        return (CachePriority::Ephemeral, None);
    }
    let session = prompt_cache_key.map(str::trim).filter(|s| !s.is_empty());
    let priority = if has_cache_control {
        CachePriority::CacheControl
    } else if session.is_some() {
        CachePriority::SessionAffinity
    } else {
        CachePriority::Normal
    };
    (priority, session)
}

fn value_has_cache_control(val: &Value) -> bool {
    match val {
        Value::Object(map) => {
            map.contains_key("cache_control")
                || map.values().any(value_has_cache_control)
        }
        Value::Array(arr) => arr.iter().any(value_has_cache_control),
        _ => false,
    }
}

fn record_and_diagnose_cache(
    state: &AppState,
    active: &ActiveModel,
    tokens: &[u32],
    priority: CachePriority,
    session_id: Option<&str>,
) -> CacheDiffDiag {
    let mut tracker = state
        .cache_tracker
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let diag = tracker.diagnose_and_record(
        &active.id,
        active.config.gdn_layer_count() > 0,
        tokens,
        priority,
        session_id,
    );
    if diag.hit_tokens > 0 {
        tracker.cache_hits_total += 1;
    } else {
        tracker.cache_misses_total += 1;
    }
    tracker.cache_hit_tokens_total += diag.hit_tokens as u64;
    tracker.cache_prompt_tokens_total += tokens.len() as u64;
    diag
}

fn attach_cache_diag_headers(resp: &mut Response, diag: &CacheDiffDiag) {
    if let Ok(hv) = HeaderValue::from_str(&diag.hit_tokens.to_string()) {
        resp.headers_mut().insert(CACHE_HIT_TOKENS_HEADER, hv);
    }
    let miss_pos_str = diag
        .miss_pos
        .map(|p| p.to_string())
        .unwrap_or_else(|| "none".to_string());
    if let Ok(hv) = HeaderValue::from_str(&miss_pos_str) {
        resp.headers_mut().insert(CACHE_MISS_POS_HEADER, hv);
    }
    resp.headers_mut().insert(
        CACHE_MISS_REASON_HEADER,
        HeaderValue::from_static(cache_miss_reason_slug(diag.miss_reason)),
    );
    resp.headers_mut().insert(
        CACHE_SECTION_HEADER,
        HeaderValue::from_static(diag.cache_section()),
    );
}

fn attach_turn_and_class_headers(resp: &mut Response, turn_hit: bool, is_ephemeral: bool) {
    resp.headers_mut().insert(
        TURN_CACHE_HEADER,
        HeaderValue::from_static(if turn_hit { "hit" } else { "miss" }),
    );
    resp.headers_mut().insert(
        CACHE_CLASS_HEADER,
        HeaderValue::from_static(if is_ephemeral { "ephemeral" } else { "normal" }),
    );
}

#[derive(Default)]
pub struct ResponseHistory {
    order: VecDeque<String>,
    entries: HashMap<String, String>,
    http_messages: HashMap<String, Vec<ChatMessage>>,
    http_objects: HashMap<String, Value>,
}

impl ResponseHistory {
    fn touch_id(&mut self, id: &str) {
        if self.entries.contains_key(id) || self.http_objects.contains_key(id) {
            return;
        }
        if self.order.len() >= 256
            && let Some(oldest) = self.order.pop_front()
        {
            self.entries.remove(&oldest);
            self.http_messages.remove(&oldest);
            self.http_objects.remove(&oldest);
        }
        self.order.push_back(id.to_string());
    }

    pub fn insert(&mut self, id: String, transcript: String) {
        self.touch_id(&id);
        self.entries.insert(id, transcript);
    }

    pub fn get(&self, id: &str) -> Option<&str> {
        self.entries.get(id).map(String::as_str)
    }

    pub fn insert_http(
        &mut self,
        id: String,
        transcript: String,
        messages: Vec<ChatMessage>,
        response_obj: Value,
    ) {
        self.touch_id(&id);
        self.entries.insert(id.clone(), transcript);
        self.http_messages.insert(id.clone(), messages);
        self.http_objects.insert(id, response_obj);
    }

    pub fn get_http_messages(&self, id: &str) -> Option<Vec<ChatMessage>> {
        self.http_messages.get(id).cloned()
    }

    pub fn get_http_object(&self, id: &str) -> Option<Value> {
        self.http_objects.get(id).cloned()
    }
}

fn init_disk_checkpoints(config: &ServerConfig) -> Option<Arc<Mutex<DiskCheckpointStore>>> {
    if config.disk_cache_gb == 0 {
        return None;
    }
    let dir = config
        .disk_cache_dir
        .clone()
        .unwrap_or_else(default_disk_cache_dir);
    let budget_bytes = config.disk_cache_gb.saturating_mul(1024 * 1024 * 1024);
    match DiskCheckpointStore::open(&dir, budget_bytes) {
        Ok(store) => Some(Arc::new(Mutex::new(store))),
        Err(err) => {
            tracing::warn!(
                dir = %dir.display(),
                error = %err,
                "failed to initialize disk checkpoint store; disabling disk checkpoints"
            );
            None
        }
    }
}

pub(crate) fn ensure_disk_checkpoints_attached(state: &AppState, active: &ActiveModel) {
    let Some(store) = state.disk_checkpoints.as_ref() else {
        return;
    };
    let mut model = active.model.lock().unwrap_or_else(|p| p.into_inner());
    if !model.has_disk_checkpoints() {
        model.attach_disk_checkpoints(active.id.clone(), Arc::clone(store));
    }
}

#[derive(Clone)]
pub struct AppState {
    pub supervisor: ModelSupervisor,
    pub model_pool: Arc<ModelPool>,
    pub config: ServerConfig,
    pub responses: Arc<Mutex<ResponseHistory>>,
    pub req_counter: Arc<AtomicU64>,
    pub metrics: Arc<ServerMetrics>,
    pub cache_tracker: Arc<Mutex<ServerCacheTracker>>,
    pub turn_cache: Arc<Mutex<TurnTokenCache>>,
    pub disk_checkpoints: Option<Arc<Mutex<DiskCheckpointStore>>>,
}

impl AppState {
    pub fn new(supervisor: ModelSupervisor, config: ServerConfig) -> Self {
        let model_pool = Arc::new(ModelPool::single(supervisor.clone()));
        let disk_checkpoints = init_disk_checkpoints(&config);
        Self {
            supervisor,
            model_pool,
            config,
            responses: Arc::new(Mutex::new(ResponseHistory::default())),
            req_counter: Arc::new(AtomicU64::new(1)),
            metrics: Arc::new(ServerMetrics::new()),
            cache_tracker: Arc::new(Mutex::new(ServerCacheTracker::default())),
            turn_cache: Arc::new(Mutex::new(TurnTokenCache::default())),
            disk_checkpoints,
        }
    }

    pub fn with_pool(model_pool: Arc<ModelPool>, config: ServerConfig) -> Self {
        let supervisor = model_pool.primary().clone();
        let disk_checkpoints = init_disk_checkpoints(&config);
        Self {
            supervisor,
            model_pool,
            config,
            responses: Arc::new(Mutex::new(ResponseHistory::default())),
            req_counter: Arc::new(AtomicU64::new(1)),
            metrics: Arc::new(ServerMetrics::new()),
            cache_tracker: Arc::new(Mutex::new(ServerCacheTracker::default())),
            turn_cache: Arc::new(Mutex::new(TurnTokenCache::default())),
            disk_checkpoints,
        }
    }

    pub(crate) fn next_id(&self, prefix: &str) -> String {
        let n = self.req_counter.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}_{n}")
    }
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(ui_page_handler))
        .route("/ui", get(ui_page_handler))
        .route("/health", get(health_handler))
        .route("/metrics", get(metrics_handler))
        .route("/v1/models", get(list_models_handler))
        .route("/v1/models/switch", post(switch_model_handler))
        .route("/v1/models/unload", post(unload_model_handler))
        .route("/v1/models/reload", post(reload_model_handler))
        .route(
            "/v1/cache/checkpoints",
            get(list_disk_checkpoints_handler).delete(clear_disk_checkpoints_handler),
        )
        .route(
            "/v1/cache/checkpoints/{id}",
            delete(delete_disk_checkpoint_handler),
        )
        .route("/v1/chat/completions", post(openai_chat_completions))
        .route("/v1/completions", post(openai_completions))
        .route("/v1/embeddings", post(openai_embeddings_handler))
        .route("/v1/rerank", post(rerank_handler))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        .route("/v1/responses", get(ws_responses_handler).post(http_responses_create))
        .route("/v1/responses/{id}", get(http_responses_get))
        .merge(crate::ollama::ollama_routes())
        .layer(middleware::from_fn_with_state(state.clone(), auth_and_cors_middleware))
        .with_state(state)
}

async fn list_disk_checkpoints_handler(State(state): State<AppState>) -> Response {
    let Some(store_arc) = state.disk_checkpoints.as_ref() else {
        return (
            StatusCode::OK,
            Json(json!({
                "enabled": false,
                "root_dir": Value::Null,
                "budget_bytes": 0,
                "used_bytes": 0,
                "count": 0,
                "checkpoints": []
            })),
        )
            .into_response();
    };
    let summary = store_arc.lock().unwrap_or_else(|p| p.into_inner()).list();
    (StatusCode::OK, Json(summary)).into_response()
}

async fn clear_disk_checkpoints_handler(State(state): State<AppState>) -> Response {
    let Some(store_arc) = state.disk_checkpoints.as_ref() else {
        return (StatusCode::OK, Json(json!({ "cleared": 0 }))).into_response();
    };
    let mut store = store_arc.lock().unwrap_or_else(|p| p.into_inner());
    match store.clear() {
        Ok(cleared) => (StatusCode::OK, Json(json!({ "cleared": cleared }))).into_response(),
        Err(err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            err.to_string(),
        ),
    }
}

async fn delete_disk_checkpoint_handler(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Response {
    let Some(store_arc) = state.disk_checkpoints.as_ref() else {
        return json_error(
            StatusCode::NOT_FOUND,
            "not_found",
            format!("disk checkpoint not found: {id}"),
        );
    };
    let mut store = store_arc.lock().unwrap_or_else(|p| p.into_inner());
    match store.delete(&id) {
        Ok(true) => (
            StatusCode::OK,
            Json(json!({ "deleted": true, "id": id })),
        )
            .into_response(),
        Ok(false) => json_error(
            StatusCode::NOT_FOUND,
            "not_found",
            format!("disk checkpoint not found: {id}"),
        ),
        Err(err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            err.to_string(),
        ),
    }
}

async fn ui_page_handler(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if !state.config.ui_enabled {
        return json_error(
            StatusCode::NOT_FOUND,
            "not_found",
            "web UI disabled (pass --ui to enable)".to_string(),
        );
    }
    serve_ui_html(&headers)
}

async fn auth_and_cors_middleware(
    State(state): State<AppState>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let origin = req
        .headers()
        .get(ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(ToString::to_string);
    let path = req.uri().path().to_string();
    let cors_wildcard = ["*".to_string()];
    let allowed_origins: &[String] = if state.config.cors_origins.is_empty() {
        &cors_wildcard
    } else {
        &state.config.cors_origins
    };

    if state.config.cors_enabled && req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        apply_cors_headers(origin.as_deref(), allowed_origins, resp.headers_mut());
        return resp;
    }

    let t_req = Instant::now();
    let method = req.method().clone();
    let requires_auth = path != "/health"
        && (path.starts_with("/v1/") || path.starts_with("/api/") || path == "/metrics");
    if requires_auth
        && let Some(expected) = state.config.api_key.as_deref().filter(|k| !k.is_empty())
        && !check_api_key(req.headers(), expected)
    {
        let mut resp = if path.starts_with("/v1/messages") {
            anthropic_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "invalid or missing API key".to_string(),
            )
        } else {
            json_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "invalid or missing API key".to_string(),
            )
        };
        if state.config.cors_enabled {
            apply_cors_headers(origin.as_deref(), allowed_origins, resp.headers_mut());
        }
        return resp;
    }

    let mut resp = next.run(req).await;
    if !resp.headers().contains_key(X_SHOULD_RETRY_HEADER) {
        let status = resp.status();
        attach_retry_headers(&mut resp, status);
    }
    if state.config.cors_enabled {
        apply_cors_headers(origin.as_deref(), allowed_origins, resp.headers_mut());
    }
    if path != "/health" && path != "/metrics" {
        let elapsed_ms = t_req.elapsed().as_secs_f64() * 1000.0;
        tracing::info!(
            method = %method,
            path = %path,
            status = resp.status().as_u16(),
            elapsed_ms = format_args!("{elapsed_ms:.1}"),
            "http request"
        );
    }
    resp
}

pub async fn serve_listener(
    listener: tokio::net::TcpListener,
    state: AppState,
) -> anyhow::Result<()> {
    crate::lifecycle::spawn_idle_reaper(
        state.supervisor.clone(),
        state.config.idle_unload_after,
    );
    let router = build_router(state);
    axum::serve(listener, router)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await; // ignore: ctrl_c exits cleanly if signal setup unavailable.
        })
        .await?;
    Ok(())
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn attach_retry_headers(resp: &mut Response, status: StatusCode) {
    match status {
        StatusCode::BAD_REQUEST | StatusCode::NOT_FOUND | StatusCode::UNPROCESSABLE_ENTITY => {
            resp.headers_mut()
                .insert(X_SHOULD_RETRY_HEADER, HeaderValue::from_static("false"));
        }
        StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE => {
            resp.headers_mut()
                .insert(X_SHOULD_RETRY_HEADER, HeaderValue::from_static("true"));
            resp.headers_mut()
                .insert(RETRY_AFTER_HEADER, HeaderValue::from_static("1"));
        }
        _ => {}
    }
}

fn json_error_with_code(
    status: StatusCode,
    err_type: &str,
    code: Option<&str>,
    message: String,
) -> Response {
    let mut err_obj = serde_json::Map::new();
    err_obj.insert("type".to_string(), Value::String(err_type.to_string()));
    if let Some(code_val) = code {
        err_obj.insert("code".to_string(), Value::String(code_val.to_string()));
    }
    err_obj.insert("message".to_string(), Value::String(message));
    let mut resp = (status, Json(json!({ "error": Value::Object(err_obj) }))).into_response();
    attach_retry_headers(&mut resp, status);
    resp
}

pub(crate) fn json_error(status: StatusCode, err_type: &str, message: String) -> Response {
    json_error_with_code(status, err_type, None, message)
}

fn anthropic_error(status: StatusCode, err_type: &str, message: String) -> Response {
    let mut resp = (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": message,
            }
        })),
    )
        .into_response();
    attach_retry_headers(&mut resp, status);
    resp
}

pub(crate) fn lifecycle_err_response(err: LifecycleError, anthropic_fmt: bool) -> Response {
    let status = match &err {
        LifecycleError::NoModelConfigured | LifecycleError::PrepareFailed { .. } => {
            StatusCode::BAD_REQUEST
        }
        LifecycleError::SwitchedBackAfterLoadFailure { .. } => StatusCode::CONFLICT,
        _ => StatusCode::SERVICE_UNAVAILABLE,
    };
    if anthropic_fmt {
        anthropic_error(status, "api_error", err.to_string())
    } else {
        json_error(status, "server_error", err.to_string())
    }
}

pub(crate) struct MetricsRequestGuard {
    metrics: Arc<ServerMetrics>,
    failed: bool,
}

impl MetricsRequestGuard {
    pub(crate) fn start(metrics: &Arc<ServerMetrics>) -> Self {
        metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        metrics.active_requests.fetch_add(1, Ordering::Relaxed);
        Self {
            metrics: Arc::clone(metrics),
            failed: false,
        }
    }

    pub(crate) fn mark_error(&mut self) {
        if !self.failed {
            self.failed = true;
            self.metrics.requests_errors.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl Drop for MetricsRequestGuard {
    fn drop(&mut self) {
        self.metrics.active_requests.fetch_sub(1, Ordering::Relaxed);
    }
}

async fn health_handler(State(state): State<AppState>) -> Response {
    let sup_state = state.supervisor.state();
    let tracker = state.supervisor.usage_tracker();
    let status_code = if matches!(sup_state, crate::lifecycle::SupervisorState::Failed) {
        StatusCode::SERVICE_UNAVAILABLE
    } else {
        StatusCode::OK
    };
    (
        status_code,
        Json(json!({
            "status": if status_code == StatusCode::OK { "ok" } else { "error" },
            "state": sup_state,
            "model": state.supervisor.active_model_id(),
            "active_requests": tracker.active_count(),
            "last_error": state.supervisor.last_error(),
        })),
    )
        .into_response()
}

pub(crate) fn sync_disk_checkpoint_metrics(state: &AppState) {
    let Some(store_arc) = state.disk_checkpoints.as_ref() else {
        return;
    };
    let (hits, spills) = store_arc.lock().unwrap_or_else(|p| p.into_inner()).io_stats();
    state
        .metrics
        .disk_checkpoint_hits_total
        .store(hits, Ordering::Relaxed);
    state
        .metrics
        .disk_checkpoint_spills_total
        .store(spills, Ordering::Relaxed);
}

async fn metrics_handler(State(state): State<AppState>) -> Response {
    sync_disk_checkpoint_metrics(&state);
    let (active_slots, max_slots, model_loaded) = state.supervisor.slot_metrics();
    let mut body = state
        .metrics
        .render_prometheus(active_slots, max_slots, model_loaded);
    let (hits, misses, hit_toks, prompt_toks) = {
        let tracker = state
            .cache_tracker
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        (
            tracker.cache_hits_total,
            tracker.cache_misses_total,
            tracker.cache_hit_tokens_total,
            tracker.cache_prompt_tokens_total,
        )
    };
    let hw = crate::commands::probe_hardware(false);
    let (vram_used, vram_total, dev_name) = if let Some(card) = hw.cards.first() {
        (
            card.total_vram_bytes.saturating_sub(card.free_vram_bytes),
            card.total_vram_bytes,
            card.name.as_str(),
        )
    } else {
        (0, 0, hw.cpu_brand.as_str())
    };
    let model_name = state
        .supervisor
        .active_model_id()
        .unwrap_or_else(|| "none".to_string());
    let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    body.push_str(&format!(
        "\n\
         # HELP danlu_cache_hits_total Total requests with prefix cache hit.\n\
         # TYPE danlu_cache_hits_total counter\n\
         danlu_cache_hits_total {hits}\n\
         # HELP danlu_cache_misses_total Total requests with prefix cache miss.\n\
         # TYPE danlu_cache_misses_total counter\n\
         danlu_cache_misses_total {misses}\n\
         # HELP danlu_cache_hit_tokens_total Cumulative prompt tokens served from prefix cache.\n\
         # TYPE danlu_cache_hit_tokens_total counter\n\
         danlu_cache_hit_tokens_total {hit_toks}\n\
         # HELP danlu_cache_prompt_tokens_total Cumulative prompt tokens evaluated for prefix cache.\n\
         # TYPE danlu_cache_prompt_tokens_total counter\n\
         danlu_cache_prompt_tokens_total {prompt_toks}\n\
         # HELP danlu_vram_used_bytes Estimated active GPU/unified memory used in bytes.\n\
         # TYPE danlu_vram_used_bytes gauge\n\
         danlu_vram_used_bytes {vram_used}\n\
         # HELP danlu_vram_total_bytes Total GPU/unified memory capacity in bytes.\n\
         # TYPE danlu_vram_total_bytes gauge\n\
         danlu_vram_total_bytes {vram_total}\n\
         # HELP danlu_host_ram_bytes Total host system RAM in bytes.\n\
         # TYPE danlu_host_ram_bytes gauge\n\
         danlu_host_ram_bytes {}\n\
         # HELP danlu_device_info Static server device and active model labels.\n\
         # TYPE danlu_device_info gauge\n\
         danlu_device_info{{name=\"{}\",model=\"{}\"}} 1\n",
        hw.total_ram_bytes,
        esc(dev_name),
        esc(&model_name),
    ));
    (
        StatusCode::OK,
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

async fn list_models_handler(State(state): State<AppState>) -> impl IntoResponse {
    let created = unix_timestamp();
    let expose_local = state.model_pool.exposes_discovered_local();
    let discovered = if expose_local {
        crate::local_models::discover_local_models()
    } else {
        Vec::new()
    };
    let has_discovered_primary = discovered.iter().any(|e| !e.is_draft);
    let pool_models = state.model_pool.list_models();
    let mut seen_ids = std::collections::HashSet::with_capacity(pool_models.len() + discovered.len());
    let mut data: Vec<Value> = Vec::with_capacity(pool_models.len() + discovered.len());

    for m in pool_models {
        if expose_local && has_discovered_primary && m.id == "danlu-unloaded" {
            continue;
        }
        seen_ids.insert(m.id.clone());
        data.push(json!({
            "id": m.id,
            "object": "model",
            "created": created,
            "owned_by": "danlu",
            "state": m.state,
            "pinned": m.pinned,
            "mode": "chat",
            "max_model_len": m.max_seq_len,
            "context_length": m.max_seq_len,
            "context_window": m.max_seq_len,
            "meta": { "n_ctx": m.max_seq_len },
            "input_modalities": ["text"],
            "output_modalities": ["text"],
            "supported_parameters": [
                "tools",
                "tool_choice",
                "reasoning_effort",
                "structured_outputs",
                "parallel_tool_calls"
            ],
        }));
    }

    if expose_local {
        for entry in discovered {
            if entry.is_draft || !seen_ids.insert(entry.name.clone()) {
                continue;
            }
            data.push(json!({
                "id": entry.name,
                "object": "model",
                "created": created,
                "owned_by": "danlu",
                "state": "unloaded",
                "pinned": false,
                "source": entry.source.tag(),
                "format": entry.format,
                "mode": "chat",
                "max_model_len": serde_json::Value::Null,
                "context_length": serde_json::Value::Null,
                "context_window": serde_json::Value::Null,
                "meta": {},
                "input_modalities": ["text"],
                "output_modalities": ["text"],
                "supported_parameters": [
                    "tools",
                    "tool_choice",
                    "reasoning_effort",
                    "structured_outputs",
                    "parallel_tool_calls"
                ],
            }));
        }
    }

    Json(json!({
        "object": "list",
        "data": data,
    }))
}

#[derive(Deserialize)]
struct SwitchRequest {
    model: String,
    id: Option<String>,
    #[serde(default)]
    draft: Option<String>,
    #[serde(default)]
    synthetic: bool,
}

async fn switch_model_handler(
    State(state): State<AppState>,
    Json(req): Json<SwitchRequest>,
) -> Response {
    let (target, model_id) = match crate::local_models::resolve_local_spec(&req.model) {
        Ok(crate::local_models::LocalResolution::Local { path, display_name }) => {
            let resolved_draft = match req.draft.as_deref() {
                Some(d) => match crate::local_models::resolve_local_spec(d) {
                    Ok(crate::local_models::LocalResolution::Local { path: dp, .. }) => {
                        Some(dp.to_string_lossy().into_owned())
                    }
                    Ok(crate::local_models::LocalResolution::Passthrough(s)) => Some(s),
                    Err(err) => {
                        let mut resp = (
                            StatusCode::BAD_REQUEST,
                            Json(json!({ "error": err.to_string() })),
                        )
                            .into_response();
                        attach_retry_headers(&mut resp, StatusCode::BAD_REQUEST);
                        return resp;
                    }
                },
                None => None,
            };
            let base = ModelTarget::Path(path);
            let tgt = match resolved_draft {
                Some(d) => ModelTarget::WithDraft {
                    target: Box::new(base),
                    draft: d,
                },
                None => base,
            };
            (tgt, req.id.unwrap_or(display_name))
        }
        Ok(crate::local_models::LocalResolution::Passthrough(passthru)) => {
            let target = ModelTarget::parse_with_draft(
                &passthru,
                req.draft.as_deref(),
                req.synthetic,
            );
            let id = req.id.unwrap_or_else(|| target.display_id());
            (target, id)
        }
        Err(err) => {
            let mut resp = (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": err.to_string() })),
            )
                .into_response();
            attach_retry_headers(&mut resp, StatusCode::BAD_REQUEST);
            return resp;
        }
    };
    match state.supervisor.switch_model(model_id.clone(), target).await {
        Ok(active) => (
            StatusCode::OK,
            Json(json!({
                "status": "serving",
                "model": active.id,
                "draft": active.draft_id,
                "stage_history": state.supervisor.stage_history(),
                "vram_plan": active.vram_plan,
            })),
        )
            .into_response(),
        Err(err) => {
            let status = match &err {
                LifecycleError::PrepareFailed { .. } => StatusCode::BAD_REQUEST,
                _ => StatusCode::INTERNAL_SERVER_ERROR,
            };
            let mut resp = (
                status,
                Json(json!({
                    "error": err.to_string(),
                    "state": state.supervisor.state(),
                    "active_model": state.supervisor.active_model_id(),
                    "stage_history": state.supervisor.stage_history(),
                })),
            )
                .into_response();
            attach_retry_headers(&mut resp, status);
            resp
        }
    }
}

async fn unload_model_handler(State(state): State<AppState>) -> Response {
    match state.supervisor.unload().await {
        Ok(()) => (
            StatusCode::OK,
            Json(json!({
                "status": "unloaded",
                "state": state.supervisor.state(),
            })),
        )
            .into_response(),
        Err(err) => lifecycle_err_response(err, false),
    }
}

async fn reload_model_handler(State(state): State<AppState>) -> Response {
    match state.supervisor.reload().await {
        Ok(active) => (
            StatusCode::OK,
            Json(json!({
                "status": "serving",
                "model": active.id,
                "state": state.supervisor.state(),
            })),
        )
            .into_response(),
        Err(err) => lifecycle_err_response(err, false),
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: Option<bool>,
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct ChatMessageInput {
    pub(crate) role: String,
    #[serde(default)]
    pub(crate) content: Value,
    #[serde(default)]
    pub(crate) name: Option<String>,
    #[serde(default)]
    pub(crate) tool_call_id: Option<String>,
    #[serde(default)]
    pub(crate) tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub(crate) reasoning_content: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum StringOrVec {
    One(String),
    Many(Vec<String>),
}

impl StringOrVec {
    pub(crate) fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s],
            Self::Many(v) => v,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
struct ChatResponseFormat {
    #[serde(rename = "type")]
    kind: String,
    json_schema: Option<ChatJsonSchemaSpec>,
}

#[derive(Clone, Debug, Deserialize)]
struct ChatJsonSchemaSpec {
    #[allow(dead_code)]
    name: Option<String>,
    schema: Option<Value>,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct AnthropicThinkingSpec {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    budget_tokens: Option<usize>,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SamplingOverrides {
    pub(crate) top_p: Option<f32>,
    pub(crate) top_k: Option<usize>,
    pub(crate) seed: Option<u64>,
    pub(crate) repetition_penalty: Option<f32>,
    pub(crate) presence_penalty: Option<f32>,
    pub(crate) frequency_penalty: Option<f32>,
    pub(crate) min_p: Option<f32>,
    pub(crate) dry_multiplier: Option<f32>,
    pub(crate) dry_base: Option<f32>,
    pub(crate) dry_allowed_length: Option<usize>,
    pub(crate) dry_count_multiplier: Option<f32>,
    pub(crate) dry_count_base: Option<f32>,
    pub(crate) dry_count_allowed: Option<usize>,
    pub(crate) dry_count_min_match: Option<usize>,
    pub(crate) dry_penalty_last_n: Option<usize>,
    pub(crate) xtc_probability: Option<f32>,
    pub(crate) xtc_threshold: Option<f32>,
    pub(crate) adaptive_target: Option<f32>,
    pub(crate) adaptive_decay: Option<f32>,
}

impl SamplingOverrides {
    fn into_params(self, temperature: f32) -> SamplingParams {
        let mut params = SamplingParams::interactive_default();
        params.temperature = temperature;
        if let Some(v) = self.top_k {
            params.top_k = v;
        }
        if let Some(v) = self.top_p {
            params.top_p = v;
        }
        if let Some(v) = self.seed {
            params.seed = v;
        }
        if let Some(v) = self.repetition_penalty {
            params.repetition_penalty = v;
        }
        if let Some(v) = self.presence_penalty {
            params.presence_penalty = v;
        }
        if let Some(v) = self.frequency_penalty {
            params.frequency_penalty = v;
        }
        if let Some(v) = self.min_p {
            params.min_p = v;
        }
        if let Some(v) = self.dry_multiplier {
            params.dry_multiplier = v;
        }
        if let Some(v) = self.dry_base {
            params.dry_base = v;
        }
        if let Some(v) = self.dry_allowed_length {
            params.dry_allowed_length = v;
        }
        if let Some(v) = self.dry_count_multiplier {
            params.dry_count_multiplier = v;
        }
        if let Some(v) = self.dry_count_base {
            params.dry_count_base = v;
        }
        if let Some(v) = self.dry_count_allowed {
            params.dry_count_allowed = v;
        }
        if let Some(v) = self.dry_count_min_match {
            params.dry_count_min_match = v;
        }
        if let Some(v) = self.dry_penalty_last_n {
            params.dry_penalty_last_n = v;
        }
        if let Some(v) = self.xtc_probability {
            params.xtc_probability = v;
        }
        if let Some(v) = self.xtc_threshold {
            params.xtc_threshold = v;
        }
        if let Some(v) = self.adaptive_target {
            params.adaptive_target = v;
        }
        if let Some(v) = self.adaptive_decay {
            params.adaptive_decay = v;
        }
        params
    }
}

#[derive(Clone, Debug, Deserialize)]
struct ChatCompletionRequest {
    model: Option<String>,
    messages: Vec<ChatMessageInput>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    max_completion_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    dry_multiplier: Option<f32>,
    #[serde(default)]
    dry_base: Option<f32>,
    #[serde(default)]
    dry_allowed_length: Option<usize>,
    #[serde(default)]
    dry_count_multiplier: Option<f32>,
    #[serde(default)]
    dry_count_base: Option<f32>,
    #[serde(default)]
    dry_count_allowed: Option<usize>,
    #[serde(default)]
    dry_count_min_match: Option<usize>,
    #[serde(default)]
    dry_penalty_last_n: Option<usize>,
    #[serde(default)]
    xtc_probability: Option<f32>,
    #[serde(default)]
    xtc_threshold: Option<f32>,
    #[serde(default)]
    adaptive_target: Option<f32>,
    #[serde(default)]
    adaptive_decay: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    stop: Option<StringOrVec>,
    #[serde(default)]
    response_format: Option<ChatResponseFormat>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    loop_guard: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    store: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    prompt_cache_key: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    cache_control: Option<Value>,
    #[serde(default)]
    #[allow(dead_code)]
    parallel_tool_calls: Option<bool>,
}

#[derive(Clone, Debug, Deserialize)]
struct CompletionRequest {
    model: Option<String>,
    prompt: StringOrVec,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    dry_multiplier: Option<f32>,
    #[serde(default)]
    dry_base: Option<f32>,
    #[serde(default)]
    dry_allowed_length: Option<usize>,
    #[serde(default)]
    dry_count_multiplier: Option<f32>,
    #[serde(default)]
    dry_count_base: Option<f32>,
    #[serde(default)]
    dry_count_allowed: Option<usize>,
    #[serde(default)]
    dry_count_min_match: Option<usize>,
    #[serde(default)]
    dry_penalty_last_n: Option<usize>,
    #[serde(default)]
    xtc_probability: Option<f32>,
    #[serde(default)]
    xtc_threshold: Option<f32>,
    #[serde(default)]
    adaptive_target: Option<f32>,
    #[serde(default)]
    adaptive_decay: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    stop: Option<StringOrVec>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    loop_guard: Option<bool>,
}

#[derive(Clone, Debug, Deserialize)]
struct AnthropicMessageInput {
    role: String,
    content: Value,
}

#[derive(Clone, Debug, Deserialize)]
struct AnthropicMessagesRequest {
    model: Option<String>,
    max_tokens: u32,
    #[serde(default)]
    system: Option<Value>,
    messages: Vec<AnthropicMessageInput>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    dry_multiplier: Option<f32>,
    #[serde(default)]
    dry_base: Option<f32>,
    #[serde(default)]
    dry_allowed_length: Option<usize>,
    #[serde(default)]
    dry_count_multiplier: Option<f32>,
    #[serde(default)]
    dry_count_base: Option<f32>,
    #[serde(default)]
    dry_count_allowed: Option<usize>,
    #[serde(default)]
    dry_count_min_match: Option<usize>,
    #[serde(default)]
    dry_penalty_last_n: Option<usize>,
    #[serde(default)]
    xtc_probability: Option<f32>,
    #[serde(default)]
    xtc_threshold: Option<f32>,
    #[serde(default)]
    adaptive_target: Option<f32>,
    #[serde(default)]
    adaptive_decay: Option<f32>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    thinking: Option<AnthropicThinkingSpec>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    loop_guard: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    cache_control: Option<Value>,
}

#[derive(Clone, Debug, Deserialize)]
struct AnthropicCountTokensRequest {
    #[allow(dead_code)]
    model: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    max_tokens: Option<u32>,
    #[serde(default)]
    system: Option<Value>,
    messages: Vec<AnthropicMessageInput>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    thinking: Option<AnthropicThinkingSpec>,
    #[serde(default)]
    #[allow(dead_code)]
    cache_control: Option<Value>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ToolChoiceMode {
    Auto,
    None,
    Required,
    Named(String),
}

fn parse_tool_choice(raw: Option<&Value>, anthropic_style: bool) -> Result<ToolChoiceMode, String> {
    let Some(val) = raw else {
        return Ok(ToolChoiceMode::Auto);
    };
    match val {
        Value::Null => Ok(ToolChoiceMode::Auto),
        Value::String(s) => match s.as_str() {
            "auto" => Ok(ToolChoiceMode::Auto),
            "none" => Ok(ToolChoiceMode::None),
            "required" => Ok(ToolChoiceMode::Required),
            "any" if anthropic_style => Ok(ToolChoiceMode::Required),
            other => Err(format!("unsupported tool_choice {other:?}")),
        },
        Value::Object(map) => {
            let kind = map.get("type").and_then(Value::as_str);
            match kind {
                Some("auto") => Ok(ToolChoiceMode::Auto),
                Some("none") => Ok(ToolChoiceMode::None),
                Some("any") | Some("required") => Ok(ToolChoiceMode::Required),
                Some("tool") => {
                    let name = map
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| "tool_choice.name is required for type=\"tool\"".to_string())?;
                    Ok(ToolChoiceMode::Named(name.to_string()))
                }
                Some("custom") => {
                    let name = map
                        .get("custom")
                        .and_then(|c| c.get("name"))
                        .and_then(Value::as_str)
                        .or_else(|| map.get("name").and_then(Value::as_str))
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            "tool_choice.name is required for type=\"custom\"".to_string()
                        })?;
                    Ok(ToolChoiceMode::Named(name.to_string()))
                }
                Some("function") => {
                    let name = map
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .or_else(|| map.get("name").and_then(Value::as_str))
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            "tool_choice.function.name is required for type=\"function\"".to_string()
                        })?;
                    Ok(ToolChoiceMode::Named(name.to_string()))
                }
                Some(other) => Err(format!("unsupported tool_choice.type {other:?}")),
                None => {
                    if let Some(name) = map.get("name").and_then(Value::as_str)
                        && !name.is_empty()
                    {
                        Ok(ToolChoiceMode::Named(name.to_string()))
                    } else {
                        Err("tool_choice object missing \"type\"".to_string())
                    }
                }
            }
        }
        _ => Err("tool_choice must be a string or object".to_string()),
    }
}

fn extract_text_from_value(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                if let Some(s) = part.as_str() {
                    if !out.is_empty() && !s.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(s);
                } else if let Some(txt) = part.get("text").and_then(Value::as_str) {
                    if !out.is_empty() && !txt.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(txt);
                } else if let Some(content) = part.get("content") {
                    let nested = extract_text_from_value(content);
                    if !nested.is_empty() {
                        if !out.is_empty() {
                            out.push('\n');
                        }
                        out.push_str(&nested);
                    }
                }
            }
            out
        }
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn parse_tool_arguments_value(raw: Option<&Value>) -> Value {
    match raw {
        None | Some(Value::Null) => json!({}),
        Some(Value::Object(_)) => raw.cloned().unwrap_or_else(|| json!({})),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                json!({})
            } else if let Ok(parsed @ Value::Object(_)) = serde_json::from_str::<Value>(trimmed) {
                parsed
            } else {
                Value::String(s.clone())
            }
        }
        Some(other) => other.clone(),
    }
}

fn parse_openai_tool_calls(raw_calls: Option<&[Value]>) -> Vec<ChatToolCall> {
    let Some(items) = raw_calls else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let (name, raw_args) = if let Some(func) = obj.get("function").and_then(Value::as_object)
            && let Some(n) = func.get("name").and_then(Value::as_str)
        {
            (n, func.get("arguments"))
        } else if let Some(n) = obj.get("name").and_then(Value::as_str) {
            (n, obj.get("arguments").or_else(|| obj.get("input")))
        } else {
            continue;
        };
        if name.trim().is_empty() {
            continue;
        }
        out.push(ChatToolCall {
            id,
            name: name.to_string(),
            arguments: parse_tool_arguments_value(raw_args),
        });
    }
    out
}

fn map_openai_reasoning_effort(raw: Option<&str>) -> Option<&'static str> {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("none" | "off" | "disabled") => Some("off"),
        Some("low" | "minimal") => Some("low"),
        Some("medium" | "high") => Some("high"),
        Some("xhigh" | "max") => Some("xhigh"),
        _ => None,
    }
}

/// Normalizes multi-turn tool history prior to template rendering:
/// - injects synthetic `"Tool result missing"` replies for dangling assistant `tool_calls`,
/// - coerces empty/whitespace tool output to `"(no tool output)"`,
/// - preserves `reasoning_content` across tool-call turns within the active assistant cycle
///   while clearing older turns' thoughts before the latest user message.
pub fn normalize_tool_history(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let last_user_idx = messages
        .iter()
        .rposition(|m| m.role.eq_ignore_ascii_case("user"));

    let mut out = Vec::with_capacity(messages.len());
    let mut i = 0usize;
    while i < messages.len() {
        let mut msg = messages[i].clone();

        if msg.role.eq_ignore_ascii_case("assistant")
            && last_user_idx.is_some_and(|u_idx| i < u_idx)
        {
            msg.reasoning_content = None;
        }

        if msg.role.eq_ignore_ascii_case("tool") {
            if msg.content.trim().is_empty() {
                msg.content = "(no tool output)".to_string();
            }
            out.push(msg);
            i += 1;
            continue;
        }

        let is_assistant_with_calls =
            msg.role.eq_ignore_ascii_case("assistant") && !msg.tool_calls.is_empty();
        let calls = msg.tool_calls.clone();
        out.push(msg);
        i += 1;

        if is_assistant_with_calls {
            let mut matched_ids: HashSet<String> = HashSet::new();
            let mut unkeyed_replies = 0usize;
            while i < messages.len() && messages[i].role.eq_ignore_ascii_case("tool") {
                let mut reply = messages[i].clone();
                if reply.content.trim().is_empty() {
                    reply.content = "(no tool output)".to_string();
                }
                if let Some(id) = reply.tool_call_id.as_ref().filter(|s| !s.is_empty()) {
                    matched_ids.insert(id.clone());
                } else {
                    unkeyed_replies += 1;
                }
                out.push(reply);
                i += 1;
            }
            for tc in &calls {
                let is_matched = match tc.id.as_ref().filter(|s| !s.is_empty()) {
                    Some(id) => {
                        if matched_ids.remove(id) {
                            true
                        } else if unkeyed_replies > 0 {
                            unkeyed_replies -= 1;
                            true
                        } else {
                            false
                        }
                    }
                    None => {
                        if unkeyed_replies > 0 {
                            unkeyed_replies -= 1;
                            true
                        } else {
                            false
                        }
                    }
                };
                if !is_matched {
                    out.push(ChatMessage {
                        role: "tool".to_string(),
                        content: "Tool result missing".to_string(),
                        reasoning_content: None,
                        tool_calls: Vec::new(),
                        tool_call_id: tc.id.clone(),
                        name: Some(tc.name.clone()),
                    });
                }
            }
        }
    }
    out
}

fn build_openai_chat_messages(messages: &[ChatMessageInput]) -> Vec<ChatMessage> {
    let raw_msgs: Vec<ChatMessage> = messages
        .iter()
        .map(|msg| ChatMessage {
            role: msg.role.clone(),
            content: extract_text_from_value(&msg.content),
            reasoning_content: msg.reasoning_content.clone(),
            tool_calls: parse_openai_tool_calls(msg.tool_calls.as_deref()),
            tool_call_id: msg.tool_call_id.clone(),
            name: msg.name.clone(),
        })
        .collect();
    normalize_tool_history(&raw_msgs)
}

pub(crate) fn format_openai_prompt(
    active: &ActiveModel,
    messages: &[ChatMessageInput],
    tools: Option<&[Value]>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> String {
    let chat_msgs = build_openai_chat_messages(messages);
    let normalized_tools = tools.map(normalize_tools_for_template);
    render_chat_prompt(
        &active.chat_template,
        &chat_msgs,
        &ChatRenderOptions {
            tools: normalized_tools.as_deref(),
            enable_thinking,
            reasoning_effort,
            add_generation_prompt: true,
        },
    )
}

fn resolve_turn_cached_prompt(
    state: &AppState,
    active: &ActiveModel,
    chat_msgs: &[ChatMessage],
    tools: Option<&[Value]>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> (Vec<u32>, bool, bool) {
    let normalized_tools = tools.map(normalize_tools_for_template);
    let opts = ChatRenderOptions {
        tools: normalized_tools.as_deref(),
        enable_thinking,
        reasoning_effort,
        add_generation_prompt: true,
    };
    let tail_slice = &chat_msgs[chat_msgs.len().saturating_sub(2)..];
    let tail_str = if active.thinking_tags.open_text.is_empty() {
        String::new()
    } else {
        render_chat_prompt(&active.chat_template, tail_slice, &opts)
    };
    let starts_in_thinking =
        !tail_str.is_empty() && prompt_opens_thinking(&tail_str, &active.thinking_tags);
    let (tokens, hit) = {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        let turn_cache = state.turn_cache.lock().unwrap_or_else(|p| p.into_inner());
        turn_cache.resolve_prompt_tokens(
            &active.id,
            chat_msgs,
            &active.chat_template,
            &opts,
            model.tokenizer(),
        )
    };
    if hit {
        state
            .metrics
            .turn_cache_hits_total
            .fetch_add(1, Ordering::Relaxed);
    } else {
        state
            .metrics
            .turn_cache_misses_total
            .fetch_add(1, Ordering::Relaxed);
    }
    (tokens, hit, starts_in_thinking)
}

fn tool_call_error_response(errors: &[ToolCallError], anthropic: bool) -> Response {
    let first_reason = errors
        .first()
        .map_or("tool call validation failed", |e| e.reason.as_str());
    let message = format!("tool call validation failed: {first_reason}");
    let body = if anthropic {
        json!({
            "type": "error",
            "error": {
                "type": "invalid_tool_call",
                "message": message,
                "errors": errors,
            }
        })
    } else {
        json!({
            "error": {
                "type": "invalid_tool_call",
                "message": message,
                "errors": errors,
            }
        })
    };
    (StatusCode::UNPROCESSABLE_ENTITY, Json(body)).into_response()
}

fn anthropic_messages_to_chat_messages(
    system: Option<&Value>,
    messages: &[AnthropicMessageInput],
) -> Vec<ChatMessage> {
    let mut chat_msgs = Vec::with_capacity(messages.len() + 1);
    if let Some(sys) = system {
        let sys_text = extract_text_from_value(sys);
        if !sys_text.is_empty() {
            chat_msgs.push(ChatMessage::text("system", sys_text));
        }
    }
    for msg in messages {
        match &msg.content {
            Value::Array(parts) => {
                if msg.role.eq_ignore_ascii_case("assistant") {
                    let mut text_parts = Vec::new();
                    let mut think_parts = Vec::new();
                    let mut tool_calls = Vec::new();
                    for part in parts {
                        let kind = part.get("type").and_then(Value::as_str);
                        match kind {
                            Some("thinking") => {
                                if let Some(t) = part.get("thinking").and_then(Value::as_str)
                                    && !t.is_empty()
                                {
                                    think_parts.push(t.to_string());
                                }
                            }
                            Some("tool_use") => {
                                if let Some(name) = part.get("name").and_then(Value::as_str)
                                    && !name.trim().is_empty()
                                {
                                    let id = part
                                        .get("id")
                                        .and_then(Value::as_str)
                                        .filter(|s| !s.is_empty())
                                        .map(ToString::to_string);
                                    tool_calls.push(ChatToolCall {
                                        id,
                                        name: name.to_string(),
                                        arguments: parse_tool_arguments_value(part.get("input")),
                                    });
                                }
                            }
                            Some("text") | None => {
                                if let Some(t) = part.get("text").and_then(Value::as_str)
                                    && !t.is_empty()
                                {
                                    text_parts.push(t.to_string());
                                }
                            }
                            _ => {}
                        }
                    }
                    chat_msgs.push(ChatMessage {
                        role: "assistant".to_string(),
                        content: text_parts.join("\n"),
                        reasoning_content: (!think_parts.is_empty())
                            .then(|| think_parts.join("\n")),
                        tool_calls,
                        tool_call_id: None,
                        name: None,
                    });
                } else {
                    let mut tool_msgs = Vec::new();
                    let mut user_text_parts = Vec::new();
                    for part in parts {
                        let kind = part.get("type").and_then(Value::as_str);
                        if kind == Some("tool_result") {
                            let tool_use_id = part
                                .get("tool_use_id")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .map(ToString::to_string);
                            let mut body = part
                                .get("content")
                                .map(extract_text_from_value)
                                .unwrap_or_default();
                            if part.get("is_error").and_then(Value::as_bool) == Some(true) {
                                body = if body.is_empty() {
                                    "[Tool Error]".to_string()
                                } else {
                                    format!("[Tool Error]\n{body}")
                                };
                            }
                            tool_msgs.push(ChatMessage {
                                role: "tool".to_string(),
                                content: body,
                                reasoning_content: None,
                                tool_calls: Vec::new(),
                                tool_call_id: tool_use_id,
                                name: None,
                            });
                        } else if let Some(s) = part.as_str() {
                            if !s.is_empty() {
                                user_text_parts.push(s.to_string());
                            }
                        } else if let Some(t) = part.get("text").and_then(Value::as_str)
                            && !t.is_empty()
                        {
                            user_text_parts.push(t.to_string());
                        }
                    }
                    chat_msgs.extend(tool_msgs);
                    if !user_text_parts.is_empty() || chat_msgs.last().is_none_or(|m| m.role != "tool") {
                        chat_msgs.push(ChatMessage::text(
                            msg.role.clone(),
                            user_text_parts.join("\n"),
                        ));
                    }
                }
            }
            other => {
                chat_msgs.push(ChatMessage::text(
                    msg.role.clone(),
                    extract_text_from_value(other),
                ));
            }
        }
    }
    chat_msgs
}

fn format_anthropic_prompt(
    active: &ActiveModel,
    system: Option<&Value>,
    messages: &[AnthropicMessageInput],
    tools: Option<&[Value]>,
    enable_thinking: Option<bool>,
) -> String {
    let raw_msgs = anthropic_messages_to_chat_messages(system, messages);
    let chat_msgs = normalize_tool_history(&raw_msgs);
    let normalized_tools = tools.map(normalize_tools_for_template);
    render_chat_prompt(
        &active.chat_template,
        &chat_msgs,
        &ChatRenderOptions {
            tools: normalized_tools.as_deref(),
            enable_thinking,
            reasoning_effort: None,
            add_generation_prompt: true,
        },
    )
}

fn extract_schema_json(rf: Option<&ChatResponseFormat>) -> Result<Option<String>, String> {
    let Some(spec) = rf else {
        return Ok(None);
    };
    match spec.kind.as_str() {
        "text" => Ok(None),
        "json_object" => Ok(Some("{\"type\":\"object\"}".to_string())),
        "json_schema" => {
            let schema_val = spec
                .json_schema
                .as_ref()
                .and_then(|s| s.schema.as_ref())
                .ok_or_else(|| "response_format.json_schema.schema is required".to_string())?;
            Ok(Some(schema_val.to_string()))
        }
        other => Err(format!("unsupported response_format.type {other:?}")),
    }
}

fn push_piece_with_stops(
    generated: &mut String,
    piece: &str,
    stop_sequences: &[String],
    matched_stop: &mut Option<String>,
    on_piece: &mut impl FnMut(&str) -> bool,
) -> Option<StopReason> {
    if piece.is_empty() {
        return None;
    }
    let prev_len = generated.len();
    generated.push_str(piece);
    let mut earliest: Option<(usize, &str)> = None;
    for s in stop_sequences {
        if s.is_empty() {
            continue;
        }
        let mut from = prev_len.saturating_sub(s.len().saturating_sub(1));
        while !generated.is_char_boundary(from) {
            from -= 1;
        }
        if let Some(rel) = generated[from..].find(s.as_str()) {
            let abs = from + rel;
            if earliest.is_none_or(|(cur, _)| abs < cur) {
                earliest = Some((abs, s.as_str()));
            }
        }
    }
    if let Some((cut, stop_str)) = earliest {
        *matched_stop = Some(stop_str.to_string());
        if cut > prev_len && !on_piece(&generated[prev_len..cut]) {
            generated.truncate(cut);
            return Some(StopReason::Cancelled);
        }
        generated.truncate(cut);
        return Some(StopReason::StopSequence);
    }
    if !on_piece(piece) {
        return Some(StopReason::Cancelled);
    }
    None
}

fn decode_token_piece(tok: &Tokenizer, id: u32, utf8: &mut Utf8ChunkDecoder) -> String {
    if tok.bos_id() == Some(id) || tok.eos_id() == Some(id) {
        return String::new();
    }
    match tok.token_bytes(id) {
        Some(bytes) => {
            if bytes.is_ascii() && tok.decode(&[id]).is_empty() {
                String::new()
            } else {
                utf8.push(bytes)
            }
        }
        None => tok.decode(&[id]),
    }
}

struct SequenceLease {
    active: Arc<ActiveModel>,
    slot: u32,
}

impl Drop for SequenceLease {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.active.model.try_lock() {
            let _ = guard.reset_sequence(self.slot); // ignore: best-effort slot reset on drop.
            self.active.return_slot(self.slot);
        } else {
            let active = Arc::clone(&self.active);
            let slot = self.slot;
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn_blocking(move || {
                    {
                        let mut guard = active.model.lock().unwrap_or_else(|p| p.into_inner());
                        let _ = guard.reset_sequence(slot); // ignore: best-effort slot reset on drop.
                    }
                    active.return_slot(slot);
                });
            } else {
                self.active.return_slot(self.slot);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StopReason {
    Eos,
    Length,
    StopSequence,
    Cancelled,
    RepetitionDetected,
}

pub(crate) struct GenerationRequestCfg<'a> {
    pub(crate) prompt_tokens: &'a [u32],
    pub(crate) max_new_tokens: u32,
    pub(crate) temperature: f32,
    pub(crate) sampling: SamplingOverrides,
    pub(crate) stop_sequences: &'a [String],
    pub(crate) schema_json: Option<&'a str>,
    pub(crate) defer_schema_until_answer: bool,
    pub(crate) loop_guard_enabled: bool,
    pub(crate) thinking_budget: Option<usize>,
    pub(crate) starts_in_thinking: bool,
    pub(crate) cancel: Option<&'a AtomicBool>,
    pub(crate) ephemeral: bool,
}

pub(crate) struct GenerationOutcome {
    pub(crate) text: String,
    pub(crate) prompt_tokens: usize,
    pub(crate) prefix_cached_tokens: usize,
    pub(crate) completion_tokens: usize,
    pub(crate) stop_reason: StopReason,
    pub(crate) matched_stop_sequence: Option<String>,
    pub(crate) ttft_ms: f64,
    pub(crate) drafted_tokens: usize,
    pub(crate) accepted_tokens: usize,
    pub(crate) loop_events: Vec<LoopEvent>,
    pub(crate) loop_event_header: Option<&'static str>,
    pub(crate) generated_tokens: Vec<u32>,
    pub(crate) prefill_cancelled: bool,
    pub(crate) prefill_partial_saved_tokens: usize,
}

fn count_reasoning_tokens(
    active: &ActiveModel,
    reasoning: &str,
    completion_tokens: usize,
) -> usize {
    if reasoning.is_empty() || completion_tokens == 0 {
        return 0;
    }
    let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
    model
        .tokenizer()
        .encode(reasoning, false)
        .len()
        .clamp(1, completion_tokens)
}

pub(crate) fn record_outcome_metrics(metrics: &ServerMetrics, out: &GenerationOutcome) {
    metrics
        .prompt_tokens_total
        .fetch_add(out.prompt_tokens as u64, Ordering::Relaxed);
    metrics
        .completion_tokens_total
        .fetch_add(out.completion_tokens as u64, Ordering::Relaxed);
    metrics.observe_ttft_ms(out.ttft_ms);
    if out.drafted_tokens > 0 {
        metrics
            .speculative_drafted_total
            .fetch_add(out.drafted_tokens as u64, Ordering::Relaxed);
    }
    if out.accepted_tokens > 0 {
        metrics
            .speculative_accepted_total
            .fetch_add(out.accepted_tokens as u64, Ordering::Relaxed);
    }
    if out.prefill_cancelled {
        metrics
            .prefill_cancelled_total
            .fetch_add(1, Ordering::Relaxed);
    }
    if out.prefill_partial_saved_tokens > 0 {
        metrics
            .prefill_partial_saved_tokens_total
            .fetch_add(out.prefill_partial_saved_tokens as u64, Ordering::Relaxed);
    }
    for &ev in &out.loop_events {
        match ev {
            LoopEvent::ThinkingLoopBroken => {
                metrics
                    .loop_thinking_broken_total
                    .fetch_add(1, Ordering::Relaxed);
            }
            LoopEvent::ThinkingBudgetReached => {
                metrics
                    .loop_thinking_budget_total
                    .fetch_add(1, Ordering::Relaxed);
            }
            LoopEvent::RepetitionDetected => {
                metrics
                    .loop_repetition_stop_total
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

fn attach_loop_event_header(resp: &mut Response, header_val: Option<&'static str>) {
    if let Some(val) = header_val {
        resp.headers_mut()
            .insert(LOOP_EVENT_HEADER, HeaderValue::from_static(val));
    }
}

pub(crate) struct ToolFeed {
    emitter: ToolStreamEmitter,
    inject_on_brace: bool,
    in_thinking: bool,
    close_tag: String,
    think_tail: String,
    ws_buf: String,
    decided: bool,
}

impl ToolFeed {
    pub(crate) fn new(
        active: &ActiveModel,
        starts_in_thinking: bool,
        tools_enabled: bool,
        inject_on_brace: bool,
        tools: Option<&[Value]>,
    ) -> Self {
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
        emitter.set_tools_enabled(tools_enabled);
        if let Some(t) = tools {
            emitter.set_tool_schemas(t);
        }
        Self {
            emitter,
            inject_on_brace,
            in_thinking: starts_in_thinking && !active.thinking_tags.close_text.is_empty(),
            close_tag: active.thinking_tags.close_text.clone(),
            think_tail: String::new(),
            ws_buf: String::new(),
            decided: !inject_on_brace,
        }
    }

    pub(crate) fn push_str(&mut self, piece: &str) -> Vec<ToolStreamEvent> {
        if piece.is_empty() {
            return Vec::new();
        }
        if !self.inject_on_brace || self.decided {
            return self.emitter.push_str(piece);
        }
        if self.in_thinking {
            let mut combined = String::with_capacity(self.think_tail.len() + piece.len());
            combined.push_str(&self.think_tail);
            combined.push_str(piece);
            if let Some(pos) = combined.find(&self.close_tag) {
                let split_at = pos + self.close_tag.len();
                let tail_consumed = self.think_tail.len();
                self.think_tail.clear();
                self.in_thinking = false;
                let mut evs = if split_at > tail_consumed {
                    self.emitter
                        .push_str(&combined[tail_consumed..split_at])
                } else {
                    Vec::new()
                };
                if split_at < combined.len() {
                    evs.extend(self.push_post_think(&combined[split_at..]));
                }
                return evs;
            }
            let keep = self.close_tag.len().saturating_sub(1);
            if combined.len() > keep {
                let mut cut = combined.len() - keep;
                while !combined.is_char_boundary(cut) {
                    cut += 1;
                }
                self.think_tail = combined[cut..].to_string();
            } else {
                self.think_tail = combined;
            }
            return self.emitter.push_str(piece);
        }
        self.push_post_think(piece)
    }

    fn push_post_think(&mut self, piece: &str) -> Vec<ToolStreamEvent> {
        self.ws_buf.push_str(piece);
        let Some(non_ws) = self
            .ws_buf
            .bytes()
            .position(|b| !matches!(b, b' ' | b'\n' | b'\r' | b'\t'))
        else {
            return Vec::new();
        };
        self.decided = true;
        let first_b = self.ws_buf.as_bytes()[non_ws];
        let rest = std::mem::take(&mut self.ws_buf);
        if first_b == b'{' {
            let mut wrapped = String::with_capacity("<tool_call>".len() + rest.len());
            wrapped.push_str("<tool_call>");
            wrapped.push_str(&rest);
            self.emitter.push_str(&wrapped)
        } else {
            self.emitter.push_str(&rest)
        }
    }

    pub(crate) fn finish(
        mut self,
    ) -> (
        Vec<ToolStreamEvent>,
        Vec<crate::tool_stream::ParsedToolCall>,
        Vec<ToolCallError>,
    ) {
        let mut evs = if !self.ws_buf.is_empty() {
            self.emitter.push_str(&std::mem::take(&mut self.ws_buf))
        } else {
            Vec::new()
        };
        evs.extend(self.emitter.finish());
        let (calls, errors) = self.emitter.into_results();
        (evs, calls, errors)
    }
}

pub(crate) fn run_generation_sync(
    active: &Arc<ActiveModel>,
    req_cfg: &GenerationRequestCfg<'_>,
    mut on_piece: impl FnMut(&str) -> bool,
) -> Result<GenerationOutcome, String> {
    let mut automaton = if let Some(schema) = req_cfg.schema_json {
        Some(
            JsonSchemaAutomaton::new(schema, Arc::clone(&active.trie))
                .map_err(|e| format!("invalid json schema: {e}"))?,
        )
    } else {
        None
    };

    let guard_cfg = LoopGuardConfig {
        enabled: req_cfg.loop_guard_enabled,
        thinking_budget: req_cfg.thinking_budget,
        ..LoopGuardConfig::default()
    };
    let use_guard = req_cfg.loop_guard_enabled || req_cfg.defer_schema_until_answer;
    let mut guard = use_guard.then(|| {
        LoopGuard::new(
            guard_cfg,
            active.thinking_tags.clone(),
            req_cfg.starts_in_thinking,
        )
    });

    let slot = active.checkout_slot();
    let _lease = SequenceLease {
        active: Arc::clone(active),
        slot,
    };

    let effective_prompt: Vec<u32> = if req_cfg.prompt_tokens.is_empty() {
        vec![active.config.bos_token_id.unwrap_or(0)]
    } else {
        req_cfg.prompt_tokens.to_vec()
    };

    if req_cfg.max_new_tokens == 0 {
        let loop_events = guard.as_ref().map(|g| g.events().to_vec()).unwrap_or_default();
        let loop_event_header = guard.as_ref().and_then(LoopGuard::primary_event_header);
        return Ok(GenerationOutcome {
            text: String::new(),
            prompt_tokens: req_cfg.prompt_tokens.len(),
            prefix_cached_tokens: 0,
            completion_tokens: 0,
            stop_reason: StopReason::Length,
            matched_stop_sequence: None,
            ttft_ms: 0.0,
            drafted_tokens: 0,
            accepted_tokens: 0,
            loop_events,
            loop_event_header,
            generated_tokens: Vec::new(),
            prefill_cancelled: false,
            prefill_partial_saved_tokens: 0,
        });
    }

    let sampling_params = req_cfg.sampling.into_params(req_cfg.temperature);
    let mut utf8 = Utf8ChunkDecoder::default();
    let mut generated = String::new();
    let mut completion_tokens = 0usize;
    let mut stop_reason = StopReason::Length;
    let mut matched_stop_sequence: Option<String> = None;

    if let Some(ref draft_mutex) = active.draft_model {
        let bos_id = active.config.bos_token_id;
        let mut generated_tokens = Vec::new();
        let (spec_stats, local_stop, prefix_cached_tokens) = {
            let mut target_model = active.model.lock().unwrap_or_else(|p| p.into_inner());
            let mut draft_model = draft_mutex.lock().unwrap_or_else(|p| p.into_inner());
            let prefix_cached_tokens = target_model
                .cache_probe(&effective_prompt)
                .min(req_cfg.prompt_tokens.len());
            target_model.set_next_turn_ephemeral(req_cfg.ephemeral);
            let mut local_stop = StopReason::Length;
            let (_toks, stats) = generate_speculative_stream_deferred_with_policy(
                &mut target_model,
                &mut draft_model,
                slot,
                &effective_prompt,
                req_cfg.max_new_tokens as usize,
                4,
                active.draft_policy,
                &sampling_params,
                automaton.as_mut(),
                req_cfg.defer_schema_until_answer,
                guard.as_mut(),
                req_cfg.cancel,
                |tok| {
                    if req_cfg.cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                        local_stop = StopReason::Cancelled;
                        return false;
                    }
                    if active.trie.is_eos(tok) || active.config.eos_token_ids.contains(&tok) {
                        local_stop = StopReason::Eos;
                        return false;
                    }
                    completion_tokens += 1;
                    let piece = if bos_id == Some(tok) {
                        String::new()
                    } else if let Ok(bytes) = active.trie.token_bytes(tok) {
                        utf8.push(bytes)
                    } else {
                        String::new()
                    };
                    if let Some(reason) = push_piece_with_stops(
                        &mut generated,
                        &piece,
                        req_cfg.stop_sequences,
                        &mut matched_stop_sequence,
                        &mut on_piece,
                    ) {
                        local_stop = reason;
                        return false;
                    }
                    generated_tokens.push(tok);
                    true
                },
            )
            .map_err(|e| e.to_string())?;
            (stats, local_stop, prefix_cached_tokens)
        };
        stop_reason = if spec_stats.repetition_stopped {
            StopReason::RepetitionDetected
        } else if req_cfg.cancel.is_some_and(|c| c.load(Ordering::Acquire))
            && local_stop == StopReason::Length
        {
            StopReason::Cancelled
        } else {
            local_stop
        };
        let tail = utf8.finish();
        if !tail.is_empty() && stop_reason != StopReason::Cancelled {
            generated.push_str(&tail);
            let _ = on_piece(&tail); // ignore: downstream receiver may already have closed.
        }
        let loop_event_header = guard
            .as_ref()
            .and_then(LoopGuard::primary_event_header)
            .or_else(|| {
                if spec_stats.repetition_stopped {
                    Some(LoopEvent::RepetitionDetected.as_str())
                } else {
                    None
                }
            });
        return Ok(GenerationOutcome {
            text: generated,
            prompt_tokens: req_cfg.prompt_tokens.len(),
            prefix_cached_tokens,
            completion_tokens,
            stop_reason,
            matched_stop_sequence,
            ttft_ms: spec_stats.ttft_ms,
            drafted_tokens: spec_stats.drafted_tokens,
            accepted_tokens: spec_stats.accepted_tokens,
            loop_events: spec_stats.events,
            loop_event_header,
            generated_tokens,
            prefill_cancelled: false,
            prefill_partial_saved_tokens: 0,
        });
    }

    if active.supports_batch_decode && automaton.is_none() {
        let bos_id = active.config.bos_token_id;
        let vocab_size = active.trie.vocab_size();
        let is_greedy_mode = sampling_params.temperature <= 0.0 && !sampling_params.has_token_penalties();
        let k_req = if sampling_params.top_k > 0 && sampling_params.top_k <= 64 {
            64
        } else {
            128
        };
        let needs_unbounded_logits = sampling_params.top_k > 128
            || (sampling_params.repetition_penalty > 0.0 && sampling_params.repetition_penalty < 1.0)
            || sampling_params.frequency_penalty < 0.0
            || sampling_params.presence_penalty < 0.0;
        let track_history = sampling_params.has_token_penalties()
            || sampling_params.has_dry()
            || guard.is_some();
        let mut history = if track_history {
            let mut v = Vec::with_capacity(effective_prompt.len() + req_cfg.max_new_tokens as usize);
            v.extend_from_slice(&effective_prompt);
            v
        } else {
            Vec::new()
        };
        let mut rng = SplitMix64(
            req_cfg
                .sampling
                .seed
                .unwrap_or_else(|| (slot as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );
        let t_req = Instant::now();
        let mut ttft_ms = 0.0f64;
        let mut prefix_cached_tokens = 0usize;
        let mut cur_tok = 0u32;
        let mut generated_tokens = Vec::new();

        for step in 0..req_cfg.max_new_tokens {
            if req_cfg.cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                stop_reason = StopReason::Cancelled;
                break;
            }
            let guard_action = guard.as_ref().map(LoopGuard::next_action);
            if guard_action == Some(GuardAction::StopRepetition) {
                stop_reason = StopReason::RepetitionDetected;
                break;
            }
            let mut active_bias = None;
            let mut forced_guard = None;
            if let Some(act) = guard_action {
                match act {
                    GuardAction::ForceToken(ft) => forced_guard = Some(ft),
                    GuardAction::BiasToken { token, bias } => active_bias = Some((token, bias)),
                    GuardAction::Continue | GuardAction::StopRepetition => {}
                }
            }

            let chosen = if step == 0 {
                const PREFILL_INTERLEAVE_SLICE: usize = 512;
                let needs_logits = needs_unbounded_logits
                    || (is_greedy_mode && sampling_params.needs_full_logits(&history, active_bias))
                    || active_bias.is_some();
                let tok = if effective_prompt.len() > PREFILL_INTERLEAVE_SLICE {
                    let (matched, probed) = active.run_prefill_turn(|model| {
                        let probed = model.cache_probe(&effective_prompt);
                        let matched = model
                            .prefill_prepare_range_with_policy(
                                slot,
                                &effective_prompt,
                                req_cfg.ephemeral,
                            )
                            .map_err(|e| e.to_string())?;
                        Ok((matched, probed))
                    })?;
                    prefix_cached_tokens = matched
                        .unwrap_or(0)
                        .max(probed)
                        .min(req_cfg.prompt_tokens.len());
                    let matched_initial = matched.unwrap_or(0);
                    let mut cursor = matched_initial;
                    let total_len = effective_prompt.len();
                    let mut final_tok = 0u32;
                    while cursor < total_len {
                        if req_cfg.cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                            let saved_partial = if cursor > matched_initial && !req_cfg.ephemeral {
                                active
                                    .run_prefill_turn(|model| {
                                        Ok(model.commit_partial_prefill(
                                            slot,
                                            &effective_prompt[..cursor],
                                            req_cfg.ephemeral,
                                        ))
                                    })
                                    .unwrap_or(0)
                            } else {
                                0
                            };
                            return Ok(GenerationOutcome {
                                text: String::new(),
                                prompt_tokens: req_cfg.prompt_tokens.len(),
                                prefix_cached_tokens: prefix_cached_tokens
                                    .max(saved_partial)
                                    .min(req_cfg.prompt_tokens.len()),
                                completion_tokens: 0,
                                stop_reason: StopReason::Cancelled,
                                matched_stop_sequence: None,
                                ttft_ms: t_req.elapsed().as_secs_f64() * 1000.0,
                                drafted_tokens: 0,
                                accepted_tokens: 0,
                                loop_events: Vec::new(),
                                loop_event_header: None,
                                generated_tokens: Vec::new(),
                                prefill_cancelled: true,
                                prefill_partial_saved_tokens: saved_partial,
                            });
                        }
                        let slice_end = (cursor + PREFILL_INTERLEAVE_SLICE).min(total_len);
                        let is_last = slice_end == total_len;
                        let slice_res = active.run_prefill_turn(|model| {
                            let last_row = model
                                .prefill_slice_hidden(slot, &effective_prompt, cursor, slice_end)
                                .map_err(|e| e.to_string())?;
                            if !is_last {
                                return Ok(None);
                            }
                            model.set_next_turn_ephemeral(req_cfg.ephemeral);
                            let picked = if let Some(ft) = forced_guard {
                                let _ignored = model
                                    .finish_prefill_greedy(slot, &effective_prompt, last_row)
                                    .map_err(|e| e.to_string())?;
                                ft
                            } else if needs_logits {
                                let (nt, logits) = model
                                    .finish_prefill_logits(slot, &effective_prompt, last_row)
                                    .map_err(|e| e.to_string())?;
                                sample_logits_with_bias(
                                    &logits,
                                    None,
                                    None,
                                    &history,
                                    &sampling_params,
                                    active_bias,
                                    &mut rng,
                                )
                                .unwrap_or(nt)
                            } else if is_greedy_mode {
                                model
                                    .finish_prefill_greedy(slot, &effective_prompt, last_row)
                                    .map_err(|e| e.to_string())?
                            } else {
                                let (scores, ids) = model
                                    .finish_prefill_topk(slot, &effective_prompt, last_row, k_req)
                                    .map_err(|e| e.to_string())?;
                                match sample_topk_candidates_with_adjustments(
                                    &scores,
                                    &ids,
                                    vocab_size,
                                    &history,
                                    &sampling_params,
                                    active_bias,
                                    &mut rng,
                                ) {
                                    TopKAdjustedOutcome::Picked(t) => t,
                                    TopKAdjustedOutcome::NeedFullLogits => sample_topk_candidates(
                                        &scores,
                                        &ids,
                                        &sampling_params,
                                        &mut rng,
                                    ),
                                }
                            };
                            Ok(Some(picked))
                        })?;
                        if let Some(t) = slice_res {
                            final_tok = t;
                        }
                        cursor = slice_end;
                    }
                    final_tok
                } else {
                    if req_cfg.cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                        return Ok(GenerationOutcome {
                            text: String::new(),
                            prompt_tokens: req_cfg.prompt_tokens.len(),
                            prefix_cached_tokens: 0,
                            completion_tokens: 0,
                            stop_reason: StopReason::Cancelled,
                            matched_stop_sequence: None,
                            ttft_ms: t_req.elapsed().as_secs_f64() * 1000.0,
                            drafted_tokens: 0,
                            accepted_tokens: 0,
                            loop_events: Vec::new(),
                            loop_event_header: None,
                            generated_tokens: Vec::new(),
                            prefill_cancelled: true,
                            prefill_partial_saved_tokens: 0,
                        });
                    }
                    let (tok, probed) = active.run_prefill_turn(|model| {
                        let probed = model.cache_probe(&effective_prompt);
                        model.set_next_turn_ephemeral(req_cfg.ephemeral);
                        let tok = if let Some(ft) = forced_guard {
                            let _ignored = model
                                .prefill_greedy(slot, &effective_prompt)
                                .map_err(|e| e.to_string())?;
                            ft
                        } else if needs_logits {
                            let pre = model
                                .prefill(slot, &effective_prompt)
                                .map_err(|e| e.to_string())?;
                            sample_logits_with_bias(
                                &pre.logits,
                                None,
                                None,
                                &history,
                                &sampling_params,
                                active_bias,
                                &mut rng,
                            )
                            .unwrap_or(pre.next_token)
                        } else if is_greedy_mode {
                            let (next_tok, _) = model
                                .prefill_greedy(slot, &effective_prompt)
                                .map_err(|e| e.to_string())?;
                            next_tok
                        } else {
                            let (scores, ids) = model
                                .prefill_topk(slot, &effective_prompt, k_req)
                                .map_err(|e| e.to_string())?;
                            match sample_topk_candidates_with_adjustments(
                                &scores,
                                &ids,
                                vocab_size,
                                &history,
                                &sampling_params,
                                active_bias,
                                &mut rng,
                            ) {
                                TopKAdjustedOutcome::Picked(t) => t,
                                TopKAdjustedOutcome::NeedFullLogits => sample_topk_candidates(
                                    &scores,
                                    &ids,
                                    &sampling_params,
                                    &mut rng,
                                ),
                            }
                        };
                        Ok((tok, probed))
                    })?;
                    prefix_cached_tokens = probed.min(req_cfg.prompt_tokens.len());
                    tok
                };
                ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                tok
            } else {
                let needs_logits = needs_unbounded_logits
                    || (is_greedy_mode && sampling_params.needs_full_logits(&history, active_bias))
                    || active_bias.is_some();
                if let Some(ft) = forced_guard {
                    let _ignored_tok = active.submit_batch_decode_greedy(slot, cur_tok)?;
                    ft
                } else if needs_logits {
                    active.run_prefill_turn(|model| {
                        let step_res = model.decode_step(slot, cur_tok).map_err(|e| e.to_string())?;
                        Ok(sample_logits_with_bias(
                            &step_res.logits,
                            None,
                            None,
                            &history,
                            &sampling_params,
                            active_bias,
                            &mut rng,
                        )
                        .unwrap_or(step_res.next_token))
                    })?
                } else if is_greedy_mode {
                    active.submit_batch_decode_greedy(slot, cur_tok)?
                } else {
                    let (scores, ids) = active.submit_batch_decode_topk(slot, cur_tok, k_req)?;
                    match sample_topk_candidates_with_adjustments(
                        &scores,
                        &ids,
                        vocab_size,
                        &history,
                        &sampling_params,
                        active_bias,
                        &mut rng,
                    ) {
                        TopKAdjustedOutcome::Picked(t) => t,
                        TopKAdjustedOutcome::NeedFullLogits => {
                            sample_topk_candidates(&scores, &ids, &sampling_params, &mut rng)
                        }
                    }
                }
            };

            if active.trie.is_eos(chosen) || active.config.eos_token_ids.contains(&chosen) {
                stop_reason = StopReason::Eos;
                break;
            }
            if track_history {
                history.push(chosen);
            }
            completion_tokens += 1;
            let piece = if bos_id == Some(chosen) {
                String::new()
            } else if let Ok(bytes) = active.trie.token_bytes(chosen) {
                utf8.push(bytes)
            } else {
                String::new()
            };
            if let Some(g) = guard.as_mut()
                && g.observe_token(chosen, &piece, false) == GuardAction::StopRepetition
            {
                stop_reason = StopReason::RepetitionDetected;
                break;
            }
            if let Some(reason) = push_piece_with_stops(
                &mut generated,
                &piece,
                req_cfg.stop_sequences,
                &mut matched_stop_sequence,
                &mut on_piece,
            ) {
                stop_reason = reason;
                break;
            }
            generated_tokens.push(chosen);
            cur_tok = chosen;
        }

        let tail = utf8.finish();
        if !tail.is_empty() && stop_reason != StopReason::Cancelled {
            generated.push_str(&tail);
            let _ = on_piece(&tail); // ignore: downstream receiver may already have closed.
        }
        let loop_events = guard.as_ref().map(|g| g.events().to_vec()).unwrap_or_default();
        let loop_event_header = guard
            .as_ref()
            .and_then(LoopGuard::primary_event_header)
            .or_else(|| {
                (stop_reason == StopReason::RepetitionDetected)
                    .then(|| LoopEvent::RepetitionDetected.as_str())
            });
        return Ok(GenerationOutcome {
            text: generated,
            prompt_tokens: req_cfg.prompt_tokens.len(),
            prefix_cached_tokens,
            completion_tokens,
            stop_reason,
            matched_stop_sequence,
            ttft_ms,
            drafted_tokens: 0,
            accepted_tokens: 0,
            loop_events,
            loop_event_header,
            generated_tokens,
            prefill_cancelled: false,
            prefill_partial_saved_tokens: 0,
        });
    }

    let (prefill_res, t_prefill_ms, prefix_cached_tokens) = {
        let mut model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        let prefix_cached_tokens = model
            .cache_probe(&effective_prompt)
            .min(req_cfg.prompt_tokens.len());
        if model.supports_gpu_stream() {
            let bos_id = active.config.bos_token_id;
            let mut generated_tokens = Vec::new();
            model.set_next_turn_ephemeral(req_cfg.ephemeral);
            let res = model
                .try_generate_stream_with_guard(
                    slot,
                    &effective_prompt,
                    req_cfg.max_new_tokens as usize,
                    true,
                    &sampling_params,
                    automaton.as_mut(),
                    req_cfg.defer_schema_until_answer,
                    guard.as_mut(),
                    req_cfg.cancel,
                    |tok| {
                        if req_cfg.cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                            stop_reason = StopReason::Cancelled;
                            return false;
                        }
                        if active.trie.is_eos(tok) || active.config.eos_token_ids.contains(&tok) {
                            stop_reason = StopReason::Eos;
                            return false;
                        }
                        completion_tokens += 1;
                        let piece = if bos_id == Some(tok) {
                            String::new()
                        } else if let Ok(bytes) = active.trie.token_bytes(tok) {
                            utf8.push(bytes)
                        } else {
                            String::new()
                        };
                        if let Some(reason) = push_piece_with_stops(
                            &mut generated,
                            &piece,
                            req_cfg.stop_sequences,
                            &mut matched_stop_sequence,
                            &mut on_piece,
                        ) {
                            stop_reason = reason;
                            return false;
                        }
                        generated_tokens.push(tok);
                        true
                    },
                )
                .map_err(|e| e.to_string())?;

            if let Some((_toks, stats, report)) = res {
                if report.repetition_stopped {
                    stop_reason = StopReason::RepetitionDetected;
                } else if req_cfg.cancel.is_some_and(|c| c.load(Ordering::Acquire))
                    && stop_reason == StopReason::Length
                {
                    stop_reason = StopReason::Cancelled;
                }
                let tail = utf8.finish();
                if !tail.is_empty() && stop_reason != StopReason::Cancelled {
                    generated.push_str(&tail);
                    let _ = on_piece(&tail); // ignore: downstream receiver may already have closed.
                }
                let loop_event_header = guard
                    .as_ref()
                    .and_then(LoopGuard::primary_event_header)
                    .or_else(|| {
                        report
                            .repetition_stopped
                            .then(|| LoopEvent::RepetitionDetected.as_str())
                    });
                let (drafted_tokens, accepted_tokens) = stats
                    .profile
                    .as_ref()
                    .map_or((0, 0), |p| (p.drafted_tokens, p.accepted_tokens));
                return Ok(GenerationOutcome {
                    text: generated,
                    prompt_tokens: req_cfg.prompt_tokens.len(),
                    prefix_cached_tokens,
                    completion_tokens,
                    stop_reason,
                    matched_stop_sequence,
                    ttft_ms: stats.ttft_ms,
                    drafted_tokens,
                    accepted_tokens,
                    loop_events: report.events,
                    loop_event_header,
                    generated_tokens,
                    prefill_cancelled: false,
                    prefill_partial_saved_tokens: 0,
                });
            }
        }
        let t0 = Instant::now();
        let initial_probe = model.cache_probe(&effective_prompt);
        let pre = match model
            .prefill_cancellable(slot, &effective_prompt, req_cfg.cancel, req_cfg.ephemeral)
            .map_err(|e| e.to_string())?
        {
            Some(pre) => pre,
            None => {
                let after_probe = model.cache_probe(&effective_prompt);
                let saved_partial = after_probe.saturating_sub(initial_probe);
                return Ok(GenerationOutcome {
                    text: String::new(),
                    prompt_tokens: req_cfg.prompt_tokens.len(),
                    prefix_cached_tokens: after_probe.min(req_cfg.prompt_tokens.len()),
                    completion_tokens: 0,
                    stop_reason: StopReason::Cancelled,
                    matched_stop_sequence: None,
                    ttft_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    drafted_tokens: 0,
                    accepted_tokens: 0,
                    loop_events: Vec::new(),
                    loop_event_header: None,
                    generated_tokens: Vec::new(),
                    prefill_cancelled: true,
                    prefill_partial_saved_tokens: saved_partial,
                });
            }
        };
        (pre, t0.elapsed().as_secs_f64() * 1000.0, prefix_cached_tokens)
    };

    let vocab = active.trie.vocab_size();
    let mut bitmask = TokenBitmask::new(vocab);
    let mut rng = SplitMix64(
        req_cfg
            .sampling
            .seed
            .unwrap_or_else(|| (slot as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
    );
    let track_history = sampling_params.has_token_penalties()
        || sampling_params.has_dry()
        || guard.is_some();
    let mut history = if track_history {
        let mut v = Vec::with_capacity(effective_prompt.len() + req_cfg.max_new_tokens as usize);
        v.extend_from_slice(&effective_prompt);
        v
    } else {
        Vec::new()
    };

    let mut cur_tok = 0u32;
    let mut generated_tokens = Vec::new();
    for step in 0..req_cfg.max_new_tokens {
        if req_cfg.cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            stop_reason = StopReason::Cancelled;
            break;
        }
        let guard_action = guard.as_ref().map(LoopGuard::next_action);
        if guard_action == Some(GuardAction::StopRepetition) {
            stop_reason = StopReason::RepetitionDetected;
            break;
        }
        let schema_active = automaton.is_some()
            && (!req_cfg.defer_schema_until_answer
                || !guard.as_ref().is_some_and(LoopGuard::in_thinking));

        let step_logits_owned;
        let step_next_tok;
        let logits_ref: &[f32] = if step == 0 {
            step_next_tok = prefill_res.next_token;
            &prefill_res.logits
        } else {
            let step_res = {
                let mut model = active.model.lock().unwrap_or_else(|p| p.into_inner());
                model.decode_step(slot, cur_tok).map_err(|e| e.to_string())?
            };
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
            if schema_active && let Some(auto) = automaton.as_mut() {
                if auto.try_accept_token(ft).map_err(|e| e.to_string())? {
                    Some(ft)
                } else {
                    None
                }
            } else {
                Some(ft)
            }
        } else if schema_active && let Some(auto) = automaton.as_mut() {
            match auto.compute_mask_into(&mut bitmask).map_err(|e| e.to_string())? {
                MaskResult::Terminated => None,
                MaskResult::AllAllowed => sample_logits_with_bias(
                    logits_ref,
                    None,
                    None,
                    &history,
                    &sampling_params,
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
                    &sampling_params,
                    active_bias,
                    &mut rng,
                ),
            }
        } else if req_cfg.temperature <= 0.0
            && !sampling_params.needs_full_logits(&history, active_bias)
        {
            Some(step_next_tok)
        } else {
            sample_logits_with_bias(
                logits_ref,
                None,
                None,
                &history,
                &sampling_params,
                active_bias,
                &mut rng,
            )
        };

        let Some(chosen) = chosen_opt else {
            stop_reason = StopReason::Eos;
            break;
        };
        cur_tok = chosen;

        if schema_active
            && forced_guard.is_none()
            && let Some(auto) = automaton.as_mut()
        {
            let accepted = auto.try_accept_token(cur_tok).map_err(|e| e.to_string())?;
            if !accepted {
                stop_reason = StopReason::Eos;
                break;
            }
        }

        let is_eos = active.trie.is_eos(cur_tok)
            || active.config.eos_token_ids.contains(&cur_tok);
        if is_eos {
            stop_reason = StopReason::Eos;
            break;
        }

        completion_tokens += 1;
        if track_history {
            history.push(cur_tok);
        }
        let piece = {
            let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
            decode_token_piece(model.tokenizer(), cur_tok, &mut utf8)
        };
        if let Some(reason) = push_piece_with_stops(
            &mut generated,
            &piece,
            req_cfg.stop_sequences,
            &mut matched_stop_sequence,
            &mut on_piece,
        ) {
            stop_reason = reason;
            break;
        }
        generated_tokens.push(cur_tok);

        if let Some(g) = guard.as_mut()
            && g.observe_token(cur_tok, &piece, is_forced_schema) == GuardAction::StopRepetition
        {
            stop_reason = StopReason::RepetitionDetected;
            break;
        }

        if schema_active
            && let Some(auto) = automaton.as_ref()
            && auto.is_accepting()
            && matches!(
                auto.accepted_bytes()
                    .iter()
                    .rev()
                    .find(|b| !b.is_ascii_whitespace()),
                Some(b'}' | b']')
            )
        {
            stop_reason = StopReason::Eos;
            break;
        }
    }

    let tail = utf8.finish();
    if !tail.is_empty() && stop_reason != StopReason::Cancelled {
        generated.push_str(&tail);
        let _ = on_piece(&tail); // ignore: downstream receiver may already have closed.
    }

    let loop_events = guard.as_ref().map(|g| g.events().to_vec()).unwrap_or_default();
    let loop_event_header = guard.as_ref().and_then(LoopGuard::primary_event_header);

    Ok(GenerationOutcome {
        text: generated,
        prompt_tokens: req_cfg.prompt_tokens.len(),
        prefix_cached_tokens,
        completion_tokens,
        stop_reason,
        matched_stop_sequence,
        ttft_ms: t_prefill_ms,
        drafted_tokens: 0,
        accepted_tokens: 0,
        loop_events,
        loop_event_header,
        generated_tokens,
        prefill_cancelled: false,
        prefill_partial_saved_tokens: 0,
    })
}

fn format_openai_tool_calls(calls: &[crate::tool_stream::ParsedToolCall]) -> Vec<Value> {
    calls
        .iter()
        .map(|c| {
            json!({
                "id": c.id,
                "type": "function",
                "function": {
                    "name": c.name,
                    "arguments": c.arguments,
                }
            })
        })
        .collect()
}

#[derive(Serialize)]
struct OpenAiChatChunk<'a, D: Serialize> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [OpenAiChatChoice<D>; 1],
}

#[derive(Serialize)]
struct OpenAiChatChoice<D: Serialize> {
    index: usize,
    delta: D,
    finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
struct OpenAiTextDelta<'a> {
    content: &'a str,
}

#[derive(Serialize)]
struct OpenAiReasoningDelta<'a> {
    reasoning_content: &'a str,
}

#[derive(Serialize)]
struct OpenAiToolCallStartDelta<'a> {
    tool_calls: [OpenAiToolCallStartItem<'a>; 1],
}

#[derive(Serialize)]
struct OpenAiToolCallStartItem<'a> {
    index: usize,
    id: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    function: OpenAiToolCallStartFn<'a>,
}

#[derive(Serialize)]
struct OpenAiToolCallStartFn<'a> {
    name: &'a str,
    arguments: &'static str,
}

#[derive(Serialize)]
struct OpenAiToolCallArgsDelta<'a> {
    tool_calls: [OpenAiToolCallArgsItem<'a>; 1],
}

#[derive(Serialize)]
struct OpenAiToolCallArgsItem<'a> {
    index: usize,
    function: OpenAiToolCallArgsFn<'a>,
}

#[derive(Serialize)]
struct OpenAiToolCallArgsFn<'a> {
    arguments: &'a str,
}

#[derive(Serialize)]
struct OpenAiCompletionChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [OpenAiCompletionChoice<'a>; 1],
}

#[derive(Serialize)]
struct OpenAiCompletionChoice<'a> {
    text: &'a str,
    index: usize,
    finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
struct AnthropicContentBlockDelta<D: Serialize> {
    #[serde(rename = "type")]
    kind: &'static str,
    index: usize,
    delta: D,
}

#[derive(Serialize)]
struct AnthropicThinkingDelta<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    thinking: &'a str,
}

#[derive(Serialize)]
struct AnthropicTextDelta<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    text: &'a str,
}

#[derive(Serialize)]
struct AnthropicInputJsonDelta<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    partial_json: &'a str,
}

#[derive(Serialize)]
struct ResponsesReasoningDelta<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    response_id: &'a str,
    delta: &'a str,
}

#[derive(Serialize)]
struct ResponsesOutputTextDelta<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    item_id: &'a str,
    output_index: usize,
    content_index: usize,
    delta: &'a str,
}

#[derive(Serialize)]
struct ResponsesFnArgsDelta<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    item_id: &'a str,
    output_index: usize,
    delta: &'a str,
}

fn send_sse_json<T: Serialize>(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    payload: &T,
) -> bool {
    match Event::default().json_data(payload) {
        Ok(ev) => tx.blocking_send(Ok(ev)).is_ok(),
        Err(_) => false,
    }
}

fn push_openai_tool_events(
    events: Vec<ToolStreamEvent>,
    chat_id: &str,
    created: u64,
    model_name: &str,
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    metrics: &ServerMetrics,
    saw_tool_error: &mut bool,
) -> bool {
    for ev in events {
        let sent = match ev {
            ToolStreamEvent::TextDelta(ref t) => send_sse_json(
                tx,
                &OpenAiChatChunk {
                    id: chat_id,
                    object: "chat.completion.chunk",
                    created,
                    model: model_name,
                    choices: [OpenAiChatChoice {
                        index: 0,
                        delta: OpenAiTextDelta { content: t },
                        finish_reason: None,
                    }],
                },
            ),
            ToolStreamEvent::ReasoningDelta(ref r) => send_sse_json(
                tx,
                &OpenAiChatChunk {
                    id: chat_id,
                    object: "chat.completion.chunk",
                    created,
                    model: model_name,
                    choices: [OpenAiChatChoice {
                        index: 0,
                        delta: OpenAiReasoningDelta {
                            reasoning_content: r,
                        },
                        finish_reason: None,
                    }],
                },
            ),
            ToolStreamEvent::ToolCallStart {
                index,
                ref id,
                ref name,
            } => send_sse_json(
                tx,
                &OpenAiChatChunk {
                    id: chat_id,
                    object: "chat.completion.chunk",
                    created,
                    model: model_name,
                    choices: [OpenAiChatChoice {
                        index: 0,
                        delta: OpenAiToolCallStartDelta {
                            tool_calls: [OpenAiToolCallStartItem {
                                index,
                                id,
                                kind: "function",
                                function: OpenAiToolCallStartFn {
                                    name,
                                    arguments: "",
                                },
                            }],
                        },
                        finish_reason: None,
                    }],
                },
            ),
            ToolStreamEvent::ToolArgumentsDelta { index, ref delta } => send_sse_json(
                tx,
                &OpenAiChatChunk {
                    id: chat_id,
                    object: "chat.completion.chunk",
                    created,
                    model: model_name,
                    choices: [OpenAiChatChoice {
                        index: 0,
                        delta: OpenAiToolCallArgsDelta {
                            tool_calls: [OpenAiToolCallArgsItem {
                                index,
                                function: OpenAiToolCallArgsFn { arguments: delta },
                            }],
                        },
                        finish_reason: None,
                    }],
                },
            ),
            ToolStreamEvent::ToolCallEnd { .. } => continue,
            ToolStreamEvent::ToolCallError(ref err) => {
                *saw_tool_error = true;
                metrics
                    .tool_call_errors_total
                    .fetch_add(1, Ordering::Relaxed);
                let payload = json!({
                    "error": {
                        "type": "invalid_tool_call",
                        "message": format!("tool call validation failed: {}", err.reason),
                        "tool": err.name,
                        "raw_arguments": err.raw_arguments,
                    }
                })
                .to_string();
                tx.blocking_send(Ok(Event::default().event("error").data(payload)))
                    .is_ok()
            }
        };
        if !sent {
            return false;
        }
    }
    true
}

async fn openai_chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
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
    ensure_disk_checkpoints_attached(&state, &active);

    let tool_choice = match parse_tool_choice(req.tool_choice.as_ref(), false) {
        Ok(tc) => tc,
        Err(msg) => {
            req_metrics.mark_error();
            return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
    };

    let rf_schema = match extract_schema_json(req.response_format.as_ref()) {
        Ok(s) => s,
        Err(msg) => {
            req_metrics.mark_error();
            return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
    };

    let (effective_tools, tools_enabled, schema_json, defer_schema, tool_choice_forced) =
        match &tool_choice {
            ToolChoiceMode::None => (None, false, rf_schema, false, false),
            ToolChoiceMode::Auto => (
                req.tools.as_deref().filter(|t| !t.is_empty()),
                true,
                rf_schema,
                false,
                false,
            ),
            ToolChoiceMode::Required | ToolChoiceMode::Named(_) => {
                if rf_schema.is_some() {
                    req_metrics.mark_error();
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "cannot combine response_format schema with forced tool_choice".to_string(),
                    );
                }
                let Some(tools_slice) = req.tools.as_deref().filter(|t| !t.is_empty()) else {
                    req_metrics.mark_error();
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "tool_choice requires non-empty tools list".to_string(),
                    );
                };
                let forced_name = match &tool_choice {
                    ToolChoiceMode::Named(n) => Some(n.as_str()),
                    _ => None,
                };
                let Some(tc_schema) = build_tool_choice_schema(tools_slice, forced_name) else {
                    req_metrics.mark_error();
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "unable to build schema for requested tool_choice".to_string(),
                    );
                };
                (Some(tools_slice), true, Some(tc_schema), true, true)
            }
        };

    let enable_thinking = req.enable_thinking.or_else(|| {
        req.chat_template_kwargs
            .as_ref()
            .and_then(|v| v.get("enable_thinking"))
            .and_then(Value::as_bool)
    });
    let reasoning_effort = map_openai_reasoning_effort(req.reasoning_effort.as_deref()).or_else(|| {
        map_openai_reasoning_effort(
            req.chat_template_kwargs
                .as_ref()
                .and_then(|v| v.get("reasoning_effort"))
                .and_then(Value::as_str),
        )
    });
    let chat_msgs = build_openai_chat_messages(&req.messages);
    let (prompt_tokens, turn_cache_hit, starts_in_thinking) = resolve_turn_cached_prompt(
        &state,
        &active,
        &chat_msgs,
        effective_tools,
        enable_thinking,
        reasoning_effort,
    );
    let max_ctx = active.config.max_seq_len as usize;
    if prompt_tokens.len() > max_ctx {
        req_metrics.mark_error();
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "prompt is too long: {} tokens > {max_ctx} maximum",
                prompt_tokens.len()
            ),
        );
    }

    let requested_max = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(DEFAULT_MAX_TOKENS);
    let max_new = requested_max.min((max_ctx - prompt_tokens.len()) as u32);
    let temperature = req.temperature.unwrap_or(0.0);
    let sampling = SamplingOverrides {
        top_p: req.top_p,
        top_k: req.top_k,
        seed: req.seed,
        repetition_penalty: req.repetition_penalty,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        min_p: req.min_p,
        dry_multiplier: req.dry_multiplier,
        dry_base: req.dry_base,
        dry_allowed_length: req.dry_allowed_length,
        dry_count_multiplier: req.dry_count_multiplier,
        dry_count_base: req.dry_count_base,
        dry_count_allowed: req.dry_count_allowed,
        dry_count_min_match: req.dry_count_min_match,
        dry_penalty_last_n: req.dry_penalty_last_n,
        xtc_probability: req.xtc_probability,
        xtc_threshold: req.xtc_threshold,
        adaptive_target: req.adaptive_target,
        adaptive_decay: req.adaptive_decay,
    };
    let loop_guard_enabled = req.loop_guard.unwrap_or(state.config.default_loop_guard);
    let thinking_budget = req
        .thinking_budget
        .or_else(|| (enable_thinking == Some(false)).then_some(0))
        .or(state.config.default_thinking_budget);

    let mut stop_seqs = req.stop.map(StringOrVec::into_vec).unwrap_or_default();
    for stop in stop_strings(active.template_family) {
        if !stop_seqs.iter().any(|s| s == stop) {
            stop_seqs.push((*stop).to_string());
        }
    }
    let model_name = req.model.unwrap_or_else(|| active.id.clone());
    let chat_id = state.next_id("chatcmpl");
    let created = unix_timestamp();

    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let tools_owned: Option<Vec<Value>> = effective_tools.map(|t| t.to_vec());
    let has_cc = req.cache_control.is_some()
        || req
            .messages
            .iter()
            .any(|m| value_has_cache_control(&m.content));
    let warm_session_present = {
        let tracker = state
            .cache_tracker
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        tracker.has_warm_prefix(&active.id, 4096)
    };
    let has_cache_hint = has_cc
        || req
            .prompt_cache_key
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
    let is_ephemeral = classify_ephemeral(
        &headers,
        prompt_tokens.len(),
        effective_tools.is_some(),
        has_cache_hint,
        warm_session_present,
    );
    if is_ephemeral {
        state
            .metrics
            .ephemeral_requests_total
            .fetch_add(1, Ordering::Relaxed);
    }
    let (cache_prio, cache_sess) =
        resolve_cache_priority(req.prompt_cache_key.as_deref(), has_cc, is_ephemeral);
    let cache_diag = record_and_diagnose_cache(&state, &active, &prompt_tokens, cache_prio, cache_sess);

    if req.stream.unwrap_or(false) {
        let pre_loop_header = (loop_guard_enabled && starts_in_thinking && thinking_budget == Some(0))
            .then_some(LoopEvent::ThinkingBudgetReached.as_str());
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let active_c = Arc::clone(&active);
        let model_c = model_name.clone();
        let model_id_c = active.id.clone();
        let chat_c = chat_id.clone();
        let metrics_c = Arc::clone(&state.metrics);
        let turn_cache_c = Arc::clone(&state.turn_cache);

        tokio::task::spawn_blocking(move || {
            let mut req_guard = req_metrics;
            let role_chunk = json!({
                "id": chat_c,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_c,
                "choices": [{
                    "index": 0,
                    "delta": { "role": "assistant" },
                    "finish_reason": null,
                }]
            });
            if !send_sse_json(&tx, &role_chunk) {
                return;
            }

            let mut feed = ToolFeed::new(
                &active_c,
                starts_in_thinking,
                tools_enabled,
                tool_choice_forced,
                tools_owned.as_deref(),
            );
            let mut visible_text = String::new();
            let mut reasoning = String::new();
            let mut saw_tool_error = false;
            let cfg = GenerationRequestCfg {
                prompt_tokens: &prompt_tokens,
                max_new_tokens: max_new,
                temperature,
                sampling,
                stop_sequences: &stop_seqs,
                schema_json: schema_json.as_deref(),
                defer_schema_until_answer: defer_schema,
                loop_guard_enabled,
                thinking_budget,
                starts_in_thinking,
                cancel: Some(cancel_worker.as_ref()),
                ephemeral: is_ephemeral,
            };
            let gen_res = run_generation_sync(&active_c, &cfg, |piece| {
                let evs = feed.push_str(piece);
                for ev in &evs {
                    match ev {
                        ToolStreamEvent::TextDelta(t) => visible_text.push_str(t),
                        ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(r),
                        _ => {}
                    }
                }
                push_openai_tool_events(
                    evs,
                    &chat_c,
                    created,
                    &model_c,
                    &tx,
                    &metrics_c,
                    &mut saw_tool_error,
                )
            });

            let (tail_evs, completed, tool_errors) = feed.finish();
            for ev in &tail_evs {
                match ev {
                    ToolStreamEvent::TextDelta(t) => visible_text.push_str(t),
                    ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(r),
                    _ => {}
                }
            }
            let _ = push_openai_tool_events(
                tail_evs,
                &chat_c,
                created,
                &model_c,
                &tx,
                &metrics_c,
                &mut saw_tool_error,
            ); // ignore: receiver may close early.

            let has_tool_err = saw_tool_error || !tool_errors.is_empty();
            let (finish_reason, usage_tuple) = match gen_res {
                Ok(out) => {
                    record_outcome_metrics(&metrics_c, &out);
                    if !is_ephemeral
                        && !has_tool_err
                        && out.stop_reason != StopReason::Cancelled
                        && !out.generated_tokens.is_empty()
                    {
                        let mut cache = turn_cache_c.lock().unwrap_or_else(|p| p.into_inner());
                        cache.record(
                            &model_id_c,
                            prompt_tokens,
                            out.generated_tokens,
                            &visible_text,
                            &completed,
                        );
                    }
                    if has_tool_err {
                        req_guard.mark_error();
                    }
                    let reason = if !completed.is_empty() {
                        "tool_calls"
                    } else if has_tool_err {
                        "error"
                    } else if out.stop_reason == StopReason::RepetitionDetected {
                        "repetition_detected"
                    } else if out.stop_reason == StopReason::Length {
                        "length"
                    } else {
                        "stop"
                    };
                    let reasoning_toks =
                        count_reasoning_tokens(&active_c, &reasoning, out.completion_tokens);
                    (
                        reason,
                        Some((
                            out.prompt_tokens,
                            out.completion_tokens,
                            out.prefix_cached_tokens,
                            reasoning_toks,
                        )),
                    )
                }
                Err(_) => {
                    req_guard.mark_error();
                    ("stop", None)
                }
            };
            let done_chunk = json!({
                "id": chat_c,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_c,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": finish_reason,
                }]
            });
            let _ = send_sse_json(&tx, &done_chunk); // ignore: client disconnect on close.
            if include_usage && let Some((p_toks, c_toks, cached_toks, reasoning_toks)) = usage_tuple {
                let usage_chunk = json!({
                    "id": chat_c,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_c,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": p_toks,
                        "completion_tokens": c_toks,
                        "total_tokens": p_toks + c_toks,
                        "prompt_tokens_details": {
                            "cached_tokens": cached_toks,
                        },
                        "completion_tokens_details": {
                            "reasoning_tokens": reasoning_toks,
                        },
                    }
                });
                let _ = send_sse_json(&tx, &usage_chunk); // ignore: client disconnect on usage chunk.
            }
            let _ = tx.blocking_send(Ok(Event::default().data("[DONE]"))); // ignore: client disconnect on [DONE].
        });

        let body_stream = CountedBody::new(
            CancelStream::new(ReceiverStream::new(rx), cancel),
            in_use_guard,
        );
        let mut resp = Sse::new(body_stream)
            .keep_alive(KeepAlive::default())
            .into_response();
        attach_loop_event_header(&mut resp, pre_loop_header);
        attach_cache_diag_headers(&mut resp, &cache_diag);
        attach_turn_and_class_headers(&mut resp, turn_cache_hit, is_ephemeral);
        return resp;
    }

    let active_c = Arc::clone(&active);
    let gen_res = tokio::task::spawn_blocking(move || {
        let _hold = in_use_guard;
        let cfg = GenerationRequestCfg {
            prompt_tokens: &prompt_tokens,
            max_new_tokens: max_new,
            temperature,
            sampling,
            stop_sequences: &stop_seqs,
            schema_json: schema_json.as_deref(),
            defer_schema_until_answer: defer_schema,
            loop_guard_enabled,
            thinking_budget,
            starts_in_thinking,
            cancel: None,
            ephemeral: is_ephemeral,
        };
        run_generation_sync(&active_c, &cfg, |_| true).map(|out| (out, prompt_tokens))
    })
    .await;

    let (outcome, used_prompt_tokens) = match gen_res {
        Ok(Ok(pair)) => pair,
        Ok(Err(msg)) => {
            req_metrics.mark_error();
            return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
        Err(join_err) => {
            req_metrics.mark_error();
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                join_err.to_string(),
            );
        }
    };
    record_outcome_metrics(&state.metrics, &outcome);

    let mut feed = ToolFeed::new(
        &active,
        starts_in_thinking,
        tools_enabled,
        tool_choice_forced,
        tools_owned.as_deref(),
    );
    let mut text = String::new();
    let mut reasoning = String::new();
    let head_evs = feed.push_str(&outcome.text);
    let (tail_evs, tool_calls, tool_errors) = feed.finish();
    for ev in head_evs.into_iter().chain(tail_evs) {
        match ev {
            ToolStreamEvent::TextDelta(t) => text.push_str(&t),
            ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
            _ => {}
        }
    }
    if !tool_errors.is_empty() {
        state
            .metrics
            .tool_call_errors_total
            .fetch_add(tool_errors.len() as u64, Ordering::Relaxed);
        req_metrics.mark_error();
        let mut resp = tool_call_error_response(&tool_errors, false);
        attach_cache_diag_headers(&mut resp, &cache_diag);
        attach_turn_and_class_headers(&mut resp, turn_cache_hit, is_ephemeral);
        return resp;
    }
    if !is_ephemeral
        && outcome.stop_reason != StopReason::Cancelled
        && !outcome.generated_tokens.is_empty()
    {
        let mut cache = state.turn_cache.lock().unwrap_or_else(|p| p.into_inner());
        cache.record(
            &active.id,
            used_prompt_tokens,
            outcome.generated_tokens.clone(),
            &text,
            &tool_calls,
        );
    }

    let finish_reason = if !tool_calls.is_empty() {
        "tool_calls"
    } else if outcome.stop_reason == StopReason::RepetitionDetected {
        "repetition_detected"
    } else if outcome.stop_reason == StopReason::Length {
        "length"
    } else {
        "stop"
    };

    let mut msg_obj = serde_json::Map::new();
    msg_obj.insert("role".into(), Value::String("assistant".into()));
    if !tool_calls.is_empty() {
        msg_obj.insert(
            "content".into(),
            if text.is_empty() {
                Value::Null
            } else {
                Value::String(text)
            },
        );
        msg_obj.insert(
            "tool_calls".into(),
            Value::Array(format_openai_tool_calls(&tool_calls)),
        );
    } else {
        msg_obj.insert("content".into(), Value::String(text));
    }
    let reasoning_toks = count_reasoning_tokens(&active, &reasoning, outcome.completion_tokens);
    if !reasoning.is_empty() {
        msg_obj.insert("reasoning_content".into(), Value::String(reasoning));
    }

    let mut resp = (
        StatusCode::OK,
        Json(json!({
            "id": chat_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": Value::Object(msg_obj),
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": outcome.prompt_tokens,
                "completion_tokens": outcome.completion_tokens,
                "total_tokens": outcome.prompt_tokens + outcome.completion_tokens,
                "prompt_tokens_details": {
                    "cached_tokens": outcome.prefix_cached_tokens,
                },
                "completion_tokens_details": {
                    "reasoning_tokens": reasoning_toks,
                },
            }
        })),
    )
        .into_response();
    attach_loop_event_header(&mut resp, outcome.loop_event_header);
    attach_cache_diag_headers(&mut resp, &cache_diag);
    attach_turn_and_class_headers(&mut resp, turn_cache_hit, is_ephemeral);
    resp
}

async fn openai_completions(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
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
    ensure_disk_checkpoints_attached(&state, &active);

    let prompt_str = req.prompt.into_vec().join("\n");
    let starts_in_thinking = prompt_opens_thinking(&prompt_str, &active.thinking_tags);
    let prompt_tokens = {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        model.tokenizer().encode(&prompt_str, true)
    };
    let max_ctx = active.config.max_seq_len as usize;
    if prompt_tokens.len() > max_ctx {
        req_metrics.mark_error();
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "prompt is too long: {} tokens > {max_ctx} maximum",
                prompt_tokens.len()
            ),
        );
    }
    let max_new = req
        .max_tokens
        .unwrap_or(DEFAULT_MAX_TOKENS)
        .min((max_ctx - prompt_tokens.len()) as u32);
    let temperature = req.temperature.unwrap_or(0.0);
    let sampling = SamplingOverrides {
        top_p: req.top_p,
        top_k: req.top_k,
        seed: req.seed,
        repetition_penalty: req.repetition_penalty,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        min_p: req.min_p,
        dry_multiplier: req.dry_multiplier,
        dry_base: req.dry_base,
        dry_allowed_length: req.dry_allowed_length,
        dry_count_multiplier: req.dry_count_multiplier,
        dry_count_base: req.dry_count_base,
        dry_count_allowed: req.dry_count_allowed,
        dry_count_min_match: req.dry_count_min_match,
        dry_penalty_last_n: req.dry_penalty_last_n,
        xtc_probability: req.xtc_probability,
        xtc_threshold: req.xtc_threshold,
        adaptive_target: req.adaptive_target,
        adaptive_decay: req.adaptive_decay,
    };
    let loop_guard_enabled = req.loop_guard.unwrap_or(state.config.default_loop_guard);
    let thinking_budget = req.thinking_budget.or(state.config.default_thinking_budget);
    let stop_seqs = req.stop.map(StringOrVec::into_vec).unwrap_or_default();
    let model_name = req.model.unwrap_or_else(|| active.id.clone());
    let cmpl_id = state.next_id("cmpl");
    let created = unix_timestamp();

    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let cache_diag = record_and_diagnose_cache(
        &state,
        &active,
        &prompt_tokens,
        CachePriority::Normal,
        None,
    );

    if req.stream.unwrap_or(false) {
        let pre_loop_header = (loop_guard_enabled && starts_in_thinking && thinking_budget == Some(0))
            .then_some(LoopEvent::ThinkingBudgetReached.as_str());
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let active_c = Arc::clone(&active);
        let model_c = model_name.clone();
        let id_c = cmpl_id.clone();
        let metrics_c = Arc::clone(&state.metrics);

        tokio::task::spawn_blocking(move || {
            let mut req_guard = req_metrics;
            let cfg = GenerationRequestCfg {
                prompt_tokens: &prompt_tokens,
                max_new_tokens: max_new,
                temperature,
                sampling,
                stop_sequences: &stop_seqs,
                schema_json: None,
                defer_schema_until_answer: false,
                loop_guard_enabled,
                thinking_budget,
                starts_in_thinking,
                cancel: Some(cancel_worker.as_ref()),
                ephemeral: false,
            };
            let res = run_generation_sync(&active_c, &cfg, |piece| {
                send_sse_json(
                    &tx,
                    &OpenAiCompletionChunk {
                        id: &id_c,
                        object: "text_completion",
                        created,
                        model: &model_c,
                        choices: [OpenAiCompletionChoice {
                            text: piece,
                            index: 0,
                            finish_reason: None,
                        }],
                    },
                )
            });
            let (finish_reason, usage_tuple) = match &res {
                Ok(out) => {
                    record_outcome_metrics(&metrics_c, out);
                    let reason = if out.stop_reason == StopReason::RepetitionDetected {
                        "repetition_detected"
                    } else if out.stop_reason == StopReason::Length {
                        "length"
                    } else {
                        "stop"
                    };
                    (
                        reason,
                        Some((
                            out.prompt_tokens,
                            out.completion_tokens,
                            out.prefix_cached_tokens,
                        )),
                    )
                }
                Err(_) => {
                    req_guard.mark_error();
                    ("stop", None)
                }
            };
            let done_payload = OpenAiCompletionChunk {
                id: &id_c,
                object: "text_completion",
                created,
                model: &model_c,
                choices: [OpenAiCompletionChoice {
                    text: "",
                    index: 0,
                    finish_reason: Some(finish_reason),
                }],
            };
            let _ = send_sse_json(&tx, &done_payload); // ignore: client disconnect on close.
            if include_usage && let Some((p_toks, c_toks, cached_toks)) = usage_tuple {
                let usage_payload = json!({
                    "id": id_c,
                    "object": "text_completion",
                    "created": created,
                    "model": model_c,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": p_toks,
                        "completion_tokens": c_toks,
                        "total_tokens": p_toks + c_toks,
                        "prompt_tokens_details": {
                            "cached_tokens": cached_toks,
                        },
                        "completion_tokens_details": {
                            "reasoning_tokens": 0,
                        },
                    }
                });
                let _ = send_sse_json(&tx, &usage_payload); // ignore: client disconnect on usage chunk.
            }
            let _ = tx.blocking_send(Ok(Event::default().data("[DONE]"))); // ignore: client disconnect on [DONE].
        });

        let body_stream = CountedBody::new(
            CancelStream::new(ReceiverStream::new(rx), cancel),
            in_use_guard,
        );
        let mut resp = Sse::new(body_stream)
            .keep_alive(KeepAlive::default())
            .into_response();
        attach_loop_event_header(&mut resp, pre_loop_header);
        attach_cache_diag_headers(&mut resp, &cache_diag);
        return resp;
    }

    let res = tokio::task::spawn_blocking(move || {
        let _hold = in_use_guard;
        let cfg = GenerationRequestCfg {
            prompt_tokens: &prompt_tokens,
            max_new_tokens: max_new,
            temperature,
            sampling,
            stop_sequences: &stop_seqs,
            schema_json: None,
            defer_schema_until_answer: false,
            loop_guard_enabled,
            thinking_budget,
            starts_in_thinking,
            cancel: None,
            ephemeral: false,
        };
        run_generation_sync(&active, &cfg, |_| true)
    })
    .await;

    match res {
        Ok(Ok(outcome)) => {
            record_outcome_metrics(&state.metrics, &outcome);
            let finish_reason = if outcome.stop_reason == StopReason::RepetitionDetected {
                "repetition_detected"
            } else if outcome.stop_reason == StopReason::Length {
                "length"
            } else {
                "stop"
            };
            let mut resp = (
                StatusCode::OK,
                Json(json!({
                    "id": cmpl_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "text": outcome.text,
                        "index": 0,
                        "finish_reason": finish_reason,
                    }],
                    "usage": {
                        "prompt_tokens": outcome.prompt_tokens,
                        "completion_tokens": outcome.completion_tokens,
                        "total_tokens": outcome.prompt_tokens + outcome.completion_tokens,
                        "prompt_tokens_details": {
                            "cached_tokens": outcome.prefix_cached_tokens,
                        },
                        "completion_tokens_details": {
                            "reasoning_tokens": 0,
                        },
                    }
                })),
            )
                .into_response();
            attach_loop_event_header(&mut resp, outcome.loop_event_header);
            attach_cache_diag_headers(&mut resp, &cache_diag);
            resp
        }
        Ok(Err(msg)) => {
            req_metrics.mark_error();
            json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
        }
        Err(err) => {
            req_metrics.mark_error();
            json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                err.to_string(),
            )
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
struct EmbeddingsRequest {
    #[serde(default)]
    model: Option<String>,
    input: StringOrVec,
    #[serde(default)]
    dimensions: Option<usize>,
    #[serde(default)]
    truncate: Option<bool>,
}

pub(crate) fn compute_embeddings_batch(
    active: &ActiveModel,
    inputs: &[String],
    dimensions: Option<usize>,
    truncate: bool,
) -> Result<(Vec<Vec<f32>>, usize), String> {
    let hidden = active.config.hidden_size as usize;
    let max_ctx = (active.config.max_seq_len as usize).max(1);
    let mut model = active.model.lock().unwrap_or_else(|p| p.into_inner());
    let mut out_vecs = Vec::with_capacity(inputs.len());
    let mut total_tokens = 0usize;

    for text in inputs {
        let mut toks = model.tokenizer().encode(text, true);
        if toks.is_empty() {
            toks.push(active.config.bos_token_id.unwrap_or(0));
        }
        if toks.len() > max_ctx {
            if truncate {
                toks.truncate(max_ctx);
            } else {
                return Err(format!(
                    "embedding input exceeds context length: {} > {max_ctx}",
                    toks.len()
                ));
            }
        }
        total_tokens += toks.len();
        let raw_hidden = model
            .extract_hidden_states(&toks)
            .map_err(|e| format!("embedding extraction failed: {e}"))?;
        let seq_len = raw_hidden.len() / hidden.max(1);
        if seq_len == 0 || hidden == 0 {
            return Err("model produced empty hidden states for embedding".to_string());
        }
        let mut pooled = vec![0.0f32; hidden];
        for t in 0..seq_len {
            let row = &raw_hidden[t * hidden..(t + 1) * hidden];
            for (dst, &val) in pooled.iter_mut().zip(row) {
                *dst += val;
            }
        }
        let inv = 1.0f32 / (seq_len as f32);
        for v in &mut pooled {
            *v *= inv;
        }
        if let Some(dim) = dimensions.filter(|&d| d > 0 && d < pooled.len()) {
            pooled.truncate(dim);
        }
        let norm_sq: f64 = pooled.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let norm = norm_sq.sqrt();
        if norm > 0.0 {
            let inv_norm = (1.0 / norm) as f32;
            for v in &mut pooled {
                *v *= inv_norm;
            }
        }
        out_vecs.push(pooled);
    }

    Ok((out_vecs, total_tokens))
}

async fn openai_embeddings_handler(
    State(state): State<AppState>,
    Json(req): Json<EmbeddingsRequest>,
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
    let res = tokio::task::spawn_blocking(move || {
        let _hold = in_use_guard;
        compute_embeddings_batch(&active_c, &inputs, dimensions, truncate)
    })
    .await;

    match res {
        Ok(Ok((vectors, total_tokens))) => {
            let data: Vec<Value> = vectors
                .into_iter()
                .enumerate()
                .map(|(index, embedding)| {
                    json!({
                        "object": "embedding",
                        "embedding": embedding,
                        "index": index,
                    })
                })
                .collect();
            (
                StatusCode::OK,
                Json(json!({
                    "object": "list",
                    "data": data,
                    "model": model_name,
                    "usage": {
                        "prompt_tokens": total_tokens,
                        "total_tokens": total_tokens,
                    }
                })),
            )
                .into_response()
        }
        Ok(Err(msg)) => {
            req_metrics.mark_error();
            json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
        }
        Err(err) => {
            req_metrics.mark_error();
            json_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", err.to_string())
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
enum RerankDocInput {
    Text(String),
    Obj { text: String },
}

impl RerankDocInput {
    fn into_text(self) -> String {
        match self {
            Self::Text(s) => s,
            Self::Obj { text } => text,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
struct RerankRequest {
    #[serde(default)]
    model: Option<String>,
    query: String,
    documents: Vec<RerankDocInput>,
    #[serde(default)]
    top_n: Option<usize>,
    #[serde(default)]
    return_documents: Option<bool>,
}

fn find_yes_no_token_ids(tok: &Tokenizer) -> (u32, u32) {
    let yes_ids = tok.encode("yes", false);
    let no_ids = tok.encode("no", false);
    if let (Some(&y), Some(&n)) = (yes_ids.first(), no_ids.first())
        && y != n
    {
        return (y, n);
    }
    let yes_sp = tok.encode(" yes", false);
    let no_sp = tok.encode(" no", false);
    if let (Some(&y), Some(&n)) = (yes_sp.first(), no_sp.first())
        && y != n
    {
        return (y, n);
    }
    let vocab = tok.vocab_size().max(2) as u32;
    (0, 1 % vocab)
}

async fn rerank_handler(
    State(state): State<AppState>,
    Json(req): Json<RerankRequest>,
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

    if req.documents.is_empty() {
        req_metrics.mark_error();
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "documents must be non-empty".to_string(),
        );
    }

    let model_name = req.model.unwrap_or_else(|| active.id.clone());
    let rerank_id = state.next_id("rerank");
    let query = req.query;
    let docs: Vec<String> = req.documents.into_iter().map(RerankDocInput::into_text).collect();
    let top_n = req.top_n;
    let return_docs = req.return_documents.unwrap_or(true);
    let active_c = Arc::clone(&active);

    let res = tokio::task::spawn_blocking(move || -> Result<Vec<(usize, f64, String)>, String> {
        let _hold = in_use_guard;
        let slot = active_c.checkout_slot();
        let lease = SequenceLease {
            active: Arc::clone(&active_c),
            slot,
        };
        let max_ctx = (active_c.config.max_seq_len as usize).max(1);
        let mut model = active_c.model.lock().unwrap_or_else(|p| p.into_inner());
        let (yes_tok, no_tok) = find_yes_no_token_ids(model.tokenizer());
        let mut scored = Vec::with_capacity(docs.len());

        for (idx, doc_text) in docs.into_iter().enumerate() {
            let prompt = format!(
                "Query: {query}\nDocument: {doc_text}\nRelevant (yes or no):"
            );
            let mut toks = model.tokenizer().encode(&prompt, true);
            if toks.is_empty() {
                toks.push(active_c.config.bos_token_id.unwrap_or(0));
            }
            if toks.len() > max_ctx {
                toks.truncate(max_ctx);
            }
            let pre = model
                .prefill(lease.slot, &toks)
                .map_err(|e| format!("rerank prefill failed: {e}"))?;
            let _ = model.reset_sequence(lease.slot); // ignore: zero-KV rerank clears sequence state immediately.
            let y_logit = pre
                .logits
                .get(yes_tok as usize)
                .copied()
                .unwrap_or(0.0);
            let n_logit = pre
                .logits
                .get(no_tok as usize)
                .copied()
                .unwrap_or(0.0);
            let diff = f64::from(n_logit) - f64::from(y_logit);
            let score = if diff.is_finite() {
                1.0 / (1.0 + diff.exp())
            } else if diff.is_sign_positive() {
                0.0
            } else {
                1.0
            };
            scored.push((idx, score, doc_text));
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if let Some(limit) = top_n {
            scored.truncate(limit);
        }
        Ok(scored)
    })
    .await;

    match res {
        Ok(Ok(scored)) => {
            let doc_units = scored.len();
            let results: Vec<Value> = scored
                .into_iter()
                .map(|(index, relevance_score, text)| {
                    if return_docs {
                        json!({
                            "index": index,
                            "relevance_score": relevance_score,
                            "document": { "text": text },
                        })
                    } else {
                        json!({
                            "index": index,
                            "relevance_score": relevance_score,
                        })
                    }
                })
                .collect();
            (
                StatusCode::OK,
                Json(json!({
                    "id": rerank_id,
                    "model": model_name,
                    "results": results,
                    "meta": {
                        "billed_units": {
                            "search_units": doc_units,
                        }
                    }
                })),
            )
                .into_response()
        }
        Ok(Err(msg)) => {
            req_metrics.mark_error();
            json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
        }
        Err(err) => {
            req_metrics.mark_error();
            json_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", err.to_string())
        }
    }
}

async fn anthropic_count_tokens(
    State(state): State<AppState>,
    Json(req): Json<AnthropicCountTokensRequest>,
) -> Response {
    let (active, _in_use_guard) = match state.supervisor.acquire_for_request().await {
        Ok(pair) => pair,
        Err(err) => return lifecycle_err_response(err, true),
    };
    let tool_choice = match parse_tool_choice(req.tool_choice.as_ref(), true) {
        Ok(tc) => tc,
        Err(msg) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    let effective_tools = match tool_choice {
        ToolChoiceMode::None => None,
        _ => req.tools.as_deref().filter(|t| !t.is_empty()),
    };
    let enable_thinking = req.enable_thinking.or_else(|| {
        req.thinking.as_ref().and_then(|t| match t.kind.as_deref() {
            Some("disabled") => Some(false),
            Some("enabled") => Some(true),
            _ => t.budget_tokens.map(|_| true),
        })
    });
    let prompt_str = format_anthropic_prompt(
        &active,
        req.system.as_ref(),
        &req.messages,
        effective_tools,
        enable_thinking,
    );
    let count = {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        model.tokenizer().encode(&prompt_str, true).len()
    };
    (StatusCode::OK, Json(json!({ "input_tokens": count }))).into_response()
}

fn send_anthropic_event<T: Serialize>(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    event_name: &str,
    payload: T,
) -> bool {
    match Event::default().event(event_name).json_data(payload) {
        Ok(ev) => tx.blocking_send(Ok(ev)).is_ok(),
        Err(_) => false,
    }
}

async fn anthropic_messages(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<AnthropicMessagesRequest>,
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
            return lifecycle_err_response(err, true);
        }
    };
    ensure_disk_checkpoints_attached(&state, &active);

    let tool_choice = match parse_tool_choice(req.tool_choice.as_ref(), true) {
        Ok(tc) => tc,
        Err(msg) => {
            req_metrics.mark_error();
            return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
    };

    let (effective_tools, tools_enabled, schema_json, defer_schema, tool_choice_forced) =
        match &tool_choice {
            ToolChoiceMode::None => (None, false, None, false, false),
            ToolChoiceMode::Auto => (
                req.tools.as_deref().filter(|t| !t.is_empty()),
                true,
                None,
                false,
                false,
            ),
            ToolChoiceMode::Required | ToolChoiceMode::Named(_) => {
                let Some(tools_slice) = req.tools.as_deref().filter(|t| !t.is_empty()) else {
                    req_metrics.mark_error();
                    return anthropic_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "tool_choice requires non-empty tools list".to_string(),
                    );
                };
                let forced_name = match &tool_choice {
                    ToolChoiceMode::Named(n) => Some(n.as_str()),
                    _ => None,
                };
                let Some(tc_schema) = build_tool_choice_schema(tools_slice, forced_name) else {
                    req_metrics.mark_error();
                    return anthropic_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "unable to build schema for requested tool_choice".to_string(),
                    );
                };
                (Some(tools_slice), true, Some(tc_schema), true, true)
            }
        };

    let enable_thinking = req.enable_thinking.or_else(|| {
        req.thinking.as_ref().and_then(|t| match t.kind.as_deref() {
            Some("disabled") => Some(false),
            Some("enabled") => Some(true),
            _ => t.budget_tokens.map(|_| true),
        })
    });
    let raw_msgs = anthropic_messages_to_chat_messages(req.system.as_ref(), &req.messages);
    let chat_msgs = normalize_tool_history(&raw_msgs);
    let (prompt_tokens, turn_cache_hit, starts_in_thinking) = resolve_turn_cached_prompt(
        &state,
        &active,
        &chat_msgs,
        effective_tools,
        enable_thinking,
        None,
    );
    let max_ctx = active.config.max_seq_len as usize;
    if prompt_tokens.len() > max_ctx {
        req_metrics.mark_error();
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "prompt is too long: {} tokens > {max_ctx} maximum",
                prompt_tokens.len()
            ),
        );
    }

    let max_new = req.max_tokens.min((max_ctx - prompt_tokens.len()) as u32);
    let temperature = req.temperature.unwrap_or(0.0);
    let sampling = SamplingOverrides {
        top_p: req.top_p,
        top_k: req.top_k,
        seed: req.seed,
        repetition_penalty: req.repetition_penalty,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        min_p: req.min_p,
        dry_multiplier: req.dry_multiplier,
        dry_base: req.dry_base,
        dry_allowed_length: req.dry_allowed_length,
        dry_count_multiplier: req.dry_count_multiplier,
        dry_count_base: req.dry_count_base,
        dry_count_allowed: req.dry_count_allowed,
        dry_count_min_match: req.dry_count_min_match,
        dry_penalty_last_n: req.dry_penalty_last_n,
        xtc_probability: req.xtc_probability,
        xtc_threshold: req.xtc_threshold,
        adaptive_target: req.adaptive_target,
        adaptive_decay: req.adaptive_decay,
    };
    let loop_guard_enabled = req.loop_guard.unwrap_or(state.config.default_loop_guard);
    let thinking_budget = req
        .thinking_budget
        .or_else(|| req.thinking.as_ref().and_then(|t| t.budget_tokens))
        .or_else(|| (enable_thinking == Some(false)).then_some(0))
        .or(state.config.default_thinking_budget);

    let user_stop_seqs = req.stop_sequences.unwrap_or_default();
    let mut stop_seqs = user_stop_seqs.clone();
    for stop in stop_strings(active.template_family) {
        if !stop_seqs.iter().any(|s| s == stop) {
            stop_seqs.push((*stop).to_string());
        }
    }
    let model_name = req.model.unwrap_or_else(|| active.id.clone());
    let msg_id = state.next_id("msg");
    let tools_owned: Option<Vec<Value>> = effective_tools.map(|t| t.to_vec());
    let has_cc = req.cache_control.is_some()
        || req.system.as_ref().is_some_and(value_has_cache_control)
        || req
            .messages
            .iter()
            .any(|m| value_has_cache_control(&m.content));
    let warm_session_present = {
        let tracker = state
            .cache_tracker
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        tracker.has_warm_prefix(&active.id, 4096)
    };
    let is_ephemeral = classify_ephemeral(
        &headers,
        prompt_tokens.len(),
        effective_tools.is_some(),
        has_cc,
        warm_session_present,
    );
    if is_ephemeral {
        state
            .metrics
            .ephemeral_requests_total
            .fetch_add(1, Ordering::Relaxed);
    }
    let (cache_prio, cache_sess) = resolve_cache_priority(None, has_cc, is_ephemeral);
    let cache_diag = record_and_diagnose_cache(&state, &active, &prompt_tokens, cache_prio, cache_sess);

    if req.stream.unwrap_or(false) {
        let pre_loop_header = (loop_guard_enabled && starts_in_thinking && thinking_budget == Some(0))
            .then_some(LoopEvent::ThinkingBudgetReached.as_str());
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let active_c = Arc::clone(&active);
        let model_c = model_name.clone();
        let model_id_c = active.id.clone();
        let id_c = msg_id.clone();
        let input_tokens = prompt_tokens.len();
        let metrics_c = Arc::clone(&state.metrics);
        let turn_cache_c = Arc::clone(&state.turn_cache);

        tokio::task::spawn_blocking(move || {
            let mut req_guard = req_metrics;
            let initial_cached = {
                let model = active_c.model.lock().unwrap_or_else(|p| p.into_inner());
                model.cache_probe(&prompt_tokens).min(input_tokens)
            };
            let start_ev = json!({
                "type": "message_start",
                "message": {
                    "id": id_c,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": model_c,
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": {
                        "input_tokens": input_tokens,
                        "cache_read_input_tokens": initial_cached,
                        "output_tokens": 0
                    }
                }
            });
            if !send_anthropic_event(&tx, "message_start", start_ev) {
                return;
            }

            #[derive(Clone, Copy, PartialEq, Eq)]
            enum BlockKind {
                None,
                Thinking,
                Text,
                Tool,
            }

            let mut block_kind = BlockKind::None;
            let mut block_index = 0usize;
            let mut visible_text = String::new();
            let mut saw_tool_error = false;
            let mut feed = ToolFeed::new(
                &active_c,
                starts_in_thinking,
                tools_enabled,
                tool_choice_forced,
                tools_owned.as_deref(),
            );

            let close_block = |bk: &mut BlockKind, bi: &mut usize| -> bool {
                if *bk != BlockKind::None {
                    let stop_ev = json!({
                        "type": "content_block_stop",
                        "index": *bi
                    });
                    if !send_anthropic_event(&tx, "content_block_stop", stop_ev) {
                        return false;
                    }
                    *bi += 1;
                    *bk = BlockKind::None;
                }
                true
            };

            let mut emit_evs = |evs: Vec<ToolStreamEvent>| -> bool {
                for ev in evs {
                    match ev {
                        ToolStreamEvent::ReasoningDelta(r) => {
                            if block_kind != BlockKind::Thinking {
                                if !close_block(&mut block_kind, &mut block_index) {
                                    return false;
                                }
                                let open_ev = json!({
                                    "type": "content_block_start",
                                    "index": block_index,
                                    "content_block": { "type": "thinking", "thinking": "" }
                                });
                                if !send_anthropic_event(&tx, "content_block_start", open_ev) {
                                    return false;
                                }
                                block_kind = BlockKind::Thinking;
                            }
                            if !send_anthropic_event(
                                &tx,
                                "content_block_delta",
                                AnthropicContentBlockDelta {
                                    kind: "content_block_delta",
                                    index: block_index,
                                    delta: AnthropicThinkingDelta {
                                        kind: "thinking_delta",
                                        thinking: &r,
                                    },
                                },
                            ) {
                                return false;
                            }
                        }
                        ToolStreamEvent::TextDelta(t) => {
                            visible_text.push_str(&t);
                            if block_kind != BlockKind::Text {
                                if !close_block(&mut block_kind, &mut block_index) {
                                    return false;
                                }
                                let open_ev = json!({
                                    "type": "content_block_start",
                                    "index": block_index,
                                    "content_block": { "type": "text", "text": "" }
                                });
                                if !send_anthropic_event(&tx, "content_block_start", open_ev) {
                                    return false;
                                }
                                block_kind = BlockKind::Text;
                            }
                            if !send_anthropic_event(
                                &tx,
                                "content_block_delta",
                                AnthropicContentBlockDelta {
                                    kind: "content_block_delta",
                                    index: block_index,
                                    delta: AnthropicTextDelta {
                                        kind: "text_delta",
                                        text: &t,
                                    },
                                },
                            ) {
                                return false;
                            }
                        }
                        ToolStreamEvent::ToolCallStart { id, name, .. } => {
                            if !close_block(&mut block_kind, &mut block_index) {
                                return false;
                            }
                            let open_ev = json!({
                                "type": "content_block_start",
                                "index": block_index,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": id,
                                    "name": name,
                                    "input": {}
                                }
                            });
                            if !send_anthropic_event(&tx, "content_block_start", open_ev) {
                                return false;
                            }
                            block_kind = BlockKind::Tool;
                        }
                        ToolStreamEvent::ToolArgumentsDelta { delta, .. } => {
                            if !send_anthropic_event(
                                &tx,
                                "content_block_delta",
                                AnthropicContentBlockDelta {
                                    kind: "content_block_delta",
                                    index: block_index,
                                    delta: AnthropicInputJsonDelta {
                                        kind: "input_json_delta",
                                        partial_json: &delta,
                                    },
                                },
                            ) {
                                return false;
                            }
                        }
                        ToolStreamEvent::ToolCallEnd { .. } => {
                            if !close_block(&mut block_kind, &mut block_index) {
                                return false;
                            }
                        }
                        ToolStreamEvent::ToolCallError(err) => {
                            saw_tool_error = true;
                            metrics_c
                                .tool_call_errors_total
                                .fetch_add(1, Ordering::Relaxed);
                            if !close_block(&mut block_kind, &mut block_index) {
                                return false;
                            }
                            let err_ev = json!({
                                "type": "error",
                                "error": {
                                    "type": "invalid_tool_call",
                                    "message": format!("tool call validation failed: {}", err.reason),
                                    "tool": err.name,
                                    "raw_arguments": err.raw_arguments,
                                }
                            });
                            if !send_anthropic_event(&tx, "error", err_ev) {
                                return false;
                            }
                        }
                    }
                }
                true
            };

            let cfg = GenerationRequestCfg {
                prompt_tokens: &prompt_tokens,
                max_new_tokens: max_new,
                temperature,
                sampling,
                stop_sequences: &stop_seqs,
                schema_json: schema_json.as_deref(),
                defer_schema_until_answer: defer_schema,
                loop_guard_enabled,
                thinking_budget,
                starts_in_thinking,
                cancel: Some(cancel_worker.as_ref()),
                ephemeral: is_ephemeral,
            };
            let gen_res = run_generation_sync(&active_c, &cfg, |piece| emit_evs(feed.push_str(piece)));

            let (tail_evs, completed, tool_errors) = feed.finish();
            let _ = emit_evs(tail_evs); // ignore: client disconnect checked on terminal event.

            if block_kind == BlockKind::None && block_index == 0 && !saw_tool_error {
                let open_ev = json!({
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": { "type": "text", "text": "" }
                });
                if !send_anthropic_event(&tx, "content_block_start", open_ev) {
                    return;
                }
                block_kind = BlockKind::Text;
            }
            if block_kind != BlockKind::None {
                let stop_ev = json!({
                    "type": "content_block_stop",
                    "index": block_index
                });
                if !send_anthropic_event(&tx, "content_block_stop", stop_ev) {
                    return;
                }
            }

            let has_tool_err = saw_tool_error || !tool_errors.is_empty();
            let has_tools = !completed.is_empty();
            let (stop_reason, stop_seq_out, output_tokens, cached_tokens) = match gen_res {
                Ok(out) => {
                    record_outcome_metrics(&metrics_c, &out);
                    if !is_ephemeral
                        && !has_tool_err
                        && out.stop_reason != StopReason::Cancelled
                        && !out.generated_tokens.is_empty()
                    {
                        let mut cache = turn_cache_c.lock().unwrap_or_else(|p| p.into_inner());
                        cache.record(
                            &model_id_c,
                            prompt_tokens,
                            out.generated_tokens,
                            &visible_text,
                            &completed,
                        );
                    }
                    if has_tool_err {
                        req_guard.mark_error();
                    }
                    let user_matched = out
                        .matched_stop_sequence
                        .filter(|s| user_stop_seqs.iter().any(|u| u == s));
                    let (reason, matched) = if has_tools {
                        ("tool_use", None)
                    } else if has_tool_err {
                        ("error", None)
                    } else if out.stop_reason == StopReason::Length {
                        ("max_tokens", None)
                    } else if out.stop_reason == StopReason::StopSequence && user_matched.is_some()
                    {
                        ("stop_sequence", user_matched)
                    } else {
                        ("end_turn", None)
                    };
                    (reason, matched, out.completion_tokens, out.prefix_cached_tokens)
                }
                Err(_) => {
                    req_guard.mark_error();
                    ("end_turn", None, 0, initial_cached)
                }
            };

            let msg_delta = json!({
                "type": "message_delta",
                "delta": { "stop_reason": stop_reason, "stop_sequence": stop_seq_out },
                "usage": {
                    "cache_read_input_tokens": cached_tokens,
                    "output_tokens": output_tokens
                }
            });
            let _ = send_anthropic_event(&tx, "message_delta", msg_delta); // ignore: client disconnect on terminal delta.
            let _ = send_anthropic_event(&tx, "message_stop", json!({ "type": "message_stop" })); // ignore: client disconnect on stop.
        });

        let body_stream = CountedBody::new(
            CancelStream::new(ReceiverStream::new(rx), cancel),
            in_use_guard,
        );
        let mut resp = Sse::new(body_stream)
            .keep_alive(KeepAlive::default())
            .into_response();
        attach_loop_event_header(&mut resp, pre_loop_header);
        attach_cache_diag_headers(&mut resp, &cache_diag);
        attach_turn_and_class_headers(&mut resp, turn_cache_hit, is_ephemeral);
        return resp;
    }

    let active_c = Arc::clone(&active);
    let gen_res = tokio::task::spawn_blocking(move || {
        let _hold = in_use_guard;
        let cfg = GenerationRequestCfg {
            prompt_tokens: &prompt_tokens,
            max_new_tokens: max_new,
            temperature,
            sampling,
            stop_sequences: &stop_seqs,
            schema_json: schema_json.as_deref(),
            defer_schema_until_answer: defer_schema,
            loop_guard_enabled,
            thinking_budget,
            starts_in_thinking,
            cancel: None,
            ephemeral: is_ephemeral,
        };
        run_generation_sync(&active_c, &cfg, |_| true).map(|out| (out, prompt_tokens))
    })
    .await;

    let (outcome, used_prompt_tokens) = match gen_res {
        Ok(Ok(pair)) => pair,
        Ok(Err(msg)) => {
            req_metrics.mark_error();
            return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
        Err(err) => {
            req_metrics.mark_error();
            return anthropic_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", err.to_string());
        }
    };
    record_outcome_metrics(&state.metrics, &outcome);

    let mut feed = ToolFeed::new(
        &active,
        starts_in_thinking,
        tools_enabled,
        tool_choice_forced,
        tools_owned.as_deref(),
    );
    let mut text = String::new();
    let mut reasoning = String::new();
    let head_evs = feed.push_str(&outcome.text);
    let (tail_evs, tool_calls, tool_errors) = feed.finish();
    for ev in head_evs.into_iter().chain(tail_evs) {
        match ev {
            ToolStreamEvent::TextDelta(t) => text.push_str(&t),
            ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
            _ => {}
        }
    }
    if !tool_errors.is_empty() {
        state
            .metrics
            .tool_call_errors_total
            .fetch_add(tool_errors.len() as u64, Ordering::Relaxed);
        req_metrics.mark_error();
        let mut resp = tool_call_error_response(&tool_errors, true);
        attach_cache_diag_headers(&mut resp, &cache_diag);
        attach_turn_and_class_headers(&mut resp, turn_cache_hit, is_ephemeral);
        return resp;
    }
    if !is_ephemeral
        && outcome.stop_reason != StopReason::Cancelled
        && !outcome.generated_tokens.is_empty()
    {
        let mut cache = state.turn_cache.lock().unwrap_or_else(|p| p.into_inner());
        cache.record(
            &active.id,
            used_prompt_tokens,
            outcome.generated_tokens.clone(),
            &text,
            &tool_calls,
        );
    }

    let mut blocks = Vec::new();
    if !reasoning.is_empty() {
        blocks.push(json!({ "type": "thinking", "thinking": reasoning }));
    }
    if !text.is_empty() || (tool_calls.is_empty() && blocks.is_empty()) {
        blocks.push(json!({ "type": "text", "text": text }));
    }
    for call in &tool_calls {
        let input_val = call.arguments_value().unwrap_or_else(|_| json!({}));
        blocks.push(json!({
            "type": "tool_use",
            "id": call.id,
            "name": call.name,
            "input": input_val,
        }));
    }
    let user_matched = outcome
        .matched_stop_sequence
        .filter(|s| user_stop_seqs.iter().any(|u| u == s));
    let (stop_reason, stop_seq_out) = if !tool_calls.is_empty() {
        ("tool_use", None)
    } else if outcome.stop_reason == StopReason::Length {
        ("max_tokens", None)
    } else if outcome.stop_reason == StopReason::StopSequence && user_matched.is_some() {
        ("stop_sequence", user_matched)
    } else {
        ("end_turn", None)
    };

    let mut resp = (
        StatusCode::OK,
        Json(json!({
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model_name,
            "content": blocks,
            "stop_reason": stop_reason,
            "stop_sequence": stop_seq_out,
            "usage": {
                "input_tokens": outcome.prompt_tokens,
                "cache_read_input_tokens": outcome.prefix_cached_tokens,
                "output_tokens": outcome.completion_tokens,
            }
        })),
    )
        .into_response();
    attach_loop_event_header(&mut resp, outcome.loop_event_header);
    attach_cache_diag_headers(&mut resp, &cache_diag);
    attach_turn_and_class_headers(&mut resp, turn_cache_hit, is_ephemeral);
    resp
}

struct ActiveWsTask {
    response_id: String,
    cancel: Arc<AtomicBool>,
}

enum WsWorkerMsg {
    Json(String),
    Finished {
        stream_key: String,
        response_id: String,
        transcript: Option<String>,
    },
}

#[derive(Deserialize)]
struct WsClientFrame {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    stream_id: Option<Value>,
    #[serde(default)]
    response_id: Option<String>,
    #[serde(default)]
    response: Option<WsResponseCreateSpec>,
    #[serde(default)]
    input: Option<Value>,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    previous_response_id: Option<String>,
    #[serde(default)]
    max_output_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    dry_multiplier: Option<f32>,
    #[serde(default)]
    dry_base: Option<f32>,
    #[serde(default)]
    dry_allowed_length: Option<usize>,
    #[serde(default)]
    dry_count_multiplier: Option<f32>,
    #[serde(default)]
    dry_count_base: Option<f32>,
    #[serde(default)]
    dry_count_allowed: Option<usize>,
    #[serde(default)]
    dry_count_min_match: Option<usize>,
    #[serde(default)]
    dry_penalty_last_n: Option<usize>,
    #[serde(default)]
    xtc_probability: Option<f32>,
    #[serde(default)]
    xtc_threshold: Option<f32>,
    #[serde(default)]
    adaptive_target: Option<f32>,
    #[serde(default)]
    adaptive_decay: Option<f32>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    loop_guard: Option<bool>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    store: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    prompt_cache_key: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    cache_control: Option<Value>,
    #[serde(default)]
    #[allow(dead_code)]
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    reasoning: Option<ResponsesReasoningSpec>,
    #[serde(default)]
    #[allow(dead_code)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    #[allow(dead_code)]
    tool_choice: Option<Value>,
}

#[derive(Default, Deserialize)]
struct WsResponseCreateSpec {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    input: Option<Value>,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    previous_response_id: Option<String>,
    #[serde(default)]
    max_output_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    dry_multiplier: Option<f32>,
    #[serde(default)]
    dry_base: Option<f32>,
    #[serde(default)]
    dry_allowed_length: Option<usize>,
    #[serde(default)]
    dry_count_multiplier: Option<f32>,
    #[serde(default)]
    dry_count_base: Option<f32>,
    #[serde(default)]
    dry_count_allowed: Option<usize>,
    #[serde(default)]
    dry_count_min_match: Option<usize>,
    #[serde(default)]
    dry_penalty_last_n: Option<usize>,
    #[serde(default)]
    xtc_probability: Option<f32>,
    #[serde(default)]
    xtc_threshold: Option<f32>,
    #[serde(default)]
    adaptive_target: Option<f32>,
    #[serde(default)]
    adaptive_decay: Option<f32>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    loop_guard: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    store: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    prompt_cache_key: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    cache_control: Option<Value>,
    #[serde(default)]
    #[allow(dead_code)]
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    reasoning: Option<ResponsesReasoningSpec>,
    #[serde(default)]
    #[allow(dead_code)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    #[allow(dead_code)]
    tool_choice: Option<Value>,
}

async fn ws_responses_handler(
    State(state): State<AppState>,
    ws: WebSocketUpgrade,
) -> impl IntoResponse {
    ws.max_message_size(WS_MAX_MESSAGE_BYTES)
        .max_frame_size(WS_MAX_MESSAGE_BYTES)
        .on_upgrade(move |socket| run_responses_ws(socket, state))
}

fn stream_id_key(val: Option<&Value>, fallback: &str) -> Result<(Value, String), String> {
    match val {
        None | Some(Value::Null) => Ok((Value::String(fallback.to_string()), fallback.to_string())),
        Some(Value::String(s)) => {
            if s.is_empty() {
                return Err("stream_id must be non-empty".into());
            }
            Ok((Value::String(s.clone()), s.clone()))
        }
        Some(Value::Number(n)) => {
            let Some(idx) = n.as_u64() else {
                return Err("numeric stream_id must be a non-negative integer".into());
            };
            if idx >= DEFAULT_MAX_WS_STREAM_SLOTS as u64 {
                return Err(format!(
                    "stream_id {idx} exceeds max multiplexed stream slots ({DEFAULT_MAX_WS_STREAM_SLOTS})"
                ));
            }
            Ok((Value::Number(n.clone()), format!("num:{idx}")))
        }
        Some(_) => Err("stream_id must be a string or integer".into()),
    }
}

async fn run_responses_ws(mut socket: WebSocket, state: AppState) {
    let (worker_tx, mut worker_rx) = mpsc::channel::<WsWorkerMsg>(256);
    let mut active_tasks: HashMap<String, ActiveWsTask> = HashMap::new();
    let mut stream_slots: VecDeque<String> = VecDeque::new();
    let mut last_meaningful = Instant::now();

    loop {
        let idle_deadline =
            tokio::time::Instant::from_std(last_meaningful + state.config.ws_idle_timeout);
        tokio::select! {
            _ = tokio::time::sleep_until(idle_deadline), if active_tasks.is_empty() => {
                let _ = socket.send(Message::Close(None)).await; // ignore: closing idle WS even if peer closed.
                break;
            }
            Some(msg) = worker_rx.recv() => {
                match msg {
                    WsWorkerMsg::Json(text) => {
                        if socket.send(Message::Text(text.into())).await.is_err() {
                            break;
                        }
                    }
                    WsWorkerMsg::Finished { stream_key, response_id, transcript } => {
                        active_tasks.remove(&stream_key);
                        if let Some(full) = transcript {
                            let mut hist = state.responses.lock().unwrap_or_else(|p| p.into_inner());
                            hist.insert(response_id, full);
                        }
                        last_meaningful = Instant::now();
                    }
                }
            }
            incoming = socket.recv() => {
                let Some(Ok(frame)) = incoming else {
                    break;
                };
                match frame {
                    Message::Ping(payload) => {
                        if socket.send(Message::Pong(payload)).await.is_err() {
                            break;
                        }
                    }
                    Message::Pong(_) => {}
                    Message::Close(_) => break,
                    Message::Binary(_) => {}
                    Message::Text(raw) => {
                        let parsed: WsClientFrame = match serde_json::from_str(raw.as_ref()) {
                            Ok(v) => v,
                            Err(err) => {
                                last_meaningful = Instant::now();
                                let err_msg = json!({
                                    "type": "error",
                                    "error": { "code": "invalid_json", "message": err.to_string() }
                                });
                                if socket.send(Message::Text(err_msg.to_string().into())).await.is_err() {
                                    break;
                                }
                                continue;
                            }
                        };
                        if parsed.kind == "ping" {
                            let pong = json!({ "type": "pong" });
                            if socket.send(Message::Text(pong.to_string().into())).await.is_err() {
                                break;
                            }
                            continue;
                        }
                        last_meaningful = Instant::now();

                        if parsed.kind == "response.cancel" {
                            let target_key = parsed.stream_id.as_ref().and_then(|sid| {
                                stream_id_key(Some(sid), "").ok().map(|(_, k)| k)
                            });
                            let found_key = if let Some(k) = target_key.filter(|k| active_tasks.contains_key(k)) {
                                Some(k)
                            } else if let Some(rid) = parsed.response_id.as_deref() {
                                active_tasks
                                    .iter()
                                    .find(|(_, t)| t.response_id == rid)
                                    .map(|(k, _)| k.clone())
                            } else {
                                None
                            };
                            if let Some(k) = found_key
                                && let Some(task) = active_tasks.get(&k)
                            {
                                task.cancel.store(true, Ordering::Release);
                            } else {
                                let err_msg = json!({
                                    "type": "error",
                                    "stream_id": parsed.stream_id,
                                    "error": {
                                        "code": "response_not_found",
                                        "message": "no active response matches cancel target"
                                    }
                                });
                                if socket.send(Message::Text(err_msg.to_string().into())).await.is_err() {
                                    break;
                                }
                            }
                            continue;
                        }

                        if parsed.kind != "response.create" {
                            let err_msg = json!({
                                "type": "error",
                                "stream_id": parsed.stream_id,
                                "error": {
                                    "code": "unsupported_event",
                                    "message": format!("unsupported event type {:?}", parsed.kind)
                                }
                            });
                            if socket.send(Message::Text(err_msg.to_string().into())).await.is_err() {
                                break;
                            }
                            continue;
                        }

                        let response_id = state.next_id("resp");
                        let (stream_val, stream_key) = match stream_id_key(parsed.stream_id.as_ref(), &response_id) {
                            Ok(pair) => pair,
                            Err(msg) => {
                                let err_msg = json!({
                                    "type": "error",
                                    "stream_id": parsed.stream_id,
                                    "error": { "code": "invalid_stream_id", "message": msg }
                                });
                                if socket.send(Message::Text(err_msg.to_string().into())).await.is_err() {
                                    break;
                                }
                                continue;
                            }
                        };

                        if active_tasks.len() >= state.config.max_ws_active_responses {
                            let err_msg = json!({
                                "type": "error",
                                "stream_id": stream_val,
                                "error": {
                                    "code": "too_many_active_responses",
                                    "message": format!(
                                        "active responses per socket limit ({}) reached",
                                        state.config.max_ws_active_responses
                                    )
                                }
                            });
                            if socket.send(Message::Text(err_msg.to_string().into())).await.is_err() {
                                break;
                            }
                            continue;
                        }

                        if active_tasks.contains_key(&stream_key) {
                            let err_msg = json!({
                                "type": "error",
                                "stream_id": stream_val,
                                "error": {
                                    "code": "duplicate_stream_id",
                                    "message": "stream_id already has an active response"
                                }
                            });
                            if socket.send(Message::Text(err_msg.to_string().into())).await.is_err() {
                                break;
                            }
                            continue;
                        }

                        if !stream_slots.iter().any(|s| s == &stream_key) {
                            while stream_slots.len() >= state.config.max_ws_stream_slots {
                                if let Some(pos) = stream_slots
                                    .iter()
                                    .position(|s| !active_tasks.contains_key(s))
                                {
                                    stream_slots.remove(pos);
                                } else {
                                    break;
                                }
                            }
                            if stream_slots.len() >= state.config.max_ws_stream_slots {
                                let err_msg = json!({
                                    "type": "error",
                                    "stream_id": stream_val,
                                    "error": {
                                        "code": "stream_table_full",
                                        "message": "multiplexed stream_id table capacity reached"
                                    }
                                });
                                if socket.send(Message::Text(err_msg.to_string().into())).await.is_err() {
                                    break;
                                }
                                continue;
                            }
                            stream_slots.push_back(stream_key.clone());
                        }

                        let spec = parsed.response.unwrap_or_default();
                        let input_val = spec.input.or(parsed.input).unwrap_or(Value::String(String::new()));
                        let instructions = spec.instructions.or(parsed.instructions);
                        let prev_id = spec.previous_response_id.or(parsed.previous_response_id);
                        let max_out = spec
                            .max_output_tokens
                            .or(parsed.max_output_tokens)
                            .unwrap_or(DEFAULT_MAX_TOKENS);
                        let temperature = spec.temperature.or(parsed.temperature).unwrap_or(0.0);
                        let sampling = SamplingOverrides {
                            top_p: spec.top_p.or(parsed.top_p),
                            top_k: spec.top_k.or(parsed.top_k),
                            seed: spec.seed.or(parsed.seed),
                            repetition_penalty: spec.repetition_penalty.or(parsed.repetition_penalty),
                            presence_penalty: spec.presence_penalty.or(parsed.presence_penalty),
                            frequency_penalty: spec.frequency_penalty.or(parsed.frequency_penalty),
                            min_p: spec.min_p.or(parsed.min_p),
                            dry_multiplier: spec.dry_multiplier.or(parsed.dry_multiplier),
                            dry_base: spec.dry_base.or(parsed.dry_base),
                            dry_allowed_length: spec.dry_allowed_length.or(parsed.dry_allowed_length),
                            dry_count_multiplier: spec.dry_count_multiplier.or(parsed.dry_count_multiplier),
                            dry_count_base: spec.dry_count_base.or(parsed.dry_count_base),
                            dry_count_allowed: spec.dry_count_allowed.or(parsed.dry_count_allowed),
                            dry_count_min_match: spec.dry_count_min_match.or(parsed.dry_count_min_match),
                            dry_penalty_last_n: spec.dry_penalty_last_n.or(parsed.dry_penalty_last_n),
                            xtc_probability: spec.xtc_probability.or(parsed.xtc_probability),
                            xtc_threshold: spec.xtc_threshold.or(parsed.xtc_threshold),
                            adaptive_target: spec.adaptive_target.or(parsed.adaptive_target),
                            adaptive_decay: spec.adaptive_decay.or(parsed.adaptive_decay),
                        };
                        let loop_guard_enabled = spec
                            .loop_guard
                            .or(parsed.loop_guard)
                            .unwrap_or(state.config.default_loop_guard);
                        let thinking_budget = spec
                            .thinking_budget
                            .or(parsed.thinking_budget)
                            .or(state.config.default_thinking_budget);
                        let req_model = spec.model.or(parsed.model);

                        let mut full_prompt = String::new();
                        if let Some(pid) = prev_id.as_deref() {
                            let prior = {
                                let hist = state.responses.lock().unwrap_or_else(|p| p.into_inner());
                                hist.get(pid).map(ToString::to_string)
                            };
                            let Some(prior_text) = prior else {
                                let err_msg = json!({
                                    "type": "error",
                                    "stream_id": stream_val,
                                    "error": {
                                        "code": "previous_response_not_found",
                                        "message": format!("unknown previous_response_id {pid:?}")
                                    }
                                });
                                if socket.send(Message::Text(err_msg.to_string().into())).await.is_err() {
                                    break;
                                }
                                continue;
                            };
                            full_prompt.push_str(&prior_text);
                            full_prompt.push('\n');
                        }
                        if let Some(inst) = instructions {
                            full_prompt.push_str(&inst);
                            full_prompt.push('\n');
                        }
                        full_prompt.push_str(&extract_text_from_value(&input_val));

                        let cancel_flag = Arc::new(AtomicBool::new(false));
                        active_tasks.insert(
                            stream_key.clone(),
                            ActiveWsTask {
                                response_id: response_id.clone(),
                                cancel: Arc::clone(&cancel_flag),
                            },
                        );

                        let state_c = state.clone();
                        let tx_c = worker_tx.clone();
                        let sk_c = stream_key.clone();
                        let rid_c = response_id.clone();

                        tokio::spawn(async move {
                            let mut req_metrics = MetricsRequestGuard::start(&state_c.metrics);
                            let Ok((active, in_use_guard)) = state_c.supervisor.acquire_for_request().await else {
                                req_metrics.mark_error();
                                let err_json = json!({
                                    "type": "error",
                                    "stream_id": stream_val,
                                    "error": { "code": "model_unavailable", "message": "model unavailable" }
                                })
                                .to_string();
                                let _ = tx_c.send(WsWorkerMsg::Json(err_json)).await; // ignore: socket loop may already have closed.
                                let _ = tx_c.send(WsWorkerMsg::Finished { // ignore: socket loop may already have closed.
                                    stream_key: sk_c,
                                    response_id: rid_c,
                                    transcript: None,
                                }).await;
                                return;
                            };
                            ensure_disk_checkpoints_attached(&state_c, &active);

                            let model_name = req_model.unwrap_or_else(|| active.id.clone());
                            let created_json = json!({
                                "type": "response.created",
                                "stream_id": stream_val,
                                "response": {
                                    "id": rid_c,
                                    "object": "response",
                                    "status": "in_progress",
                                    "model": model_name,
                                }
                            })
                            .to_string();
                            if tx_c.send(WsWorkerMsg::Json(created_json)).await.is_err() {
                                return;
                            }

                            let starts_in_thinking =
                                prompt_opens_thinking(&full_prompt, &active.thinking_tags);
                            let prompt_tokens = {
                                let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
                                model.tokenizer().encode(&full_prompt, true)
                            };
                            let max_ctx = active.config.max_seq_len as usize;
                            let max_new = if prompt_tokens.len() >= max_ctx {
                                0
                            } else {
                                max_out.min((max_ctx - prompt_tokens.len()) as u32)
                            };

                            let tx_blocking = tx_c.clone();
                            let stream_val_c = stream_val.clone();
                            let rid_blocking = rid_c.clone();
                            let cancel_blocking = Arc::clone(&cancel_flag);
                            let res = tokio::task::spawn_blocking(move || {
                                let _hold = in_use_guard;
                                let cfg = GenerationRequestCfg {
                                    prompt_tokens: &prompt_tokens,
                                    max_new_tokens: max_new,
                                    temperature,
                                    sampling,
                                    stop_sequences: &[],
                                    schema_json: None,
                                    defer_schema_until_answer: false,
                                    loop_guard_enabled,
                                    thinking_budget,
                                    starts_in_thinking,
                                    cancel: Some(&cancel_blocking),
                                    ephemeral: false,
                                };
                                run_generation_sync(&active, &cfg, |piece| {
                                    let delta_msg = json!({
                                        "type": "response.output_text.delta",
                                        "stream_id": stream_val_c,
                                        "response_id": rid_blocking,
                                        "output_index": 0,
                                        "content_index": 0,
                                        "delta": piece,
                                    })
                                    .to_string();
                                    tx_blocking.blocking_send(WsWorkerMsg::Json(delta_msg)).is_ok()
                                })
                            })
                            .await;

                            match res {
                                Ok(Ok(outcome)) if outcome.stop_reason == StopReason::Cancelled => {
                                    record_outcome_metrics(&state_c.metrics, &outcome);
                                    let cancelled = json!({
                                        "type": "response.cancelled",
                                        "stream_id": stream_val,
                                        "response": {
                                            "id": rid_c,
                                            "object": "response",
                                            "status": "cancelled",
                                            "model": model_name,
                                        }
                                    })
                                    .to_string();
                                    let _ = tx_c.send(WsWorkerMsg::Json(cancelled)).await; // ignore: socket may close concurrently.
                                    let _ = tx_c.send(WsWorkerMsg::Finished { // ignore: socket may close concurrently.
                                        stream_key: sk_c,
                                        response_id: rid_c,
                                        transcript: None,
                                    }).await;
                                }
                                Ok(Ok(outcome)) => {
                                    record_outcome_metrics(&state_c.metrics, &outcome);
                                    let done_text = json!({
                                        "type": "response.output_text.done",
                                        "stream_id": stream_val,
                                        "response_id": rid_c,
                                        "output_index": 0,
                                        "content_index": 0,
                                        "text": outcome.text,
                                    })
                                    .to_string();
                                    let _ = tx_c.send(WsWorkerMsg::Json(done_text)).await; // ignore: socket may close during flush.

                                    let completed = json!({
                                        "type": "response.completed",
                                        "stream_id": stream_val,
                                        "response": {
                                            "id": rid_c,
                                            "object": "response",
                                            "status": "completed",
                                            "model": model_name,
                                            "output": [{
                                                "type": "message",
                                                "role": "assistant",
                                                "content": [{ "type": "output_text", "text": outcome.text }],
                                            }],
                                            "usage": {
                                                "input_tokens": outcome.prompt_tokens,
                                                "input_tokens_details": {
                                                    "cached_tokens": outcome.prefix_cached_tokens,
                                                },
                                                "output_tokens": outcome.completion_tokens,
                                                "output_tokens_details": {
                                                    "reasoning_tokens": 0,
                                                },
                                                "total_tokens": outcome.prompt_tokens + outcome.completion_tokens,
                                            }
                                        }
                                    })
                                    .to_string();
                                    let _ = tx_c.send(WsWorkerMsg::Json(completed)).await; // ignore: socket may close during flush.

                                    let transcript = format!("{full_prompt}\n{}", outcome.text);
                                    let _ = tx_c.send(WsWorkerMsg::Finished { // ignore: socket may close during flush.
                                        stream_key: sk_c,
                                        response_id: rid_c,
                                        transcript: Some(transcript),
                                    }).await;
                                }
                                _ => {
                                    req_metrics.mark_error();
                                    let err_json = json!({
                                        "type": "error",
                                        "stream_id": stream_val,
                                        "error": { "code": "generation_failed", "message": "response generation failed" }
                                    })
                                    .to_string();
                                    let _ = tx_c.send(WsWorkerMsg::Json(err_json)).await; // ignore: socket may already have closed.
                                    let _ = tx_c.send(WsWorkerMsg::Finished { // ignore: socket may already have closed.
                                        stream_key: sk_c,
                                        response_id: rid_c,
                                        transcript: None,
                                    }).await;
                                }
                            }
                        });
                    }
                }
            }
        }
    }

    for (_, task) in active_tasks {
        task.cancel.store(true, Ordering::Release);
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
struct ResponsesReasoningSpec {
    #[serde(default)]
    effort: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    encrypted_content: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    summary: Option<Value>,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct ResponsesTextSpec {
    #[serde(default)]
    format: Option<ChatResponseFormat>,
}

#[derive(Clone, Debug, Deserialize)]
struct ResponsesCreateRequest {
    model: Option<String>,
    #[serde(default)]
    input: Value,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    previous_response_id: Option<String>,
    #[serde(default)]
    max_output_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    dry_multiplier: Option<f32>,
    #[serde(default)]
    dry_base: Option<f32>,
    #[serde(default)]
    dry_allowed_length: Option<usize>,
    #[serde(default)]
    dry_count_multiplier: Option<f32>,
    #[serde(default)]
    dry_count_base: Option<f32>,
    #[serde(default)]
    dry_count_allowed: Option<usize>,
    #[serde(default)]
    dry_count_min_match: Option<usize>,
    #[serde(default)]
    dry_penalty_last_n: Option<usize>,
    #[serde(default)]
    xtc_probability: Option<f32>,
    #[serde(default)]
    xtc_threshold: Option<f32>,
    #[serde(default)]
    adaptive_target: Option<f32>,
    #[serde(default)]
    adaptive_decay: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    store: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    prompt_cache_key: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    cache_control: Option<Value>,
    #[serde(default)]
    #[allow(dead_code)]
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    reasoning: Option<ResponsesReasoningSpec>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    text: Option<ResponsesTextSpec>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    loop_guard: Option<bool>,
}

fn responses_input_to_chat_messages(
    prior: Option<Vec<ChatMessage>>,
    instructions: Option<&str>,
    input: &Value,
) -> Vec<ChatMessage> {
    let mut msgs = prior.unwrap_or_default();
    if let Some(inst) = instructions.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(first) = msgs.first_mut()
            && first.role.eq_ignore_ascii_case("system")
        {
            first.content = inst.to_string();
        } else {
            msgs.insert(0, ChatMessage::text("system", inst));
        }
    }
    match input {
        Value::String(s) => {
            if !s.is_empty() {
                msgs.push(ChatMessage::text("user", s.clone()));
            }
        }
        Value::Array(items) => {
            for item in items {
                let Some(obj) = item.as_object() else {
                    if let Some(s) = item.as_str()
                        && !s.is_empty()
                    {
                        msgs.push(ChatMessage::text("user", s));
                    }
                    continue;
                };
                match obj.get("type").and_then(Value::as_str) {
                    Some("function_call") | Some("custom_tool_call") => {
                        if let Some(name) = obj.get("name").and_then(Value::as_str)
                            && !name.trim().is_empty()
                        {
                            let id = obj
                                .get("call_id")
                                .or_else(|| obj.get("id"))
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .map(ToString::to_string);
                            let tc = ChatToolCall {
                                id,
                                name: name.to_string(),
                                arguments: parse_tool_arguments_value(
                                    obj.get("arguments").or_else(|| obj.get("input")),
                                ),
                            };
                            if let Some(last) = msgs.last_mut()
                                && last.role.eq_ignore_ascii_case("assistant")
                            {
                                last.tool_calls.push(tc);
                            } else {
                                msgs.push(ChatMessage {
                                    role: "assistant".to_string(),
                                    content: String::new(),
                                    reasoning_content: None,
                                    tool_calls: vec![tc],
                                    tool_call_id: None,
                                    name: None,
                                });
                            }
                        }
                    }
                    Some("function_call_output") | Some("custom_tool_call_output") => {
                        let call_id = obj
                            .get("call_id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(ToString::to_string);
                        let content = obj
                            .get("output")
                            .map(extract_text_from_value)
                            .unwrap_or_default();
                        msgs.push(ChatMessage {
                            role: "tool".to_string(),
                            content,
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id: call_id,
                            name: None,
                        });
                    }
                    Some("reasoning") => {
                        // Accept encrypted_content / summary items cleanly without emitting a fake user message.
                        let summary_text = obj
                            .get("summary")
                            .map(extract_text_from_value)
                            .unwrap_or_default();
                        if !summary_text.is_empty() {
                            if let Some(last) = msgs.last_mut()
                                && last.role.eq_ignore_ascii_case("assistant")
                            {
                                match last.reasoning_content.as_mut() {
                                    Some(existing) if !existing.is_empty() => {
                                        existing.push('\n');
                                        existing.push_str(&summary_text);
                                    }
                                    _ => last.reasoning_content = Some(summary_text),
                                }
                            } else {
                                msgs.push(ChatMessage {
                                    role: "assistant".to_string(),
                                    content: String::new(),
                                    reasoning_content: Some(summary_text),
                                    tool_calls: Vec::new(),
                                    tool_call_id: None,
                                    name: None,
                                });
                            }
                        }
                    }
                    _ => {
                        let role = obj
                            .get("role")
                            .and_then(Value::as_str)
                            .unwrap_or("user");
                        let content = obj
                            .get("content")
                            .map(extract_text_from_value)
                            .unwrap_or_default();
                        msgs.push(ChatMessage::text(role, content));
                    }
                }
            }
        }
        Value::Null => {}
        other => {
            let txt = extract_text_from_value(other);
            if !txt.is_empty() {
                msgs.push(ChatMessage::text("user", txt));
            }
        }
    }
    msgs
}

#[allow(clippy::too_many_arguments)]
fn build_responses_object(
    resp_id: &str,
    created_at: u64,
    model_name: &str,
    status: &str,
    reasoning: &str,
    text: &str,
    tool_calls: &[crate::tool_stream::ParsedToolCall],
    input_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    reasoning_tokens: usize,
) -> Value {
    let mut output = Vec::new();
    if !reasoning.is_empty() {
        output.push(json!({
            "id": format!("rs_{resp_id}"),
            "type": "reasoning",
            "status": status,
            "summary": [{ "type": "summary_text", "text": reasoning }],
        }));
    }
    if !text.is_empty() || (tool_calls.is_empty() && output.is_empty()) {
        output.push(json!({
            "id": format!("msg_{resp_id}"),
            "type": "message",
            "status": status,
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": text,
                "annotations": [],
            }],
        }));
    }
    for (idx, call) in tool_calls.iter().enumerate() {
        output.push(json!({
            "id": format!("fc_{resp_id}_{idx}"),
            "type": "function_call",
            "status": status,
            "call_id": call.id,
            "name": call.name,
            "arguments": call.arguments,
        }));
    }
    json!({
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "model": model_name,
        "output": output,
        "output_text": text,
        "usage": {
            "input_tokens": input_tokens,
            "input_tokens_details": {
                "cached_tokens": cached_tokens,
            },
            "output_tokens": output_tokens,
            "output_tokens_details": {
                "reasoning_tokens": reasoning_tokens,
            },
            "total_tokens": input_tokens + output_tokens,
        }
    })
}

async fn http_responses_get(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Response {
    let found = {
        let hist = state.responses.lock().unwrap_or_else(|p| p.into_inner());
        hist.get_http_object(&id)
    };
    match found {
        Some(obj) => (StatusCode::OK, Json(obj)).into_response(),
        None => json_error(
            StatusCode::NOT_FOUND,
            "not_found_error",
            format!("response {id:?} not found"),
        ),
    }
}

async fn http_responses_create(
    State(state): State<AppState>,
    Json(req): Json<ResponsesCreateRequest>,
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
    ensure_disk_checkpoints_attached(&state, &active);

    let prior_msgs = if let Some(pid) = req.previous_response_id.as_deref() {
        let found = {
            let hist = state.responses.lock().unwrap_or_else(|p| p.into_inner());
            hist.get_http_messages(pid).or_else(|| {
                hist.get(pid)
                    .map(|t| vec![ChatMessage::text("user", t.to_string())])
            })
        };
        let Some(msgs) = found else {
            req_metrics.mark_error();
            return json_error_with_code(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                Some("previous_response_not_found"),
                format!("unknown previous_response_id {pid:?}"),
            );
        };
        Some(msgs)
    } else {
        None
    };

    let tool_choice = match parse_tool_choice(req.tool_choice.as_ref(), false) {
        Ok(tc) => tc,
        Err(msg) => {
            req_metrics.mark_error();
            return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
    };

    let rf_schema = match extract_schema_json(req.text.as_ref().and_then(|t| t.format.as_ref())) {
        Ok(s) => s,
        Err(msg) => {
            req_metrics.mark_error();
            return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
    };

    let (effective_tools, tools_enabled, schema_json, defer_schema, tool_choice_forced) =
        match &tool_choice {
            ToolChoiceMode::None => (None, false, rf_schema, false, false),
            ToolChoiceMode::Auto => (
                req.tools.as_deref().filter(|t| !t.is_empty()),
                true,
                rf_schema,
                false,
                false,
            ),
            ToolChoiceMode::Required | ToolChoiceMode::Named(_) => {
                if rf_schema.is_some() {
                    req_metrics.mark_error();
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "cannot combine text.format schema with forced tool_choice".to_string(),
                    );
                }
                let Some(tools_slice) = req.tools.as_deref().filter(|t| !t.is_empty()) else {
                    req_metrics.mark_error();
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "tool_choice requires non-empty tools list".to_string(),
                    );
                };
                let forced_name = match &tool_choice {
                    ToolChoiceMode::Named(n) => Some(n.as_str()),
                    _ => None,
                };
                let Some(tc_schema) = build_tool_choice_schema(tools_slice, forced_name) else {
                    req_metrics.mark_error();
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "unable to build schema for requested tool_choice".to_string(),
                    );
                };
                (Some(tools_slice), true, Some(tc_schema), true, true)
            }
        };

    let reasoning_effort = map_openai_reasoning_effort(
        req.reasoning_effort
            .as_deref()
            .or_else(|| req.reasoning.as_ref().and_then(|r| r.effort.as_deref())),
    );
    let enable_thinking = req.enable_thinking.or_else(|| {
        reasoning_effort.map(|e| e != "off")
    });

    let raw_msgs = responses_input_to_chat_messages(
        prior_msgs,
        req.instructions.as_deref(),
        &req.input,
    );
    let chat_msgs = normalize_tool_history(&raw_msgs);
    let normalized_tools = effective_tools.map(normalize_tools_for_template);
    let prompt_str = render_chat_prompt(
        &active.chat_template,
        &chat_msgs,
        &ChatRenderOptions {
            tools: normalized_tools.as_deref(),
            enable_thinking,
            reasoning_effort,
            add_generation_prompt: true,
        },
    );
    let starts_in_thinking = prompt_opens_thinking(&prompt_str, &active.thinking_tags);
    let prompt_tokens = {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        model.tokenizer().encode(&prompt_str, true)
    };
    let max_ctx = active.config.max_seq_len as usize;
    if prompt_tokens.len() > max_ctx {
        req_metrics.mark_error();
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "prompt is too long: {} tokens > {max_ctx} maximum",
                prompt_tokens.len()
            ),
        );
    }

    let max_new = req
        .max_output_tokens
        .unwrap_or(DEFAULT_MAX_TOKENS)
        .min((max_ctx - prompt_tokens.len()) as u32);
    let temperature = req.temperature.unwrap_or(0.0);
    let sampling = SamplingOverrides {
        top_p: req.top_p,
        top_k: req.top_k,
        seed: req.seed,
        repetition_penalty: req.repetition_penalty,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        min_p: req.min_p,
        dry_multiplier: req.dry_multiplier,
        dry_base: req.dry_base,
        dry_allowed_length: req.dry_allowed_length,
        dry_count_multiplier: req.dry_count_multiplier,
        dry_count_base: req.dry_count_base,
        dry_count_allowed: req.dry_count_allowed,
        dry_count_min_match: req.dry_count_min_match,
        dry_penalty_last_n: req.dry_penalty_last_n,
        xtc_probability: req.xtc_probability,
        xtc_threshold: req.xtc_threshold,
        adaptive_target: req.adaptive_target,
        adaptive_decay: req.adaptive_decay,
    };
    let loop_guard_enabled = req.loop_guard.unwrap_or(state.config.default_loop_guard);
    let thinking_budget = req
        .thinking_budget
        .or_else(|| (enable_thinking == Some(false)).then_some(0))
        .or(state.config.default_thinking_budget);
    let stop_seqs: Vec<String> = stop_strings(active.template_family)
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let model_name = req.model.unwrap_or_else(|| active.id.clone());
    let resp_id = state.next_id("resp");
    let created_at = unix_timestamp();
    let should_store = req.store.unwrap_or(true);
    let tools_owned: Option<Vec<Value>> = effective_tools.map(|t| t.to_vec());
    let has_cc = req.cache_control.is_some() || value_has_cache_control(&req.input);
    let (cache_prio, cache_sess) =
        resolve_cache_priority(req.prompt_cache_key.as_deref(), has_cc, false);
    let cache_diag = record_and_diagnose_cache(&state, &active, &prompt_tokens, cache_prio, cache_sess);

    if req.stream.unwrap_or(false) {
        let pre_loop_header = (loop_guard_enabled && starts_in_thinking && thinking_budget == Some(0))
            .then_some(LoopEvent::ThinkingBudgetReached.as_str());
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let active_c = Arc::clone(&active);
        let model_c = model_name.clone();
        let id_c = resp_id.clone();
        let metrics_c = Arc::clone(&state.metrics);
        let responses_c = Arc::clone(&state.responses);
        let prompt_len = prompt_tokens.len();

        tokio::task::spawn_blocking(move || {
            let mut req_guard = req_metrics;
            let init_resp = json!({
                "id": id_c,
                "object": "response",
                "created_at": created_at,
                "status": "in_progress",
                "model": model_c,
                "output": [],
            });
            if !send_anthropic_event(
                &tx,
                "response.created",
                json!({ "type": "response.created", "response": init_resp }),
            ) {
                return;
            }
            if !send_anthropic_event(
                &tx,
                "response.in_progress",
                json!({ "type": "response.in_progress", "response": init_resp }),
            ) {
                return;
            }

            let mut feed = ToolFeed::new(
                &active_c,
                starts_in_thinking,
                tools_enabled,
                tool_choice_forced,
                tools_owned.as_deref(),
            );
            let mut reasoning = String::new();
            let mut text = String::new();
            let mut text_item_open = false;
            let mut text_output_index = 0usize;
            let mut next_output_index = 0usize;
            let mut active_call_idx: Option<(usize, String, String, String)> = None;
            let msg_item_id = format!("msg_{id_c}");

            let mut emit_evs = |evs: Vec<ToolStreamEvent>| -> bool {
                for ev in evs {
                    match ev {
                        ToolStreamEvent::ReasoningDelta(r) => {
                            reasoning.push_str(&r);
                            if !send_anthropic_event(
                                &tx,
                                "response.reasoning_summary_text.delta",
                                ResponsesReasoningDelta {
                                    kind: "response.reasoning_summary_text.delta",
                                    response_id: &id_c,
                                    delta: &r,
                                },
                            ) {
                                return false;
                            }
                        }
                        ToolStreamEvent::TextDelta(t) => {
                            if !text_item_open {
                                text_output_index = next_output_index;
                                next_output_index += 1;
                                text_item_open = true;
                                if !send_anthropic_event(
                                    &tx,
                                    "response.output_item.added",
                                    json!({
                                        "type": "response.output_item.added",
                                        "output_index": text_output_index,
                                        "item": {
                                            "id": msg_item_id,
                                            "type": "message",
                                            "status": "in_progress",
                                            "role": "assistant",
                                            "content": []
                                        }
                                    }),
                                ) {
                                    return false;
                                }
                                if !send_anthropic_event(
                                    &tx,
                                    "response.content_part.added",
                                    json!({
                                        "type": "response.content_part.added",
                                        "item_id": msg_item_id,
                                        "output_index": text_output_index,
                                        "content_index": 0,
                                        "part": { "type": "output_text", "text": "", "annotations": [] }
                                    }),
                                ) {
                                    return false;
                                }
                            }
                            text.push_str(&t);
                            if !send_anthropic_event(
                                &tx,
                                "response.output_text.delta",
                                ResponsesOutputTextDelta {
                                    kind: "response.output_text.delta",
                                    item_id: &msg_item_id,
                                    output_index: text_output_index,
                                    content_index: 0,
                                    delta: &t,
                                },
                            ) {
                                return false;
                            }
                        }
                        ToolStreamEvent::ToolCallStart { index, id, name } => {
                            let out_idx = next_output_index;
                            next_output_index += 1;
                            let fc_item_id = format!("fc_{id_c}_{index}");
                            active_call_idx = Some((out_idx, fc_item_id.clone(), id.clone(), name.clone()));
                            if !send_anthropic_event(
                                &tx,
                                "response.output_item.added",
                                json!({
                                    "type": "response.output_item.added",
                                    "output_index": out_idx,
                                    "item": {
                                        "id": fc_item_id,
                                        "type": "function_call",
                                        "status": "in_progress",
                                        "call_id": id,
                                        "name": name,
                                        "arguments": ""
                                    }
                                }),
                            ) {
                                return false;
                            }
                        }
                        ToolStreamEvent::ToolArgumentsDelta { delta, .. } => {
                            if let Some((out_idx, ref fc_item_id, _, _)) = active_call_idx
                                && !send_anthropic_event(
                                    &tx,
                                    "response.function_call_arguments.delta",
                                    ResponsesFnArgsDelta {
                                        kind: "response.function_call_arguments.delta",
                                        item_id: fc_item_id,
                                        output_index: out_idx,
                                        delta: &delta,
                                    },
                                )
                            {
                                return false;
                            }
                        }
                        ToolStreamEvent::ToolCallEnd { .. } => {
                            active_call_idx = None;
                        }
                        ToolStreamEvent::ToolCallError(err) => {
                            metrics_c
                                .tool_call_errors_total
                                .fetch_add(1, Ordering::Relaxed);
                            if !send_anthropic_event(
                                &tx,
                                "error",
                                json!({
                                    "type": "error",
                                    "error": {
                                        "type": "invalid_tool_call",
                                        "message": format!("tool call validation failed: {}", err.reason),
                                        "tool": err.name,
                                        "raw_arguments": err.raw_arguments,
                                    }
                                }),
                            ) {
                                return false;
                            }
                        }
                    }
                }
                true
            };

            let cfg = GenerationRequestCfg {
                prompt_tokens: &prompt_tokens,
                max_new_tokens: max_new,
                temperature,
                sampling,
                stop_sequences: &stop_seqs,
                schema_json: schema_json.as_deref(),
                defer_schema_until_answer: defer_schema,
                loop_guard_enabled,
                thinking_budget,
                starts_in_thinking,
                cancel: Some(cancel_worker.as_ref()),
                ephemeral: false,
            };
            let gen_res = run_generation_sync(&active_c, &cfg, |piece| emit_evs(feed.push_str(piece)));
            let (tail_evs, completed_calls, _tool_errors) = feed.finish();
            let _ = emit_evs(tail_evs); // ignore: client disconnect handled on terminal event.

            if text_item_open {
                let msg_item_id = format!("msg_{id_c}");
                let _ = send_anthropic_event( // ignore: client disconnect on terminal text.done event.
                    &tx,
                    "response.output_text.done",
                    json!({
                        "type": "response.output_text.done",
                        "item_id": msg_item_id,
                        "output_index": text_output_index,
                        "content_index": 0,
                        "text": text,
                    }),
                );
                let _ = send_anthropic_event( // ignore: client disconnect on terminal output_item.done event.
                    &tx,
                    "response.output_item.done",
                    json!({
                        "type": "response.output_item.done",
                        "output_index": text_output_index,
                        "item": {
                            "id": msg_item_id,
                            "type": "message",
                            "status": "completed",
                            "role": "assistant",
                            "content": [{ "type": "output_text", "text": text, "annotations": [] }]
                        }
                    }),
                );
            }
            for (idx, call) in completed_calls.iter().enumerate() {
                let fc_item_id = format!("fc_{id_c}_{idx}");
                let _ = send_anthropic_event( // ignore: client disconnect on terminal function_call_arguments.done event.
                    &tx,
                    "response.function_call_arguments.done",
                    json!({
                        "type": "response.function_call_arguments.done",
                        "item_id": fc_item_id,
                        "name": call.name,
                        "arguments": call.arguments,
                    }),
                );
                let _ = send_anthropic_event( // ignore: client disconnect on terminal function_call output_item.done event.
                    &tx,
                    "response.output_item.done",
                    json!({
                        "type": "response.output_item.done",
                        "item": {
                            "id": fc_item_id,
                            "type": "function_call",
                            "status": "completed",
                            "call_id": call.id,
                            "name": call.name,
                            "arguments": call.arguments,
                        }
                    }),
                );
            }

            let (status, out_toks, cached_toks, reasoning_toks) = match &gen_res {
                Ok(out) => {
                    record_outcome_metrics(&metrics_c, out);
                    let st = if out.stop_reason == StopReason::Length && completed_calls.is_empty() {
                        "incomplete"
                    } else {
                        "completed"
                    };
                    let r_toks =
                        count_reasoning_tokens(&active_c, &reasoning, out.completion_tokens);
                    (
                        st,
                        out.completion_tokens,
                        out.prefix_cached_tokens,
                        r_toks,
                    )
                }
                Err(_) => {
                    req_guard.mark_error();
                    ("failed", 0, 0, 0)
                }
            };
            let final_obj = build_responses_object(
                &id_c,
                created_at,
                &model_c,
                status,
                &reasoning,
                &text,
                &completed_calls,
                prompt_len,
                cached_toks,
                out_toks,
                reasoning_toks,
            );
            if should_store && status != "failed" {
                let mut updated = chat_msgs;
                updated.push(ChatMessage {
                    role: "assistant".to_string(),
                    content: text.clone(),
                    reasoning_content: (!reasoning.is_empty()).then_some(reasoning.clone()),
                    tool_calls: completed_calls
                        .iter()
                        .map(|c| ChatToolCall {
                            id: Some(c.id.clone()),
                            name: c.name.clone(),
                            arguments: parse_tool_arguments_value(Some(&Value::String(
                                c.arguments.clone(),
                            ))),
                        })
                        .collect(),
                    tool_call_id: None,
                    name: None,
                });
                let transcript = format!("{prompt_str}\n{text}");
                let mut hist = responses_c.lock().unwrap_or_else(|p| p.into_inner());
                hist.insert_http(id_c.clone(), transcript, updated, final_obj.clone());
            }
            let _ = send_anthropic_event( // ignore: client disconnect on terminal response.completed event.
                &tx,
                "response.completed",
                json!({ "type": "response.completed", "response": final_obj }),
            );
        });

        let body_stream = CountedBody::new(
            CancelStream::new(ReceiverStream::new(rx), cancel),
            in_use_guard,
        );
        let mut resp = Sse::new(body_stream)
            .keep_alive(KeepAlive::default())
            .into_response();
        attach_loop_event_header(&mut resp, pre_loop_header);
        attach_cache_diag_headers(&mut resp, &cache_diag);
        return resp;
    }

    let active_c = Arc::clone(&active);
    let gen_res = tokio::task::spawn_blocking(move || {
        let _hold = in_use_guard;
        let cfg = GenerationRequestCfg {
            prompt_tokens: &prompt_tokens,
            max_new_tokens: max_new,
            temperature,
            sampling,
            stop_sequences: &stop_seqs,
            schema_json: schema_json.as_deref(),
            defer_schema_until_answer: defer_schema,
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
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                err.to_string(),
            );
        }
    };
    record_outcome_metrics(&state.metrics, &outcome);

    let mut feed = ToolFeed::new(
        &active,
        starts_in_thinking,
        tools_enabled,
        tool_choice_forced,
        tools_owned.as_deref(),
    );
    let mut text = String::new();
    let mut reasoning = String::new();
    let head_evs = feed.push_str(&outcome.text);
    let (tail_evs, tool_calls, _tool_errors) = feed.finish();
    for ev in head_evs.into_iter().chain(tail_evs) {
        match ev {
            ToolStreamEvent::TextDelta(t) => text.push_str(&t),
            ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
            _ => {}
        }
    }
    let status = if outcome.stop_reason == StopReason::Length && tool_calls.is_empty() {
        "incomplete"
    } else {
        "completed"
    };
    let reasoning_toks = count_reasoning_tokens(&active, &reasoning, outcome.completion_tokens);
    let final_obj = build_responses_object(
        &resp_id,
        created_at,
        &model_name,
        status,
        &reasoning,
        &text,
        &tool_calls,
        outcome.prompt_tokens,
        outcome.prefix_cached_tokens,
        outcome.completion_tokens,
        reasoning_toks,
    );
    if should_store {
        let mut updated = chat_msgs;
        updated.push(ChatMessage {
            role: "assistant".to_string(),
            content: text.clone(),
            reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
            tool_calls: tool_calls
                .iter()
                .map(|c| ChatToolCall {
                    id: Some(c.id.clone()),
                    name: c.name.clone(),
                    arguments: parse_tool_arguments_value(Some(&Value::String(
                        c.arguments.clone(),
                    ))),
                })
                .collect(),
            tool_call_id: None,
            name: None,
        });
        let transcript = format!("{prompt_str}\n{text}");
        let mut hist = state.responses.lock().unwrap_or_else(|p| p.into_inner());
        hist.insert_http(resp_id, transcript, updated, final_obj.clone());
    }

    let mut resp = (StatusCode::OK, Json(final_obj)).into_response();
    attach_loop_event_header(&mut resp, outcome.loop_event_header);
    attach_cache_diag_headers(&mut resp, &cache_diag);
    resp
}

#[cfg(test)]
mod tests {
    use super::{
        SamplingOverrides, ServerMetrics, ToolCallError, push_openai_tool_events,
        tool_call_error_response,
    };
    use crate::tool_stream::{ToolStreamEmitter, ToolStreamEvent};
    use axum::http::StatusCode;
    use serde_json::{Value, json};
    use std::convert::Infallible;
    use std::sync::Arc;
    use std::sync::atomic::Ordering;
    use tokio::sync::mpsc;

    #[test]
    fn sampling_overrides_plumb_xtc_and_adaptive_p() {
        let ov = SamplingOverrides {
            xtc_probability: Some(0.4),
            xtc_threshold: Some(0.15),
            adaptive_target: Some(0.55),
            adaptive_decay: Some(0.88),
            ..SamplingOverrides::default()
        };
        let params = ov.into_params(0.7);
        assert_eq!(params.temperature, 0.7);
        assert_eq!(params.xtc_probability, 0.4);
        assert_eq!(params.xtc_threshold, 0.15);
        assert_eq!(params.adaptive_target, 0.55);
        assert_eq!(params.adaptive_decay, 0.88);
    }

    #[tokio::test]
    async fn tool_call_errors_emit_422_and_sse_error_event() {
        let mut em = ToolStreamEmitter::new();
        em.set_tools_enabled(true);
        em.set_tool_schemas(&[json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": { "path": { "type": "string" } }
                }
            }
        })]);
        let mut evs = em.push_str(
            "<tool_call><function=unknown_fn><parameter=x>1</parameter></function></tool_call>",
        );
        evs.extend(em.finish());
        let (calls, errors) = em.into_results();
        assert!(calls.is_empty());
        assert_eq!(errors.len(), 1);

        // Non-streaming HTTP 422 response checks for both OpenAI and Anthropic payloads.
        let oai_resp = tool_call_error_response(&errors, false);
        assert_eq!(oai_resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let oai_bytes = axum::body::to_bytes(oai_resp.into_body(), 16 * 1024)
            .await
            .unwrap();
        let oai_json: Value = serde_json::from_slice(&oai_bytes).unwrap();
        assert_eq!(oai_json["error"]["type"], "invalid_tool_call");
        assert_eq!(oai_json["error"]["errors"][0]["name"], "unknown_fn");

        let ant_resp = tool_call_error_response(&errors, true);
        assert_eq!(ant_resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let ant_bytes = axum::body::to_bytes(ant_resp.into_body(), 16 * 1024)
            .await
            .unwrap();
        let ant_json: Value = serde_json::from_slice(&ant_bytes).unwrap();
        assert_eq!(ant_json["type"], "error");
        assert_eq!(ant_json["error"]["type"], "invalid_tool_call");

        // Streaming SSE error check.
        let (tx, mut rx) = mpsc::channel::<Result<axum::response::sse::Event, Infallible>>(8);
        let metrics = Arc::new(ServerMetrics::new());
        let tx_bg = tx.clone();
        let metrics_bg = Arc::clone(&metrics);
        let sse_evs = vec![ToolStreamEvent::ToolCallError(ToolCallError {
            name: Some("unknown_fn".to_string()),
            raw_arguments: String::new(),
            reason: "unknown tool".to_string(),
        })];
        let (ok, saw_error) = tokio::task::spawn_blocking(move || {
            let mut saw_error = false;
            let ok = push_openai_tool_events(
                sse_evs,
                "chat_1",
                1,
                "m1",
                &tx_bg,
                &metrics_bg,
                &mut saw_error,
            );
            (ok, saw_error)
        })
        .await
        .unwrap();
        assert!(ok);
        assert!(saw_error);
        assert_eq!(metrics.tool_call_errors_total.load(Ordering::Relaxed), 1);
        let ev = rx.recv().await.expect("sse event").unwrap();
        let debug_str = format!("{ev:?}");
        assert!(debug_str.contains("invalid_tool_call"), "{debug_str}");
    }
}

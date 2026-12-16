use axum::http::header::{
    ACCESS_CONTROL_ALLOW_HEADERS, ACCESS_CONTROL_ALLOW_METHODS, ACCESS_CONTROL_ALLOW_ORIGIN,
    ACCESS_CONTROL_MAX_AGE, AUTHORIZATION, HeaderMap, HeaderName, HeaderValue, VARY,
};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

const X_API_KEY_HEADER: HeaderName = HeaderName::from_static("x-api-key");

#[derive(Debug, Default)]
pub struct ServerMetrics {
    pub requests_total: AtomicU64,
    pub requests_errors: AtomicU64,
    pub active_requests: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub completion_tokens_total: AtomicU64,
    pub ttft_ms_sum_x1000: AtomicU64,
    pub ttft_observations: AtomicU64,
    pub speculative_drafted_total: AtomicU64,
    pub speculative_accepted_total: AtomicU64,
    pub loop_thinking_broken_total: AtomicU64,
    pub loop_thinking_budget_total: AtomicU64,
    pub loop_repetition_stop_total: AtomicU64,
    pub turn_cache_hits_total: AtomicU64,
    pub turn_cache_misses_total: AtomicU64,
    pub ephemeral_requests_total: AtomicU64,
    pub prefill_cancelled_total: AtomicU64,
    pub prefill_partial_saved_tokens_total: AtomicU64,
    pub tool_call_errors_total: AtomicU64,
    pub disk_checkpoint_hits_total: AtomicU64,
    pub disk_checkpoint_spills_total: AtomicU64,
}

impl ServerMetrics {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn observe_ttft_ms(&self, ttft_ms: f64) {
        if ttft_ms.is_finite() && ttft_ms >= 0.0 {
            let scaled = (ttft_ms * 1000.0).round() as u64;
            self.ttft_ms_sum_x1000.fetch_add(scaled, Ordering::Relaxed);
            self.ttft_observations.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn render_prometheus(
        &self,
        active_slots: usize,
        max_slots: usize,
        model_loaded: bool,
    ) -> String {
        let mut out = String::with_capacity(2048);
        let reqs = self.requests_total.load(Ordering::Relaxed);
        let errs = self.requests_errors.load(Ordering::Relaxed);
        let active = self.active_requests.load(Ordering::Relaxed);
        let prompt_toks = self.prompt_tokens_total.load(Ordering::Relaxed);
        let comp_toks = self.completion_tokens_total.load(Ordering::Relaxed);
        let ttft_sum = self.ttft_ms_sum_x1000.load(Ordering::Relaxed) as f64 / 1000.0;
        let ttft_cnt = self.ttft_observations.load(Ordering::Relaxed);
        let drafted = self.speculative_drafted_total.load(Ordering::Relaxed);
        let accepted = self.speculative_accepted_total.load(Ordering::Relaxed);
        let think_broken = self.loop_thinking_broken_total.load(Ordering::Relaxed);
        let think_budget = self.loop_thinking_budget_total.load(Ordering::Relaxed);
        let rep_stop = self.loop_repetition_stop_total.load(Ordering::Relaxed);
        let turn_hits = self.turn_cache_hits_total.load(Ordering::Relaxed);
        let turn_misses = self.turn_cache_misses_total.load(Ordering::Relaxed);
        let ephemeral_reqs = self.ephemeral_requests_total.load(Ordering::Relaxed);
        let prefill_cancelled = self.prefill_cancelled_total.load(Ordering::Relaxed);
        let prefill_saved = self
            .prefill_partial_saved_tokens_total
            .load(Ordering::Relaxed);
        let tool_errors = self.tool_call_errors_total.load(Ordering::Relaxed);
        let disk_hits = self.disk_checkpoint_hits_total.load(Ordering::Relaxed);
        let disk_spills = self.disk_checkpoint_spills_total.load(Ordering::Relaxed);
        let loaded = usize::from(model_loaded);

        // ignore: fmt::Write for String is infallible.
        let _ = writeln!(
            out,
            "# HELP danlu_requests_total Total inference requests handled.\n\
             # TYPE danlu_requests_total counter\n\
             danlu_requests_total {reqs}\n\
             # HELP danlu_requests_errors_total Total failed inference requests.\n\
             # TYPE danlu_requests_errors_total counter\n\
             danlu_requests_errors_total {errs}\n\
             # HELP danlu_active_requests In-flight HTTP and WebSocket requests.\n\
             # TYPE danlu_active_requests gauge\n\
             danlu_active_requests {active}\n\
             # HELP danlu_prompt_tokens_total Cumulative prompt tokens processed.\n\
             # TYPE danlu_prompt_tokens_total counter\n\
             danlu_prompt_tokens_total {prompt_toks}\n\
             # HELP danlu_completion_tokens_total Cumulative completion tokens generated.\n\
             # TYPE danlu_completion_tokens_total counter\n\
             danlu_completion_tokens_total {comp_toks}\n\
             # HELP danlu_ttft_ms_sum Cumulative time-to-first-token in milliseconds.\n\
             # TYPE danlu_ttft_ms_sum counter\n\
             danlu_ttft_ms_sum {ttft_sum:.3}\n\
             # HELP danlu_ttft_ms_count Number of TTFT observations recorded.\n\
             # TYPE danlu_ttft_ms_count counter\n\
             danlu_ttft_ms_count {ttft_cnt}\n\
             # HELP danlu_speculative_drafted_total Cumulative drafted speculative tokens.\n\
             # TYPE danlu_speculative_drafted_total counter\n\
             danlu_speculative_drafted_total {drafted}\n\
             # HELP danlu_speculative_accepted_total Cumulative accepted speculative tokens.\n\
             # TYPE danlu_speculative_accepted_total counter\n\
             danlu_speculative_accepted_total {accepted}\n\
             # HELP danlu_loop_thinking_broken_total Thinking loops closed by LoopGuard.\n\
             # TYPE danlu_loop_thinking_broken_total counter\n\
             danlu_loop_thinking_broken_total {think_broken}\n\
             # HELP danlu_loop_thinking_budget_total Thinking blocks capped by token budget.\n\
             # TYPE danlu_loop_thinking_budget_total counter\n\
             danlu_loop_thinking_budget_total {think_budget}\n\
             # HELP danlu_loop_repetition_stop_total Generations stopped by output repetition guard.\n\
             # TYPE danlu_loop_repetition_stop_total counter\n\
             danlu_loop_repetition_stop_total {rep_stop}\n\
             # HELP danlu_turn_cache_hits_total Multi-turn exact token cache hits.\n\
             # TYPE danlu_turn_cache_hits_total counter\n\
             danlu_turn_cache_hits_total {turn_hits}\n\
             # HELP danlu_turn_cache_misses_total Multi-turn exact token cache misses.\n\
             # TYPE danlu_turn_cache_misses_total counter\n\
             danlu_turn_cache_misses_total {turn_misses}\n\
             # HELP danlu_ephemeral_requests_total Side requests isolated with Ephemeral priority.\n\
             # TYPE danlu_ephemeral_requests_total counter\n\
             danlu_ephemeral_requests_total {ephemeral_reqs}\n\
             # HELP danlu_prefill_cancelled_total Requests cancelled during chunked prefill.\n\
             # TYPE danlu_prefill_cancelled_total counter\n\
             danlu_prefill_cancelled_total {prefill_cancelled}\n\
             # HELP danlu_prefill_partial_saved_tokens_total Aligned prefix tokens committed before prefill cancellation.\n\
             # TYPE danlu_prefill_partial_saved_tokens_total counter\n\
             danlu_prefill_partial_saved_tokens_total {prefill_saved}\n\
             # HELP danlu_tool_call_errors_total Tool calls rejected due to schema or syntax failure.\n\
             # TYPE danlu_tool_call_errors_total counter\n\
             danlu_tool_call_errors_total {tool_errors}\n\
             # HELP danlu_disk_checkpoint_hits_total Context restores served from disk checkpoints.\n\
             # TYPE danlu_disk_checkpoint_hits_total counter\n\
             danlu_disk_checkpoint_hits_total {disk_hits}\n\
             # HELP danlu_disk_checkpoint_spills_total Evicted contexts persisted to disk checkpoints.\n\
             # TYPE danlu_disk_checkpoint_spills_total counter\n\
             danlu_disk_checkpoint_spills_total {disk_spills}\n\
             # HELP danlu_active_slots Currently occupied KV cache sequence slots.\n\
             # TYPE danlu_active_slots gauge\n\
             danlu_active_slots {active_slots}\n\
             # HELP danlu_max_slots Configured maximum concurrent sequence slots.\n\
             # TYPE danlu_max_slots gauge\n\
             danlu_max_slots {max_slots}\n\
             # HELP danlu_model_loaded Whether a model is currently loaded (1 or 0).\n\
             # TYPE danlu_model_loaded gauge\n\
             danlu_model_loaded {loaded}"
        );
        out
    }
}

pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let max_len = a.len().max(b.len());
    let mut diff = a.len() ^ b.len();
    for i in 0..max_len {
        let ba = a.get(i).copied().unwrap_or(0);
        let bb = b.get(i).copied().unwrap_or(0);
        diff |= (ba ^ bb) as usize;
    }
    std::hint::black_box(diff) == 0
}

pub fn check_api_key(headers: &HeaderMap, expected: &str) -> bool {
    if expected.is_empty() {
        return false;
    }
    let exp_bytes = expected.as_bytes();

    for val in headers.get_all(AUTHORIZATION) {
        if let Ok(raw) = val.to_str() {
            let trimmed = raw.trim();
            if trimmed.len() >= 7
                && trimmed.as_bytes()[..6].eq_ignore_ascii_case(b"bearer")
                && trimmed.as_bytes()[6].is_ascii_whitespace()
            {
                let token = trimmed[7..].trim();
                if constant_time_eq(token.as_bytes(), exp_bytes) {
                    return true;
                }
            }
        }
    }

    for val in headers.get_all(X_API_KEY_HEADER) {
        if let Ok(raw) = val.to_str()
            && constant_time_eq(raw.trim().as_bytes(), exp_bytes)
        {
            return true;
        }
    }

    false
}

pub fn apply_cors_headers(
    req_origin: Option<&str>,
    allowed_origins: &[String],
    out: &mut HeaderMap,
) {
    if allowed_origins.is_empty() {
        return;
    }

    let allow_val = if allowed_origins.iter().any(|o| o.trim() == "*") {
        Some(HeaderValue::from_static("*"))
    } else if let Some(origin) = req_origin
        && allowed_origins
            .iter()
            .any(|o| o.trim().eq_ignore_ascii_case(origin))
        && let Ok(hv) = HeaderValue::from_str(origin)
    {
        out.append(VARY, HeaderValue::from_static("Origin"));
        Some(hv)
    } else {
        None
    };

    if let Some(origin_hv) = allow_val {
        out.insert(ACCESS_CONTROL_ALLOW_ORIGIN, origin_hv);
        out.insert(
            ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, OPTIONS"),
        );
        out.insert(
            ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static(
                "Authorization, Content-Type, X-API-Key, anthropic-version",
            ),
        );
        out.insert(ACCESS_CONTROL_MAX_AGE, HeaderValue::from_static("86400"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prometheus_renders_all_counters_and_gauges() {
        let m = ServerMetrics::new();
        m.requests_total.store(12, Ordering::Relaxed);
        m.requests_errors.store(1, Ordering::Relaxed);
        m.active_requests.store(2, Ordering::Relaxed);
        m.prompt_tokens_total.store(300, Ordering::Relaxed);
        m.completion_tokens_total.store(150, Ordering::Relaxed);
        m.observe_ttft_ms(12.5);
        m.observe_ttft_ms(7.5);
        m.speculative_drafted_total.store(40, Ordering::Relaxed);
        m.speculative_accepted_total.store(32, Ordering::Relaxed);
        m.loop_thinking_broken_total.store(3, Ordering::Relaxed);
        m.loop_thinking_budget_total.store(4, Ordering::Relaxed);
        m.loop_repetition_stop_total.store(5, Ordering::Relaxed);
        m.turn_cache_hits_total.store(6, Ordering::Relaxed);
        m.turn_cache_misses_total.store(7, Ordering::Relaxed);
        m.ephemeral_requests_total.store(8, Ordering::Relaxed);
        m.prefill_cancelled_total.store(9, Ordering::Relaxed);
        m.prefill_partial_saved_tokens_total
            .store(1024, Ordering::Relaxed);
        m.tool_call_errors_total.store(2, Ordering::Relaxed);
        m.disk_checkpoint_hits_total.store(10, Ordering::Relaxed);
        m.disk_checkpoint_spills_total.store(11, Ordering::Relaxed);

        let text = m.render_prometheus(2, 8, true);
        assert!(text.contains("danlu_requests_total 12\n"));
        assert!(text.contains("danlu_requests_errors_total 1\n"));
        assert!(text.contains("danlu_active_requests 2\n"));
        assert!(text.contains("danlu_prompt_tokens_total 300\n"));
        assert!(text.contains("danlu_completion_tokens_total 150\n"));
        assert!(text.contains("danlu_ttft_ms_sum 20.000\n"));
        assert!(text.contains("danlu_ttft_ms_count 2\n"));
        assert!(text.contains("danlu_speculative_drafted_total 40\n"));
        assert!(text.contains("danlu_speculative_accepted_total 32\n"));
        assert!(text.contains("danlu_loop_thinking_broken_total 3\n"));
        assert!(text.contains("danlu_loop_thinking_budget_total 4\n"));
        assert!(text.contains("danlu_loop_repetition_stop_total 5\n"));
        assert!(text.contains("danlu_turn_cache_hits_total 6\n"));
        assert!(text.contains("danlu_turn_cache_misses_total 7\n"));
        assert!(text.contains("danlu_ephemeral_requests_total 8\n"));
        assert!(text.contains("danlu_prefill_cancelled_total 9\n"));
        assert!(text.contains("danlu_prefill_partial_saved_tokens_total 1024\n"));
        assert!(text.contains("danlu_tool_call_errors_total 2\n"));
        assert!(text.contains("danlu_disk_checkpoint_hits_total 10\n"));
        assert!(text.contains("danlu_disk_checkpoint_spills_total 11\n"));
        assert!(text.contains("danlu_active_slots 2\n"));
        assert!(text.contains("danlu_max_slots 8\n"));
        assert!(text.contains("danlu_model_loaded 1\n"));
    }

    #[test]
    fn constant_time_eq_handles_equal_diff_and_lengths() {
        assert!(constant_time_eq(b"danlu-key-1", b"danlu-key-1"));
        assert!(constant_time_eq(b"", b""));
        assert!(!constant_time_eq(b"danlu-key-1", b"danlu-key-2"));
        assert!(!constant_time_eq(b"short", b"shorter"));
        assert!(!constant_time_eq(b"shorter", b"short"));
    }

    #[test]
    fn check_api_key_supports_bearer_and_x_api_key() {
        let mut h = HeaderMap::new();
        assert!(!check_api_key(&h, ""));
        assert!(!check_api_key(&h, "sk-local-42"));

        h.insert(AUTHORIZATION, HeaderValue::from_static("Bearer sk-local-42"));
        assert!(check_api_key(&h, "sk-local-42"));
        assert!(!check_api_key(&h, "sk-wrong"));

        let mut h_lower = HeaderMap::new();
        h_lower.insert(AUTHORIZATION, HeaderValue::from_static("bearer  sk-local-42 "));
        assert!(check_api_key(&h_lower, "sk-local-42"));

        let mut h_anth = HeaderMap::new();
        h_anth.insert(X_API_KEY_HEADER, HeaderValue::from_static("sk-local-42"));
        assert!(check_api_key(&h_anth, "sk-local-42"));
        assert!(!check_api_key(&h_anth, "other"));
    }

    #[test]
    fn apply_cors_headers_wildcard_exact_and_rejected() {
        let mut out = HeaderMap::new();
        apply_cors_headers(Some("https://ui.local"), &[], &mut out);
        assert!(out.is_empty());

        apply_cors_headers(Some("https://ui.local"), &["*".to_string()], &mut out);
        assert_eq!(out.get(ACCESS_CONTROL_ALLOW_ORIGIN).unwrap(), "*");
        assert!(out.get(ACCESS_CONTROL_ALLOW_METHODS).is_some());
        assert!(out.get(ACCESS_CONTROL_ALLOW_HEADERS).is_some());

        let mut out_specific = HeaderMap::new();
        let allowed = vec!["https://studio.example.com".to_string()];
        apply_cors_headers(Some("https://evil.example.com"), &allowed, &mut out_specific);
        assert!(out_specific.get(ACCESS_CONTROL_ALLOW_ORIGIN).is_none());

        apply_cors_headers(Some("https://studio.example.com"), &allowed, &mut out_specific);
        assert_eq!(
            out_specific.get(ACCESS_CONTROL_ALLOW_ORIGIN).unwrap(),
            "https://studio.example.com"
        );
        assert_eq!(out_specific.get(VARY).unwrap(), "Origin");
    }
}

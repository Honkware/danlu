use athanor_quant::Tokenizer;
use std::collections::VecDeque;

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct ThinkingTags {
    pub open_text: String,
    pub close_text: String,
    pub open_tokens: Vec<u32>,
    pub close_tokens: Vec<u32>,
}

fn resolve_tag_tokens(tokenizer: &Tokenizer, tag: &str) -> Vec<u32> {
    if tag.is_empty() {
        return Vec::new();
    }
    let encoded = tokenizer.encode(tag, false);
    if encoded.len() == 1 {
        return encoded;
    }
    let target = tag.as_bytes();
    for id in 0..tokenizer.vocab_size() {
        if tokenizer.token_bytes(id as u32) == Some(target) {
            return vec![id as u32];
        }
    }
    encoded
}

pub fn detect_thinking_tags(
    tokenizer: &Tokenizer,
    chat_template: Option<&str>,
    custom_open: Option<&str>,
    custom_close: Option<&str>,
) -> ThinkingTags {
    const CANDIDATES: [(&str, &str); 3] = [
        ("<think>", "</think>"),
        ("<thought>", "</thought>"),
        ("<|thought|>", "<|/thought|>"),
    ];

    if custom_open.is_some() || custom_close.is_some() {
        let fallback_pair = CANDIDATES[0];
        let open_text = custom_open
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_pair.0)
            .to_string();
        let close_text = custom_close
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_pair.1)
            .to_string();
        let open_tokens = resolve_tag_tokens(tokenizer, &open_text);
        let close_tokens = resolve_tag_tokens(tokenizer, &close_text);
        return ThinkingTags {
            open_text,
            close_text,
            open_tokens,
            close_tokens,
        };
    }

    let mut resolved: Vec<(bool, bool, ThinkingTags)> = Vec::with_capacity(CANDIDATES.len());
    for &(open, close) in &CANDIDATES {
        let in_template =
            chat_template.is_some_and(|tpl| tpl.contains(open) || tpl.contains(close));
        let open_tokens = resolve_tag_tokens(tokenizer, open);
        let close_tokens = resolve_tag_tokens(tokenizer, close);
        let single_tok = open_tokens.len() == 1 && close_tokens.len() == 1;
        resolved.push((
            in_template,
            single_tok,
            ThinkingTags {
                open_text: open.to_string(),
                close_text: close.to_string(),
                open_tokens,
                close_tokens,
            },
        ));
    }

    if let Some((_, _, tags)) = resolved
        .iter()
        .find(|(in_tpl, single, _)| *in_tpl && *single)
    {
        return tags.clone();
    }
    if let Some((_, _, tags)) = resolved.iter().find(|(in_tpl, _, _)| *in_tpl) {
        return tags.clone();
    }
    if let Some((_, _, tags)) = resolved.iter().find(|(_, single, _)| *single) {
        return tags.clone();
    }
    resolved.into_iter().next().map(|(_, _, t)| t).unwrap_or_default()
}

pub fn prompt_opens_thinking(prompt_text: &str, tags: &ThinkingTags) -> bool {
    if tags.open_text.is_empty() {
        return false;
    }
    let mut pos = 0usize;
    let mut is_open = false;
    while pos < prompt_text.len() {
        let next_close = if tags.close_text.is_empty() {
            None
        } else {
            prompt_text[pos..].find(&tags.close_text).map(|d| pos + d)
        };
        let next_open = prompt_text[pos..].find(&tags.open_text).map(|d| pos + d);
        match (next_open, next_close) {
            (None, None) => break,
            (Some(o), None) => {
                is_open = true;
                pos = o + tags.open_text.len();
            }
            (None, Some(c)) => {
                is_open = false;
                pos = c + tags.close_text.len();
            }
            (Some(o), Some(c)) => {
                if c < o || (c == o && tags.close_text.len() >= tags.open_text.len()) {
                    is_open = false;
                    pos = c + tags.close_text.len();
                } else {
                    is_open = true;
                    pos = o + tags.open_text.len();
                }
            }
        }
    }
    is_open
}

#[derive(Clone, Debug, PartialEq)]
pub struct LoopGuardConfig {
    pub enabled: bool,
    pub thinking_cycle_min_pattern: usize,
    pub thinking_cycle_max_pattern: usize,
    pub thinking_cycle_min_count: usize,
    pub output_cycle_min_pattern: usize,
    pub output_cycle_max_pattern: usize,
    pub output_cycle_min_count: usize,
    pub check_interval: usize,
    pub ramp_steps: usize,
    pub ramp_base_bias: f64,
    pub thinking_budget: Option<usize>,
    pub thinking_novelty_enabled: bool,
    pub thinking_novelty_min_tokens: usize,
    pub thinking_novelty_window: usize,
    pub thinking_novelty_bias_threshold: f64,
    pub thinking_novelty_force_threshold: f64,
    pub thinking_novelty_sustain_steps: usize,
}

impl Default for LoopGuardConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            thinking_cycle_min_pattern: 4,
            thinking_cycle_max_pattern: 64,
            thinking_cycle_min_count: 4,
            output_cycle_min_pattern: 8,
            output_cycle_max_pattern: 128,
            output_cycle_min_count: 5,
            check_interval: 4,
            ramp_steps: 6,
            ramp_base_bias: 2.0,
            thinking_budget: None,
            thinking_novelty_enabled: true,
            thinking_novelty_min_tokens: 64,
            thinking_novelty_window: 64,
            thinking_novelty_bias_threshold: 0.42,
            thinking_novelty_force_threshold: 0.30,
            thinking_novelty_sustain_steps: 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopEvent {
    ThinkingLoopBroken,
    ThinkingBudgetReached,
    RepetitionDetected,
}

impl LoopEvent {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ThinkingLoopBroken => "thinking_loop_broken",
            Self::ThinkingBudgetReached => "thinking_budget_reached",
            Self::RepetitionDetected => "repetition_detected",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GuardAction {
    Continue,
    BiasToken { token: u32, bias: f64 },
    ForceToken(u32),
    StopRepetition,
}

const MAX_REWIND_DEPTH: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RewindBufPush {
    None,
    Thinking,
    Output,
}

#[derive(Clone, Debug)]
struct RewindEntry {
    in_thinking: bool,
    thinking_tokens: usize,
    thinking_steps_since_check: usize,
    output_steps_since_check: usize,
    close_ramp_step: Option<usize>,
    stopped: bool,
    events_len: usize,
    next_action: GuardAction,
    low_novelty_streak: usize,
    collapsed_novelty_streak: usize,
    pushed_to: RewindBufPush,
    forced_queue: VecDeque<u32>,
    tag_token_tail: Vec<u32>,
    tag_text_tail: String,
    saved_thinking_buf: Option<Vec<u32>>,
    saved_output_buf: Option<Vec<u32>>,
}

pub struct LoopGuard {
    cfg: LoopGuardConfig,
    tags: ThinkingTags,
    in_thinking: bool,
    thinking_tokens: usize,
    thinking_buf: Vec<u32>,
    output_buf: Vec<u32>,
    thinking_steps_since_check: usize,
    output_steps_since_check: usize,
    tag_token_tail: Vec<u32>,
    tag_text_tail: String,
    close_ramp_step: Option<usize>,
    forced_queue: VecDeque<u32>,
    stopped: bool,
    events: Vec<LoopEvent>,
    next_action: GuardAction,
    low_novelty_streak: usize,
    collapsed_novelty_streak: usize,
    rewind_log: VecDeque<RewindEntry>,
}

// Rolling bigram novelty ratio (unique_bigrams / window_bigrams) over the last `window` tokens.
fn rolling_bigram_novelty(tokens: &[u32], window: usize) -> Option<f64> {
    if window < 2 || tokens.len() < window {
        return None;
    }
    let slice = &tokens[tokens.len() - window..];
    let n_bigrams = window - 1;
    let mut stack_buf = [0u64; 256];
    let mut heap_buf = Vec::new();
    let bigrams: &mut [u64] = if n_bigrams <= stack_buf.len() {
        &mut stack_buf[..n_bigrams]
    } else {
        heap_buf.resize(n_bigrams, 0);
        &mut heap_buf
    };
    for i in 0..n_bigrams {
        bigrams[i] = ((slice[i] as u64) << 32) | (slice[i + 1] as u64);
    }
    bigrams.sort_unstable();
    let mut unique = 1usize;
    for i in 1..n_bigrams {
        if bigrams[i] != bigrams[i - 1] {
            unique += 1;
        }
    }
    Some(unique as f64 / n_bigrams as f64)
}

// Reversed Z-algorithm detects any suffix period p in [min_pattern, max_pattern] repeating >= min_count times in O(W).
fn detect_tail_cycle(
    tokens: &[u32],
    min_pattern: usize,
    max_pattern: usize,
    min_count: usize,
) -> Option<usize> {
    let min_p = min_pattern.max(1);
    let min_c = min_count.max(2);
    if max_pattern < min_p || tokens.len() < min_p.saturating_mul(min_c) {
        return None;
    }
    let eff_max_p = max_pattern.min(tokens.len() / min_c);
    if eff_max_p < min_p {
        return None;
    }
    let win_len = eff_max_p * min_c;
    let win = &tokens[tokens.len() - win_len..];
    let last = win[win_len - 1];
    if !(min_p..=eff_max_p).any(|p| win[win_len - 1 - p] == last) {
        return None;
    }

    let mut z_stack = [0usize; 1024];
    let mut z_heap = Vec::new();
    let z: &mut [usize] = if win_len <= 1024 {
        &mut z_stack[..win_len]
    } else {
        z_heap.resize(win_len, 0);
        &mut z_heap
    };

    let mut l = 0usize;
    let mut r = 0usize;
    for idx in 1..win_len {
        let mut zi = if idx <= r {
            (r - idx + 1).min(z[idx - l])
        } else {
            0
        };
        while idx + zi < win_len && win[win_len - 1 - zi] == win[win_len - 1 - (idx + zi)] {
            zi += 1;
        }
        z[idx] = zi;
        if idx + zi > r + 1 {
            l = idx;
            r = idx + zi - 1;
        }
    }

    (min_p..=eff_max_p).find(|&p| z[p] >= p * (min_c - 1))
}

impl LoopGuard {
    pub fn new(cfg: LoopGuardConfig, tags: ThinkingTags, starts_in_thinking: bool) -> Self {
        let mut guard = Self {
            cfg,
            tags,
            in_thinking: starts_in_thinking,
            thinking_tokens: 0,
            thinking_buf: Vec::new(),
            output_buf: Vec::new(),
            thinking_steps_since_check: 0,
            output_steps_since_check: 0,
            tag_token_tail: Vec::new(),
            tag_text_tail: String::new(),
            close_ramp_step: None,
            forced_queue: VecDeque::new(),
            stopped: false,
            events: Vec::new(),
            next_action: GuardAction::Continue,
            low_novelty_streak: 0,
            collapsed_novelty_streak: 0,
            rewind_log: VecDeque::new(),
        };
        if guard.cfg.enabled && guard.in_thinking && guard.cfg.thinking_budget == Some(0) {
            guard.record_event(LoopEvent::ThinkingBudgetReached);
            guard.begin_close_intervention();
        }
        guard
    }

    pub fn next_action(&self) -> GuardAction {
        self.next_action
    }

    pub fn events(&self) -> &[LoopEvent] {
        &self.events
    }

    pub fn primary_event_header(&self) -> Option<&'static str> {
        if self.events.contains(&LoopEvent::RepetitionDetected) {
            Some(LoopEvent::RepetitionDetected.as_str())
        } else if self.events.contains(&LoopEvent::ThinkingLoopBroken) {
            Some(LoopEvent::ThinkingLoopBroken.as_str())
        } else if self.events.contains(&LoopEvent::ThinkingBudgetReached) {
            Some(LoopEvent::ThinkingBudgetReached.as_str())
        } else {
            None
        }
    }

    pub fn in_thinking(&self) -> bool {
        self.in_thinking
    }

    pub fn thinking_novelty(&self) -> Option<f64> {
        if !self.in_thinking {
            return None;
        }
        let window = self.cfg.thinking_novelty_window.max(2);
        rolling_bigram_novelty(&self.thinking_buf, window)
    }

    pub fn rewind(&mut self, steps: usize) {
        if steps == 0 {
            return;
        }
        let mut remaining = steps;
        while remaining > 0 {
            if let Some(entry) = self.rewind_log.pop_back() {
                self.in_thinking = entry.in_thinking;
                self.thinking_tokens = entry.thinking_tokens;
                self.thinking_steps_since_check = entry.thinking_steps_since_check;
                self.output_steps_since_check = entry.output_steps_since_check;
                self.close_ramp_step = entry.close_ramp_step;
                self.stopped = entry.stopped;
                self.events.truncate(entry.events_len);
                self.next_action = entry.next_action;
                self.low_novelty_streak = entry.low_novelty_streak;
                self.collapsed_novelty_streak = entry.collapsed_novelty_streak;
                self.forced_queue = entry.forced_queue;
                self.tag_token_tail = entry.tag_token_tail;
                self.tag_text_tail = entry.tag_text_tail;
                if let Some(buf) = entry.saved_thinking_buf {
                    self.thinking_buf = buf;
                } else if entry.pushed_to == RewindBufPush::Thinking {
                    self.thinking_buf.pop();
                }
                if let Some(buf) = entry.saved_output_buf {
                    self.output_buf = buf;
                } else if entry.pushed_to == RewindBufPush::Output {
                    self.output_buf.pop();
                }
                remaining -= 1;
            } else {
                if self.in_thinking {
                    let drop_n = remaining.min(self.thinking_buf.len());
                    self.thinking_buf.truncate(self.thinking_buf.len() - drop_n);
                    self.thinking_tokens = self.thinking_tokens.saturating_sub(remaining);
                    self.low_novelty_streak = 0;
                    self.collapsed_novelty_streak = 0;
                    self.close_ramp_step = None;
                    self.forced_queue.clear();
                    self.next_action = GuardAction::Continue;
                } else {
                    let drop_n = remaining.min(self.output_buf.len());
                    self.output_buf.truncate(self.output_buf.len() - drop_n);
                    if !self.stopped {
                        self.next_action = GuardAction::Continue;
                    }
                }
                break;
            }
        }
    }

    fn snapshot_rewind_entry(&self) -> RewindEntry {
        RewindEntry {
            in_thinking: self.in_thinking,
            thinking_tokens: self.thinking_tokens,
            thinking_steps_since_check: self.thinking_steps_since_check,
            output_steps_since_check: self.output_steps_since_check,
            close_ramp_step: self.close_ramp_step,
            stopped: self.stopped,
            events_len: self.events.len(),
            next_action: self.next_action,
            low_novelty_streak: self.low_novelty_streak,
            collapsed_novelty_streak: self.collapsed_novelty_streak,
            pushed_to: RewindBufPush::None,
            forced_queue: self.forced_queue.clone(),
            tag_token_tail: self.tag_token_tail.clone(),
            tag_text_tail: self.tag_text_tail.clone(),
            saved_thinking_buf: None,
            saved_output_buf: None,
        }
    }

    fn force_close_immediately(&mut self) {
        if self.tags.close_tokens.len() == 1 {
            let close_tok = self.tags.close_tokens[0];
            self.close_ramp_step = Some(self.cfg.ramp_steps);
            self.next_action = GuardAction::ForceToken(close_tok);
        } else if self.tags.close_tokens.len() > 1 {
            if self.forced_queue.is_empty() {
                self.forced_queue.extend(self.tags.close_tokens.iter().copied());
            }
            self.next_action = self
                .forced_queue
                .front()
                .copied()
                .map_or(GuardAction::StopRepetition, GuardAction::ForceToken);
        } else {
            self.stopped = true;
            self.next_action = GuardAction::StopRepetition;
        }
    }

    fn record_event(&mut self, ev: LoopEvent) {
        if !self.events.contains(&ev) {
            self.events.push(ev);
        }
    }

    fn begin_close_intervention(&mut self) {
        if self.close_ramp_step.is_some() || !self.forced_queue.is_empty() {
            return;
        }
        if self.tags.close_tokens.len() == 1 {
            let close_tok = self.tags.close_tokens[0];
            if self.cfg.ramp_steps == 0 {
                self.close_ramp_step = Some(0);
                self.next_action = GuardAction::ForceToken(close_tok);
            } else {
                self.close_ramp_step = Some(0);
                let bias = if self.cfg.ramp_base_bias.is_finite() && self.cfg.ramp_base_bias > 0.0 {
                    self.cfg.ramp_base_bias
                } else {
                    2.0
                };
                self.next_action = GuardAction::BiasToken {
                    token: close_tok,
                    bias,
                };
            }
        } else if self.tags.close_tokens.len() > 1 {
            self.forced_queue.extend(self.tags.close_tokens.iter().copied());
            self.next_action = self
                .forced_queue
                .front()
                .copied()
                .map_or(GuardAction::StopRepetition, GuardAction::ForceToken);
        } else {
            self.stopped = true;
            self.next_action = GuardAction::StopRepetition;
        }
    }

    fn push_tag_tail(&mut self, token: u32, decoded_piece: &str) {
        let max_tok_len = self
            .tags
            .open_tokens
            .len()
            .max(self.tags.close_tokens.len())
            .max(1);
        self.tag_token_tail.push(token);
        if self.tag_token_tail.len() > max_tok_len {
            let drain = self.tag_token_tail.len() - max_tok_len;
            self.tag_token_tail.drain(..drain);
        }

        if !decoded_piece.is_empty() {
            self.tag_text_tail.push_str(decoded_piece);
            let max_text_len = self
                .tags
                .open_text
                .len()
                .max(self.tags.close_text.len())
                .saturating_add(16);
            if self.tag_text_tail.len() > max_text_len {
                let mut cut = self.tag_text_tail.len() - max_text_len;
                while cut < self.tag_text_tail.len() && !self.tag_text_tail.is_char_boundary(cut) {
                    cut += 1;
                }
                self.tag_text_tail.drain(..cut);
            }
        }
    }

    pub fn observe_token(
        &mut self,
        token: u32,
        decoded_piece: &str,
        is_forced_schema: bool,
    ) -> GuardAction {
        let mut entry = self.snapshot_rewind_entry();
        let action = self.observe_token_inner(token, decoded_piece, is_forced_schema, &mut entry);
        if self.rewind_log.len() >= MAX_REWIND_DEPTH {
            self.rewind_log.pop_front();
        }
        self.rewind_log.push_back(entry);
        action
    }

    fn observe_token_inner(
        &mut self,
        token: u32,
        decoded_piece: &str,
        is_forced_schema: bool,
        entry: &mut RewindEntry,
    ) -> GuardAction {
        self.push_tag_tail(token, decoded_piece);

        if self.in_thinking {
            if self.forced_queue.front().copied() == Some(token) {
                self.forced_queue.pop_front();
            }

            let closed_by_tok = !self.tags.close_tokens.is_empty()
                && self.tag_token_tail.ends_with(&self.tags.close_tokens);
            let closed_by_text =
                !self.tags.close_text.is_empty() && self.tag_text_tail.contains(&self.tags.close_text);

            if closed_by_tok || closed_by_text {
                self.in_thinking = false;
                self.close_ramp_step = None;
                self.low_novelty_streak = 0;
                self.collapsed_novelty_streak = 0;
                self.forced_queue.clear();
                self.tag_token_tail.clear();
                self.tag_text_tail.clear();
                if !self.output_buf.is_empty() {
                    entry.saved_output_buf = Some(self.output_buf.clone());
                }
                self.output_buf.clear();
                self.output_steps_since_check = 0;
                self.next_action = GuardAction::Continue;
                return self.next_action;
            }
        } else {
            let opened_by_tok = !self.tags.open_tokens.is_empty()
                && self.tag_token_tail.ends_with(&self.tags.open_tokens);
            let opened_by_text =
                !self.tags.open_text.is_empty() && self.tag_text_tail.contains(&self.tags.open_text);

            if opened_by_tok || opened_by_text {
                self.in_thinking = true;
                self.thinking_tokens = 0;
                if !self.thinking_buf.is_empty() {
                    entry.saved_thinking_buf = Some(self.thinking_buf.clone());
                }
                self.thinking_buf.clear();
                self.thinking_steps_since_check = 0;
                self.close_ramp_step = None;
                self.low_novelty_streak = 0;
                self.collapsed_novelty_streak = 0;
                self.forced_queue.clear();
                self.tag_token_tail.clear();
                self.tag_text_tail.clear();
                if self.cfg.enabled && self.cfg.thinking_budget == Some(0) {
                    self.record_event(LoopEvent::ThinkingBudgetReached);
                    self.begin_close_intervention();
                } else {
                    self.next_action = GuardAction::Continue;
                }
                return self.next_action;
            }
        }

        if !self.cfg.enabled {
            self.next_action = GuardAction::Continue;
            return self.next_action;
        }
        if self.stopped {
            self.next_action = GuardAction::StopRepetition;
            return self.next_action;
        }

        if self.in_thinking {
            self.thinking_tokens += 1;

            if let Some(&next_tok) = self.forced_queue.front() {
                self.next_action = GuardAction::ForceToken(next_tok);
                return self.next_action;
            }

            if let Some(step) = self.close_ramp_step {
                let close_tok = self.tags.close_tokens[0];
                let next_step = step + 1;
                self.close_ramp_step = Some(next_step);
                if next_step < self.cfg.ramp_steps {
                    let base = if self.cfg.ramp_base_bias.is_finite() && self.cfg.ramp_base_bias > 0.0
                    {
                        self.cfg.ramp_base_bias
                    } else {
                        2.0
                    };
                    let bias = base * 2.0_f64.powi(next_step.min(20) as i32);
                    self.next_action = GuardAction::BiasToken {
                        token: close_tok,
                        bias,
                    };
                } else {
                    self.next_action = GuardAction::ForceToken(close_tok);
                }
                return self.next_action;
            }

            let cap = self
                .cfg
                .thinking_cycle_max_pattern
                .max(1)
                .saturating_mul(self.cfg.thinking_cycle_min_count.max(2))
                .saturating_mul(2)
                .max(self.cfg.thinking_novelty_window.saturating_mul(2))
                .max(256);
            if self.thinking_buf.len() >= cap {
                entry.saved_thinking_buf = Some(self.thinking_buf.clone());
            }
            self.thinking_buf.push(token);
            if self.thinking_buf.len() > cap {
                let keep = cap / 2;
                let drain = self.thinking_buf.len() - keep;
                self.thinking_buf.drain(..drain);
            }
            if entry.saved_thinking_buf.is_none() {
                entry.pushed_to = RewindBufPush::Thinking;
            }

            if self
                .cfg
                .thinking_budget
                .is_some_and(|budget| self.thinking_tokens >= budget)
            {
                self.record_event(LoopEvent::ThinkingBudgetReached);
                self.begin_close_intervention();
                return self.next_action;
            }

            if !is_forced_schema {
                self.thinking_steps_since_check += 1;
                if self.cfg.check_interval <= 1
                    || self.thinking_steps_since_check >= self.cfg.check_interval
                {
                    self.thinking_steps_since_check = 0;
                    if detect_tail_cycle(
                        &self.thinking_buf,
                        self.cfg.thinking_cycle_min_pattern,
                        self.cfg.thinking_cycle_max_pattern,
                        self.cfg.thinking_cycle_min_count,
                    )
                    .is_some()
                    {
                        self.record_event(LoopEvent::ThinkingLoopBroken);
                        self.begin_close_intervention();
                        return self.next_action;
                    }
                }

                if self.cfg.thinking_novelty_enabled {
                    let window = self.cfg.thinking_novelty_window.max(2);
                    let min_tokens = self.cfg.thinking_novelty_min_tokens.max(window);
                    if self.thinking_tokens >= min_tokens {
                        if let Some(novelty) = rolling_bigram_novelty(&self.thinking_buf, window) {
                            let bias_thresh = self.cfg.thinking_novelty_bias_threshold;
                            let force_thresh =
                                self.cfg.thinking_novelty_force_threshold.min(bias_thresh);
                            let sustain = self.cfg.thinking_novelty_sustain_steps.max(1);

                            if novelty < bias_thresh {
                                self.low_novelty_streak += 1;
                                if novelty < force_thresh {
                                    self.collapsed_novelty_streak += 1;
                                } else {
                                    self.collapsed_novelty_streak = 0;
                                }
                            } else {
                                self.low_novelty_streak = 0;
                                self.collapsed_novelty_streak = 0;
                            }

                            let force_steps = sustain.saturating_add(self.cfg.ramp_steps);
                            if self.collapsed_novelty_streak >= force_steps {
                                self.record_event(LoopEvent::ThinkingLoopBroken);
                                self.force_close_immediately();
                                return self.next_action;
                            }

                            if self.low_novelty_streak >= sustain {
                                self.record_event(LoopEvent::ThinkingLoopBroken);
                                if self.tags.close_tokens.len() == 1 {
                                    if self.cfg.ramp_steps == 0 {
                                        self.force_close_immediately();
                                    } else {
                                        let close_tok = self.tags.close_tokens[0];
                                        let ramp_idx = self.low_novelty_streak - sustain;
                                        let base = if self.cfg.ramp_base_bias.is_finite()
                                            && self.cfg.ramp_base_bias > 0.0
                                        {
                                            self.cfg.ramp_base_bias
                                        } else {
                                            2.0
                                        };
                                        let span = (bias_thresh - force_thresh).max(0.05);
                                        let deficit =
                                            ((bias_thresh - novelty) / span).clamp(0.0, 1.0);
                                        let bias = (base
                                            * (1.0 + 0.25 * deficit)
                                            * 1.5_f64.powi(ramp_idx.min(12) as i32))
                                        .min(64.0);
                                        self.next_action = GuardAction::BiasToken {
                                            token: close_tok,
                                            bias,
                                        };
                                    }
                                    return self.next_action;
                                } else if self.low_novelty_streak >= force_steps {
                                    self.force_close_immediately();
                                    return self.next_action;
                                }
                            }
                        }
                    }
                }
            }

            self.next_action = GuardAction::Continue;
            return self.next_action;
        }

        if is_forced_schema {
            self.next_action = GuardAction::Continue;
            return self.next_action;
        }

        let cap = self
            .cfg
            .output_cycle_max_pattern
            .max(1)
            .saturating_mul(self.cfg.output_cycle_min_count.max(2))
            .saturating_mul(2)
            .max(256);
        if self.output_buf.len() >= cap {
            entry.saved_output_buf = Some(self.output_buf.clone());
        }
        self.output_buf.push(token);
        if self.output_buf.len() > cap {
            let keep = cap / 2;
            let drain = self.output_buf.len() - keep;
            self.output_buf.drain(..drain);
        }
        if entry.saved_output_buf.is_none() {
            entry.pushed_to = RewindBufPush::Output;
        }

        self.output_steps_since_check += 1;
        if self.cfg.check_interval <= 1 || self.output_steps_since_check >= self.cfg.check_interval {
            self.output_steps_since_check = 0;
            if detect_tail_cycle(
                &self.output_buf,
                self.cfg.output_cycle_min_pattern,
                self.cfg.output_cycle_max_pattern,
                self.cfg.output_cycle_min_count,
            )
            .is_some()
            {
                self.record_event(LoopEvent::RepetitionDetected);
                self.stopped = true;
                self.next_action = GuardAction::StopRepetition;
                return self.next_action;
            }
        }

        self.next_action = GuardAction::Continue;
        self.next_action
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use athanor_sched::spec::SplitMix64;

    fn naive_detect_tail_cycle(
        tokens: &[u32],
        min_pattern: usize,
        max_pattern: usize,
        min_count: usize,
    ) -> Option<usize> {
        for p in min_pattern.max(1)..=max_pattern {
            let need = p.saturating_mul(min_count.max(2));
            if tokens.len() < need {
                continue;
            }
            let tail = &tokens[tokens.len() - need..];
            let pat = &tail[..p];
            if tail.chunks_exact(p).all(|chunk| chunk == pat) {
                return Some(p);
            }
        }
        None
    }

    fn make_tag_tokenizer(with_think: bool, with_thought: bool, with_pipe_thought: bool) -> Tokenizer {
        let mut added = Vec::new();
        let mut next_id = 300u64;
        if with_think {
            added.push(format!(r#"{{"id":{next_id},"content":"<think>","special":true}}"#));
            next_id += 1;
            added.push(format!(r#"{{"id":{next_id},"content":"</think>","special":true}}"#));
            next_id += 1;
        }
        if with_thought {
            added.push(format!(r#"{{"id":{next_id},"content":"<thought>","special":true}}"#));
            next_id += 1;
            added.push(format!(r#"{{"id":{next_id},"content":"</thought>","special":true}}"#));
            next_id += 1;
        }
        if with_pipe_thought {
            added.push(format!(r#"{{"id":{next_id},"content":"<|thought|>","special":true}}"#));
            next_id += 1;
            added.push(format!(r#"{{"id":{next_id},"content":"<|/thought|>","special":true}}"#));
        }

        let mut vocab_entries = Vec::new();
        for b in 0u8..=127u8 {
            let s = match b {
                b'"' => "\\\"".to_string(),
                b'\\' => "\\\\".to_string(),
                b'\n' => "\\n".to_string(),
                b'\r' => "\\r".to_string(),
                b'\t' => "\\t".to_string(),
                0x20..=0x7e => (b as char).to_string(),
                _ => format!("\\u{:04x}", b),
            };
            vocab_entries.push(format!(r#""{s}":{b}"#));
        }
        let json = format!(
            r#"{{"model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"added_tokens":[{}]}}"#,
            vocab_entries.join(","),
            added.join(",")
        );
        Tokenizer::from_hf_json(&json).unwrap()
    }

    #[test]
    fn oracle_exact_cycle_detector() {
        let mut rng = SplitMix64(0x5A17_C7C1_E500_0001);
        for case in 0..400u32 {
            let len = (rng.next_u64() as usize) % 90;
            let alphabet = 2 + ((rng.next_u64() as usize) % 5);
            let mut seq: Vec<u32> = (0..len)
                .map(|_| (rng.next_u64() as usize % alphabet) as u32)
                .collect();

            if case % 3 == 0 && len >= 4 {
                let p = 1 + ((rng.next_u64() as usize) % 14);
                let reps = 2 + ((rng.next_u64() as usize) % 6);
                let pat: Vec<u32> = (0..p).map(|i| 10 + ((i as u32 + case) % 7)).collect();
                for _ in 0..reps {
                    seq.extend_from_slice(&pat);
                }
            }

            let min_p = 1 + ((rng.next_u64() as usize) % 10);
            let max_p = min_p + ((rng.next_u64() as usize) % 24);
            let min_c = 2 + ((rng.next_u64() as usize) % 5);

            let got = detect_tail_cycle(&seq, min_p, max_p, min_c);
            let want = naive_detect_tail_cycle(&seq, min_p, max_p, min_c);
            assert_eq!(
                got, want,
                "cycle mismatch at case={case} min_p={min_p} max_p={max_p} min_c={min_c}"
            );
        }

        // Large-period (>1024 window) heap fallback parity.
        let mut big = vec![99u32; 17];
        for _ in 0..4 {
            for k in 0..300u32 {
                big.push(k);
            }
        }
        assert_eq!(detect_tail_cycle(&big, 250, 350, 4), Some(300));
        assert_eq!(
            detect_tail_cycle(&big, 250, 350, 4),
            naive_detect_tail_cycle(&big, 250, 350, 4)
        );
    }

    #[test]
    fn test_thinking_ramp_and_hard_force_single_token() {
        let tok = make_tag_tokenizer(true, false, false);
        let tags = detect_thinking_tags(&tok, None, None, None);
        assert_eq!(tags.open_tokens.len(), 1);
        assert_eq!(tags.close_tokens.len(), 1);
        let close_id = tags.close_tokens[0];

        let cfg = LoopGuardConfig {
            check_interval: 1,
            ramp_steps: 6,
            ramp_base_bias: 2.0,
            thinking_cycle_min_pattern: 4,
            thinking_cycle_max_pattern: 16,
            thinking_cycle_min_count: 4,
            ..Default::default()
        };
        let mut guard = LoopGuard::new(cfg, tags, true);
        assert!(guard.in_thinking());
        assert_eq!(guard.next_action(), GuardAction::Continue);

        // Emit 4 repetitions of a 4-token pattern (16 tokens total).
        let pat = [10u32, 11, 12, 13];
        let mut trigger_action = GuardAction::Continue;
        for step in 0..16 {
            trigger_action = guard.observe_token(pat[step % 4], "x", false);
        }
        assert_eq!(
            trigger_action,
            GuardAction::BiasToken {
                token: close_id,
                bias: 2.0
            }
        );
        assert_eq!(guard.events(), &[LoopEvent::ThinkingLoopBroken]);
        assert_eq!(guard.primary_event_header(), Some("thinking_loop_broken"));

        // Observe 5 more non-closing tokens -> biases strictly ramp over total 6 steps.
        let mut prev_bias = 2.0;
        for _ in 1..6 {
            match guard.observe_token(42, "y", false) {
                GuardAction::BiasToken { token, bias } => {
                    assert_eq!(token, close_id);
                    assert!(bias > prev_bias);
                    prev_bias = bias;
                }
                other => panic!("expected BiasToken during ramp, got {other:?}"),
            }
        }

        // After ramp_steps biased attempts fail to close, guard hard-forces close_id.
        assert_eq!(
            guard.observe_token(42, "z", false),
            GuardAction::ForceToken(close_id)
        );
        assert_eq!(guard.next_action(), GuardAction::ForceToken(close_id));

        // Observing close_id exits thinking and clears intervention.
        assert_eq!(guard.observe_token(close_id, "", false), GuardAction::Continue);
        assert!(!guard.in_thinking());
        assert_eq!(guard.next_action(), GuardAction::Continue);
    }

    #[test]
    fn test_thinking_immediate_force_multi_token() {
        let tok = make_tag_tokenizer(false, false, false);
        let tags = detect_thinking_tags(&tok, None, None, None);
        assert_eq!(tags.close_text, "</think>");
        assert!(tags.close_tokens.len() > 1);
        let expected_seq = tags.close_tokens.clone();

        let cfg = LoopGuardConfig {
            thinking_budget: Some(3),
            ramp_steps: 6,
            ..Default::default()
        };
        let mut guard = LoopGuard::new(cfg, tags, true);
        assert_eq!(guard.observe_token(65, "A", false), GuardAction::Continue);
        assert_eq!(guard.observe_token(66, "B", false), GuardAction::Continue);

        // 3rd thinking token hits thinking_budget -> immediately forces multi-token sequence.
        assert_eq!(
            guard.observe_token(67, "C", false),
            GuardAction::ForceToken(expected_seq[0])
        );
        assert_eq!(guard.events(), &[LoopEvent::ThinkingBudgetReached]);
        assert_eq!(guard.primary_event_header(), Some("thinking_budget_reached"));

        for idx in 0..expected_seq.len() {
            let cur = expected_seq[idx];
            assert_eq!(guard.next_action(), GuardAction::ForceToken(cur));
            let piece = tok.decode(&[cur]);
            let act = guard.observe_token(cur, &piece, false);
            if idx + 1 < expected_seq.len() {
                assert_eq!(act, GuardAction::ForceToken(expected_seq[idx + 1]));
                assert!(guard.in_thinking());
            } else {
                assert_eq!(act, GuardAction::Continue);
                assert!(!guard.in_thinking());
            }
        }
    }

    #[test]
    fn test_prompt_prefilled_thinking_detection() {
        let tok = make_tag_tokenizer(true, true, true);
        let think_tags = detect_thinking_tags(&tok, Some("{{role}}<think>\n"), None, None);
        assert_eq!(think_tags.open_text, "<think>");
        assert_eq!(think_tags.close_text, "</think>");

        let thought_tags = detect_thinking_tags(&tok, Some("<thought>\n"), None, None);
        assert_eq!(thought_tags.open_text, "<thought>");
        assert_eq!(thought_tags.close_text, "</thought>");

        let custom_tags = detect_thinking_tags(&tok, None, Some("[REASON]"), Some("[/REASON]"));
        assert_eq!(custom_tags.open_text, "[REASON]");
        assert_eq!(custom_tags.close_text, "[/REASON]");

        assert!(prompt_opens_thinking(
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n",
            &think_tags
        ));
        assert!(!prompt_opens_thinking(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            &think_tags
        ));
        assert!(prompt_opens_thinking(
            "<think>prev</think>\n<|im_start|>assistant\n<think>\n",
            &think_tags
        ));
        assert!(!prompt_opens_thinking(
            "<|im_start|>assistant\n",
            &think_tags
        ));
        assert!(!prompt_opens_thinking(
            "[REASON]done[/REASON]",
            &custom_tags
        ));
    }

    #[test]
    fn test_json_forced_tokens_skip_cycle_stop() {
        let tok = make_tag_tokenizer(true, false, false);
        let tags = detect_thinking_tags(&tok, None, None, None);
        let cfg = LoopGuardConfig {
            check_interval: 1,
            output_cycle_min_pattern: 4,
            output_cycle_max_pattern: 32,
            output_cycle_min_count: 4,
            ..Default::default()
        };
        let mut guard = LoopGuard::new(cfg.clone(), tags.clone(), false);

        // Forced schema tokens repeating an 8-token cycle must never trigger StopRepetition.
        let pat = [1u32, 2, 3, 4, 5, 6, 7, 8];
        for i in 0..48 {
            assert_eq!(
                guard.observe_token(pat[i % 8], "k", true),
                GuardAction::Continue
            );
        }
        assert!(guard.events().is_empty());
        assert_eq!(guard.primary_event_header(), None);

        // Free-sampled repeating tokens trigger StopRepetition + RepetitionDetected.
        let mut free_guard = LoopGuard::new(cfg, tags, false);
        let mut last = GuardAction::Continue;
        for i in 0..16 {
            last = free_guard.observe_token(pat[i % 4], "k", false);
        }
        assert_eq!(last, GuardAction::StopRepetition);
        assert_eq!(free_guard.events(), &[LoopEvent::RepetitionDetected]);
        assert_eq!(
            free_guard.primary_event_header(),
            Some("repetition_detected")
        );
    }

    #[test]
    fn test_rolling_bigram_novelty_oracle() {
        assert_eq!(rolling_bigram_novelty(&[1, 2, 3], 4), None);
        assert_eq!(rolling_bigram_novelty(&[1, 2, 3], 1), None);

        let all_same = vec![7u32; 64];
        let nov_same = rolling_bigram_novelty(&all_same, 64).unwrap();
        assert!((nov_same - (1.0 / 63.0)).abs() < 1e-12);

        let all_distinct: Vec<u32> = (0..64u32).collect();
        let nov_distinct = rolling_bigram_novelty(&all_distinct, 64).unwrap();
        assert!((nov_distinct - 1.0).abs() < 1e-12);

        // Heap fallback for window > 256.
        let large_distinct: Vec<u32> = (0..300u32).collect();
        let nov_large = rolling_bigram_novelty(&large_distinct, 300).unwrap();
        assert!((nov_large - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_productive_math_code_thinking_stays_high_novelty() {
        let tok = make_tag_tokenizer(true, false, false);
        let tags = detect_thinking_tags(&tok, None, None, None);
        let mut guard = LoopGuard::new(LoopGuardConfig::default(), tags, true);

        // Simulate 20 math/code statements (140 tokens) with heavy identifier/operator reuse.
        const LET: u32 = 10;
        const X: u32 = 11;
        const EQ: u32 = 12;
        const PLUS: u32 = 13;
        const SEMI: u32 = 14;

        let mut step = 0usize;
        for s in 0..20u32 {
            let stmt = [LET, X, EQ, 100 + s, PLUS, 200 + s, SEMI];
            for t in stmt {
                let act = guard.observe_token(t, "x", false);
                assert_eq!(
                    act,
                    GuardAction::Continue,
                    "productive math/code token should never be penalized at step {step}"
                );
                step += 1;
                if step >= 64 {
                    let nov = guard.thinking_novelty().unwrap();
                    assert!(
                        nov >= 0.50,
                        "productive code novelty should stay >= 0.50, got {nov:.3} at step {step}"
                    );
                }
            }
        }
        assert!(guard.in_thinking());
        assert!(guard.events().is_empty());
    }

    #[test]
    fn test_circular_thinking_novelty_decay_ramps_and_forces_close() {
        let tok = make_tag_tokenizer(true, false, false);
        let tags = detect_thinking_tags(&tok, None, None, None);
        let close_id = tags.close_tokens[0];
        let mut guard = LoopGuard::new(LoopGuardConfig::default(), tags, true);

        // Warm-up: 64 distinct productive tokens.
        for t in 1000..1064u32 {
            assert_eq!(guard.observe_token(t, "a", false), GuardAction::Continue);
        }
        assert!((guard.thinking_novelty().unwrap() - 1.0).abs() < 1e-12);

        // Phase 1: Thue-Morse schedule of two 11-token self-doubt variants.
        // Cube-free so exact tail cycle detector (min_count=4) does not fire,
        // while rolling bigram novelty decays to 21/63 = 0.333 (between 0.30 and 0.42).
        let var_a = [10u32, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
        let var_b = [10u32, 21, 22, 23, 24, 25, 26, 27, 28, 29, 20];
        let mut biases = Vec::new();
        for chunk in 0..10u32 {
            let pat = if chunk.count_ones() % 2 == 0 {
                &var_a
            } else {
                &var_b
            };
            for &t in pat {
                match guard.observe_token(t, "w", false) {
                    GuardAction::Continue => {}
                    GuardAction::BiasToken { token, bias } => {
                        assert_eq!(token, close_id);
                        biases.push(bias);
                    }
                    other => panic!("expected Continue or BiasToken in soft decay phase, got {other:?}"),
                }
            }
        }
        assert!(
            biases.len() >= 4,
            "expected progressive BiasToken ramp, got only {} biased steps",
            biases.len()
        );
        for w in biases.windows(2) {
            assert!(
                w[1] >= w[0],
                "novelty close bias should ramp monotonically: {} -> {}",
                w[0],
                w[1]
            );
        }
        assert!(biases.last().unwrap() > biases.first().unwrap());
        assert_eq!(guard.events(), &[LoopEvent::ThinkingLoopBroken]);

        // Phase 2: Collapse novelty below 0.30 using tighter cube-free 6-token variants (11/63 = 0.175).
        let var_c = [30u32, 31, 32, 33, 34, 35];
        let var_d = [30u32, 36, 37, 38, 39, 35];
        let mut forced = false;
        'collapse: for chunk in 0..20u32 {
            let pat = if chunk.count_ones() % 2 == 0 {
                &var_c
            } else {
                &var_d
            };
            for &t in pat {
                if guard.observe_token(t, "c", false) == GuardAction::ForceToken(close_id) {
                    forced = true;
                    break 'collapse;
                }
            }
        }
        assert!(forced, "collapsed novelty must escalate to ForceToken(close_id)");
        assert_eq!(guard.next_action(), GuardAction::ForceToken(close_id));

        // Observing close_id exits thinking cleanly so the model writes the answer.
        assert_eq!(guard.observe_token(close_id, "", false), GuardAction::Continue);
        assert!(!guard.in_thinking());
        assert_eq!(guard.thinking_novelty(), None);
        assert_eq!(guard.next_action(), GuardAction::Continue);
    }

    #[test]
    fn test_novelty_recovery_clears_soft_bias() {
        let tok = make_tag_tokenizer(true, false, false);
        let tags = detect_thinking_tags(&tok, None, None, None);
        let close_id = tags.close_tokens[0];
        let mut guard = LoopGuard::new(LoopGuardConfig::default(), tags, true);

        for t in 1000..1064u32 {
            assert_eq!(guard.observe_token(t, "a", false), GuardAction::Continue);
        }

        let var_a = [10u32, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
        let var_b = [10u32, 21, 22, 23, 24, 25, 26, 27, 28, 29, 20];
        let mut saw_bias = false;
        'decay: for chunk in 0..10u32 {
            let pat = if chunk.count_ones() % 2 == 0 {
                &var_a
            } else {
                &var_b
            };
            for &t in pat {
                if let GuardAction::BiasToken { token, .. } = guard.observe_token(t, "w", false) {
                    assert_eq!(token, close_id);
                    saw_bias = true;
                    break 'decay;
                }
            }
        }
        assert!(saw_bias, "expected soft BiasToken before recovery");

        // Feed fresh productive tokens so rolling novelty recovers above threshold.
        for t in 2000..2064u32 {
            let _ = guard.observe_token(t, "r", false); // ignore: checking final recovered state below
        }
        assert!(guard.in_thinking());
        assert!(guard.thinking_novelty().unwrap() >= 0.90);
        assert_eq!(guard.next_action(), GuardAction::Continue);
    }

    #[test]
    fn test_rewind_restores_novelty_window_and_state() {
        let tok = make_tag_tokenizer(true, false, false);
        let tags = detect_thinking_tags(&tok, None, None, None);
        let close_id = tags.close_tokens[0];
        let mut guard = LoopGuard::new(LoopGuardConfig::default(), tags.clone(), true);
        let mut reference = LoopGuard::new(LoopGuardConfig::default(), tags, true);

        // Advance both guards through 80 productive tokens.
        for t in 1000..1080u32 {
            assert_eq!(guard.observe_token(t, "p", false), GuardAction::Continue);
            assert_eq!(reference.observe_token(t, "p", false), GuardAction::Continue);
        }
        let saved_novelty = guard.thinking_novelty();
        assert_eq!(saved_novelty, reference.thinking_novelty());

        // Speculatively feed 20 low-novelty tokens plus a </think> close token (21 steps).
        let mut spec_steps = 0usize;
        for i in 0..20usize {
            let _ = guard.observe_token(10 + (i % 3) as u32, "s", false); // ignore: speculative tokens rolled back below
            spec_steps += 1;
        }
        let _ = guard.observe_token(close_id, "", false); // ignore: speculative close rolled back below
        spec_steps += 1;
        assert!(!guard.in_thinking());

        // Rewind all 21 speculative tokens and verify exact state parity with reference.
        guard.rewind(spec_steps);
        assert!(guard.in_thinking());
        assert_eq!(guard.thinking_novelty(), saved_novelty);
        assert_eq!(guard.next_action(), GuardAction::Continue);
        assert!(guard.events().is_empty());

        for t in 2000..2032u32 {
            let act_g = guard.observe_token(t, "q", false);
            let act_r = reference.observe_token(t, "q", false);
            assert_eq!(act_g, act_r);
            assert_eq!(guard.thinking_novelty(), reference.thinking_novelty());
        }
    }
}

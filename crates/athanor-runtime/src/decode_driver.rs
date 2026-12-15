use crate::engine::RuntimeError;
use crate::loop_guard::{GuardAction, LoopEvent, LoopGuard};
use crate::sampling::{
    AdaptivePState, SamplingParams, TopKAdjustedOutcome, sample_logits_with_state,
    sample_topk_candidates, sample_topk_candidates_with_adjustments,
};
use crate::suffix_spec::{SuffixCorpus, SuffixDrafter};
use athanor_quant::Tokenizer;
use athanor_sched::spec::{AdaptiveDraftConfig, AdaptiveDraftPolicy, SplitMix64};
use athanor_sched::voi::{
    BayesianCeilingReport, BayesianVoiArbiter, SpecDrafterSource, SpecTreePlan,
};
use athanor_verify::automaton::{LockstepAutomaton, MaskResult, TokenBitmask, ff_tokens};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Backend-agnostic decode/verify interface shared across CPU, Metal, and CUDA engines.
pub trait DecodeDriverBackend {
    fn vocab_size(&self) -> usize;

    fn prefill_last_row(&mut self, slot: usize, prompt_ids: &[u32]) -> Result<usize, RuntimeError>;

    /// Reads or runs 1 decode step returning `(top_k_scores, top_k_ids)`.
    /// When `prev_tok` is `None`, reads prefill logits at `row_or_pos`; when `Some(tok)`,
    /// runs 1 decode step for `tok` at logical position `row_or_pos`.
    fn decode_step_topk(
        &mut self,
        slot: usize,
        prev_tok: Option<u32>,
        row_or_pos: usize,
        k: usize,
    ) -> Result<(Vec<f32>, Vec<u32>), RuntimeError>;

    /// Reads or runs 1 decode step filling `out_logits` with full vocabulary logits.
    fn decode_step_logits(
        &mut self,
        slot: usize,
        prev_tok: Option<u32>,
        row_or_pos: usize,
        out_logits: &mut Vec<f32>,
    ) -> Result<(), RuntimeError>;

    /// Verifies `tokens` starting at `start_pos`, returning argmax predictions for each token.
    fn verify_tokens_greedy(
        &mut self,
        slot: usize,
        start_pos: usize,
        tokens: &[u32],
    ) -> Result<Vec<u32>, RuntimeError>;

    fn rewind_slot(&mut self, slot: usize, new_len: usize) -> Result<(), RuntimeError>;

    /// Saves a recurrent GDN/SSM snapshot when `restore_id` is `None`, or restores `Some(id)`.
    fn snapshot_and_restore_recurrent(
        &mut self,
        slot: usize,
        restore_id: Option<u64>,
    ) -> Result<Option<u64>, RuntimeError>;

    fn draft_mtp(&mut self, prev_tok: u32, max_draft: usize) -> Result<Vec<u32>, RuntimeError>;
}

#[derive(Clone)]
pub struct DecodeDriverConfig {
    pub max_new_tokens: usize,
    pub stop_on_eos: bool,
    pub eos_token_ids: Vec<u32>,
    pub defer_schema_until_answer: bool,
    pub max_gpu_topk: usize,
    pub enable_suffix_spec: bool,
    pub enable_adaptive_policy: bool,
    pub adaptive_config: AdaptiveDraftConfig,
    pub suffix_corpus: Option<Arc<SuffixCorpus>>,
}

impl std::fmt::Debug for DecodeDriverConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecodeDriverConfig")
            .field("max_new_tokens", &self.max_new_tokens)
            .field("stop_on_eos", &self.stop_on_eos)
            .field("eos_token_ids", &self.eos_token_ids)
            .field("defer_schema_until_answer", &self.defer_schema_until_answer)
            .field("max_gpu_topk", &self.max_gpu_topk)
            .field("enable_suffix_spec", &self.enable_suffix_spec)
            .field("enable_adaptive_policy", &self.enable_adaptive_policy)
            .field("adaptive_config", &self.adaptive_config)
            .field("suffix_corpus_len", &self.suffix_corpus.as_ref().map(|c| c.len()))
            .finish()
    }
}

impl Default for DecodeDriverConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 256,
            stop_on_eos: true,
            eos_token_ids: Vec::new(),
            defer_schema_until_answer: false,
            max_gpu_topk: 128,
            enable_suffix_spec: true,
            enable_adaptive_policy: true,
            adaptive_config: AdaptiveDraftConfig::default(),
            suffix_corpus: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GuardedStreamOutcome {
    pub tokens: Vec<u32>,
    pub repetition_stopped: bool,
    pub events: Vec<LoopEvent>,
    pub spec_drafted: usize,
    pub spec_accepted: usize,
    pub ff_emitted: usize,
    pub ttft_ms: f64,
    pub decode_ms: f64,
    pub decode_tps: f64,
    pub policy: AdaptiveDraftPolicy,
    pub ceiling_report: BayesianCeilingReport,
}

fn decode_piece<'a>(
    tok: u32,
    tokenizer: Option<&'a Tokenizer>,
    tail: &mut [u8; 8],
    tail_len: &mut usize,
    scratch: &'a mut [u8; 64],
) -> &'a str {
    let Some(bytes) = tokenizer.and_then(|t| t.token_bytes(tok)) else {
        return "";
    };
    if *tail_len == 0
        && let Ok(s) = std::str::from_utf8(bytes)
    {
        return s;
    }
    let mut out_len = 0usize;
    let mut idx = 0usize;
    while idx < bytes.len() && out_len < scratch.len() {
        if *tail_len == 0 {
            match std::str::from_utf8(&bytes[idx..]) {
                Ok(rest) => {
                    let mut take = rest.len().min(scratch.len() - out_len);
                    while take > 0 && !rest.is_char_boundary(take) {
                        take -= 1;
                    }
                    scratch[out_len..out_len + take].copy_from_slice(&rest.as_bytes()[..take]);
                    out_len += take;
                    break;
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    if valid > 0 {
                        let take = valid.min(scratch.len() - out_len);
                        scratch[out_len..out_len + take].copy_from_slice(&bytes[idx..idx + take]);
                        out_len += take;
                        idx += valid;
                    }
                    if err.error_len().is_none() {
                        let rem = bytes.len() - idx;
                        if rem <= tail.len() {
                            tail[..rem].copy_from_slice(&bytes[idx..]);
                            *tail_len = rem;
                        }
                        break;
                    }
                    idx += err.error_len().unwrap_or(1);
                }
            }
        } else {
            let take = (tail.len() - *tail_len).min(bytes.len() - idx);
            if take == 0 {
                *tail_len = 0;
                continue;
            }
            tail[*tail_len..*tail_len + take].copy_from_slice(&bytes[idx..idx + take]);
            *tail_len += take;
            idx += take;
            match std::str::from_utf8(&tail[..*tail_len]) {
                Ok(s) => {
                    let cp = s.len().min(scratch.len() - out_len);
                    scratch[out_len..out_len + cp].copy_from_slice(&s.as_bytes()[..cp]);
                    out_len += cp;
                    *tail_len = 0;
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    if valid > 0 {
                        let cp = valid.min(scratch.len() - out_len);
                        scratch[out_len..out_len + cp].copy_from_slice(&tail[..cp]);
                        out_len += cp;
                        tail.copy_within(valid..*tail_len, 0);
                        *tail_len -= valid;
                    } else if let Some(bad) = err.error_len() {
                        tail.copy_within(bad..*tail_len, 0);
                        *tail_len -= bad;
                    }
                }
            }
        }
    }
    std::str::from_utf8(&scratch[..out_len]).unwrap_or("")
}

fn is_eos_token(tok: u32, cfg: &DecodeDriverConfig, tokenizer: Option<&Tokenizer>) -> bool {
    cfg.stop_on_eos
        && (cfg.eos_token_ids.contains(&tok)
            || tokenizer.is_some_and(|t| t.eos_id() == Some(tok)))
}

#[allow(clippy::too_many_arguments)]
pub fn run_guarded_stream<B, A, F>(
    backend: &mut B,
    slot: usize,
    prompt_ids: &[u32],
    cfg: &DecodeDriverConfig,
    sampling: &SamplingParams,
    mut automaton: Option<&mut A>,
    mut guard: Option<&mut LoopGuard>,
    tokenizer: Option<&Tokenizer>,
    cancel: Option<&AtomicBool>,
    mut on_token: F,
) -> Result<GuardedStreamOutcome, RuntimeError>
where
    B: DecodeDriverBackend,
    A: LockstepAutomaton,
    F: FnMut(u32) -> bool,
{
    if prompt_ids.is_empty() {
        return Err(RuntimeError::InvalidArgument(
            "run_guarded_stream requires non-empty prompt".into(),
        ));
    }

    let t0 = Instant::now();
    let vocab = backend.vocab_size();
    let last_row = backend.prefill_last_row(slot, prompt_ids)?;

    let track_history = sampling.has_token_penalties() || sampling.has_dry() || guard.is_some();
    let mut history = if track_history {
        let mut v = Vec::with_capacity(prompt_ids.len() + cfg.max_new_tokens);
        v.extend_from_slice(prompt_ids);
        v
    } else {
        Vec::new()
    };

    let mut bitmask = automaton.as_ref().map(|_| TokenBitmask::new(vocab));
    let mut logits_buf: Vec<f32> = Vec::new();
    let mut rng = SplitMix64(sampling.seed);
    let mut adaptive_p_state = AdaptivePState::from_params(sampling);
    let mut suffix_drafter =
        SuffixDrafter::with_corpus(prompt_ids, 6, cfg.suffix_corpus.clone());
    let mut policy = AdaptiveDraftPolicy::new(cfg.adaptive_config.clone());
    let mut voi_arbiter = BayesianVoiArbiter::default();

    let mut generated = Vec::with_capacity(cfg.max_new_tokens);
    let mut repetition_stopped = false;
    let mut spec_drafted = 0usize;
    let mut spec_accepted = 0usize;
    let mut ff_emitted = 0usize;
    let mut ttft_ms: Option<f64> = None;
    let mut decode_start: Option<Instant> = None;
    let mut utf8_tail = [0u8; 8];
    let mut utf8_len = 0usize;
    let mut piece_scratch = [0u8; 64];

    if cfg.max_new_tokens > 0 && !cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        while generated.len() < cfg.max_new_tokens {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                break;
            }
            let step = generated.len();
            let guard_action = guard.as_deref().map(LoopGuard::next_action);
            if guard_action == Some(GuardAction::StopRepetition) {
                repetition_stopped = true;
                break;
            }

            let schema_active = automaton.is_some()
                && (!cfg.defer_schema_until_answer
                    || !guard.as_deref().is_some_and(LoopGuard::in_thinking));

            // Fast-forward deterministic forced spans from the grammar automaton via ff_tokens.
            if schema_active
                && matches!(guard_action, None | Some(GuardAction::Continue))
                && let Some(aut_ref) = automaton.as_deref_mut()
            {
                let remaining = cfg.max_new_tokens - generated.len();
                let forced_span = ff_tokens(aut_ref, vocab, remaining)
                    .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?;
                if !forced_span.is_empty() {
                    if step == 0 {
                        ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                        decode_start = Some(Instant::now());
                    }
                    let mut kv_sync_tokens = Vec::new();
                    if step > 0 {
                        kv_sync_tokens.push(
                            *generated
                                .last()
                                .expect("step > 0 implies generated non-empty"),
                        );
                    }
                    let sync_start_pos = if step == 0 {
                        prompt_ids.len()
                    } else {
                        prompt_ids.len() + generated.len() - 1
                    };
                    let mut emit_count = 0usize;
                    let mut stop_after = false;
                    for (idx, &ftok) in forced_span.iter().enumerate() {
                        if idx + 1 < forced_span.len() {
                            kv_sync_tokens.push(ftok);
                        }
                        generated.push(ftok);
                        suffix_drafter.push(ftok);
                        if track_history {
                            history.push(ftok);
                        }
                        ff_emitted += 1;
                        emit_count += 1;
                        let cont = on_token(ftok);
                        let piece = decode_piece(
                            ftok,
                            tokenizer,
                            &mut utf8_tail,
                            &mut utf8_len,
                            &mut piece_scratch,
                        );
                        if !piece.is_empty() {
                            suffix_drafter.observe_text(piece);
                        }
                        let mut guard_stop = false;
                        if let Some(g) = guard.as_deref_mut()
                            && g.observe_token(ftok, piece, true) == GuardAction::StopRepetition
                        {
                            repetition_stopped = true;
                            guard_stop = true;
                        }
                        if !cont
                            || guard_stop
                            || is_eos_token(ftok, cfg, tokenizer)
                            || generated.len() >= cfg.max_new_tokens
                        {
                            stop_after = true;
                            break;
                        }
                    }
                    if emit_count > 1 || (step > 0 && emit_count == 1) {
                        let need_kv = if step == 0 {
                            emit_count - 1
                        } else {
                            emit_count
                        };
                        if need_kv > 0 && !kv_sync_tokens.is_empty() {
                            let push_slice = &kv_sync_tokens[..need_kv.min(kv_sync_tokens.len())];
                            backend.verify_tokens_greedy(slot, sync_start_pos, push_slice)?;
                        }
                    }
                    if stop_after {
                        break;
                    }
                    continue;
                }
            }

            let active_bias = match guard_action {
                Some(GuardAction::BiasToken { token, bias }) => Some((token, bias)),
                _ => None,
            };
            let need_full = sampling.needs_full_logits(&history, active_bias)
                || sampling.has_xtc()
                || sampling.has_adaptive_p();
            let is_greedy = !sampling.temperature.is_finite()
                || sampling.temperature <= 0.0
                || sampling.top_k == 1;

            // Speculative drafting path (SuffixDrafter / Corpus / MTP) gated by AdaptiveDraftPolicy.
            if step > 0
                && cfg.enable_suffix_spec
                && is_greedy
                && !need_full
                && !schema_active
                && matches!(guard_action, None | Some(GuardAction::Continue))
            {
                let remaining = cfg.max_new_tokens - generated.len();
                let prev_tok = *generated
                    .last()
                    .expect("step > 0 implies generated non-empty");
                let cap = remaining.saturating_sub(1).min(policy.config().max_draft);
                let mut draft = suffix_drafter.propose(cap);
                if draft.len() < 2 && remaining >= 3 {
                    let mtp = backend.draft_mtp(prev_tok, cap.min(4))?;
                    if mtp.len() >= 2 {
                        draft = mtp;
                    }
                }
                if draft.len() >= 2 {
                    let confs: Vec<f32> = (0..draft.len())
                        .map(|i| (0.85_f32 - 0.04 * (i as f32)).clamp(0.4, 0.95))
                        .collect();
                    let chosen_k = if cfg.enable_adaptive_policy {
                        policy.select_draft_width(&confs, draft.len())
                    } else {
                        draft.len()
                    };
                    if chosen_k >= 2 {
                        draft.truncate(chosen_k);
                        let pos_before = prompt_ids.len() + generated.len() - 1;
                        let snap = backend.snapshot_and_restore_recurrent(slot, None)?;
                        let mut verify_batch = Vec::with_capacity(draft.len() + 1);
                        verify_batch.push(prev_tok);
                        verify_batch.extend_from_slice(&draft);
                        let round_t0 = Instant::now();
                        let targets =
                            backend.verify_tokens_greedy(slot, pos_before, &verify_batch)?;
                        let round_ms = round_t0.elapsed().as_secs_f64() * 1000.0;
                        if targets.len() < draft.len() {
                            return Err(RuntimeError::StateError(format!(
                                "verify_tokens_greedy returned {} targets < draft len {}",
                                targets.len(),
                                draft.len()
                            )));
                        }

                        let mut accepted = 0usize;
                        let mut stopped = false;
                        for (i, &d_tok) in draft.iter().enumerate() {
                            let t_tok = targets[i];
                            let matched = t_tok == d_tok;
                            generated.push(t_tok);
                            suffix_drafter.push(t_tok);
                            if track_history {
                                history.push(t_tok);
                            }
                            let cont = on_token(t_tok);
                            let piece = decode_piece(
                                t_tok,
                                tokenizer,
                                &mut utf8_tail,
                                &mut utf8_len,
                                &mut piece_scratch,
                            );
                            if !piece.is_empty() {
                                suffix_drafter.observe_text(piece);
                            }
                            if matched {
                                accepted += 1;
                            }
                            let mut guard_stop = false;
                            if let Some(g) = guard.as_deref_mut() {
                                match g.observe_token(t_tok, piece, false) {
                                    GuardAction::StopRepetition => {
                                        repetition_stopped = true;
                                        guard_stop = true;
                                    }
                                    GuardAction::Continue => {}
                                    GuardAction::ForceToken(_) | GuardAction::BiasToken { .. } => {
                                        break;
                                    }
                                }
                            }
                            if !cont
                                || guard_stop
                                || is_eos_token(t_tok, cfg, tokenizer)
                                || generated.len() >= cfg.max_new_tokens
                            {
                                stopped = true;
                                break;
                            }
                            if !matched {
                                break;
                            }
                        }

                        if !stopped
                            && accepted == draft.len()
                            && targets.len() > draft.len()
                            && generated.len() < cfg.max_new_tokens
                            && matches!(
                                guard.as_deref().map(LoopGuard::next_action),
                                None | Some(GuardAction::Continue)
                            )
                        {
                            let bonus = targets[draft.len()];
                            generated.push(bonus);
                            suffix_drafter.push(bonus);
                            if track_history {
                                history.push(bonus);
                            }
                            let cont = on_token(bonus);
                            let piece = decode_piece(
                                bonus,
                                tokenizer,
                                &mut utf8_tail,
                                &mut utf8_len,
                                &mut piece_scratch,
                            );
                            if !piece.is_empty() {
                                suffix_drafter.observe_text(piece);
                            }
                            if let Some(g) = guard.as_deref_mut()
                                && g.observe_token(bonus, piece, false) == GuardAction::StopRepetition
                            {
                                repetition_stopped = true;
                                stopped = true;
                            }
                            if !cont || is_eos_token(bonus, cfg, tokenizer) {
                                stopped = true;
                            }
                        }

                        if accepted < draft.len()
                            && let Some(snap_id) = snap
                        {
                            backend.snapshot_and_restore_recurrent(slot, Some(snap_id))?;
                        }
                        backend.rewind_slot(slot, pos_before + 1 + accepted)?;
                        spec_drafted += draft.len();
                        spec_accepted += accepted;
                        suffix_drafter.record_outcome(draft.len(), accepted);
                        if cfg.enable_adaptive_policy {
                            policy.observe_round(&confs[..draft.len()], accepted, round_ms);
                        }
                        if let Ok(tree_plan) =
                            SpecTreePlan::from_linear(prev_tok, SpecDrafterSource::Suffix, &draft)
                        {
                            let path = tree_plan.path_to_node(accepted);
                            voi_arbiter.observe_tree_round(
                                &tree_plan,
                                &path,
                                round_ms,
                                Some(0.0),
                                None,
                            );
                        }
                        if stopped {
                            break;
                        }
                        continue;
                    }
                }
            }

            // Standard 1-step decode path (honoring LoopGuard Force/Bias and schema mask).
            let plain_t0 = Instant::now();
            let (prev_tok_opt, row_or_pos) = if step == 0 {
                (None, last_row)
            } else {
                let prev_tok = *generated
                    .last()
                    .expect("step > 0 implies generated non-empty");
                (Some(prev_tok), prompt_ids.len() + generated.len() - 1)
            };

            let mut forced_override: Option<(u32, bool)> = None;
            if let Some(GuardAction::ForceToken(forced_tok)) = guard_action {
                if schema_active && let Some(aut_ref) = automaton.as_deref_mut() {
                    if aut_ref
                        .try_accept_token(forced_tok)
                        .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
                    {
                        forced_override = Some((forced_tok, false));
                    }
                } else {
                    forced_override = Some((forced_tok, false));
                }
            }

            let (tok, is_forced_schema) = if let Some(ov) = forced_override {
                if let Some(pt) = prev_tok_opt {
                    backend.verify_tokens_greedy(slot, row_or_pos, &[pt])?;
                }
                ov
            } else if schema_active && let Some(aut_ref) = automaton.as_deref_mut() {
                let bm_ref = bitmask.as_mut().expect("bitmask allocated with automaton");
                match aut_ref
                    .compute_mask_into(bm_ref)
                    .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
                {
                    MaskResult::Terminated => break,
                    MaskResult::ForcedTokens(ff) => {
                        let Some(&ftok) = ff.first() else {
                            break;
                        };
                        if !aut_ref
                            .try_accept_token(ftok)
                            .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
                        {
                            break;
                        }
                        if let Some(pt) = prev_tok_opt {
                            backend.verify_tokens_greedy(slot, row_or_pos, &[pt])?;
                        }
                        (ftok, true)
                    }
                    MaskResult::AllAllowed => {
                        backend.decode_step_logits(slot, prev_tok_opt, row_or_pos, &mut logits_buf)?;
                        let chosen = sample_logits_with_state(
                            &logits_buf,
                            None,
                            None,
                            &history,
                            sampling,
                            active_bias,
                            adaptive_p_state.as_mut(),
                            &mut rng,
                        )
                        .unwrap_or(0);
                        let _ = aut_ref.try_accept_token(chosen); // ignore: best-effort advance
                        (chosen, false)
                    }
                    MaskResult::Bitmask(_) => {
                        backend.decode_step_logits(slot, prev_tok_opt, row_or_pos, &mut logits_buf)?;
                        let chosen = sample_logits_with_state(
                            &logits_buf,
                            Some(bm_ref),
                            None,
                            &history,
                            sampling,
                            active_bias,
                            adaptive_p_state.as_mut(),
                            &mut rng,
                        )
                        .unwrap_or(0);
                        let _ = aut_ref.try_accept_token(chosen); // ignore: best-effort advance
                        (chosen, false)
                    }
                }
            } else if !need_full
                && sampling.top_k > 1
                && sampling.top_k <= cfg.max_gpu_topk
            {
                let (scores, ids) =
                    backend.decode_step_topk(slot, prev_tok_opt, row_or_pos, sampling.top_k)?;
                if !sampling.needs_full_logits(&history, active_bias) {
                    (sample_topk_candidates(&scores, &ids, sampling, &mut rng), false)
                } else {
                    match sample_topk_candidates_with_adjustments(
                        &scores,
                        &ids,
                        vocab,
                        &history,
                        sampling,
                        active_bias,
                        &mut rng,
                    ) {
                        TopKAdjustedOutcome::Picked(t) => (t, false),
                        TopKAdjustedOutcome::NeedFullLogits => {
                            backend.decode_step_logits(
                                slot,
                                prev_tok_opt,
                                row_or_pos,
                                &mut logits_buf,
                            )?;
                            let chosen = sample_logits_with_state(
                                &logits_buf,
                                None,
                                None,
                                &history,
                                sampling,
                                active_bias,
                                adaptive_p_state.as_mut(),
                                &mut rng,
                            )
                            .unwrap_or(0);
                            (chosen, false)
                        }
                    }
                }
            } else {
                backend.decode_step_logits(slot, prev_tok_opt, row_or_pos, &mut logits_buf)?;
                let chosen = sample_logits_with_state(
                    &logits_buf,
                    None,
                    None,
                    &history,
                    sampling,
                    active_bias,
                    adaptive_p_state.as_mut(),
                    &mut rng,
                )
                .unwrap_or(0);
                (chosen, false)
            };

            if step == 0 {
                ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                decode_start = Some(Instant::now());
            } else {
                let plain_ms = plain_t0.elapsed().as_secs_f64() * 1000.0;
                if cfg.enable_adaptive_policy {
                    policy.observe_plain_step(plain_ms);
                }
                let plain_plan = SpecTreePlan::plain_decode(prev_tok_opt.unwrap_or(0));
                voi_arbiter.observe_tree_round(&plain_plan, &[0], plain_ms, None, None);
            }

            generated.push(tok);
            suffix_drafter.push(tok);
            if track_history {
                history.push(tok);
            }
            let cont = on_token(tok);
            let piece = decode_piece(
                tok,
                tokenizer,
                &mut utf8_tail,
                &mut utf8_len,
                &mut piece_scratch,
            );
            if !piece.is_empty() {
                suffix_drafter.observe_text(piece);
            }
            if !cont || is_eos_token(tok, cfg, tokenizer) {
                break;
            }
            if let Some(g) = guard.as_deref_mut()
                && g.observe_token(tok, piece, is_forced_schema) == GuardAction::StopRepetition
            {
                repetition_stopped = true;
                break;
            }
        }
    }

    let final_ttft = ttft_ms.unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1000.0);
    let decode_ms = decode_start.map_or(0.0, |s| s.elapsed().as_secs_f64() * 1000.0);
    let decode_cnt = generated.len().saturating_sub(1);
    let decode_tps = if decode_cnt > 0 && decode_ms > 0.0 {
        (decode_cnt as f64) / (decode_ms / 1000.0)
    } else {
        0.0
    };
    let events = guard.map_or_else(Vec::new, |g| g.events().to_vec());

    Ok(GuardedStreamOutcome {
        tokens: generated,
        repetition_stopped,
        events,
        spec_drafted,
        spec_accepted,
        ff_emitted,
        ttft_ms: final_ttft,
        decode_ms,
        decode_tps,
        policy,
        ceiling_report: voi_arbiter.ceiling_report(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loop_guard::{LoopGuardConfig, ThinkingTags};
    use athanor_verify::automaton::{JsonSchemaAutomaton, JsonSchemaOptions, TokTrie};
    use std::collections::HashMap;

    type ScriptedNextFn = Box<dyn FnMut(&[u32]) -> usize>;

    struct MockDriverBackend {
        vocab_size: usize,
        slot_tokens: HashMap<usize, Vec<u32>>,
        snapshots: HashMap<u64, Vec<u32>>,
        next_snap_id: u64,
        mtp_proposal: Vec<u32>,
        scripted_next: ScriptedNextFn,
        verify_calls: usize,
        rewinds: usize,
    }

    impl MockDriverBackend {
        fn new<F>(vocab_size: usize, scripted_next: F) -> Self
        where
            F: FnMut(&[u32]) -> usize + 'static,
        {
            Self {
                vocab_size,
                slot_tokens: HashMap::new(),
                snapshots: HashMap::new(),
                next_snap_id: 1,
                mtp_proposal: Vec::new(),
                scripted_next: Box::new(scripted_next),
                verify_calls: 0,
                rewinds: 0,
            }
        }

        fn build_logits(&mut self, ctx: &[u32]) -> Vec<f32> {
            let winner = (self.scripted_next)(ctx).min(self.vocab_size - 1);
            let mut logits = vec![-2.0_f32; self.vocab_size];
            logits[winner] = 8.0;
            logits
        }
    }

    impl DecodeDriverBackend for MockDriverBackend {
        fn vocab_size(&self) -> usize {
            self.vocab_size
        }

        fn prefill_last_row(&mut self, slot: usize, prompt_ids: &[u32]) -> Result<usize, RuntimeError> {
            self.slot_tokens.insert(slot, prompt_ids.to_vec());
            Ok(prompt_ids.len() - 1)
        }

        fn decode_step_topk(
            &mut self,
            slot: usize,
            prev_tok: Option<u32>,
            _row_or_pos: usize,
            k: usize,
        ) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
            let mut logits = Vec::new();
            self.decode_step_logits(slot, prev_tok, 0, &mut logits)?;
            let mut pairs: Vec<(u32, f32)> = logits
                .iter()
                .enumerate()
                .map(|(i, &v)| (i as u32, v))
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
            pairs.truncate(k);
            Ok((
                pairs.iter().map(|p| p.1).collect(),
                pairs.iter().map(|p| p.0).collect(),
            ))
        }

        fn decode_step_logits(
            &mut self,
            slot: usize,
            prev_tok: Option<u32>,
            _row_or_pos: usize,
            out_logits: &mut Vec<f32>,
        ) -> Result<(), RuntimeError> {
            let seq = self.slot_tokens.entry(slot).or_default();
            if let Some(pt) = prev_tok {
                seq.push(pt);
            }
            let ctx = seq.clone();
            *out_logits = self.build_logits(&ctx);
            Ok(())
        }

        fn verify_tokens_greedy(
            &mut self,
            slot: usize,
            start_pos: usize,
            tokens: &[u32],
        ) -> Result<Vec<u32>, RuntimeError> {
            self.verify_calls += 1;
            {
                let seq = self.slot_tokens.entry(slot).or_default();
                seq.truncate(start_pos);
            }
            let mut out = Vec::with_capacity(tokens.len());
            for &tok in tokens {
                let ctx = {
                    let seq = self.slot_tokens.entry(slot).or_default();
                    seq.push(tok);
                    seq.clone()
                };
                let logits = self.build_logits(&ctx);
                let argmax = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0, |(idx, _)| idx as u32);
                out.push(argmax);
            }
            Ok(out)
        }

        fn rewind_slot(&mut self, slot: usize, new_len: usize) -> Result<(), RuntimeError> {
            self.rewinds += 1;
            if let Some(seq) = self.slot_tokens.get_mut(&slot) {
                seq.truncate(new_len);
            }
            Ok(())
        }

        fn snapshot_and_restore_recurrent(
            &mut self,
            slot: usize,
            restore_id: Option<u64>,
        ) -> Result<Option<u64>, RuntimeError> {
            match restore_id {
                None => {
                    let id = self.next_snap_id;
                    self.next_snap_id += 1;
                    let seq = self.slot_tokens.get(&slot).cloned().unwrap_or_default();
                    self.snapshots.insert(id, seq);
                    Ok(Some(id))
                }
                Some(id) => {
                    if let Some(saved) = self.snapshots.get(&id).cloned() {
                        self.slot_tokens.insert(slot, saved);
                    }
                    Ok(None)
                }
            }
        }

        fn draft_mtp(&mut self, _prev_tok: u32, max_draft: usize) -> Result<Vec<u32>, RuntimeError> {
            Ok(self.mtp_proposal.iter().copied().take(max_draft).collect())
        }
    }

    #[test]
    fn decode_driver_greedy_parity_and_suffix_spec_with_adaptive_backoff() {
        // Periodic sequence [10, 11, 12, 13] repeats cleanly so SuffixDrafter proposes & accepts.
        let prompt = vec![10, 11, 12, 13, 10, 11];
        let next_fn = move |ctx: &[u32]| -> usize {
            let last = *ctx.last().unwrap_or(&10);
            match last {
                10 => 11,
                11 => 12,
                12 => 13,
                _ => 10,
            }
        };

        let mut b_plain = MockDriverBackend::new(32, next_fn);
        let cfg_plain = DecodeDriverConfig {
            max_new_tokens: 16,
            enable_suffix_spec: false,
            ..Default::default()
        };
        let out_plain = run_guarded_stream::<_, JsonSchemaAutomaton, _>(
            &mut b_plain,
            0,
            &prompt,
            &cfg_plain,
            &SamplingParams::default(),
            None,
            None,
            None,
            None,
            |_| true,
        )
        .unwrap();

        let mut b_spec = MockDriverBackend::new(32, next_fn);
        let mut cfg_spec = DecodeDriverConfig {
            max_new_tokens: 16,
            enable_suffix_spec: true,
            enable_adaptive_policy: true,
            ..Default::default()
        };
        cfg_spec.adaptive_config.init_verify_base_ms = 0.01;
        cfg_spec.adaptive_config.init_per_draft_ms = 0.0001;
        let out_spec = run_guarded_stream::<_, JsonSchemaAutomaton, _>(
            &mut b_spec,
            0,
            &prompt,
            &cfg_spec,
            &SamplingParams::default(),
            None,
            None,
            None,
            None,
            |_| true,
        )
        .unwrap();

        assert_eq!(out_spec.tokens, out_plain.tokens);
        assert!(out_spec.spec_accepted >= 4);
        assert_eq!(out_spec.tokens[..4], vec![12, 13, 10, 11]);
        assert!(out_spec.ceiling_report.rounds > 0);
        assert!(out_spec.ceiling_report.total_tokens >= out_spec.tokens.len().saturating_sub(1));

        // Adversarial MTP misprediction causes AdaptiveDraftPolicy to calibrate downward / recover cleanly.
        let mut b_bad = MockDriverBackend::new(32, |ctx| {
            ((ctx.len() * 7 + 3) % 29) + 1
        });
        b_bad.mtp_proposal = vec![31, 31, 31, 31];
        let mut bad_cfg = DecodeDriverConfig {
            max_new_tokens: 12,
            enable_suffix_spec: true,
            enable_adaptive_policy: true,
            ..Default::default()
        };
        bad_cfg.adaptive_config.init_verify_base_ms = 1.0;
        bad_cfg.adaptive_config.init_per_draft_ms = 0.05;
        let out_bad = run_guarded_stream::<_, JsonSchemaAutomaton, _>(
            &mut b_bad,
            0,
            &[1, 2, 3, 4],
            &bad_cfg,
            &SamplingParams::default(),
            None,
            None,
            None,
            None,
            |_| true,
        )
        .unwrap();
        assert_eq!(out_bad.tokens.len(), 12);
        assert!(b_bad.rewinds > 0);
    }

    #[test]
    fn decode_driver_loop_guard_force_bias_abort_and_schema_ff_tokens() {
        // 1. LoopGuard budget reached forces close_tokens [9] then stops or exits thinking.
        let mut b_guard = MockDriverBackend::new(32, |_| 4);
        let tags = ThinkingTags {
            open_text: "<think>".into(),
            close_text: "</think>".into(),
            open_tokens: vec![8],
            close_tokens: vec![9],
        };
        let guard_cfg = LoopGuardConfig {
            thinking_budget: Some(2),
            ramp_steps: 0, // force immediately once budget reached
            output_cycle_min_pattern: 2,
            output_cycle_min_count: 3,
            check_interval: 1,
            ..Default::default()
        };
        let mut guard = LoopGuard::new(guard_cfg, tags, true);

        let drv_cfg = DecodeDriverConfig {
            max_new_tokens: 24,
            enable_suffix_spec: false,
            ..Default::default()
        };
        let res = run_guarded_stream::<_, JsonSchemaAutomaton, _>(
            &mut b_guard,
            0,
            &[8, 4],
            &drv_cfg,
            &SamplingParams::default(),
            None,
            Some(&mut guard),
            None,
            None,
            |_| true,
        )
        .unwrap();
        assert!(res.tokens.contains(&9), "expected forced close token 9: {:?}", res.tokens);
        assert!(res.repetition_stopped, "expected LoopGuard to abort repeating output");
        assert!(res.events.contains(&LoopEvent::ThinkingBudgetReached));
        assert!(res.events.contains(&LoopEvent::RepetitionDetected));

        // 2. Schema enforcement with deterministic ff_tokens fast-forwarding.
        let vocab_strs = ["<eos>", "{", "\"", "ok", ":", "true", "}"];
        let trie = Arc::new(TokTrie::from_strings(vocab_strs, &[0]).unwrap());
        let schema = r#"{"type":"object","properties":{"ok":{"const":true}},"required":["ok"],"additionalProperties":false}"#;
        let mut aut = JsonSchemaAutomaton::with_options(
            schema,
            Arc::clone(&trie),
            JsonSchemaOptions {
                allow_whitespace: false,
            },
        )
        .unwrap();
        // Scripted backend prefers invalid token 0 (<eos>) unless constrained by automaton/ff_tokens.
        let mut b_schema = MockDriverBackend::new(vocab_strs.len(), |_| 0);
        let schema_cfg = DecodeDriverConfig {
            max_new_tokens: 16,
            stop_on_eos: true,
            eos_token_ids: vec![0],
            enable_suffix_spec: false,
            ..Default::default()
        };
        let schema_res = run_guarded_stream(
            &mut b_schema,
            0,
            &[1],
            &schema_cfg,
            &SamplingParams::default(),
            Some(&mut aut),
            None,
            None,
            None,
            |_| true,
        )
        .unwrap();
        assert!(schema_res.ff_emitted >= 5);
        assert_eq!(schema_res.tokens, vec![1, 2, 3, 2, 4, 5, 6, 0]);
    }
}

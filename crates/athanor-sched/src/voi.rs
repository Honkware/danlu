use crate::SchedError;
use athanor_ir::plan::BatchLadder;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepUncertainty {
    pub logit_entropy: f32,
    pub top1_top2_margin: f32,
    pub draft_accept_ema: f32,
    pub last_accepted: usize,
    pub hidden_norm_delta: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiDecision {
    pub draft_block_b: usize,
    pub verifier_lookahead: usize,
    pub precision_tier: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoiConfig {
    pub cum_vt: f32,
    pub ladder_vt: f32,
    pub margin_warn: f32,
    pub margin_crit: f32,
    pub entropy_warn: f32,
    pub entropy_crit: f32,
    pub accept_crit: f32,
    pub norm_warn: f32,
    pub norm_crit: f32,
    pub ema_decay: f32,
    pub min_block_b: usize,
    pub max_block_b: usize,
}

impl Default for VoiConfig {
    fn default() -> Self {
        Self {
            cum_vt: 0.45,
            ladder_vt: 0.40,
            margin_warn: 0.15,
            margin_crit: 0.04,
            entropy_warn: 2.5,
            entropy_crit: 4.5,
            accept_crit: 0.20,
            norm_warn: 1.5,
            norm_crit: 3.0,
            ema_decay: 0.90,
            min_block_b: 1,
            max_block_b: 15,
        }
    }
}

pub struct VoiController {
    pub cfg: VoiConfig,
    ladder: Vec<u32>,
}

impl VoiController {
    pub fn new(cfg: VoiConfig) -> Result<Self, SchedError> {
        if cfg.max_block_b < cfg.min_block_b {
            return Err(SchedError::InvalidConfig(format!(
                "max_block_b {} < min_block_b {}",
                cfg.max_block_b, cfg.min_block_b
            )));
        }
        let max_lookahead = (cfg.max_block_b + 1) as u32;
        let mut ladder = BatchLadder::build(max_lookahead.max(1));
        if ladder.is_empty() {
            ladder.push(1);
        }
        Ok(Self { cfg, ladder })
    }

    pub fn ladder(&self) -> &[u32] {
        &self.ladder
    }

    /// Computes per-step max probabilities from `[steps, vocab_size]` logits using exact `T > 0`
    /// temperature scaling in `f64`.
    pub fn dflash2_sampled_max_probs(
        logits: &[f32],
        vocab_size: usize,
        temperature: f32,
        out: &mut Vec<f32>,
    ) -> Result<(), SchedError> {
        if vocab_size == 0 {
            return Err(SchedError::InvalidConfig("vocab_size must be > 0".into()));
        }
        if !logits.len().is_multiple_of(vocab_size) {
            return Err(SchedError::LengthMismatch {
                expected: logits.len().div_ceil(vocab_size) * vocab_size,
                got: logits.len(),
            });
        }
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(SchedError::InvalidConfig(format!(
                "invalid temperature {temperature}"
            )));
        }

        out.clear();
        let inv_temp = if temperature > 0.0 {
            1.0 / (temperature as f64)
        } else {
            1.0
        };

        for row in logits.chunks_exact(vocab_size) {
            let mut max_scaled = f64::NEG_INFINITY;
            for &raw in row {
                if raw.is_finite() {
                    let scaled = (raw as f64) * inv_temp;
                    if scaled > max_scaled {
                        max_scaled = scaled;
                    }
                }
            }
            if !max_scaled.is_finite() {
                out.push(0.0);
                continue;
            }
            let mut sum_exp = 0.0_f64;
            for &raw in row {
                if raw.is_finite() {
                    sum_exp += ((raw as f64) * inv_temp - max_scaled).exp();
                }
            }
            // Maximum entry has exp(0) = 1.0, so max probability is 1.0 / sum_exp.
            let max_p = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            out.push((max_p as f32).clamp(0.0, 1.0));
        }
        Ok(())
    }

    pub fn dflash2_selector_cum_vt(
        step_probs: &[f32],
        cum_vt: f32,
        min_b: usize,
        max_b: usize,
    ) -> usize {
        let cap = max_b.min(step_probs.len());
        let mut cum = 1.0_f64;
        let mut chosen = 0usize;
        let threshold = (cum_vt.clamp(0.0, 1.0)) as f64;

        for &p_raw in step_probs.iter().take(cap) {
            let p = if p_raw.is_finite() {
                (p_raw as f64).clamp(0.0, 1.0)
            } else {
                0.0
            };
            cum *= p;
            if cum >= threshold {
                chosen += 1;
            } else {
                break;
            }
        }
        chosen.clamp(min_b.min(cap), cap)
    }

    /// Snaps a candidate draft block size onto the discrete `BatchLadder` lookahead rungs
    /// under `ladder_vt`, returning `(draft_block_b, verifier_lookahead)`.
    pub fn ladder_vt(&self, step_probs: &[f32], target_b: usize) -> (usize, usize) {
        let desired_lookahead = (target_b + 1) as u32;
        let mut best_rung = self.ladder[0] as usize;
        let mut cum = 1.0_f64;
        let mut cum_len = 0usize;
        let threshold = self.cfg.ladder_vt.clamp(0.0, 1.0) as f64;

        for &rung in &self.ladder {
            let rung_usize = rung as usize;
            let need_b = rung_usize.saturating_sub(1);
            if rung <= desired_lookahead {
                best_rung = rung_usize;
                continue;
            }
            // Allow promoting one rung upward only if cumulative survival up to `need_b` clears ladder_vt.
            while cum_len < need_b && cum_len < step_probs.len() {
                let p = step_probs[cum_len];
                cum *= if p.is_finite() {
                    (p as f64).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                cum_len += 1;
            }
            if need_b <= step_probs.len() && need_b <= self.cfg.max_block_b && cum >= threshold {
                best_rung = rung_usize;
            }
            break;
        }

        let snapped_b = best_rung
            .saturating_sub(1)
            .clamp(self.cfg.min_block_b, self.cfg.max_block_b);
        (snapped_b, snapped_b + 1)
    }

    pub fn update_ema(&self, prev_ema: f32, accepted: usize, drafted: usize) -> f32 {
        if drafted == 0 {
            return prev_ema;
        }
        let rate = (accepted as f32 / drafted as f32).clamp(0.0, 1.0);
        let d = self.cfg.ema_decay.clamp(0.0, 0.9999);
        d * prev_ema + (1.0 - d) * rate
    }

    pub fn decide(&self, unc: &StepUncertainty, step_probs: &[f32]) -> VoiDecision {
        let base_b = Self::dflash2_selector_cum_vt(
            step_probs,
            self.cfg.cum_vt,
            self.cfg.min_block_b,
            self.cfg.max_block_b,
        );

        let non_finite = !unc.logit_entropy.is_finite()
            || !unc.top1_top2_margin.is_finite()
            || !unc.draft_accept_ema.is_finite()
            || !unc.hidden_norm_delta.is_finite();

        let crit = non_finite
            || (unc.top1_top2_margin <= self.cfg.margin_crit
                && unc.logit_entropy >= self.cfg.entropy_crit)
            || unc.draft_accept_ema < self.cfg.accept_crit
            || unc.hidden_norm_delta >= self.cfg.norm_crit;

        let warn = !crit
            && (unc.top1_top2_margin <= self.cfg.margin_warn
                || unc.logit_entropy >= self.cfg.entropy_warn
                || unc.hidden_norm_delta >= self.cfg.norm_warn
                || unc.last_accepted == 0);

        let (precision_tier, escalated_b) = if crit {
            (2u8, self.cfg.min_block_b)
        } else if warn {
            let shrunk = (base_b / 2).max(self.cfg.min_block_b);
            (1u8, shrunk)
        } else {
            (0u8, base_b)
        };

        let (mut draft_block_b, mut verifier_lookahead) = self.ladder_vt(step_probs, escalated_b);
        if precision_tier > 0 && draft_block_b > escalated_b {
            draft_block_b = escalated_b.max(self.cfg.min_block_b);
            verifier_lookahead = draft_block_b + 1;
        }
        VoiDecision {
            draft_block_b,
            verifier_lookahead,
            precision_tier,
        }
    }
}

/// Discounted conjugate Beta(alpha, beta) posterior over conditional token acceptance.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConjugateBeta {
    pub alpha: f64,
    pub beta: f64,
}

impl ConjugateBeta {
    pub fn from_prior(mean: f64, strength: f64) -> Self {
        let p = mean.clamp(0.01, 0.99);
        let s = strength.max(0.5);
        Self {
            alpha: p * s,
            beta: (1.0 - p) * s,
        }
    }

    #[inline]
    pub fn mean(&self) -> f64 {
        let denom = self.alpha + self.beta;
        if denom > 0.0 { self.alpha / denom } else { 0.5 }
    }

    pub fn observe(&mut self, accepted: bool, decay: f64, cap: f64) {
        let d = decay.clamp(0.5, 0.9999);
        self.alpha = self.alpha * d + if accepted { 1.0 } else { 0.0 };
        self.beta = self.beta * d + if accepted { 0.0 } else { 1.0 };
        let sum = self.alpha + self.beta;
        if sum > cap {
            let scale = cap / sum;
            self.alpha *= scale;
            self.beta *= scale;
        }
    }
}

pub const MAX_SPEC_TREE_NODES: usize = 16;
pub const SPEC_TREE_MAX_DEPTH: usize = 15;
pub const SPEC_DRAFTER_COUNT: usize = 4;
pub const TREE_VERIFY_WIDTHS: [usize; 5] = [1, 2, 4, 8, 16];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum SpecDrafterSource {
    Mtp = 0,
    DFlash2 = 1,
    Suffix = 2,
    CompanionDraft = 3,
}

impl SpecDrafterSource {
    pub const ALL: [Self; SPEC_DRAFTER_COUNT] = [
        Self::Mtp,
        Self::DFlash2,
        Self::Suffix,
        Self::CompanionDraft,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpecTreeNode {
    pub token_id: u32,
    pub parent_idx: i8,
    pub depth: u8,
    pub source: SpecDrafterSource,
    pub draft_prob: f32,
    pub cond_accept_prior: f32,
}

impl Default for SpecTreeNode {
    fn default() -> Self {
        Self {
            token_id: 0,
            parent_idx: -1,
            depth: 0,
            source: SpecDrafterSource::Suffix,
            draft_prob: 1.0,
            cond_accept_prior: 0.0,
        }
    }
}

impl SpecTreeNode {
    pub fn new(token_id: u32, parent_idx: i8, source: SpecDrafterSource) -> Self {
        Self {
            token_id,
            parent_idx,
            depth: if parent_idx < 0 { 0 } else { 1 },
            source,
            draft_prob: 1.0,
            cond_accept_prior: 0.0,
        }
    }

    pub fn with_probs(mut self, draft_prob: f32, cond_accept_prior: f32) -> Self {
        self.draft_prob = draft_prob;
        self.cond_accept_prior = cond_accept_prior;
        self
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpecTreePlan {
    pub node_count: usize,
    pub nodes: [SpecTreeNode; MAX_SPEC_TREE_NODES],
    pub parent_idx: [i8; MAX_SPEC_TREE_NODES],
    pub tree_mask: [u16; MAX_SPEC_TREE_NODES],
    pub depth: [u8; MAX_SPEC_TREE_NODES],
    pub primary_source: SpecDrafterSource,
    pub verify_width: usize,
    pub expected_accepted: f64,
    pub expected_round_ms: f64,
    pub expected_tok_per_ms: f64,
    pub bypassed: bool,
}

impl SpecTreePlan {
    pub fn plain_decode(root_token: u32) -> Self {
        let mut nodes = [SpecTreeNode::default(); MAX_SPEC_TREE_NODES];
        nodes[0] = SpecTreeNode {
            token_id: root_token,
            parent_idx: -1,
            depth: 0,
            source: SpecDrafterSource::Suffix,
            draft_prob: 1.0,
            cond_accept_prior: 1.0,
        };
        let mut parent_idx = [-1i8; MAX_SPEC_TREE_NODES];
        parent_idx[0] = -1;
        let mut tree_mask = [0u16; MAX_SPEC_TREE_NODES];
        tree_mask[0] = 1;
        let depth = [0u8; MAX_SPEC_TREE_NODES];
        Self {
            node_count: 1,
            nodes,
            parent_idx,
            tree_mask,
            depth,
            primary_source: SpecDrafterSource::Suffix,
            verify_width: 1,
            expected_accepted: 1.0,
            expected_round_ms: DEFAULT_TREE_VERIFY_MS[0],
            expected_tok_per_ms: 1.0 / DEFAULT_TREE_VERIFY_MS[0],
            bypassed: true,
        }
    }

    pub fn from_linear(
        root_token: u32,
        source: SpecDrafterSource,
        draft_tokens: &[u32],
    ) -> Result<Self, SchedError> {
        if draft_tokens.len() > SPEC_TREE_MAX_DEPTH {
            return Err(SchedError::InvalidConfig(format!(
                "linear draft length {} exceeds max {}",
                draft_tokens.len(),
                SPEC_TREE_MAX_DEPTH
            )));
        }
        let mut raw_nodes = Vec::with_capacity(1 + draft_tokens.len());
        raw_nodes.push(SpecTreeNode {
            token_id: root_token,
            parent_idx: -1,
            depth: 0,
            source,
            draft_prob: 1.0,
            cond_accept_prior: 1.0,
        });
        for (i, &tok) in draft_tokens.iter().enumerate() {
            raw_nodes.push(SpecTreeNode::new(tok, i as i8, source));
        }
        Self::from_nodes(&raw_nodes)
    }

    pub fn from_nodes(raw_nodes: &[SpecTreeNode]) -> Result<Self, SchedError> {
        if raw_nodes.is_empty() || raw_nodes.len() > MAX_SPEC_TREE_NODES {
            return Err(SchedError::InvalidConfig(format!(
                "spec tree node_count {} must be in 1..={MAX_SPEC_TREE_NODES}",
                raw_nodes.len()
            )));
        }
        if raw_nodes[0].parent_idx >= 0 {
            return Err(SchedError::InvalidConfig(
                "spec tree root node 0 must have parent_idx < 0".into(),
            ));
        }

        let mut nodes = [SpecTreeNode::default(); MAX_SPEC_TREE_NODES];
        let mut parent_idx = [-1i8; MAX_SPEC_TREE_NODES];
        let mut tree_mask = [0u16; MAX_SPEC_TREE_NODES];
        let mut depth = [0u8; MAX_SPEC_TREE_NODES];

        nodes[0] = raw_nodes[0];
        nodes[0].parent_idx = -1;
        nodes[0].depth = 0;
        parent_idx[0] = -1;
        tree_mask[0] = 1;
        depth[0] = 0;

        for (i, &raw) in raw_nodes.iter().enumerate().skip(1) {
            if raw.parent_idx < 0 || (raw.parent_idx as usize) >= i {
                return Err(SchedError::InvalidConfig(format!(
                    "spec tree node {i} has non-topological parent_idx {}",
                    raw.parent_idx
                )));
            }
            let p = raw.parent_idx as usize;
            let d = depth[p].checked_add(1).ok_or_else(|| {
                SchedError::InvalidConfig("spec tree depth overflow".into())
            })?;
            if (d as usize) > SPEC_TREE_MAX_DEPTH {
                return Err(SchedError::InvalidConfig(format!(
                    "spec tree depth {d} exceeds {SPEC_TREE_MAX_DEPTH}"
                )));
            }
            nodes[i] = raw;
            nodes[i].parent_idx = p as i8;
            nodes[i].depth = d;
            parent_idx[i] = p as i8;
            depth[i] = d;
            tree_mask[i] = tree_mask[p] | (1u16 << i);
        }

        let primary_source = raw_nodes.get(1).map_or(raw_nodes[0].source, |n| n.source);
        let node_count = raw_nodes.len();
        Ok(Self {
            node_count,
            nodes,
            parent_idx,
            tree_mask,
            depth,
            primary_source,
            verify_width: snap_tree_width(node_count),
            expected_accepted: 1.0,
            expected_round_ms: DEFAULT_TREE_VERIFY_MS[0],
            expected_tok_per_ms: 1.0 / DEFAULT_TREE_VERIFY_MS[0],
            bypassed: node_count <= 1,
        })
    }

    #[inline]
    pub fn draft_count(&self) -> usize {
        self.node_count.saturating_sub(1)
    }

    #[inline]
    pub fn active_nodes(&self) -> &[SpecTreeNode] {
        &self.nodes[..self.node_count]
    }

    pub fn tokens(&self) -> Vec<u32> {
        self.active_nodes().iter().map(|n| n.token_id).collect()
    }

    pub fn parent_idx_i32(&self) -> [i32; MAX_SPEC_TREE_NODES] {
        let mut out = [-1i32; MAX_SPEC_TREE_NODES];
        for (dst, &src) in out.iter_mut().zip(self.parent_idx.iter()).take(self.node_count) {
            *dst = src as i32;
        }
        out
    }

    pub fn path_to_node(&self, node_idx: usize) -> Vec<usize> {
        if node_idx >= self.node_count {
            return Vec::new();
        }
        let mut rev = Vec::with_capacity(self.depth[node_idx] as usize + 1);
        let mut cur = node_idx as i8;
        while cur >= 0 {
            let idx = cur as usize;
            rev.push(idx);
            cur = self.parent_idx[idx];
        }
        rev.reverse();
        rev
    }

    pub fn children_of(&self, parent: usize) -> Vec<usize> {
        if parent >= self.node_count {
            return Vec::new();
        }
        let target_p = parent as i8;
        (parent + 1..self.node_count)
            .filter(|&i| self.parent_idx[i] == target_p)
            .collect()
    }

    pub fn prefix_subtree(&self, keep_nodes: usize) -> Self {
        let keep = keep_nodes.clamp(1, self.node_count);
        if keep == 1 {
            return Self::plain_decode(self.nodes[0].token_id);
        }
        Self::from_nodes(&self.nodes[..keep])
            .unwrap_or_else(|_| Self::plain_decode(self.nodes[0].token_id))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpecTreeCandidate {
    pub plan: SpecTreePlan,
    pub draft_cost_ms_override: Option<f64>,
    pub can_prune_to_prefix: bool,
}

impl SpecTreeCandidate {
    pub fn from_tree(plan: SpecTreePlan) -> Self {
        Self {
            plan,
            draft_cost_ms_override: None,
            can_prune_to_prefix: true,
        }
    }

    pub fn from_linear(
        root_token: u32,
        source: SpecDrafterSource,
        draft_tokens: &[u32],
        confs: Option<&[f32]>,
    ) -> Result<Self, SchedError> {
        let mut plan = SpecTreePlan::from_linear(root_token, source, draft_tokens)?;
        if let Some(cs) = confs {
            for (i, &c) in cs.iter().enumerate().take(plan.draft_count()) {
                plan.nodes[i + 1].cond_accept_prior = c;
            }
        }
        Ok(Self {
            plan,
            draft_cost_ms_override: None,
            can_prune_to_prefix: true,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BayesianCeilingTracker {
    pub rounds: usize,
    pub total_tokens: usize,
    pub total_elapsed_ms: f64,
    pub bypass_rounds: usize,
    pub total_draft_accepted: usize,
    pub static_tokens_by_width: [usize; 5],
    pub static_elapsed_by_width: [f64; 5],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BayesianCeilingReport {
    pub rounds: usize,
    pub total_tokens: usize,
    pub total_elapsed_ms: f64,
    pub live_tok_per_s: f64,
    pub baseline_plain_tok_per_s: f64,
    pub speedup_vs_plain: f64,
    pub hindsight_best_width: usize,
    pub hindsight_best_tok_per_s: f64,
    pub live_vs_hindsight_ratio: f64,
    pub t_verify_ms: [f64; 5],
    pub verify_flatness_8_over_1: f64,
    pub verify_flatness_16_over_1: f64,
    pub bypass_rounds: usize,
    pub bypass_fraction: f64,
    pub mean_accepted_per_round: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpecArbiterPlan {
    PlainDecode,
    AutomatonForced { count: usize },
    DFlash1Hop { verify_width: usize },
    DFlashPlusSuffix { verify_width: usize, dflash_k: usize, suffix_k: usize },
    DFlash2Hop { verify_width: usize },
    SuffixOnly { verify_width: usize },
}

/// Bayesian Value-of-Information speculative arbiter maximizing E[accepted_tokens] / E[round_ms]
/// across captured CUDA graph widths {1, 4, 8, 12, 16} and Metal tree widths {1, 2, 4, 8, 16}.
const DEFAULT_VERIFY_MS: [f64; 5] = [2.25, 2.75, 3.45, 4.10, 4.75];
const DEFAULT_TREE_VERIFY_MS: [f64; 5] = [2.25, 2.38, 2.55, 2.85, 3.35];
const DEFAULT_DRAFTER_COST_MS: [f64; SPEC_DRAFTER_COUNT] = [0.45, 0.72, 0.02, 0.95];
const DEFAULT_POS_ACCEPT_EMA: [f64; 8] = [0.75, 0.62, 0.50, 0.40, 0.32, 0.25, 0.20, 0.16];
const DEFAULT_STEP_SLOPE_MS: f64 = (DEFAULT_VERIFY_MS[2] - DEFAULT_VERIFY_MS[0]) / 7.0;
const POS_ACCEPT_EMA_ALPHA: f64 = 0.20;

/// Expected tokens produced per speculative step (accepted draft tokens + 1 target token)
/// under geometric per-token acceptance probability `p`:
/// `E[tokens] = (1 - p^(k+1)) / (1 - p)`, with limit `k + 1` as `p -> 1`.
#[inline]
pub fn expected_accepted_tokens(accept_prob: f64, k: usize) -> f64 {
    let p = if accept_prob.is_finite() {
        accept_prob.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let q = 1.0 - p;
    if q < 1e-6 {
        let mut sum = 0.0_f64;
        let mut term = 1.0_f64;
        for _ in 0..=k {
            sum += term;
            term *= p;
        }
        sum
    } else {
        (1.0 - p.powi((k + 1) as i32)) / q
    }
}

/// Chooses `argmax_{k in min_k..=max_k} expected_accepted_tokens(p, k) / (verify_ms + k * draft_step_ms)`.
pub fn optimal_draft_k_for_rate(
    accept_prob: f64,
    verify_ms: f64,
    draft_step_ms: f64,
    min_k: usize,
    max_k: usize,
) -> usize {
    let lo = min_k.max(1);
    let hi = max_k.max(lo);
    let t_verify = if verify_ms.is_finite() && verify_ms > 0.0 {
        verify_ms
    } else {
        DEFAULT_VERIFY_MS[2]
    };
    let t_draft = if draft_step_ms.is_finite() && draft_step_ms > 0.0 {
        draft_step_ms
    } else {
        0.72
    };

    let mut best_k = lo;
    let mut best_rate = f64::NEG_INFINITY;
    for k in lo..=hi {
        let exp_tok = expected_accepted_tokens(accept_prob, k);
        let cost = (t_verify + (k as f64) * t_draft).max(1e-6);
        let rate = exp_tok / cost;
        if rate > best_rate {
            best_rate = rate;
            best_k = k;
        }
    }
    best_k
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct BayesianVoiArbiter {
    pub dflash_pos_post: [ConjugateBeta; 14],
    pub suffix_pos_post: [ConjugateBeta; 15],
    pub accept_post: ConjugateBeta,
    pub dflash_round_ms: f64,
    pub verify_ms: [f64; 5], // widths [1, 4, 8, 12, 16]
    pub has_obs: [bool; 5],
    pub has_dflash_obs: bool,
    pub posterior_decay: f64,
    pub two_hop_conf_threshold: f64,
    pub pos_accept_ema: [f64; 8],
    pub t1_ms: f64,
    pub step_slope_ms: f64,
    pub has_slope_obs: bool,
    pub drafter_depth_post: [[ConjugateBeta; SPEC_TREE_MAX_DEPTH]; SPEC_DRAFTER_COUNT],
    pub drafter_cost_ms: [f64; SPEC_DRAFTER_COUNT],
    pub has_drafter_cost_obs: [bool; SPEC_DRAFTER_COUNT],
    pub tree_verify_ms: [f64; 5],
    pub has_tree_verify_obs: [bool; 5],
    pub ceiling_tracker: BayesianCeilingTracker,
}

fn default_drafter_depth_post() -> [[ConjugateBeta; SPEC_TREE_MAX_DEPTH]; SPEC_DRAFTER_COUNT] {
    let dummy = ConjugateBeta::from_prior(0.5, 2.0);
    let mut out = [[dummy; SPEC_TREE_MAX_DEPTH]; SPEC_DRAFTER_COUNT];
    for d in 0..SPEC_TREE_MAX_DEPTH {
        let df = (0.90 - 0.048 * (d as f64)).clamp(0.24, 0.92);
        let mtp = (0.80 - 0.042 * (d as f64)).clamp(0.18, 0.85);
        let sfx = (0.78 - 0.036 * (d as f64)).clamp(0.24, 0.88);
        let cmp = (0.84 - 0.040 * (d as f64)).clamp(0.26, 0.88);
        out[SpecDrafterSource::Mtp.index()][d] = ConjugateBeta::from_prior(mtp, 3.5);
        out[SpecDrafterSource::DFlash2.index()][d] = ConjugateBeta::from_prior(df, 4.0);
        out[SpecDrafterSource::Suffix.index()][d] = ConjugateBeta::from_prior(sfx, 3.0);
        out[SpecDrafterSource::CompanionDraft.index()][d] = ConjugateBeta::from_prior(cmp, 3.5);
    }
    out
}

impl Default for BayesianVoiArbiter {
    fn default() -> Self {
        let df_priors = [
            0.90, 0.82, 0.74, 0.67, 0.61, 0.55, 0.50,
            0.46, 0.42, 0.38, 0.35, 0.32, 0.30, 0.28,
        ];
        let dflash_pos_post = df_priors.map(|p| ConjugateBeta::from_prior(p, 4.0));
        let mut suffix_pos_post = [ConjugateBeta::from_prior(0.65, 3.0); 15];
        for (i, slot) in suffix_pos_post.iter_mut().enumerate() {
            let prior = (0.78 - 0.035 * (i as f64)).clamp(0.25, 0.88);
            *slot = ConjugateBeta::from_prior(prior, 3.0);
        }
        Self {
            dflash_pos_post,
            suffix_pos_post,
            accept_post: ConjugateBeta::from_prior(0.65, 4.0),
            dflash_round_ms: 0.72,
            verify_ms: DEFAULT_VERIFY_MS,
            has_obs: [false; 5],
            has_dflash_obs: false,
            posterior_decay: 0.94,
            two_hop_conf_threshold: 0.22,
            pos_accept_ema: DEFAULT_POS_ACCEPT_EMA,
            t1_ms: DEFAULT_VERIFY_MS[0],
            step_slope_ms: DEFAULT_STEP_SLOPE_MS,
            has_slope_obs: false,
            drafter_depth_post: default_drafter_depth_post(),
            drafter_cost_ms: DEFAULT_DRAFTER_COST_MS,
            has_drafter_cost_obs: [false; SPEC_DRAFTER_COUNT],
            tree_verify_ms: DEFAULT_TREE_VERIFY_MS,
            has_tree_verify_obs: [false; 5],
            ceiling_tracker: BayesianCeilingTracker::default(),
        }
    }
}

impl BayesianVoiArbiter {
    pub fn width_cost_ms(&self, width: usize) -> f64 {
        match width {
            0..=1 => self.verify_ms[0],
            2..=4 => self.verify_ms[1],
            5..=8 => self.verify_ms[2],
            9..=12 => self.verify_ms[3],
            _ => self.verify_ms[4],
        }
    }

    pub fn update_step_cost(&mut self, width: usize, verify_ms: f64, dflash_ms: Option<f64>) {
        if verify_ms.is_finite() && verify_ms > 0.0 {
            let idx = match width {
                0..=1 => 0,
                2..=4 => 1,
                5..=8 => 2,
                9..=12 => 3,
                _ => 4,
            };
            if self.has_obs[idx] {
                self.verify_ms[idx] = 0.85 * self.verify_ms[idx] + 0.15 * verify_ms;
            } else {
                self.verify_ms[idx] = verify_ms;
                self.has_obs[idx] = true;
            }
            let (obs_sum, def_sum) = self
                .verify_ms
                .iter()
                .zip(DEFAULT_VERIFY_MS)
                .zip(self.has_obs)
                .filter(|((_, _), seen)| *seen)
                .fold((0.0_f64, 0.0_f64), |(o, d), ((cur, def), _)| (o + *cur, d + def));
            if def_sum > 0.0 {
                let scale = obs_sum / def_sum;
                for ((cur, def), seen) in self
                    .verify_ms
                    .iter_mut()
                    .zip(DEFAULT_VERIFY_MS)
                    .zip(self.has_obs)
                {
                    if !seen {
                        *cur = def * scale;
                    }
                }
                if width <= 1 && !self.has_slope_obs {
                    self.step_slope_ms = DEFAULT_STEP_SLOPE_MS * scale;
                }
            }
            self.t1_ms = self.verify_ms[0];
            if width > 1 {
                let obs_slope = ((verify_ms - self.t1_ms) / ((width - 1) as f64)).max(0.0);
                if self.has_obs[0] {
                    if self.has_slope_obs {
                        self.step_slope_ms = 0.85 * self.step_slope_ms + 0.15 * obs_slope;
                    } else {
                        self.step_slope_ms = obs_slope;
                        self.has_slope_obs = true;
                    }
                } else if !self.has_slope_obs {
                    self.step_slope_ms = obs_slope;
                }
            }
        }
        if let Some(df) = dflash_ms
            && df.is_finite()
            && df > 0.0
        {
            if self.has_dflash_obs {
                self.dflash_round_ms = 0.85 * self.dflash_round_ms + 0.15 * df;
            } else {
                self.dflash_round_ms = df;
                self.has_dflash_obs = true;
            }
        }
    }

    pub fn observe_dflash_round(&mut self, drafted: usize, accepted: usize) {
        let cap = 32.0;
        let used = drafted.min(self.dflash_pos_post.len());
        for (i, slot) in self.dflash_pos_post.iter_mut().take(used).enumerate() {
            if i < accepted {
                slot.observe(true, self.posterior_decay, cap);
                self.accept_post.observe(true, self.posterior_decay, cap);
            } else if i == accepted {
                slot.observe(false, self.posterior_decay, cap);
                self.accept_post.observe(false, self.posterior_decay, cap);
                break;
            }
        }
    }

    pub fn observe_round_positions(&mut self, drafted: usize, accepted: usize) {
        let acc = accepted.min(drafted);
        let used = drafted.min(self.pos_accept_ema.len());
        let decay = 1.0 - POS_ACCEPT_EMA_ALPHA;
        for (i, slot) in self.pos_accept_ema.iter_mut().take(used).enumerate() {
            if i < acc {
                *slot = decay * *slot + POS_ACCEPT_EMA_ALPHA;
            } else {
                *slot *= decay;
                break;
            }
        }
    }

    pub fn expected_tokens(&self, k: usize) -> f64 {
        let mut expected = 1.0_f64;
        let mut surv = 1.0_f64;
        let last_idx = self.pos_accept_ema.len() - 1;
        for i in 0..k {
            let raw = self.pos_accept_ema[i.min(last_idx)];
            let p = if raw.is_finite() {
                raw.clamp(0.0, 1.0)
            } else {
                0.0
            };
            surv *= p;
            expected += surv;
        }
        expected
    }

    pub fn estimated_round_ms(&self, k: usize) -> f64 {
        let base = if self.t1_ms.is_finite() && self.t1_ms > 0.0 {
            self.t1_ms
        } else {
            DEFAULT_VERIFY_MS[0]
        };
        if k <= 1 {
            return base;
        }
        let slope = if self.step_slope_ms.is_finite() && self.step_slope_ms >= 0.0 {
            self.step_slope_ms
        } else {
            DEFAULT_STEP_SLOPE_MS
        };
        base + ((k - 1) as f64) * slope
    }

    pub fn choose_verify_block_size(&self, allowed_blocks: &[usize]) -> usize {
        let mut best_block = 1usize;
        let mut best_rate = 1.0 / self.estimated_round_ms(1).max(1e-6);

        for &b in allowed_blocks {
            if b == 0 {
                continue;
            }
            let exp_tok = self.expected_tokens(b - 1);
            let round_ms = self.estimated_round_ms(b).max(1e-6);
            let rate = exp_tok / round_ms;
            if rate > best_rate || ((rate - best_rate).abs() <= 1e-12 && b < best_block) {
                best_rate = rate;
                best_block = b;
            }
        }
        best_block
    }

    /// Recommends the optimal speculative draft block length `k` in `min_k..=max_k`
    /// maximizing expected tokens per ms:
    /// `((1 - p^(k+1)) / (1 - p)) / (t_verify + k * t_draft)`
    /// using the live conjugate Beta posterior acceptance rate `p = alpha / (alpha + beta)`.
    pub fn recommended_draft_k(&self, min_k: usize, max_k: usize) -> usize {
        let p = self.accept_post.mean();
        optimal_draft_k_for_rate(p, self.verify_ms[2], self.dflash_round_ms, min_k, max_k)
    }

    pub fn observe_suffix_round(&mut self, drafted: usize, accepted: usize) {
        let cap = 32.0;
        for (i, slot) in self.suffix_pos_post.iter_mut().take(drafted).enumerate() {
            if i < accepted {
                slot.observe(true, self.posterior_decay, cap);
            } else if i == accepted {
                slot.observe(false, self.posterior_decay, cap);
                break;
            }
        }
    }

    pub fn expected_dflash_tokens(&self, k: usize, slot_probs: Option<&[f32]>) -> f64 {
        let mut expected = 1.0;
        let mut surv = 1.0;
        for (i, post) in self.dflash_pos_post.iter().take(k).enumerate() {
            let post_p = post.mean();
            let eff_p = if let Some(sp) = slot_probs
                && i < sp.len()
                && sp[i].is_finite()
            {
                let obs = (sp[i] as f64).clamp(0.05, 0.99);
                0.5 * post_p + 0.5 * obs
            } else {
                post_p
            };
            surv *= eff_p;
            expected += surv;
        }
        expected
    }

    pub fn choose_pre_draft(
        &self,
        forced_automaton_tokens: usize,
        suffix_only_k: usize,
        allow_dflash: bool,
    ) -> SpecArbiterPlan {
        if forced_automaton_tokens >= 2 {
            return SpecArbiterPlan::AutomatonForced {
                count: forced_automaton_tokens.min(15),
            };
        }
        let plain_rate = 1.0 / self.verify_ms[0].max(1e-3);
        let mut best_rate = plain_rate;
        let mut best_plan = SpecArbiterPlan::PlainDecode;

        if suffix_only_k > 0 {
            let mut surv = 1.0;
            let mut exp_tok = 1.0;
            for post in self.suffix_pos_post.iter().take(suffix_only_k.min(15)) {
                surv *= post.mean();
                exp_tok += surv;
            }
            let width = (suffix_only_k + 1).clamp(1, 16);
            let snapped = snap_width(width);
            let rate = exp_tok / self.width_cost_ms(snapped).max(1e-3);
            if rate > best_rate * 1.02 {
                best_rate = rate;
                best_plan = SpecArbiterPlan::SuffixOnly { verify_width: snapped };
            }
        }

        if allow_dflash {
            let exp_df = self.expected_dflash_tokens(7, None);
            let df_rate = exp_df / (self.verify_ms[2] + self.dflash_round_ms).max(1e-3);
            if df_rate > best_rate {
                return SpecArbiterPlan::DFlash1Hop { verify_width: 8 };
            }
        }
        best_plan
    }

    pub fn choose_post_dflash1(
        &self,
        slot_probs: &[f32],
        suffix_extend_k: usize,
        allow_two_hop: bool,
    ) -> SpecArbiterPlan {
        let mut prod_p = 1.0;
        for &p in slot_probs.iter().take(7) {
            if p.is_finite() {
                prod_p *= (p as f64).clamp(0.05, 1.0);
            }
        }

        let exp_7 = self.expected_dflash_tokens(7, Some(slot_probs));
        let mut best_rate = exp_7 / (self.verify_ms[2] + self.dflash_round_ms).max(1e-3);
        let mut best_plan = SpecArbiterPlan::DFlash1Hop { verify_width: 8 };

        if suffix_extend_k >= 2 {
            let use_suf = suffix_extend_k.min(8);
            let target_w = snap_width(8 + use_suf);
            let avail_suf = target_w.saturating_sub(8);
            let mut surv = 1.0;
            for &p in slot_probs.iter().take(7) {
                surv *= (p as f64).clamp(0.05, 0.99);
            }
            let mut exp_ext = exp_7;
            for post in self.suffix_pos_post.iter().take(avail_suf.min(15)) {
                surv *= post.mean();
                exp_ext += surv;
            }
            let rate_ext = exp_ext / (self.width_cost_ms(target_w) + self.dflash_round_ms).max(1e-3);
            if rate_ext > best_rate * 1.02 {
                best_rate = rate_ext;
                best_plan = SpecArbiterPlan::DFlashPlusSuffix {
                    verify_width: target_w,
                    dflash_k: 7,
                    suffix_k: avail_suf,
                };
            }
        }

        if allow_two_hop && prod_p >= self.two_hop_conf_threshold {
            let exp_14 = self.expected_dflash_tokens(14, Some(slot_probs));
            let rate_2hop = exp_14 / (self.verify_ms[4] + 2.0 * self.dflash_round_ms).max(1e-3);
            if rate_2hop > best_rate * 1.03 {
                return SpecArbiterPlan::DFlash2Hop { verify_width: 16 };
            }
        }

        best_plan
    }

    pub fn tree_verify_cost_ms(&self, width: usize) -> f64 {
        let w = width.clamp(1, MAX_SPEC_TREE_NODES);
        for (idx, &rung) in TREE_VERIFY_WIDTHS.iter().enumerate() {
            if w == rung {
                return self.tree_verify_ms[idx].max(1e-6);
            }
            if w < rung && idx > 0 {
                let w_lo = TREE_VERIFY_WIDTHS[idx - 1] as f64;
                let w_hi = rung as f64;
                let frac = ((w as f64) - w_lo) / (w_hi - w_lo);
                let lo_ms = self.tree_verify_ms[idx - 1];
                let hi_ms = self.tree_verify_ms[idx];
                return (lo_ms + frac * (hi_ms - lo_ms)).max(1e-6);
            }
        }
        self.tree_verify_ms[4].max(1e-6)
    }

    pub fn drafter_cost(&self, source: SpecDrafterSource) -> f64 {
        self.drafter_cost_ms[source.index()].max(0.0)
    }

    pub fn drafter_depth_accept_prob(&self, source: SpecDrafterSource, depth_1_based: usize) -> f64 {
        let idx = depth_1_based.saturating_sub(1).min(SPEC_TREE_MAX_DEPTH - 1);
        self.drafter_depth_post[source.index()][idx].mean()
    }

    pub fn observe_tree_verify_cost(
        &mut self,
        width: usize,
        verify_ms: f64,
        source: Option<SpecDrafterSource>,
        draft_ms: Option<f64>,
    ) {
        if verify_ms.is_finite() && verify_ms > 0.0 {
            let idx = tree_rung_idx(width);
            if self.has_tree_verify_obs[idx] {
                self.tree_verify_ms[idx] = 0.85 * self.tree_verify_ms[idx] + 0.15 * verify_ms;
            } else {
                self.tree_verify_ms[idx] = verify_ms;
                self.has_tree_verify_obs[idx] = true;
            }
            let (obs_sum, def_sum) = self
                .tree_verify_ms
                .iter()
                .zip(DEFAULT_TREE_VERIFY_MS)
                .zip(self.has_tree_verify_obs)
                .filter(|((_, _), seen)| *seen)
                .fold((0.0_f64, 0.0_f64), |(o, d), ((cur, def), _)| (o + *cur, d + def));
            if def_sum > 0.0 {
                let scale = obs_sum / def_sum;
                for ((cur, def), seen) in self
                    .tree_verify_ms
                    .iter_mut()
                    .zip(DEFAULT_TREE_VERIFY_MS)
                    .zip(self.has_tree_verify_obs)
                {
                    if !seen {
                        *cur = def * scale;
                    }
                }
            }
        }
        if let (Some(src), Some(dms)) = (source, draft_ms)
            && dms.is_finite()
            && dms >= 0.0
        {
            let s_idx = src.index();
            if self.has_drafter_cost_obs[s_idx] {
                self.drafter_cost_ms[s_idx] = 0.85 * self.drafter_cost_ms[s_idx] + 0.15 * dms;
            } else {
                self.drafter_cost_ms[s_idx] = dms;
                self.has_drafter_cost_obs[s_idx] = true;
            }
        }
    }

    pub fn score_tree_plan(&self, plan: &mut SpecTreePlan, draft_cost_override: Option<f64>) {
        if plan.node_count <= 1 {
            let t1 = self.tree_verify_cost_ms(1);
            plan.verify_width = 1;
            plan.expected_accepted = 1.0;
            plan.expected_round_ms = t1;
            plan.expected_tok_per_ms = 1.0 / t1;
            plan.bypassed = true;
            return;
        }

        let mut surv = [0.0_f64; MAX_SPEC_TREE_NODES];
        let mut sibling_used = [0.0_f64; MAX_SPEC_TREE_NODES];
        let mut first_child_q = [0.0_f64; MAX_SPEC_TREE_NODES];
        surv[0] = 1.0;
        let mut expected = 1.0_f64;

        for i in 1..plan.node_count {
            let node = plan.nodes[i];
            let p = plan.parent_idx[i] as usize;
            let d = (node.depth as usize).max(1);
            let post_p = self.drafter_depth_accept_prob(node.source, d);
            let q_node = if node.draft_prob.is_finite() && node.draft_prob > 0.0 {
                (node.draft_prob as f64).clamp(0.01, 1.0)
            } else {
                1.0
            };

            let raw_p = if node.cond_accept_prior.is_finite() && node.cond_accept_prior > 0.0 {
                0.5 * post_p + 0.5 * (node.cond_accept_prior as f64).clamp(0.01, 0.99)
            } else if first_child_q[p] <= 0.0 {
                post_p
            } else {
                post_p * (q_node / first_child_q[p]).clamp(0.05, 1.0)
            };

            if first_child_q[p] <= 0.0 {
                first_child_q[p] = q_node;
            }
            let rem = (1.0 - sibling_used[p]).max(0.0);
            let eff_p = raw_p.clamp(0.0, 0.99).min(rem);
            sibling_used[p] += eff_p;
            surv[i] = surv[p] * eff_p;
            expected += surv[i];
        }

        let t_draft = draft_cost_override
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or_else(|| self.drafter_cost(plan.primary_source));
        let t_verify = self.tree_verify_cost_ms(plan.node_count);
        let round_ms = (t_draft + t_verify).max(1e-6);

        plan.verify_width = snap_tree_width(plan.node_count);
        plan.expected_accepted = expected;
        plan.expected_round_ms = round_ms;
        plan.expected_tok_per_ms = expected / round_ms;
        plan.bypassed = false;
    }

    /// Selects the highest-throughput tree plan across all candidate drafters and valid pruned
    /// prefixes, automatically falling back to `k = 0` plain decode (`bypassed = true`) when
    /// speculation cannot beat plain decode throughput `1 / T_verify(1)`.
    pub fn choose_optimal_plan(
        &self,
        root_token: u32,
        candidates: &[SpecTreeCandidate],
    ) -> SpecTreePlan {
        let mut best = SpecTreePlan::plain_decode(root_token);
        self.score_tree_plan(&mut best, None);
        let plain_rate = best.expected_tok_per_ms;

        for cand in candidates {
            if cand.plan.node_count <= 1 {
                continue;
            }
            let min_keep = if cand.can_prune_to_prefix {
                2
            } else {
                cand.plan.node_count
            };
            for keep in min_keep..=cand.plan.node_count {
                let mut sub = if keep == cand.plan.node_count {
                    cand.plan.clone()
                } else {
                    cand.plan.prefix_subtree(keep)
                };
                self.score_tree_plan(&mut sub, cand.draft_cost_ms_override);
                // Require a small 1% net throughput margin before leaving plain decode.
                let beats_plain = sub.expected_tok_per_ms > plain_rate * 1.01;
                if beats_plain
                    && (sub.expected_tok_per_ms > best.expected_tok_per_ms + 1e-12
                        || ((sub.expected_tok_per_ms - best.expected_tok_per_ms).abs() <= 1e-12
                            && sub.node_count < best.node_count))
                {
                    best = sub;
                }
            }
        }
        best
    }

    pub fn observe_tree_round(
        &mut self,
        plan: &SpecTreePlan,
        accepted_node_path: &[usize],
        verify_ms: f64,
        draft_ms: Option<f64>,
        potential_match_depth: Option<usize>,
    ) {
        let cap = 32.0;
        let actual_path: &[usize] = if accepted_node_path.is_empty() {
            &[0]
        } else {
            accepted_node_path
        };

        // Update depth posteriors for every accepted draft node after root 0.
        for &node_idx in actual_path.iter().skip(1) {
            if node_idx < plan.node_count {
                let node = plan.nodes[node_idx];
                let d_idx = (node.depth as usize).saturating_sub(1).min(SPEC_TREE_MAX_DEPTH - 1);
                self.drafter_depth_post[node.source.index()][d_idx]
                    .observe(true, self.posterior_decay, cap);
                self.accept_post.observe(true, self.posterior_decay, cap);
                match node.source {
                    SpecDrafterSource::DFlash2 => {
                        if d_idx < self.dflash_pos_post.len() {
                            self.dflash_pos_post[d_idx].observe(true, self.posterior_decay, cap);
                        }
                    }
                    SpecDrafterSource::Suffix => {
                        if d_idx < self.suffix_pos_post.len() {
                            self.suffix_pos_post[d_idx].observe(true, self.posterior_decay, cap);
                        }
                    }
                    SpecDrafterSource::Mtp | SpecDrafterSource::CompanionDraft => {}
                }
            }
        }

        // Observe rejections on unaccepted children of the final accepted node.
        if let Some(&last_acc) = actual_path.last() {
            for child_idx in plan.children_of(last_acc) {
                let node = plan.nodes[child_idx];
                let d_idx = (node.depth as usize).saturating_sub(1).min(SPEC_TREE_MAX_DEPTH - 1);
                self.drafter_depth_post[node.source.index()][d_idx]
                    .observe(false, self.posterior_decay, cap);
                self.accept_post.observe(false, self.posterior_decay, cap);
                match node.source {
                    SpecDrafterSource::DFlash2 => {
                        if d_idx < self.dflash_pos_post.len() {
                            self.dflash_pos_post[d_idx].observe(false, self.posterior_decay, cap);
                        }
                    }
                    SpecDrafterSource::Suffix => {
                        if d_idx < self.suffix_pos_post.len() {
                            self.suffix_pos_post[d_idx].observe(false, self.posterior_decay, cap);
                        }
                    }
                    SpecDrafterSource::Mtp | SpecDrafterSource::CompanionDraft => {}
                }
            }
        }

        let obs_draft_ms = draft_ms.unwrap_or(0.0).max(0.0);
        let obs_verify_ms = if verify_ms.is_finite() && verify_ms > 0.0 {
            verify_ms
        } else {
            self.tree_verify_cost_ms(plan.node_count)
        };
        let src_opt = (!plan.bypassed && plan.node_count > 1).then_some(plan.primary_source);
        self.observe_tree_verify_cost(plan.node_count, obs_verify_ms, src_opt, draft_ms);
        self.update_step_cost(plan.node_count, obs_verify_ms, src_opt.and(draft_ms));

        let accepted_draft = actual_path.len().saturating_sub(1);
        let emitted = 1 + accepted_draft;
        self.ceiling_tracker.rounds += 1;
        self.ceiling_tracker.total_tokens += emitted;
        self.ceiling_tracker.total_elapsed_ms += obs_verify_ms + obs_draft_ms;
        self.ceiling_tracker.total_draft_accepted += accepted_draft;
        if plan.bypassed || plan.node_count <= 1 {
            self.ceiling_tracker.bypass_rounds += 1;
        }

        let max_oracle_match = potential_match_depth.unwrap_or(accepted_draft);
        let round_draft_cost = if plan.bypassed {
            self.drafter_cost(plan.primary_source)
        } else {
            obs_draft_ms
        };
        for (rung_idx, &w) in TREE_VERIFY_WIDTHS.iter().enumerate() {
            let static_acc = if w <= 1 {
                0
            } else {
                max_oracle_match.min(w - 1)
            };
            let static_draft_ms = if w <= 1 { 0.0 } else { round_draft_cost };
            let static_verify_ms = if w == plan.node_count {
                obs_verify_ms
            } else {
                self.tree_verify_cost_ms(w)
            };
            self.ceiling_tracker.static_tokens_by_width[rung_idx] += 1 + static_acc;
            self.ceiling_tracker.static_elapsed_by_width[rung_idx] +=
                static_verify_ms + static_draft_ms;
        }
    }

    pub fn ceiling_report(&self) -> BayesianCeilingReport {
        let tr = &self.ceiling_tracker;
        let t_verify_ms = self.tree_verify_ms;
        let baseline_plain_tok_per_s = 1000.0 / t_verify_ms[0].max(1e-6);
        let live_tok_per_s = if tr.total_elapsed_ms > 0.0 {
            (tr.total_tokens as f64) * 1000.0 / tr.total_elapsed_ms
        } else {
            baseline_plain_tok_per_s
        };
        let speedup_vs_plain = live_tok_per_s / baseline_plain_tok_per_s.max(1e-6);

        let mut hindsight_best_width = 1usize;
        let mut hindsight_best_tok_per_s = baseline_plain_tok_per_s;
        if tr.rounds > 0 {
            hindsight_best_tok_per_s = 0.0;
            for (idx, &w) in TREE_VERIFY_WIDTHS.iter().enumerate() {
                let ms = tr.static_elapsed_by_width[idx];
                let tps = if ms > 0.0 {
                    (tr.static_tokens_by_width[idx] as f64) * 1000.0 / ms
                } else {
                    0.0
                };
                if tps > hindsight_best_tok_per_s {
                    hindsight_best_tok_per_s = tps;
                    hindsight_best_width = w;
                }
            }
        }
        let live_vs_hindsight_ratio = if hindsight_best_tok_per_s > 0.0 {
            live_tok_per_s / hindsight_best_tok_per_s
        } else {
            1.0
        };
        let t1 = t_verify_ms[0].max(1e-6);
        let verify_flatness_8_over_1 = t_verify_ms[3] / t1;
        let verify_flatness_16_over_1 = t_verify_ms[4] / t1;
        let bypass_fraction = if tr.rounds > 0 {
            (tr.bypass_rounds as f64) / (tr.rounds as f64)
        } else {
            0.0
        };
        let mean_accepted_per_round = if tr.rounds > 0 {
            (tr.total_tokens as f64) / (tr.rounds as f64)
        } else {
            1.0
        };

        BayesianCeilingReport {
            rounds: tr.rounds,
            total_tokens: tr.total_tokens,
            total_elapsed_ms: tr.total_elapsed_ms,
            live_tok_per_s,
            baseline_plain_tok_per_s,
            speedup_vs_plain,
            hindsight_best_width,
            hindsight_best_tok_per_s,
            live_vs_hindsight_ratio,
            t_verify_ms,
            verify_flatness_8_over_1,
            verify_flatness_16_over_1,
            bypass_rounds: tr.bypass_rounds,
            bypass_fraction,
            mean_accepted_per_round,
        }
    }

    pub fn reset_ceiling_tracker(&mut self) {
        self.ceiling_tracker = BayesianCeilingTracker::default();
    }
}

fn tree_rung_idx(width: usize) -> usize {
    match width {
        0..=1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        _ => 4,
    }
}

fn snap_tree_width(w: usize) -> usize {
    match w {
        0..=1 => 1,
        2 => 2,
        3..=4 => 4,
        5..=8 => 8,
        _ => 16,
    }
}

fn snap_width(w: usize) -> usize {
    if w <= 1 {
        1
    } else if w <= 4 {
        4
    } else if w <= 8 {
        8
    } else if w <= 12 {
        12
    } else {
        16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oracle_expected_accepted_tokens_matches_geometric_sum() {
        for &p in &[0.0, 0.35, 0.5, 0.85, 0.9999999999, 1.0] {
            for k in 1..=8 {
                let mut direct = 0.0_f64;
                let mut term = 1.0_f64;
                for _ in 0..=k {
                    direct += term;
                    term *= p;
                }
                let formula = expected_accepted_tokens(p, k);
                assert!(
                    (formula - direct).abs() < 1e-9,
                    "p={p} k={k}: formula={formula} direct={direct}"
                );
            }
        }
    }

    #[test]
    fn recommended_draft_k_adapts_from_low_prose_to_high_code_acceptance() {
        let low = BayesianVoiArbiter {
            accept_post: ConjugateBeta::from_prior(0.35, 20.0),
            ..Default::default()
        };
        let low_k = low.recommended_draft_k(1, 8);
        assert!(
            (1..=2).contains(&low_k),
            "expected short block k in 1..=2 for p=0.35, got {low_k}"
        );

        let high = BayesianVoiArbiter {
            accept_post: ConjugateBeta::from_prior(0.85, 20.0),
            ..Default::default()
        };
        let high_k = high.recommended_draft_k(1, 8);
        assert!(
            (5..=8).contains(&high_k),
            "expected expanded block k in 5..=8 for p=0.85, got {high_k}"
        );
        assert!(high_k > low_k);

        // Live observations shrink k on repeated rejections and expand k on full-block accepts.
        let mut live = BayesianVoiArbiter::default();
        for _ in 0..8 {
            live.observe_dflash_round(4, 0);
        }
        let after_rejects = live.recommended_draft_k(1, 8);
        assert!(
            (1..=2).contains(&after_rejects),
            "expected short k after rejections, got {after_rejects}"
        );

        for _ in 0..6 {
            live.observe_dflash_round(6, 6);
        }
        let after_accepts = live.recommended_draft_k(1, 8);
        assert!(
            (5..=8).contains(&after_accepts),
            "expected long k after full-block accepts, got {after_accepts}"
        );
    }

    #[test]
    fn recommended_draft_k_respects_bounds_and_extremes() {
        let mut arb = BayesianVoiArbiter {
            accept_post: ConjugateBeta::from_prior(0.01, 50.0),
            ..Default::default()
        };
        assert_eq!(arb.recommended_draft_k(2, 6), 2);

        arb.accept_post = ConjugateBeta::from_prior(0.99, 50.0);
        assert_eq!(arb.recommended_draft_k(2, 6), 6);

        // Degenerate min > max clamps cleanly to min_k.
        assert_eq!(arb.recommended_draft_k(5, 3), 5);
    }

    #[test]
    fn observe_round_positions_and_expected_tokens_oracle() {
        let mut arb = BayesianVoiArbiter::default();
        let init = arb.pos_accept_ema;
        arb.observe_round_positions(7, 3);

        let decay = 1.0 - POS_ACCEPT_EMA_ALPHA;
        for (&got, &prev) in arb.pos_accept_ema[..3].iter().zip(&init[..3]) {
            let want = decay * prev + POS_ACCEPT_EMA_ALPHA;
            assert!((got - want).abs() < 1e-12);
        }
        assert!((arb.pos_accept_ema[3] - decay * init[3]).abs() < 1e-12);
        for (&got, &prev) in arb.pos_accept_ema[4..8].iter().zip(&init[4..8]) {
            assert!((got - prev).abs() < 1e-12);
        }

        // Oracle check: expected_tokens(k) == 1 + sum_{i=0..k-1} prod_{j=0..i} pos_accept_ema[j]
        assert!((arb.expected_tokens(0) - 1.0).abs() < 1e-12);
        for k in 1..=8 {
            let mut oracle = 1.0_f64;
            for i in 0..k {
                let mut prod = 1.0_f64;
                for &p in &arb.pos_accept_ema[..=i] {
                    prod *= p;
                }
                oracle += prod;
            }
            assert!(
                (arb.expected_tokens(k) - oracle).abs() < 1e-12,
                "k={k}: got={} oracle={oracle}",
                arb.expected_tokens(k)
            );
        }
    }

    #[test]
    fn choose_verify_block_size_high_acceptance_code_selects_max_block() {
        let mut arb = BayesianVoiArbiter::default();
        arb.update_step_cost(1, 2.0, None);
        arb.update_step_cost(8, 3.4, None);
        assert!((arb.t1_ms - 2.0).abs() < 1e-9);
        assert!((arb.step_slope_ms - 0.2).abs() < 1e-9);
        assert!((arb.estimated_round_ms(1) - 2.0).abs() < 1e-9);
        assert!((arb.estimated_round_ms(4) - 2.6).abs() < 1e-9);
        assert!((arb.estimated_round_ms(8) - 3.4).abs() < 1e-9);

        for _ in 0..24 {
            arb.observe_round_positions(7, 7);
        }
        let chosen = arb.choose_verify_block_size(&[1, 2, 4, 6, 8]);
        assert_eq!(chosen, 8);
    }

    #[test]
    fn choose_verify_block_size_medium_prose_selects_intermediate_block() {
        let mut arb = BayesianVoiArbiter::default();
        arb.update_step_cost(1, 2.25, None);
        arb.update_step_cost(8, 3.45, None);

        for round in 0..24 {
            let accepted = if round % 2 == 0 { 2 } else { 3 };
            arb.observe_round_positions(7, accepted);
        }
        let chosen = arb.choose_verify_block_size(&[1, 2, 4, 6, 8]);
        assert_eq!(chosen, 4);
    }

    #[test]
    fn choose_verify_block_size_low_acceptance_or_steep_slope_falls_back_to_plain_decode() {
        let mut low_acc = BayesianVoiArbiter::default();
        low_acc.update_step_cost(1, 2.25, None);
        low_acc.update_step_cost(8, 3.45, None);
        for _ in 0..20 {
            low_acc.observe_round_positions(7, 0);
        }
        assert_eq!(low_acc.choose_verify_block_size(&[1, 2, 4, 6, 8]), 1);
        assert_eq!(low_acc.choose_verify_block_size(&[2, 4, 6, 8]), 1);
        assert_eq!(low_acc.choose_verify_block_size(&[]), 1);

        let mut steep = BayesianVoiArbiter::default();
        steep.update_step_cost(1, 2.0, None);
        steep.update_step_cost(8, 16.0, None);
        assert!((steep.step_slope_ms - 2.0).abs() < 1e-9);
        assert_eq!(steep.choose_verify_block_size(&[1, 2, 4, 6, 8]), 1);
    }
}

use crate::SchedError;
use crate::voi::SpecTreePlan;
use danlu_ir::quant::{DraftPlan, HarvestMode};
use serde::{Deserialize, Serialize};

pub const TOPK_EMPTY_SLOT: u32 = u32::MAX;
const SAM_HASH_THRESHOLD: usize = 64;
const SAM_NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f64_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Stateless 10-round Philox-4x32 counter PRNG for deterministic Gumbel coupling.
#[inline]
pub fn philox4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    const M0: u32 = 0xD251_1F53;
    const M1: u32 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;

    for _ in 0..10 {
        let p0 = (M0 as u64).wrapping_mul(ctr[0] as u64);
        let p1 = (M1 as u64).wrapping_mul(ctr[2] as u64);
        let hi0 = (p0 >> 32) as u32;
        let lo0 = p0 as u32;
        let hi1 = (p1 >> 32) as u32;
        let lo1 = p1 as u32;
        ctr = [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0];
        key[0] = key[0].wrapping_add(W0);
        key[1] = key[1].wrapping_add(W1);
    }
    ctr
}

#[inline]
pub fn philox_gumbel(seed: u64, pos: u64, target_token_id: u32) -> f64 {
    let ctr = [
        pos as u32,
        (pos >> 32) as u32,
        target_token_id,
        0xA74A_9024,
    ];
    let key = [seed as u32, (seed >> 32) as u32];
    let out = philox4x32_10(ctr, key);
    let bits = ((out[0] as u64) << 32) | (out[1] as u64);
    // Clamp strictly inside (0, 1) so -ln(-ln(u)) stays finite.
    let numer = (bits >> 11).max(1) as f64;
    let u = numer / ((1u64 << 53) as f64);
    -(-u.ln()).ln()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DrafterKind {
    SuffixSam,
    DFlash2,
    DFlashXPress,
    TrimmedMtp,
}

#[derive(Clone, Copy, Debug)]
pub enum DraftSupport<'a> {
    OneHot,
    Sparse {
        ids: &'a [u32],
        probs: &'a [f32],
        k: usize,
    },
    Dense {
        probs: &'a [f32],
        d2t: Option<&'a [u32]>,
    },
    GumbelCoupled {
        base_pos: u64,
        seed: u64,
    },
}

#[derive(Default)]
pub struct DraftScratch {
    pub tokens: Vec<u32>,
    pub sparse_ids: Vec<u32>,
    pub sparse_probs: Vec<f32>,
    pub dense_probs: Vec<f32>,
    pub confidence: Vec<f32>,
    pub hidden_work: Vec<f32>,
    pub conv_work: Vec<f32>,
    pub bottleneck_a: Vec<f32>,
    pub bottleneck_b: Vec<f32>,
    pub logits_work: Vec<f32>,
    pub residual_f64: Vec<f64>,
    pub prev_tokens: Vec<u32>,
    pub step_ids: Vec<u32>,
    pub step_probs: Vec<f32>,
    pub d2t_buf: Vec<u32>,
}

impl DraftScratch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear_outputs(&mut self) {
        self.tokens.clear();
        self.sparse_ids.clear();
        self.sparse_probs.clear();
        self.dense_probs.clear();
        self.confidence.clear();
        self.d2t_buf.clear();
    }
}

pub struct VerifyContext<'a> {
    pub prefix_tokens: &'a [u32],
    pub hidden_states: Option<&'a [f32]>,
    pub hidden_dim: usize,
    pub seed: u64,
    pub base_pos: u64,
    pub greedy: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct DraftOutput<'a> {
    pub kind: DrafterKind,
    pub tokens: &'a [u32],
    pub support: DraftSupport<'a>,
    pub confidence: &'a [f32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyOutcome {
    pub accepted_count: usize,
    pub correction_token: u32,
}

pub trait Drafter {
    fn kind(&self) -> DrafterKind;
    fn reset(&mut self);
    fn on_accept(&mut self, accepted_tokens: &[u32]) -> Result<(), SchedError>;
    fn on_rewind(&mut self, keep_prefix_len: usize) -> Result<(), SchedError>;
    fn draft<'a>(
        &mut self,
        ctx: &VerifyContext<'_>,
        max_draft_tokens: usize,
        scratch: &'a mut DraftScratch,
    ) -> Result<DraftOutput<'a>, SchedError>;
}

/// Online suffix automaton using SoA storage: O(1) root array, intrusive edge list (< 64),
/// and open-addressed power-of-two hash index (>= 64).
pub struct SuffixSamDrafter {
    vocab_size: usize,
    history: Vec<u32>,
    last_state: u32,
    len: Vec<u32>,
    link: Vec<i32>,
    first_pos: Vec<u32>,
    prev_pos: Vec<u32>,
    last_pos: Vec<u32>,
    out_deg: Vec<u16>,
    state_head: Vec<u32>,
    hash_idx: Vec<u32>,
    root_next: Vec<u32>,
    edge_tok: Vec<u32>,
    edge_dst: Vec<u32>,
    edge_next: Vec<u32>,
    hash_tables: Vec<Vec<(u32, u32)>>,
}

impl SuffixSamDrafter {
    pub fn new(vocab_size: usize) -> Result<Self, SchedError> {
        if vocab_size == 0 {
            return Err(SchedError::InvalidConfig(
                "suffix SAM vocab_size must be > 0".into(),
            ));
        }
        let mut sam = Self {
            vocab_size,
            history: Vec::new(),
            last_state: 0,
            len: Vec::with_capacity(256),
            link: Vec::with_capacity(256),
            first_pos: Vec::with_capacity(256),
            prev_pos: Vec::with_capacity(256),
            last_pos: Vec::with_capacity(256),
            out_deg: Vec::with_capacity(256),
            state_head: Vec::with_capacity(256),
            hash_idx: Vec::with_capacity(256),
            root_next: vec![SAM_NONE; vocab_size],
            edge_tok: Vec::with_capacity(512),
            edge_dst: Vec::with_capacity(512),
            edge_next: Vec::with_capacity(512),
            hash_tables: Vec::new(),
        };
        sam.init_root();
        Ok(sam)
    }

    fn init_root(&mut self) {
        self.last_state = 0;
        self.len.clear();
        self.link.clear();
        self.first_pos.clear();
        self.prev_pos.clear();
        self.last_pos.clear();
        self.out_deg.clear();
        self.state_head.clear();
        self.hash_idx.clear();
        self.edge_tok.clear();
        self.edge_dst.clear();
        self.edge_next.clear();
        self.hash_tables.clear();
        self.root_next.fill(SAM_NONE);

        self.len.push(0);
        self.link.push(-1);
        self.first_pos.push(SAM_NONE);
        self.prev_pos.push(SAM_NONE);
        self.last_pos.push(SAM_NONE);
        self.out_deg.push(0);
        self.state_head.push(SAM_NONE);
        self.hash_idx.push(SAM_NONE);
    }

    pub fn is_state_hashed(&self, state: usize) -> bool {
        self.hash_idx.get(state).is_some_and(|&h| h != SAM_NONE)
    }

    pub fn state_count(&self) -> usize {
        self.len.len()
    }

    #[inline]
    fn hash_probe_slot(tok: u32, mask: usize) -> usize {
        let mut x = (tok as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        (x as usize) & mask
    }

    fn hash_table_insert(table: &mut [(u32, u32)], tok: u32, dst: u32) {
        let key = tok + 1;
        let mask = table.len() - 1;
        let mut slot = Self::hash_probe_slot(tok, mask);
        loop {
            let (cur_k, _) = table[slot];
            if cur_k == 0 || cur_k == key {
                table[slot] = (key, dst);
                return;
            }
            slot = (slot + 1) & mask;
        }
    }

    fn get_trans(&self, state: u32, tok: u32) -> Option<u32> {
        if state == 0 {
            let dst = *self.root_next.get(tok as usize)?;
            return if dst == SAM_NONE { None } else { Some(dst) };
        }
        let s = state as usize;
        let hi = self.hash_idx[s];
        if hi != SAM_NONE {
            let table = &self.hash_tables[hi as usize];
            let key = tok + 1;
            let mask = table.len() - 1;
            let mut slot = Self::hash_probe_slot(tok, mask);
            loop {
                let (k, dst) = table[slot];
                if k == 0 {
                    return None;
                }
                if k == key {
                    return Some(dst);
                }
                slot = (slot + 1) & mask;
            }
        }
        let mut e = self.state_head[s];
        while e != SAM_NONE {
            let ei = e as usize;
            if self.edge_tok[ei] == tok {
                return Some(self.edge_dst[ei]);
            }
            e = self.edge_next[ei];
        }
        None
    }

    fn set_trans(&mut self, state: u32, tok: u32, dst: u32) {
        if state == 0 {
            self.root_next[tok as usize] = dst;
            return;
        }
        let s = state as usize;
        if self.hash_idx[s] == SAM_NONE {
            let mut e = self.state_head[s];
            while e != SAM_NONE {
                let ei = e as usize;
                if self.edge_tok[ei] == tok {
                    self.edge_dst[ei] = dst;
                    return;
                }
                e = self.edge_next[ei];
            }
            if (self.out_deg[s] as usize) < SAM_HASH_THRESHOLD {
                let edge_id = self.edge_tok.len() as u32;
                self.edge_tok.push(tok);
                self.edge_dst.push(dst);
                self.edge_next.push(self.state_head[s]);
                self.state_head[s] = edge_id;
                self.out_deg[s] += 1;
                return;
            }
            let cap = (SAM_HASH_THRESHOLD * 4).next_power_of_two();
            let mut table = vec![(0u32, 0u32); cap];
            let mut cur_e = self.state_head[s];
            while cur_e != SAM_NONE {
                let cei = cur_e as usize;
                Self::hash_table_insert(&mut table, self.edge_tok[cei], self.edge_dst[cei]);
                cur_e = self.edge_next[cei];
            }
            Self::hash_table_insert(&mut table, tok, dst);
            let hi = self.hash_tables.len() as u32;
            self.hash_tables.push(table);
            self.hash_idx[s] = hi;
            self.state_head[s] = SAM_NONE;
            self.out_deg[s] += 1;
            return;
        }

        let hi = self.hash_idx[s] as usize;
        let existed = self.get_trans(state, tok).is_some();
        if !existed {
            let next_deg = self.out_deg[s] as usize + 1;
            if next_deg * 2 > self.hash_tables[hi].len() {
                let new_cap = self.hash_tables[hi].len() * 2;
                let mut resized = vec![(0u32, 0u32); new_cap];
                for &(k, v) in &self.hash_tables[hi] {
                    if k != 0 {
                        Self::hash_table_insert(&mut resized, k - 1, v);
                    }
                }
                self.hash_tables[hi] = resized;
            }
            self.out_deg[s] += 1;
        }
        Self::hash_table_insert(&mut self.hash_tables[hi], tok, dst);
    }

    fn alloc_state(&mut self, state_len: u32, link: i32, pos: u32) -> u32 {
        let id = self.len.len() as u32;
        self.len.push(state_len);
        self.link.push(link);
        self.first_pos.push(pos);
        self.prev_pos.push(SAM_NONE);
        self.last_pos.push(pos);
        self.out_deg.push(0);
        self.state_head.push(SAM_NONE);
        self.hash_idx.push(SAM_NONE);
        id
    }

    fn clone_state(&mut self, q: u32, new_len: u32) -> u32 {
        let qi = q as usize;
        let clone = self.len.len() as u32;
        self.len.push(new_len);
        self.link.push(self.link[qi]);
        self.first_pos.push(self.first_pos[qi]);
        self.prev_pos.push(self.prev_pos[qi]);
        self.last_pos.push(self.last_pos[qi]);
        self.out_deg.push(self.out_deg[qi]);
        self.state_head.push(SAM_NONE);

        let q_hi = self.hash_idx[qi];
        if q_hi != SAM_NONE {
            let cloned_table = self.hash_tables[q_hi as usize].clone();
            let hi = self.hash_tables.len() as u32;
            self.hash_tables.push(cloned_table);
            self.hash_idx.push(hi);
        } else {
            self.hash_idx.push(SAM_NONE);
            let mut cur_e = self.state_head[qi];
            while cur_e != SAM_NONE {
                let cei = cur_e as usize;
                let edge_id = self.edge_tok.len() as u32;
                self.edge_tok.push(self.edge_tok[cei]);
                self.edge_dst.push(self.edge_dst[cei]);
                self.edge_next.push(self.state_head[clone as usize]);
                self.state_head[clone as usize] = edge_id;
                cur_e = self.edge_next[cei];
            }
        }
        clone
    }

    fn extend_token(&mut self, tok: u32, pos: u32) -> Result<(), SchedError> {
        if (tok as usize) >= self.vocab_size {
            return Err(SchedError::InvalidConfig(format!(
                "token {tok} exceeds vocab_size {}",
                self.vocab_size
            )));
        }
        let cur = self.alloc_state(self.len[self.last_state as usize] + 1, -1, pos);
        let mut p = self.last_state as i32;
        while p != -1 && self.get_trans(p as u32, tok).is_none() {
            self.set_trans(p as u32, tok, cur);
            p = self.link[p as usize];
        }
        if p == -1 {
            self.link[cur as usize] = 0;
        } else {
            let q = self.get_trans(p as u32, tok).unwrap_or(0);
            if self.len[p as usize] + 1 == self.len[q as usize] {
                self.link[cur as usize] = q as i32;
            } else {
                let clone = self.clone_state(q, self.len[p as usize] + 1);
                while p != -1 && self.get_trans(p as u32, tok) == Some(q) {
                    self.set_trans(p as u32, tok, clone);
                    p = self.link[p as usize];
                }
                self.link[q as usize] = clone as i32;
                self.link[cur as usize] = clone as i32;
            }
        }
        self.last_state = cur;

        let mut u = self.link[cur as usize];
        let mut hops = 0usize;
        while u > 0 && hops < 32 {
            let ui = u as usize;
            if self.last_pos[ui] == pos {
                break;
            }
            self.prev_pos[ui] = self.last_pos[ui];
            self.last_pos[ui] = pos;
            u = self.link[ui];
            hops += 1;
        }
        Ok(())
    }

    fn rebuild_from_history(&mut self) -> Result<(), SchedError> {
        self.init_root();
        let len = self.history.len();
        for pos in 0..len {
            let tok = self.history[pos];
            self.extend_token(tok, pos as u32)?;
        }
        Ok(())
    }

    fn pick_continuation_pos(&self, state: u32) -> Option<usize> {
        let s = state as usize;
        let hlen = self.history.len();
        let lp = self.last_pos[s];
        if lp != SAM_NONE && (lp as usize) + 1 < hlen {
            return Some(lp as usize);
        }
        let pp = self.prev_pos[s];
        if pp != SAM_NONE && (pp as usize) + 1 < hlen {
            return Some(pp as usize);
        }
        let fp = self.first_pos[s];
        if fp != SAM_NONE && (fp as usize) + 1 < hlen {
            return Some(fp as usize);
        }
        None
    }
}

impl Drafter for SuffixSamDrafter {
    fn kind(&self) -> DrafterKind {
        DrafterKind::SuffixSam
    }

    fn reset(&mut self) {
        self.history.clear();
        self.init_root();
    }

    fn on_accept(&mut self, accepted_tokens: &[u32]) -> Result<(), SchedError> {
        for &tok in accepted_tokens {
            let pos = self.history.len() as u32;
            self.history.push(tok);
            self.extend_token(tok, pos)?;
        }
        Ok(())
    }

    fn on_rewind(&mut self, keep_prefix_len: usize) -> Result<(), SchedError> {
        if keep_prefix_len < self.history.len() {
            self.history.truncate(keep_prefix_len);
            self.rebuild_from_history()?;
        }
        Ok(())
    }

    fn draft<'a>(
        &mut self,
        ctx: &VerifyContext<'_>,
        max_draft_tokens: usize,
        scratch: &'a mut DraftScratch,
    ) -> Result<DraftOutput<'a>, SchedError> {
        scratch.clear_outputs();
        if max_draft_tokens == 0 || ctx.prefix_tokens.is_empty() {
            return Ok(DraftOutput {
                kind: DrafterKind::SuffixSam,
                tokens: &scratch.tokens,
                support: DraftSupport::OneHot,
                confidence: &scratch.confidence,
            });
        }

        if ctx.prefix_tokens.starts_with(&self.history) && ctx.prefix_tokens.len() > self.history.len()
        {
            let tail_start = self.history.len();
            for &tok in &ctx.prefix_tokens[tail_start..] {
                let pos = self.history.len() as u32;
                self.history.push(tok);
                self.extend_token(tok, pos)?;
            }
        }

        let mut best_pos: Option<usize> = None;
        let mut best_len = 0u32;

        if self.history == ctx.prefix_tokens {
            let mut u = self.link[self.last_state as usize];
            while u > 0 {
                if let Some(pos) = self.pick_continuation_pos(u as u32) {
                    best_pos = Some(pos);
                    best_len = self.len[u as usize];
                    break;
                }
                u = self.link[u as usize];
            }
        }

        if best_pos.is_none() {
            let scan_start = ctx.prefix_tokens.len().saturating_sub(128);
            let mut st = 0u32;
            let mut cur_len = 0u32;
            for &tok in &ctx.prefix_tokens[scan_start..] {
                if (tok as usize) >= self.vocab_size {
                    st = 0;
                    cur_len = 0;
                    continue;
                }
                while st != 0 && self.get_trans(st, tok).is_none() {
                    st = self.link[st as usize].max(0) as u32;
                    cur_len = self.len[st as usize];
                }
                if let Some(nxt) = self.get_trans(st, tok) {
                    st = nxt;
                    cur_len += 1;
                } else {
                    st = 0;
                    cur_len = 0;
                }
            }
            let mut u = st as i32;
            while u > 0 {
                if let Some(pos) = self.pick_continuation_pos(u as u32) {
                    let matched = cur_len.min(self.len[u as usize]);
                    if matched >= best_len {
                        best_pos = Some(pos);
                    }
                    break;
                }
                u = self.link[u as usize];
            }
        }

        if let Some(anchor) = best_pos {
            let avail = (self.history.len() - (anchor + 1)).min(max_draft_tokens);
            for offset in 0..avail {
                scratch.tokens.push(self.history[anchor + 1 + offset]);
                scratch.confidence.push(1.0);
            }
        }

        Ok(DraftOutput {
            kind: DrafterKind::SuffixSam,
            tokens: &scratch.tokens,
            support: DraftSupport::OneHot,
            confidence: &scratch.confidence,
        })
    }
}

#[derive(Clone, Debug)]
pub struct GroupedDynamicCausalConv {
    pub hidden_size: usize,
    pub kernel_size: usize,
    pub group_size: usize,
    pub num_groups: usize,
    pub kernel_proj: Vec<f32>,
}

impl GroupedDynamicCausalConv {
    pub fn new(
        hidden_size: usize,
        kernel_size: usize,
        group_size: usize,
        kernel_proj: Vec<f32>,
    ) -> Result<Self, SchedError> {
        if hidden_size == 0 || kernel_size == 0 || group_size == 0 {
            return Err(SchedError::InvalidConfig(
                "conv dimensions must be non-zero".into(),
            ));
        }
        if !hidden_size.is_multiple_of(group_size) {
            return Err(SchedError::InvalidConfig(format!(
                "hidden_size {hidden_size} not divisible by group_size {group_size}"
            )));
        }
        let num_groups = hidden_size / group_size;
        let expected = num_groups * kernel_size * hidden_size;
        if kernel_proj.len() != expected {
            return Err(SchedError::LengthMismatch {
                expected,
                got: kernel_proj.len(),
            });
        }
        Ok(Self {
            hidden_size,
            kernel_size,
            group_size,
            num_groups,
            kernel_proj,
        })
    }

    pub fn forward(&self, input: &[f32], seq_len: usize, out: &mut [f32]) -> Result<(), SchedError> {
        let needed = seq_len * self.hidden_size;
        if input.len() < needed {
            return Err(SchedError::LengthMismatch {
                expected: needed,
                got: input.len(),
            });
        }
        if out.len() < needed {
            return Err(SchedError::LengthMismatch {
                expected: needed,
                got: out.len(),
            });
        }
        let d = self.hidden_size;
        let k_max = self.kernel_size;
        let g_sz = self.group_size;
        let n_grp = self.num_groups;
        let mut weights = vec![0.0_f32; k_max];

        for t in 0..seq_len {
            let x_t = &input[t * d..(t + 1) * d];
            let y_t = &mut out[t * d..(t + 1) * d];
            y_t.fill(0.0);

            for g in 0..n_grp {
                let mut max_w = f32::NEG_INFINITY;
                for (tap, slot) in weights.iter_mut().enumerate().take(k_max) {
                    let row = (g * k_max + tap) * d;
                    let mut acc = 0.0_f32;
                    for (&kp, &xv) in self.kernel_proj[row..row + d].iter().zip(x_t.iter()) {
                        acc += kp * xv;
                    }
                    *slot = acc;
                    if acc.is_finite() && acc > max_w {
                        max_w = acc;
                    }
                }
                let mut sum_e = 0.0_f64;
                if max_w.is_finite() {
                    for w in &mut weights {
                        let v = if w.is_finite() {
                            ((*w - max_w) as f64).exp()
                        } else {
                            0.0
                        };
                        *w = v as f32;
                        sum_e += v;
                    }
                }
                let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                let ch_start = g * g_sz;
                for (tap, &raw_w) in weights.iter().enumerate() {
                    if tap > t {
                        continue;
                    }
                    let w = (raw_w as f64 * inv) as f32;
                    let x_src = &input[(t - tap) * d..(t - tap + 1) * d];
                    for c in ch_start..ch_start + g_sz {
                        y_t[c] += w * x_src[c];
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct CandidateSelector {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub top_k: usize,
    pub bilinear: Vec<f32>,
    pub embeddings: Vec<f32>,
}

impl CandidateSelector {
    pub fn new(
        hidden_size: usize,
        vocab_size: usize,
        top_k: usize,
        bilinear: Vec<f32>,
        embeddings: Vec<f32>,
    ) -> Result<Self, SchedError> {
        if hidden_size == 0 || vocab_size == 0 || top_k == 0 {
            return Err(SchedError::InvalidConfig(
                "selector dimensions must be non-zero".into(),
            ));
        }
        if !bilinear.is_empty() && bilinear.len() != hidden_size * hidden_size {
            return Err(SchedError::LengthMismatch {
                expected: hidden_size * hidden_size,
                got: bilinear.len(),
            });
        }
        if embeddings.len() != vocab_size * hidden_size {
            return Err(SchedError::LengthMismatch {
                expected: vocab_size * hidden_size,
                got: embeddings.len(),
            });
        }
        Ok(Self {
            hidden_size,
            vocab_size,
            top_k,
            bilinear,
            embeddings,
        })
    }

    pub fn select_topk_from_scores(
        scores: &[f32],
        top_k: usize,
        out_ids: &mut [u32],
        out_probs: &mut [f32],
    ) -> Result<usize, SchedError> {
        if out_ids.len() < top_k || out_probs.len() < top_k {
            return Err(SchedError::LengthMismatch {
                expected: top_k,
                got: out_ids.len().min(out_probs.len()),
            });
        }
        out_ids[..top_k].fill(TOPK_EMPTY_SLOT);
        out_probs[..top_k].fill(0.0);
        if top_k == 0 {
            return Ok(0);
        }

        let mut top_scores = vec![f32::NEG_INFINITY; top_k];
        let mut count = 0usize;

        for (tok, &raw_s) in scores.iter().enumerate() {
            // NaN or +/-inf scores are dropped so IEEE partial comparisons never poison slots.
            if !raw_s.is_finite() {
                continue;
            }
            let id = tok as u32;
            let last = top_k - 1;
            if count < top_k || raw_s > top_scores[last] {
                let insert_end = count.min(last);
                let mut pos = insert_end;
                while pos > 0
                    && (raw_s > top_scores[pos - 1]
                        || (raw_s == top_scores[pos - 1] && id < out_ids[pos - 1]))
                {
                    if pos < top_k {
                        top_scores[pos] = top_scores[pos - 1];
                        out_ids[pos] = out_ids[pos - 1];
                    }
                    pos -= 1;
                }
                top_scores[pos] = raw_s;
                out_ids[pos] = id;
                if count < top_k {
                    count += 1;
                }
            }
        }

        if count == 0 {
            return Ok(0);
        }
        let max_s = top_scores[0] as f64;
        let mut sum_exp = 0.0_f64;
        for i in 0..count {
            let e = ((top_scores[i] as f64) - max_s).exp();
            out_probs[i] = e as f32;
            sum_exp += e;
        }
        if sum_exp > 0.0 {
            let inv = 1.0 / sum_exp;
            for p in out_probs.iter_mut().take(count) {
                *p = ((*p as f64) * inv) as f32;
            }
        }
        Ok(count)
    }

    pub fn select_for_hidden(
        &self,
        hidden: &[f32],
        logits_buf: &mut Vec<f32>,
        out_ids: &mut [u32],
        out_probs: &mut [f32],
    ) -> Result<usize, SchedError> {
        let d = self.hidden_size;
        if hidden.len() < d {
            return Err(SchedError::LengthMismatch {
                expected: d,
                got: hidden.len(),
            });
        }
        logits_buf.resize(self.vocab_size, 0.0);
        if self.bilinear.is_empty() {
            for (v, slot) in logits_buf.iter_mut().enumerate().take(self.vocab_size) {
                let emb = &self.embeddings[v * d..(v + 1) * d];
                let mut acc = 0.0_f32;
                for (&h, &e) in hidden[..d].iter().zip(emb.iter()) {
                    acc += h * e;
                }
                *slot = acc;
            }
        } else {
            let mut q = vec![0.0_f32; d];
            for (r, q_slot) in q.iter_mut().enumerate() {
                let row = &self.bilinear[r * d..(r + 1) * d];
                let mut acc = 0.0_f32;
                for (&rw, &h) in row.iter().zip(hidden[..d].iter()) {
                    acc += rw * h;
                }
                *q_slot = acc;
            }
            for (v, slot) in logits_buf.iter_mut().enumerate().take(self.vocab_size) {
                let emb = &self.embeddings[v * d..(v + 1) * d];
                let mut acc = 0.0_f32;
                for (&qv, &e) in q.iter().zip(emb.iter()) {
                    acc += qv * e;
                }
                *slot = acc;
            }
        }
        Self::select_topk_from_scores(logits_buf, self.top_k, out_ids, out_probs)
    }
}

pub struct DFlash2Drafter {
    pub plan: DraftPlan,
    pub conv: GroupedDynamicCausalConv,
    pub selector: CandidateSelector,
    pub mask_embedding: Vec<f32>,
    accepted_history: Vec<u32>,
}

impl DFlash2Drafter {
    pub fn new(
        plan: DraftPlan,
        conv: GroupedDynamicCausalConv,
        selector: CandidateSelector,
        mask_embedding: Vec<f32>,
    ) -> Result<Self, SchedError> {
        if plan.block_size == 0 {
            return Err(SchedError::InvalidConfig(
                "dflash2 block_size must be >= 1".into(),
            ));
        }
        if conv.hidden_size != selector.hidden_size {
            return Err(SchedError::InvalidConfig(
                "conv hidden_size must match selector hidden_size".into(),
            ));
        }
        if mask_embedding.len() != conv.hidden_size {
            return Err(SchedError::LengthMismatch {
                expected: conv.hidden_size,
                got: mask_embedding.len(),
            });
        }
        Ok(Self {
            plan,
            conv,
            selector,
            mask_embedding,
            accepted_history: Vec::new(),
        })
    }

    pub fn harvest_mode(&self) -> HarvestMode {
        self.plan.harvest_mode
    }

    fn build_harvest_block(
        &self,
        ctx: &VerifyContext<'_>,
        steps: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), SchedError> {
        let d = self.conv.hidden_size;
        out.resize(steps * d, 0.0);
        if let Some(hs) = ctx.hidden_states {
            if ctx.hidden_dim != d {
                return Err(SchedError::LengthMismatch {
                    expected: d,
                    got: ctx.hidden_dim,
                });
            }
            match self.plan.harvest_mode {
                HarvestMode::MaskFill => {
                    if hs.len() < d {
                        return Err(SchedError::LengthMismatch {
                            expected: d,
                            got: hs.len(),
                        });
                    }
                    out[..d].copy_from_slice(&hs[..d]);
                    for t in 1..steps {
                        let dst = &mut out[t * d..(t + 1) * d];
                        for c in 0..d {
                            dst[c] = 0.5 * hs[c] + 0.5 * self.mask_embedding[c];
                        }
                    }
                }
                HarvestMode::Shifted => {
                    let avail_rows = hs.len() / d;
                    if avail_rows < 2 {
                        return Err(SchedError::LengthMismatch {
                            expected: 2 * d,
                            got: hs.len(),
                        });
                    }
                    for t in 0..steps {
                        let src_row = (t + 1).min(avail_rows - 1);
                        out[t * d..(t + 1) * d].copy_from_slice(&hs[src_row * d..(src_row + 1) * d]);
                    }
                }
            }
        } else {
            let anchor = ctx.prefix_tokens.last().copied().unwrap_or(0) as usize;
            let anchor_idx = anchor % self.selector.vocab_size;
            let anchor_emb = &self.selector.embeddings[anchor_idx * d..(anchor_idx + 1) * d];
            match self.plan.harvest_mode {
                HarvestMode::MaskFill => {
                    out[..d].copy_from_slice(anchor_emb);
                    for t in 1..steps {
                        let dst = &mut out[t * d..(t + 1) * d];
                        for c in 0..d {
                            dst[c] = 0.5 * anchor_emb[c] + 0.5 * self.mask_embedding[c];
                        }
                    }
                }
                HarvestMode::Shifted => {
                    let prev_tok = if ctx.prefix_tokens.len() >= 2 {
                        ctx.prefix_tokens[ctx.prefix_tokens.len() - 2] as usize
                    } else {
                        anchor_idx
                    } % self.selector.vocab_size;
                    let prev_emb = &self.selector.embeddings[prev_tok * d..(prev_tok + 1) * d];
                    for t in 0..steps {
                        let src = if t == 0 { anchor_emb } else { prev_emb };
                        out[t * d..(t + 1) * d].copy_from_slice(src);
                    }
                }
            }
        }
        Ok(())
    }
}

impl Drafter for DFlash2Drafter {
    fn kind(&self) -> DrafterKind {
        DrafterKind::DFlash2
    }

    fn reset(&mut self) {
        self.accepted_history.clear();
    }

    fn on_accept(&mut self, accepted_tokens: &[u32]) -> Result<(), SchedError> {
        self.accepted_history.extend_from_slice(accepted_tokens);
        Ok(())
    }

    fn on_rewind(&mut self, keep_prefix_len: usize) -> Result<(), SchedError> {
        if keep_prefix_len < self.accepted_history.len() {
            self.accepted_history.truncate(keep_prefix_len);
        }
        Ok(())
    }

    fn draft<'a>(
        &mut self,
        ctx: &VerifyContext<'_>,
        max_draft_tokens: usize,
        scratch: &'a mut DraftScratch,
    ) -> Result<DraftOutput<'a>, SchedError> {
        scratch.clear_outputs();
        let steps = max_draft_tokens.min(self.plan.block_size as usize);
        if steps == 0 {
            return Ok(DraftOutput {
                kind: DrafterKind::DFlash2,
                tokens: &scratch.tokens,
                support: DraftSupport::Sparse {
                    ids: &scratch.sparse_ids,
                    probs: &scratch.sparse_probs,
                    k: self.selector.top_k,
                },
                confidence: &scratch.confidence,
            });
        }

        self.build_harvest_block(ctx, steps, &mut scratch.hidden_work)?;
        let d = self.conv.hidden_size;
        scratch.conv_work.resize(steps * d, 0.0);
        self.conv
            .forward(&scratch.hidden_work, steps, &mut scratch.conv_work)?;

        let k = self.selector.top_k;
        scratch.step_ids.resize(k, TOPK_EMPTY_SLOT);
        scratch.step_probs.resize(k, 0.0);
        let mut rng = SplitMix64(ctx.seed ^ ctx.base_pos.wrapping_mul(0x9e37_79b9_7f4a_7c15));

        for t in 0..steps {
            let h = &scratch.conv_work[t * d..(t + 1) * d];
            let valid = self.selector.select_for_hidden(
                h,
                &mut scratch.logits_work,
                &mut scratch.step_ids,
                &mut scratch.step_probs,
            )?;
            let chosen_idx = if valid == 0 || ctx.greedy {
                0
            } else {
                let u = rng.next_f64_unit();
                let mut cdf = 0.0_f64;
                let mut pick = valid - 1;
                for (i, &prob) in scratch.step_probs.iter().enumerate().take(valid) {
                    cdf += prob as f64;
                    if u < cdf {
                        pick = i;
                        break;
                    }
                }
                pick
            };
            let chosen_tok = if valid == 0 {
                0
            } else {
                scratch.step_ids[chosen_idx]
            };
            let conf = if valid == 0 {
                0.0
            } else {
                scratch.step_probs[chosen_idx]
            };
            scratch.tokens.push(chosen_tok);
            scratch.confidence.push(conf);
            scratch.sparse_ids.extend_from_slice(&scratch.step_ids[..k]);
            scratch
                .sparse_probs
                .extend_from_slice(&scratch.step_probs[..k]);
        }

        Ok(DraftOutput {
            kind: DrafterKind::DFlash2,
            tokens: &scratch.tokens,
            support: DraftSupport::Sparse {
                ids: &scratch.sparse_ids,
                probs: &scratch.sparse_probs,
                k,
            },
            confidence: &scratch.confidence,
        })
    }
}

/// Composes over `DFlash2Drafter` with r=256 bottleneck, load-time folded causal mix
/// `L <- L * tril + I`, K=4..=7 parallel Jacobi passes using `tok_am1`, and prefix locking.
pub struct XPressRefiner {
    pub base: DFlash2Drafter,
    pub rank: usize,
    pub passes: usize,
    pub max_block: usize,
    pub w_down: Vec<f32>,
    pub w_up: Vec<f32>,
    pub l_folded: Vec<f32>,
    pub last_tok_am1: u32,
}

impl XPressRefiner {
    pub fn new(
        base: DFlash2Drafter,
        rank: usize,
        passes: usize,
        w_down: Vec<f32>,
        w_up: Vec<f32>,
        l_raw: &[f32],
    ) -> Result<Self, SchedError> {
        if rank == 0 {
            return Err(SchedError::InvalidConfig(
                "xpress bottleneck rank must be > 0".into(),
            ));
        }
        if !(4..=7).contains(&passes) {
            return Err(SchedError::InvalidConfig(format!(
                "xpress passes {passes} outside 4..=7"
            )));
        }
        let d = base.conv.hidden_size;
        let max_block = base.plan.block_size as usize;
        if w_down.len() != rank * d {
            return Err(SchedError::LengthMismatch {
                expected: rank * d,
                got: w_down.len(),
            });
        }
        if w_up.len() != d * rank {
            return Err(SchedError::LengthMismatch {
                expected: d * rank,
                got: w_up.len(),
            });
        }
        if l_raw.len() != max_block * max_block {
            return Err(SchedError::LengthMismatch {
                expected: max_block * max_block,
                got: l_raw.len(),
            });
        }

        // Fold strictly lower-triangular causal mix + skip identity at load time:
        // L_folded[i, j] = L[i, j] for j < i, 1.0 for j == i, 0.0 for j > i.
        let mut l_folded = vec![0.0_f32; max_block * max_block];
        for i in 0..max_block {
            for j in 0..max_block {
                l_folded[i * max_block + j] = if j < i {
                    l_raw[i * max_block + j]
                } else if j == i {
                    1.0
                } else {
                    0.0
                };
            }
        }

        Ok(Self {
            base,
            rank,
            passes,
            max_block,
            w_down,
            w_up,
            l_folded,
            last_tok_am1: 0,
        })
    }

    pub fn prev_anchor_token(prefix_tokens: &[u32]) -> u32 {
        let n = prefix_tokens.len();
        if n >= 2 {
            prefix_tokens[n - 2]
        } else if n == 1 {
            prefix_tokens[0]
        } else {
            0
        }
    }

    pub fn apply_folded_mix(
        &self,
        bottleneck: &[f32],
        block_len: usize,
        out: &mut [f32],
    ) -> Result<(), SchedError> {
        if block_len > self.max_block {
            return Err(SchedError::InvalidConfig(format!(
                "block_len {block_len} exceeds max_block {}",
                self.max_block
            )));
        }
        let needed = block_len * self.rank;
        if bottleneck.len() < needed || out.len() < needed {
            return Err(SchedError::LengthMismatch {
                expected: needed,
                got: bottleneck.len().min(out.len()),
            });
        }
        for i in 0..block_len {
            for c in 0..self.rank {
                let mut acc = 0.0_f32;
                for j in 0..block_len {
                    acc += self.l_folded[i * self.max_block + j] * bottleneck[j * self.rank + c];
                }
                out[i * self.rank + c] = acc;
            }
        }
        Ok(())
    }

    pub fn apply_unfolded_mix(
        l_raw: &[f32],
        max_block: usize,
        bottleneck: &[f32],
        block_len: usize,
        rank: usize,
        out: &mut [f32],
    ) -> Result<(), SchedError> {
        if l_raw.len() != max_block * max_block {
            return Err(SchedError::LengthMismatch {
                expected: max_block * max_block,
                got: l_raw.len(),
            });
        }
        let needed = block_len * rank;
        if bottleneck.len() < needed || out.len() < needed {
            return Err(SchedError::LengthMismatch {
                expected: needed,
                got: bottleneck.len().min(out.len()),
            });
        }
        for i in 0..block_len {
            for c in 0..rank {
                let mut causal = 0.0_f32;
                for j in 0..i {
                    causal += l_raw[i * max_block + j] * bottleneck[j * rank + c];
                }
                out[i * rank + c] = causal + bottleneck[i * rank + c];
            }
        }
        Ok(())
    }
}

impl Drafter for XPressRefiner {
    fn kind(&self) -> DrafterKind {
        DrafterKind::DFlashXPress
    }

    fn reset(&mut self) {
        self.base.reset();
        self.last_tok_am1 = 0;
    }

    fn on_accept(&mut self, accepted_tokens: &[u32]) -> Result<(), SchedError> {
        self.base.on_accept(accepted_tokens)
    }

    fn on_rewind(&mut self, keep_prefix_len: usize) -> Result<(), SchedError> {
        self.base.on_rewind(keep_prefix_len)
    }

    fn draft<'a>(
        &mut self,
        ctx: &VerifyContext<'_>,
        max_draft_tokens: usize,
        scratch: &'a mut DraftScratch,
    ) -> Result<DraftOutput<'a>, SchedError> {
        let tok_am1 = Self::prev_anchor_token(ctx.prefix_tokens);
        self.last_tok_am1 = tok_am1;

        let init = self.base.draft(ctx, max_draft_tokens, scratch)?;
        let steps = init.tokens.len();
        let d = self.base.conv.hidden_size;
        let r = self.rank;
        let k = self.base.selector.top_k;
        if steps == 0 {
            return Ok(DraftOutput {
                kind: DrafterKind::DFlashXPress,
                tokens: &scratch.tokens,
                support: DraftSupport::Sparse {
                    ids: &scratch.sparse_ids,
                    probs: &scratch.sparse_probs,
                    k,
                },
                confidence: &scratch.confidence,
            });
        }

        let v_size = self.base.selector.vocab_size;
        let anchor_tok = ctx.prefix_tokens.last().copied().unwrap_or(0);
        let am1_emb_off = ((tok_am1 as usize) % v_size) * d;
        let anc_emb_off = ((anchor_tok as usize) % v_size) * d;

        scratch.bottleneck_a.resize(steps * r, 0.0);
        scratch.bottleneck_b.resize(steps * r, 0.0);
        scratch.hidden_work.resize(steps * d, 0.0);
        scratch.prev_tokens.resize(steps, 0);
        scratch.step_ids.resize(k, TOPK_EMPTY_SLOT);
        scratch.step_probs.resize(k, 0.0);

        let mut locked_len = 0usize;
        let mut rng = SplitMix64(
            ctx.seed
                ^ (tok_am1 as u64).wrapping_mul(0x517c_c1b7_2722_0a95)
                ^ ctx.base_pos,
        );

        for _pass in 0..self.passes {
            scratch.prev_tokens[..steps].copy_from_slice(&scratch.tokens[..steps]);

            for t in 0..steps {
                let dst = &mut scratch.hidden_work[t * d..(t + 1) * d];
                let base_h = &scratch.conv_work[t * d..(t + 1) * d];
                let cond_off = if t == 0 {
                    am1_emb_off
                } else if t == 1 {
                    anc_emb_off
                } else {
                    ((scratch.prev_tokens[t - 2] as usize) % v_size) * d
                };
                let cond_emb = &self.base.selector.embeddings[cond_off..cond_off + d];
                for c in 0..d {
                    dst[c] = 0.5 * base_h[c] + 0.5 * cond_emb[c];
                }
            }

            for t in 0..steps {
                let h_row = &scratch.hidden_work[t * d..(t + 1) * d];
                let b_row = &mut scratch.bottleneck_a[t * r..(t + 1) * r];
                for (ri, b_slot) in b_row.iter_mut().enumerate() {
                    let w_row = &self.w_down[ri * d..(ri + 1) * d];
                    let mut acc = 0.0_f32;
                    for (&w, &h) in w_row.iter().zip(h_row.iter()) {
                        acc += w * h;
                    }
                    *b_slot = acc;
                }
            }

            self.apply_folded_mix(&scratch.bottleneck_a, steps, &mut scratch.bottleneck_b)?;

            for t in locked_len..steps {
                let b_row = &scratch.bottleneck_b[t * r..(t + 1) * r];
                let h_row = &mut scratch.hidden_work[t * d..(t + 1) * d];
                for (c, h_slot) in h_row.iter_mut().enumerate() {
                    let w_row = &self.w_up[c * r..(c + 1) * r];
                    let mut acc = 0.0_f32;
                    for (&w, &b) in w_row.iter().zip(b_row.iter()) {
                        acc += w * b;
                    }
                    *h_slot += acc;
                }

                let valid = self.base.selector.select_for_hidden(
                    &scratch.hidden_work[t * d..(t + 1) * d],
                    &mut scratch.logits_work,
                    &mut scratch.step_ids,
                    &mut scratch.step_probs,
                )?;
                let chosen_idx = if valid == 0 || ctx.greedy {
                    0
                } else {
                    let u = rng.next_f64_unit();
                    let mut cdf = 0.0_f64;
                    let mut pick = valid - 1;
                    for (i, &prob) in scratch.step_probs.iter().enumerate().take(valid) {
                        cdf += prob as f64;
                        if u < cdf {
                            pick = i;
                            break;
                        }
                    }
                    pick
                };
                if valid > 0 {
                    scratch.tokens[t] = scratch.step_ids[chosen_idx];
                    scratch.confidence[t] = scratch.step_probs[chosen_idx];
                }
                scratch.sparse_ids[t * k..(t + 1) * k].copy_from_slice(&scratch.step_ids[..k]);
                scratch.sparse_probs[t * k..(t + 1) * k].copy_from_slice(&scratch.step_probs[..k]);
            }

            while locked_len < steps && scratch.tokens[locked_len] == scratch.prev_tokens[locked_len] {
                locked_len += 1;
            }
            if locked_len == steps {
                break;
            }
        }

        Ok(DraftOutput {
            kind: DrafterKind::DFlashXPress,
            tokens: &scratch.tokens,
            support: DraftSupport::Sparse {
                ids: &scratch.sparse_ids,
                probs: &scratch.sparse_probs,
                k,
            },
            confidence: &scratch.confidence,
        })
    }
}

/// FR-Spec trimmed-vocabulary MTP drafter using `d2t` remapping and optional stateless Philox
/// Gumbel coupling keyed by canonical target token IDs.
pub struct TrimmedMtpDrafter {
    pub vocab_size: usize,
    pub d2t: Vec<u32>,
    pub hidden_size: usize,
    pub steps: usize,
    pub head_weights: Vec<f32>,
    pub token_embeds: Vec<f32>,
    pub use_gumbel_coupled: bool,
    accepted_history: Vec<u32>,
}

impl TrimmedMtpDrafter {
    pub fn new(
        vocab_size: usize,
        d2t: Vec<u32>,
        hidden_size: usize,
        steps: usize,
        head_weights: Vec<f32>,
        token_embeds: Vec<f32>,
        use_gumbel_coupled: bool,
    ) -> Result<Self, SchedError> {
        if vocab_size == 0 || d2t.is_empty() || hidden_size == 0 || steps == 0 {
            return Err(SchedError::InvalidConfig(
                "trimmed MTP dimensions must be non-zero".into(),
            ));
        }
        for &target_id in &d2t {
            if (target_id as usize) >= vocab_size {
                return Err(SchedError::InvalidConfig(format!(
                    "d2t entry {target_id} >= vocab_size {vocab_size}"
                )));
            }
        }
        let expected_head = steps * d2t.len() * hidden_size;
        if head_weights.len() != expected_head {
            return Err(SchedError::LengthMismatch {
                expected: expected_head,
                got: head_weights.len(),
            });
        }
        let expected_emb = vocab_size * hidden_size;
        if token_embeds.len() != expected_emb {
            return Err(SchedError::LengthMismatch {
                expected: expected_emb,
                got: token_embeds.len(),
            });
        }
        Ok(Self {
            vocab_size,
            d2t,
            hidden_size,
            steps,
            head_weights,
            token_embeds,
            use_gumbel_coupled,
            accepted_history: Vec::new(),
        })
    }
}

impl Drafter for TrimmedMtpDrafter {
    fn kind(&self) -> DrafterKind {
        DrafterKind::TrimmedMtp
    }

    fn reset(&mut self) {
        self.accepted_history.clear();
    }

    fn on_accept(&mut self, accepted_tokens: &[u32]) -> Result<(), SchedError> {
        self.accepted_history.extend_from_slice(accepted_tokens);
        Ok(())
    }

    fn on_rewind(&mut self, keep_prefix_len: usize) -> Result<(), SchedError> {
        if keep_prefix_len < self.accepted_history.len() {
            self.accepted_history.truncate(keep_prefix_len);
        }
        Ok(())
    }

    fn draft<'a>(
        &mut self,
        ctx: &VerifyContext<'_>,
        max_draft_tokens: usize,
        scratch: &'a mut DraftScratch,
    ) -> Result<DraftOutput<'a>, SchedError> {
        scratch.clear_outputs();
        let steps = max_draft_tokens.min(self.steps);
        let trim_vocab = self.d2t.len();
        let d = self.hidden_size;

        if steps == 0 {
            let support = if self.use_gumbel_coupled {
                DraftSupport::GumbelCoupled {
                    base_pos: ctx.base_pos,
                    seed: ctx.seed,
                }
            } else {
                scratch.d2t_buf.extend_from_slice(&self.d2t);
                DraftSupport::Dense {
                    probs: &scratch.dense_probs,
                    d2t: Some(&scratch.d2t_buf),
                }
            };
            return Ok(DraftOutput {
                kind: DrafterKind::TrimmedMtp,
                tokens: &scratch.tokens,
                support,
                confidence: &scratch.confidence,
            });
        }

        scratch.hidden_work.resize(d, 0.0);
        if let Some(hs) = ctx.hidden_states {
            if ctx.hidden_dim != d || hs.len() < d {
                return Err(SchedError::LengthMismatch {
                    expected: d,
                    got: hs.len().min(ctx.hidden_dim),
                });
            }
            scratch.hidden_work.copy_from_slice(&hs[..d]);
        } else {
            let last_tok = ctx.prefix_tokens.last().copied().unwrap_or(0) as usize;
            let idx = (last_tok % self.vocab_size) * d;
            scratch
                .hidden_work
                .copy_from_slice(&self.token_embeds[idx..idx + d]);
        }

        scratch.logits_work.resize(trim_vocab, 0.0);
        let mut rng = SplitMix64(ctx.seed ^ ctx.base_pos);

        for s in 0..steps {
            let w_step = &self.head_weights[s * trim_vocab * d..(s + 1) * trim_vocab * d];
            let mut max_logit = f64::NEG_INFINITY;
            for i in 0..trim_vocab {
                let row = &w_step[i * d..(i + 1) * d];
                let mut acc = 0.0_f64;
                for (&rv, &hv) in row.iter().zip(scratch.hidden_work[..d].iter()) {
                    acc += (rv as f64) * (hv as f64);
                }
                scratch.logits_work[i] = acc as f32;
                if acc.is_finite() && acc > max_logit {
                    max_logit = acc;
                }
            }
            if !max_logit.is_finite() {
                return Err(SchedError::InvalidDistribution(
                    "trimmed MTP logits contain no finite values",
                ));
            }
            let mut sum_exp = 0.0_f64;
            for &raw_l in scratch.logits_work.iter().take(trim_vocab) {
                let l = raw_l as f64;
                sum_exp += if l.is_finite() {
                    (l - max_logit).exp()
                } else {
                    0.0
                };
            }
            let log_z = max_logit + sum_exp.ln();

            let mut best_trim_idx = 0usize;
            let mut max_p = 0.0_f32;
            if ctx.greedy {
                let mut best_score = f64::NEG_INFINITY;
                for i in 0..trim_vocab {
                    let l = scratch.logits_work[i] as f64;
                    let p = if l.is_finite() { (l - log_z).exp() } else { 0.0 };
                    if !self.use_gumbel_coupled {
                        scratch.dense_probs.push(p as f32);
                    }
                    if p > max_p as f64 {
                        max_p = p as f32;
                    }
                    if l.is_finite() && l > best_score {
                        best_score = l;
                        best_trim_idx = i;
                    }
                }
            } else if self.use_gumbel_coupled {
                let mut best_score = f64::NEG_INFINITY;
                let pos = ctx.base_pos + s as u64;
                for i in 0..trim_vocab {
                    let l = scratch.logits_work[i] as f64;
                    if !l.is_finite() {
                        continue;
                    }
                    let log_p = l - log_z;
                    let p = log_p.exp() as f32;
                    if p > max_p {
                        max_p = p;
                    }
                    // Key Philox by canonical target token ID d2t[i] so verifier coupling aligns.
                    let g = philox_gumbel(ctx.seed, pos, self.d2t[i]);
                    let score = log_p + g;
                    if score > best_score {
                        best_score = score;
                        best_trim_idx = i;
                    }
                }
            } else {
                let u = rng.next_f64_unit();
                let mut cdf = 0.0_f64;
                let mut picked = false;
                for i in 0..trim_vocab {
                    let l = scratch.logits_work[i] as f64;
                    let p = if l.is_finite() { (l - log_z).exp() } else { 0.0 };
                    scratch.dense_probs.push(p as f32);
                    if (p as f32) > max_p {
                        max_p = p as f32;
                    }
                    cdf += p;
                    if !picked && u < cdf {
                        best_trim_idx = i;
                        picked = true;
                    }
                }
                if !picked {
                    best_trim_idx = trim_vocab - 1;
                }
            }

            let emitted = self.d2t[best_trim_idx];
            scratch.tokens.push(emitted);
            scratch.confidence.push(max_p);

            let emb_off = (emitted as usize) * d;
            for c in 0..d {
                scratch.hidden_work[c] =
                    0.5 * scratch.hidden_work[c] + 0.5 * self.token_embeds[emb_off + c];
            }
        }

        let support = if self.use_gumbel_coupled {
            DraftSupport::GumbelCoupled {
                base_pos: ctx.base_pos,
                seed: ctx.seed,
            }
        } else {
            scratch.d2t_buf.extend_from_slice(&self.d2t);
            DraftSupport::Dense {
                probs: &scratch.dense_probs,
                d2t: Some(&scratch.d2t_buf),
            }
        };

        Ok(DraftOutput {
            kind: DrafterKind::TrimmedMtp,
            tokens: &scratch.tokens,
            support,
            confidence: &scratch.confidence,
        })
    }
}

pub struct SpeculativeVerifier;

impl SpeculativeVerifier {
    fn argmax_row(row: &[f32]) -> Result<u32, SchedError> {
        let mut best_id = None;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &val) in row.iter().enumerate() {
            if val.is_finite() && (best_id.is_none() || val > best_val) {
                best_val = val;
                best_id = Some(i as u32);
            }
        }
        best_id.ok_or(SchedError::InvalidDistribution(
            "target logits row contains no finite value",
        ))
    }

    pub fn verify_greedy(
        draft_tokens: &[u32],
        target_logits_or_probs: &[f32],
        vocab_size: usize,
    ) -> Result<VerifyOutcome, SchedError> {
        if vocab_size == 0 {
            return Err(SchedError::InvalidConfig("vocab_size must be > 0".into()));
        }
        let expected = (draft_tokens.len() + 1) * vocab_size;
        if target_logits_or_probs.len() != expected {
            return Err(SchedError::LengthMismatch {
                expected,
                got: target_logits_or_probs.len(),
            });
        }
        for (i, &draft_tok) in draft_tokens.iter().enumerate() {
            let row = &target_logits_or_probs[i * vocab_size..(i + 1) * vocab_size];
            let target_tok = Self::argmax_row(row)?;
            if draft_tok != target_tok {
                return Ok(VerifyOutcome {
                    accepted_count: i,
                    correction_token: target_tok,
                });
            }
        }
        let bonus_row =
            &target_logits_or_probs[draft_tokens.len() * vocab_size..(draft_tokens.len() + 1) * vocab_size];
        let bonus = Self::argmax_row(bonus_row)?;
        Ok(VerifyOutcome {
            accepted_count: draft_tokens.len(),
            correction_token: bonus,
        })
    }

    fn sample_from_f64_slice(weights: &[f64], rng: &mut SplitMix64) -> Result<u32, SchedError> {
        let mut total = 0.0_f64;
        for &w in weights {
            if w > 0.0 && w.is_finite() {
                total += w;
            }
        }
        if total <= 0.0 {
            return Err(SchedError::InvalidDistribution(
                "distribution has zero positive mass",
            ));
        }
        let target = rng.next_f64_unit() * total;
        let mut cdf = 0.0_f64;
        let mut last_nonzero = 0u32;
        for (i, &w) in weights.iter().enumerate() {
            if w > 0.0 && w.is_finite() {
                last_nonzero = i as u32;
                cdf += w;
                if cdf > target {
                    return Ok(i as u32);
                }
            }
        }
        Ok(last_nonzero)
    }

    pub fn verify_rejection(
        draft_tokens: &[u32],
        support: DraftSupport<'_>,
        target_probs: &[f32],
        vocab_size: usize,
        seed: u64,
        scratch: &mut DraftScratch,
    ) -> Result<VerifyOutcome, SchedError> {
        if vocab_size == 0 {
            return Err(SchedError::InvalidConfig("vocab_size must be > 0".into()));
        }
        let k_steps = draft_tokens.len();
        let expected_target = (k_steps + 1) * vocab_size;
        if target_probs.len() != expected_target {
            return Err(SchedError::LengthMismatch {
                expected: expected_target,
                got: target_probs.len(),
            });
        }
        if let DraftSupport::GumbelCoupled { base_pos, seed: g_seed } = support {
            return Self::verify_gumbel_coupled(
                draft_tokens,
                target_probs,
                vocab_size,
                base_pos,
                g_seed,
                None,
            );
        }

        match support {
            DraftSupport::Sparse { ids, probs, k } => {
                if k == 0 || ids.len() != k_steps * k || probs.len() != k_steps * k {
                    return Err(SchedError::LengthMismatch {
                        expected: k_steps * k,
                        got: ids.len().min(probs.len()),
                    });
                }
            }
            DraftSupport::Dense { probs, d2t } => {
                let dv = d2t.map_or(vocab_size, |m| m.len());
                if probs.len() != k_steps * dv {
                    return Err(SchedError::LengthMismatch {
                        expected: k_steps * dv,
                        got: probs.len(),
                    });
                }
            }
            DraftSupport::OneHot | DraftSupport::GumbelCoupled { .. } => {}
        }

        scratch.residual_f64.resize(vocab_size, 0.0);
        let mut rng = SplitMix64(seed);

        for (step, &draft_tok) in draft_tokens.iter().enumerate() {
            if (draft_tok as usize) >= vocab_size {
                return Err(SchedError::InvalidConfig(format!(
                    "draft token {draft_tok} >= vocab_size {vocab_size}"
                )));
            }
            let row = &target_probs[step * vocab_size..(step + 1) * vocab_size];
            let mut sum_p = 0.0_f64;
            for (&rv, dst) in row.iter().zip(scratch.residual_f64.iter_mut().take(vocab_size)) {
                let pv = if rv.is_finite() && rv > 0.0 {
                    rv as f64
                } else {
                    0.0
                };
                *dst = pv;
                sum_p += pv;
            }
            if sum_p <= 0.0 {
                return Err(SchedError::InvalidDistribution(
                    "target probs row sums to zero",
                ));
            }
            let inv_p = 1.0 / sum_p;
            for val in scratch.residual_f64.iter_mut().take(vocab_size) {
                *val *= inv_p;
            }
            let p_tok = scratch.residual_f64[draft_tok as usize];

            let q_tok = match support {
                DraftSupport::OneHot => 1.0_f64,
                DraftSupport::Sparse { ids, probs, k } => {
                    let s_ids = &ids[step * k..(step + 1) * k];
                    let s_probs = &probs[step * k..(step + 1) * k];
                    let mut sum_q = 0.0_f64;
                    let mut q_hit = 0.0_f64;
                    for j in 0..k {
                        if s_ids[j] != TOPK_EMPTY_SLOT
                            && (s_ids[j] as usize) < vocab_size
                            && s_probs[j].is_finite()
                            && s_probs[j] > 0.0
                        {
                            sum_q += s_probs[j] as f64;
                        }
                    }
                    let inv_q = if sum_q > 0.0 { 1.0 / sum_q } else { 0.0 };
                    for j in 0..k {
                        if s_ids[j] == draft_tok && s_probs[j].is_finite() && s_probs[j] > 0.0 {
                            q_hit += (s_probs[j] as f64) * inv_q;
                        }
                    }
                    q_hit
                }
                DraftSupport::Dense { probs, d2t } => {
                    let dv = d2t.map_or(vocab_size, |m| m.len());
                    let q_row = &probs[step * dv..(step + 1) * dv];
                    let mut sum_q = 0.0_f64;
                    for &val in q_row {
                        if val.is_finite() && val > 0.0 {
                            sum_q += val as f64;
                        }
                    }
                    let inv_q = if sum_q > 0.0 { 1.0 / sum_q } else { 0.0 };
                    let mut q_hit = 0.0_f64;
                    match d2t {
                        None => {
                            let val = q_row[draft_tok as usize];
                            if val.is_finite() && val > 0.0 {
                                q_hit = (val as f64) * inv_q;
                            }
                        }
                        Some(map) => {
                            for (j, &target_id) in map.iter().enumerate() {
                                if target_id == draft_tok
                                    && q_row[j].is_finite()
                                    && q_row[j] > 0.0
                                {
                                    q_hit += (q_row[j] as f64) * inv_q;
                                }
                            }
                        }
                    }
                    q_hit
                }
                DraftSupport::GumbelCoupled { .. } => unreachable!(),
            };

            let u = rng.next_f64_unit();
            if u * q_tok < p_tok {
                continue;
            }

            // Rejected: form full-support residual norm(max(0, p - q)) in f64.
            match support {
                DraftSupport::OneHot => {
                    scratch.residual_f64[draft_tok as usize] = 0.0;
                }
                DraftSupport::Sparse { ids, probs, k } => {
                    let s_ids = &ids[step * k..(step + 1) * k];
                    let s_probs = &probs[step * k..(step + 1) * k];
                    let mut sum_q = 0.0_f64;
                    for j in 0..k {
                        if s_ids[j] != TOPK_EMPTY_SLOT
                            && (s_ids[j] as usize) < vocab_size
                            && s_probs[j].is_finite()
                            && s_probs[j] > 0.0
                        {
                            sum_q += s_probs[j] as f64;
                        }
                    }
                    let inv_q = if sum_q > 0.0 { 1.0 / sum_q } else { 0.0 };
                    for j in 0..k {
                        let id = s_ids[j];
                        if id != TOPK_EMPTY_SLOT
                            && (id as usize) < vocab_size
                            && s_probs[j].is_finite()
                            && s_probs[j] > 0.0
                        {
                            let idx = id as usize;
                            scratch.residual_f64[idx] =
                                (scratch.residual_f64[idx] - (s_probs[j] as f64) * inv_q).max(0.0);
                        }
                    }
                }
                DraftSupport::Dense { probs, d2t } => {
                    let dv = d2t.map_or(vocab_size, |m| m.len());
                    let q_row = &probs[step * dv..(step + 1) * dv];
                    let mut sum_q = 0.0_f64;
                    for &val in q_row {
                        if val.is_finite() && val > 0.0 {
                            sum_q += val as f64;
                        }
                    }
                    let inv_q = if sum_q > 0.0 { 1.0 / sum_q } else { 0.0 };
                    match d2t {
                        None => {
                            for (&qv_raw, dst) in q_row.iter().zip(scratch.residual_f64.iter_mut().take(vocab_size)) {
                                let qv = if qv_raw.is_finite() && qv_raw > 0.0 {
                                    (qv_raw as f64) * inv_q
                                } else {
                                    0.0
                                };
                                *dst = (*dst - qv).max(0.0);
                            }
                        }
                        Some(map) => {
                            for (j, &target_id) in map.iter().enumerate() {
                                if (target_id as usize) < vocab_size
                                    && q_row[j].is_finite()
                                    && q_row[j] > 0.0
                                {
                                    let idx = target_id as usize;
                                    let qv = (q_row[j] as f64) * inv_q;
                                    scratch.residual_f64[idx] =
                                        (scratch.residual_f64[idx] - qv).max(0.0);
                                }
                            }
                        }
                    }
                }
                DraftSupport::GumbelCoupled { .. } => unreachable!(),
            }

            let correction = match Self::sample_from_f64_slice(&scratch.residual_f64, &mut rng) {
                Ok(tok) => tok,
                Err(_) => {
                    for (&rv, dst) in row.iter().zip(scratch.residual_f64.iter_mut().take(vocab_size)) {
                        *dst = if rv.is_finite() && rv > 0.0 {
                            rv as f64
                        } else {
                            0.0
                        };
                    }
                    Self::sample_from_f64_slice(&scratch.residual_f64, &mut rng)?
                }
            };
            return Ok(VerifyOutcome {
                accepted_count: step,
                correction_token: correction,
            });
        }

        let bonus_row = &target_probs[k_steps * vocab_size..(k_steps + 1) * vocab_size];
        for (&bv, dst) in bonus_row.iter().zip(scratch.residual_f64.iter_mut().take(vocab_size)) {
            *dst = if bv.is_finite() && bv > 0.0 {
                bv as f64
            } else {
                0.0
            };
        }
        let bonus = Self::sample_from_f64_slice(&scratch.residual_f64, &mut rng)?;
        Ok(VerifyOutcome {
            accepted_count: k_steps,
            correction_token: bonus,
        })
    }

    /// Verifies coupled Gumbel-Max drafts. When `d2t` is `Some(table)`, `draft_tokens` are
    /// trimmed draft-vocab indices mapped through `table[id] -> target_id`; when `None`,
    /// `draft_tokens` are already canonical target token IDs.
    pub fn verify_gumbel_coupled(
        draft_tokens: &[u32],
        target_probs: &[f32],
        vocab_size: usize,
        base_pos: u64,
        seed: u64,
        d2t: Option<&[u32]>,
    ) -> Result<VerifyOutcome, SchedError> {
        if vocab_size == 0 {
            return Err(SchedError::InvalidConfig("vocab_size must be > 0".into()));
        }
        let expected = (draft_tokens.len() + 1) * vocab_size;
        if target_probs.len() != expected {
            return Err(SchedError::LengthMismatch {
                expected,
                got: target_probs.len(),
            });
        }

        let pick_gumbel_target = |row: &[f32], pos: u64| -> Result<u32, SchedError> {
            let mut best_tok = None;
            let mut best_score = f64::NEG_INFINITY;
            for (v, &raw_p) in row.iter().enumerate() {
                if !raw_p.is_finite() || raw_p <= 0.0 {
                    continue;
                }
                let score = (raw_p as f64).ln() + philox_gumbel(seed, pos, v as u32);
                if best_tok.is_none() || score > best_score {
                    best_score = score;
                    best_tok = Some(v as u32);
                }
            }
            best_tok.ok_or(SchedError::InvalidDistribution(
                "target probs row has no positive finite probability",
            ))
        };

        for (step, &raw_draft) in draft_tokens.iter().enumerate() {
            let draft_tok = match d2t {
                Some(table) => *table.get(raw_draft as usize).ok_or_else(|| {
                    SchedError::InvalidConfig(format!(
                        "raw draft id {raw_draft} out of d2t range {}",
                        table.len()
                    ))
                })?,
                None => raw_draft,
            };
            let row = &target_probs[step * vocab_size..(step + 1) * vocab_size];
            let target_tok = pick_gumbel_target(row, base_pos + step as u64)?;
            if draft_tok != target_tok {
                return Ok(VerifyOutcome {
                    accepted_count: step,
                    correction_token: target_tok,
                });
            }
        }

        let bonus_row =
            &target_probs[draft_tokens.len() * vocab_size..(draft_tokens.len() + 1) * vocab_size];
        let bonus = pick_gumbel_target(bonus_row, base_pos + draft_tokens.len() as u64)?;
        Ok(VerifyOutcome {
            accepted_count: draft_tokens.len(),
            correction_token: bonus,
        })
    }

    pub fn softmax_rows(
        logits: &[f32],
        vocab_size: usize,
        temperature: f32,
        out_probs: &mut Vec<f32>,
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
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(SchedError::InvalidConfig(format!(
                "softmax_rows requires finite temperature > 0, got {temperature}"
            )));
        }
        out_probs.clear();
        out_probs.resize(logits.len(), 0.0);
        let inv_temp = 1.0_f64 / (temperature as f64);
        for (row, dst) in logits.chunks_exact(vocab_size).zip(out_probs.chunks_exact_mut(vocab_size)) {
            let mut max_s = f64::NEG_INFINITY;
            for &raw in row {
                if raw.is_finite() {
                    let s = (raw as f64) * inv_temp;
                    if s > max_s {
                        max_s = s;
                    }
                }
            }
            if !max_s.is_finite() {
                return Err(SchedError::InvalidDistribution(
                    "logits row has no finite entry",
                ));
            }
            let mut sum_exp = 0.0_f64;
            for (&raw, d) in row.iter().zip(dst.iter_mut()) {
                if raw.is_finite() {
                    let e = ((raw as f64) * inv_temp - max_s).exp();
                    *d = e as f32;
                    sum_exp += e;
                } else {
                    *d = 0.0;
                }
            }
            if sum_exp <= 0.0 || !sum_exp.is_finite() {
                return Err(SchedError::InvalidDistribution(
                    "softmax denominator non-positive",
                ));
            }
            let inv_sum = 1.0_f64 / sum_exp;
            for (&raw, d) in row.iter().zip(dst.iter_mut()) {
                if raw.is_finite() {
                    *d = ((((raw as f64) * inv_temp - max_s).exp()) * inv_sum) as f32;
                }
            }
        }
        Ok(())
    }

    pub fn verify_tree_greedy(
        plan: &SpecTreePlan,
        target_logits_or_probs: &[f32],
        vocab_size: usize,
    ) -> Result<SpecTreeVerifyOutcome, SchedError> {
        if vocab_size == 0 || plan.node_count == 0 {
            return Err(SchedError::InvalidConfig(
                "verify_tree_greedy requires vocab_size > 0 and node_count >= 1".into(),
            ));
        }
        let expected = plan.node_count * vocab_size;
        if target_logits_or_probs.len() != expected {
            return Err(SchedError::LengthMismatch {
                expected,
                got: target_logits_or_probs.len(),
            });
        }

        let mut committed_tokens = Vec::with_capacity(plan.node_count);
        let mut accepted_node_path = Vec::with_capacity(plan.node_count);
        accepted_node_path.push(0);
        let mut cur_node = 0usize;

        loop {
            let row = &target_logits_or_probs[cur_node * vocab_size..(cur_node + 1) * vocab_size];
            let target_tok = Self::argmax_row(row)?;
            let parent_i8 = cur_node as i8;
            let matched_child = (cur_node + 1..plan.node_count)
                .find(|&c| plan.parent_idx[c] == parent_i8 && plan.nodes[c].token_id == target_tok);
            committed_tokens.push(target_tok);
            if let Some(child_idx) = matched_child {
                accepted_node_path.push(child_idx);
                cur_node = child_idx;
            } else {
                break;
            }
        }

        let accepted_draft_count = committed_tokens.len().saturating_sub(1);
        Ok(SpecTreeVerifyOutcome {
            committed_tokens,
            accepted_node_path,
            accepted_draft_count,
        })
    }

    pub fn verify_tree_leviathan_deterministic(
        plan: &SpecTreePlan,
        target_probs: &[f32],
        vocab_size: usize,
        seed: u64,
        scratch: &mut DraftScratch,
    ) -> Result<SpecTreeVerifyOutcome, SchedError> {
        Self::verify_tree_leviathan_stochastic(
            plan,
            target_probs,
            vocab_size,
            None,
            seed,
            scratch,
        )
    }

    /// Lossless Leviathan / SpecInfer tree verification at `T > 0`.
    /// When `node_draft_distributions` is `Some`, it provides `[plan.node_count, vocab_size]`
    /// proposal distributions (row `c` for child `c`); when `None`, proposals are treated as
    /// deterministic point masses preserving zero-KL marginal equivalence with `target_probs`.
    pub fn verify_tree_leviathan_stochastic(
        plan: &SpecTreePlan,
        target_probs: &[f32],
        vocab_size: usize,
        node_draft_distributions: Option<&[f32]>,
        seed: u64,
        scratch: &mut DraftScratch,
    ) -> Result<SpecTreeVerifyOutcome, SchedError> {
        if vocab_size == 0 || plan.node_count == 0 {
            return Err(SchedError::InvalidConfig(
                "verify_tree_leviathan requires vocab_size > 0 and node_count >= 1".into(),
            ));
        }
        let expected = plan.node_count * vocab_size;
        if target_probs.len() != expected {
            return Err(SchedError::LengthMismatch {
                expected,
                got: target_probs.len(),
            });
        }
        if let Some(q_all) = node_draft_distributions
            && q_all.len() != expected
        {
            return Err(SchedError::LengthMismatch {
                expected,
                got: q_all.len(),
            });
        }

        scratch.residual_f64.resize(vocab_size, 0.0);
        let mut rng = SplitMix64(seed);
        let mut committed_tokens = Vec::with_capacity(plan.node_count);
        let mut accepted_node_path = Vec::with_capacity(plan.node_count);
        accepted_node_path.push(0);
        let mut cur_node = 0usize;

        loop {
            let row = &target_probs[cur_node * vocab_size..(cur_node + 1) * vocab_size];
            let mut sum_res = 0.0_f64;
            for (dst, &raw) in scratch.residual_f64.iter_mut().zip(row.iter()) {
                let pv = if raw.is_finite() && raw > 0.0 {
                    raw as f64
                } else {
                    0.0
                };
                *dst = pv;
                sum_res += pv;
            }
            if sum_res <= 0.0 {
                return Err(SchedError::InvalidDistribution(
                    "target probs row sums to zero",
                ));
            }
            let inv_sum = 1.0_f64 / sum_res;
            for dst in &mut scratch.residual_f64 {
                *dst *= inv_sum;
            }
            sum_res = 1.0;

            let parent_i8 = cur_node as i8;
            let mut next_child: Option<usize> = None;

            for child_idx in (cur_node + 1)..plan.node_count {
                if plan.parent_idx[child_idx] != parent_i8 {
                    continue;
                }
                let draft_tok = plan.nodes[child_idx].token_id;
                if (draft_tok as usize) >= vocab_size {
                    return Err(SchedError::InvalidConfig(format!(
                        "draft token {draft_tok} >= vocab_size {vocab_size}"
                    )));
                }
                if sum_res <= 0.0 {
                    break;
                }

                if let Some(q_all) = node_draft_distributions {
                    let q_row = &q_all[child_idx * vocab_size..(child_idx + 1) * vocab_size];
                    let mut sum_q = 0.0_f64;
                    for &val in q_row {
                        if val.is_finite() && val > 0.0 {
                            sum_q += val as f64;
                        }
                    }
                    let inv_q = if sum_q > 0.0 { 1.0 / sum_q } else { 0.0 };
                    let q_tok = if q_row[draft_tok as usize].is_finite()
                        && q_row[draft_tok as usize] > 0.0
                    {
                        (q_row[draft_tok as usize] as f64) * inv_q
                    } else {
                        0.0
                    };
                    let p_cur_tok = scratch.residual_f64[draft_tok as usize] / sum_res;
                    let u = rng.next_f64_unit();
                    if q_tok > 0.0 && u * q_tok < p_cur_tok {
                        next_child = Some(child_idx);
                        break;
                    }
                    // Reject: form norm(max(0, p_cur - q_row)) in place.
                    let inv_res = 1.0_f64 / sum_res;
                    let mut new_sum = 0.0_f64;
                    for (dst, &qv_raw) in scratch.residual_f64.iter_mut().zip(q_row.iter()) {
                        let p_v = *dst * inv_res;
                        let q_v = if qv_raw.is_finite() && qv_raw > 0.0 {
                            (qv_raw as f64) * inv_q
                        } else {
                            0.0
                        };
                        let rem = (p_v - q_v).max(0.0);
                        *dst = rem;
                        new_sum += rem;
                    }
                    sum_res = new_sum;
                } else {
                    let p_cur_tok = scratch.residual_f64[draft_tok as usize] / sum_res;
                    let u = rng.next_f64_unit();
                    if u < p_cur_tok {
                        next_child = Some(child_idx);
                        break;
                    }
                    let removed = scratch.residual_f64[draft_tok as usize];
                    scratch.residual_f64[draft_tok as usize] = 0.0;
                    sum_res = (sum_res - removed).max(0.0);
                }
            }

            if let Some(child_idx) = next_child {
                let tok = plan.nodes[child_idx].token_id;
                committed_tokens.push(tok);
                accepted_node_path.push(child_idx);
                cur_node = child_idx;
            } else {
                let sampled = if sum_res > 0.0 {
                    Self::sample_from_f64_slice(&scratch.residual_f64, &mut rng)?
                } else {
                    for (dst, &raw) in scratch.residual_f64.iter_mut().zip(row.iter()) {
                        *dst = if raw.is_finite() && raw > 0.0 {
                            raw as f64
                        } else {
                            0.0
                        };
                    }
                    Self::sample_from_f64_slice(&scratch.residual_f64, &mut rng)?
                };
                committed_tokens.push(sampled);
                break;
            }
        }

        let accepted_draft_count = committed_tokens.len().saturating_sub(1);
        Ok(SpecTreeVerifyOutcome {
            committed_tokens,
            accepted_node_path,
            accepted_draft_count,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecTreeVerifyOutcome {
    pub committed_tokens: Vec<u32>,
    pub accepted_node_path: Vec<usize>,
    pub accepted_draft_count: usize,
}

/// Strategy for choosing speculative draft block length per round.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftPolicyKind {
    Static,
    #[default]
    Voi,
    Adaptive,
}

/// Number of confidence calibration bins over `z = -log10(1 - p)`.
pub const ADAPTIVE_CONF_BINS: usize = 16;

/// Configuration for [`AdaptiveDraftPolicy`].
#[derive(Clone, Debug)]
pub struct AdaptiveDraftConfig {
    pub max_draft: usize,
    pub z_max: f64,
    pub decay: f64,
    pub prior_strength_n0: f64,
    pub ridge_lambda: f64,
    pub refit_interval: usize,
    pub cost_ema_alpha: f64,
    pub tie_breaker_tol: f64,
    pub init_verify_base_ms: f64,
    pub init_per_draft_ms: f64,
}

impl Default for AdaptiveDraftConfig {
    fn default() -> Self {
        Self {
            max_draft: 8,
            z_max: 4.0,
            decay: 0.985,
            prior_strength_n0: 4.0,
            ridge_lambda: 0.25,
            refit_interval: 8,
            cost_ema_alpha: 0.15,
            tie_breaker_tol: 0.02,
            init_verify_base_ms: 1.0,
            init_per_draft_ms: 0.18,
        }
    }
}

/// Hardware-agnostic, online-calibrated speculative draft-width policy.
///
/// Calibrates draft confidence into acceptance probability using 16 bins over
/// `z = -log10(1 - conf)` shrunk toward a periodically refitted ridge logistic
/// prior, and divides expected speculative yield `E[T](R)` by live measured
/// per-width wall-clock cost `cost(R)`.
#[derive(Clone, Debug)]
pub struct AdaptiveDraftPolicy {
    cfg: AdaptiveDraftConfig,
    bin_accepts: [f64; ADAPTIVE_CONF_BINS],
    bin_trials: [f64; ADAPTIVE_CONF_BINS],
    w0: f64,
    w1: f64,
    cost_ema: Vec<f64>,
    cost_seen: Vec<bool>,
    rounds: usize,
}

impl Default for AdaptiveDraftPolicy {
    fn default() -> Self {
        Self::new(AdaptiveDraftConfig::default())
    }
}

impl AdaptiveDraftPolicy {
    pub fn new(mut cfg: AdaptiveDraftConfig) -> Self {
        cfg.max_draft = cfg.max_draft.clamp(1, 16);
        cfg.z_max = if cfg.z_max.is_finite() && cfg.z_max > 0.1 {
            cfg.z_max
        } else {
            4.0
        };
        cfg.decay = if cfg.decay.is_finite() {
            cfg.decay.clamp(0.5, 1.0)
        } else {
            0.985
        };
        cfg.prior_strength_n0 = if cfg.prior_strength_n0.is_finite() {
            cfg.prior_strength_n0.max(0.25)
        } else {
            4.0
        };
        cfg.ridge_lambda = if cfg.ridge_lambda.is_finite() {
            cfg.ridge_lambda.max(1e-4)
        } else {
            0.25
        };
        cfg.refit_interval = cfg.refit_interval.max(1);
        cfg.cost_ema_alpha = if cfg.cost_ema_alpha.is_finite() {
            cfg.cost_ema_alpha.clamp(0.01, 1.0)
        } else {
            0.15
        };
        cfg.tie_breaker_tol = if cfg.tie_breaker_tol.is_finite() {
            cfg.tie_breaker_tol.clamp(0.0, 0.25)
        } else {
            0.02
        };
        cfg.init_verify_base_ms = if cfg.init_verify_base_ms.is_finite() && cfg.init_verify_base_ms > 0.0 {
            cfg.init_verify_base_ms
        } else {
            1.0
        };
        cfg.init_per_draft_ms = if cfg.init_per_draft_ms.is_finite() && cfg.init_per_draft_ms >= 0.0 {
            cfg.init_per_draft_ms
        } else {
            0.18
        };

        let cost_ema = (0..=cfg.max_draft)
            .map(|r| cfg.init_verify_base_ms + (r as f64) * cfg.init_per_draft_ms)
            .collect();
        let cost_seen = vec![false; cfg.max_draft + 1];

        Self {
            cfg,
            bin_accepts: [0.0; ADAPTIVE_CONF_BINS],
            bin_trials: [0.0; ADAPTIVE_CONF_BINS],
            w0: -0.35,
            w1: 1.35,
            cost_ema,
            cost_seen,
            rounds: 0,
        }
    }

    pub fn config(&self) -> &AdaptiveDraftConfig {
        &self.cfg
    }

    pub fn prior_weights(&self) -> (f64, f64) {
        (self.w0, self.w1)
    }

    pub fn bin_stats(&self) -> (&[f64; ADAPTIVE_CONF_BINS], &[f64; ADAPTIVE_CONF_BINS]) {
        (&self.bin_accepts, &self.bin_trials)
    }

    #[inline]
    pub fn confidence_to_z(conf: f32) -> f64 {
        let p = if conf.is_finite() {
            (conf as f64).clamp(1e-6, 1.0 - 1e-6)
        } else {
            0.5
        };
        (-(1.0 - p).log10()).clamp(0.0, 4.0)
    }

    #[inline]
    pub fn bin_index(&self, z: f64) -> usize {
        let zc = if z.is_finite() {
            z.clamp(0.0, self.cfg.z_max)
        } else {
            0.0
        };
        let scaled = (zc / self.cfg.z_max) * (ADAPTIVE_CONF_BINS as f64);
        scaled.floor().clamp(0.0, (ADAPTIVE_CONF_BINS - 1) as f64) as usize
    }

    #[inline]
    pub fn prior_prob(&self, z: f64) -> f64 {
        let lin = (self.w0 + self.w1 * z).clamp(-20.0, 20.0);
        1.0 / (1.0 + (-lin).exp())
    }

    #[inline]
    pub fn calibrated_prob(&self, conf: f32) -> f64 {
        let z = Self::confidence_to_z(conf);
        let b = self.bin_index(z);
        let p_prior = self.prior_prob(z);
        let n0 = self.cfg.prior_strength_n0;
        ((self.bin_accepts[b] + n0 * p_prior) / (self.bin_trials[b] + n0)).clamp(1e-4, 1.0 - 1e-4)
    }

    pub fn cost_for_width(&self, r: usize) -> f64 {
        let r_idx = r.min(self.cfg.max_draft);
        if self.cost_seen[r_idx] {
            return self.cost_ema[r_idx].max(1e-6);
        }

        let left = (0..r_idx).rfind(|&i| self.cost_seen[i]);
        let right = ((r_idx + 1)..=self.cfg.max_draft).find(|&i| self.cost_seen[i]);
        match (left, right) {
            (Some(l), Some(ri)) => {
                let c_l = self.cost_ema[l];
                let c_r = self.cost_ema[ri];
                let t = ((r_idx - l) as f64) / ((ri - l) as f64);
                (c_l + (c_r - c_l) * t).max(1e-6)
            }
            (Some(l), None) => {
                let prev = (0..l).rfind(|&i| self.cost_seen[i]);
                let slope = match prev {
                    Some(l2) => ((self.cost_ema[l] - self.cost_ema[l2]) / ((l - l2) as f64))
                        .max(self.cfg.init_per_draft_ms * 0.25),
                    None => self.cfg.init_per_draft_ms,
                };
                (self.cost_ema[l] + ((r_idx - l) as f64) * slope).max(1e-6)
            }
            (None, Some(ri)) => {
                let next = ((ri + 1)..=self.cfg.max_draft).find(|&i| self.cost_seen[i]);
                let slope = match next {
                    Some(r2) => ((self.cost_ema[r2] - self.cost_ema[ri]) / ((r2 - ri) as f64))
                        .max(0.0),
                    None => self.cfg.init_per_draft_ms,
                };
                (self.cost_ema[ri] - ((ri - r_idx) as f64) * slope).max(self.cost_ema[ri] * 0.25).max(1e-6)
            }
            (None, None) => self.cost_ema[r_idx].max(1e-6),
        }
    }

    pub fn expected_tokens(&self, confidences: &[f32], r: usize) -> f64 {
        let r_eff = r.min(confidences.len());
        let mut sum = 1.0_f64;
        let mut prod = 1.0_f64;
        for &c in &confidences[..r_eff] {
            prod *= self.calibrated_prob(c);
            sum += prod;
        }
        sum
    }

    #[inline]
    pub fn expected_rate(&self, confidences: &[f32], r: usize) -> f64 {
        self.expected_tokens(confidences, r) / self.cost_for_width(r)
    }

    pub fn select_draft_width(&self, confidences: &[f32], max_r: usize) -> usize {
        let r_cap = max_r.min(self.cfg.max_draft).min(confidences.len());
        let mut best_rate = f64::NEG_INFINITY;
        let mut rates = [0.0_f64; 17];
        for (r, slot) in rates.iter_mut().enumerate().take(r_cap + 1) {
            let rate = self.expected_rate(confidences, r);
            *slot = rate;
            if rate > best_rate {
                best_rate = rate;
            }
        }
        let threshold = best_rate * (1.0 - self.cfg.tie_breaker_tol);
        for (r, &rate) in rates.iter().enumerate().take(r_cap + 1) {
            if rate >= threshold {
                return r;
            }
        }
        0
    }

    /// Evaluates whether autoregressive drafting should extend from `m` to `m + 1` tokens
    /// conservatively assuming the next draft token maintains the latest confidence.
    pub fn should_continue_drafting(&self, draft_confidences: &[f32], max_r: usize) -> bool {
        let m = draft_confidences.len();
        let cap = max_r.min(self.cfg.max_draft);
        if m >= cap {
            return false;
        }
        let last_conf = *draft_confidences.last().unwrap_or(&0.5);
        let mut ext = [0.5_f32; 17];
        let copy_len = m.min(16);
        ext[..copy_len].copy_from_slice(&draft_confidences[..copy_len]);
        ext[copy_len] = last_conf;
        let cur_rate = self.expected_rate(&ext[..copy_len + 1], copy_len);
        let next_rate = self.expected_rate(&ext[..copy_len + 1], copy_len + 1);
        next_rate > cur_rate * (1.0 + self.cfg.tie_breaker_tol)
    }

    pub fn observe_plain_step(&mut self, plain_ms: f64) {
        if plain_ms.is_finite() && plain_ms > 0.0 {
            if !self.cost_seen[0] {
                self.cost_ema[0] = plain_ms;
                self.cost_seen[0] = true;
            } else {
                let a = self.cfg.cost_ema_alpha;
                self.cost_ema[0] = (1.0 - a) * self.cost_ema[0] + a * plain_ms;
            }
        }
    }

    pub fn observe_round(&mut self, draft_confidences: &[f32], accepted_count: usize, round_cost_ms: f64) {
        for b in 0..ADAPTIVE_CONF_BINS {
            self.bin_accepts[b] *= self.cfg.decay;
            self.bin_trials[b] *= self.cfg.decay;
        }

        let n_acc = accepted_count.min(draft_confidences.len());
        for &conf in &draft_confidences[..n_acc] {
            let b = self.bin_index(Self::confidence_to_z(conf));
            self.bin_accepts[b] += 1.0;
            self.bin_trials[b] += 1.0;
        }
        if accepted_count < draft_confidences.len() {
            let b = self.bin_index(Self::confidence_to_z(draft_confidences[accepted_count]));
            self.bin_trials[b] += 1.0;
        }

        let r = draft_confidences.len().min(self.cfg.max_draft);
        if round_cost_ms.is_finite() && round_cost_ms > 0.0 {
            if !self.cost_seen[r] {
                self.cost_ema[r] = round_cost_ms;
                self.cost_seen[r] = true;
            } else {
                let a = self.cfg.cost_ema_alpha;
                self.cost_ema[r] = (1.0 - a) * self.cost_ema[r] + a * round_cost_ms;
            }
        }

        self.rounds += 1;
        if self.rounds.is_multiple_of(self.cfg.refit_interval) {
            self.refit_logistic_prior();
        }
    }

    fn refit_logistic_prior(&mut self) {
        let mut w0 = self.w0;
        let mut w1 = self.w1;
        let bin_w = self.cfg.z_max / (ADAPTIVE_CONF_BINS as f64);
        let lambda = self.cfg.ridge_lambda;

        for _ in 0..6 {
            let mut g0 = lambda * (w0 - 0.0);
            let mut g1 = lambda * (w1 - 1.0);
            let mut h00 = lambda;
            let mut h01 = 0.0_f64;
            let mut h11 = lambda;

            for b in 0..ADAPTIVE_CONF_BINS {
                let n = self.bin_trials[b];
                if n <= 1e-12 {
                    continue;
                }
                let a = self.bin_accepts[b].clamp(0.0, n);
                let z = ((b as f64) + 0.5) * bin_w;
                let lin = (w0 + w1 * z).clamp(-20.0, 20.0);
                let p = 1.0 / (1.0 + (-lin).exp());
                let diff = n * p - a;
                let weight = (n * p * (1.0 - p)).max(1e-9);
                g0 += diff;
                g1 += z * diff;
                h00 += weight;
                h01 += z * weight;
                h11 += z * z * weight;
            }

            let det = h00 * h11 - h01 * h01;
            if !det.is_finite() || det <= 1e-12 {
                break;
            }
            let dw0 = (-(h11 * g0 - h01 * g1) / det).clamp(-1.5, 1.5);
            let dw1 = (-(h00 * g1 - h01 * g0) / det).clamp(-1.5, 1.5);
            let next_w0 = (w0 + 0.75 * dw0).clamp(-8.0, 8.0);
            let next_w1 = (w1 + 0.75 * dw1).clamp(0.0, 8.0);
            if !next_w0.is_finite() || !next_w1.is_finite() {
                break;
            }
            w0 = next_w0;
            w1 = next_w1;
        }

        self.w0 = w0;
        self.w1 = w1;
    }
}

#[cfg(test)]
mod adaptive_draft_tests {
    use super::*;

    #[test]
    fn calibrated_prob_is_monotone_and_selects_wider_block_for_high_conf() {
        let mut policy = AdaptiveDraftPolicy::default();
        for round in 0..32 {
            let (confs, acc) = if round % 2 == 0 {
                ([0.99f32, 0.99, 0.99, 0.99, 0.99, 0.99], 6)
            } else {
                ([0.40f32, 0.40, 0.40, 0.40, 0.40, 0.40], 0)
            };
            policy.observe_round(&confs, acc, 1.5);
        }

        let p_low = policy.calibrated_prob(0.40);
        let p_mid = policy.calibrated_prob(0.85);
        let p_high = policy.calibrated_prob(0.99);
        assert!(p_high > p_mid, "p_high={p_high} <= p_mid={p_mid}");
        assert!(p_mid > p_low, "p_mid={p_mid} <= p_low={p_low}");

        let w_low = policy.select_draft_width(&[0.35; 6], 6);
        let w_high = policy.select_draft_width(&[0.99; 6], 6);
        assert!(w_high > w_low, "expected high-conf width {w_high} > low-conf width {w_low}");
    }

    #[test]
    fn tie_breaker_prefers_smaller_r_within_two_percent() {
        let mut policy = AdaptiveDraftPolicy::new(AdaptiveDraftConfig {
            max_draft: 2,
            prior_strength_n0: 10_000.0,
            tie_breaker_tol: 0.02,
            ..Default::default()
        });
        // Tune prior so calibrated_prob(0.5) ~= 0.50: p0 -> w0 = 0, w1 = 0 -> p = 0.5
        policy.w0 = 0.0;
        policy.w1 = 0.0;
        // At p = 0.5: E[T](1) = 1.50, E[T](2) = 1.75.
        // Set cost(1) = 1.0 -> rate(1) = 1.50.
        policy.observe_round(&[0.5], 0, 1.0);
        // To make rate(2) = 1.50 * 1.01 = 1.515 -> cost(2) = 1.75 / 1.515 = 1.1551155
        let mut p_one_pct = policy.clone();
        p_one_pct.observe_round(&[0.5, 0.5], 1, 1.75 / 1.515);
        p_one_pct.w0 = 0.0;
        p_one_pct.w1 = 0.0;
        p_one_pct.bin_accepts = [0.0; ADAPTIVE_CONF_BINS];
        p_one_pct.bin_trials = [0.0; ADAPTIVE_CONF_BINS];
        assert_eq!(p_one_pct.select_draft_width(&[0.5, 0.5], 2), 1);

        // Make rate(2) = 1.50 * 1.04 = 1.56 -> cost(2) = 1.75 / 1.56 -> switches to 2
        let mut p_four_pct = policy;
        p_four_pct.observe_round(&[0.5, 0.5], 1, 1.75 / 1.56);
        p_four_pct.w0 = 0.0;
        p_four_pct.w1 = 0.0;
        p_four_pct.bin_accepts = [0.0; ADAPTIVE_CONF_BINS];
        p_four_pct.bin_trials = [0.0; ADAPTIVE_CONF_BINS];
        assert_eq!(p_four_pct.select_draft_width(&[0.5, 0.5], 2), 2);
    }

    #[test]
    fn adapts_across_prose_to_code_and_back_to_prose_regimes() {
        let mut policy = AdaptiveDraftPolicy::default();
        policy.observe_plain_step(1.0);
        for r in 1..=6 {
            policy.observe_round(&vec![0.8; r], r, 1.0 + 0.14 * (r as f64));
        }
        policy.bin_accepts = [0.0; ADAPTIVE_CONF_BINS];
        policy.bin_trials = [0.0; ADAPTIVE_CONF_BINS];

        let mut rng = SplitMix64(0xACE0_2026);
        // Regime 1: low-acceptance prose (conf ~ 0.45, p_acc = 0.35)
        for _ in 0..60 {
            let confs = [0.45f32; 6];
            let r = policy.select_draft_width(&confs, 6);
            let mut acc = 0usize;
            for _ in 0..r {
                if rng.next_f64_unit() < 0.35 {
                    acc += 1;
                } else {
                    break;
                }
            }
            policy.observe_round(&confs[..r], acc, 1.0 + 0.14 * (r as f64));
        }
        let prose1_width = policy.select_draft_width(&[0.45f32; 6], 6);

        // Regime 2: high-acceptance code (conf ~ 0.96, p_acc = 0.92)
        for _ in 0..60 {
            let confs = [0.96f32; 6];
            let r = policy.select_draft_width(&confs, 6);
            let mut acc = 0usize;
            for _ in 0..r {
                if rng.next_f64_unit() < 0.92 {
                    acc += 1;
                } else {
                    break;
                }
            }
            policy.observe_round(&confs[..r], acc, 1.0 + 0.14 * (r as f64));
        }
        let code_width = policy.select_draft_width(&[0.96f32; 6], 6);

        // Regime 3: switch back to prose -> shrinks again
        for _ in 0..60 {
            let confs = [0.45f32; 6];
            let r = policy.select_draft_width(&confs, 6);
            let mut acc = 0usize;
            for _ in 0..r {
                if rng.next_f64_unit() < 0.35 {
                    acc += 1;
                } else {
                    break;
                }
            }
            policy.observe_round(&confs[..r], acc, 1.0 + 0.14 * (r as f64));
        }
        let prose2_width = policy.select_draft_width(&[0.45f32; 6], 6);

        assert!(
            code_width > prose1_width,
            "code_width ({code_width}) should exceed prose1_width ({prose1_width})"
        );
        assert!(
            prose2_width < code_width,
            "prose2_width ({prose2_width}) should shrink below code_width ({code_width})"
        );
    }

    #[test]
    fn censored_tail_ignores_unverified_positions_after_rejection() {
        let mut policy = AdaptiveDraftPolicy::default();
        policy.observe_round(&[0.99, 0.95, 0.90, 0.85, 0.80, 0.75], 0, 1.8);
        let (accepts, trials) = policy.bin_stats();
        let total_accepts: f64 = accepts.iter().sum();
        let total_trials: f64 = trials.iter().sum();
        assert!(
            (total_accepts - 0.0).abs() < 1e-9,
            "expected 0 accepts on rejection at idx 0, got {total_accepts}"
        );
        assert!(
            (total_trials - 1.0).abs() < 1e-9,
            "expected 1 verified trial on rejection at idx 0, got {total_trials}"
        );
    }

    #[test]
    fn cost_interpolation_fills_unseen_intermediate_widths() {
        let mut policy = AdaptiveDraftPolicy::default();
        policy.observe_round(&[0.9], 1, 1.0);
        policy.observe_round(&[0.9, 0.9, 0.9], 3, 2.0);
        let c2 = policy.cost_for_width(2);
        assert!((c2 - 1.5).abs() < 1e-9, "expected linear interp 1.5, got {c2}");
    }
}

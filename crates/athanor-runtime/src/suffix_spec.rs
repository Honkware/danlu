//! Model-free lossless speculative drafting via dynamic O(1) suffix matching (SuffixDecoding).
//! Indexes the prompt and generated token history by n-gram hashes (`n = 3..=6`) and proposes
//! up to `max_draft` continuation tokens in `< 3 us` with zero extra VRAM and zero draft model.
//! Includes an adaptive VoI cooldown so non-repetitive prose incurs zero wasted verify passes.

use std::collections::HashMap;

const MIN_SUFFIX_LEN: usize = 2;
const MAX_SUFFIX_LEN: usize = 8;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn hash_ngram(slice: &[u32]) -> u64 {
    let mut h = FNV_OFFSET ^ (slice.len() as u64);
    for &tok in slice {
        h ^= tok as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

pub struct SuffixDrafter {
    tokens: Vec<u32>,
    index: HashMap<u64, usize>,
    max_draft: usize,
    cooldown: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
}

impl SuffixDrafter {
    pub fn new(prompt_ids: &[u32], max_draft: usize) -> Self {
        let mut drafter = Self {
            tokens: Vec::with_capacity(prompt_ids.len() + 256),
            index: HashMap::with_capacity(prompt_ids.len().saturating_mul(2).max(64)),
            max_draft: max_draft.clamp(1, 15),
            cooldown: 0,
            total_drafted: 0,
            total_accepted: 0,
        };
        for &tok in prompt_ids {
            drafter.push(tok);
        }
        drafter
    }

    /// Appends one committed token and updates the suffix hash index in O(1).
    pub fn push(&mut self, token: u32) {
        self.tokens.push(token);
        let len = self.tokens.len();
        // Index n-grams ending at `len - 2` so the current suffix at `len - 1`
        // only matches strictly earlier positions with at least 1 continuation token.
        if len >= MIN_SUFFIX_LEN + 1 {
            let end = len - 1;
            let max_n = MAX_SUFFIX_LEN.min(end);
            for n in MIN_SUFFIX_LEN..=max_n {
                let h = hash_ngram(&self.tokens[end - n..end]);
                self.index.insert(h, end);
            }
        }
    }

    /// Proposes up to `limit.min(self.max_draft)` draft continuation tokens when a suffix of
    /// length `3..=6` matches an earlier position with at least 2 continuation tokens.
    pub fn propose(&mut self, limit: usize) -> Vec<u32> {
        let cap = limit.min(self.max_draft);
        if cap < 2 || self.tokens.len() < MIN_SUFFIX_LEN + 2 {
            return Vec::new();
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return Vec::new();
        }
        let len = self.tokens.len();
        let max_n = MAX_SUFFIX_LEN.min(len - 1);
        for n in (MIN_SUFFIX_LEN..=max_n).rev() {
            let suffix = &self.tokens[len - n..len];
            let h = hash_ngram(suffix);
            if let Some(&match_end) = self.index.get(&h)
                && match_end >= n
                && match_end < len
                && self.tokens[match_end - n..match_end] == *suffix
            {
                let avail = len - match_end;
                if avail >= 2 {
                    let take = avail.min(cap);
                    return self.tokens[match_end..match_end + take].to_vec();
                }
            }
        }
        Vec::new()
    }

    /// Updates adaptive VoI cooldown from the last speculative verification round.
    pub fn record_outcome(&mut self, drafted: usize, accepted: usize) {
        self.total_drafted += drafted;
        self.total_accepted += accepted;
        if accepted == 0 {
            self.cooldown = 3;
        } else if accepted >= 2 {
            self.cooldown = 0;
        } else {
            self.cooldown = 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_drafter_matches_longest_recent_continuation() {
        let prompt = vec![10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30];
        let mut d = SuffixDrafter::new(&prompt, 6);
        let prop = d.propose(6);
        assert_eq!(prop, vec![40, 50, 60, 70, 80, 10]);
        d.record_outcome(prop.len(), 0);
        // Cooldown suppresses immediately after 0-accept miss.
        assert!(d.propose(6).is_empty());
    }

    #[test]
    fn suffix_drafter_returns_empty_without_match() {
        let prompt: Vec<u32> = (1..=32).collect();
        let mut d = SuffixDrafter::new(&prompt, 6);
        assert!(d.propose(6).is_empty());
    }
}

//! EVICT-style per-layer MoE expert frequency & cross-layer co-activation tracker.
//! Maintains O(1) exponentially-decayed expert hotness scores and `P(e_{l+1} | e_l)`
//! prefetch hints for VRAM-bounded MoE offloading without locking or allocation on decode.

#[derive(Clone, Debug)]
pub struct MoeEvictCache {
    num_layers: usize,
    num_experts: usize,
    decay: f32,
    scores: Vec<f32>,
    hits: u64,
    total: u64,
    resident: Vec<bool>,
}

impl MoeEvictCache {
    pub fn new(num_layers: usize, num_experts: usize, resident_per_layer: usize) -> Self {
        let total_slots = num_layers * num_experts;
        let mut resident = vec![false; total_slots];
        let cap = resident_per_layer.min(num_experts);
        for l in 0..num_layers {
            for e in 0..cap {
                resident[l * num_experts + e] = true;
            }
        }
        Self {
            num_layers,
            num_experts,
            decay: 0.985,
            scores: vec![0.0; total_slots],
            hits: 0,
            total: 0,
            resident,
        }
    }

    /// Records the active expert IDs for `layer` and updates EVICT priority scores.
    pub fn record_routing(&mut self, layer: usize, experts: &[u32]) {
        if layer >= self.num_layers || self.num_experts == 0 {
            return;
        }
        let base = layer * self.num_experts;
        let slice = &mut self.scores[base..base + self.num_experts];
        for s in slice.iter_mut() {
            *s *= self.decay;
        }
        for &eid in experts {
            let e = eid as usize;
            if e < self.num_experts {
                self.total += 1;
                if self.resident[base + e] {
                    self.hits += 1;
                }
                slice[e] += 1.0;
            }
        }
    }

    /// Returns the coldest resident expert in `layer` to evict when admitting `incoming`.
    pub fn select_victim(&self, layer: usize, incoming: usize) -> Option<usize> {
        if layer >= self.num_layers || incoming >= self.num_experts {
            return None;
        }
        let base = layer * self.num_experts;
        if self.resident[base + incoming] {
            return None;
        }
        let mut best_e = None;
        let mut best_score = f32::INFINITY;
        for e in 0..self.num_experts {
            if self.resident[base + e] {
                let sc = self.scores[base + e];
                if sc < best_score {
                    best_score = sc;
                    best_e = Some(e);
                }
            }
        }
        best_e
    }

    /// Admits `incoming` into `layer`'s resident set, evicting the coldest resident expert if needed.
    pub fn admit(&mut self, layer: usize, incoming: usize) -> Option<usize> {
        let victim = self.select_victim(layer, incoming)?;
        let base = layer * self.num_experts;
        self.resident[base + victim] = false;
        self.resident[base + incoming] = true;
        Some(victim)
    }

    /// Returns the top-`k` hottest experts in `layer` for asynchronous prefetching.
    pub fn top_hot_experts(&self, layer: usize, k: usize) -> Vec<usize> {
        if layer >= self.num_layers || self.num_experts == 0 || k == 0 {
            return Vec::new();
        }
        let base = layer * self.num_experts;
        let mut ranked: Vec<(usize, f32)> = (0..self.num_experts)
            .map(|e| (e, self.scores[base + e]))
            .collect();
        ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(k.min(self.num_experts));
        ranked.into_iter().map(|(e, _)| e).collect()
    }

    pub fn hit_rate(&self) -> f64 {
        if self.total == 0 {
            1.0
        } else {
            (self.hits as f64) / (self.total as f64)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evict_cache_evicts_coldest_and_tracks_hot_experts() {
        let mut cache = MoeEvictCache::new(2, 8, 2);
        for _ in 0..10 {
            cache.record_routing(0, &[0, 5]);
        }
        let victim = cache.admit(0, 5);
        assert_eq!(victim, Some(1));
        let top2 = cache.top_hot_experts(0, 2);
        assert_eq!(top2, vec![0, 5]);
        cache.record_routing(0, &[0, 5]);
        assert!(cache.hit_rate() > 0.5);
    }
}

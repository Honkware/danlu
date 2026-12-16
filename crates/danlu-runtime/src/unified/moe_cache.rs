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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertLocation {
    VramSlot(usize),
    HostCold,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertSwapPlan {
    pub layer: usize,
    pub vram_slot: usize,
    pub evict_expert: usize,
    pub admit_expert: usize,
}

/// Manages per-layer GPU hot expert slots, EVICT-based cold->hot promotion plans,
/// and cross-layer co-activation transition counts for async PCIe prefetching.
#[derive(Clone, Debug)]
pub struct HybridMoeSlotTable {
    num_layers: usize,
    num_experts: usize,
    hot_slots: usize,
    evict: MoeEvictCache,
    /// `[layer * num_experts + expert_id] -> Option<vram_slot_idx>`.
    expert_to_slot: Vec<Option<usize>>,
    /// `[layer * hot_slots + slot_idx] -> expert_id`.
    slot_to_expert: Vec<usize>,
    /// Sparse cross-layer transition counts: `transitions[prev_layer]` maps `(prev_e, next_e) -> count`.
    transitions: Vec<std::collections::HashMap<(u16, u16), u32>>,
}

impl HybridMoeSlotTable {
    pub fn new(num_layers: usize, num_experts: usize, hot_slots: usize) -> Self {
        let cap = hot_slots.min(num_experts);
        let mut expert_to_slot = vec![None; num_layers * num_experts];
        let mut slot_to_expert = vec![0usize; num_layers * cap];
        for l in 0..num_layers {
            for s in 0..cap {
                expert_to_slot[l * num_experts + s] = Some(s);
                slot_to_expert[l * cap + s] = s;
            }
        }
        Self {
            num_layers,
            num_experts,
            hot_slots: cap,
            evict: MoeEvictCache::new(num_layers, num_experts, cap),
            expert_to_slot,
            slot_to_expert,
            transitions: (0..num_layers.saturating_sub(1))
                .map(|_| std::collections::HashMap::new())
                .collect(),
        }
    }

    pub fn location(&self, layer: usize, expert_id: usize) -> ExpertLocation {
        if layer >= self.num_layers || expert_id >= self.num_experts {
            return ExpertLocation::HostCold;
        }
        match self.expert_to_slot[layer * self.num_experts + expert_id] {
            Some(slot) => ExpertLocation::VramSlot(slot),
            None => ExpertLocation::HostCold,
        }
    }

    pub fn record_routing(&mut self, layer: usize, experts: &[u32]) {
        self.evict.record_routing(layer, experts);
    }

    /// Promotes a cold expert into the coldest resident VRAM slot for `layer` if `hot_slots > 0`.
    pub fn promote_cold(&mut self, layer: usize, expert_id: usize) -> Option<ExpertSwapPlan> {
        if layer >= self.num_layers || expert_id >= self.num_experts || self.hot_slots == 0 {
            return None;
        }
        if self.expert_to_slot[layer * self.num_experts + expert_id].is_some() {
            return None;
        }
        let victim = self.evict.admit(layer, expert_id)?;
        let base = layer * self.num_experts;
        let slot = self.expert_to_slot[base + victim].take()?;
        self.expert_to_slot[base + expert_id] = Some(slot);
        self.slot_to_expert[layer * self.hot_slots + slot] = expert_id;
        Some(ExpertSwapPlan {
            layer,
            vram_slot: slot,
            evict_expert: victim,
            admit_expert: expert_id,
        })
    }

    /// Records observed co-activations between `prev_layer` and `prev_layer + 1` for prefetching.
    pub fn record_transition(&mut self, prev_layer: usize, prev_experts: &[u32], next_experts: &[u32]) {
        let Some(map) = self.transitions.get_mut(prev_layer) else {
            return;
        };
        for &pe in prev_experts {
            for &ne in next_experts {
                let entry = map.entry((pe as u16, ne as u16)).or_insert(0);
                *entry = entry.saturating_add(1);
            }
        }
    }

    /// Predicts up to `k` cold experts in `cur_layer + 1` most likely to fire next, for async DMA prefetch.
    pub fn predict_next_layer_cold_prefetch(
        &self,
        cur_layer: usize,
        active_experts: &[u32],
        k: usize,
    ) -> Vec<usize> {
        let next_layer = cur_layer + 1;
        let Some(map) = self.transitions.get(cur_layer) else {
            return Vec::new();
        };
        if next_layer >= self.num_layers || k == 0 {
            return Vec::new();
        }
        let mut scores: std::collections::HashMap<usize, u64> = std::collections::HashMap::new();
        for &pe in active_experts {
            for (&(p, n), &cnt) in map {
                if p == pe as u16 {
                    let ne = n as usize;
                    if matches!(self.location(next_layer, ne), ExpertLocation::HostCold) {
                        *scores.entry(ne).or_insert(0) += cnt as u64;
                    }
                }
            }
        }
        let mut ranked: Vec<(usize, u64)> = scores.into_iter().collect();
        ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(k);
        ranked.into_iter().map(|(e, _)| e).collect()
    }

    pub fn hit_rate(&self) -> f64 {
        self.evict.hit_rate()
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

    #[test]
    fn hybrid_slot_table_promotes_cold_experts_and_predicts_prefetch() {
        let mut tbl = HybridMoeSlotTable::new(2, 8, 2);
        assert_eq!(tbl.location(0, 0), ExpertLocation::VramSlot(0));
        assert_eq!(tbl.location(0, 1), ExpertLocation::VramSlot(1));
        assert_eq!(tbl.location(0, 6), ExpertLocation::HostCold);

        for _ in 0..5 {
            tbl.record_routing(0, &[0, 6]);
            tbl.record_transition(0, &[0, 6], &[5, 7]);
        }
        let swap = tbl.promote_cold(0, 6).expect("cold expert 6 should promote");
        assert_eq!(swap.evict_expert, 1);
        assert_eq!(swap.vram_slot, 1);
        assert_eq!(tbl.location(0, 6), ExpertLocation::VramSlot(1));
        assert_eq!(tbl.location(0, 1), ExpertLocation::HostCold);

        let prefetch = tbl.predict_next_layer_cold_prefetch(0, &[0, 6], 2);
        assert_eq!(prefetch, vec![5, 7]);
    }
}

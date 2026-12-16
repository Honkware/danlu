//! Query-aware page-sparse KV cache indexing (`Quest`) for 64-token paged KV caches.
//! Maintains per-page elementwise `[k_min, k_max]` bounding vectors (`1/32` of page memory)
//! and selects top-K critical pages using the exact upper-bound dot product
//! `u(q, p) = sum_d max(q[d] * k_min[p, d], q[d] * k_max[p, d])`.

use std::cmp::Ordering;

#[derive(Clone, Debug)]
pub struct QuestPageIndex {
    num_pages: usize,
    num_kv_heads: usize,
    head_dim: usize,
    k_min: Vec<f32>,
    k_max: Vec<f32>,
    initialized: Vec<bool>,
}

impl QuestPageIndex {
    pub fn new(num_pages: usize, num_kv_heads: usize, head_dim: usize) -> Self {
        let total = num_pages * num_kv_heads * head_dim;
        Self {
            num_pages,
            num_kv_heads,
            head_dim,
            k_min: vec![f32::INFINITY; total],
            k_max: vec![f32::NEG_INFINITY; total],
            initialized: vec![false; num_pages],
        }
    }

    pub fn reset_page(&mut self, page_id: u32) {
        let p = page_id as usize;
        if p >= self.num_pages {
            return;
        }
        let stride = self.num_kv_heads * self.head_dim;
        let off = p * stride;
        self.k_min[off..off + stride].fill(f32::INFINITY);
        self.k_max[off..off + stride].fill(f32::NEG_INFINITY);
        self.initialized[p] = false;
    }

    /// Updates page `page_id` bounding centroids with one key vector `k_head[head_dim]` for `kv_head`.
    pub fn observe_key(&mut self, page_id: u32, kv_head: usize, k_head: &[f32]) {
        let p = page_id as usize;
        if p >= self.num_pages || kv_head >= self.num_kv_heads || k_head.len() < self.head_dim {
            return;
        }
        let off = (p * self.num_kv_heads + kv_head) * self.head_dim;
        for (d, &v) in k_head.iter().enumerate().take(self.head_dim) {
            if v < self.k_min[off + d] {
                self.k_min[off + d] = v;
            }
            if v > self.k_max[off + d] {
                self.k_max[off + d] = v;
            }
        }
        self.initialized[p] = true;
    }

    /// Computes exact Quest upper bound `u(q, p) >= max_{t in p} dot(q, k_t)` for `kv_head`.
    pub fn upper_bound_score(&self, page_id: u32, kv_head: usize, q_head: &[f32]) -> f32 {
        let p = page_id as usize;
        if p >= self.num_pages
            || !self.initialized[p]
            || kv_head >= self.num_kv_heads
            || q_head.len() < self.head_dim
        {
            return f32::NEG_INFINITY;
        }
        let off = (p * self.num_kv_heads + kv_head) * self.head_dim;
        let mut acc = 0.0f32;
        for (d, &q) in q_head.iter().enumerate().take(self.head_dim) {
            let lo = q * self.k_min[off + d];
            let hi = q * self.k_max[off + d];
            acc += lo.max(hi);
        }
        acc
    }

    /// Selects up to `page_budget` critical physical pages from `slot_pages` in chronological order,
    /// always pinning `sink_pages` leading pages (attention sinks) and `local_pages` trailing pages.
    pub fn select_critical_pages(
        &self,
        slot_pages: &[u32],
        kv_head: usize,
        q_head: &[f32],
        page_budget: usize,
        sink_pages: usize,
        local_pages: usize,
    ) -> Vec<u32> {
        let n = slot_pages.len();
        if n <= page_budget || page_budget == 0 {
            return slot_pages.to_vec();
        }
        let pin_front = sink_pages.min(n).min(page_budget);
        let pin_back = local_pages.min(n.saturating_sub(pin_front)).min(page_budget - pin_front);
        let mid_budget = page_budget.saturating_sub(pin_front + pin_back);

        let mut selected_indices = Vec::with_capacity(page_budget);
        for i in 0..pin_front {
            selected_indices.push(i);
        }
        let mid_start = pin_front;
        let mid_end = n - pin_back;
        if mid_budget > 0 && mid_start < mid_end {
            let mut scored: Vec<(usize, f32)> = (mid_start..mid_end)
                .map(|idx| (idx, self.upper_bound_score(slot_pages[idx], kv_head, q_head)))
                .collect();
            scored.sort_unstable_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            for &(idx, _) in scored.iter().take(mid_budget) {
                selected_indices.push(idx);
            }
        }
        for i in mid_end..n {
            selected_indices.push(i);
        }
        selected_indices.sort_unstable();
        selected_indices.into_iter().map(|i| slot_pages[i]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quest_upper_bound_strictly_dominates_every_token_and_recalls_needle_page() {
        let mut idx = QuestPageIndex::new(16, 1, 8);
        let q = [1.0f32, -0.5, 0.75, 0.25, -1.0, 0.5, 0.5, -0.25];
        for p in 0..16u32 {
            for t in 0..64 {
                let mut k = [0.0f32; 8];
                for d in 0..8 {
                    k[d] = if p == 9 && t == 37 {
                        q[d] * 3.0 // needle token inside page 9
                    } else {
                        (((p as usize * 31 + t * 7 + d * 13) % 11) as f32 - 5.0) * 0.05
                    };
                }
                idx.observe_key(p, 0, &k);
                let exact_dot: f32 = q.iter().zip(k.iter()).map(|(a, b)| a * b).sum();
                let ub = idx.upper_bound_score(p, 0, &q);
                assert!(ub + 1e-5 >= exact_dot, "upper bound violated: {ub} < {exact_dot}");
            }
        }
        let slot_pages: Vec<u32> = (0..16).collect();
        let chosen = idx.select_critical_pages(&slot_pages, 0, &q, 6, 1, 2);
        assert_eq!(chosen.len(), 6);
        assert_eq!(chosen[0], 0); // sink pinned
        assert_eq!(chosen[4], 14); // local pinned
        assert_eq!(chosen[5], 15); // local pinned
        assert!(chosen.contains(&9), "needle page 9 must be recalled: {chosen:?}");
    }
}

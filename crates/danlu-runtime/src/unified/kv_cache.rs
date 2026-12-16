use crate::engine::RuntimeError;
use crate::unified::UnifiedKvCacheMode;
use danlu_ir::model::{LayerKind, ModelConfig};
use danlu_quant::{
    CudaBuffer, CudaDriverContext, CudaStream, QuantError, TQ_SINK_TOKENS, TQ_WINDOW_TOKENS,
    tq_tables_u32_words,
};
pub use danlu_sched::kv_policy::{
    DuoAttentionMask, DuoHeadClass, KvCacheSalt, StreamingKvSlot, SwaRingIndex,
    next_salted_page_key, salted_prefix_page_keys, xxhash64,
};
pub use danlu_sched::radix::{
    CacheDiffDiag, CacheMissReason, CachePriority, KV_PAGE_TOKENS, NodeId, PageState,
    PhysicalPagePool, PrefixToken, RadixState, RetainedPayload,
};
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub const UNIFIED_KV_PAGE_TOKENS: usize = KV_PAGE_TOKENS as usize;
const NVME_PAGE_MAGIC: [u8; 8] = *b"AKVP0001";
const NVME_HEADER_BYTES: usize = 48;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CowCopyOp {
    pub src_page: u32,
    pub dst_page: u32,
    pub valid_tokens: usize,
}

#[derive(Clone, Debug, Default)]
struct SlotPageState {
    pinned_node: Option<NodeId>,
    radix_pages: Vec<u32>,
    private_pages: Vec<u32>,
    all_pages: Vec<u32>,
    seq_len: usize,
    pre_matched_tokens: usize,
}

/// Manages multi-slot physical KV page tables with 64-token radix prefix sharing,
/// zero-copy CoW forks, per-layer SWA ring indexing, and DuoAttention head masks.
pub struct SlotPageTable {
    pool: PhysicalPagePool,
    radix: RadixState,
    max_slots: usize,
    max_pages_per_slot: usize,
    slots: Vec<SlotPageState>,
    swa_layers: HashMap<usize, SwaRingIndex>,
    duo_mask: Option<DuoAttentionMask>,
}

impl SlotPageTable {
    pub fn new(
        max_slots: usize,
        total_pages: usize,
        max_pages_per_slot: usize,
    ) -> Result<Self, RuntimeError> {
        if max_slots == 0 || max_pages_per_slot == 0 || total_pages < max_pages_per_slot {
            return Err(RuntimeError::InvalidPlan(format!(
                "invalid unified KV page pool geometry: slots={max_slots} pages={total_pages} per_slot={max_pages_per_slot}"
            )));
        }
        let max_nodes = (total_pages * 4).max(64);
        Ok(Self {
            pool: PhysicalPagePool::new(total_pages),
            radix: RadixState::new(max_nodes, false)?,
            max_slots,
            max_pages_per_slot,
            slots: vec![SlotPageState::default(); max_slots],
            swa_layers: HashMap::new(),
            duo_mask: None,
        })
    }

    pub fn configure_swa_layer(&mut self, layer: usize, window: usize) -> Result<(), RuntimeError> {
        let ring = SwaRingIndex::new(self.max_slots, window)?;
        self.swa_layers.insert(layer, ring);
        Ok(())
    }

    pub fn swa_ring_slot(
        &self,
        layer: usize,
        slot: usize,
        pos: usize,
    ) -> Result<Option<usize>, RuntimeError> {
        let Some(ring) = self.swa_layers.get(&layer) else {
            return Ok(None);
        };
        Ok(ring.logical_to_ring(slot, pos)?)
    }

    pub fn configure_duo_attention(&mut self, mask: DuoAttentionMask) {
        self.duo_mask = Some(mask);
    }

    pub fn duo_attention_mask(&self) -> Option<&DuoAttentionMask> {
        self.duo_mask.as_ref()
    }

    pub fn diagnose_prefill(&self, prompt: &[u32]) -> CacheDiffDiag {
        self.radix.diagnose_text_prefix(prompt)
    }

    pub fn radix_evictable_order(&self) -> Vec<NodeId> {
        self.radix.lru_evictable_order()
    }

    pub fn page_state(&self, page: u32) -> Result<PageState, RuntimeError> {
        Ok(self.pool.state(page)?)
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn max_pages_per_slot(&self) -> usize {
        self.max_pages_per_slot
    }

    pub fn total_pages(&self) -> usize {
        self.pool.counts().total
    }

    pub fn free_pages(&self) -> usize {
        self.pool.counts().free
    }

    pub fn slot_seq_len(&self, slot: usize) -> Result<usize, RuntimeError> {
        self.slots
            .get(slot)
            .map(|s| s.seq_len)
            .ok_or_else(|| RuntimeError::InvalidPlan(format!("slot {slot} >= {}", self.max_slots)))
    }

    pub fn slot_pages(&self, slot: usize) -> Result<&[u32], RuntimeError> {
        self.slots
            .get(slot)
            .map(|s| s.all_pages.as_slice())
            .ok_or_else(|| RuntimeError::InvalidPlan(format!("slot {slot} >= {}", self.max_slots)))
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<(), RuntimeError> {
        if slot >= self.max_slots {
            return Err(RuntimeError::InvalidPlan(format!(
                "slot {slot} >= {}",
                self.max_slots
            )));
        }
        let st = &mut self.slots[slot];
        if let Some(node) = st.pinned_node.take() {
            self.radix.unpin(&mut self.pool, node)?;
        }
        for pg in st.private_pages.drain(..) {
            self.pool.release_pages(&[pg])?;
            if self.pool.state(pg)? == PageState::WrittenNotInUse {
                self.pool.free_written_idle(pg)?;
            }
        }
        st.radix_pages.clear();
        st.all_pages.clear();
        st.seq_len = 0;
        for ring in self.swa_layers.values_mut() {
            ring.reset_seq(slot)?;
        }
        Ok(())
    }

    fn alloc_one_private_page(&mut self) -> Result<u32, RuntimeError> {
        if self.pool.counts().free == 0 {
            let evicted = self.radix.evict_pages(&mut self.pool, 1)?;
            if evicted == 0 {
                return Err(RuntimeError::InvalidPlan(
                    "out of physical KV cache pages across active slots".into(),
                ));
            }
        }
        let pg = self.pool.alloc_pending()?;
        if let Err(err) = self.pool.publish_written_in_use(pg) {
            let _ = self.pool.abort_pending(pg); // ignore: best-effort rollback on failed publish
            return Err(err.into());
        }
        Ok(pg)
    }

    /// Resets `slot`, pins any reusable 64-token full-page prefix in the radix tree (strictly
    /// `< prompt.len()` so at least the final token runs forward for next-token logits), and
    /// allocates private pages for all tail tokens. Returns the matched cached token count.
    pub fn prepare_prefill(
        &mut self,
        slot: usize,
        prompt: &[u32],
    ) -> Result<usize, RuntimeError> {
        self.prepare_prefill_with_policy(slot, prompt, CachePriority::Normal, None)
    }

    pub fn prepare_prefill_with_policy(
        &mut self,
        slot: usize,
        prompt: &[u32],
        priority: CachePriority,
        session_id: Option<&str>,
    ) -> Result<usize, RuntimeError> {
        if prompt.is_empty() {
            return Err(RuntimeError::InvalidArgument(
                "prepare_prefill requires non-empty prompt".into(),
            ));
        }
        self.reset_slot(slot)?;

        let need_total = prompt.len().div_ceil(UNIFIED_KV_PAGE_TOKENS);
        if need_total > self.max_pages_per_slot {
            return Err(RuntimeError::InvalidPlan(format!(
                "prompt length {} needs {need_total} KV pages > max_pages_per_slot {}",
                prompt.len(),
                self.max_pages_per_slot
            )));
        }

        // Only full 64-token pages strictly preceding the last token enter the shared radix tree.
        let share_end = ((prompt.len() - 1) / UNIFIED_KV_PAGE_TOKENS) * UNIFIED_KV_PAGE_TOKENS;
        let mut matched_tokens = 0usize;
        let mut pinned_node = None;
        let mut radix_pages = Vec::new();

        if share_end > 0 {
            let share_slice = &prompt[..share_end];
            let wrapped: Vec<PrefixToken> = share_slice
                .iter()
                .enumerate()
                .map(|(i, &id)| PrefixToken::text(id, i as u32))
                .collect();

            if priority == CachePriority::Ephemeral {
                let pre_match = self.radix.peek_prefix(&wrapped);
                let mut pre_matched_pages = pre_match.matched_tokens / UNIFIED_KV_PAGE_TOKENS;
                let mut temp_pin = if pre_match.matched_node != self.radix.root_id()
                    && let Ok(node_pages) = self.radix.node_pages(pre_match.matched_node)
                {
                    if node_pages.len() <= pre_matched_pages {
                        self.radix.pin(&mut self.pool, pre_match.matched_node)?;
                        radix_pages = node_pages;
                        pre_matched_pages = radix_pages.len();
                        matched_tokens = pre_matched_pages * UNIFIED_KV_PAGE_TOKENS;
                        Some(pre_match.matched_node)
                    } else {
                        pre_matched_pages = 0;
                        None
                    }
                } else {
                    pre_matched_pages = 0;
                    None
                };

                let needed_new = need_total.saturating_sub(pre_matched_pages);
                let free_now = self.pool.counts().free;
                if free_now < needed_new {
                    let deficit = needed_new - free_now;
                    let mut evicted = self.radix.evict_pages_up_to_priority(
                        &mut self.pool,
                        deficit,
                        CachePriority::Ephemeral,
                    )?;
                    if free_now + evicted < needed_new {
                        evicted += self
                            .radix
                            .evict_pages(&mut self.pool, deficit - evicted)?;
                    }
                    if free_now + evicted < needed_new {
                        if let Some(nid) = temp_pin.take() {
                            let _ = self.radix.unpin(&mut self.pool, nid); // ignore: restoring before error return
                        }
                        return Err(RuntimeError::InvalidPlan(
                            "insufficient free KV pages after radix eviction".into(),
                        ));
                    }
                }
                pinned_node = temp_pin;
            } else {
                // Temporarily pin any existing match so LRU eviction only reclaims unrelated pages.
                let pre_match = self.radix.peek_prefix(&wrapped);
                let pre_matched_pages = pre_match.matched_tokens / UNIFIED_KV_PAGE_TOKENS;
                let temp_pin = if pre_match.matched_node != self.radix.root_id() {
                    self.radix.pin(&mut self.pool, pre_match.matched_node)?;
                    Some(pre_match.matched_node)
                } else {
                    None
                };

                let needed_new = need_total.saturating_sub(pre_matched_pages);
                let free_now = self.pool.counts().free;
                if free_now < needed_new {
                    let deficit = needed_new - free_now;
                    let evicted = self.radix.evict_pages(&mut self.pool, deficit)?;
                    if free_now + evicted < needed_new {
                        if let Some(nid) = temp_pin {
                            let _ = self.radix.unpin(&mut self.pool, nid); // ignore: restoring before error return
                        }
                        return Err(RuntimeError::InvalidPlan(
                            "insufficient free KV pages after radix eviction".into(),
                        ));
                    }
                }

                if let Some(nid) = temp_pin {
                    self.radix.unpin(&mut self.pool, nid)?;
                }

                let ins = self.radix.insert_text_with_priority(
                    &mut self.pool,
                    share_slice,
                    RetainedPayload::KvPagesOnly,
                    true,
                    priority,
                    session_id,
                )?;
                matched_tokens = ins.matched_tokens;
                pinned_node = Some(ins.node);
                radix_pages = self.radix.peek_prefix(&wrapped).pages;
            }
        } else {
            let free_now = self.pool.counts().free;
            if free_now < need_total {
                if priority == CachePriority::Ephemeral {
                    let deficit = need_total - free_now;
                    let evicted = self.radix.evict_pages_up_to_priority(
                        &mut self.pool,
                        deficit,
                        CachePriority::Ephemeral,
                    )?;
                    if evicted < deficit {
                        self.radix.evict_pages(&mut self.pool, deficit - evicted)?;
                    }
                } else {
                    self.radix
                        .evict_pages(&mut self.pool, need_total - free_now)?;
                }
            }
        }

        let private_needed = need_total.saturating_sub(radix_pages.len());
        let mut private_pages = Vec::with_capacity(private_needed);
        for _ in 0..private_needed {
            match self.alloc_one_private_page() {
                Ok(pg) => private_pages.push(pg),
                Err(err) => {
                    for p in private_pages {
                        let _ = self.pool.release_pages(&[p]); // ignore: rollback best-effort
                        if matches!(self.pool.state(p), Ok(PageState::WrittenNotInUse)) {
                            let _ = self.pool.free_written_idle(p); // ignore: rollback best-effort
                        }
                    }
                    if let Some(nid) = pinned_node {
                        let _ = self.radix.unpin(&mut self.pool, nid); // ignore: rollback best-effort
                    }
                    return Err(err);
                }
            }
        }

        let mut all_pages = Vec::with_capacity(radix_pages.len() + private_pages.len());
        all_pages.extend_from_slice(&radix_pages);
        all_pages.extend_from_slice(&private_pages);

        self.slots[slot] = SlotPageState {
            pinned_node,
            radix_pages,
            private_pages,
            all_pages,
            seq_len: matched_tokens,
            pre_matched_tokens: matched_tokens,
        };
        for ring in self.swa_layers.values_mut() {
            ring.set_seq_len(slot, matched_tokens)?;
        }
        Ok(matched_tokens)
    }

    /// Commits any computed page-aligned prefix (`tokens.len() / 64 * 64`) on mid-prefill abort,
    /// discarding uncomputed trailing radix pages while keeping computed prefix pages reusable.
    pub fn commit_partial_prefix(
        &mut self,
        slot: usize,
        computed_tokens: &[u32],
        priority: CachePriority,
    ) -> Result<usize, RuntimeError> {
        if slot >= self.max_slots {
            return Err(RuntimeError::InvalidPlan(format!(
                "slot {slot} >= {}",
                self.max_slots
            )));
        }
        if priority == CachePriority::Ephemeral {
            return Ok(0);
        }
        let aligned = (computed_tokens.len() / UNIFIED_KV_PAGE_TOKENS) * UNIFIED_KV_PAGE_TOKENS;
        let keep_tokens = aligned.max(self.slots[slot].pre_matched_tokens);
        if let Some(pinned) = self.slots[slot].pinned_node.take() {
            let radix_len = self.slots[slot].radix_pages.len() * UNIFIED_KV_PAGE_TOKENS;
            if keep_tokens < radix_len {
                self.radix.unpin(&mut self.pool, pinned)?;
                let retained = self
                    .radix
                    .truncate_leaf_to_tokens(&mut self.pool, pinned, keep_tokens)?;
                let keep_pages = retained / UNIFIED_KV_PAGE_TOKENS;
                self.slots[slot].radix_pages.truncate(keep_pages);
                self.slots[slot].seq_len = retained;
                self.slots[slot].pinned_node = None;
                return Ok(retained);
            }
            self.slots[slot].pinned_node = Some(pinned);
            return Ok(radix_len);
        }
        Ok(0)
    }

    /// Zero-copy CoW radix fork from `src_slot` into `dst_slot` for best-of-N branching.
    /// Increments refcounts on both shared radix pages and any committed private pages with
    /// zero physical page allocation at fork time.
    pub fn fork_slot(&mut self, src_slot: usize, dst_slot: usize) -> Result<usize, RuntimeError> {
        if src_slot >= self.max_slots || dst_slot >= self.max_slots {
            return Err(RuntimeError::InvalidPlan(format!(
                "fork_slot out of range: src={src_slot}, dst={dst_slot}, max={}",
                self.max_slots
            )));
        }
        if src_slot == dst_slot {
            return Err(RuntimeError::InvalidArgument(
                "fork_slot requires distinct src_slot and dst_slot".into(),
            ));
        }

        self.reset_slot(dst_slot)?;
        let src = self.slots[src_slot].clone();
        if let Some(nid) = src.pinned_node {
            self.radix.pin(&mut self.pool, nid)?;
        }
        if !src.private_pages.is_empty()
            && let Err(err) = self.pool.retain_pages_or_rollback(&src.private_pages)
        {
            if let Some(nid) = src.pinned_node {
                let _ = self.radix.unpin(&mut self.pool, nid); // ignore: rollback best-effort
            }
            return Err(err.into());
        }

        for ring in self.swa_layers.values_mut() {
            ring.set_seq_len(dst_slot, src.seq_len)?;
        }
        let shared_len = src.seq_len;
        self.slots[dst_slot] = src;
        Ok(shared_len)
    }

    /// Zero-copy forks `src_slot` across all `dst_slots` for best-of-N generation.
    pub fn fork_best_of_n(
        &mut self,
        src_slot: usize,
        dst_slots: &[usize],
    ) -> Result<Vec<usize>, RuntimeError> {
        let mut out = Vec::with_capacity(dst_slots.len());
        for &dst in dst_slots {
            out.push(self.fork_slot(src_slot, dst)?);
        }
        Ok(out)
    }

    /// Detaches a shared CoW partial tail page before appending new tokens to `slot`.
    pub fn ensure_tail_writable(&mut self, slot: usize) -> Result<Option<CowCopyOp>, RuntimeError> {
        if slot >= self.max_slots {
            return Err(RuntimeError::InvalidPlan(format!(
                "slot {slot} >= {}",
                self.max_slots
            )));
        }
        let seq_len = self.slots[slot].seq_len;
        let valid_tokens = seq_len % UNIFIED_KV_PAGE_TOKENS;
        if valid_tokens == 0 {
            return Ok(None);
        }
        let Some(&tail_pg) = self.slots[slot].private_pages.last() else {
            return Ok(None);
        };
        match self.pool.state(tail_pg)? {
            PageState::WrittenInUse { reader_count } if reader_count > 1 => {
                let new_pg = self.alloc_one_private_page()?;
                self.pool.release_pages(&[tail_pg])?;
                if let Some(last) = self.slots[slot].private_pages.last_mut() {
                    *last = new_pg;
                }
                if let Some(last) = self.slots[slot].all_pages.last_mut() {
                    *last = new_pg;
                }
                Ok(Some(CowCopyOp {
                    src_page: tail_pg,
                    dst_page: new_pg,
                    valid_tokens,
                }))
            }
            _ => Ok(None),
        }
    }

    /// Ensures physical pages exist up to `new_len` tokens and updates `seq_len`.
    /// Returns `true` when at least one new physical page was added to the slot page table.
    pub fn advance_seq_len(&mut self, slot: usize, new_len: usize) -> Result<bool, RuntimeError> {
        Ok(self.advance_seq_len_cow(slot, new_len)?.0)
    }

    pub fn advance_seq_len_cow(
        &mut self,
        slot: usize,
        new_len: usize,
    ) -> Result<(bool, Option<CowCopyOp>), RuntimeError> {
        if slot >= self.max_slots {
            return Err(RuntimeError::InvalidPlan(format!(
                "slot {slot} >= {}",
                self.max_slots
            )));
        }
        let need_pages = new_len.div_ceil(UNIFIED_KV_PAGE_TOKENS);
        if need_pages > self.max_pages_per_slot {
            return Err(RuntimeError::InvalidPlan(format!(
                "sequence length {new_len} exceeds max_pages_per_slot {}",
                self.max_pages_per_slot
            )));
        }

        let cow_op = if new_len > self.slots[slot].seq_len {
            self.ensure_tail_writable(slot)?
        } else {
            None
        };

        let mut grew = false;
        while self.slots[slot].all_pages.len() < need_pages {
            let pg = self.alloc_one_private_page()?;
            let st = &mut self.slots[slot];
            st.private_pages.push(pg);
            st.all_pages.push(pg);
            grew = true;
        }
        self.slots[slot].seq_len = new_len;
        for ring in self.swa_layers.values_mut() {
            ring.set_seq_len(slot, new_len)?;
        }
        Ok((grew, cow_op))
    }

    /// Rewinds `slot` back to `new_len` tokens, freeing trailing private pages while rejecting
    /// rewinding into pinned shared radix prefix pages.
    pub fn rewind_slot(&mut self, slot: usize, new_len: usize) -> Result<(), RuntimeError> {
        if slot >= self.max_slots {
            return Err(RuntimeError::InvalidPlan(format!(
                "slot {slot} >= {}",
                self.max_slots
            )));
        }
        let cur_len = self.slots[slot].seq_len;
        if new_len > cur_len {
            return Err(RuntimeError::StateError(format!(
                "cannot rewind slot {slot} forward from {cur_len} to {new_len}"
            )));
        }
        let radix_len = self.slots[slot].radix_pages.len();
        let pinned_tokens = radix_len * UNIFIED_KV_PAGE_TOKENS;
        if new_len < pinned_tokens {
            return Err(RuntimeError::StateError(format!(
                "cannot rewind slot {slot} to {new_len} below pinned radix prefix {pinned_tokens}"
            )));
        }

        let need_total_pages = new_len.div_ceil(UNIFIED_KV_PAGE_TOKENS);
        let keep_private = need_total_pages.saturating_sub(radix_len);
        while self.slots[slot].private_pages.len() > keep_private {
            if let Some(pg) = self.slots[slot].private_pages.pop() {
                self.pool.release_pages(&[pg])?;
                if self.pool.state(pg)? == PageState::WrittenNotInUse {
                    self.pool.free_written_idle(pg)?;
                }
            }
        }
        let total_keep = radix_len + self.slots[slot].private_pages.len();
        self.slots[slot].all_pages.truncate(total_keep);
        self.slots[slot].seq_len = new_len;
        for ring in self.swa_layers.values_mut() {
            ring.set_seq_len(slot, new_len)?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostKvPage {
    pub tokens: Vec<u32>,
    pub k_layers: Vec<Vec<u8>>,
    pub v_layers: Vec<Vec<u8>>,
    pub k_scale_layers: Vec<Vec<u8>>,
    pub v_scale_layers: Vec<Vec<u8>>,
    pub total_bytes: usize,
}

impl HostKvPage {
    pub fn encode_binary(&self, page_key: u64, salt_hash: u64) -> Result<Vec<u8>, RuntimeError> {
        let n_layers = self.k_layers.len();
        if self.v_layers.len() != n_layers {
            return Err(RuntimeError::InvalidArgument(
                "HostKvPage k_layers and v_layers length mismatch".into(),
            ));
        }
        let mut payload = Vec::with_capacity(self.total_bytes + 64);
        for &tok in &self.tokens {
            payload.extend_from_slice(&tok.to_le_bytes());
        }
        for l in 0..n_layers {
            write_len_prefixed(&mut payload, &self.k_layers[l]);
            write_len_prefixed(&mut payload, &self.v_layers[l]);
            let ks = self.k_scale_layers.get(l).map_or(&[][..], Vec::as_slice);
            let vs = self.v_scale_layers.get(l).map_or(&[][..], Vec::as_slice);
            write_len_prefixed(&mut payload, ks);
            write_len_prefixed(&mut payload, vs);
        }

        let checksum = xxhash64(&payload, page_key ^ salt_hash);
        let mut out = Vec::with_capacity(NVME_HEADER_BYTES + payload.len());
        out.extend_from_slice(&NVME_PAGE_MAGIC);
        out.extend_from_slice(&page_key.to_le_bytes());
        out.extend_from_slice(&salt_hash.to_le_bytes());
        out.extend_from_slice(&(self.tokens.len() as u32).to_le_bytes());
        out.extend_from_slice(&(n_layers as u32).to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    pub fn decode_binary(
        bytes: &[u8],
        expected_key: u64,
        expected_salt: u64,
    ) -> Result<Self, RuntimeError> {
        if bytes.len() < NVME_HEADER_BYTES {
            return Err(RuntimeError::StateError("truncated NVMe KV page header".into()));
        }
        if bytes[..8] != NVME_PAGE_MAGIC {
            return Err(RuntimeError::StateError("invalid NVMe KV page magic".into()));
        }
        let page_key = read_u64_le(&bytes[8..16]);
        let salt_hash = read_u64_le(&bytes[16..24]);
        let num_tokens = read_u32_le(&bytes[24..28]) as usize;
        let num_layers = read_u32_le(&bytes[28..32]) as usize;
        let checksum = read_u64_le(&bytes[32..40]);
        let payload_len = read_u64_le(&bytes[40..48]) as usize;

        if page_key != expected_key || salt_hash != expected_salt {
            return Err(RuntimeError::StateError(
                "NVMe KV page salt/key mismatch".into(),
            ));
        }
        let end = NVME_HEADER_BYTES
            .checked_add(payload_len)
            .ok_or_else(|| RuntimeError::StateError("NVMe KV payload size overflow".into()))?;
        if bytes.len() < end {
            return Err(RuntimeError::StateError("truncated NVMe KV payload".into()));
        }
        let payload = &bytes[NVME_HEADER_BYTES..end];
        if xxhash64(payload, page_key ^ salt_hash) != checksum {
            return Err(RuntimeError::StateError("NVMe KV page checksum mismatch".into()));
        }

        let mut cursor = 0usize;
        let tok_bytes = num_tokens * 4;
        if cursor + tok_bytes > payload.len() {
            return Err(RuntimeError::StateError("truncated NVMe KV tokens".into()));
        }
        let mut tokens = Vec::with_capacity(num_tokens);
        for _ in 0..num_tokens {
            tokens.push(read_u32_le(&payload[cursor..cursor + 4]));
            cursor += 4;
        }
        let mut total_bytes = tok_bytes;
        let mut k_layers = Vec::with_capacity(num_layers);
        let mut v_layers = Vec::with_capacity(num_layers);
        let mut k_scale_layers = Vec::new();
        let mut v_scale_layers = Vec::new();
        for _ in 0..num_layers {
            let k = read_len_prefixed(payload, &mut cursor)?;
            let v = read_len_prefixed(payload, &mut cursor)?;
            let ks = read_len_prefixed(payload, &mut cursor)?;
            let vs = read_len_prefixed(payload, &mut cursor)?;
            total_bytes += k.len() + v.len() + ks.len() + vs.len();
            k_layers.push(k);
            v_layers.push(v);
            if !ks.is_empty() || !vs.is_empty() {
                k_scale_layers.push(ks);
                v_scale_layers.push(vs);
            }
        }
        Ok(Self {
            tokens,
            k_layers,
            v_layers,
            k_scale_layers,
            v_scale_layers,
            total_bytes,
        })
    }
}

#[inline]
fn write_len_prefixed(out: &mut Vec<u8>, data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
}

fn read_len_prefixed(buf: &[u8], cursor: &mut usize) -> Result<Vec<u8>, RuntimeError> {
    if *cursor + 4 > buf.len() {
        return Err(RuntimeError::StateError("truncated NVMe KV slice len".into()));
    }
    let len = read_u32_le(&buf[*cursor..*cursor + 4]) as usize;
    *cursor += 4;
    if *cursor + len > buf.len() {
        return Err(RuntimeError::StateError("truncated NVMe KV slice data".into()));
    }
    let slice = buf[*cursor..*cursor + len].to_vec();
    *cursor += len;
    Ok(slice)
}

#[inline]
fn read_u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn read_u64_le(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// LRU-bounded Host RAM tier for 64-token radix KV pages evicted from or published out of VRAM.
/// Keyed by 64-bit FNV-1a hash of the exact prefix tokens with full token-slice verification.
pub struct HostKvPageTier {
    entries: HashMap<u64, HostKvPage>,
    order: VecDeque<u64>,
    bytes_used: usize,
    max_bytes: usize,
}

fn hash_prefix_tokens(tokens: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^ ((tokens.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

impl HostKvPageTier {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            bytes_used: 0,
            max_bytes,
        }
    }

    pub fn bytes_used(&self) -> usize {
        self.bytes_used
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains_prefix(&self, prefix_tokens: &[u32]) -> bool {
        let key = hash_prefix_tokens(prefix_tokens);
        self.entries
            .get(&key)
            .is_some_and(|e| e.tokens.as_slice() == prefix_tokens)
    }

    pub fn get(&self, prefix_tokens: &[u32]) -> Option<&HostKvPage> {
        let key = hash_prefix_tokens(prefix_tokens);
        self.entries
            .get(&key)
            .filter(|e| e.tokens.as_slice() == prefix_tokens)
    }

    pub fn insert(&mut self, page: HostKvPage) {
        if self.max_bytes == 0 || page.total_bytes > self.max_bytes {
            return;
        }
        let key = hash_prefix_tokens(&page.tokens);
        if let Some(old) = self.entries.remove(&key) {
            self.bytes_used = self.bytes_used.saturating_sub(old.total_bytes);
        }
        while self.bytes_used.saturating_add(page.total_bytes) > self.max_bytes {
            let Some(evict_key) = self.order.pop_front() else {
                break;
            };
            if let Some(ev) = self.entries.remove(&evict_key) {
                self.bytes_used = self.bytes_used.saturating_sub(ev.total_bytes);
            }
        }
        self.bytes_used = self.bytes_used.saturating_add(page.total_bytes);
        self.entries.insert(key, page);
        self.order.push_back(key);
    }
}

#[derive(Clone, Debug)]
pub struct NvmeKvConfig {
    pub root_dir: PathBuf,
    pub max_bytes: usize,
    pub write_through_min_hits: u32,
    pub use_direct_io: bool,
}

impl NvmeKvConfig {
    pub fn new(root_dir: impl Into<PathBuf>, max_bytes: usize) -> Self {
        Self {
            root_dir: root_dir.into(),
            max_bytes,
            write_through_min_hits: 2,
            use_direct_io: true,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NvmeKvStats {
    pub writes: u64,
    pub write_skips_below_threshold: u64,
    pub demand_reads: u64,
    pub prefetch_issued: u64,
    pub checksum_failures: u64,
    pub evictions: u64,
}

/// Page-first Tier-3 NVMe persistent KV store:
/// - `write_through_selective` persists only after `write_through_min_hits` (default 2) hits
/// - Keys use salted prefix-chained xxHash64 (`model_id + quant_id + session`)
/// - Strictly demand-driven single-page restore with zero speculative prefetch (`arXiv:2609.16215`).
pub struct NvmeKvStore {
    config: NvmeKvConfig,
    salt: KvCacheSalt,
    salt_hash: u64,
    entries: HashMap<u64, usize>,
    order: VecDeque<u64>,
    hit_counts: HashMap<u64, u32>,
    bytes_used: usize,
    stats: NvmeKvStats,
}

impl NvmeKvStore {
    pub fn open(config: NvmeKvConfig, salt: KvCacheSalt) -> Result<Self, RuntimeError> {
        fs::create_dir_all(&config.root_dir)?;
        let salt_hash = salt.salt_hash();
        Ok(Self {
            config,
            salt,
            salt_hash,
            entries: HashMap::new(),
            order: VecDeque::new(),
            hit_counts: HashMap::new(),
            bytes_used: 0,
            stats: NvmeKvStats::default(),
        })
    }

    pub fn salt(&self) -> &KvCacheSalt {
        &self.salt
    }

    pub fn salt_hash(&self) -> u64 {
        self.salt_hash
    }

    pub fn stats(&self) -> NvmeKvStats {
        self.stats
    }

    pub fn bytes_used(&self) -> usize {
        self.bytes_used
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn hit_count(&self, page_key: u64) -> u32 {
        self.hit_counts.get(&page_key).copied().unwrap_or(0)
    }

    pub fn contains_on_disk(&self, page_key: u64) -> bool {
        self.entries.contains_key(&page_key)
    }

    pub fn page_path(&self, page_key: u64) -> PathBuf {
        self.config.root_dir.join(format!("{page_key:016x}.akvp"))
    }

    fn touch_lru(&mut self, page_key: u64) {
        self.order.retain(|&k| k != page_key);
        self.order.push_back(page_key);
    }

    fn evict_lru_one(&mut self) -> Result<bool, RuntimeError> {
        let Some(victim) = self.order.pop_front() else {
            return Ok(false);
        };
        if let Some(bytes) = self.entries.remove(&victim) {
            self.bytes_used = self.bytes_used.saturating_sub(bytes);
            let path = self.page_path(victim);
            if let Err(err) = fs::remove_file(&path)
                && err.kind() != std::io::ErrorKind::NotFound
            {
                return Err(err.into());
            }
            self.stats.evictions += 1;
        }
        Ok(true)
    }

    /// Selectively writes `page` through to NVMe only once it reaches `write_through_min_hits`
    /// (default 2 hits), preventing one-shot scan pollution.
    pub fn write_through_selective(
        &mut self,
        page_key: u64,
        page: &HostKvPage,
    ) -> Result<bool, RuntimeError> {
        let count = self.hit_counts.entry(page_key).or_insert(0);
        *count = count.saturating_add(1);
        if *count < self.config.write_through_min_hits {
            self.stats.write_skips_below_threshold += 1;
            return Ok(false);
        }
        if self.entries.contains_key(&page_key) {
            self.touch_lru(page_key);
            return Ok(false);
        }

        let encoded = page.encode_binary(page_key, self.salt_hash)?;
        if self.config.max_bytes == 0 || encoded.len() > self.config.max_bytes {
            return Ok(false);
        }
        while self.bytes_used.saturating_add(encoded.len()) > self.config.max_bytes {
            if !self.evict_lru_one()? {
                break;
            }
        }

        let target = self.page_path(page_key);
        let tmp = self.config.root_dir.join(format!("{page_key:016x}.tmp"));
        write_page_file(&tmp, &encoded, self.config.use_direct_io)?;
        fs::rename(&tmp, &target)?;

        self.bytes_used = self.bytes_used.saturating_add(encoded.len());
        self.entries.insert(page_key, encoded.len());
        self.order.push_back(page_key);
        self.stats.writes += 1;
        Ok(true)
    }

    /// Demand-driven restore of a single NVMe KV page; never issues speculative prefetch.
    pub fn restore_page_demand(
        &mut self,
        page_key: u64,
        expected_tokens: &[u32],
    ) -> Result<Option<HostKvPage>, RuntimeError> {
        if !self.entries.contains_key(&page_key) {
            return Ok(None);
        }
        let path = self.page_path(page_key);
        let raw = match read_page_file(&path, self.config.use_direct_io) {
            Ok(data) => data,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                if let Some(b) = self.entries.remove(&page_key) {
                    self.bytes_used = self.bytes_used.saturating_sub(b);
                }
                self.order.retain(|&k| k != page_key);
                return Ok(None);
            }
            Err(err) => return Err(err.into()),
        };

        let page = match HostKvPage::decode_binary(&raw, page_key, self.salt_hash) {
            Ok(p) if p.tokens.as_slice() == expected_tokens => p,
            Ok(_) | Err(_) => {
                self.stats.checksum_failures += 1;
                if let Some(b) = self.entries.remove(&page_key) {
                    self.bytes_used = self.bytes_used.saturating_sub(b);
                }
                self.order.retain(|&k| k != page_key);
                return Err(RuntimeError::StateError(
                    "NVMe KV page integrity check failed".into(),
                ));
            }
        };

        self.stats.demand_reads += 1;
        self.touch_lru(page_key);
        Ok(Some(page))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvTierHit {
    HostRam,
    NvmeDisk,
}

/// Unified Tier-2 (Host RAM) + Tier-3 (NVMe) persistent KV coordinator.
pub struct ThreeTierKvStore {
    pub host: HostKvPageTier,
    pub nvme: NvmeKvStore,
}

impl ThreeTierKvStore {
    pub fn open(
        host_max_bytes: usize,
        nvme_config: NvmeKvConfig,
        salt: KvCacheSalt,
    ) -> Result<Self, RuntimeError> {
        Ok(Self {
            host: HostKvPageTier::new(host_max_bytes),
            nvme: NvmeKvStore::open(nvme_config, salt)?,
        })
    }

    pub fn initial_salt_key(&self) -> u64 {
        self.nvme.salt_hash()
    }

    pub fn chain_page_key(&self, prev_key: u64, page_tokens: &[u32]) -> u64 {
        next_salted_page_key(prev_key, page_tokens)
    }

    /// Records `page` in Tier-2 Host RAM and selectively writes through to Tier-3 NVMe after 2 hits.
    pub fn record_page(&mut self, page_key: u64, page: HostKvPage) -> Result<bool, RuntimeError> {
        let persisted = self.nvme.write_through_selective(page_key, &page)?;
        self.host.insert(page);
        Ok(persisted)
    }

    /// Restores a missing page on demand from Tier-2 Host RAM or Tier-3 NVMe (zero prefetch).
    pub fn restore_page_on_demand(
        &mut self,
        page_key: u64,
        expected_tokens: &[u32],
    ) -> Result<Option<(KvTierHit, HostKvPage)>, RuntimeError> {
        if let Some(hit) = self.host.get(expected_tokens) {
            return Ok(Some((KvTierHit::HostRam, hit.clone())));
        }
        if let Some(page) = self.nvme.restore_page_demand(page_key, expected_tokens)? {
            self.host.insert(page.clone());
            return Ok(Some((KvTierHit::NvmeDisk, page)));
        }
        Ok(None)
    }
}

fn write_page_file(path: &Path, data: &[u8], use_direct_io: bool) -> std::io::Result<()> {
    #[cfg(target_os = "linux")]
    if use_direct_io && try_write_direct_linux(path, data).is_ok() {
        return Ok(());
    }
    let _ = use_direct_io;
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)?;
    file.write_all(data)?;
    file.flush()
}

fn read_page_file(path: &Path, use_direct_io: bool) -> std::io::Result<Vec<u8>> {
    #[cfg(target_os = "linux")]
    if use_direct_io
        && let Ok(bytes) = try_read_direct_linux(path)
    {
        return Ok(bytes);
    }
    let _ = use_direct_io;
    let mut file = File::open(path)?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf)?;
    Ok(buf)
}

#[cfg(target_os = "linux")]
fn try_write_direct_linux(path: &Path, data: &[u8]) -> std::io::Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    #[cfg(target_arch = "x86_64")]
    const O_DIRECT: i32 = 0x4000;
    #[cfg(target_arch = "aarch64")]
    const O_DIRECT: i32 = 0x10000;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    const O_DIRECT: i32 = 0;

    if O_DIRECT == 0 || data.is_empty() {
        return Err(std::io::Error::from(std::io::ErrorKind::Unsupported));
    }
    const ALIGN: usize = 4096;
    let padded_len = data.len().next_multiple_of(ALIGN);
    let layout = std::alloc::Layout::from_size_align(padded_len, ALIGN)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string()))?;
    // SAFETY: `padded_len >= ALIGN > 0` and `ALIGN` is a power of two.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    // SAFETY: `ptr` owns `padded_len` bytes and `data.len() <= padded_len`.
    let aligned_buf = unsafe { std::slice::from_raw_parts_mut(ptr, padded_len) };
    aligned_buf[..data.len()].copy_from_slice(data);

    let res = (|| -> std::io::Result<()> {
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .custom_flags(O_DIRECT)
            .open(path)?;
        file.write_all(aligned_buf)?;
        file.set_len(data.len() as u64)?;
        Ok(())
    })();

    // SAFETY: `ptr` was allocated with `layout`.
    unsafe { std::alloc::dealloc(ptr, layout) };
    res
}

#[cfg(target_os = "linux")]
fn try_read_direct_linux(path: &Path) -> std::io::Result<Vec<u8>> {
    use std::os::unix::fs::OpenOptionsExt;
    #[cfg(target_arch = "x86_64")]
    const O_DIRECT: i32 = 0x4000;
    #[cfg(target_arch = "aarch64")]
    const O_DIRECT: i32 = 0x10000;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    const O_DIRECT: i32 = 0;

    if O_DIRECT == 0 {
        return Err(std::io::Error::from(std::io::ErrorKind::Unsupported));
    }
    let file = OpenOptions::new().read(true).custom_flags(O_DIRECT).open(path)?;
    let len = usize::try_from(file.metadata()?.len())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "file too large"))?;
    if len == 0 {
        return Ok(Vec::new());
    }
    const ALIGN: usize = 4096;
    let padded_len = len.next_multiple_of(ALIGN);
    let layout = std::alloc::Layout::from_size_align(padded_len, ALIGN)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string()))?;
    // SAFETY: `padded_len >= ALIGN > 0` and `ALIGN` is a power of two.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    let mut f = file;
    // SAFETY: `ptr` owns `padded_len` bytes.
    let aligned_buf = unsafe { std::slice::from_raw_parts_mut(ptr, padded_len) };
    let read_res = f.read(aligned_buf);
    let out = match read_res {
        Ok(n) => Ok(aligned_buf[..n.min(len)].to_vec()),
        Err(e) => Err(e),
    };
    // SAFETY: `ptr` was allocated with `layout`.
    unsafe { std::alloc::dealloc(ptr, layout) };
    out
}

pub const DEFAULT_GDN_CHECKPOINT_STRIDE: usize = 256;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GdnCheckpointEntry {
    pub prefix_key: u64,
    pub token_len: usize,
    pub conv_state: Vec<u8>,
    pub s_state: Vec<u8>,
    pub total_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnRestorePlan {
    pub checkpoint_key: u64,
    pub restored_tokens: usize,
    pub replay_start: usize,
    pub replay_end: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GdnCheckpointStats {
    pub hits: u64,
    pub misses: u64,
    pub insertions: u64,
    pub evictions: u64,
}

/// Recurrent GDN prefix state checkpoint pool (`--ctx-checkpoints`, `llama.cpp#19408` / `RecoverSSM`).
/// Captures recurrent state snapshots at fixed token strides (default 256) keyed by salted
/// prefix-chained xxHash64, enabling O(tail) delta-replay instead of full prompt recomputation.
pub struct GdnCheckpointPool {
    stride: usize,
    max_entries: usize,
    max_bytes: usize,
    salt: KvCacheSalt,
    salt_hash: u64,
    entries: HashMap<u64, GdnCheckpointEntry>,
    lru_order: VecDeque<u64>,
    bytes_used: usize,
    stats: GdnCheckpointStats,
}

impl GdnCheckpointPool {
    pub fn new(
        stride: usize,
        max_entries: usize,
        max_bytes: usize,
        salt: KvCacheSalt,
    ) -> Result<Self, RuntimeError> {
        if stride == 0 {
            return Err(RuntimeError::InvalidArgument(
                "GDN checkpoint stride must be > 0".into(),
            ));
        }
        let salt_hash = salt.salt_hash();
        Ok(Self {
            stride,
            max_entries,
            max_bytes,
            salt,
            salt_hash,
            entries: HashMap::new(),
            lru_order: VecDeque::new(),
            bytes_used: 0,
            stats: GdnCheckpointStats::default(),
        })
    }

    pub const fn stride(&self) -> usize {
        self.stride
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn bytes_used(&self) -> usize {
        self.bytes_used
    }

    pub fn stats(&self) -> GdnCheckpointStats {
        self.stats
    }

    pub fn salt(&self) -> &KvCacheSalt {
        &self.salt
    }

    pub const fn should_checkpoint_at(&self, token_pos: usize) -> bool {
        token_pos > 0 && token_pos.is_multiple_of(self.stride)
    }

    pub fn checkpoint_positions_for_len(&self, total_tokens: usize) -> Vec<usize> {
        let count = total_tokens / self.stride;
        (1..=count).map(|i| i * self.stride).collect()
    }

    pub fn prefix_key_for_tokens(&self, tokens: &[u32]) -> u64 {
        let mut h = self.salt_hash;
        for chunk in tokens.chunks(self.stride) {
            h = next_salted_page_key(h, chunk);
        }
        h
    }

    fn touch_lru(&mut self, key: u64) {
        self.lru_order.retain(|&k| k != key);
        self.lru_order.push_back(key);
    }

    fn evict_one(&mut self) -> bool {
        let Some(victim) = self.lru_order.pop_front() else {
            return false;
        };
        if let Some(removed) = self.entries.remove(&victim) {
            self.bytes_used = self.bytes_used.saturating_sub(removed.total_bytes);
            self.stats.evictions += 1;
            true
        } else {
            false
        }
    }

    /// Inserts a checkpoint for `tokens` when `tokens.len()` aligns to `stride` (and fits
    /// within capacity). Returns `Some(key)` when retained, `None` when skipped.
    pub fn insert_checkpoint(
        &mut self,
        tokens: &[u32],
        conv_state: Vec<u8>,
        s_state: Vec<u8>,
    ) -> Result<Option<u64>, RuntimeError> {
        if tokens.is_empty() || !tokens.len().is_multiple_of(self.stride) {
            return Err(RuntimeError::InvalidArgument(format!(
                "GDN checkpoint token length {} must be a positive multiple of stride {}",
                tokens.len(),
                self.stride
            )));
        }
        let total_bytes = conv_state.len().saturating_add(s_state.len());
        if self.max_entries == 0 || total_bytes > self.max_bytes {
            return Ok(None);
        }
        let key = self.prefix_key_for_tokens(tokens);
        if let Some(prev) = self.entries.remove(&key) {
            self.bytes_used = self.bytes_used.saturating_sub(prev.total_bytes);
            self.lru_order.retain(|&k| k != key);
        }
        while self.entries.len() >= self.max_entries
            || self.bytes_used.saturating_add(total_bytes) > self.max_bytes
        {
            if !self.evict_one() {
                break;
            }
        }
        let entry = GdnCheckpointEntry {
            prefix_key: key,
            token_len: tokens.len(),
            conv_state,
            s_state,
            total_bytes,
        };
        self.bytes_used = self.bytes_used.saturating_add(total_bytes);
        self.entries.insert(key, entry);
        self.lru_order.push_back(key);
        self.stats.insertions += 1;
        Ok(Some(key))
    }

    /// Finds the deepest checkpoint strictly shorter than `prompt.len()` (leaving at least the
    /// final token to run forward) and returns the restore plan + delta-replay token range.
    pub fn find_deepest_restore(
        &mut self,
        prompt: &[u32],
    ) -> Option<(GdnRestorePlan, &GdnCheckpointEntry)> {
        if prompt.len() <= self.stride || self.entries.is_empty() {
            self.stats.misses += 1;
            return None;
        }

        let max_ckpt_len = prompt.len() - 1;
        let mut h = self.salt_hash;
        let mut best_key: Option<(u64, usize)> = None;
        let mut pos = 0usize;
        while pos + self.stride <= max_ckpt_len {
            let chunk = &prompt[pos..pos + self.stride];
            h = next_salted_page_key(h, chunk);
            pos += self.stride;
            if let Some(entry) = self.entries.get(&h)
                && entry.token_len == pos
            {
                best_key = Some((h, pos));
            }
        }

        if let Some((key, restored_tokens)) = best_key {
            self.stats.hits += 1;
            self.touch_lru(key);
            let entry = self.entries.get(&key)?;
            let plan = GdnRestorePlan {
                checkpoint_key: key,
                restored_tokens,
                replay_start: restored_tokens,
                replay_end: prompt.len(),
            };
            Some((plan, entry))
        } else {
            self.stats.misses += 1;
            None
        }
    }
}

pub struct GpuPagedKvLayer {
    pub k_pool: CudaBuffer,
    pub v_pool: CudaBuffer,
    pub k_scales: Option<CudaBuffer>,
    pub v_scales: Option<CudaBuffer>,
    pub ov_k: Option<CudaBuffer>,
    pub ov_v: Option<CudaBuffer>,
    pub ov_tags: Option<CudaBuffer>,
    pub mla_latent: Option<CudaBuffer>,
    pub mla_slot_bytes: usize,
    pub ov_slot_tag_bytes: usize,
    pub k_page_bytes: usize,
    pub v_page_bytes: usize,
    pub scale_page_bytes: usize,
}

/// Heterogeneous per-KV-layer GPU paged KV cache pool + device page tables.
pub struct GpuPagedKvPool {
    pub layers: Vec<GpuPagedKvLayer>,
    pub kv_mode: UnifiedKvCacheMode,
    pub tq_tables: Option<CudaBuffer>,
    pub page_table_dev: CudaBuffer,
    pub pos_dev: CudaBuffer,
    pub seq_len_dev: CudaBuffer,
    pub max_pages_per_slot: usize,
    pub total_vram_bytes: usize,
}

impl GpuPagedKvPool {
    pub fn allocate(
        ctx: &CudaDriverContext,
        stream: &CudaStream,
        cfg: &ModelConfig,
        total_pages: usize,
        max_slots: usize,
        max_pages_per_slot: usize,
        kv_mode: UnifiedKvCacheMode,
    ) -> Result<Self, QuantError> {
        let effective_mode = kv_mode.resolve_for_config(cfg);
        let mut layers = Vec::with_capacity(cfg.kv_layer_count());
        let mut total_vram_bytes = 0usize;

        for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
            if matches!(kind, LayerKind::GatedDeltaNet { .. }) {
                continue;
            }
            let spec = cfg.layer_attn_spec(l);
            let per_page_rows = (spec.num_kv_heads as usize) * UNIFIED_KV_PAGE_TOKENS;
            let rows = total_pages * per_page_rows;
            if let Some(ref mla_cfg) = cfg.mla {
                let slot_tokens = (max_pages_per_slot * UNIFIED_KV_PAGE_TOKENS).max(1);
                let latent_dim = (mla_cfg.kv_lora_rank + mla_cfg.qk_rope_head_dim) as usize;
                let mla_slot_bytes = slot_tokens * latent_dim * 2;
                let mla_bytes = (max_slots.max(1) * mla_slot_bytes).max(16);
                let k_pool = ctx.alloc(16)?;
                let v_pool = ctx.alloc(16)?;
                let mla_latent = ctx.alloc(mla_bytes)?;
                k_pool.memset_zero_async(16, stream)?;
                v_pool.memset_zero_async(16, stream)?;
                mla_latent.memset_zero_async(mla_bytes, stream)?;
                total_vram_bytes += 32 + mla_bytes;
                layers.push(GpuPagedKvLayer {
                    k_pool,
                    v_pool,
                    k_scales: None,
                    v_scales: None,
                    ov_k: None,
                    ov_v: None,
                    ov_tags: None,
                    mla_latent: Some(mla_latent),
                    mla_slot_bytes,
                    ov_slot_tag_bytes: 0,
                    k_page_bytes: 0,
                    v_page_bytes: 0,
                    scale_page_bytes: 0,
                });
            } else if effective_mode == UnifiedKvCacheMode::K8V4Hadamard {
                let k_page_bytes = per_page_rows * 128;
                let v_page_bytes = per_page_rows * 64;
                let scale_page_bytes = per_page_rows * 4;
                let k_bytes = rows * 128;
                let v_bytes = rows * 64;
                let scale_bytes = rows * 4;
                let k_pool = ctx.alloc(k_bytes)?;
                let v_pool = ctx.alloc(v_bytes)?;
                let k_scales = ctx.alloc(scale_bytes)?;
                let v_scales = ctx.alloc(scale_bytes)?;
                k_pool.memset_zero_async(k_bytes, stream)?;
                v_pool.memset_zero_async(v_bytes, stream)?;
                k_scales.memset_zero_async(scale_bytes, stream)?;
                v_scales.memset_zero_async(scale_bytes, stream)?;
                total_vram_bytes += k_bytes + v_bytes + scale_bytes * 2;
                layers.push(GpuPagedKvLayer {
                    k_pool,
                    v_pool,
                    k_scales: Some(k_scales),
                    v_scales: Some(v_scales),
                    ov_k: None,
                    ov_v: None,
                    ov_tags: None,
                    mla_latent: None,
                    mla_slot_bytes: 0,
                    ov_slot_tag_bytes: 0,
                    k_page_bytes,
                    v_page_bytes,
                    scale_page_bytes,
                });
            } else if let Some(bits) = effective_mode.tq_bits() {
                let words = (spec.head_dim as usize / 32) * (bits as usize);
                let kv_page_bytes = per_page_rows * words * 4;
                let scale_page_bytes = per_page_rows * 2;
                let kv_bytes = rows * words * 4;
                let scale_bytes = rows * 2;
                let ov_tokens = TQ_SINK_TOKENS + TQ_WINDOW_TOKENS;
                let ov_kv_bytes =
                    max_slots * ov_tokens * (spec.num_kv_heads as usize) * (spec.head_dim as usize) * 2;
                let ov_slot_tag_bytes = ov_tokens * (spec.num_kv_heads as usize) * 2 * 4;
                let ov_tag_bytes = max_slots * ov_slot_tag_bytes;

                let k_pool = ctx.alloc(kv_bytes)?;
                let v_pool = ctx.alloc(kv_bytes)?;
                let k_scales = ctx.alloc(scale_bytes)?;
                let v_scales = ctx.alloc(scale_bytes)?;
                let ov_k = ctx.alloc(ov_kv_bytes)?;
                let ov_v = ctx.alloc(ov_kv_bytes)?;
                let ov_tags = ctx.alloc(ov_tag_bytes)?;
                k_pool.memset_zero_async(kv_bytes, stream)?;
                v_pool.memset_zero_async(kv_bytes, stream)?;
                k_scales.memset_zero_async(scale_bytes, stream)?;
                v_scales.memset_zero_async(scale_bytes, stream)?;
                ov_k.memset_zero_async(ov_kv_bytes, stream)?;
                ov_v.memset_zero_async(ov_kv_bytes, stream)?;
                ov_tags.slice_memset_u8_async(0, ov_tag_bytes, 0xFF, stream)?;
                total_vram_bytes +=
                    kv_bytes * 2 + scale_bytes * 2 + ov_kv_bytes * 2 + ov_tag_bytes;
                layers.push(GpuPagedKvLayer {
                    k_pool,
                    v_pool,
                    k_scales: Some(k_scales),
                    v_scales: Some(v_scales),
                    ov_k: Some(ov_k),
                    ov_v: Some(ov_v),
                    ov_tags: Some(ov_tags),
                    mla_latent: None,
                    mla_slot_bytes: 0,
                    ov_slot_tag_bytes,
                    k_page_bytes: kv_page_bytes,
                    v_page_bytes: kv_page_bytes,
                    scale_page_bytes,
                });
            } else {
                let page_bytes = per_page_rows * (spec.head_dim as usize) * 2;
                let pool_bytes = rows * (spec.head_dim as usize) * 2;
                let k_pool = ctx.alloc(pool_bytes)?;
                let v_pool = ctx.alloc(pool_bytes)?;
                k_pool.memset_zero_async(pool_bytes, stream)?;
                v_pool.memset_zero_async(pool_bytes, stream)?;
                total_vram_bytes += pool_bytes * 2;
                layers.push(GpuPagedKvLayer {
                    k_pool,
                    v_pool,
                    k_scales: None,
                    v_scales: None,
                    ov_k: None,
                    ov_v: None,
                    ov_tags: None,
                    mla_latent: None,
                    mla_slot_bytes: 0,
                    ov_slot_tag_bytes: 0,
                    k_page_bytes: page_bytes,
                    v_page_bytes: page_bytes,
                    scale_page_bytes: 0,
                });
            }
        }

        let tq_tables = if effective_mode.tq_bits().is_some() {
            let tbl_words = tq_tables_u32_words();
            let buf = ctx.alloc(core::mem::size_of_val(&tbl_words))?;
            buf.htod_async(&tbl_words, stream)?;
            total_vram_bytes += buf.bytes;
            Some(buf)
        } else {
            None
        };

        let pt_bytes = (max_slots * max_pages_per_slot * 4).max(4);
        let page_table_dev = ctx.alloc(pt_bytes)?;
        page_table_dev.memset_zero_async(pt_bytes, stream)?;
        let pos_dev = ctx.alloc(4)?;
        pos_dev.memset_zero_async(4, stream)?;
        let seq_len_dev = ctx.alloc(4)?;
        seq_len_dev.memset_zero_async(4, stream)?;
        stream.sync()?;
        total_vram_bytes += pt_bytes + 8;

        Ok(Self {
            layers,
            kv_mode: effective_mode,
            tq_tables,
            page_table_dev,
            pos_dev,
            seq_len_dev,
            max_pages_per_slot,
            total_vram_bytes,
        })
    }

    pub fn is_k8v4(&self) -> bool {
        self.kv_mode == UnifiedKvCacheMode::K8V4Hadamard
    }

    pub fn is_tq(&self) -> bool {
        self.kv_mode.tq_bits().is_some()
    }

    pub fn tq_bits(&self) -> Option<u32> {
        self.kv_mode.tq_bits()
    }

    pub fn tq_tables_ptr(&self) -> Option<u64> {
        self.tq_tables.as_ref().map(CudaBuffer::dev_ptr)
    }

    pub fn layer_tq_overlay_ptrs(&self, kv_layer: usize) -> Option<(u64, u64, u64)> {
        let lay = &self.layers[kv_layer];
        match (&lay.ov_k, &lay.ov_v, &lay.ov_tags) {
            (Some(ok), Some(ov), Some(tags)) => Some((ok.dev_ptr(), ov.dev_ptr(), tags.dev_ptr())),
            _ => None,
        }
    }

    pub fn layer_mla_latent_ptr(&self, kv_layer: usize, slot: usize) -> Option<u64> {
        let lay = &self.layers[kv_layer];
        let buf = lay.mla_latent.as_ref()?;
        Some(buf.dev_ptr() + (slot * lay.mla_slot_bytes) as u64)
    }

    pub fn invalidate_slot_overlay(&self, slot: usize, stream: &CudaStream) -> Result<(), QuantError> {
        for lay in &self.layers {
            if let Some(ref tags) = lay.ov_tags {
                let off = slot * lay.ov_slot_tag_bytes;
                tags.slice_memset_u8_async(off, lay.ov_slot_tag_bytes, 0xFF, stream)?;
            }
        }
        Ok(())
    }

    pub fn sync_slot_page_table(
        &self,
        slot: usize,
        pages: &[u32],
        stream: &CudaStream,
    ) -> Result<(), QuantError> {
        if pages.is_empty() {
            return Ok(());
        }
        let off_bytes = slot * self.max_pages_per_slot * 4;
        self.page_table_dev
            .slice_htod_async(off_bytes, pages, stream)
    }

    pub fn slot_page_table_ptr(&self, slot: usize) -> u64 {
        self.page_table_dev
            .slice_ptr(slot * self.max_pages_per_slot * 4)
    }

    pub fn layer_kv_ptrs(&self, kv_layer: usize) -> (u64, u64) {
        let lay = &self.layers[kv_layer];
        (lay.k_pool.dev_ptr(), lay.v_pool.dev_ptr())
    }

    pub fn layer_kv_scale_ptrs(&self, kv_layer: usize) -> Option<(u64, u64)> {
        let lay = &self.layers[kv_layer];
        match (&lay.k_scales, &lay.v_scales) {
            (Some(ks), Some(vs)) => Some((ks.dev_ptr(), vs.dev_ptr())),
            _ => None,
        }
    }

    pub fn dump_page_to_host(
        &self,
        pg: u32,
        prefix_tokens: Vec<u32>,
        stream: &CudaStream,
    ) -> Result<HostKvPage, QuantError> {
        let p = pg as usize;
        let mut k_layers = Vec::with_capacity(self.layers.len());
        let mut v_layers = Vec::with_capacity(self.layers.len());
        let mut k_scale_layers = Vec::with_capacity(self.layers.len());
        let mut v_scale_layers = Vec::with_capacity(self.layers.len());
        let mut total_bytes = prefix_tokens.len() * 4;

        for lay in &self.layers {
            let mut kb = vec![0u8; lay.k_page_bytes];
            let mut vb = vec![0u8; lay.v_page_bytes];
            lay.k_pool.slice_dtoh_async(p * lay.k_page_bytes, &mut kb, stream)?;
            lay.v_pool.slice_dtoh_async(p * lay.v_page_bytes, &mut vb, stream)?;
            total_bytes += kb.len() + vb.len();
            k_layers.push(kb);
            v_layers.push(vb);
            if let (Some(ks), Some(vs)) = (&lay.k_scales, &lay.v_scales) {
                let mut ksb = vec![0u8; lay.scale_page_bytes];
                let mut vsb = vec![0u8; lay.scale_page_bytes];
                ks.slice_dtoh_async(p * lay.scale_page_bytes, &mut ksb, stream)?;
                vs.slice_dtoh_async(p * lay.scale_page_bytes, &mut vsb, stream)?;
                total_bytes += ksb.len() + vsb.len();
                k_scale_layers.push(ksb);
                v_scale_layers.push(vsb);
            }
        }
        stream.sync()?;
        Ok(HostKvPage {
            tokens: prefix_tokens,
            k_layers,
            v_layers,
            k_scale_layers,
            v_scale_layers,
            total_bytes,
        })
    }

    pub fn restore_page_from_host(
        &self,
        pg: u32,
        page: &HostKvPage,
        stream: &CudaStream,
    ) -> Result<(), QuantError> {
        let p = pg as usize;
        for (l, lay) in self.layers.iter().enumerate() {
            lay.k_pool
                .slice_htod_async(p * lay.k_page_bytes, &page.k_layers[l], stream)?;
            lay.v_pool
                .slice_htod_async(p * lay.v_page_bytes, &page.v_layers[l], stream)?;
            if let (Some(ks), Some(vs)) = (&lay.k_scales, &lay.v_scales) {
                ks.slice_htod_async(p * lay.scale_page_bytes, &page.k_scale_layers[l], stream)?;
                vs.slice_htod_async(p * lay.scale_page_bytes, &page.v_scale_layers[l], stream)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_page_manager_shares_prefixes_isolates_tails_and_leaks_zero_pages() {
        let total = 12usize;
        let mut mgr = SlotPageTable::new(3, total, 4).unwrap();
        assert_eq!(mgr.free_pages(), total);

        // Prompt A: 135 tokens -> share_end = 128 (2 radix pages) + 1 private tail page (3 pages).
        let prompt_a: Vec<u32> = (10..145).collect();
        let m0 = mgr.prepare_prefill(0, &prompt_a).unwrap();
        assert_eq!(m0, 0);
        mgr.advance_seq_len(0, prompt_a.len()).unwrap();
        let pages_a = mgr.slot_pages(0).unwrap().to_vec();
        assert_eq!(pages_a.len(), 3);
        assert_eq!(mgr.free_pages(), total - 3);

        // Append past page boundary on slot 0 (up to 193 tokens -> 4 pages total).
        let grew = mgr.advance_seq_len(0, 193).unwrap();
        assert!(grew);
        assert_eq!(mgr.slot_pages(0).unwrap().len(), 4);
        assert_eq!(mgr.free_pages(), total - 4);

        // Prompt B shares first 130 tokens with A -> first 2 pages (128 tokens) hit radix cache!
        let mut prompt_b = prompt_a[..130].to_vec();
        prompt_b.extend(500..510);
        let m1 = mgr.prepare_prefill(1, &prompt_b).unwrap();
        assert_eq!(m1, 128);
        mgr.advance_seq_len(1, prompt_b.len()).unwrap();
        let pages_b = mgr.slot_pages(1).unwrap().to_vec();
        assert_eq!(pages_b.len(), 3);
        // Shared prefix pages identical; tail private page strictly distinct.
        assert_eq!(pages_b[..2], pages_a[..2]);
        assert_ne!(pages_b[2], pages_a[2]);
        // Only 1 new private page consumed.
        assert_eq!(mgr.free_pages(), total - 5);

        // Reset slot 0 -> its 2 private pages return to free pool; shared 2 stay pinned by slot 1.
        mgr.reset_slot(0).unwrap();
        assert_eq!(mgr.free_pages(), total - 3);

        // Exhaust pool by resetting slot 1 and inserting disjoint prompts into slot 2 cleanly.
        mgr.reset_slot(1).unwrap();
        assert_eq!(mgr.free_pages(), total - 2); // 2 radix pages held idle in LRU

        for round in 0..8u32 {
            let p: Vec<u32> = ((round * 1000)..(round * 1000 + 190)).collect();
            assert_eq!(mgr.prepare_prefill(2, &p).unwrap(), 0);
            mgr.advance_seq_len(2, p.len()).unwrap();
        }
        mgr.reset_slot(2).unwrap();
        // Force eviction of any idle cached pages by allocating full capacity privately.
        let mut p_short: Vec<u32> = (0..64).collect();
        let m_short = mgr.prepare_prefill(0, &p_short).unwrap();
        assert_eq!(m_short, 0);
        mgr.advance_seq_len(0, 256).unwrap();
        p_short[0] = 99;
        assert_eq!(mgr.prepare_prefill(1, &p_short).unwrap(), 0);
        mgr.advance_seq_len(1, 256).unwrap();
        mgr.prepare_prefill(2, &[77; 64]).unwrap();
        mgr.advance_seq_len(2, 256).unwrap();
        assert_eq!(mgr.free_pages(), 0);
        mgr.reset_slot(0).unwrap();
        mgr.reset_slot(1).unwrap();
        mgr.reset_slot(2).unwrap();
        assert_eq!(mgr.free_pages(), total);
    }

    #[test]
    fn rewind_slot_reclaims_private_pages_and_guards_pinned_radix_prefix() {
        let total = 10usize;
        let mut mgr = SlotPageTable::new(2, total, 6).unwrap();

        // 135 tokens -> 2 radix pages (128 tokens) + 1 private page (tokens 128..135).
        let prompt: Vec<u32> = (10..145).collect();
        mgr.prepare_prefill(0, &prompt).unwrap();
        mgr.advance_seq_len(0, 260).unwrap();
        assert_eq!(mgr.slot_seq_len(0).unwrap(), 260);
        assert_eq!(mgr.slot_pages(0).unwrap().len(), 5);
        assert_eq!(mgr.free_pages(), total - 5);

        // Rewind forward must fail without altering slot state.
        let fwd_err = mgr.rewind_slot(0, 261).unwrap_err();
        assert!(matches!(fwd_err, RuntimeError::StateError(_)));
        assert_eq!(mgr.slot_seq_len(0).unwrap(), 260);

        // Rewind into pinned radix prefix (< 128) must fail with StateError.
        let pin_err = mgr.rewind_slot(0, 127).unwrap_err();
        assert!(matches!(pin_err, RuntimeError::StateError(_)));
        assert_eq!(mgr.slot_seq_len(0).unwrap(), 260);
        assert_eq!(mgr.slot_pages(0).unwrap().len(), 5);

        // Invalid slot must fail with InvalidPlan.
        let slot_err = mgr.rewind_slot(2, 0).unwrap_err();
        assert!(matches!(slot_err, RuntimeError::InvalidPlan(_)));

        // Rewind to 190 tokens (3 pages total: 2 radix + 1 private) frees 2 trailing private pages.
        mgr.rewind_slot(0, 190).unwrap();
        assert_eq!(mgr.slot_seq_len(0).unwrap(), 190);
        assert_eq!(mgr.slot_pages(0).unwrap().len(), 3);
        assert_eq!(mgr.free_pages(), total - 3);

        // Rewind to exact pinned prefix boundary (128 tokens) frees remaining private page.
        mgr.rewind_slot(0, 128).unwrap();
        assert_eq!(mgr.slot_seq_len(0).unwrap(), 128);
        assert_eq!(mgr.slot_pages(0).unwrap().len(), 2);
        assert_eq!(mgr.free_pages(), total - 2);

        // Re-advancing allocates fresh private pages cleanly and reset releases all non-radix pages.
        assert!(mgr.advance_seq_len(0, 130).unwrap());
        assert_eq!(mgr.slot_pages(0).unwrap().len(), 3);
        assert_eq!(mgr.free_pages(), total - 3);
        mgr.reset_slot(0).unwrap();
        assert_eq!(mgr.free_pages(), total - 2); // 2 unpinned radix pages in LRU

        // Short prompt (< 1 page -> 0 pinned radix tokens) can rewind all the way to 0.
        mgr.prepare_prefill(1, &[1, 2, 3, 4]).unwrap();
        mgr.advance_seq_len(1, 70).unwrap();
        assert_eq!(mgr.slot_pages(1).unwrap().len(), 2);
        mgr.rewind_slot(1, 0).unwrap();
        assert_eq!(mgr.slot_seq_len(1).unwrap(), 0);
        assert!(mgr.slot_pages(1).unwrap().is_empty());
        assert_eq!(mgr.free_pages(), total - 2);
    }

    #[test]
    fn cow_radix_fork_best_of_n_shares_pages_and_detaches_partial_tail_on_write() {
        let total = 16usize;
        let mut mgr = SlotPageTable::new(4, total, 6).unwrap();
        mgr.configure_swa_layer(0, 8).unwrap();

        // 140 tokens -> 2 shared radix pages (128 tokens) + 1 partial tail page (12 tokens).
        let prompt: Vec<u32> = (100..240).collect();
        mgr.prepare_prefill_with_policy(0, &prompt, CachePriority::CacheControl, Some("s-1"))
            .unwrap();
        mgr.advance_seq_len(0, prompt.len()).unwrap();
        assert_eq!(mgr.free_pages(), total - 3);

        // Zero-copy fork into slots 1, 2, 3 consumes 0 physical pages.
        let forked = mgr.fork_best_of_n(0, &[1, 2, 3]).unwrap();
        assert_eq!(forked, vec![140, 140, 140]);
        assert_eq!(mgr.free_pages(), total - 3);
        let orig_pages = mgr.slot_pages(0).unwrap().to_vec();
        assert_eq!(mgr.slot_pages(1).unwrap(), orig_pages.as_slice());
        assert_eq!(mgr.slot_pages(2).unwrap(), orig_pages.as_slice());
        assert_eq!(mgr.slot_pages(3).unwrap(), orig_pages.as_slice());

        // Advancing branch 1 triggers CoW copy ONLY on the single partial tail page.
        let (grew, cow) = mgr.advance_seq_len_cow(1, 141).unwrap();
        assert!(!grew);
        assert_eq!(
            cow,
            Some(CowCopyOp {
                src_page: orig_pages[2],
                dst_page: mgr.slot_pages(1).unwrap()[2],
                valid_tokens: 12,
            })
        );
        assert_eq!(mgr.slot_pages(1).unwrap()[..2], orig_pages[..2]);
        assert_ne!(mgr.slot_pages(1).unwrap()[2], orig_pages[2]);
        assert_eq!(mgr.free_pages(), total - 4);
        assert_eq!(mgr.swa_ring_slot(0, 1, 140).unwrap(), Some(8 + (140 % 8)));

        // Resetting all branches returns every physical page cleanly.
        for s in 0..4 {
            mgr.reset_slot(s).unwrap();
        }
        assert_eq!(mgr.free_pages(), total - 2); // 2 radix prefix pages remain cached
    }

    #[test]
    fn three_tier_nvme_selective_write_through_demand_restore_and_checksum() {
        let dir = std::env::temp_dir().join(format!("danlu_nvme_kv_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir); // ignore: clean slate for temp test directory

        let salt = KvCacheSalt::new("qwen4-35b", "nvfp4", Some("sess-42".into()));
        let cfg = NvmeKvConfig::new(&dir, 64 * 1024);
        let mut store = ThreeTierKvStore::open(1024, cfg, salt.clone()).unwrap();

        let p0_tokens: Vec<u32> = (10..74).collect();
        let p1_tokens: Vec<u32> = (74..138).collect();
        let k0 = store.chain_page_key(store.initial_salt_key(), &p0_tokens);
        let k1 = store.chain_page_key(k0, &p1_tokens);

        let make_page = |toks: &[u32]| HostKvPage {
            tokens: toks.to_vec(),
            k_layers: vec![vec![0xAA; 256]],
            v_layers: vec![vec![0xBB; 256]],
            k_scale_layers: vec![vec![0x11; 16]],
            v_scale_layers: vec![vec![0x22; 16]],
            total_bytes: toks.len() * 4 + 256 * 2 + 32,
        };

        // 1st hit: stays in Host RAM only (write_through_selective skips NVMe write).
        assert!(!store.record_page(k0, make_page(&p0_tokens)).unwrap());
        assert_eq!(store.nvme.stats().writes, 0);
        assert_eq!(store.nvme.stats().write_skips_below_threshold, 1);

        // 2nd hit on page 0 -> written through to NVMe! Page 1 only seen once -> skipped.
        assert!(store.record_page(k0, make_page(&p0_tokens)).unwrap());
        assert!(!store.record_page(k1, make_page(&p1_tokens)).unwrap());
        assert_eq!(store.nvme.stats().writes, 1);
        assert!(store.nvme.contains_on_disk(k0));
        assert!(!store.nvme.contains_on_disk(k1));

        // Evict Host RAM tier by inserting unrelated oversized entry -> demand-restore from NVMe.
        store.host = HostKvPageTier::new(1024);
        let (tier, restored) = store
            .restore_page_on_demand(k0, &p0_tokens)
            .unwrap()
            .expect("page 0 must restore from NVMe");
        assert_eq!(tier, KvTierHit::NvmeDisk);
        assert_eq!(restored, make_page(&p0_tokens));
        assert_eq!(store.nvme.stats().demand_reads, 1);
        assert_eq!(store.nvme.stats().prefetch_issued, 0);

        // Wrong salt / session must fail isolation check.
        let other_salt = KvCacheSalt::new("qwen4-35b", "nvfp4", Some("other".into()));
        let other_keys = salted_prefix_page_keys(&other_salt, &p0_tokens, 64);
        assert_ne!(other_keys[0], k0);

        // Corrupt on-disk payload must trigger checksum failure and never return corrupted KV.
        store.host = HostKvPageTier::new(1024);
        let p0_path = store.nvme.page_path(k0);
        let mut raw = fs::read(&p0_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x55;
        fs::write(&p0_path, &raw).unwrap();
        assert!(store.restore_page_on_demand(k0, &p0_tokens).is_err());
        assert_eq!(store.nvme.stats().checksum_failures, 1);

        let _ = fs::remove_dir_all(&dir); // ignore: temporary test directory cleanup
    }

    #[test]
    fn gdn_checkpoint_pool_stride_lru_eviction_and_delta_replay() {
        let salt = KvCacheSalt::new("qwen4-35b", "nvfp4", Some("s1".into()));
        let mut pool = GdnCheckpointPool::new(DEFAULT_GDN_CHECKPOINT_STRIDE, 2, 1024, salt).unwrap();
        assert_eq!(pool.stride(), 256);
        assert!(pool.should_checkpoint_at(256));
        assert!(pool.should_checkpoint_at(512));
        assert!(!pool.should_checkpoint_at(255));
        assert_eq!(pool.checkpoint_positions_for_len(600), vec![256, 512]);

        let prompt: Vec<u32> = (0..600).collect();
        let k256 = pool
            .insert_checkpoint(&prompt[..256], vec![1; 64], vec![2; 128])
            .unwrap()
            .unwrap();
        let k512 = pool
            .insert_checkpoint(&prompt[..512], vec![3; 64], vec![4; 128])
            .unwrap()
            .unwrap();
        assert_ne!(k256, k512);
        assert_eq!(pool.len(), 2);

        // Deepest checkpoint strictly < 600 is 512 -> delta-replay only [512..600).
        {
            let (plan, entry) = pool.find_deepest_restore(&prompt).unwrap();
            assert_eq!(
                plan,
                GdnRestorePlan {
                    checkpoint_key: k512,
                    restored_tokens: 512,
                    replay_start: 512,
                    replay_end: 600,
                }
            );
            assert_eq!(entry.conv_state, vec![3; 64]);
        }

        // Diverging at token 300 still hits 256 checkpoint and replays [256..600).
        let mut diverged = prompt.clone();
        diverged[300] = 999_999;
        {
            let (plan, _) = pool.find_deepest_restore(&diverged).unwrap();
            assert_eq!(plan.checkpoint_key, k256);
            assert_eq!(plan.restored_tokens, 256);
            assert_eq!(plan.replay_start, 256);
            assert_eq!(plan.replay_end, 600);
        }

        // Touching k256 above made k512 LRU; inserting a 3rd entry evicts k512.
        let other: Vec<u32> = (1000..1256).collect();
        pool.insert_checkpoint(&other, vec![5; 64], vec![6; 128])
            .unwrap()
            .unwrap();
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.stats().evictions, 1);
        let (plan_after, _) = pool.find_deepest_restore(&prompt).unwrap();
        assert_eq!(plan_after.restored_tokens, 256);
    }

    #[test]
    fn ephemeral_policy_isolates_radix_and_partial_commit_trims_uncomputed_pages() {
        let total = 12usize;
        let mut mgr = SlotPageTable::new(2, total, 8).unwrap();

        // Fill warm session prefix (4 radix pages = 256 tokens + partial tail).
        let warm: Vec<u32> = (1..270).collect();
        mgr.prepare_prefill_with_policy(0, &warm, CachePriority::Normal, None)
            .unwrap();
        mgr.advance_seq_len(0, warm.len()).unwrap();
        mgr.reset_slot(0).unwrap();
        assert_eq!(mgr.free_pages(), total - 4);

        // Ephemeral side-request (2 pages = 128 tokens) must NOT pollute shared radix tree.
        let side: Vec<u32> = (5000..5140).collect();
        let matched = mgr
            .prepare_prefill_with_policy(1, &side, CachePriority::Ephemeral, None)
            .unwrap();
        assert_eq!(matched, 0);
        mgr.advance_seq_len(1, side.len()).unwrap();
        mgr.reset_slot(1).unwrap();
        assert_eq!(mgr.free_pages(), total - 4);
        assert_eq!(mgr.diagnose_prefill(&side).hit_tokens, 0);

        // Mid-prefill abort after 130 tokens on a 300-token prompt preserves 128 aligned tokens only.
        let long_prompt: Vec<u32> = (1000..1300).collect();
        mgr.prepare_prefill_with_policy(0, &long_prompt, CachePriority::Normal, None)
            .unwrap();
        let retained = mgr
            .commit_partial_prefix(0, &long_prompt[..130], CachePriority::Normal)
            .unwrap();
        assert_eq!(retained, 128);
        mgr.reset_slot(0).unwrap();
        assert_eq!(mgr.diagnose_prefill(&long_prompt).hit_tokens, 128);
        assert_eq!(mgr.free_pages(), total - 6);
    }
}

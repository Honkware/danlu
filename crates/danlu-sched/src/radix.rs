use crate::SchedError;
use crate::kv_policy::xxhash64;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

pub const EDGE_CAP_TOKENS: usize = 256;
pub const KV_PAGE_TOKENS: u32 = 64;
const MAX_EDGE_PAGES: usize = EDGE_CAP_TOKENS / (KV_PAGE_TOKENS as usize);
const INVALID_IDX: u32 = u32::MAX;
const NUM_PRIORITY_TIERS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub struct NodeId {
    pub index: u32,
    pub r#gen: u32,
}

impl NodeId {
    pub const fn new(index: u32, generation: u32) -> Self {
        Self {
            index,
            r#gen: generation,
        }
    }

    pub const fn generation(self) -> u32 {
        self.r#gen
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrefixToken {
    pub token_id: u32,
    pub mrope_pos: [u32; 3],
    pub media_digest: Option<[u64; 2]>,
}

impl PrefixToken {
    pub const fn text(token_id: u32, pos: u32) -> Self {
        Self {
            token_id,
            mrope_pos: [pos, pos, pos],
            media_digest: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub struct PrefixDigest(pub [u64; 2]);

impl PrefixDigest {
    pub const INIT: Self = Self([0x6a09_e667_f3bc_c908, 0xbb67_ae85_84ca_a73b]);

    #[inline]
    fn mix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    pub fn step(self, token_id: u32, mrope_pos: [u32; 3], media_digest: Option<[u64; 2]>) -> Self {
        let [mut h0, mut h1] = self.0;
        let lo = (token_id as u64) | ((mrope_pos[0] as u64) << 32);
        let hi = (mrope_pos[1] as u64) | ((mrope_pos[2] as u64) << 32);
        h0 = Self::mix64(h0 ^ lo);
        h1 = Self::mix64(h1 ^ hi ^ h0.rotate_left(19));
        match media_digest {
            Some([m0, m1]) => {
                h0 = Self::mix64(h0 ^ m0 ^ 0x517c_c1b7_2722_0a95);
                h1 = Self::mix64(h1 ^ m1 ^ 0x85eb_ca77_c2b2_ae63 ^ h0.rotate_left(29));
            }
            None => {
                h0 = Self::mix64(h0 ^ 0x243f_6a88_85a3_08d3);
                h1 = Self::mix64(h1 ^ h0.rotate_left(13));
            }
        }
        Self([h0, h1])
    }

    pub fn from_tokens(tokens: &[PrefixToken]) -> Self {
        let mut d = Self::INIT;
        for &tok in tokens {
            d = d.step(tok.token_id, tok.mrope_pos, tok.media_digest);
        }
        d
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RetainedPayload {
    KvPagesOnly,
    HybridCheckpoint {
        state_slot: u32,
        tail_page: Option<u32>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PageState {
    Unallocated,
    PendingWrite,
    WrittenNotInUse,
    WrittenInUse { reader_count: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PagePoolCounts {
    pub total: usize,
    pub free: usize,
    pub pending: usize,
    pub written_idle: usize,
    pub written_in_use: usize,
}

pub struct PhysicalPagePool {
    states: Vec<PageState>,
    next_free: Vec<u32>,
    free_head: u32,
    free_count: usize,
    pending_count: usize,
    written_idle_count: usize,
    written_in_use_count: usize,
}

impl PhysicalPagePool {
    pub fn new(total_pages: usize) -> Self {
        let mut states = Vec::with_capacity(total_pages);
        let mut next_free = Vec::with_capacity(total_pages);
        for i in 0..total_pages {
            states.push(PageState::Unallocated);
            let nxt = if i + 1 < total_pages {
                (i + 1) as u32
            } else {
                INVALID_IDX
            };
            next_free.push(nxt);
        }
        Self {
            states,
            next_free,
            free_head: if total_pages > 0 { 0 } else { INVALID_IDX },
            free_count: total_pages,
            pending_count: 0,
            written_idle_count: 0,
            written_in_use_count: 0,
        }
    }

    pub fn counts(&self) -> PagePoolCounts {
        PagePoolCounts {
            total: self.states.len(),
            free: self.free_count,
            pending: self.pending_count,
            written_idle: self.written_idle_count,
            written_in_use: self.written_in_use_count,
        }
    }

    pub fn state(&self, page: u32) -> Result<PageState, SchedError> {
        self.states
            .get(page as usize)
            .copied()
            .ok_or(SchedError::InvalidPageId(page))
    }

    pub fn alloc_pending(&mut self) -> Result<u32, SchedError> {
        if self.free_head == INVALID_IDX {
            return Err(SchedError::OutOfPages(self.states.len()));
        }
        let idx = self.free_head;
        let i = idx as usize;
        self.free_head = self.next_free[i];
        self.next_free[i] = INVALID_IDX;
        self.states[i] = PageState::PendingWrite;
        self.free_count -= 1;
        self.pending_count += 1;
        Ok(idx)
    }

    pub fn publish_written(&mut self, page: u32) -> Result<(), SchedError> {
        let i = page as usize;
        let st = self.states.get_mut(i).ok_or(SchedError::InvalidPageId(page))?;
        match *st {
            PageState::PendingWrite => {
                *st = PageState::WrittenNotInUse;
                self.pending_count -= 1;
                self.written_idle_count += 1;
                Ok(())
            }
            _ => Err(SchedError::PageStateError {
                page,
                detail: "publish requires PendingWrite",
            }),
        }
    }

    pub fn publish_written_in_use(&mut self, page: u32) -> Result<(), SchedError> {
        let i = page as usize;
        let st = self.states.get_mut(i).ok_or(SchedError::InvalidPageId(page))?;
        match *st {
            PageState::PendingWrite => {
                *st = PageState::WrittenInUse { reader_count: 1 };
                self.pending_count -= 1;
                self.written_in_use_count += 1;
                Ok(())
            }
            _ => Err(SchedError::PageStateError {
                page,
                detail: "publish_in_use requires PendingWrite",
            }),
        }
    }

    pub fn abort_pending(&mut self, page: u32) -> Result<(), SchedError> {
        let i = page as usize;
        let st = self.states.get_mut(i).ok_or(SchedError::InvalidPageId(page))?;
        match *st {
            PageState::PendingWrite => {
                *st = PageState::Unallocated;
                self.next_free[i] = self.free_head;
                self.free_head = page;
                self.pending_count -= 1;
                self.free_count += 1;
                Ok(())
            }
            _ => Err(SchedError::PageStateError {
                page,
                detail: "abort requires PendingWrite",
            }),
        }
    }

    pub fn free_written_idle(&mut self, page: u32) -> Result<(), SchedError> {
        let i = page as usize;
        let st = self.states.get_mut(i).ok_or(SchedError::InvalidPageId(page))?;
        match *st {
            PageState::WrittenNotInUse => {
                *st = PageState::Unallocated;
                self.next_free[i] = self.free_head;
                self.free_head = page;
                self.written_idle_count -= 1;
                self.free_count += 1;
                Ok(())
            }
            _ => Err(SchedError::PageStateError {
                page,
                detail: "free requires WrittenNotInUse",
            }),
        }
    }

    /// Atomically retains all pages or restores prior reader counts on the first invalid page.
    pub fn retain_pages_or_rollback(&mut self, pages: &[u32]) -> Result<(), SchedError> {
        for (pos, &page) in pages.iter().enumerate() {
            let i = page as usize;
            let res = match self.states.get_mut(i) {
                Some(st) => match *st {
                    PageState::WrittenNotInUse => {
                        *st = PageState::WrittenInUse { reader_count: 1 };
                        self.written_idle_count -= 1;
                        self.written_in_use_count += 1;
                        Ok(())
                    }
                    PageState::WrittenInUse { reader_count } => match reader_count.checked_add(1) {
                        Some(next) => {
                            *st = PageState::WrittenInUse { reader_count: next };
                            Ok(())
                        }
                        None => Err(SchedError::PageStateError {
                            page,
                            detail: "reader_count overflow",
                        }),
                    },
                    PageState::Unallocated | PageState::PendingWrite => {
                        Err(SchedError::PageStateError {
                            page,
                            detail: "cannot retain unallocated or pending page",
                        })
                    }
                },
                None => Err(SchedError::InvalidPageId(page)),
            };

            if let Err(err) = res {
                for &prev in pages[..pos].iter().rev() {
                    let pi = prev as usize;
                    if let PageState::WrittenInUse { reader_count } = self.states[pi] {
                        if reader_count <= 1 {
                            self.states[pi] = PageState::WrittenNotInUse;
                            self.written_in_use_count -= 1;
                            self.written_idle_count += 1;
                        } else {
                            self.states[pi] = PageState::WrittenInUse {
                                reader_count: reader_count - 1,
                            };
                        }
                    }
                }
                return Err(err);
            }
        }
        Ok(())
    }

    pub fn release_pages(&mut self, pages: &[u32]) -> Result<(), SchedError> {
        for (pos, &page) in pages.iter().enumerate() {
            let i = page as usize;
            let res = match self.states.get_mut(i) {
                Some(st) => match *st {
                    PageState::WrittenInUse { reader_count } if reader_count > 1 => {
                        *st = PageState::WrittenInUse {
                            reader_count: reader_count - 1,
                        };
                        Ok(())
                    }
                    PageState::WrittenInUse { reader_count: 1 } => {
                        *st = PageState::WrittenNotInUse;
                        self.written_in_use_count -= 1;
                        self.written_idle_count += 1;
                        Ok(())
                    }
                    _ => Err(SchedError::PageStateError {
                        page,
                        detail: "release requires WrittenInUse",
                    }),
                },
                None => Err(SchedError::InvalidPageId(page)),
            };

            if let Err(err) = res {
                for &prev in pages[..pos].iter().rev() {
                    let pi = prev as usize;
                    match self.states[pi] {
                        PageState::WrittenNotInUse => {
                            self.states[pi] = PageState::WrittenInUse { reader_count: 1 };
                            self.written_idle_count -= 1;
                            self.written_in_use_count += 1;
                        }
                        PageState::WrittenInUse { reader_count } => {
                            self.states[pi] = PageState::WrittenInUse {
                                reader_count: reader_count + 1,
                            };
                        }
                        _ => {}
                    }
                }
                return Err(err);
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CachePriority {
    Ephemeral = 0,
    #[default]
    Normal = 1,
    SessionAffinity = 2,
    CacheControl = 3,
}

impl CachePriority {
    #[inline]
    const fn as_tier(self) -> usize {
        self as usize
    }
}

pub fn hash_session_id(session_id: &str) -> u64 {
    xxhash64(session_id.as_bytes(), 0x5345_5353_494F_4E31)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CacheMissReason {
    FullHit,
    EmptyPrompt,
    TreeEmpty,
    TokenMismatch {
        expected_token: u32,
        actual_token: u32,
    },
    MropePosMismatch {
        expected_pos: [u32; 3],
        actual_pos: [u32; 3],
    },
    MediaDigestMismatch,
    HybridGdnBoundary,
    TailUnaligned,
    EvictedOrMissingPage,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheDiffDiag {
    pub hit_tokens: usize,
    pub miss_pos: Option<usize>,
    pub miss_reason: CacheMissReason,
}

impl CacheDiffDiag {
    pub const fn cache_section(&self) -> &'static str {
        match self.miss_reason {
            CacheMissReason::FullHit => "full_hit",
            CacheMissReason::EmptyPrompt => "empty",
            CacheMissReason::TreeEmpty => "cold_tree",
            CacheMissReason::TokenMismatch { .. } => "token_divergence",
            CacheMissReason::MropePosMismatch { .. } => "mrope_position",
            CacheMissReason::MediaDigestMismatch => "media_digest",
            CacheMissReason::HybridGdnBoundary => "gdn_checkpoint",
            CacheMissReason::TailUnaligned => "unaligned_tail",
            CacheMissReason::EvictedOrMissingPage => "evicted_suffix",
        }
    }
}

#[derive(Clone, Debug)]
struct RadixNode {
    r#gen: u32,
    alive: bool,
    parent: u32,
    first_child: u32,
    prev_sibling: u32,
    next_sibling: u32,
    child_count: u32,
    ref_count: u32,
    lru_prev: u32,
    lru_next: u32,
    in_lru: bool,
    lru_tier: u8,
    priority: CachePriority,
    session_hash: Option<u64>,
    bucket_next: u32,
    next_free: u32,
    len: u16,
    num_pages: u8,
    pages: [u32; MAX_EDGE_PAGES],
    page_digests: [PrefixDigest; MAX_EDGE_PAGES],
    tokens: Vec<PrefixToken>,
    payload: RetainedPayload,
    gdn_resumable: bool,
}

impl RadixNode {
    fn empty(generation: u32, next_free: u32) -> Self {
        Self {
            r#gen: generation,
            alive: false,
            parent: INVALID_IDX,
            first_child: INVALID_IDX,
            prev_sibling: INVALID_IDX,
            next_sibling: INVALID_IDX,
            child_count: 0,
            ref_count: 0,
            lru_prev: INVALID_IDX,
            lru_next: INVALID_IDX,
            in_lru: false,
            lru_tier: 0,
            priority: CachePriority::Normal,
            session_hash: None,
            bucket_next: INVALID_IDX,
            next_free,
            len: 0,
            num_pages: 0,
            pages: [0; MAX_EDGE_PAGES],
            page_digests: [PrefixDigest::INIT; MAX_EDGE_PAGES],
            tokens: Vec::new(),
            payload: RetainedPayload::KvPagesOnly,
            gdn_resumable: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchResult {
    pub matched_tokens: usize,
    pub matched_node: NodeId,
    pub gdn_checkpoint_node: Option<NodeId>,
    pub pages: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InsertResult {
    pub node: NodeId,
    pub matched_tokens: usize,
    pub inserted_tokens: usize,
}

pub struct RadixState {
    slots: Vec<RadixNode>,
    free_head: u32,
    free_count: usize,
    buckets: Vec<u32>,
    bucket_mask: usize,
    lru_heads: [u32; NUM_PRIORITY_TIERS],
    lru_tails: [u32; NUM_PRIORITY_TIERS],
    is_hybrid: bool,
}

impl RadixState {
    pub fn new(max_nodes: usize, is_hybrid: bool) -> Result<Self, SchedError> {
        if max_nodes < 2 {
            return Err(SchedError::InvalidConfig(
                "radix capacity must be at least 2 slots".into(),
            ));
        }
        let mut slots = Vec::with_capacity(max_nodes);
        let mut root = RadixNode::empty(0, INVALID_IDX);
        root.alive = true;
        root.gdn_resumable = is_hybrid;
        slots.push(root);

        for i in 1..max_nodes {
            let nxt = if i + 1 < max_nodes {
                (i + 1) as u32
            } else {
                INVALID_IDX
            };
            slots.push(RadixNode::empty(0, nxt));
        }

        let bucket_cap = (max_nodes * 2).next_power_of_two();
        Ok(Self {
            slots,
            free_head: 1,
            free_count: max_nodes - 1,
            buckets: vec![INVALID_IDX; bucket_cap],
            bucket_mask: bucket_cap - 1,
            lru_heads: [INVALID_IDX; NUM_PRIORITY_TIERS],
            lru_tails: [INVALID_IDX; NUM_PRIORITY_TIERS],
            is_hybrid,
        })
    }

    pub const fn root_id(&self) -> NodeId {
        NodeId::new(0, 0)
    }

    pub fn active_nodes(&self) -> usize {
        self.slots.len() - self.free_count
    }

    pub fn is_node_alive(&self, id: NodeId) -> bool {
        self.slots
            .get(id.index as usize)
            .is_some_and(|n| n.alive && n.r#gen == id.r#gen)
    }

    pub fn node_ref_count(&self, id: NodeId) -> Result<u32, SchedError> {
        let idx = self.resolve_idx(id)?;
        Ok(self.slots[idx].ref_count)
    }

    pub fn node_len(&self, id: NodeId) -> Result<usize, SchedError> {
        let idx = self.resolve_idx(id)?;
        Ok(self.slots[idx].len as usize)
    }

    pub fn node_payload(&self, id: NodeId) -> Result<RetainedPayload, SchedError> {
        let idx = self.resolve_idx(id)?;
        Ok(self.slots[idx].payload)
    }

    pub fn total_cached_pages(&self) -> usize {
        let mut sum = 0usize;
        for n in &self.slots {
            if n.alive {
                sum += n.num_pages as usize;
                if matches!(n.payload, RetainedPayload::HybridCheckpoint { tail_page: Some(_), .. })
                {
                    sum += 1;
                }
            }
        }
        sum
    }

    /// Longest token depth from root among live non-ephemeral nodes.
    pub fn max_cached_prefix_tokens(&self) -> usize {
        let mut max_depth = 0usize;
        for idx in 1..self.slots.len() {
            let n = &self.slots[idx];
            if !n.alive || n.priority == CachePriority::Ephemeral || n.child_count > 0 {
                continue;
            }
            let mut depth = 0usize;
            let mut cur = idx as u32;
            while cur != 0 && cur != INVALID_IDX {
                let node = &self.slots[cur as usize];
                depth += node.len as usize;
                cur = node.parent;
            }
            if depth > max_depth {
                max_depth = depth;
            }
        }
        max_depth
    }

    pub fn lru_evictable_order(&self) -> Vec<NodeId> {
        let mut out = Vec::new();
        for tier in 0..NUM_PRIORITY_TIERS {
            let mut cur = self.lru_heads[tier];
            while cur != INVALID_IDX {
                let n = &self.slots[cur as usize];
                out.push(NodeId::new(cur, n.r#gen));
                cur = n.lru_next;
            }
        }
        out
    }

    pub fn node_priority(&self, id: NodeId) -> Result<CachePriority, SchedError> {
        let idx = self.resolve_idx(id)?;
        Ok(self.slots[idx].priority)
    }

    pub fn set_node_priority(
        &mut self,
        id: NodeId,
        priority: CachePriority,
        session_id: Option<&str>,
    ) -> Result<(), SchedError> {
        let idx = self.resolve_idx(id)?;
        if idx == 0 {
            return Ok(());
        }
        let was_in_lru = self.slots[idx].in_lru;
        if was_in_lru {
            self.lru_unlink(idx as u32);
        }
        self.slots[idx].priority = priority;
        if let Some(sid) = session_id {
            self.slots[idx].session_hash = Some(hash_session_id(sid));
        }
        if was_in_lru {
            self.lru_push_tail(idx as u32);
        }
        Ok(())
    }

    #[inline]
    fn bucket_slot(&self, parent: u32, digest: PrefixDigest) -> usize {
        let h = PrefixDigest::mix64(digest.0[0] ^ ((parent as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
            ^ digest.0[1].rotate_left(17);
        (h as usize) & self.bucket_mask
    }

    fn bucket_insert(&mut self, idx: u32) {
        let parent = self.slots[idx as usize].parent;
        let digest = self.slots[idx as usize].page_digests[0];
        let b = self.bucket_slot(parent, digest);
        self.slots[idx as usize].bucket_next = self.buckets[b];
        self.buckets[b] = idx;
    }

    fn bucket_remove(&mut self, idx: u32) {
        let parent = self.slots[idx as usize].parent;
        let digest = self.slots[idx as usize].page_digests[0];
        let b = self.bucket_slot(parent, digest);
        let mut cur = self.buckets[b];
        let mut prev = INVALID_IDX;
        while cur != INVALID_IDX {
            let nxt = self.slots[cur as usize].bucket_next;
            if cur == idx {
                if prev == INVALID_IDX {
                    self.buckets[b] = nxt;
                } else {
                    self.slots[prev as usize].bucket_next = nxt;
                }
                self.slots[idx as usize].bucket_next = INVALID_IDX;
                return;
            }
            prev = cur;
            cur = nxt;
        }
    }

    fn bucket_find(&self, parent: u32, page_tokens: &[PrefixToken], digest: PrefixDigest) -> Option<u32> {
        let b = self.bucket_slot(parent, digest);
        let mut cur = self.buckets[b];
        let page_len = KV_PAGE_TOKENS as usize;
        while cur != INVALID_IDX {
            let n = &self.slots[cur as usize];
            if n.alive
                && n.parent == parent
                && n.page_digests[0] == digest
                && n.tokens.len() >= page_len
                && n.tokens[..page_len] == page_tokens[..page_len]
            {
                return Some(cur);
            }
            cur = n.bucket_next;
        }
        None
    }

    fn lru_unlink(&mut self, idx: u32) {
        let i = idx as usize;
        if !self.slots[i].in_lru {
            return;
        }
        let tier = self.slots[i].lru_tier as usize;
        let prev = self.slots[i].lru_prev;
        let next = self.slots[i].lru_next;
        if prev != INVALID_IDX {
            self.slots[prev as usize].lru_next = next;
        } else {
            self.lru_heads[tier] = next;
        }
        if next != INVALID_IDX {
            self.slots[next as usize].lru_prev = prev;
        } else {
            self.lru_tails[tier] = prev;
        }
        self.slots[i].lru_prev = INVALID_IDX;
        self.slots[i].lru_next = INVALID_IDX;
        self.slots[i].in_lru = false;
    }

    fn lru_push_tail(&mut self, idx: u32) {
        if idx == 0 {
            return;
        }
        self.lru_unlink(idx);
        let i = idx as usize;
        let tier = self.slots[i].priority.as_tier();
        self.slots[i].lru_tier = tier as u8;
        self.slots[i].lru_prev = self.lru_tails[tier];
        self.slots[i].lru_next = INVALID_IDX;
        self.slots[i].in_lru = true;
        if self.lru_tails[tier] != INVALID_IDX {
            self.slots[self.lru_tails[tier] as usize].lru_next = idx;
        } else {
            self.lru_heads[tier] = idx;
        }
        self.lru_tails[tier] = idx;
    }

    fn lru_push_head(&mut self, idx: u32) {
        if idx == 0 {
            return;
        }
        self.lru_unlink(idx);
        let i = idx as usize;
        let tier = self.slots[i].priority.as_tier();
        self.slots[i].lru_tier = tier as u8;
        self.slots[i].lru_prev = INVALID_IDX;
        self.slots[i].lru_next = self.lru_heads[tier];
        self.slots[i].in_lru = true;
        if self.lru_heads[tier] != INVALID_IDX {
            self.slots[self.lru_heads[tier] as usize].lru_prev = idx;
        } else {
            self.lru_tails[tier] = idx;
        }
        self.lru_heads[tier] = idx;
    }

    fn link_child(&mut self, parent: u32, child: u32) {
        let old_first = self.slots[parent as usize].first_child;
        self.slots[child as usize].parent = parent;
        self.slots[child as usize].prev_sibling = INVALID_IDX;
        self.slots[child as usize].next_sibling = old_first;
        if old_first != INVALID_IDX {
            self.slots[old_first as usize].prev_sibling = child;
        }
        self.slots[parent as usize].first_child = child;
        self.slots[parent as usize].child_count += 1;
        self.lru_unlink(parent);
    }

    fn unlink_child(&mut self, parent: u32, child: u32) {
        let prev = self.slots[child as usize].prev_sibling;
        let next = self.slots[child as usize].next_sibling;
        if prev != INVALID_IDX {
            self.slots[prev as usize].next_sibling = next;
        } else {
            self.slots[parent as usize].first_child = next;
        }
        if next != INVALID_IDX {
            self.slots[next as usize].prev_sibling = prev;
        }
        self.slots[child as usize].prev_sibling = INVALID_IDX;
        self.slots[child as usize].next_sibling = INVALID_IDX;
        self.slots[parent as usize].child_count -= 1;
    }

    fn replace_child(&mut self, parent: u32, old_child: u32, new_child: u32) {
        let prev = self.slots[old_child as usize].prev_sibling;
        let next = self.slots[old_child as usize].next_sibling;
        self.slots[new_child as usize].parent = parent;
        self.slots[new_child as usize].prev_sibling = prev;
        self.slots[new_child as usize].next_sibling = next;
        if prev != INVALID_IDX {
            self.slots[prev as usize].next_sibling = new_child;
        } else {
            self.slots[parent as usize].first_child = new_child;
        }
        if next != INVALID_IDX {
            self.slots[next as usize].prev_sibling = new_child;
        }
        self.slots[old_child as usize].prev_sibling = INVALID_IDX;
        self.slots[old_child as usize].next_sibling = INVALID_IDX;
    }

    fn alloc_slot(&mut self) -> Result<u32, SchedError> {
        if self.free_head == INVALID_IDX {
            return Err(SchedError::OutOfArenaNodes(self.slots.len()));
        }
        let idx = self.free_head;
        let i = idx as usize;
        self.free_head = self.slots[i].next_free;
        self.free_count -= 1;
        let generation = self.slots[i].r#gen;
        let mut node = RadixNode::empty(generation, INVALID_IDX);
        node.alive = true;
        self.slots[i] = node;
        Ok(idx)
    }

    fn free_slot(&mut self, idx: u32) {
        self.lru_unlink(idx);
        let i = idx as usize;
        let next_gen = self.slots[i].r#gen.wrapping_add(1);
        self.slots[i] = RadixNode::empty(next_gen, self.free_head);
        self.free_head = idx;
        self.free_count += 1;
    }

    fn resolve_idx(&self, id: NodeId) -> Result<usize, SchedError> {
        let i = id.index as usize;
        let node = self.slots.get(i).ok_or(SchedError::InvalidNodeId {
            index: id.index,
            generation: id.r#gen,
        })?;
        if node.alive && node.r#gen == id.r#gen {
            Ok(i)
        } else {
            Err(SchedError::InvalidNodeId {
                index: id.index,
                generation: id.r#gen,
            })
        }
    }

    /// Splits an edge at a KV-page-aligned offset, returning the new parent `NodeId` while
    /// keeping `id` valid on the suffix segment.
    pub fn split_at(&mut self, id: NodeId, offset: usize) -> Result<NodeId, SchedError> {
        let idx = self.resolve_idx(id)?;
        if idx == 0 {
            return Err(SchedError::InvalidConfig("cannot split radix root".into()));
        }
        let page_toks = KV_PAGE_TOKENS as usize;
        if offset == 0 || !offset.is_multiple_of(page_toks) {
            return Err(SchedError::UnalignedSplit {
                offset,
                page_tokens: KV_PAGE_TOKENS,
            });
        }
        let node_len = self.slots[idx].len as usize;
        if offset >= node_len {
            return Err(SchedError::InvalidConfig(format!(
                "split offset {offset} >= node len {node_len}"
            )));
        }
        let mid = self.split_at_internal(idx as u32, offset)?;
        Ok(NodeId::new(mid, self.slots[mid as usize].r#gen))
    }

    fn split_at_internal(&mut self, node_idx: u32, offset: usize) -> Result<u32, SchedError> {
        let mid_idx = self.alloc_slot()?;
        let split_pages = offset / (KV_PAGE_TOKENS as usize);
        let ni = node_idx as usize;
        let mi = mid_idx as usize;
        let old_parent = self.slots[ni].parent;
        let total_pages = self.slots[ni].num_pages as usize;
        let rem_pages = total_pages - split_pages;

        self.bucket_remove(node_idx);
        self.replace_child(old_parent, node_idx, mid_idx);

        let prefix_tokens = self.slots[ni].tokens[..offset].to_vec();
        let suffix_tokens = self.slots[ni].tokens.split_off(offset);
        self.slots[ni].tokens = suffix_tokens;
        self.slots[mi].tokens = prefix_tokens;

        for p in 0..split_pages {
            self.slots[mi].pages[p] = self.slots[ni].pages[p];
            self.slots[mi].page_digests[p] = self.slots[ni].page_digests[p];
        }
        for p in 0..rem_pages {
            self.slots[ni].pages[p] = self.slots[ni].pages[split_pages + p];
            self.slots[ni].page_digests[p] = self.slots[ni].page_digests[split_pages + p];
        }
        self.slots[mi].len = offset as u16;
        self.slots[mi].num_pages = split_pages as u8;
        self.slots[mi].payload = RetainedPayload::KvPagesOnly;
        self.slots[mi].gdn_resumable = false;
        self.slots[mi].priority = self.slots[ni].priority;
        self.slots[mi].session_hash = self.slots[ni].session_hash;

        self.slots[ni].len = (rem_pages * KV_PAGE_TOKENS as usize) as u16;
        self.slots[ni].num_pages = rem_pages as u8;

        self.link_child(mid_idx, node_idx);
        self.bucket_insert(mid_idx);
        self.bucket_insert(node_idx);
        Ok(mid_idx)
    }

    fn try_merge_upward(&mut self, mut idx: u32) {
        while idx != 0 {
            let i = idx as usize;
            if !self.slots[i].alive
                || self.slots[i].ref_count != 0
                || self.slots[i].child_count != 1
                || self.slots[i].gdn_resumable
            {
                break;
            }
            let child = self.slots[i].first_child;
            let ci = child as usize;
            if self.slots[i].priority != self.slots[ci].priority
                || self.slots[i].session_hash != self.slots[ci].session_hash
            {
                break;
            }
            let combined_len = self.slots[i].len as usize + self.slots[ci].len as usize;
            if combined_len > EDGE_CAP_TOKENS {
                break;
            }
            let gp = self.slots[i].parent;
            let p_pages = self.slots[i].num_pages as usize;
            let c_pages = self.slots[ci].num_pages as usize;

            self.bucket_remove(idx);
            self.bucket_remove(child);

            let mut merged_tokens =
                Vec::with_capacity(self.slots[i].tokens.len() + self.slots[ci].tokens.len());
            merged_tokens.extend_from_slice(&self.slots[i].tokens);
            merged_tokens.extend_from_slice(&self.slots[ci].tokens);
            self.slots[ci].tokens = merged_tokens;

            for p in (0..c_pages).rev() {
                self.slots[ci].pages[p_pages + p] = self.slots[ci].pages[p];
                self.slots[ci].page_digests[p_pages + p] = self.slots[ci].page_digests[p];
            }
            for p in 0..p_pages {
                self.slots[ci].pages[p] = self.slots[i].pages[p];
                self.slots[ci].page_digests[p] = self.slots[i].page_digests[p];
            }
            self.slots[ci].len = combined_len as u16;
            self.slots[ci].num_pages = (p_pages + c_pages) as u8;

            self.replace_child(gp, idx, child);
            self.bucket_insert(child);
            self.free_slot(idx);
            idx = gp;
        }
    }

    pub fn peek_prefix(&self, tokens: &[PrefixToken]) -> MatchResult {
        let page_toks = KV_PAGE_TOKENS as usize;
        let query_pages = tokens.len() / page_toks;
        let mut cur = 0u32;
        let mut page_cursor = 0usize;
        let mut pages = Vec::new();
        let mut deepest_gdn: Option<(usize, NodeId, usize)> = None;

        while page_cursor < query_pages {
            let p_slice = &tokens[page_cursor * page_toks..(page_cursor + 1) * page_toks];
            let d0 = PrefixDigest::from_tokens(p_slice);
            let Some(child) = self.bucket_find(cur, p_slice, d0) else {
                break;
            };
            let cn = &self.slots[child as usize];
            let mut matched_edge_pages = 1usize;
            pages.push(cn.pages[0]);

            while matched_edge_pages < cn.num_pages as usize
                && page_cursor + matched_edge_pages < query_pages
            {
                let off = matched_edge_pages * page_toks;
                let q_off = (page_cursor + matched_edge_pages) * page_toks;
                if cn.tokens[off..off + page_toks] == tokens[q_off..q_off + page_toks] {
                    pages.push(cn.pages[matched_edge_pages]);
                    matched_edge_pages += 1;
                } else {
                    break;
                }
            }

            page_cursor += matched_edge_pages;
            if matched_edge_pages == cn.num_pages as usize {
                cur = child;
                if cn.gdn_resumable {
                    deepest_gdn = Some((
                        page_cursor * page_toks,
                        NodeId::new(child, cn.r#gen),
                        pages.len(),
                    ));
                }
            } else {
                break;
            }
        }

        if self.is_hybrid {
            if let Some((tok_len, gdn_node, pg_len)) = deepest_gdn {
                pages.truncate(pg_len);
                return MatchResult {
                    matched_tokens: tok_len,
                    matched_node: gdn_node,
                    gdn_checkpoint_node: Some(gdn_node),
                    pages,
                };
            }
            return MatchResult {
                matched_tokens: 0,
                matched_node: self.root_id(),
                gdn_checkpoint_node: None,
                pages: Vec::new(),
            };
        }

        let matched_node = NodeId::new(cur, self.slots[cur as usize].r#gen);
        let gdn_checkpoint_node = deepest_gdn.map(|(_, nid, _)| nid);
        MatchResult {
            matched_tokens: page_cursor * page_toks,
            matched_node,
            gdn_checkpoint_node,
            pages,
        }
    }

    pub fn match_prefix(&mut self, tokens: &[PrefixToken]) -> MatchResult {
        self.match_with_session(tokens, None)
    }

    pub fn match_with_session(
        &mut self,
        tokens: &[PrefixToken],
        session_id: Option<&str>,
    ) -> MatchResult {
        let res = self.peek_prefix(tokens);
        let idx = res.matched_node.index as usize;
        if idx != 0 && self.slots[idx].alive {
            if let Some(sid) = session_id {
                let s_hash = hash_session_id(sid);
                if self.slots[idx].session_hash == Some(s_hash)
                    && self.slots[idx].priority < CachePriority::SessionAffinity
                {
                    self.slots[idx].priority = CachePriority::SessionAffinity;
                } else if self.slots[idx].session_hash.is_none() {
                    self.slots[idx].session_hash = Some(s_hash);
                    if self.slots[idx].priority < CachePriority::SessionAffinity {
                        self.slots[idx].priority = CachePriority::SessionAffinity;
                    }
                }
            }
            if self.slots[idx].ref_count == 0 && self.slots[idx].child_count == 0 {
                self.lru_push_tail(res.matched_node.index);
            }
        }
        res
    }

    /// Diagnoses the exact first diverging token position and reason against the radix tree.
    pub fn diagnose_prefix(&self, tokens: &[PrefixToken]) -> CacheDiffDiag {
        if tokens.is_empty() {
            return CacheDiffDiag {
                hit_tokens: 0,
                miss_pos: Some(0),
                miss_reason: CacheMissReason::EmptyPrompt,
            };
        }
        if self.slots[0].first_child == INVALID_IDX {
            return CacheDiffDiag {
                hit_tokens: 0,
                miss_pos: Some(0),
                miss_reason: CacheMissReason::TreeEmpty,
            };
        }

        let page_toks = KV_PAGE_TOKENS as usize;
        let query_pages = tokens.len() / page_toks;
        let mut cur = 0u32;
        let mut page_cursor = 0usize;
        let mut deepest_gdn: Option<usize> = None;

        while page_cursor < query_pages {
            let p_slice = &tokens[page_cursor * page_toks..(page_cursor + 1) * page_toks];
            let d0 = PrefixDigest::from_tokens(p_slice);
            let Some(child) = self.bucket_find(cur, p_slice, d0) else {
                let base_pos = page_cursor * page_toks;
                let (rel_off, reason) =
                    self.classify_child_divergence(cur, &tokens[base_pos..]);
                return CacheDiffDiag {
                    hit_tokens: if self.is_hybrid {
                        deepest_gdn.unwrap_or(0)
                    } else {
                        base_pos
                    },
                    miss_pos: Some(base_pos + rel_off),
                    miss_reason: reason,
                };
            };
            let cn = &self.slots[child as usize];
            let mut matched_edge_pages = 1usize;
            while matched_edge_pages < cn.num_pages as usize
                && page_cursor + matched_edge_pages < query_pages
            {
                let off = matched_edge_pages * page_toks;
                let q_off = (page_cursor + matched_edge_pages) * page_toks;
                if cn.tokens[off..off + page_toks] == tokens[q_off..q_off + page_toks] {
                    matched_edge_pages += 1;
                } else {
                    let (rel_off, reason) = first_token_diff(
                        &cn.tokens[off..off + page_toks],
                        &tokens[q_off..q_off + page_toks],
                    );
                    return CacheDiffDiag {
                        hit_tokens: if self.is_hybrid {
                            deepest_gdn.unwrap_or(0)
                        } else {
                            q_off
                        },
                        miss_pos: Some(q_off + rel_off),
                        miss_reason: reason,
                    };
                }
            }

            page_cursor += matched_edge_pages;
            if matched_edge_pages == cn.num_pages as usize {
                cur = child;
                if cn.gdn_resumable {
                    deepest_gdn = Some(page_cursor * page_toks);
                }
            } else {
                break;
            }
        }

        let aligned_hits = page_cursor * page_toks;
        if self.is_hybrid {
            let gdn_hits = deepest_gdn.unwrap_or(0);
            if gdn_hits < aligned_hits || aligned_hits < tokens.len() {
                return CacheDiffDiag {
                    hit_tokens: gdn_hits,
                    miss_pos: Some(gdn_hits),
                    miss_reason: CacheMissReason::HybridGdnBoundary,
                };
            }
        }

        if aligned_hits == tokens.len() {
            CacheDiffDiag {
                hit_tokens: aligned_hits,
                miss_pos: None,
                miss_reason: CacheMissReason::FullHit,
            }
        } else {
            CacheDiffDiag {
                hit_tokens: aligned_hits,
                miss_pos: Some(aligned_hits),
                miss_reason: CacheMissReason::TailUnaligned,
            }
        }
    }

    pub fn diagnose_text_prefix(&self, token_ids: &[u32]) -> CacheDiffDiag {
        let wrapped: Vec<PrefixToken> = token_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| PrefixToken::text(id, i as u32))
            .collect();
        self.diagnose_prefix(&wrapped)
    }

    fn classify_child_divergence(
        &self,
        parent: u32,
        rem_query: &[PrefixToken],
    ) -> (usize, CacheMissReason) {
        let mut child = self.slots[parent as usize].first_child;
        if child == INVALID_IDX {
            return (0, CacheMissReason::EvictedOrMissingPage);
        }
        let mut best_match_len = 0usize;
        let mut best_diff: Option<(usize, CacheMissReason)> = None;
        while child != INVALID_IDX {
            let cn = &self.slots[child as usize];
            let (pos, reason) = first_token_diff(&cn.tokens, rem_query);
            if best_diff.is_none() || pos > best_match_len {
                best_match_len = pos;
                best_diff = Some((pos, reason));
            }
            child = cn.next_sibling;
        }
        best_diff.unwrap_or((0, CacheMissReason::EvictedOrMissingPage))
    }

    pub fn match_text_tokens(&mut self, token_ids: &[u32]) -> MatchResult {
        let wrapped: Vec<PrefixToken> = token_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| PrefixToken::text(id, i as u32))
            .collect();
        self.match_prefix(&wrapped)
    }

    pub fn insert_text_tokens(
        &mut self,
        pool: &mut PhysicalPagePool,
        token_ids: &[u32],
        payload: RetainedPayload,
        pin_leaf: bool,
    ) -> Result<InsertResult, SchedError> {
        self.insert_text_with_priority(
            pool,
            token_ids,
            payload,
            pin_leaf,
            CachePriority::Normal,
            None,
        )
    }

    pub fn insert_text_with_priority(
        &mut self,
        pool: &mut PhysicalPagePool,
        token_ids: &[u32],
        payload: RetainedPayload,
        pin_leaf: bool,
        priority: CachePriority,
        session_id: Option<&str>,
    ) -> Result<InsertResult, SchedError> {
        let wrapped: Vec<PrefixToken> = token_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| PrefixToken::text(id, i as u32))
            .collect();
        self.insert_with_priority(pool, &wrapped, payload, pin_leaf, priority, session_id)
    }

    pub fn insert(
        &mut self,
        pool: &mut PhysicalPagePool,
        tokens: &[PrefixToken],
        payload: RetainedPayload,
        pin_leaf: bool,
    ) -> Result<InsertResult, SchedError> {
        self.insert_with_priority(
            pool,
            tokens,
            payload,
            pin_leaf,
            CachePriority::Normal,
            None,
        )
    }

    pub fn insert_with_priority(
        &mut self,
        pool: &mut PhysicalPagePool,
        tokens: &[PrefixToken],
        payload: RetainedPayload,
        pin_leaf: bool,
        priority: CachePriority,
        session_id: Option<&str>,
    ) -> Result<InsertResult, SchedError> {
        let page_toks = KV_PAGE_TOKENS as usize;
        let total_pages = tokens.len() / page_toks;
        if total_pages == 0 {
            if matches!(payload, RetainedPayload::HybridCheckpoint { .. }) {
                return Err(SchedError::InvalidConfig(
                    "hybrid checkpoint requires at least one full KV page".into(),
                ));
            }
            return Ok(InsertResult {
                node: self.root_id(),
                matched_tokens: 0,
                inserted_tokens: 0,
            });
        }

        if let RetainedPayload::HybridCheckpoint {
            tail_page: Some(tp),
            ..
        } = payload
        {
            let st = pool.state(tp)?;
            if st != PageState::WrittenNotInUse {
                return Err(SchedError::PageStateError {
                    page: tp,
                    detail: "checkpoint tail_page must be WrittenNotInUse",
                });
            }
        }

        let mut cur = 0u32;
        let mut page_cursor = 0usize;
        while page_cursor < total_pages {
            let p_slice = &tokens[page_cursor * page_toks..(page_cursor + 1) * page_toks];
            let d0 = PrefixDigest::from_tokens(p_slice);
            let Some(child) = self.bucket_find(cur, p_slice, d0) else {
                break;
            };
            let child_pages = self.slots[child as usize].num_pages as usize;
            let mut matched_edge_pages = 1usize;
            while matched_edge_pages < child_pages
                && page_cursor + matched_edge_pages < total_pages
            {
                let off = matched_edge_pages * page_toks;
                let q_off = (page_cursor + matched_edge_pages) * page_toks;
                if self.slots[child as usize].tokens[off..off + page_toks]
                    == tokens[q_off..q_off + page_toks]
                {
                    matched_edge_pages += 1;
                } else {
                    break;
                }
            }

            if matched_edge_pages == child_pages {
                cur = child;
                page_cursor += child_pages;
            } else {
                if self.free_count < 1 {
                    return Err(SchedError::OutOfArenaNodes(self.slots.len()));
                }
                let mid = self.split_at_internal(child, matched_edge_pages * page_toks)?;
                cur = mid;
                page_cursor += matched_edge_pages;
                break;
            }
        }

        let matched_tokens = page_cursor * page_toks;
        let rem_pages = total_pages - page_cursor;

        if rem_pages == 0 {
            let cur_id = NodeId::new(cur, self.slots[cur as usize].r#gen);
            self.update_existing_payload(pool, cur as usize, payload)?;
            if cur != 0 {
                let cur_i = cur as usize;
                if priority > self.slots[cur_i].priority {
                    self.slots[cur_i].priority = priority;
                }
                if let Some(sid) = session_id {
                    self.slots[cur_i].session_hash = Some(hash_session_id(sid));
                }
            }
            if pin_leaf {
                self.pin(pool, cur_id)?;
            } else if cur != 0
                && self.slots[cur as usize].ref_count == 0
                && self.slots[cur as usize].child_count == 0
            {
                self.lru_push_tail(cur);
            }
            return Ok(InsertResult {
                node: cur_id,
                matched_tokens,
                inserted_tokens: 0,
            });
        }

        let needed_nodes = rem_pages.div_ceil(MAX_EDGE_PAGES);
        if self.free_count < needed_nodes {
            return Err(SchedError::OutOfArenaNodes(self.slots.len()));
        }

        let mut allocated_pages = Vec::with_capacity(rem_pages);
        for _ in 0..rem_pages {
            match pool.alloc_pending() {
                Ok(pg) => {
                    if let Err(err) = pool.publish_written(pg) {
                        for p in allocated_pages {
                            let _ = pool.free_written_idle(p); // ignore: rollback best-effort
                        }
                        let _ = pool.abort_pending(pg); // ignore: rollback best-effort
                        return Err(err);
                    }
                    allocated_pages.push(pg);
                }
                Err(err) => {
                    for p in allocated_pages {
                        let _ = pool.free_written_idle(p); // ignore: rollback best-effort
                    }
                    return Err(err);
                }
            }
        }

        let mut parent = cur;
        let mut pg_off = 0usize;
        let mut last_idx = cur;
        let session_hash = session_id.map(hash_session_id);
        while pg_off < rem_pages {
            let chunk_pages = (rem_pages - pg_off).min(MAX_EDGE_PAGES);
            let chunk_toks = chunk_pages * page_toks;
            let tok_start = (page_cursor + pg_off) * page_toks;
            let node_idx = self.alloc_slot()?;
            let ni = node_idx as usize;

            self.slots[ni].tokens = tokens[tok_start..tok_start + chunk_toks].to_vec();
            self.slots[ni].len = chunk_toks as u16;
            self.slots[ni].num_pages = chunk_pages as u8;
            self.slots[ni].priority = priority;
            self.slots[ni].session_hash = session_hash;
            for p in 0..chunk_pages {
                self.slots[ni].pages[p] = allocated_pages[pg_off + p];
                let ps = tok_start + p * page_toks;
                self.slots[ni].page_digests[p] = PrefixDigest::from_tokens(&tokens[ps..ps + page_toks]);
            }
            if pg_off + chunk_pages == rem_pages {
                self.slots[ni].payload = payload;
                self.slots[ni].gdn_resumable =
                    matches!(payload, RetainedPayload::HybridCheckpoint { .. });
            }

            self.link_child(parent, node_idx);
            self.bucket_insert(node_idx);
            parent = node_idx;
            last_idx = node_idx;
            pg_off += chunk_pages;
        }

        let leaf_id = NodeId::new(last_idx, self.slots[last_idx as usize].r#gen);
        if pin_leaf {
            self.pin(pool, leaf_id)?;
        } else {
            self.lru_push_tail(last_idx);
        }

        Ok(InsertResult {
            node: leaf_id,
            matched_tokens,
            inserted_tokens: rem_pages * page_toks,
        })
    }

    fn update_existing_payload(
        &mut self,
        pool: &mut PhysicalPagePool,
        idx: usize,
        payload: RetainedPayload,
    ) -> Result<(), SchedError> {
        if let RetainedPayload::HybridCheckpoint { .. } = payload {
            if let RetainedPayload::HybridCheckpoint {
                tail_page: Some(old_tp),
                ..
            } = self.slots[idx].payload
            {
                let new_tp = match payload {
                    RetainedPayload::HybridCheckpoint { tail_page, .. } => tail_page,
                    _ => None,
                };
                if new_tp != Some(old_tp) {
                    if self.slots[idx].ref_count > 0 {
                        return Err(SchedError::PageStateError {
                            page: old_tp,
                            detail: "cannot replace tail_page on pinned checkpoint",
                        });
                    }
                    pool.free_written_idle(old_tp)?;
                }
            }
            self.slots[idx].payload = payload;
            self.slots[idx].gdn_resumable = true;
        }
        Ok(())
    }

    fn collect_path_pages(&self, idx: usize) -> Vec<u32> {
        let mut pages = Vec::new();
        if let RetainedPayload::HybridCheckpoint {
            tail_page: Some(tp),
            ..
        } = self.slots[idx].payload
        {
            pages.push(tp);
        }
        let mut cur = idx as u32;
        while cur != 0 && cur != INVALID_IDX {
            let n = &self.slots[cur as usize];
            pages.extend_from_slice(&n.pages[..n.num_pages as usize]);
            cur = n.parent;
        }
        pages
    }

    /// Zero-copy CoW radix fork: retains all path pages for a new concurrent reader.
    pub fn fork_node(&mut self, pool: &mut PhysicalPagePool, id: NodeId) -> Result<NodeId, SchedError> {
        self.pin(pool, id)?;
        Ok(id)
    }

    pub fn node_pages(&self, id: NodeId) -> Result<Vec<u32>, SchedError> {
        let idx = self.resolve_idx(id)?;
        let mut segs = Vec::new();
        let mut cur = idx as u32;
        while cur != 0 && cur != INVALID_IDX {
            let n = &self.slots[cur as usize];
            segs.push(&n.pages[..n.num_pages as usize]);
            cur = n.parent;
        }
        let mut out = Vec::new();
        for seg in segs.into_iter().rev() {
            out.extend_from_slice(seg);
        }
        Ok(out)
    }

    pub fn pin(&mut self, pool: &mut PhysicalPagePool, id: NodeId) -> Result<(), SchedError> {
        let idx = self.resolve_idx(id)?;
        if idx == 0 {
            return Ok(());
        }
        let pages = self.collect_path_pages(idx);
        pool.retain_pages_or_rollback(&pages)?;
        self.slots[idx].ref_count = self.slots[idx].ref_count.saturating_add(1);
        self.lru_unlink(idx as u32);
        Ok(())
    }

    pub fn unpin(&mut self, pool: &mut PhysicalPagePool, id: NodeId) -> Result<(), SchedError> {
        let idx = self.resolve_idx(id)?;
        if idx == 0 {
            return Ok(());
        }
        if self.slots[idx].ref_count == 0 {
            return Err(SchedError::InvalidConfig(format!(
                "unpin on zero ref_count node {}",
                id.index
            )));
        }
        let pages = self.collect_path_pages(idx);
        pool.release_pages(&pages)?;
        self.slots[idx].ref_count -= 1;
        if self.slots[idx].ref_count == 0 {
            if self.slots[idx].child_count == 0 {
                self.lru_push_tail(idx as u32);
            } else if self.slots[idx].child_count == 1 {
                self.try_merge_upward(idx as u32);
            } else {
                let parent = self.slots[idx].parent;
                if parent != 0 && self.slots[parent as usize].child_count == 1 {
                    self.try_merge_upward(parent);
                }
            }
        }
        Ok(())
    }

    pub fn evict_pages(
        &mut self,
        pool: &mut PhysicalPagePool,
        target_pages: usize,
    ) -> Result<usize, SchedError> {
        self.evict_pages_up_to_priority(pool, target_pages, CachePriority::CacheControl)
    }

    pub fn evict_pages_up_to_priority(
        &mut self,
        pool: &mut PhysicalPagePool,
        target_pages: usize,
        max_priority: CachePriority,
    ) -> Result<usize, SchedError> {
        let mut evicted = 0usize;
        for tier in 0..=max_priority.as_tier() {
            while evicted < target_pages && self.lru_heads[tier] != INVALID_IDX {
                let victim = self.lru_heads[tier];
                self.lru_unlink(victim);
                let vi = victim as usize;
                let parent = self.slots[vi].parent;
                let num_pages = self.slots[vi].num_pages as usize;
                let victim_pages = self.slots[vi].pages;
                let tail_page = match self.slots[vi].payload {
                    RetainedPayload::HybridCheckpoint { tail_page, .. } => tail_page,
                    RetainedPayload::KvPagesOnly => None,
                };

                for &pg in &victim_pages[..num_pages] {
                    pool.free_written_idle(pg)?;
                    evicted += 1;
                }
                if let Some(tp) = tail_page {
                    pool.free_written_idle(tp)?;
                    evicted += 1;
                }

                self.bucket_remove(victim);
                self.unlink_child(parent, victim);
                self.free_slot(victim);

                if parent != 0 {
                    let pi = parent as usize;
                    if self.slots[pi].child_count == 0 && self.slots[pi].ref_count == 0 {
                        // Parent's last remaining child was just evicted, so parent stays oldest in its tier.
                        self.lru_push_head(parent);
                    } else if self.slots[pi].child_count == 1 && self.slots[pi].ref_count == 0 {
                        self.try_merge_upward(parent);
                    }
                }
            }
        }
        Ok(evicted)
    }

    /// Truncates an unpinned exclusive leaf back to `keep_tokens` (aligned down to `KV_PAGE_TOKENS`),
    /// freeing uncomputed suffix pages while retaining computed prefix pages in LRU order.
    pub fn truncate_leaf_to_tokens(
        &mut self,
        pool: &mut PhysicalPagePool,
        id: NodeId,
        keep_tokens: usize,
    ) -> Result<usize, SchedError> {
        let idx = self.resolve_idx(id)?;
        if idx == 0 {
            return Ok(0);
        }
        let page_toks = KV_PAGE_TOKENS as usize;
        let target = (keep_tokens / page_toks) * page_toks;
        let mut cur_end = 0usize;
        let mut walk = idx as u32;
        while walk != 0 && walk != INVALID_IDX {
            let n = &self.slots[walk as usize];
            cur_end += n.len as usize;
            walk = n.parent;
        }
        if cur_end <= target {
            if self.slots[idx].child_count == 0 && self.slots[idx].ref_count == 0 {
                self.lru_push_tail(idx as u32);
            }
            return Ok(cur_end);
        }

        let mut cur = idx as u32;
        while cur != 0 && cur_end > target {
            let ci = cur as usize;
            if self.slots[ci].ref_count > 0 || self.slots[ci].child_count > 0 {
                return Ok(cur_end);
            }
            let node_len = self.slots[ci].len as usize;
            let node_start = cur_end - node_len;
            let parent = self.slots[ci].parent;

            if node_start >= target {
                self.lru_unlink(cur);
                let num_pages = self.slots[ci].num_pages as usize;
                let pages = self.slots[ci].pages;
                let tail_page = match self.slots[ci].payload {
                    RetainedPayload::HybridCheckpoint { tail_page, .. } => tail_page,
                    RetainedPayload::KvPagesOnly => None,
                };
                for &pg in &pages[..num_pages] {
                    pool.free_written_idle(pg)?;
                }
                if let Some(tp) = tail_page {
                    pool.free_written_idle(tp)?;
                }
                self.bucket_remove(cur);
                self.unlink_child(parent, cur);
                self.free_slot(cur);
                cur = parent;
                cur_end = node_start;
            } else {
                let keep_in_node = target - node_start;
                let mid = self.split_at_internal(cur, keep_in_node)?;
                self.lru_unlink(cur);
                let ci_split = cur as usize;
                let num_pages = self.slots[ci_split].num_pages as usize;
                let pages = self.slots[ci_split].pages;
                let tail_page = match self.slots[ci_split].payload {
                    RetainedPayload::HybridCheckpoint { tail_page, .. } => tail_page,
                    RetainedPayload::KvPagesOnly => None,
                };
                for &pg in &pages[..num_pages] {
                    pool.free_written_idle(pg)?;
                }
                if let Some(tp) = tail_page {
                    pool.free_written_idle(tp)?;
                }
                self.bucket_remove(cur);
                self.unlink_child(mid, cur);
                self.free_slot(cur);
                cur = mid;
                cur_end = target;
                break;
            }
        }

        if cur != 0 && self.slots[cur as usize].ref_count == 0 {
            let cc = self.slots[cur as usize].child_count;
            if cc == 0 {
                self.lru_push_tail(cur);
            } else if cc == 1 {
                self.try_merge_upward(cur);
            }
        }
        Ok(cur_end)
    }
}

fn first_token_diff(expected: &[PrefixToken], actual: &[PrefixToken]) -> (usize, CacheMissReason) {
    let common = expected.len().min(actual.len());
    for (i, (&e, &a)) in expected.iter().zip(actual.iter()).enumerate() {
        if e.token_id != a.token_id {
            return (
                i,
                CacheMissReason::TokenMismatch {
                    expected_token: e.token_id,
                    actual_token: a.token_id,
                },
            );
        }
        if e.media_digest != a.media_digest {
            return (i, CacheMissReason::MediaDigestMismatch);
        }
        if e.mrope_pos != a.mrope_pos {
            return (
                i,
                CacheMissReason::MropePosMismatch {
                    expected_pos: e.mrope_pos,
                    actual_pos: a.mrope_pos,
                },
            );
        }
    }
    (common, CacheMissReason::EvictedOrMissingPage)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlightPolicy {
    Independent,
    UntilPrefillPublished,
    UntilRequestCompleted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlightRole {
    Leader,
    Follower { leader_req_id: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlightTicket {
    pub flight_id: u64,
    pub req_id: u64,
    pub role: FlightRole,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlightPromotion {
    pub flight_id: u64,
    pub new_leader_req_id: u64,
    pub waiting_followers: usize,
}

struct ActiveFlight {
    digest: PrefixDigest,
    policy: FlightPolicy,
    leader_req_id: u64,
    followers: VecDeque<u64>,
    prefill_published: bool,
}

#[derive(Default)]
pub struct PrefixFlight {
    next_id: u64,
    flights: HashMap<u64, ActiveFlight>,
    active_by_digest: HashMap<PrefixDigest, u64>,
}

impl PrefixFlight {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn active_count(&self) -> usize {
        self.flights.len()
    }

    pub fn register(
        &mut self,
        digest: PrefixDigest,
        req_id: u64,
        policy: FlightPolicy,
    ) -> FlightTicket {
        if policy != FlightPolicy::Independent
            && let Some(&flight_id) = self.active_by_digest.get(&digest)
            && let Some(entry) = self.flights.get_mut(&flight_id)
        {
            entry.followers.push_back(req_id);
            return FlightTicket {
                flight_id,
                req_id,
                role: FlightRole::Follower {
                    leader_req_id: entry.leader_req_id,
                },
            };
        }

        self.next_id += 1;
        let flight_id = self.next_id;
        self.flights.insert(
            flight_id,
            ActiveFlight {
                digest,
                policy,
                leader_req_id: req_id,
                followers: VecDeque::new(),
                prefill_published: false,
            },
        );
        if policy != FlightPolicy::Independent {
            self.active_by_digest.insert(digest, flight_id);
        }
        FlightTicket {
            flight_id,
            req_id,
            role: FlightRole::Leader,
        }
    }

    pub fn publish_prefill(&mut self, flight_id: u64) -> Result<Vec<u64>, SchedError> {
        let Some(entry) = self.flights.get_mut(&flight_id) else {
            return Err(SchedError::FlightNotFound(flight_id));
        };
        entry.prefill_published = true;
        if entry.policy == FlightPolicy::UntilRequestCompleted {
            return Ok(Vec::new());
        }
        let removed = self
            .flights
            .remove(&flight_id)
            .ok_or(SchedError::FlightNotFound(flight_id))?;
        if removed.policy != FlightPolicy::Independent {
            self.active_by_digest.remove(&removed.digest);
        }
        Ok(removed.followers.into_iter().collect())
    }

    pub fn complete_request(&mut self, flight_id: u64) -> Result<Vec<u64>, SchedError> {
        let removed = self
            .flights
            .remove(&flight_id)
            .ok_or(SchedError::FlightNotFound(flight_id))?;
        if removed.policy != FlightPolicy::Independent {
            self.active_by_digest.remove(&removed.digest);
        }
        Ok(removed.followers.into_iter().collect())
    }

    pub fn abort(
        &mut self,
        flight_id: u64,
        req_id: u64,
    ) -> Result<Option<FlightPromotion>, SchedError> {
        let Some(entry) = self.flights.get_mut(&flight_id) else {
            return Err(SchedError::FlightNotFound(flight_id));
        };
        if entry.leader_req_id == req_id {
            if let Some(new_leader) = entry.followers.pop_front() {
                entry.leader_req_id = new_leader;
                return Ok(Some(FlightPromotion {
                    flight_id,
                    new_leader_req_id: new_leader,
                    waiting_followers: entry.followers.len(),
                }));
            }
            let removed = self
                .flights
                .remove(&flight_id)
                .ok_or(SchedError::FlightNotFound(flight_id))?;
            if removed.policy != FlightPolicy::Independent {
                self.active_by_digest.remove(&removed.digest);
            }
            return Ok(None);
        }

        if let Some(pos) = entry.followers.iter().position(|&id| id == req_id) {
            entry.followers.remove(pos);
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page_tokens(seed: u32, pages: usize) -> Vec<u32> {
        (0..(pages * KV_PAGE_TOKENS as usize))
            .map(|i| seed.saturating_mul(1000) + i as u32)
            .collect()
    }

    #[test]
    fn ephemeral_priority_evicts_first_and_never_touches_higher_tiers() {
        let mut pool = PhysicalPagePool::new(8);
        let mut radix = RadixState::new(32, false).unwrap();

        let t_norm = page_tokens(1, 2);
        let t_eph = page_tokens(2, 2);
        let n_norm = radix
            .insert_text_with_priority(
                &mut pool,
                &t_norm,
                RetainedPayload::KvPagesOnly,
                false,
                CachePriority::Normal,
                None,
            )
            .unwrap()
            .node;
        let n_eph = radix
            .insert_text_with_priority(
                &mut pool,
                &t_eph,
                RetainedPayload::KvPagesOnly,
                false,
                CachePriority::Ephemeral,
                None,
            )
            .unwrap()
            .node;

        assert_eq!(radix.max_cached_prefix_tokens(), 128);
        assert_eq!(radix.lru_evictable_order(), vec![n_eph, n_norm]);

        // Bounded Ephemeral eviction reclaims n_eph cleanly and stops before n_norm.
        let evicted = radix
            .evict_pages_up_to_priority(&mut pool, 8, CachePriority::Ephemeral)
            .unwrap();
        assert_eq!(evicted, 2);
        assert!(!radix.is_node_alive(n_eph));
        assert!(radix.is_node_alive(n_norm));
        assert_eq!(radix.max_cached_prefix_tokens(), 128);
    }

    #[test]
    fn truncate_leaf_to_tokens_frees_uncomputed_suffix() {
        let mut pool = PhysicalPagePool::new(8);
        let mut radix = RadixState::new(32, false).unwrap();
        let prompt = page_tokens(7, 4); // 256 tokens across 4 pages

        let ins = radix
            .insert_text_with_priority(
                &mut pool,
                &prompt,
                RetainedPayload::KvPagesOnly,
                true,
                CachePriority::Normal,
                None,
            )
            .unwrap();
        assert_eq!(pool.counts().free, 4);
        radix.unpin(&mut pool, ins.node).unwrap();

        let kept = radix.truncate_leaf_to_tokens(&mut pool, ins.node, 140).unwrap();
        assert_eq!(kept, 128);
        assert_eq!(pool.counts().free, 6);
        assert_eq!(radix.match_text_tokens(&prompt).matched_tokens, 128);
    }
}


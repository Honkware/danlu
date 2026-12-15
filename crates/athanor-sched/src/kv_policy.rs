use crate::SchedError;
use serde::{Deserialize, Serialize};
use std::ops::Range;

const XXH64_PRIME1: u64 = 0x9E37_79B1_85EB_CA87;
const XXH64_PRIME2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const XXH64_PRIME3: u64 = 0x1656_67B1_9E37_79F9;
const XXH64_PRIME4: u64 = 0x85EB_CA77_C2B2_AE63;
const XXH64_PRIME5: u64 = 0x27D4_EB2F_1656_67C5;

#[inline]
fn xxh64_round(acc: u64, lane: u64) -> u64 {
    acc.wrapping_add(lane.wrapping_mul(XXH64_PRIME2))
        .rotate_left(31)
        .wrapping_mul(XXH64_PRIME1)
}

#[inline]
fn xxh64_merge_round(mut acc: u64, val: u64) -> u64 {
    let v = xxh64_round(0, val);
    acc ^= v;
    acc.wrapping_mul(XXH64_PRIME1).wrapping_add(XXH64_PRIME4)
}

#[inline]
fn read_u64_le(bytes: &[u8]) -> u64 {
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

#[inline]
fn read_u32_le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Canonical pure-Rust xxHash64.
pub fn xxhash64(input: &[u8], seed: u64) -> u64 {
    let len = input.len();
    let mut h64: u64;
    let mut p = 0usize;

    if len >= 32 {
        let mut v1 = seed.wrapping_add(XXH64_PRIME1).wrapping_add(XXH64_PRIME2);
        let mut v2 = seed.wrapping_add(XXH64_PRIME2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(XXH64_PRIME1);

        while p + 32 <= len {
            v1 = xxh64_round(v1, read_u64_le(&input[p..p + 8]));
            v2 = xxh64_round(v2, read_u64_le(&input[p + 8..p + 16]));
            v3 = xxh64_round(v3, read_u64_le(&input[p + 16..p + 24]));
            v4 = xxh64_round(v4, read_u64_le(&input[p + 24..p + 32]));
            p += 32;
        }

        h64 = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        h64 = xxh64_merge_round(h64, v1);
        h64 = xxh64_merge_round(h64, v2);
        h64 = xxh64_merge_round(h64, v3);
        h64 = xxh64_merge_round(h64, v4);
    } else {
        h64 = seed.wrapping_add(XXH64_PRIME5);
    }

    h64 = h64.wrapping_add(len as u64);

    while p + 8 <= len {
        let k1 = xxh64_round(0, read_u64_le(&input[p..p + 8]));
        h64 ^= k1;
        h64 = h64
            .rotate_left(27)
            .wrapping_mul(XXH64_PRIME1)
            .wrapping_add(XXH64_PRIME4);
        p += 8;
    }

    if p + 4 <= len {
        h64 ^= (read_u32_le(&input[p..p + 4]) as u64).wrapping_mul(XXH64_PRIME1);
        h64 = h64
            .rotate_left(23)
            .wrapping_mul(XXH64_PRIME2)
            .wrapping_add(XXH64_PRIME3);
        p += 4;
    }

    while p < len {
        h64 ^= (input[p] as u64).wrapping_mul(XXH64_PRIME5);
        h64 = h64.rotate_left(11).wrapping_mul(XXH64_PRIME1);
        p += 1;
    }

    h64 ^= h64 >> 33;
    h64 = h64.wrapping_mul(XXH64_PRIME2);
    h64 ^= h64 >> 29;
    h64 = h64.wrapping_mul(XXH64_PRIME3);
    h64 ^ (h64 >> 32)
}

/// Salt binding persistent KV pages to a specific model, quantization format, and optional session.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KvCacheSalt {
    pub model_id: String,
    pub quant_id: String,
    pub session_id: Option<String>,
}

impl KvCacheSalt {
    pub fn new(
        model_id: impl Into<String>,
        quant_id: impl Into<String>,
        session_id: Option<String>,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            quant_id: quant_id.into(),
            session_id,
        }
    }

    pub fn salt_hash(&self) -> u64 {
        let mut buf = Vec::with_capacity(
            32 + self.model_id.len()
                + self.quant_id.len()
                + self.session_id.as_ref().map_or(0, String::len),
        );
        buf.extend_from_slice(b"ATHANOR_KV_SALT_V1");
        buf.extend_from_slice(&(self.model_id.len() as u32).to_le_bytes());
        buf.extend_from_slice(self.model_id.as_bytes());
        buf.extend_from_slice(&(self.quant_id.len() as u32).to_le_bytes());
        buf.extend_from_slice(self.quant_id.as_bytes());
        match &self.session_id {
            Some(sid) => {
                buf.push(1);
                buf.extend_from_slice(&(sid.len() as u32).to_le_bytes());
                buf.extend_from_slice(sid.as_bytes());
            }
            None => buf.push(0),
        }
        xxhash64(&buf, 0x4154_484E_4F52_0001)
    }
}

/// Computes the next salted prefix-chained xxHash64 page key from `prev_key` and `page_tokens`.
pub fn next_salted_page_key(prev_key: u64, page_tokens: &[u32]) -> u64 {
    let mut bytes = Vec::with_capacity(8 + page_tokens.len() * 4);
    bytes.extend_from_slice(&prev_key.to_le_bytes());
    for &tok in page_tokens {
        bytes.extend_from_slice(&tok.to_le_bytes());
    }
    xxhash64(&bytes, prev_key)
}

/// Computes salted prefix-chained xxHash64 keys for every full `page_tokens`-sized chunk of `tokens`.
pub fn salted_prefix_page_keys(
    salt: &KvCacheSalt,
    tokens: &[u32],
    page_tokens: usize,
) -> Vec<u64> {
    if page_tokens == 0 {
        return Vec::new();
    }
    let full_pages = tokens.len() / page_tokens;
    let mut keys = Vec::with_capacity(full_pages);
    let mut prev = salt.salt_hash();
    for chunk in tokens.chunks_exact(page_tokens) {
        let key = next_salted_page_key(prev, chunk);
        keys.push(key);
        prev = key;
    }
    keys
}

/// Per-sequence Sliding Window Attention ring KV indexer (`ik_llama.cpp#2171`: `seq * W + (pos % W)`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwaRingIndex {
    max_seqs: usize,
    window: usize,
    seq_lens: Vec<usize>,
}

impl SwaRingIndex {
    pub fn new(max_seqs: usize, window: usize) -> Result<Self, SchedError> {
        if max_seqs == 0 || window == 0 {
            return Err(SchedError::InvalidConfig(format!(
                "invalid SWA ring geometry: max_seqs={max_seqs}, window={window}"
            )));
        }
        Ok(Self {
            max_seqs,
            window,
            seq_lens: vec![0; max_seqs],
        })
    }

    pub const fn max_seqs(&self) -> usize {
        self.max_seqs
    }

    pub const fn window(&self) -> usize {
        self.window
    }

    pub const fn total_ring_slots(&self) -> usize {
        self.max_seqs * self.window
    }

    #[inline]
    pub const fn slot_for_pos(seq: usize, pos: usize, window: usize) -> usize {
        seq * window + (pos % window)
    }

    pub fn seq_len(&self, seq: usize) -> Result<usize, SchedError> {
        self.seq_lens
            .get(seq)
            .copied()
            .ok_or_else(|| SchedError::InvalidConfig(format!("seq {seq} >= {}", self.max_seqs)))
    }

    pub fn visible_range(&self, seq: usize) -> Result<Range<usize>, SchedError> {
        let len = self.seq_len(seq)?;
        Ok(len.saturating_sub(self.window)..len)
    }

    pub fn append_pos(&mut self, seq: usize, pos: usize) -> Result<usize, SchedError> {
        if seq >= self.max_seqs {
            return Err(SchedError::InvalidConfig(format!(
                "seq {seq} >= {}",
                self.max_seqs
            )));
        }
        self.seq_lens[seq] = self.seq_lens[seq].max(pos + 1);
        Ok(Self::slot_for_pos(seq, pos, self.window))
    }

    pub fn set_seq_len(&mut self, seq: usize, new_len: usize) -> Result<(), SchedError> {
        if seq >= self.max_seqs {
            return Err(SchedError::InvalidConfig(format!(
                "seq {seq} >= {}",
                self.max_seqs
            )));
        }
        self.seq_lens[seq] = new_len;
        Ok(())
    }

    pub fn logical_to_ring(&self, seq: usize, pos: usize) -> Result<Option<usize>, SchedError> {
        let range = self.visible_range(seq)?;
        if range.contains(&pos) {
            Ok(Some(Self::slot_for_pos(seq, pos, self.window)))
        } else {
            Ok(None)
        }
    }

    pub fn reset_seq(&mut self, seq: usize) -> Result<(), SchedError> {
        self.set_seq_len(seq, 0)
    }

    pub fn kv_memory_ratio(&self, full_ctx_len: usize) -> f64 {
        if full_ctx_len == 0 {
            return 1.0;
        }
        (self.window.min(full_ctx_len) as f64) / (full_ctx_len as f64)
    }
}

/// DuoAttention head role (`arXiv:2410.10819`): full retrieval KV vs streaming sink+ring KV.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DuoHeadClass {
    Retrieval,
    Streaming,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamingKvSlot {
    Sink(usize),
    Ring(usize),
}

/// Per-layer, per-KV-head classification mask splitting retrieval heads (paged KV) from
/// streaming heads (pinned sink + recent ring).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuoAttentionMask {
    num_layers: usize,
    num_kv_heads: usize,
    sink_tokens: usize,
    recent_tokens: usize,
    heads: Vec<DuoHeadClass>,
}

impl DuoAttentionMask {
    pub fn new_all_retrieval(
        num_layers: usize,
        num_kv_heads: usize,
        sink_tokens: usize,
        recent_tokens: usize,
    ) -> Result<Self, SchedError> {
        if num_layers == 0 || num_kv_heads == 0 || recent_tokens == 0 {
            return Err(SchedError::InvalidConfig(format!(
                "invalid DuoAttention geometry: layers={num_layers}, kv_heads={num_kv_heads}, recent={recent_tokens}"
            )));
        }
        Ok(Self {
            num_layers,
            num_kv_heads,
            sink_tokens,
            recent_tokens,
            heads: vec![DuoHeadClass::Retrieval; num_layers * num_kv_heads],
        })
    }

    /// Classifies heads from `[num_layers * num_kv_heads]` retrieval attention scores:
    /// heads with `score >= threshold` become `Retrieval`, others `Streaming`.
    pub fn from_retrieval_scores(
        num_layers: usize,
        num_kv_heads: usize,
        scores: &[f32],
        threshold: f32,
        sink_tokens: usize,
        recent_tokens: usize,
    ) -> Result<Self, SchedError> {
        let expected = num_layers * num_kv_heads;
        if scores.len() != expected {
            return Err(SchedError::LengthMismatch {
                expected,
                got: scores.len(),
            });
        }
        let mut mask = Self::new_all_retrieval(num_layers, num_kv_heads, sink_tokens, recent_tokens)?;
        for (slot, &score) in mask.heads.iter_mut().zip(scores.iter()) {
            *slot = if score.is_finite() && score >= threshold {
                DuoHeadClass::Retrieval
            } else {
                DuoHeadClass::Streaming
            };
        }
        Ok(mask)
    }

    pub const fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub const fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    pub const fn sink_tokens(&self) -> usize {
        self.sink_tokens
    }

    pub const fn recent_tokens(&self) -> usize {
        self.recent_tokens
    }

    pub const fn streaming_stride(&self) -> usize {
        self.sink_tokens + self.recent_tokens
    }

    pub fn set_head(
        &mut self,
        layer: usize,
        kv_head: usize,
        class: DuoHeadClass,
    ) -> Result<(), SchedError> {
        if layer >= self.num_layers || kv_head >= self.num_kv_heads {
            return Err(SchedError::InvalidConfig(format!(
                "head index ({layer}, {kv_head}) out of bounds ({}, {})",
                self.num_layers, self.num_kv_heads
            )));
        }
        self.heads[layer * self.num_kv_heads + kv_head] = class;
        Ok(())
    }

    pub fn head_class(&self, layer: usize, kv_head: usize) -> Result<DuoHeadClass, SchedError> {
        if layer >= self.num_layers || kv_head >= self.num_kv_heads {
            return Err(SchedError::InvalidConfig(format!(
                "head index ({layer}, {kv_head}) out of bounds ({}, {})",
                self.num_layers, self.num_kv_heads
            )));
        }
        Ok(self.heads[layer * self.num_kv_heads + kv_head])
    }

    pub fn is_retrieval(&self, layer: usize, kv_head: usize) -> bool {
        self.head_class(layer, kv_head)
            .is_ok_and(|c| c == DuoHeadClass::Retrieval)
    }

    pub fn is_streaming(&self, layer: usize, kv_head: usize) -> bool {
        self.head_class(layer, kv_head)
            .is_ok_and(|c| c == DuoHeadClass::Streaming)
    }

    pub fn retrieval_heads_in_layer(&self, layer: usize) -> Vec<usize> {
        if layer >= self.num_layers {
            return Vec::new();
        }
        let start = layer * self.num_kv_heads;
        self.heads[start..start + self.num_kv_heads]
            .iter()
            .enumerate()
            .filter_map(|(h, &c)| (c == DuoHeadClass::Retrieval).then_some(h))
            .collect()
    }

    pub fn streaming_heads_in_layer(&self, layer: usize) -> Vec<usize> {
        if layer >= self.num_layers {
            return Vec::new();
        }
        let start = layer * self.num_kv_heads;
        self.heads[start..start + self.num_kv_heads]
            .iter()
            .enumerate()
            .filter_map(|(h, &c)| (c == DuoHeadClass::Streaming).then_some(h))
            .collect()
    }

    /// Maps logical `(seq, pos)` for a streaming head into its sink-pinned + ring buffer slot.
    pub const fn streaming_slot(&self, seq: usize, pos: usize) -> StreamingKvSlot {
        let stride = self.sink_tokens + self.recent_tokens;
        let base = seq * stride;
        if pos < self.sink_tokens {
            StreamingKvSlot::Sink(base + pos)
        } else {
            let ring_pos = (pos - self.sink_tokens) % self.recent_tokens;
            StreamingKvSlot::Ring(base + self.sink_tokens + ring_pos)
        }
    }

    /// Computes effective KV memory fraction vs all-retrieval at sequence length `seq_len`.
    pub fn memory_fraction(&self, seq_len: usize) -> f64 {
        if seq_len == 0 || self.heads.is_empty() {
            return 1.0;
        }
        let total_heads = self.heads.len() as f64;
        let ret_count = self
            .heads
            .iter()
            .filter(|&&c| c == DuoHeadClass::Retrieval)
            .count() as f64;
        let stream_count = total_heads - ret_count;
        let stream_budget = (self.sink_tokens + self.recent_tokens).min(seq_len) as f64;
        (ret_count * (seq_len as f64) + stream_count * stream_budget)
            / (total_heads * (seq_len as f64))
    }
}

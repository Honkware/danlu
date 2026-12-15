//! Model-free lossless speculative drafting via dynamic O(1) suffix matching (SuffixDecoding)
//! paired with an immutable mmap-friendly Suffix Array + LCP corpus index (`SuffixCorpus`).
//! Supports dynamic draft-length boosting inside diff/patch/code blocks.

use athanor_sched::voi::{
    MAX_SPEC_TREE_NODES, SPEC_TREE_MAX_DEPTH, SpecDrafterSource, SpecTreeNode, SpecTreePlan,
};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

const MIN_SUFFIX_LEN: usize = 2;
const MAX_SUFFIX_LEN: usize = 8;
const MAX_CORPUS_SUFFIX_LEN: usize = 32;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

pub const DEFAULT_CORPUS_MAX_BYTES: usize = 256 * 1024 * 1024;
const CORPUS_MAGIC: [u8; 8] = *b"ATHNSFX1";
const CORPUS_HEADER_BYTES: usize = 16;
const CORPUS_BYTES_PER_TOKEN: usize = 12;

#[inline]
fn hash_ngram(slice: &[u32]) -> u64 {
    let mut h = FNV_OFFSET ^ (slice.len() as u64);
    for &tok in slice {
        h ^= tok as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

#[cfg(unix)]
struct MmapRegion {
    ptr: *mut libc::c_void,
    len: usize,
}

#[cfg(unix)]
// SAFETY: MmapRegion maps immutable read-only memory (`PROT_READ`) for the lifetime of Self.
unsafe impl Send for MmapRegion {}
#[cfg(unix)]
// SAFETY: MmapRegion is immutable (`PROT_READ`) and shares read-only bytes safely across threads.
unsafe impl Sync for MmapRegion {}

#[cfg(unix)]
impl MmapRegion {
    fn map_read_only(file: &File, len: usize) -> io::Result<Self> {
        use std::os::unix::io::AsRawFd;
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot mmap empty corpus file",
            ));
        }
        // SAFETY: `fd` is an open read-only descriptor with exact verified length `len`.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { ptr, len })
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is mapped for `self.len` readable bytes until `Drop`.
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u8>(), self.len) }
    }
}

#[cfg(unix)]
impl Drop for MmapRegion {
    fn drop(&mut self) {
        if self.len > 0 && !self.ptr.is_null() && self.ptr != libc::MAP_FAILED {
            // SAFETY: `self.ptr` and `self.len` came directly from `libc::mmap` in `map_read_only`.
            let _ = unsafe { libc::munmap(self.ptr, self.len) }; // ignore: drop cannot propagate munmap error
        }
    }
}

enum CorpusBacking {
    Owned(Vec<u8>),
    #[cfg(unix)]
    Mmap(MmapRegion),
}

impl CorpusBacking {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
            #[cfg(unix)]
            Self::Mmap(m) => m.as_slice(),
        }
    }
}

/// Immutable, mmap-friendly Suffix Array + LCP corpus index (`12 B/token` + 16-byte header).
pub struct SuffixCorpus {
    backing: CorpusBacking,
    len: usize,
    max_bytes: usize,
    truncated: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorpusMatch {
    pub matched_len: usize,
    pub corpus_pos: usize,
    pub continuation: Vec<u32>,
}

impl SuffixCorpus {
    /// Builds a bounded `SuffixCorpus` using `DEFAULT_CORPUS_MAX_BYTES` (256 MB).
    pub fn new(tokens: &[u32]) -> Self {
        Self::build(tokens, DEFAULT_CORPUS_MAX_BYTES)
    }

    /// Builds an immutable Suffix Array + LCP index capped at `max_bytes` total memory.
    /// If `tokens` exceeds the byte budget, it indexes the prefix fitting within `max_bytes`.
    pub fn build(tokens: &[u32], max_bytes: usize) -> Self {
        let max_tokens = max_bytes.saturating_sub(CORPUS_HEADER_BYTES) / CORPUS_BYTES_PER_TOKEN;
        let n = tokens.len().min(max_tokens);
        let truncated = tokens.len() > max_tokens;
        let sub = &tokens[..n];

        let (sa, lcp) = if n == 0 {
            (Vec::new(), Vec::new())
        } else {
            build_sa_and_lcp(sub)
        };

        let total_bytes = CORPUS_HEADER_BYTES + n * CORPUS_BYTES_PER_TOKEN;
        let mut buf = Vec::with_capacity(total_bytes);
        buf.extend_from_slice(&CORPUS_MAGIC);
        buf.extend_from_slice(&(n as u64).to_le_bytes());
        for &tok in sub {
            buf.extend_from_slice(&tok.to_le_bytes());
        }
        for &idx in &sa {
            buf.extend_from_slice(&idx.to_le_bytes());
        }
        for &val in &lcp {
            buf.extend_from_slice(&val.to_le_bytes());
        }

        Self {
            backing: CorpusBacking::Owned(buf),
            len: n,
            max_bytes,
            truncated,
        }
    }

    pub fn from_bytes(bytes: Vec<u8>, max_bytes: usize) -> io::Result<Self> {
        let n = validate_corpus_header(&bytes, max_bytes)?;
        Ok(Self {
            backing: CorpusBacking::Owned(bytes),
            len: n,
            max_bytes,
            truncated: false,
        })
    }

    pub fn write_to_file(&self, path: &Path) -> io::Result<()> {
        let mut f = File::create(path)?;
        f.write_all(self.backing.as_bytes())?;
        f.flush()
    }

    pub fn load_mmap(path: &Path, max_bytes: usize) -> io::Result<Self> {
        let file = File::open(path)?;
        let meta_len = usize::try_from(file.metadata()?.len()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "corpus file exceeds address space")
        })?;
        if meta_len > max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("corpus file {meta_len} bytes exceeds max_bytes {max_bytes}"),
            ));
        }

        #[cfg(unix)]
        {
            let region = MmapRegion::map_read_only(&file, meta_len)?;
            let n = validate_corpus_header(region.as_slice(), max_bytes)?;
            Ok(Self {
                backing: CorpusBacking::Mmap(region),
                len: n,
                max_bytes,
                truncated: false,
            })
        }

        #[cfg(not(unix))]
        {
            let _ = file;
            let bytes = std::fs::read(path)?;
            Self::from_bytes(bytes, max_bytes)
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        self.backing.as_bytes()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn memory_bytes(&self) -> usize {
        self.backing.as_bytes().len()
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn was_truncated(&self) -> bool {
        self.truncated
    }

    #[inline]
    fn read_u32_at(&self, byte_off: usize) -> u32 {
        let b = &self.backing.as_bytes()[byte_off..byte_off + 4];
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }

    #[inline]
    pub fn token_at(&self, pos: usize) -> u32 {
        self.read_u32_at(CORPUS_HEADER_BYTES + pos * 4)
    }

    #[inline]
    pub fn sa_at(&self, idx: usize) -> u32 {
        let base = CORPUS_HEADER_BYTES + self.len * 4;
        self.read_u32_at(base + idx * 4)
    }

    #[inline]
    pub fn lcp_at(&self, idx: usize) -> u32 {
        let base = CORPUS_HEADER_BYTES + self.len * 8;
        self.read_u32_at(base + idx * 4)
    }

    fn compare_suffix(&self, sa_idx: usize, pat: &[u32]) -> Ordering {
        let start = self.sa_at(sa_idx) as usize;
        let avail = self.len.saturating_sub(start);
        let common = avail.min(pat.len());
        for (i, &pat_tok) in pat.iter().take(common).enumerate() {
            let tok = self.token_at(start + i);
            match tok.cmp(&pat_tok) {
                Ordering::Equal => {}
                ord => return ord,
            }
        }
        if avail < pat.len() {
            Ordering::Less
        } else {
            Ordering::Equal
        }
    }

    /// Finds the sorted suffix-array range `[lo, hi)` whose prefixes equal `pat` in `O(p log N)`.
    pub fn lookup_range(&self, pat: &[u32]) -> Option<Range<usize>> {
        if pat.is_empty() || self.len == 0 {
            return None;
        }
        let mut lo = 0usize;
        let mut hi = self.len;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.compare_suffix(mid, pat) == Ordering::Less {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let start = lo;
        if start >= self.len || self.compare_suffix(start, pat) != Ordering::Equal {
            return None;
        }

        let mut u_lo = start;
        let mut u_hi = self.len;
        while u_lo < u_hi {
            let mid = u_lo + (u_hi - u_lo) / 2;
            if self.compare_suffix(mid, pat) == Ordering::Equal {
                u_lo = mid + 1;
            } else {
                u_hi = mid;
            }
        }
        Some(start..u_lo)
    }

    /// Finds the longest suffix of `context` (length in `min_match..=MAX_CORPUS_SUFFIX_LEN`)
    /// present in the corpus with at least `min_continuation` trailing tokens.
    pub fn propose_continuation(
        &self,
        context: &[u32],
        min_match: usize,
        min_continuation: usize,
        max_draft: usize,
    ) -> Option<CorpusMatch> {
        let max_p = context.len().min(MAX_CORPUS_SUFFIX_LEN);
        if max_p < min_match || min_match == 0 || max_draft == 0 || self.len == 0 {
            return None;
        }

        // Longest matching suffix length is monotonic for mere existence; binary-search the upper
        // bound first, then step down only if the longest match sits at the corpus boundary.
        let mut lo_len = min_match;
        let mut hi_len = max_p;
        let mut max_existing = 0usize;
        while lo_len <= hi_len {
            let mid_len = lo_len + (hi_len - lo_len) / 2;
            let pat = &context[context.len() - mid_len..];
            if self.lookup_range(pat).is_some() {
                max_existing = mid_len;
                lo_len = mid_len + 1;
            } else {
                hi_len = mid_len.saturating_sub(1);
                if mid_len == 0 {
                    break;
                }
            }
        }
        if max_existing < min_match {
            return None;
        }

        for n in (min_match..=max_existing).rev() {
            let pat = &context[context.len() - n..];
            let Some(range) = self.lookup_range(pat) else {
                continue;
            };
            // Scan a small bounded slice of the matching SA range for the richest continuation.
            let mut best: Option<(usize, usize)> = None;
            for sa_idx in range.take(16) {
                let pos = self.sa_at(sa_idx) as usize;
                let cont_start = pos + n;
                let avail = self.len.saturating_sub(cont_start);
                if avail >= min_continuation {
                    let take = avail.min(max_draft);
                    if best.is_none_or(|(_, bt)| take > bt) {
                        best = Some((pos, take));
                    }
                    if take == max_draft {
                        break;
                    }
                }
            }
            if let Some((pos, take)) = best {
                let cont_start = pos + n;
                let mut continuation = Vec::with_capacity(take);
                for i in 0..take {
                    continuation.push(self.token_at(cont_start + i));
                }
                return Some(CorpusMatch {
                    matched_len: n,
                    corpus_pos: pos,
                    continuation,
                });
            }
        }
        None
    }

    /// Collects up to `max_branches` distinct continuation paths from the corpus for multi-branch
    /// speculative tree construction, ranked by empirical corpus frequency then continuation length.
    pub fn propose_branches(
        &self,
        context: &[u32],
        min_match: usize,
        min_continuation: usize,
        max_draft: usize,
        max_branches: usize,
    ) -> Vec<CorpusMatch> {
        let max_p = context.len().min(MAX_CORPUS_SUFFIX_LEN);
        if max_p < min_match
            || min_match == 0
            || max_draft == 0
            || max_branches == 0
            || self.len == 0
        {
            return Vec::new();
        }

        let mut lo_len = min_match;
        let mut hi_len = max_p;
        let mut max_existing = 0usize;
        while lo_len <= hi_len {
            let mid_len = lo_len + (hi_len - lo_len) / 2;
            let pat = &context[context.len() - mid_len..];
            if self.lookup_range(pat).is_some() {
                max_existing = mid_len;
                lo_len = mid_len + 1;
            } else {
                hi_len = mid_len.saturating_sub(1);
                if mid_len == 0 {
                    break;
                }
            }
        }
        if max_existing < min_match {
            return Vec::new();
        }

        let mut groups: Vec<(u32, usize, usize, usize, usize)> = Vec::new();
        for n in (min_match..=max_existing).rev() {
            let pat = &context[context.len() - n..];
            let Some(range) = self.lookup_range(pat) else {
                continue;
            };
            for sa_idx in range.take(32) {
                let pos = self.sa_at(sa_idx) as usize;
                let cont_start = pos + n;
                let avail = self.len.saturating_sub(cont_start);
                if avail >= min_continuation {
                    let take = avail.min(max_draft);
                    let first_tok = self.token_at(cont_start);
                    if let Some(existing) = groups.iter_mut().find(|g| g.0 == first_tok) {
                        existing.1 += 1;
                        if n > existing.2 || (n == existing.2 && take > existing.4) {
                            existing.2 = n;
                            existing.3 = pos;
                            existing.4 = take;
                        }
                    } else {
                        groups.push((first_tok, 1, n, pos, take));
                    }
                }
            }
            if groups.len() >= max_branches {
                break;
            }
        }

        groups.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.4.cmp(&a.4))
        });

        groups
            .into_iter()
            .take(max_branches)
            .map(|(_, _, n, pos, take)| {
                let cont_start = pos + n;
                let mut continuation = Vec::with_capacity(take);
                for i in 0..take {
                    continuation.push(self.token_at(cont_start + i));
                }
                CorpusMatch {
                    matched_len: n,
                    corpus_pos: pos,
                    continuation,
                }
            })
            .collect()
    }
}

fn validate_corpus_header(bytes: &[u8], max_bytes: usize) -> io::Result<usize> {
    if bytes.len() < CORPUS_HEADER_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "truncated SuffixCorpus header",
        ));
    }
    if bytes[..8] != CORPUS_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid SuffixCorpus magic",
        ));
    }
    if bytes.len() > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("corpus size {} exceeds max_bytes {max_bytes}", bytes.len()),
        ));
    }
    let count = u64::from_le_bytes(bytes[8..16].try_into().map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidData, "invalid SuffixCorpus length")
    })?);
    let n = usize::try_from(count).map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidData, "SuffixCorpus count overflow")
    })?;
    let expected = CORPUS_HEADER_BYTES
        .checked_add(n.checked_mul(CORPUS_BYTES_PER_TOKEN).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "SuffixCorpus size overflow")
        })?)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "SuffixCorpus size overflow"))?;
    if bytes.len() != expected {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "SuffixCorpus byte length {} != expected {expected}",
                bytes.len()
            ),
        ));
    }
    Ok(n)
}

fn build_sa_and_lcp(tokens: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let n = tokens.len();
    let mut pairs: Vec<(u32, u32)> = tokens
        .iter()
        .enumerate()
        .map(|(i, &t)| (t, i as u32))
        .collect();
    pairs.sort_unstable();

    let mut sa = vec![0u32; n];
    let mut rank = vec![0u32; n];
    let mut cur_rank = 1u32;
    sa[0] = pairs[0].1;
    rank[pairs[0].1 as usize] = 1;
    for k in 1..n {
        if pairs[k].0 != pairs[k - 1].0 {
            cur_rank += 1;
        }
        sa[k] = pairs[k].1;
        rank[pairs[k].1 as usize] = cur_rank;
    }
    drop(pairs);

    if (cur_rank as usize) < n {
        let mut tmp_sa = vec![0u32; n];
        let mut tmp_rank = vec![0u32; n];
        let mut cnt = vec![0u32; n + 1];
        let mut classes = cur_rank;
        let mut step = 1usize;

        while step < n && (classes as usize) < n {
            // Order suffixes by second key `(rank[i + step])`: suffixes near the end have key 0.
            let mut p = 0usize;
            for i in (n - step)..n {
                tmp_sa[p] = i as u32;
                p += 1;
            }
            for &s in &sa {
                if (s as usize) >= step {
                    tmp_sa[p] = s - (step as u32);
                    p += 1;
                }
            }

            let c_len = (classes as usize) + 1;
            cnt[..c_len].fill(0);
            for &s in &tmp_sa {
                cnt[rank[s as usize] as usize] += 1;
            }
            for r in 1..c_len {
                cnt[r] += cnt[r - 1];
            }
            for &s in tmp_sa.iter().rev() {
                let r = rank[s as usize] as usize;
                cnt[r] -= 1;
                sa[cnt[r] as usize] = s;
            }

            tmp_rank[sa[0] as usize] = 1;
            classes = 1;
            for k in 1..n {
                let a = sa[k - 1] as usize;
                let b = sa[k] as usize;
                let a2 = if a + step < n { rank[a + step] } else { 0 };
                let b2 = if b + step < n { rank[b + step] } else { 0 };
                if rank[a] != rank[b] || a2 != b2 {
                    classes += 1;
                }
                tmp_rank[b] = classes;
            }
            std::mem::swap(&mut rank, &mut tmp_rank);
            step *= 2;
        }
    }

    // Kasai's O(N) LCP construction reusing `rank` as the inverse suffix array.
    let isa = &mut rank;
    for (pos, &s) in sa.iter().enumerate() {
        isa[s as usize] = pos as u32;
    }
    let mut lcp = vec![0u32; n];
    let mut h = 0usize;
    for i in 0..n {
        let r = isa[i] as usize;
        if r == 0 {
            h = 0;
            continue;
        }
        let prev = sa[r - 1] as usize;
        while i + h < n && prev + h < n && tokens[i + h] == tokens[prev + h] {
            h += 1;
        }
        lcp[r] = h as u32;
        h = h.saturating_sub(1);
    }

    (sa, lcp)
}

/// Detects whether the trailing generation buffer sits inside a structured diff, patch, or
/// fenced code block (`*** Begin Patch`, `old_string`, or open ```` ``` ```` fences).
pub fn detect_structured_block(text: &str) -> bool {
    let mut in_patch = false;
    let mut in_fence = false;
    let mut in_old_string = false;

    for line in text.split('\n') {
        let trimmed = line.trim();
        if trimmed.starts_with("*** Begin Patch") {
            in_patch = true;
            in_old_string = false;
        } else if trimmed.starts_with("*** End Patch") {
            in_patch = false;
            in_old_string = false;
        } else if trimmed.starts_with("```") {
            in_fence = !in_fence;
        }

        if line.contains("\"old_string\"") || line.contains("old_string:") {
            in_old_string = true;
        } else if in_old_string
            && (trimmed == "}" || trimmed == "}," || line.contains("</tool_call>"))
        {
            in_old_string = false;
        }
    }
    in_patch || in_fence || in_old_string
}

const EMPTY_LOCAL_MATCH: u32 = u32::MAX;

pub struct SuffixDrafter {
    tokens: Vec<u32>,
    index: HashMap<u64, [u32; 2]>,
    corpus: Option<Arc<SuffixCorpus>>,
    max_draft: usize,
    boost_max_draft: usize,
    in_structured_block: bool,
    text_tail: String,
    cooldown: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
}

impl SuffixDrafter {
    pub fn new(prompt_ids: &[u32], max_draft: usize) -> Self {
        Self::with_corpus(prompt_ids, max_draft, None)
    }

    pub fn with_corpus(
        prompt_ids: &[u32],
        max_draft: usize,
        corpus: Option<Arc<SuffixCorpus>>,
    ) -> Self {
        let base_cap = max_draft.clamp(1, 15);
        let boost_cap = (base_cap * 2).clamp(base_cap, 32);
        let mut drafter = Self {
            tokens: Vec::with_capacity(prompt_ids.len() + 256),
            index: HashMap::with_capacity(prompt_ids.len().saturating_mul(2).max(64)),
            corpus,
            max_draft: base_cap,
            boost_max_draft: boost_cap,
            in_structured_block: false,
            text_tail: String::new(),
            cooldown: 0,
            total_drafted: 0,
            total_accepted: 0,
        };
        for &tok in prompt_ids {
            drafter.push(tok);
        }
        drafter
    }

    pub fn set_corpus(&mut self, corpus: Option<Arc<SuffixCorpus>>) {
        self.corpus = corpus;
    }

    pub fn set_structured_block(&mut self, active: bool) {
        self.in_structured_block = active;
    }

    pub fn set_boost_max_draft(&mut self, boost_max: usize) {
        self.boost_max_draft = boost_max.clamp(self.max_draft, 64);
    }

    pub fn is_in_structured_block(&self) -> bool {
        self.in_structured_block
    }

    pub fn effective_max_draft(&self) -> usize {
        if self.in_structured_block {
            self.boost_max_draft
        } else {
            self.max_draft
        }
    }

    /// Feeds decoded UTF-8 output chunks to dynamically toggle diff/patch/code block boosting.
    pub fn observe_text(&mut self, chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        self.text_tail.push_str(chunk);
        const MAX_TAIL_BYTES: usize = 2048;
        if self.text_tail.len() > MAX_TAIL_BYTES {
            let mut cut = self.text_tail.len() - MAX_TAIL_BYTES;
            while cut < self.text_tail.len() && !self.text_tail.is_char_boundary(cut) {
                cut += 1;
            }
            self.text_tail.drain(..cut);
        }
        self.in_structured_block = detect_structured_block(&self.text_tail);
    }

    /// Appends one committed token and updates the suffix hash index in O(1).
    pub fn push(&mut self, token: u32) {
        self.tokens.push(token);
        let len = self.tokens.len();
        // Index n-grams ending at `len - 2` so the current suffix at `len - 1`
        // only matches strictly earlier positions with at least 1 continuation token.
        if len > MIN_SUFFIX_LEN {
            let end = len - 1;
            let end_u32 = end as u32;
            let max_n = MAX_SUFFIX_LEN.min(end);
            for n in MIN_SUFFIX_LEN..=max_n {
                let h = hash_ngram(&self.tokens[end - n..end]);
                let slots = self.index.entry(h).or_insert([EMPTY_LOCAL_MATCH, EMPTY_LOCAL_MATCH]);
                if slots[0] != end_u32 {
                    slots[1] = slots[0];
                    slots[0] = end_u32;
                }
            }
        }
    }

    /// Proposes up to `limit.min(self.effective_max_draft())` continuation tokens using the
    /// longest suffix match across the per-request history and optional `SuffixCorpus`.
    pub fn propose(&mut self, limit: usize) -> Vec<u32> {
        let cap = limit.min(self.effective_max_draft());
        self.propose_with_cap(cap)
    }

    /// Proposes up to `base_limit` normally, or up to `(base_limit * 2).min(hard_cap)` when
    /// inside a diff/patch/code block.
    pub fn propose_boosted(&mut self, base_limit: usize, hard_cap: usize) -> Vec<u32> {
        let target = if self.in_structured_block {
            base_limit.saturating_mul(2).min(self.boost_max_draft)
        } else {
            base_limit.min(self.max_draft)
        };
        self.propose_with_cap(target.min(hard_cap))
    }

    fn propose_with_cap(&mut self, cap: usize) -> Vec<u32> {
        if cap < 2 || self.tokens.len() < MIN_SUFFIX_LEN {
            return Vec::new();
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return Vec::new();
        }

        let len = self.tokens.len();
        let mut local_match: Option<(usize, Vec<u32>)> = None;
        if len >= MIN_SUFFIX_LEN + 2 {
            let max_n = MAX_SUFFIX_LEN.min(len - 1);
            for n in (MIN_SUFFIX_LEN..=max_n).rev() {
                let suffix = &self.tokens[len - n..len];
                let h = hash_ngram(suffix);
                if let Some(&slots) = self.index.get(&h)
                    && slots[0] != EMPTY_LOCAL_MATCH
                {
                    let match_end = slots[0] as usize;
                    if match_end >= n
                        && match_end < len
                        && self.tokens[match_end - n..match_end] == *suffix
                    {
                        let avail = len - match_end;
                        if avail >= 2 {
                            let take = avail.min(cap);
                            local_match =
                                Some((n, self.tokens[match_end..match_end + take].to_vec()));
                            break;
                        }
                    }
                }
            }
        }

        let corpus_match = self.corpus.as_ref().and_then(|corp| {
            corp.propose_continuation(&self.tokens, MIN_SUFFIX_LEN, 2, cap)
        });

        match (local_match, corpus_match) {
            (Some((ln, ltoks)), Some(cm)) => {
                if cm.matched_len > ln {
                    cm.continuation
                } else {
                    ltoks
                }
            }
            (Some((_, ltoks)), None) => ltoks,
            (None, Some(cm)) => cm.continuation,
            (None, None) => Vec::new(),
        }
    }

    /// Emits a top-2 branching speculative suffix tree (`|T| <= 16`) combining per-request
    /// recent/previous suffix matches with optional `SuffixCorpus` continuations.
    pub fn propose_tree(&mut self, max_nodes: usize) -> SpecTreePlan {
        let Some(&root_token) = self.tokens.last() else {
            return SpecTreePlan::plain_decode(0);
        };
        let node_cap = max_nodes.clamp(1, MAX_SPEC_TREE_NODES);
        if node_cap <= 1 || self.tokens.len() < MIN_SUFFIX_LEN {
            return SpecTreePlan::plain_decode(root_token);
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return SpecTreePlan::plain_decode(root_token);
        }

        let draft_cap = node_cap.saturating_sub(1).min(SPEC_TREE_MAX_DEPTH);
        let eff_cap = self.effective_max_draft().min(draft_cap).max(1);
        let len = self.tokens.len();

        let mut candidates: Vec<(f64, Vec<u32>)> = Vec::new();
        if len > MIN_SUFFIX_LEN {
            let max_n = MAX_SUFFIX_LEN.min(len - 1);
            for n in (MIN_SUFFIX_LEN..=max_n).rev() {
                let suffix = &self.tokens[len - n..len];
                let h = hash_ngram(suffix);
                let Some(&slots) = self.index.get(&h) else {
                    continue;
                };
                for (rank_idx, &slot_raw) in slots.iter().enumerate() {
                    if slot_raw == EMPTY_LOCAL_MATCH {
                        continue;
                    }
                    let match_end = slot_raw as usize;
                    if match_end >= n
                        && match_end < len
                        && self.tokens[match_end - n..match_end] == *suffix
                    {
                        let avail = len - match_end;
                        if avail >= 1 {
                            let take = avail.min(eff_cap);
                            let recency_w = if rank_idx == 0 { 1.0 } else { 0.65 };
                            let score = recency_w * (1.0 + 0.20 * (n as f64));
                            candidates.push((
                                score,
                                self.tokens[match_end..match_end + take].to_vec(),
                            ));
                        }
                    }
                }
                if candidates.len() >= 4 {
                    break;
                }
            }
        }

        if let Some(corp) = &self.corpus {
            for cm in corp.propose_branches(&self.tokens, MIN_SUFFIX_LEN, 1, eff_cap, 4) {
                let score = 0.85 * (1.0 + 0.20 * (cm.matched_len as f64));
                candidates.push((score, cm.continuation));
            }
        }

        if candidates.is_empty() {
            return SpecTreePlan::plain_decode(root_token);
        }

        struct TrieNode {
            token_id: u32,
            depth: u8,
            score: f64,
            children: Vec<usize>,
        }

        let mut trie = vec![TrieNode {
            token_id: root_token,
            depth: 0,
            score: 1.0,
            children: Vec::new(),
        }];

        for (base_score, seq) in &candidates {
            let mut cur = 0usize;
            for (step, &tok) in seq.iter().take(draft_cap).enumerate() {
                let step_score = base_score * 0.92_f64.powi(step as i32);
                if let Some(&child_idx) = trie[cur].children.iter().find(|&&c| trie[c].token_id == tok)
                {
                    trie[child_idx].score += step_score;
                    cur = child_idx;
                } else {
                    let next_idx = trie.len();
                    let next_depth = (trie[cur].depth + 1).min(SPEC_TREE_MAX_DEPTH as u8);
                    trie.push(TrieNode {
                        token_id: tok,
                        depth: next_depth,
                        score: step_score,
                        children: Vec::new(),
                    });
                    trie[cur].children.push(next_idx);
                    cur = next_idx;
                }
            }
        }

        // Retain at most the top-2 highest-scoring branches per trie node.
        for idx in 0..trie.len() {
            let mut children = std::mem::take(&mut trie[idx].children);
            children.sort_by(|&a, &b| {
                trie[b]
                    .score
                    .partial_cmp(&trie[a].score)
                    .unwrap_or(Ordering::Equal)
            });
            children.truncate(2);
            trie[idx].children = children;
        }

        if trie[0].children.is_empty() {
            return SpecTreePlan::plain_decode(root_token);
        }

        // Best-first expansion up to `node_cap` guarantees valid topological order (parent < child).
        let mut tree_nodes = Vec::with_capacity(node_cap);
        tree_nodes.push(SpecTreeNode {
            token_id: root_token,
            parent_idx: -1,
            depth: 0,
            source: SpecDrafterSource::Suffix,
            draft_prob: 1.0,
            cond_accept_prior: 1.0,
        });

        // Frontier items: (child_trie_idx, parent_tree_idx, sibling_mass_sum)
        let mut frontier: Vec<(usize, usize, f64)> = Vec::new();
        let root_child_sum: f64 = trie[0].children.iter().map(|&c| trie[c].score).sum();
        for &c in &trie[0].children {
            frontier.push((c, 0, root_child_sum.max(1e-9)));
        }

        while tree_nodes.len() < node_cap && !frontier.is_empty() {
            let mut best_pos = 0usize;
            for (pos, &(c_a, _, _)) in frontier.iter().enumerate().skip(1) {
                let (c_b, _, _) = frontier[best_pos];
                let ord = trie[c_a]
                    .score
                    .partial_cmp(&trie[c_b].score)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| trie[c_b].depth.cmp(&trie[c_a].depth));
                if ord == Ordering::Greater {
                    best_pos = pos;
                }
            }
            let (trie_idx, parent_tree_idx, sib_sum) = frontier.swap_remove(best_pos);
            let tree_idx = tree_nodes.len();
            let draft_prob = (trie[trie_idx].score / sib_sum).clamp(0.01, 1.0) as f32;
            tree_nodes.push(
                SpecTreeNode::new(
                    trie[trie_idx].token_id,
                    parent_tree_idx as i8,
                    SpecDrafterSource::Suffix,
                )
                .with_probs(draft_prob, 0.0),
            );

            let child_sum: f64 = trie[trie_idx]
                .children
                .iter()
                .map(|&c| trie[c].score)
                .sum();
            for &c in &trie[trie_idx].children {
                frontier.push((c, tree_idx, child_sum.max(1e-9)));
            }
        }

        SpecTreePlan::from_nodes(&tree_nodes)
            .unwrap_or_else(|_| SpecTreePlan::plain_decode(root_token))
    }

    /// Updates adaptive VoI cooldown from the last speculative verification round.
    pub fn record_outcome(&mut self, drafted: usize, accepted: usize) {
        self.total_drafted += drafted;
        self.total_accepted += accepted;
        if accepted == 0 {
            self.cooldown = if self.in_structured_block { 1 } else { 3 };
        } else if accepted >= 2 || self.in_structured_block {
            self.cooldown = 0;
        } else {
            self.cooldown = 1;
        }
    }

    pub fn record_tree_outcome(&mut self, drafted_nodes: usize, accepted_depth: usize) {
        self.record_outcome(drafted_nodes, accepted_depth);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use athanor_sched::spec::SplitMix64;

    fn oracle_sa_lcp(tokens: &[u32]) -> (Vec<u32>, Vec<u32>) {
        let n = tokens.len();
        let mut sa: Vec<u32> = (0..n as u32).collect();
        sa.sort_by(|&a, &b| tokens[a as usize..].cmp(&tokens[b as usize..]));
        let mut lcp = vec![0u32; n];
        for i in 1..n {
            let a = &tokens[sa[i - 1] as usize..];
            let b = &tokens[sa[i] as usize..];
            lcp[i] = a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count() as u32;
        }
        (sa, lcp)
    }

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

    #[test]
    fn oracle_suffix_corpus_sa_lcp_and_lookup_parity() {
        let mut rng = SplitMix64(0x5A1C_9988_7766_5544);
        for case in 0..40usize {
            let len = 1 + (rng.next_u64() as usize % 96);
            let alphabet = 2 + (case % 5) as u32;
            let tokens: Vec<u32> = (0..len)
                .map(|_| 100 + (rng.next_u64() as u32 % alphabet))
                .collect();

            let corpus = SuffixCorpus::new(&tokens);
            let (want_sa, want_lcp) = oracle_sa_lcp(&tokens);
            assert_eq!(corpus.len(), len);
            assert!(!corpus.was_truncated());
            assert_eq!(
                corpus.memory_bytes(),
                CORPUS_HEADER_BYTES + len * CORPUS_BYTES_PER_TOKEN
            );
            for i in 0..len {
                assert_eq!(corpus.sa_at(i), want_sa[i], "sa mismatch case {case} i={i}");
                assert_eq!(corpus.lcp_at(i), want_lcp[i], "lcp mismatch case {case} i={i}");
            }

            // Probe random substrings and non-existent patterns against linear scan.
            for _ in 0..20 {
                let p_len = 1 + (rng.next_u64() as usize % 6);
                let pat: Vec<u32> = if rng.next_u64().is_multiple_of(3) {
                    (0..p_len).map(|_| 100 + (rng.next_u64() as u32 % alphabet)).collect()
                } else {
                    let s = (rng.next_u64() as usize) % len;
                    let e = (s + p_len).min(len);
                    tokens[s..e].to_vec()
                };
                let got_range = corpus.lookup_range(&pat);
                let expected_count = (0..len)
                    .filter(|&pos| pos + pat.len() <= len && tokens[pos..pos + pat.len()] == pat[..])
                    .count();
                if expected_count == 0 {
                    assert_eq!(got_range, None);
                } else {
                    let r = got_range.expect("pattern must match");
                    assert_eq!(r.len(), expected_count);
                    for sa_idx in r {
                        let pos = corpus.sa_at(sa_idx) as usize;
                        assert_eq!(&tokens[pos..pos + pat.len()], pat.as_slice());
                    }
                }
            }
        }
    }

    #[test]
    fn suffix_corpus_mmap_roundtrip_and_memory_cap() {
        let tokens: Vec<u32> = (0..128).map(|i| (i % 19) + 1000).collect();
        // Memory cap of 400 bytes allows (400 - 16) / 12 = 32 tokens.
        let capped = SuffixCorpus::build(&tokens, 400);
        assert!(capped.memory_bytes() <= 400);
        assert_eq!(capped.len(), 32);
        assert!(capped.was_truncated());

        // Full index persisted and reloaded via mmap.
        let full = SuffixCorpus::build(&tokens, DEFAULT_CORPUS_MAX_BYTES);
        assert!(!full.was_truncated());
        let dir = std::env::temp_dir().join(format!("athanor_sfx_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("repo_corpus.bin");
        full.write_to_file(&path).unwrap();

        let mapped = SuffixCorpus::load_mmap(&path, DEFAULT_CORPUS_MAX_BYTES).unwrap();
        assert_eq!(mapped.len(), full.len());
        assert_eq!(mapped.as_bytes(), full.as_bytes());
        assert!(SuffixCorpus::load_mmap(&path, 64).is_err());

        let m = mapped
            .propose_continuation(&[1005, 1006, 1007], 2, 2, 6)
            .expect("corpus continuation");
        assert_eq!(m.matched_len, 3);
        assert_eq!(m.continuation, vec![1008, 1009, 1010, 1011, 1012, 1013]);

        let _ = std::fs::remove_dir_all(&dir); // ignore: temporary test directory cleanup
    }

    #[test]
    fn suffix_drafter_uses_corpus_and_boosts_in_structured_blocks() {
        let mut repo_tokens = Vec::new();
        // Simulate a repo pattern of 20 tokens repeated in a function body.
        for tok in 500..524u32 {
            repo_tokens.push(tok);
        }
        let corpus = Arc::new(SuffixCorpus::new(&repo_tokens));

        let prompt = vec![1, 2, 500, 501, 502, 503];
        let mut drafter = SuffixDrafter::with_corpus(&prompt, 6, Some(corpus));
        assert!(!drafter.is_in_structured_block());
        assert_eq!(drafter.effective_max_draft(), 6);
        assert_eq!(
            drafter.propose(12),
            vec![504, 505, 506, 507, 508, 509]
        );

        // Enter *** Begin Patch block -> draft length doubles up to 12.
        drafter.observe_text("```diff\n*** Begin Patch\n@@ -1,3 +1,3 @@\n");
        assert!(drafter.is_in_structured_block());
        assert_eq!(drafter.effective_max_draft(), 12);
        assert_eq!(
            drafter.propose(12),
            vec![504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515]
        );
        assert_eq!(
            drafter.propose_boosted(6, 15).len(),
            12
        );

        // Exit patch + fence -> reverts to base max_draft = 6.
        drafter.observe_text("*** End Patch\n```\ndone");
        assert!(!drafter.is_in_structured_block());
        assert_eq!(drafter.effective_max_draft(), 6);

        // old_string tool-call block triggers boost, closing brace ends it.
        drafter.observe_text("{\"old_string\": \"let x = 1;\",");
        assert!(drafter.is_in_structured_block());
        drafter.observe_text("\n}");
        assert!(!drafter.is_in_structured_block());
    }

    #[test]
    fn suffix_drafter_emits_top2_branching_tree_bounded_at_16_nodes() {
        // Two occurrences after `[10, 20]` that diverge into two distinct continuations:
        // earlier: 10, 20 -> 30, 31, 32
        // recent:  10, 20 -> 40, 41, 42
        let prompt = vec![10, 20, 30, 31, 32, 99, 10, 20, 40, 41, 42, 98, 10, 20];
        let mut drafter = SuffixDrafter::new(&prompt, 8);
        let tree = drafter.propose_tree(16);
        assert!(tree.node_count >= 7 && tree.node_count <= 16);
        assert_eq!(tree.nodes[0].token_id, 20);
        assert_eq!(tree.parent_idx[0], -1);
        assert_eq!(tree.tree_mask[0], 1);

        let root_children = tree.children_of(0);
        assert_eq!(root_children.len(), 2);
        let child_tokens: Vec<u32> = root_children
            .iter()
            .map(|&idx| tree.nodes[idx].token_id)
            .collect();
        assert!(child_tokens.contains(&40));
        assert!(child_tokens.contains(&30));

        // Verify distinct causal tree_mask isolation between siblings:
        let c0 = root_children[0];
        let c1 = root_children[1];
        assert_eq!(tree.tree_mask[c0] & (1 << c1), 0);
        assert_eq!(tree.tree_mask[c1] & (1 << c0), 0);

        // Verify corpus top-2 branching merges cleanly.
        let mut corpus_tokens = vec![200, 201, 501, 502, 503, 999];
        corpus_tokens.extend_from_slice(&[200, 201, 601, 602, 603, 998]);
        let corpus = Arc::new(SuffixCorpus::new(&corpus_tokens));
        let mut corp_drafter = SuffixDrafter::with_corpus(&[1, 200, 201], 8, Some(corpus));
        let corp_tree = corp_drafter.propose_tree(16);
        let corp_children = corp_tree.children_of(0);
        assert_eq!(corp_children.len(), 2);
        assert!(corp_tree.node_count <= 16);
    }
}

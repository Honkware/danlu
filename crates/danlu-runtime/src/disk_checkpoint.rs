use crate::engine::RuntimeError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const MAGIC: [u8; 8] = *b"DLCP0001";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 72;
const MAX_META_JSON_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CheckpointSalt {
    pub model_id: String,
    pub arch: String,
    pub kv_codec: String,
    pub num_layers: u32,
    pub hidden_size: u32,
    pub max_seq_len: u32,
    pub quant_tag: String,
}

impl CheckpointSalt {
    pub fn digest(&self) -> [u8; 16] {
        let mut h = Sha256::new();
        for part in [
            self.model_id.as_bytes(),
            b"\x00",
            self.arch.as_bytes(),
            b"\x00",
            self.kv_codec.as_bytes(),
            b"\x00",
            &self.num_layers.to_le_bytes(),
            &self.hidden_size.to_le_bytes(),
            &self.max_seq_len.to_le_bytes(),
            self.quant_tag.as_bytes(),
        ] {
            h.update(part);
        }
        let full = h.finalize();
        let mut out = [0u8; 16];
        out.copy_from_slice(&full[..16]);
        out
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotCheckpointPayload {
    pub backend_kind: u8,
    pub tokens: Vec<u32>,
    pub seq_len: usize,
    pub num_pages: usize,
    pub k_pages: Vec<u8>,
    pub v_pages: Vec<u8>,
    pub gdn_conv: Vec<u8>,
    pub gdn_s: Vec<u8>,
    pub hq_residual: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointMeta {
    pub id: String,
    pub model_id: String,
    pub salt_hex: String,
    pub token_count: usize,
    pub byte_size: u64,
    pub created_unix_ms: u64,
    pub last_used_unix_ms: u64,
    pub hit_count: u64,
    pub has_gdn: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskCheckpointSummary {
    pub enabled: bool,
    pub root_dir: String,
    pub budget_bytes: u64,
    pub used_bytes: u64,
    pub count: usize,
    pub checkpoints: Vec<CheckpointMeta>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct HeaderMeta {
    id: String,
    model_id: String,
    tokens: Vec<u32>,
    created_unix_ms: u64,
    has_gdn: bool,
    backend_kind: u8,
    seq_len: usize,
    num_pages: usize,
}

struct DiskEntry {
    path: PathBuf,
    salt_digest: [u8; 16],
    tokens: Vec<u32>,
    meta: CheckpointMeta,
}

pub struct DiskCheckpointStore {
    root_dir: PathBuf,
    max_bytes: u64,
    used_bytes: u64,
    entries: HashMap<String, DiskEntry>,
    order: VecDeque<String>,
    total_hits: u64,
    total_spills: u64,
}

fn unix_ms_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn hex_16(bytes: &[u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for b in bytes {
        use std::fmt::Write as _;
        // ignore: fmt::Write for String is infallible
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn checkpoint_id(salt_digest: &[u8; 16], tokens: &[u32]) -> String {
    let mut h = Sha256::new();
    h.update(salt_digest);
    h.update((tokens.len() as u64).to_le_bytes());
    for &t in tokens {
        h.update(t.to_le_bytes());
    }
    let digest = h.finalize();
    let mut out = String::with_capacity(21);
    out.push_str("ckpt_");
    for b in &digest[..8] {
        use std::fmt::Write as _;
        // ignore: fmt::Write for String is infallible
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn read_u32_le(buf: &[u8]) -> u32 {
    u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]])
}

fn read_u64_le(buf: &[u8]) -> u64 {
    u64::from_le_bytes([
        buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
    ])
}

fn read_section<'a>(src: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    if *pos + 8 > src.len() {
        return None;
    }
    let len = read_u64_le(&src[*pos..*pos + 8]) as usize;
    *pos += 8;
    if *pos + len > src.len() {
        return None;
    }
    let slice = &src[*pos..*pos + len];
    *pos += len;
    Some(slice)
}

fn read_header_only(path: &Path) -> Option<([u8; 16], HeaderMeta, u64)> {
    let mut file = File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len();
    if (file_len as usize) < HEADER_BYTES {
        return None;
    }
    let mut hdr = [0u8; HEADER_BYTES];
    file.read_exact(&mut hdr).ok()?;
    if hdr[..8] != MAGIC || read_u32_le(&hdr[8..12]) != VERSION {
        return None;
    }
    let mut salt_digest = [0u8; 16];
    salt_digest.copy_from_slice(&hdr[12..28]);
    let meta_len = read_u32_le(&hdr[60..64]) as usize;
    let payload_len = read_u64_le(&hdr[64..72]);
    if meta_len == 0 || meta_len > MAX_META_JSON_BYTES {
        return None;
    }
    let expected_total = HEADER_BYTES as u64 + meta_len as u64 + payload_len;
    if file_len != expected_total {
        return None;
    }
    let mut meta_buf = vec![0u8; meta_len];
    file.read_exact(&mut meta_buf).ok()?;
    let meta: HeaderMeta = serde_json::from_slice(&meta_buf).ok()?;
    Some((salt_digest, meta, file_len))
}

impl DiskCheckpointStore {
    pub fn open(root_dir: impl Into<PathBuf>, max_bytes: u64) -> Result<Self, RuntimeError> {
        let root_dir = root_dir.into();
        fs::create_dir_all(&root_dir)?;

        let mut scanned: Vec<DiskEntry> = Vec::new();
        for entry in fs::read_dir(&root_dir)? {
            let entry = entry?;
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name.ends_with(".dlcp.tmp") {
                let _ = fs::remove_file(&path); // ignore: best-effort cleanup of interrupted temporary files.
                continue;
            }
            if !name.ends_with(".dlcp") {
                continue;
            }
            let Some((salt_digest, hmeta, file_len)) = read_header_only(&path) else {
                let _ = fs::remove_file(&path); // ignore: skip and remove invalid or partial checkpoint file.
                continue;
            };
            let meta = CheckpointMeta {
                id: hmeta.id,
                model_id: hmeta.model_id,
                salt_hex: hex_16(&salt_digest),
                token_count: hmeta.tokens.len(),
                byte_size: file_len,
                created_unix_ms: hmeta.created_unix_ms,
                last_used_unix_ms: hmeta.created_unix_ms,
                hit_count: 0,
                has_gdn: hmeta.has_gdn,
            };
            scanned.push(DiskEntry {
                path,
                salt_digest,
                tokens: hmeta.tokens,
                meta,
            });
        }

        scanned.sort_by_key(|e| (e.meta.created_unix_ms, e.meta.id.clone()));
        let mut entries = HashMap::with_capacity(scanned.len());
        let mut order = VecDeque::with_capacity(scanned.len());
        let mut used_bytes = 0u64;
        for item in scanned {
            let id = item.meta.id.clone();
            if entries.contains_key(&id) {
                continue;
            }
            used_bytes = used_bytes.saturating_add(item.meta.byte_size);
            order.push_back(id.clone());
            entries.insert(id, item);
        }

        let mut store = Self {
            root_dir,
            max_bytes,
            used_bytes,
            entries,
            order,
            total_hits: 0,
            total_spills: 0,
        };
        while store.used_bytes > store.max_bytes {
            if !store.evict_lru_one()? {
                break;
            }
        }
        Ok(store)
    }

    pub fn enabled(&self) -> bool {
        self.max_bytes > 0
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub fn budget_bytes(&self) -> u64 {
        self.max_bytes
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn touch_lru(&mut self, id: &str) {
        self.order.retain(|existing| existing != id);
        self.order.push_back(id.to_string());
    }

    fn remove_entry_by_id(&mut self, id: &str) -> Result<bool, RuntimeError> {
        let Some(removed) = self.entries.remove(id) else {
            return Ok(false);
        };
        self.order.retain(|existing| existing != id);
        self.used_bytes = self.used_bytes.saturating_sub(removed.meta.byte_size);
        if let Err(err) = fs::remove_file(&removed.path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            return Err(err.into());
        }
        Ok(true)
    }

    fn evict_lru_one(&mut self) -> Result<bool, RuntimeError> {
        while let Some(victim) = self.order.pop_front() {
            if let Some(removed) = self.entries.remove(&victim) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.meta.byte_size);
                if let Err(err) = fs::remove_file(&removed.path)
                    && err.kind() != std::io::ErrorKind::NotFound
                {
                    return Err(err.into());
                }
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub fn put(
        &mut self,
        salt: &CheckpointSalt,
        payload: &SlotCheckpointPayload,
    ) -> Result<Option<CheckpointMeta>, RuntimeError> {
        if self.max_bytes == 0 || payload.tokens.is_empty() {
            return Ok(None);
        }
        let salt_digest = salt.digest();
        let id = checkpoint_id(&salt_digest, &payload.tokens);
        let now_ms = unix_ms_now();
        let has_gdn = !payload.gdn_conv.is_empty() || !payload.gdn_s.is_empty();
        let hmeta = HeaderMeta {
            id: id.clone(),
            model_id: salt.model_id.clone(),
            tokens: payload.tokens.clone(),
            created_unix_ms: now_ms,
            has_gdn,
            backend_kind: payload.backend_kind,
            seq_len: payload.seq_len,
            num_pages: payload.num_pages,
        };
        let meta_bytes = serde_json::to_vec(&hmeta)?;

        let payload_len = (8 * 5
            + payload.k_pages.len()
            + payload.v_pages.len()
            + payload.gdn_conv.len()
            + payload.gdn_s.len()
            + payload.hq_residual.len()) as u64;
        let total_len = HEADER_BYTES as u64 + meta_bytes.len() as u64 + payload_len;
        if total_len > self.max_bytes {
            return Ok(None);
        }

        let mut hasher = Sha256::new();
        hasher.update(&meta_bytes);
        for section in [
            &payload.k_pages,
            &payload.v_pages,
            &payload.gdn_conv,
            &payload.gdn_s,
            &payload.hq_residual,
        ] {
            hasher.update((section.len() as u64).to_le_bytes());
            hasher.update(section);
        }
        let payload_sha: [u8; 32] = hasher.finalize().into();

        if self.entries.contains_key(&id) {
            self.remove_entry_by_id(&id)?;
        }
        while self.used_bytes.saturating_add(total_len) > self.max_bytes {
            if !self.evict_lru_one()? {
                return Ok(None);
            }
        }

        let final_path = self.root_dir.join(format!("{id}.dlcp"));
        let tmp_path = self.root_dir.join(format!("{id}.dlcp.tmp"));
        {
            let mut file = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&tmp_path)?;
            let mut hdr = [0u8; HEADER_BYTES];
            hdr[..8].copy_from_slice(&MAGIC);
            hdr[8..12].copy_from_slice(&VERSION.to_le_bytes());
            hdr[12..28].copy_from_slice(&salt_digest);
            hdr[28..60].copy_from_slice(&payload_sha);
            hdr[60..64].copy_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
            hdr[64..72].copy_from_slice(&payload_len.to_le_bytes());
            file.write_all(&hdr)?;
            file.write_all(&meta_bytes)?;
            for section in [
                &payload.k_pages,
                &payload.v_pages,
                &payload.gdn_conv,
                &payload.gdn_s,
                &payload.hq_residual,
            ] {
                file.write_all(&(section.len() as u64).to_le_bytes())?;
                file.write_all(section)?;
            }
            file.sync_all()?;
        }

        if let Err(err) = fs::rename(&tmp_path, &final_path) {
            if final_path.exists() {
                let _ = fs::remove_file(&final_path); // ignore: Windows rejects overwriting rename targets while destination exists.
                fs::rename(&tmp_path, &final_path)?;
            } else {
                let _ = fs::remove_file(&tmp_path); // ignore: remove leftover temp file on failure.
                return Err(err.into());
            }
        }

        let meta = CheckpointMeta {
            id: id.clone(),
            model_id: salt.model_id.clone(),
            salt_hex: hex_16(&salt_digest),
            token_count: payload.tokens.len(),
            byte_size: total_len,
            created_unix_ms: now_ms,
            last_used_unix_ms: now_ms,
            hit_count: 0,
            has_gdn,
        };
        let out_meta = meta.clone();
        self.used_bytes = self.used_bytes.saturating_add(total_len);
        self.order.push_back(id.clone());
        self.entries.insert(
            id,
            DiskEntry {
                path: final_path,
                salt_digest,
                tokens: payload.tokens.clone(),
                meta,
            },
        );
        self.total_spills = self.total_spills.saturating_add(1);
        Ok(Some(out_meta))
    }

    pub fn lookup_longest_prefix(
        &mut self,
        salt: &CheckpointSalt,
        prompt: &[u32],
    ) -> Result<Option<(usize, CheckpointMeta, SlotCheckpointPayload)>, RuntimeError> {
        if self.max_bytes == 0 || prompt.len() <= 1 || self.entries.is_empty() {
            return Ok(None);
        }
        let wanted_salt = salt.digest();
        let mut candidates: Vec<(usize, String)> = self
            .entries
            .iter()
            .filter(|(_, entry)| {
                entry.salt_digest == wanted_salt
                    && entry.tokens.len() < prompt.len()
                    && prompt.starts_with(&entry.tokens)
            })
            .map(|(id, entry)| (entry.tokens.len(), id.clone()))
            .collect();
        candidates.sort_by_key(|a| std::cmp::Reverse(a.0));

        for (matched_len, id) in candidates {
            let path = match self.entries.get(&id) {
                Some(e) => e.path.clone(),
                None => continue,
            };
            match Self::read_verified(&path, &wanted_salt) {
                Some(payload) => {
                    let now_ms = unix_ms_now();
                    if let Some(entry) = self.entries.get_mut(&id) {
                        entry.meta.hit_count = entry.meta.hit_count.saturating_add(1);
                        entry.meta.last_used_unix_ms = now_ms;
                    }
                    self.touch_lru(&id);
                    self.total_hits = self.total_hits.saturating_add(1);
                    let meta = self.entries.get(&id).expect("entry exists").meta.clone();
                    return Ok(Some((matched_len, meta, payload)));
                }
                None => {
                    self.remove_entry_by_id(&id)?;
                }
            }
        }
        Ok(None)
    }

    fn read_verified(path: &Path, expected_salt: &[u8; 16]) -> Option<SlotCheckpointPayload> {
        let raw = fs::read(path).ok()?;
        if raw.len() < HEADER_BYTES {
            return None;
        }
        if raw[..8] != MAGIC || read_u32_le(&raw[8..12]) != VERSION {
            return None;
        }
        if &raw[12..28] != expected_salt {
            return None;
        }
        let expected_sha = &raw[28..60];
        let meta_len = read_u32_le(&raw[60..64]) as usize;
        let payload_len = read_u64_le(&raw[64..72]) as usize;
        let body_start = HEADER_BYTES;
        let payload_start = body_start.checked_add(meta_len)?;
        let expected_end = payload_start.checked_add(payload_len)?;
        if raw.len() != expected_end {
            return None;
        }

        let actual_sha: [u8; 32] = Sha256::digest(&raw[body_start..expected_end]).into();
        if actual_sha.as_slice() != expected_sha {
            return None;
        }

        let hmeta: HeaderMeta = serde_json::from_slice(&raw[body_start..payload_start]).ok()?;
        let body = &raw[payload_start..expected_end];
        let mut pos = 0usize;
        let k_pages = read_section(body, &mut pos)?.to_vec();
        let v_pages = read_section(body, &mut pos)?.to_vec();
        let gdn_conv = read_section(body, &mut pos)?.to_vec();
        let gdn_s = read_section(body, &mut pos)?.to_vec();
        let hq_residual = read_section(body, &mut pos)?.to_vec();
        if pos != body.len() {
            return None;
        }

        Some(SlotCheckpointPayload {
            backend_kind: hmeta.backend_kind,
            tokens: hmeta.tokens,
            seq_len: hmeta.seq_len,
            num_pages: hmeta.num_pages,
            k_pages,
            v_pages,
            gdn_conv,
            gdn_s,
            hq_residual,
        })
    }

    pub fn list(&self) -> DiskCheckpointSummary {
        let mut checkpoints: Vec<CheckpointMeta> = self
            .order
            .iter()
            .rev()
            .filter_map(|id| self.entries.get(id).map(|e| e.meta.clone()))
            .collect();
        checkpoints.shrink_to_fit();
        DiskCheckpointSummary {
            enabled: self.enabled(),
            root_dir: self.root_dir.display().to_string(),
            budget_bytes: self.max_bytes,
            used_bytes: self.used_bytes,
            count: checkpoints.len(),
            checkpoints,
        }
    }

    pub fn delete(&mut self, id: &str) -> Result<bool, RuntimeError> {
        self.remove_entry_by_id(id)
    }

    pub fn clear(&mut self) -> Result<usize, RuntimeError> {
        let ids: Vec<String> = self.entries.keys().cloned().collect();
        let count = ids.len();
        for id in ids {
            self.remove_entry_by_id(&id)?;
        }
        Ok(count)
    }

    pub fn io_stats(&self) -> (u64, u64) {
        (self.total_hits, self.total_spills)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use danlu_sched::spec::SplitMix64;

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = unix_ms_now();
        let dir = std::env::temp_dir().join(format!(
            "danlu_ckpt_test_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        let _ = fs::remove_dir_all(&dir); // ignore: clean slate before creating test dir.
        dir
    }

    fn make_salt(model_id: &str, quant_tag: &str) -> CheckpointSalt {
        CheckpointSalt {
            model_id: model_id.to_string(),
            arch: "qwen4_moe".to_string(),
            kv_codec: "f32".to_string(),
            num_layers: 4,
            hidden_size: 128,
            max_seq_len: 4096,
            quant_tag: quant_tag.to_string(),
        }
    }

    fn make_payload(tokens: Vec<u32>, seed: u8) -> SlotCheckpointPayload {
        SlotCheckpointPayload {
            backend_kind: 0,
            seq_len: tokens.len(),
            num_pages: 1,
            k_pages: vec![seed; 64],
            v_pages: vec![seed.wrapping_add(1); 64],
            gdn_conv: vec![seed.wrapping_add(2); 16],
            gdn_s: vec![seed.wrapping_add(3); 32],
            hq_residual: vec![seed.wrapping_add(4); 8],
            tokens,
        }
    }

    struct NaiveDiskOracle {
        max_bytes: u64,
        entries: Vec<(CheckpointSalt, SlotCheckpointPayload, u64)>,
    }

    impl NaiveDiskOracle {
        fn new(max_bytes: u64) -> Self {
            Self {
                max_bytes,
                entries: Vec::new(),
            }
        }

        fn total_bytes(&self) -> u64 {
            self.entries.iter().map(|e| e.2).sum()
        }

        fn put(&mut self, salt: CheckpointSalt, payload: SlotCheckpointPayload, size: u64) {
            if size > self.max_bytes || payload.tokens.is_empty() {
                return;
            }
            if let Some(pos) = self
                .entries
                .iter()
                .position(|e| e.0 == salt && e.1.tokens == payload.tokens)
            {
                self.entries.remove(pos);
            }
            while self.total_bytes().saturating_add(size) > self.max_bytes {
                self.entries.pop();
            }
            self.entries.insert(0, (salt, payload, size));
        }

        fn lookup(&mut self, salt: &CheckpointSalt, prompt: &[u32]) -> Option<SlotCheckpointPayload> {
            let best = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, (s, p, _))| {
                    s == salt && p.tokens.len() < prompt.len() && prompt.starts_with(&p.tokens)
                })
                .max_by_key(|(_, (_, p, _))| p.tokens.len())
                .map(|(idx, _)| idx);
            best.map(|idx| {
                let item = self.entries.remove(idx);
                let out = item.1.clone();
                self.entries.insert(0, item);
                out
            })
        }
    }

    #[test]
    fn disk_checkpoint_put_lookup_lru_and_restart_persistence() {
        let dir = temp_dir("lru_restart");
        let salt = make_salt("qwen-local", "f32");
        let p1 = make_payload((1..=64).collect(), 11);
        let p2 = make_payload((1..=128).collect(), 22);
        let p3 = make_payload((500..=564).collect(), 33);

        // First measure actual file byte size so budget fits exactly 2 entries.
        let sample_size = {
            let mut probe = DiskCheckpointStore::open(&dir, 1024 * 1024).unwrap();
            let meta = probe.put(&salt, &p2).unwrap().unwrap();
            probe.clear().unwrap();
            meta.byte_size
        };
        let budget = sample_size * 2 + 128;

        {
            let mut store = DiskCheckpointStore::open(&dir, budget).unwrap();
            let m1 = store.put(&salt, &p1).unwrap().unwrap();
            let m2 = store.put(&salt, &p2).unwrap().unwrap();
            assert_eq!(store.len(), 2);

            // Longer prefix [1..=128] wins over [1..=64] for [1..=130].
            let probe_prompt: Vec<u32> = (1..=130).collect();
            let (matched_len, meta, restored) = store
                .lookup_longest_prefix(&salt, &probe_prompt)
                .unwrap()
                .expect("longest prefix must hit");
            assert_eq!(matched_len, 128);
            assert_eq!(meta.id, m2.id);
            assert_eq!(meta.hit_count, 1);
            assert_eq!(restored, p2);

            // Touching m2 moved m1 to LRU front; putting p3 must evict m1.
            let m3 = store.put(&salt, &p3).unwrap().unwrap();
            assert_eq!(store.len(), 2);
            assert!(store.list().checkpoints.iter().all(|c| c.id != m1.id));
            assert!(store.list().checkpoints.iter().any(|c| c.id == m2.id));
            assert!(store.list().checkpoints.iter().any(|c| c.id == m3.id));
        }

        // Reopen store from disk: entries remain searchable and readable.
        let mut reopened = DiskCheckpointStore::open(&dir, budget).unwrap();
        assert_eq!(reopened.len(), 2);
        let query: Vec<u32> = (1..=140).collect();
        let (matched, _, restored) = reopened
            .lookup_longest_prefix(&salt, &query)
            .unwrap()
            .expect("reopened store must hit");
        assert_eq!(matched, 128);
        assert_eq!(restored, p2);

        // Wrong salt never matches.
        let other_salt = make_salt("qwen-local", "nvfp4");
        assert!(
            reopened
                .lookup_longest_prefix(&other_salt, &query)
                .unwrap()
                .is_none()
        );

        // Delete & clear work cleanly.
        let ids: Vec<String> = reopened
            .list()
            .checkpoints
            .iter()
            .map(|c| c.id.clone())
            .collect();
        assert!(reopened.delete(&ids[0]).unwrap());
        assert!(!reopened.delete(&ids[0]).unwrap());
        assert_eq!(reopened.clear().unwrap(), 1);
        assert!(reopened.is_empty());

        let _ = fs::remove_dir_all(&dir); // ignore: best-effort test cleanup.
    }

    #[test]
    fn disk_checkpoint_corruption_rejected_and_oracle_lru_parity() {
        let dir = temp_dir("corrupt_oracle");
        let salt = make_salt("hybrid-test", "bf16");
        let p = make_payload((10..74).collect(), 77);
        let mut store = DiskCheckpointStore::open(&dir, 1024 * 1024).unwrap();
        let meta = store.put(&salt, &p).unwrap().unwrap();
        let path = dir.join(format!("{}.dlcp", meta.id));

        // Flip 1 byte in payload -> checksum verification must fail and purge file.
        let mut raw = fs::read(&path).unwrap();
        let tail_idx = raw.len() - 1;
        raw[tail_idx] ^= 0x42;
        fs::write(&path, raw).unwrap();

        let query: Vec<u32> = (10..80).collect();
        assert!(store.lookup_longest_prefix(&salt, &query).unwrap().is_none());
        assert!(store.is_empty());
        assert!(!path.exists());
        store.clear().unwrap();

        // Reference oracle parity over fixed-length entries (equal serialized byte size).
        let unit_payload = make_payload((1..=64).collect(), 1);
        let unit_size = store.put(&salt, &unit_payload).unwrap().unwrap().byte_size;
        store.clear().unwrap();
        drop(store);

        let budget = unit_size * 3;
        let mut disk = DiskCheckpointStore::open(&dir, budget).unwrap();
        let mut oracle = NaiveDiskOracle::new(budget);
        let mut rng = SplitMix64(0xDEAD_BEEF_CAFE_0001);

        for step in 0..80u8 {
            let op = rng.next_u64() % 10;
            let prefix_id = (rng.next_u64() % 5) as u32 + 1;
            let tokens: Vec<u32> = (0..64).map(|k| prefix_id * 100 + k).collect();
            if op < 6 {
                let pl = make_payload(tokens, step);
                let disk_meta = disk.put(&salt, &pl).unwrap().unwrap();
                oracle.put(salt.clone(), pl, disk_meta.byte_size);
            } else {
                let mut query = tokens;
                query.push(999_999);
                let got_d = disk
                    .lookup_longest_prefix(&salt, &query)
                    .unwrap()
                    .map(|(_, _, p)| p);
                let got_o = oracle.lookup(&salt, &query);
                assert_eq!(got_d, got_o, "oracle mismatch at step {step}");
            }
            assert_eq!(disk.len(), oracle.entries.len());
            assert_eq!(disk.used_bytes(), oracle.total_bytes());
        }

        let _ = fs::remove_dir_all(&dir); // ignore: best-effort test cleanup.
    }
}

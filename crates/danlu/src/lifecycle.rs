use crate::chat_template::{
    ChatTemplateFamily, ResolvedChatTemplate, detect_template_family, resolve_chat_template,
};
use crate::draft_compat::{DrafterKind, validate_draft_compatibility};
use crate::pull::{
    ResolveHfOptions, bitmap_path_for, fetch_hf_metadata_only, is_auxiliary_gguf_path,
    is_mtp_gguf_path, parse_hf_spec, part_path_for, resolve_and_pull_hf,
};
use danlu_ir::model::{ArchitectureKind, ModelConfig};
use danlu_ir::vram::{HostHardwareProfile, VramPlan, load_config_from_dir, plan_vram};
use danlu_quant::Tokenizer;
use danlu_quant::checkpoint::{GgufArchive, TensorSource};
use danlu_runtime::{
    BackendPreference, LoadedModel, RuntimeError, ThinkingTags, UnifiedOptions,
    detect_thinking_tags,
};
use danlu_verify::automaton::TokTrie;
use futures_util::Stream;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio::sync::{Mutex as AsyncMutex, Notify};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SupervisorState {
    Serving,
    Switching,
    Unloading,
    Unloaded,
    Loading,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SwitchStage {
    Gate,
    CpuPrepare,
    Drain,
    TeardownAndJoin,
    Load,
    FallbackReload,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelTarget {
    Path(PathBuf),
    Synthetic(ArchitectureKind),
    Hf(String),
    WithDraft {
        target: Box<ModelTarget>,
        draft: String,
    },
}

impl ModelTarget {
    pub fn parse(spec: &str, force_synthetic: bool) -> Self {
        let trimmed = spec.trim();
        match trimmed {
            "synthetic" | "synthetic:dense" => Self::Synthetic(ArchitectureKind::DenseTransformer),
            "synthetic:moe" => Self::Synthetic(ArchitectureKind::MixtureOfExperts),
            "synthetic:hybrid" | "synthetic:gdn" => {
                Self::Synthetic(ArchitectureKind::HybridAttentionGdn)
            }
            _ if force_synthetic => Self::Synthetic(ArchitectureKind::DenseTransformer),
            other => match crate::local_models::resolve_local_spec(other) {
                Ok(crate::local_models::LocalResolution::Local { path, .. }) => Self::Path(path),
                Ok(crate::local_models::LocalResolution::Passthrough(passthru)) => {
                    if parse_hf_spec(&passthru).is_some() {
                        Self::Hf(passthru)
                    } else {
                        Self::Path(PathBuf::from(passthru))
                    }
                }
                Err(_) => {
                    if parse_hf_spec(other).is_some() {
                        Self::Hf(other.to_string())
                    } else {
                        Self::Path(PathBuf::from(other))
                    }
                }
            },
        }
    }

    pub fn parse_with_draft(spec: &str, draft: Option<&str>, force_synthetic: bool) -> Self {
        let base = Self::parse(spec, force_synthetic);
        match draft.map(str::trim).filter(|s| !s.is_empty()) {
            Some(d) => {
                let resolved_d = match crate::local_models::resolve_local_spec(d) {
                    Ok(crate::local_models::LocalResolution::Local { path, .. }) => {
                        path.to_string_lossy().into_owned()
                    }
                    Ok(crate::local_models::LocalResolution::Passthrough(s)) => s,
                    Err(_) => d.to_string(),
                };
                Self::WithDraft {
                    target: Box::new(base),
                    draft: resolved_d,
                }
            }
            None => base,
        }
    }

    pub fn display_id(&self) -> String {
        match self {
            Self::Path(p) => p
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .unwrap_or_else(|| p.display().to_string()),
            Self::Synthetic(ArchitectureKind::DenseTransformer) => "synthetic-dense".into(),
            Self::Synthetic(ArchitectureKind::MixtureOfExperts) => "synthetic-moe".into(),
            Self::Synthetic(ArchitectureKind::HybridAttentionGdn) => "synthetic-hybrid-gdn".into(),
            Self::Hf(raw) => parse_hf_spec(raw)
                .map(|s| s.repo_id)
                .unwrap_or_else(|| raw.clone()),
            Self::WithDraft { target, .. } => target.display_id(),
        }
    }
}

#[derive(Debug)]
pub enum LifecycleError {
    NoModelConfigured,
    Failed(String),
    PrepareFailed { id: String, detail: String },
    LoadFailed { id: String, detail: String },
    SwitchedBackAfterLoadFailure {
        next_id: String,
        prev_id: String,
        detail: String,
    },
    Runtime(RuntimeError),
    Verify(danlu_verify::VerifyError),
    Join(String),
}

impl std::fmt::Display for LifecycleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoModelConfigured => write!(f, "no model configured"),
            Self::Failed(msg) => write!(f, "supervisor is in failed state: {msg}"),
            Self::PrepareFailed { id, detail } => {
                write!(f, "cpu prepare failed for {id}: {detail}")
            }
            Self::LoadFailed { id, detail } => write!(f, "model load failed for {id}: {detail}"),
            Self::SwitchedBackAfterLoadFailure {
                next_id,
                prev_id,
                detail,
            } => write!(
                f,
                "model switch to {next_id} failed ({detail}); restored previous model {prev_id}"
            ),
            Self::Runtime(err) => write!(f, "runtime error: {err}"),
            Self::Verify(err) => write!(f, "verify error: {err}"),
            Self::Join(msg) => write!(f, "task join error: {msg}"),
        }
    }
}

impl std::error::Error for LifecycleError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Runtime(e) => Some(e),
            Self::Verify(e) => Some(e),
            _ => None,
        }
    }
}

impl From<RuntimeError> for LifecycleError {
    fn from(err: RuntimeError) -> Self {
        Self::Runtime(err)
    }
}

impl From<danlu_verify::VerifyError> for LifecycleError {
    fn from(err: danlu_verify::VerifyError) -> Self {
        Self::Verify(err)
    }
}

enum BatchDecodeReply {
    Greedy(u32),
    TopK(Vec<f32>, Vec<u32>),
}

struct PendingBatchDecode {
    slot: u32,
    token: u32,
    want_topk: usize,
    reply: std::sync::mpsc::SyncSender<Result<BatchDecodeReply, String>>,
}

#[derive(Default)]
struct BatchQueueState {
    pending: Vec<PendingBatchDecode>,
    waiting_prefills: usize,
    running: bool,
    last_was_prefill: bool,
}

pub struct ActiveModel {
    pub id: String,
    pub target: ModelTarget,
    pub model: Mutex<LoadedModel>,
    pub draft_model: Option<Mutex<LoadedModel>>,
    pub draft_id: Option<String>,
    pub config: ModelConfig,
    pub vram_plan: VramPlan,
    pub trie: Arc<TokTrie>,
    pub template_family: ChatTemplateFamily,
    pub chat_template: ResolvedChatTemplate,
    pub thinking_tags: ThinkingTags,
    pub max_slots: usize,
    pub supports_batch_decode: bool,
    pub draft_policy: danlu_sched::spec::DraftPolicyKind,
    slot_pool: Mutex<Vec<u32>>,
    slot_cv: Condvar,
    batch_queue: Mutex<BatchQueueState>,
    batch_cv: Condvar,
}

fn read_template_files(base_dir: Option<&Path>) -> (Option<String>, Option<String>) {
    let Some(dir) = base_dir else {
        return (None, None);
    };
    let search_dir = if dir.is_dir() {
        dir
    } else {
        dir.parent().unwrap_or_else(|| Path::new("."))
    };
    let tok_cfg = ["tokenizer_config.json", "tokenizer-compat/tokenizer_config.json"]
        .into_iter()
        .find_map(|rel| std::fs::read_to_string(search_dir.join(rel)).ok());
    let jinja = ["chat_template.jinja", "tokenizer-compat/chat_template.jinja"]
        .into_iter()
        .find_map(|rel| std::fs::read_to_string(search_dir.join(rel)).ok());
    (tok_cfg, jinja)
}

impl ActiveModel {
    pub fn from_loaded(
        id: String,
        target: ModelTarget,
        loaded: LoadedModel,
    ) -> Result<Self, LifecycleError> {
        let base_dir = match &target {
            ModelTarget::Path(p) => Some(p.clone()),
            ModelTarget::WithDraft { target: inner, .. } => match inner.as_ref() {
                ModelTarget::Path(p) => Some(p.clone()),
                _ => None,
            },
            _ => None,
        };
        Self::from_loaded_with_parts(id, target, loaded, base_dir.as_deref(), None)
    }

    pub fn from_loaded_with_parts(
        id: String,
        target: ModelTarget,
        loaded: LoadedModel,
        resolved_path: Option<&Path>,
        draft_loaded: Option<(String, LoadedModel)>,
    ) -> Result<Self, LifecycleError> {
        let config = loaded.config().clone();
        let vram_plan = loaded.vram_plan().clone();
        let trie = build_tok_trie(loaded.tokenizer(), &config.eos_token_ids)?;
        let (tok_cfg, standalone_jinja) = read_template_files(resolved_path);
        let chat_template = resolve_chat_template(
            &config,
            tok_cfg.as_deref(),
            loaded.gguf_chat_template(),
            standalone_jinja.as_deref(),
        );
        let template_family = if chat_template.jinja_source.is_some() {
            chat_template.family
        } else {
            detect_template_family(&config, tok_cfg.as_deref())
        };
        let (custom_open, custom_close) = if chat_template
            .jinja_source
            .as_deref()
            .is_some_and(|s| s.contains("<|channel>thought"))
        {
            (Some("<|channel>thought\n"), Some("<channel|>"))
        } else {
            (None, None)
        };
        let thinking_tags = detect_thinking_tags(
            loaded.tokenizer(),
            chat_template.jinja_source.as_deref(),
            custom_open,
            custom_close,
        );
        let max_slots = loaded.max_slots().clamp(1, 32);
        let supports_batch_decode = loaded.supports_batch_decode();
        let free_slots: Vec<u32> = (0..max_slots as u32).rev().collect();
        let (draft_id, draft_model) = match draft_loaded {
            Some((d_id, d_model)) => (Some(d_id), Some(Mutex::new(d_model))),
            None => (None, None),
        };
        Ok(Self {
            id,
            target,
            model: Mutex::new(loaded),
            draft_model,
            draft_id,
            config,
            vram_plan,
            trie,
            template_family,
            chat_template,
            thinking_tags,
            max_slots,
            supports_batch_decode,
            draft_policy: danlu_sched::spec::DraftPolicyKind::Voi,
            slot_pool: Mutex::new(free_slots),
            slot_cv: Condvar::new(),
            batch_queue: Mutex::new(BatchQueueState::default()),
            batch_cv: Condvar::new(),
        })
    }

    pub fn slot_counts(&self) -> (usize, usize) {
        let free = self
            .slot_pool
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .len();
        (self.max_slots.saturating_sub(free), self.max_slots)
    }

    pub fn checkout_slot(&self) -> u32 {
        let mut guard = self.slot_pool.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some(slot) = guard.pop() {
                return slot;
            }
            guard = self.slot_cv.wait(guard).unwrap_or_else(|p| p.into_inner());
        }
    }

    pub fn return_slot(&self, slot: u32) {
        let mut guard = self.slot_pool.lock().unwrap_or_else(|p| p.into_inner());
        guard.push(slot);
        self.slot_cv.notify_one();
    }

    /// Runs a prefill turn cooperatively with `submit_batch_decode_greedy` so newly arriving
    /// requests never starve behind an active decode loop and long chunked prefills alternate
    /// fairly with active decode batches.
    pub fn run_prefill_turn<T, F>(&self, f: F) -> Result<T, String>
    where
        F: FnOnce(&mut LoadedModel) -> Result<T, String>,
    {
        let mut q = self.batch_queue.lock().unwrap_or_else(|p| p.into_inner());
        q.waiting_prefills += 1;
        while q.running || (q.last_was_prefill && !q.pending.is_empty()) {
            q = self.batch_cv.wait(q).unwrap_or_else(|p| p.into_inner());
        }
        q.waiting_prefills -= 1;
        q.running = true;
        q.last_was_prefill = true;
        drop(q);

        let res = {
            let mut model = self.model.lock().unwrap_or_else(|p| p.into_inner());
            f(&mut model)
        };

        let mut q = self.batch_queue.lock().unwrap_or_else(|p| p.into_inner());
        q.running = false;
        self.batch_cv.notify_all();
        res
    }

    fn submit_batch_decode_inner(
        &self,
        slot: u32,
        token: u32,
        want_topk: usize,
    ) -> Result<BatchDecodeReply, String> {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let mut q = self.batch_queue.lock().unwrap_or_else(|p| p.into_inner());
        q.pending.push(PendingBatchDecode {
            slot,
            token,
            want_topk,
            reply: tx,
        });
        self.batch_cv.notify_all();
        loop {
            if let Ok(res) = rx.try_recv() {
                return res;
            }
            if !q.running
                && (q.waiting_prefills == 0 || q.last_was_prefill)
                && !q.pending.is_empty()
            {
                let target_batch = self.slot_counts().0.clamp(1, 8);
                if target_batch > 1 && q.pending.len() < target_batch {
                    let deadline = Instant::now() + Duration::from_micros(250);
                    while !q.running
                        && (q.waiting_prefills == 0 || q.last_was_prefill)
                        && q.pending.len() < target_batch
                    {
                        let rem = deadline.saturating_duration_since(Instant::now());
                        if rem.is_zero() {
                            break;
                        }
                        let (next_q, timeout) = self
                            .batch_cv
                            .wait_timeout(q, rem)
                            .unwrap_or_else(|p| p.into_inner());
                        q = next_q;
                        if timeout.timed_out() {
                            break;
                        }
                    }
                    if q.running
                        || (q.waiting_prefills > 0 && !q.last_was_prefill)
                        || q.pending.is_empty()
                    {
                        continue;
                    }
                }
                q.running = true;
                q.last_was_prefill = false;
                let take = q.pending.len().min(8);
                let batch: Vec<PendingBatchDecode> = q.pending.drain(..take).collect();
                drop(q);

                let pairs: Vec<(u32, u32)> = batch.iter().map(|p| (p.slot, p.token)).collect();
                let max_k = batch.iter().map(|p| p.want_topk).max().unwrap_or(0);
                if max_k == 0 {
                    let batch_res = {
                        let mut model = self.model.lock().unwrap_or_else(|p| p.into_inner());
                        model.decode_batch_greedy(&pairs)
                    };
                    match batch_res {
                        Ok(toks) => {
                            for (item, tok) in batch.into_iter().zip(toks) {
                                let _ = item.reply.send(Ok(BatchDecodeReply::Greedy(tok))); // ignore: receiver may have dropped
                            }
                        }
                        Err(err) => {
                            let msg = err.to_string();
                            for item in batch {
                                let _ = item.reply.send(Err(msg.clone())); // ignore: receiver may have dropped
                            }
                        }
                    }
                } else {
                    let k_bucket = if max_k <= 64 { 64 } else { 128 };
                    let batch_res = {
                        let mut model = self.model.lock().unwrap_or_else(|p| p.into_inner());
                        model.decode_batch_topk(&pairs, k_bucket)
                    };
                    match batch_res {
                        Ok(rows) => {
                            for (item, (scores, ids)) in batch.into_iter().zip(rows) {
                                let reply = if item.want_topk == 0 {
                                    BatchDecodeReply::Greedy(ids.first().copied().unwrap_or(0))
                                } else {
                                    BatchDecodeReply::TopK(scores, ids)
                                };
                                let _ = item.reply.send(Ok(reply)); // ignore: receiver may have dropped
                            }
                        }
                        Err(err) => {
                            let msg = err.to_string();
                            for item in batch {
                                let _ = item.reply.send(Err(msg.clone())); // ignore: receiver may have dropped
                            }
                        }
                    }
                }

                q = self.batch_queue.lock().unwrap_or_else(|p| p.into_inner());
                q.running = false;
                self.batch_cv.notify_all();
            } else {
                q = self.batch_cv.wait(q).unwrap_or_else(|p| p.into_inner());
            }
        }
    }

    /// Cooperative leader-follower batch decode for greedy steps across concurrent slots.
    /// Executes with zero wait delay for `B=1` and coalesces up to 8 ready slots per GPU step.
    pub fn submit_batch_decode_greedy(&self, slot: u32, token: u32) -> Result<u32, String> {
        match self.submit_batch_decode_inner(slot, token, 0)? {
            BatchDecodeReply::Greedy(tok) => Ok(tok),
            BatchDecodeReply::TopK(_, ids) => Ok(ids.first().copied().unwrap_or(0)),
        }
    }

    /// Cooperative leader-follower batch decode returning top-K candidate scores and token IDs.
    /// Coalesces cleanly with both greedy and sampled requests in the same GPU step.
    pub fn submit_batch_decode_topk(
        &self,
        slot: u32,
        token: u32,
        k_top: usize,
    ) -> Result<(Vec<f32>, Vec<u32>), String> {
        let k = k_top.clamp(1, 128);
        match self.submit_batch_decode_inner(slot, token, k)? {
            BatchDecodeReply::TopK(scores, ids) => Ok((scores, ids)),
            BatchDecodeReply::Greedy(tok) => Ok((vec![0.0], vec![tok])),
        }
    }
}

pub fn build_tok_trie(tok: &Tokenizer, eos_ids: &[u32]) -> Result<Arc<TokTrie>, LifecycleError> {
    let vocab = tok.vocab_size();
    let mut tokens = Vec::with_capacity(vocab);
    for id in 0..vocab as u32 {
        tokens.push(tok.token_bytes(id).unwrap_or(&[]).to_vec());
    }
    let mut eos: Vec<u32> = eos_ids
        .iter()
        .copied()
        .filter(|&id| (id as usize) < vocab)
        .collect();
    if eos.is_empty()
        && let Some(e) = tok.eos_id()
        && (e as usize) < vocab
    {
        eos.push(e);
    }
    Ok(Arc::new(TokTrie::from_bytes(tokens, &eos)?))
}

/// Discovers a ready companion `MTP/*dflash*.gguf` or `MTP/*mtp*.gguf` speculative head file
/// alongside a downloaded GGUF/Safetensors snapshot or checkpoint file, skipping incomplete
/// `.part`/`.bitmap` transfers.
pub fn discover_companion_mtp_gguf(target_path: &Path) -> Option<PathBuf> {
    let base_dir = if target_path.is_file() {
        target_path.parent()?
    } else {
        target_path
    };
    if !base_dir.is_dir() {
        return None;
    }

    let mut scan_roots = vec![base_dir.to_path_buf()];
    if target_path.is_file()
        && let Some(parent_dir) = base_dir.parent()
        && parent_dir.is_dir()
    {
        scan_roots.push(parent_dir.to_path_buf());
    }

    let mut seen_dirs: std::collections::BTreeSet<PathBuf> = std::collections::BTreeSet::new();
    let mut scan_pairs: Vec<(PathBuf, PathBuf)> = Vec::new();
    for root in scan_roots {
        if root == base_dir && seen_dirs.insert(root.clone()) {
            scan_pairs.push((root.clone(), root.clone()));
        }
        if let Ok(rd) = std::fs::read_dir(&root) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_dir()
                    && p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| {
                            n.eq_ignore_ascii_case("mtp")
                                || n.eq_ignore_ascii_case("dflash")
                                || n.eq_ignore_ascii_case("dflash2")
                        })
                    && seen_dirs.insert(p.clone())
                {
                    scan_pairs.push((root.clone(), p));
                }
            }
        }
    }

    let mut seen_files: std::collections::BTreeSet<PathBuf> = std::collections::BTreeSet::new();
    let mut candidates: Vec<PathBuf> = Vec::new();
    for (root, dir) in scan_pairs {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let Ok(rel) = p.strip_prefix(&root) else {
                continue;
            };
            let Some(rel_str) = rel.to_str() else {
                continue;
            };
            if is_mtp_gguf_path(rel_str)
                && !part_path_for(&p).exists()
                && !bitmap_path_for(&p).exists()
                && seen_files.insert(p.clone())
            {
                candidates.push(p);
            }
        }
    }

    if candidates.is_empty() {
        return None;
    }
    candidates.sort_by(|a, b| {
        let rank = |p: &Path| -> (u8, u8, bool, String) {
            let s = p.to_string_lossy().to_ascii_lowercase();
            let kind_rank = if s.contains("dflash") { 0 } else { 1 };
            let q_rank = if s.contains("q8_0") {
                0
            } else if s.contains("bf16") {
                1
            } else if s.contains("f16") {
                2
            } else {
                3
            };
            let not_first_shard = s.contains("-of-") && !s.contains("-00001-of-");
            (kind_rank, q_rank, not_first_shard, s)
        };
        rank(a).cmp(&rank(b))
    });
    candidates.into_iter().next()
}

#[derive(Clone, Debug)]
pub struct PreparedModel {
    pub id: String,
    pub target: ModelTarget,
    pub resolved_target: Option<PathBuf>,
    pub resolved_draft: Option<(String, PathBuf, DrafterKind)>,
}

pub trait EngineSlot: Send + Sync {
    fn prepare(
        &self,
        id: &str,
        target: &ModelTarget,
        hw: &HostHardwareProfile,
    ) -> Result<PreparedModel, LifecycleError>;

    fn load(
        &self,
        prepared: PreparedModel,
        hw: &HostHardwareProfile,
    ) -> Result<ActiveModel, LifecycleError>;
}

#[derive(Clone, Debug)]
pub struct LiveModelLoader {
    pub qwen4_opts: danlu_runtime::qwen4::Qwen4Options,
    pub unified_opts: UnifiedOptions,
    pub backend: BackendPreference,
    pub resolve_opts: ResolveHfOptions,
    pub strict_vram: bool,
    pub draft_policy: danlu_sched::spec::DraftPolicyKind,
}

impl Default for LiveModelLoader {
    fn default() -> Self {
        Self {
            qwen4_opts: danlu_runtime::qwen4::Qwen4Options::default(),
            unified_opts: UnifiedOptions::default(),
            backend: BackendPreference::Auto,
            resolve_opts: ResolveHfOptions::default(),
            strict_vram: false,
            draft_policy: danlu_sched::spec::DraftPolicyKind::Voi,
        }
    }
}

impl LiveModelLoader {
    pub fn with_qwen4_options(qwen4_opts: danlu_runtime::qwen4::Qwen4Options) -> Self {
        Self {
            qwen4_opts,
            ..Self::default()
        }
    }

    pub fn with_options(
        qwen4_opts: danlu_runtime::qwen4::Qwen4Options,
        unified_opts: UnifiedOptions,
    ) -> Self {
        Self {
            qwen4_opts,
            unified_opts,
            ..Self::default()
        }
    }
}

pub fn block_on_async<F>(fut: F) -> Result<F::Output, LifecycleError>
where
    F: std::future::Future + Send,
    F::Output: Send,
{
    if tokio::runtime::Handle::try_current().is_ok() {
        // Run inside a scoped thread so current_thread tests and spawn_blocking workers never panic or deadlock.
        std::thread::scope(|s| {
            s.spawn(move || -> Result<F::Output, LifecycleError> {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| LifecycleError::Join(e.to_string()))?;
                Ok(rt.block_on(fut))
            })
            .join()
            .map_err(|_| LifecycleError::Join("async bridge thread panicked".into()))?
        })
    } else {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| LifecycleError::Join(e.to_string()))?;
        Ok(rt.block_on(fut))
    }
}

fn find_gguf_for_config(dir: &Path) -> Option<PathBuf> {
    let mut primary = Vec::new();
    let mut fallback = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if !p
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                || part_path_for(&p).exists()
                || bitmap_path_for(&p).exists()
            {
                continue;
            }
            let rel = p
                .strip_prefix(dir)
                .ok()
                .and_then(|r| r.to_str())
                .unwrap_or("");
            if is_auxiliary_gguf_path(rel) {
                fallback.push(p);
            } else {
                primary.push(p);
            }
        }
    }
    let mut chosen = if primary.is_empty() { fallback } else { primary };
    chosen.sort_by(|a, b| {
        let rel_a = a.strip_prefix(dir).ok().and_then(|r| r.to_str()).unwrap_or("");
        let rel_b = b.strip_prefix(dir).ok().and_then(|r| r.to_str()).unwrap_or("");
        let nested_a = rel_a.contains('/') || rel_a.contains('\\');
        let nested_b = rel_b.contains('/') || rel_b.contains('\\');
        nested_a.cmp(&nested_b).then_with(|| a.cmp(b))
    });
    chosen
        .iter()
        .find(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.contains("-00001-of-"))
        })
        .or_else(|| chosen.first())
        .cloned()
}

fn inspect_target_config(path: &Path) -> Result<Option<ModelConfig>, String> {
    if path.is_file() {
        let gguf = GgufArchive::open(path).map_err(|e| e.to_string())?;
        return Ok(gguf.model_config().cloned());
    }
    if path.is_dir() {
        if path.join("config.json").is_file() {
            let cfg = load_config_from_dir(path).map_err(|e| e.to_string())?;
            return Ok(Some(cfg));
        }
        if let Some(gguf_path) = find_gguf_for_config(path) {
            let gguf = GgufArchive::open(&gguf_path).map_err(|e| e.to_string())?;
            return Ok(gguf.model_config().cloned());
        }
    }
    Ok(None)
}

impl EngineSlot for LiveModelLoader {
    fn prepare(
        &self,
        id: &str,
        target: &ModelTarget,
        hw: &HostHardwareProfile,
    ) -> Result<PreparedModel, LifecycleError> {
        let (base_target, draft_opt) = match target {
            ModelTarget::WithDraft { target, draft } => (target.as_ref(), Some(draft.as_str())),
            other => (other, None),
        };

        let resolved_target = match base_target {
            ModelTarget::Synthetic(_) => {
                if draft_opt.is_some() {
                    return Err(LifecycleError::PrepareFailed {
                        id: id.to_string(),
                        detail: "draft model cannot be paired with synthetic target".into(),
                    });
                }
                None
            }
            ModelTarget::Path(path) => {
                if !path.exists() {
                    return Err(LifecycleError::PrepareFailed {
                        id: id.to_string(),
                        detail: format!("model path does not exist: {}", path.display()),
                    });
                }
                if path.is_dir() && path.join("config.json").exists() {
                    load_config_from_dir(path).map_err(|e| LifecycleError::PrepareFailed {
                        id: id.to_string(),
                        detail: e.to_string(),
                    })?;
                }
                Some(path.clone())
            }
            ModelTarget::Hf(raw) => {
                let spec = parse_hf_spec(raw).ok_or_else(|| LifecycleError::PrepareFailed {
                    id: id.to_string(),
                    detail: format!("invalid HF model spec {raw:?}"),
                })?;
                let snapshot = block_on_async(resolve_and_pull_hf(&spec, &self.resolve_opts))?
                    .map_err(|e| LifecycleError::PrepareFailed {
                        id: id.to_string(),
                        detail: e.to_string(),
                    })?;
                Some(snapshot)
            }
            ModelTarget::WithDraft { .. } => {
                return Err(LifecycleError::PrepareFailed {
                    id: id.to_string(),
                    detail: "nested draft model target is unsupported".into(),
                });
            }
        };

        if self.strict_vram
            && let Some(tp) = resolved_target.as_ref()
            && hw.cards.iter().any(|c| c.total_vram_bytes > 0)
            && let Ok(Some(cfg)) = inspect_target_config(tp)
            && let Ok(plan) = plan_vram(&cfg, hw, None)
            && !plan.fits_in_vram
        {
            return Err(LifecycleError::PrepareFailed {
                id: id.to_string(),
                detail: format!("strict_vram rejected target {id}: estimated VRAM exceeds budget"),
            });
        }

        let resolved_draft = if let Some(draft_raw) = draft_opt {
            let target_path = resolved_target.as_ref().ok_or_else(|| {
                LifecycleError::PrepareFailed {
                    id: id.to_string(),
                    detail: "draft model requires a resolved target model path".into(),
                }
            })?;

            let resolved_draft_input = crate::local_models::resolve_local_spec(draft_raw)
                .map_err(|e| LifecycleError::PrepareFailed {
                    id: id.to_string(),
                    detail: e.to_string(),
                })?;
            let (draft_hf, draft_meta_path, draft_display_override) = match resolved_draft_input {
                crate::local_models::LocalResolution::Local { path, display_name } => {
                    (None, path, Some(display_name))
                }
                crate::local_models::LocalResolution::Passthrough(passthru) => {
                    let draft_hf = parse_hf_spec(&passthru);
                    let draft_meta_path = if let Some(ref dspec) = draft_hf {
                        block_on_async(fetch_hf_metadata_only(dspec, &self.resolve_opts))?
                            .map_err(|e| LifecycleError::PrepareFailed {
                                id: id.to_string(),
                                detail: format!("fetch draft metadata for {draft_raw}: {e}"),
                            })?
                    } else {
                        let p = PathBuf::from(&passthru);
                        if !p.exists() {
                            return Err(LifecycleError::PrepareFailed {
                                id: id.to_string(),
                                detail: format!("draft path does not exist: {}", p.display()),
                            });
                        }
                        p
                    };
                    (draft_hf, draft_meta_path, None)
                }
            };

            // Validate compatibility and VRAM budget BEFORE downloading drafter weights.
            let report = validate_draft_compatibility(target_path, &draft_meta_path, hw)
                .map_err(|detail| LifecycleError::PrepareFailed {
                    id: id.to_string(),
                    detail,
                })?;
            if !report.is_ok() {
                return Err(LifecycleError::PrepareFailed {
                    id: id.to_string(),
                    detail: report.errors.join("; "),
                });
            }
            for warn in &report.warnings {
                tracing::warn!(target = id, draft = draft_raw, "{warn}");
            }
            if self.strict_vram
                && report
                    .warnings
                    .iter()
                    .any(|w| w.contains("VRAM") || w.contains("memory"))
            {
                return Err(LifecycleError::PrepareFailed {
                    id: id.to_string(),
                    detail: format!(
                        "strict_vram rejected draft {draft_raw}: {}",
                        report.warnings.join("; ")
                    ),
                });
            }

            let draft_final_path = if let Some(ref dspec) = draft_hf {
                block_on_async(resolve_and_pull_hf(dspec, &self.resolve_opts))?.map_err(|e| {
                    LifecycleError::PrepareFailed {
                        id: id.to_string(),
                        detail: format!("download draft weights for {draft_raw}: {e}"),
                    }
                })?
            } else {
                draft_meta_path
            };
            let draft_name = draft_display_override
                .or_else(|| draft_hf.map(|s| s.repo_id))
                .unwrap_or_else(|| draft_raw.to_string());
            Some((draft_name, draft_final_path, report.kind))
        } else if let Some(ref target_path) = resolved_target
            && let Some(mtp_path) = discover_companion_mtp_gguf(target_path)
        {
            tracing::info!(
                target = id,
                mtp_path = %mtp_path.display(),
                "discovered companion MTP GGUF sidecar"
            );
            Some(("companion-mtp".to_string(), mtp_path, DrafterKind::BuiltinMtp))
        } else {
            None
        };

        Ok(PreparedModel {
            id: id.to_string(),
            target: target.clone(),
            resolved_target,
            resolved_draft,
        })
    }

    fn load(
        &self,
        prepared: PreparedModel,
        hw: &HostHardwareProfile,
    ) -> Result<ActiveModel, LifecycleError> {
        let base_target = match &prepared.target {
            ModelTarget::WithDraft { target, .. } => target.as_ref(),
            other => other,
        };

        let mut qwen4_opts = self.qwen4_opts.clone();
        let mut unified_opts = self.unified_opts.clone();
        let mut standalone_draft_spec: Option<(String, PathBuf)> = None;
        if let Some((draft_name, draft_path, kind)) = &prepared.resolved_draft {
            match kind {
                DrafterKind::DFlash2 => {
                    qwen4_opts.dflash_dir = Some(draft_path.clone());
                    if unified_opts.spec_enabled {
                        unified_opts.dflash_dir = Some(draft_path.clone());
                    }
                }
                DrafterKind::StandaloneLlm => {
                    standalone_draft_spec = Some((draft_name.clone(), draft_path.clone()));
                }
                DrafterKind::BuiltinMtp => {
                    if unified_opts.spec_enabled {
                        unified_opts.companion_mtp_path = Some(draft_path.clone());
                    }
                    if qwen4_opts.spec_enabled {
                        qwen4_opts.companion_mtp_path = Some(draft_path.clone());
                    }
                }
                DrafterKind::Eagle3 => {}
            }
        }

        let loaded = match (base_target, prepared.resolved_target.as_deref()) {
            (ModelTarget::Synthetic(arch), _) => {
                LoadedModel::synthetic_tiny_with_backend(*arch, hw, self.backend)
            }
            (_, Some(path))
                if self.backend != BackendPreference::Cpu
                    && crate::qwen4_cli::is_qwen4_model_dir(path) =>
            {
                let has_gpu = hw.cards.iter().any(|c| c.total_vram_bytes > 0);
                let has_cuda =
                    danlu_quant::probe_cuda_device(unified_opts.device_ordinal).is_some();
                let has_metal = usize::try_from(unified_opts.device_ordinal)
                    .ok()
                    .and_then(danlu_quant::probe_metal_device)
                    .is_some();
                let want_cuda = self.backend == BackendPreference::Cuda
                    || (self.backend == BackendPreference::Auto && has_gpu && has_cuda);
                let want_metal = self.backend == BackendPreference::Metal
                    || (self.backend == BackendPreference::Auto && has_gpu && !want_cuda && has_metal);
                if want_cuda {
                    LoadedModel::open_qwen4(path, qwen4_opts, hw)
                } else if want_metal {
                    if !has_metal {
                        Err(RuntimeError::MetalUnavailable(
                            "no Metal device available for Qwen4 MSL backend".into(),
                        ))
                    } else {
                        LoadedModel::open_qwen4_metal(path, qwen4_opts, hw)
                    }
                } else {
                    LoadedModel::open_path_with_options(
                        path,
                        hw,
                        self.backend,
                        unified_opts.clone(),
                    )
                }
            }
            (_, Some(path)) => LoadedModel::open_path_with_options(
                path,
                hw,
                self.backend,
                unified_opts.clone(),
            ),
            (_, None) => Err(RuntimeError::InvalidArgument(
                "missing resolved target model path".into(),
            )),
        }
        .map_err(|e| LifecycleError::LoadFailed {
            id: prepared.id.clone(),
            detail: e.to_string(),
        })?;

        let draft_loaded = if let Some((draft_name, draft_path)) = standalone_draft_spec {
            let mut draft_opts = self.unified_opts.clone();
            draft_opts.max_slots = 1;
            let draft_model = LoadedModel::open_path_with_options(
                &draft_path,
                hw,
                self.backend,
                draft_opts,
            )
            .map_err(|e| LifecycleError::LoadFailed {
                id: prepared.id.clone(),
                detail: format!("load draft model {draft_name}: {e}"),
            })?;
            Some((draft_name, draft_model))
        } else {
            None
        };

        if matches!(base_target, ModelTarget::Path(_))
            && let Some(ref path) = prepared.resolved_target
        {
            crate::local_models::auto_remember_local_path(path);
        }

        let mut active = ActiveModel::from_loaded_with_parts(
            prepared.id,
            prepared.target,
            loaded,
            prepared.resolved_target.as_deref(),
            draft_loaded,
        )?;
        active.draft_policy = self.draft_policy;
        Ok(active)
    }
}

pub struct SyntheticTestLoader {
    pub prepare_fail_targets: Mutex<HashSet<String>>,
    pub load_fail_targets: Mutex<HashSet<String>>,
    pub load_delay: Duration,
}

impl SyntheticTestLoader {
    pub fn new() -> Self {
        Self {
            prepare_fail_targets: Mutex::new(HashSet::new()),
            load_fail_targets: Mutex::new(HashSet::new()),
            load_delay: Duration::ZERO,
        }
    }

    pub fn fail_load_for(&self, id: &str) {
        let mut guard = self
            .load_fail_targets
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        guard.insert(id.to_string());
    }

    pub fn clear_failures(&self) {
        self.prepare_fail_targets
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        self.load_fail_targets
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
    }
}

impl Default for SyntheticTestLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineSlot for SyntheticTestLoader {
    fn prepare(
        &self,
        id: &str,
        target: &ModelTarget,
        _hw: &HostHardwareProfile,
    ) -> Result<PreparedModel, LifecycleError> {
        let should_fail = self
            .prepare_fail_targets
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(id);
        if should_fail {
            return Err(LifecycleError::PrepareFailed {
                id: id.to_string(),
                detail: "injected CPU prepare failure".into(),
            });
        }
        Ok(PreparedModel {
            id: id.to_string(),
            target: target.clone(),
            resolved_target: None,
            resolved_draft: None,
        })
    }

    fn load(
        &self,
        prepared: PreparedModel,
        hw: &HostHardwareProfile,
    ) -> Result<ActiveModel, LifecycleError> {
        if !self.load_delay.is_zero() {
            std::thread::sleep(self.load_delay);
        }
        let should_fail = self
            .load_fail_targets
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(&prepared.id);
        if should_fail {
            return Err(LifecycleError::LoadFailed {
                id: prepared.id,
                detail: "injected GPU load failure".into(),
            });
        }
        let base_target = match &prepared.target {
            ModelTarget::WithDraft { target, .. } => target.as_ref(),
            other => other,
        };
        let arch = match base_target {
            ModelTarget::Synthetic(a) => *a,
            ModelTarget::Path(_) | ModelTarget::Hf(_) | ModelTarget::WithDraft { .. } => {
                ArchitectureKind::DenseTransformer
            }
        };
        let loaded = LoadedModel::synthetic_tiny(arch, hw).map_err(|e| LifecycleError::LoadFailed {
            id: prepared.id.clone(),
            detail: e.to_string(),
        })?;
        ActiveModel::from_loaded(prepared.id, prepared.target, loaded)
    }
}

struct LifecycleCore {
    state: SupervisorState,
    active_count: usize,
    active_model: Option<Arc<ActiveModel>>,
    last_spec: Option<(String, ModelTarget)>,
    last_activity: Instant,
    last_error: Option<String>,
    stage_history: Vec<SwitchStage>,
}

struct SupervisorInner {
    core: Mutex<LifecycleCore>,
    drain_notify: Notify,
    state_notify: Notify,
    op_gate: AsyncMutex<()>,
    loader: Arc<dyn EngineSlot>,
    hw: HostHardwareProfile,
}

#[derive(Clone)]
pub struct UsageTracker {
    inner: Arc<SupervisorInner>,
}

impl UsageTracker {
    pub fn active_count(&self) -> usize {
        self.inner
            .core
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .active_count
    }

    pub fn state(&self) -> SupervisorState {
        self.inner
            .core
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .state
    }
}

pub struct InUseGuard {
    inner: Arc<SupervisorInner>,
}

impl Drop for InUseGuard {
    fn drop(&mut self) {
        let remaining = {
            let mut guard = self
                .inner
                .core
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            guard.active_count = guard.active_count.saturating_sub(1);
            guard.last_activity = Instant::now();
            guard.active_count
        };
        if remaining == 0 {
            self.inner.drain_notify.notify_waiters();
        }
    }
}

/// Keeps the supervisor `InUseGuard` alive across streamed HTTP/SSE responses until EOF or drop.
pub struct CountedBody<S> {
    stream: Pin<Box<S>>,
    _guard: InUseGuard,
}

impl<S> CountedBody<S> {
    pub fn new(stream: S, guard: InUseGuard) -> Self {
        Self {
            stream: Box::pin(stream),
            _guard: guard,
        }
    }
}

impl<S: Stream> Stream for CountedBody<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.stream.as_mut().poll_next(cx)
    }
}

#[derive(Clone)]
pub struct ModelSupervisor {
    inner: Arc<SupervisorInner>,
}

impl ModelSupervisor {
    pub fn new_unloaded(
        loader: Arc<dyn EngineSlot>,
        hw: HostHardwareProfile,
        initial: Option<(String, ModelTarget)>,
    ) -> Self {
        Self {
            inner: Arc::new(SupervisorInner {
                core: Mutex::new(LifecycleCore {
                    state: SupervisorState::Unloaded,
                    active_count: 0,
                    active_model: None,
                    last_spec: initial,
                    last_activity: Instant::now(),
                    last_error: None,
                    stage_history: Vec::new(),
                }),
                drain_notify: Notify::new(),
                state_notify: Notify::new(),
                op_gate: AsyncMutex::new(()),
                loader,
                hw,
            }),
        }
    }

    pub async fn start_with(
        loader: Arc<dyn EngineSlot>,
        hw: HostHardwareProfile,
        id: String,
        target: ModelTarget,
    ) -> Result<Self, LifecycleError> {
        let sup = Self::new_unloaded(loader, hw, Some((id, target)));
        sup.ensure_loaded().await?;
        Ok(sup)
    }

    pub fn usage_tracker(&self) -> UsageTracker {
        UsageTracker {
            inner: Arc::clone(&self.inner),
        }
    }

    pub fn hardware(&self) -> &HostHardwareProfile {
        &self.inner.hw
    }

    pub fn state(&self) -> SupervisorState {
        self.inner
            .core
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .state
    }

    pub fn slot_metrics(&self) -> (usize, usize, bool) {
        let guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
        match guard.active_model.as_ref() {
            Some(m) => {
                let (active_slots, max_slots) = m.slot_counts();
                (active_slots, max_slots, true)
            }
            None => (0, 0, false),
        }
    }

    pub fn active_model_id(&self) -> Option<String> {
        let guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
        guard
            .active_model
            .as_ref()
            .map(|m| m.id.clone())
            .or_else(|| guard.last_spec.as_ref().map(|(id, _)| id.clone()))
    }

    pub fn last_error(&self) -> Option<String> {
        self.inner
            .core
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .last_error
            .clone()
    }

    pub fn stage_history(&self) -> Vec<SwitchStage> {
        self.inner
            .core
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .stage_history
            .clone()
    }

    pub fn try_acquire_if_serving(&self) -> Option<(Arc<ActiveModel>, InUseGuard)> {
        let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
        if guard.state != SupervisorState::Serving {
            return None;
        }
        let model = guard.active_model.as_ref().map(Arc::clone)?;
        guard.active_count += 1;
        guard.last_activity = Instant::now();
        Some((
            model,
            InUseGuard {
                inner: Arc::clone(&self.inner),
            },
        ))
    }

    pub async fn acquire_for_request(&self) -> Result<(Arc<ActiveModel>, InUseGuard), LifecycleError> {
        loop {
            let need_reload = {
                let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
                match guard.state {
                    SupervisorState::Serving => {
                        if let Some(model) = guard.active_model.as_ref().map(Arc::clone) {
                            guard.active_count += 1;
                            guard.last_activity = Instant::now();
                            return Ok((
                                model,
                                InUseGuard {
                                    inner: Arc::clone(&self.inner),
                                },
                            ));
                        }
                        true
                    }
                    SupervisorState::Unloaded => true,
                    SupervisorState::Failed => {
                        return Err(LifecycleError::Failed(
                            guard
                                .last_error
                                .clone()
                                .unwrap_or_else(|| "unknown failure".into()),
                        ));
                    }
                    SupervisorState::Switching
                    | SupervisorState::Unloading
                    | SupervisorState::Loading => false,
                }
            };

            if need_reload {
                self.ensure_loaded().await?;
            } else {
                self.inner.state_notify.notified().await;
            }
        }
    }

    pub async fn ensure_loaded(&self) -> Result<Arc<ActiveModel>, LifecycleError> {
        let _gate = self.inner.op_gate.lock().await;
        let spec = {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            if guard.state == SupervisorState::Serving
                && let Some(model) = guard.active_model.as_ref().map(Arc::clone)
            {
                return Ok(model);
            }
            let Some(spec) = guard.last_spec.clone() else {
                return Err(LifecycleError::NoModelConfigured);
            };
            guard.state = SupervisorState::Loading;
            guard.last_error = None;
            spec
        };
        self.inner.state_notify.notify_waiters();

        let (id, target) = spec;
        let loader = Arc::clone(&self.inner.loader);
        let hw = self.inner.hw.clone();
        let load_res = tokio::task::spawn_blocking(move || {
            let prep = loader.prepare(&id, &target, &hw)?;
            loader.load(prep, &hw)
        })
        .await
        .map_err(|e| LifecycleError::Join(e.to_string()))?;

        match load_res {
            Ok(active) => {
                let arc = Arc::new(active);
                let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
                guard.active_model = Some(Arc::clone(&arc));
                guard.state = SupervisorState::Serving;
                guard.last_activity = Instant::now();
                guard.last_error = None;
                drop(guard);
                self.inner.state_notify.notify_waiters();
                Ok(arc)
            }
            Err(err) => {
                let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
                guard.state = SupervisorState::Failed;
                guard.last_error = Some(err.to_string());
                drop(guard);
                self.inner.state_notify.notify_waiters();
                Err(err)
            }
        }
    }

    pub async fn reload(&self) -> Result<Arc<ActiveModel>, LifecycleError> {
        self.ensure_loaded().await
    }

    /// Attempts idle unload only when `Serving` and `active_count == 0` under one lock check.
    pub async fn try_idle_unload(&self, idle_after: Duration) -> Result<bool, LifecycleError> {
        if idle_after.is_zero() {
            return Ok(false);
        }
        let Ok(_gate) = self.inner.op_gate.try_lock() else {
            return Ok(false);
        };
        let old = {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            if guard.state != SupervisorState::Serving
                || guard.active_count > 0
                || guard.last_activity.elapsed() < idle_after
            {
                return Ok(false);
            }
            guard.state = SupervisorState::Unloading;
            guard.active_model.take()
        };
        self.inner.state_notify.notify_waiters();

        if let Some(model) = old {
            tokio::task::spawn_blocking(move || drop(model))
                .await
                .map_err(|e| LifecycleError::Join(e.to_string()))?;
        }
        {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            guard.state = SupervisorState::Unloaded;
        }
        self.inner.state_notify.notify_waiters();
        Ok(true)
    }

    pub async fn unload(&self) -> Result<(), LifecycleError> {
        let _gate = self.inner.op_gate.lock().await;
        {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            if guard.state == SupervisorState::Unloaded && guard.active_model.is_none() {
                return Ok(());
            }
            guard.state = SupervisorState::Unloading;
        }
        self.inner.state_notify.notify_waiters();

        loop {
            let notified = self.inner.drain_notify.notified();
            let done = {
                let guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
                guard.active_count == 0
            };
            if done {
                break;
            }
            notified.await;
        }

        let old = {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            guard.active_model.take()
        };
        if let Some(model) = old {
            tokio::task::spawn_blocking(move || drop(model))
                .await
                .map_err(|e| LifecycleError::Join(e.to_string()))?;
        }

        {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            guard.state = SupervisorState::Unloaded;
        }
        self.inner.state_notify.notify_waiters();
        Ok(())
    }

    /// 5-stage switch: Gate -> CPU Prepare -> Drain -> Teardown+Join -> Load (with rollback on error).
    pub async fn switch_model(
        &self,
        next_id: String,
        next_target: ModelTarget,
    ) -> Result<Arc<ActiveModel>, LifecycleError> {
        let _gate = self.inner.op_gate.lock().await;
        let prev_spec = {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            guard.stage_history.clear();
            guard.stage_history.push(SwitchStage::Gate);
            guard.last_spec.clone()
        };

        // Stage 2: CPU Prepare runs before draining so active streams are not stalled on I/O.
        let prep_loader = Arc::clone(&self.inner.loader);
        let prep_hw = self.inner.hw.clone();
        let prep_id = next_id.clone();
        let prep_target = next_target.clone();
        let prepared = tokio::task::spawn_blocking(move || {
            prep_loader.prepare(&prep_id, &prep_target, &prep_hw)
        })
        .await
        .map_err(|e| LifecycleError::Join(e.to_string()))??;
        {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            guard.stage_history.push(SwitchStage::CpuPrepare);
            guard.state = SupervisorState::Switching;
        }
        self.inner.state_notify.notify_waiters();

        // Stage 3: Drain active requests (`InUseGuard` / `CountedBody` streams).
        loop {
            let notified = self.inner.drain_notify.notified();
            let drained = {
                let guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
                guard.active_count == 0
            };
            if drained {
                break;
            }
            notified.await;
        }
        {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            guard.stage_history.push(SwitchStage::Drain);
        }

        // Stage 4: Teardown + Join previous model before allocating the replacement on device.
        let prev_model = {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            guard.stage_history.push(SwitchStage::TeardownAndJoin);
            guard.active_model.take()
        };
        if let Some(old) = prev_model {
            tokio::task::spawn_blocking(move || drop(old))
                .await
                .map_err(|e| LifecycleError::Join(e.to_string()))?;
        }

        // Stage 5: Load new model; reload previous model if GPU allocation or load fails.
        {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            guard.stage_history.push(SwitchStage::Load);
        }
        let load_loader = Arc::clone(&self.inner.loader);
        let load_hw = self.inner.hw.clone();
        let load_res =
            tokio::task::spawn_blocking(move || load_loader.load(prepared, &load_hw))
                .await
                .map_err(|e| LifecycleError::Join(e.to_string()))?;

        match load_res {
            Ok(active) => {
                let arc = Arc::new(active);
                let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
                guard.active_model = Some(Arc::clone(&arc));
                guard.last_spec = Some((next_id, next_target));
                guard.state = SupervisorState::Serving;
                guard.last_activity = Instant::now();
                guard.last_error = None;
                drop(guard);
                self.inner.state_notify.notify_waiters();
                Ok(arc)
            }
            Err(load_err) => {
                let err_detail = load_err.to_string();
                if let Some((prev_id, prev_target)) = prev_spec {
                    let fb_loader = Arc::clone(&self.inner.loader);
                    let fb_hw = self.inner.hw.clone();
                    let fb_id = prev_id.clone();
                    let fb_target = prev_target.clone();
                    let fb_res = tokio::task::spawn_blocking(move || {
                        let prep = fb_loader.prepare(&fb_id, &fb_target, &fb_hw)?;
                        fb_loader.load(prep, &fb_hw)
                    })
                    .await
                    .map_err(|e| LifecycleError::Join(e.to_string()))?;

                    if let Ok(restored) = fb_res {
                        let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
                        guard.stage_history.push(SwitchStage::FallbackReload);
                        guard.active_model = Some(Arc::new(restored));
                        guard.last_spec = Some((prev_id.clone(), prev_target));
                        guard.state = SupervisorState::Serving;
                        guard.last_activity = Instant::now();
                        guard.last_error = Some(err_detail.clone());
                        drop(guard);
                        self.inner.state_notify.notify_waiters();
                        return Err(LifecycleError::SwitchedBackAfterLoadFailure {
                            next_id,
                            prev_id,
                            detail: err_detail,
                        });
                    }
                }
                let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
                guard.state = SupervisorState::Failed;
                guard.last_error = Some(err_detail);
                drop(guard);
                self.inner.state_notify.notify_waiters();
                Err(load_err)
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolModelInfo {
    pub id: String,
    pub pinned: bool,
    pub state: SupervisorState,
    pub active_slots: usize,
    pub max_slots: usize,
    pub max_seq_len: Option<u32>,
    pub estimated_bytes: Option<u64>,
}

struct PoolEntry {
    id: String,
    pinned: bool,
    supervisor: ModelSupervisor,
    last_used: Instant,
}

pub struct ModelPool {
    primary: ModelSupervisor,
    loader: Arc<dyn EngineSlot>,
    hw: HostHardwareProfile,
    max_models: usize,
    on_demand_local: bool,
    expose_discovered_local: bool,
    entries: Mutex<HashMap<String, PoolEntry>>,
}

impl ModelPool {
    pub fn single(primary: ModelSupervisor) -> Self {
        let loader = Arc::clone(&primary.inner.loader);
        let hw = primary.inner.hw.clone();
        Self::new(primary, loader, hw, 1)
    }

    pub fn new(
        primary: ModelSupervisor,
        loader: Arc<dyn EngineSlot>,
        hw: HostHardwareProfile,
        max_models: usize,
    ) -> Self {
        let mut map = HashMap::new();
        if let Some(id) = primary.active_model_id() {
            map.insert(
                id.clone(),
                PoolEntry {
                    id,
                    pinned: true,
                    supervisor: primary.clone(),
                    last_used: Instant::now(),
                },
            );
        }
        Self {
            primary,
            loader,
            hw,
            max_models: max_models.max(1),
            on_demand_local: false,
            expose_discovered_local: false,
            entries: Mutex::new(map),
        }
    }

    pub fn set_on_demand_local(&mut self, enabled: bool) {
        self.on_demand_local = enabled;
    }

    pub fn set_expose_discovered_local(&mut self, enabled: bool) {
        self.expose_discovered_local = enabled;
    }

    pub fn exposes_discovered_local(&self) -> bool {
        self.expose_discovered_local
    }

    pub fn max_models(&self) -> usize {
        self.max_models
    }

    pub fn primary(&self) -> &ModelSupervisor {
        &self.primary
    }

    pub async fn register_model(
        &self,
        id: String,
        target: ModelTarget,
        pinned: bool,
        preload: bool,
    ) -> Result<ModelSupervisor, LifecycleError> {
        let sup = if preload {
            ModelSupervisor::start_with(
                Arc::clone(&self.loader),
                self.hw.clone(),
                id.clone(),
                target,
            )
            .await?
        } else {
            ModelSupervisor::new_unloaded(
                Arc::clone(&self.loader),
                self.hw.clone(),
                Some((id.clone(), target)),
            )
        };
        {
            let mut guard = self.entries.lock().unwrap_or_else(|p| p.into_inner());
            guard.insert(
                id.clone(),
                PoolEntry {
                    id: id.clone(),
                    pinned,
                    supervisor: sup.clone(),
                    last_used: Instant::now(),
                },
            );
        }
        if preload {
            self.evict_lru_if_needed(&id).await;
        }
        Ok(sup)
    }

    fn get_or_register_unloaded(&self, id: String, target: ModelTarget) -> ModelSupervisor {
        let mut guard = self.entries.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = guard.get_mut(&id) {
            entry.last_used = Instant::now();
            return entry.supervisor.clone();
        }
        let sup = ModelSupervisor::new_unloaded(
            Arc::clone(&self.loader),
            self.hw.clone(),
            Some((id.clone(), target)),
        );
        guard.insert(
            id.clone(),
            PoolEntry {
                id,
                pinned: false,
                supervisor: sup.clone(),
                last_used: Instant::now(),
            },
        );
        sup
    }

    pub fn supervisor_for(&self, requested: Option<&str>) -> ModelSupervisor {
        let Some(name) = requested.map(str::trim).filter(|s| !s.is_empty()) else {
            return self.primary.clone();
        };
        if self.primary.active_model_id().as_deref() == Some(name) {
            return self.primary.clone();
        }
        let mut guard = self.entries.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = guard.get_mut(name) {
            entry.last_used = Instant::now();
            return entry.supervisor.clone();
        }
        self.primary.clone()
    }

    pub async fn acquire_for_model(
        &self,
        requested: Option<&str>,
    ) -> Result<(Arc<ActiveModel>, InUseGuard), LifecycleError> {
        let mut sup = None;
        if let Some(name) = requested.map(str::trim).filter(|s| !s.is_empty()) {
            if self.primary.active_model_id().as_deref() == Some(name) {
                sup = Some(self.primary.clone());
            } else {
                {
                    let mut guard = self.entries.lock().unwrap_or_else(|p| p.into_inner());
                    if let Some(entry) = guard.get_mut(name) {
                        entry.last_used = Instant::now();
                        sup = Some(entry.supervisor.clone());
                    }
                }
                if sup.is_none() && self.on_demand_local {
                    match crate::local_models::resolve_local_spec(name) {
                        Ok(crate::local_models::LocalResolution::Local {
                            path,
                            display_name,
                        }) => {
                            if self.primary.active_model_id().as_deref()
                                == Some(display_name.as_str())
                            {
                                sup = Some(self.primary.clone());
                            } else {
                                sup = Some(self.get_or_register_unloaded(
                                    display_name,
                                    ModelTarget::Path(path),
                                ));
                            }
                        }
                        Ok(crate::local_models::LocalResolution::Passthrough(_)) => {}
                        Err(err) => return Err(LifecycleError::Failed(err.to_string())),
                    }
                }
            }
        }
        let sup = sup.unwrap_or_else(|| self.primary.clone());
        let active_id = sup.active_model_id();
        let res = sup.acquire_for_request().await?;
        if let Some(id) = active_id.as_deref() {
            {
                let mut guard = self.entries.lock().unwrap_or_else(|p| p.into_inner());
                if let Some(entry) = guard.get_mut(id) {
                    entry.last_used = Instant::now();
                }
            }
            self.evict_lru_if_needed(id).await;
        }
        Ok(res)
    }

    pub async fn evict_lru_if_needed(&self, keep_id: &str) {
        let candidates: Vec<ModelSupervisor> = {
            let guard = self.entries.lock().unwrap_or_else(|p| p.into_inner());
            let mut loaded: Vec<&PoolEntry> = guard
                .values()
                .filter(|e| e.supervisor.state() == SupervisorState::Serving)
                .collect();
            if loaded.len() <= self.max_models {
                return;
            }
            loaded.sort_by_key(|e| e.last_used);
            let mut excess = loaded.len() - self.max_models;
            let mut to_evict = Vec::new();
            for entry in loaded {
                if excess == 0 {
                    break;
                }
                if entry.pinned
                    || entry.id == keep_id
                    || entry.supervisor.usage_tracker().active_count() > 0
                {
                    continue;
                }
                to_evict.push(entry.supervisor.clone());
                excess -= 1;
            }
            to_evict
        };

        for sup in candidates {
            if let Err(err) = sup.unload().await {
                tracing::warn!(error = %err, "LRU model pool eviction failed");
            }
        }
    }

    pub fn list_models(&self) -> Vec<PoolModelInfo> {
        let guard = self.entries.lock().unwrap_or_else(|p| p.into_inner());
        let mut out = Vec::with_capacity(guard.len().max(1));
        if guard.is_empty() {
            let (active_slots, max_slots, _) = self.primary.slot_metrics();
            let (max_seq_len, estimated_bytes) = self
                .primary
                .try_acquire_if_serving()
                .map(|(a, _g)| (Some(a.config.max_seq_len), Some(a.vram_plan.estimated_weight_bytes)))
                .unwrap_or((None, None));
            out.push(PoolModelInfo {
                id: self
                    .primary
                    .active_model_id()
                    .unwrap_or_else(|| "danlu-unloaded".to_string()),
                pinned: true,
                state: self.primary.state(),
                active_slots,
                max_slots,
                max_seq_len,
                estimated_bytes,
            });
            return out;
        }

        for entry in guard.values() {
            let (active_slots, max_slots, _) = entry.supervisor.slot_metrics();
            let (max_seq_len, estimated_bytes) = entry
                .supervisor
                .try_acquire_if_serving()
                .map(|(a, _g)| (Some(a.config.max_seq_len), Some(a.vram_plan.estimated_weight_bytes)))
                .unwrap_or((None, None));
            out.push(PoolModelInfo {
                id: entry.id.clone(),
                pinned: entry.pinned,
                state: entry.supervisor.state(),
                active_slots,
                max_slots,
                max_seq_len,
                estimated_bytes,
            });
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }
}

pub fn spawn_idle_reaper(supervisor: ModelSupervisor, idle_after: Duration) {
    if idle_after.is_zero() {
        return;
    }
    let check_period = (idle_after / 4).clamp(Duration::from_millis(50), Duration::from_secs(5));
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(check_period);
        loop {
            ticker.tick().await;
            if let Err(err) = supervisor.try_idle_unload(idle_after).await {
                tracing::warn!(error = %err, "idle unload failed");
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::read_template_files;
    use std::fs;

    #[test]
    fn read_template_files_falls_back_to_tokenizer_compat() {
        let dir = std::env::temp_dir().join(format!(
            "danlu_lifecycle_tpl_{}",
            std::process::id()
        ));
        let compat = dir.join("tokenizer-compat");
        fs::create_dir_all(&compat).unwrap();
        fs::write(compat.join("chat_template.jinja"), "{{ compat_tpl }}").unwrap();
        fs::write(compat.join("tokenizer_config.json"), r#"{"chat_template":"c"}"#).unwrap();

        let (cfg, jinja) = read_template_files(Some(&dir));
        assert_eq!(cfg.as_deref(), Some(r#"{"chat_template":"c"}"#));
        assert_eq!(jinja.as_deref(), Some("{{ compat_tpl }}"));

        fs::write(dir.join("chat_template.jinja"), "{{ root_tpl }}").unwrap();
        fs::write(dir.join("tokenizer_config.json"), r#"{"chat_template":"r"}"#).unwrap();
        let (cfg2, jinja2) = read_template_files(Some(&dir));
        assert_eq!(cfg2.as_deref(), Some(r#"{"chat_template":"r"}"#));
        assert_eq!(jinja2.as_deref(), Some("{{ root_tpl }}"));

        let _ = fs::remove_dir_all(&dir); // ignore: best-effort cleanup of temp test dir
    }

    #[tokio::test]
    async fn model_pool_pins_helpers_and_evicts_lru() {
        use super::*;
        use danlu_ir::vram::{HardwareProbe, SyntheticHardwareProbe};

        let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
            .probe()
            .unwrap();
        let loader = Arc::new(SyntheticTestLoader::new());
        let primary = ModelSupervisor::start_with(
            loader.clone(),
            hw.clone(),
            "primary".into(),
            ModelTarget::Synthetic(ArchitectureKind::DenseTransformer),
        )
        .await
        .unwrap();

        let pool = ModelPool::new(primary, loader, hw, 2);
        let m_a = pool
            .register_model(
                "helper-a".into(),
                ModelTarget::Synthetic(ArchitectureKind::DenseTransformer),
                false,
                true,
            )
            .await
            .unwrap();
        assert_eq!(m_a.state(), SupervisorState::Serving);

        // Registering a third model with max_models=2 should evict unpinned helper-a, keeping primary pinned.
        let m_b = pool
            .register_model(
                "helper-b".into(),
                ModelTarget::Synthetic(ArchitectureKind::MixtureOfExperts),
                false,
                true,
            )
            .await
            .unwrap();
        assert_eq!(m_b.state(), SupervisorState::Serving);
        assert_eq!(m_a.state(), SupervisorState::Unloaded);
        assert_eq!(pool.primary().state(), SupervisorState::Serving);

        let listed = pool.list_models();
        assert_eq!(listed.len(), 3);
    }

    #[test]
    fn discover_companion_mtp_gguf_finds_ready_sidecar_and_skips_incomplete() {
        use super::{discover_companion_mtp_gguf, part_path_for};
        let dir = std::env::temp_dir().join(format!(
            "danlu_companion_mtp_{}",
            std::process::id()
        ));
        let mtp_dir = dir.join("MTP");
        fs::create_dir_all(&mtp_dir).unwrap();
        let main_gguf = dir.join("model-Q8_0.gguf");
        fs::write(&main_gguf, b"MAIN").unwrap();

        let partial = mtp_dir.join("model-MTP-Q8_0.gguf");
        fs::write(&partial, b"PART").unwrap();
        fs::write(part_path_for(&partial), b"LOCK").unwrap();
        assert_eq!(discover_companion_mtp_gguf(&main_gguf), None);

        let ready = mtp_dir.join("model-MTP-BF16.gguf");
        fs::write(&ready, b"READY").unwrap();
        assert_eq!(discover_companion_mtp_gguf(&main_gguf), Some(ready.clone()));
        assert_eq!(discover_companion_mtp_gguf(&dir), Some(ready));

        // Nested subdir checkpoint (e.g. UD-Q4_K_M/model.gguf alongside sibling MTP/dflash-*.gguf).
        let nested_dir = dir.join("UD-Q4_K_M");
        fs::create_dir_all(&nested_dir).unwrap();
        let nested_gguf = nested_dir.join("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
        fs::write(&nested_gguf, b"NESTED").unwrap();
        let dflash = mtp_dir.join("dflash-Qwen4-35B-A3B-Q8_0.gguf");
        fs::write(&dflash, b"DFLASH").unwrap();
        assert_eq!(discover_companion_mtp_gguf(&nested_gguf), Some(dflash.clone()));
        assert_eq!(discover_companion_mtp_gguf(&dir), Some(dflash));

        let _ = fs::remove_dir_all(&dir); // ignore: cleanup temp companion MTP test dir.
    }

    #[test]
    fn find_gguf_for_config_skips_mtp_and_prepare_attaches_companion_mtp() {
        use super::{EngineSlot, LiveModelLoader, ModelTarget, discover_companion_mtp_gguf, find_gguf_for_config};
        use crate::draft_compat::DrafterKind;
        use danlu_ir::vram::{HardwareProbe, SyntheticHardwareProbe};

        let dir = std::env::temp_dir().join(format!(
            "danlu_find_primary_gguf_{}",
            std::process::id()
        ));
        let mtp_dir = dir.join("MTP");
        fs::create_dir_all(&mtp_dir).unwrap();

        let primary = dir.join("gemma-4-26B-A4B-it-Q8_0.gguf");
        let sidecar = mtp_dir.join("mtp-gemma-4-26B-A4B-it-Q8_0.gguf");
        // Write valid minimal GGUF/file markers; 'M' sorts before 'g' lexicographically.
        fs::write(&primary, b"PRIMARY_GGUF").unwrap();
        fs::write(&sidecar, b"MTP_SIDECAR").unwrap();

        assert_eq!(find_gguf_for_config(&dir), Some(primary));
        assert_eq!(discover_companion_mtp_gguf(&dir), Some(sidecar.clone()));

        let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
            .probe()
            .unwrap();
        let loader = LiveModelLoader::default();
        let prepared = loader
            .prepare("gemma-4", &ModelTarget::Path(dir.clone()), &hw)
            .unwrap();
        assert_eq!(prepared.resolved_target, Some(dir.clone()));
        assert_eq!(
            prepared.resolved_draft,
            Some(("companion-mtp".to_string(), sidecar, DrafterKind::BuiltinMtp))
        );

        let _ = fs::remove_dir_all(&dir); // ignore: cleanup temp primary GGUF test dir.
    }
}

use futures_util::StreamExt;
use reqwest::StatusCode;
use reqwest::header::{ACCEPT_RANGES, AUTHORIZATION, CONTENT_LENGTH, CONTENT_RANGE, RANGE};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{IsTerminal, Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant, UNIX_EPOCH};
use tokio::sync::{Notify, RwLock, Semaphore};

pub const LEGACY_SEGMENT: u64 = 16 * 1024 * 1024;
pub const SEGMENT: u64 = 32 * 1024 * 1024;
pub const DEFAULT_CONCURRENCY: usize = 16;
pub const DEFAULT_MAX_RETRIES: usize = 5;
pub const DEFAULT_HF_BASE: &str = "https://huggingface.co";
pub const DEFAULT_HF_MIRROR_CN: &str = "https://hf-mirror.com";
pub const DEFAULT_MODELSCOPE_BASE: &str = "https://www.modelscope.cn";
const WRITE_BATCH_BYTES: usize = 4 * 1024 * 1024;
const PROGRESS_THRESHOLD_BYTES: u64 = 16 * 1024 * 1024;
const SHARD_PIPELINE_CONCURRENCY: usize = 4;
const GGUF_HEADER_CHUNK_BYTES: u64 = 8 * 1024 * 1024;
const GGUF_HEADER_MAX_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug)]
pub enum PullError {
    PathTraversal(String),
    InvalidRepoId(String),
    InvalidSpec(String),
    Offline(String),
    NoMatchingFiles(String),
    HttpStatus { status: u16, detail: String },
    Transport(reqwest::Error),
    Io(std::io::Error),
    MissingLength(String),
    RangeMismatch { segment: usize, detail: String },
    Sha256Mismatch { expected: String, actual: String },
    Join(String),
}

impl std::fmt::Display for PullError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PathTraversal(p) => write!(f, "path traversal rejected for {p:?}"),
            Self::InvalidRepoId(r) => write!(f, "invalid repository identifier {r:?}"),
            Self::InvalidSpec(s) => write!(f, "invalid Hugging Face model spec {s:?}"),
            Self::Offline(msg) => write!(f, "offline mode prevented download: {msg}"),
            Self::NoMatchingFiles(msg) => write!(f, "no matching files: {msg}"),
            Self::HttpStatus { status, detail } => write!(f, "http error ({status}): {detail}"),
            Self::Transport(err) => write!(f, "transport error: {err}"),
            Self::Io(err) => write!(f, "io error: {err}"),
            Self::MissingLength(u) => write!(f, "missing or invalid content length from {u}"),
            Self::RangeMismatch { segment, detail } => {
                write!(f, "range response mismatch on segment {segment}: {detail}")
            }
            Self::Sha256Mismatch { expected, actual } => {
                write!(f, "sha256 mismatch: expected {expected}, actual {actual}")
            }
            Self::Join(msg) => write!(f, "download task join error: {msg}"),
        }
    }
}

impl std::error::Error for PullError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Transport(e) => Some(e),
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<reqwest::Error> for PullError {
    fn from(err: reqwest::Error) -> Self {
        Self::Transport(err)
    }
}

impl From<std::io::Error> for PullError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

fn http_status_err(status: StatusCode, detail: String) -> PullError {
    if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        PullError::HttpStatus {
            status: status.as_u16(),
            detail: format!(
                "{detail}: authentication required or gated repo; set HF_TOKEN or save token to ~/.cache/huggingface/token"
            ),
        }
    } else {
        PullError::HttpStatus {
            status: status.as_u16(),
            detail,
        }
    }
}

static CLI_MIRROR_OVERRIDE: std::sync::RwLock<Option<String>> = std::sync::RwLock::new(None);

pub fn set_cli_mirror_override(mirror: Option<&str>) {
    let cleaned = mirror
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if let Ok(mut guard) = CLI_MIRROR_OVERRIDE.write() {
        *guard = cleaned;
    }
}

pub fn resolve_mirror_url(spec: &str) -> String {
    let trimmed = spec.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "cn" | "hf-mirror" | "mirror" => DEFAULT_HF_MIRROR_CN.to_string(),
        "hf" | "huggingface" | "default" => DEFAULT_HF_BASE.to_string(),
        _ if trimmed.starts_with("http://") || trimmed.starts_with("https://") => {
            trimmed.trim_end_matches('/').to_string()
        }
        _ => format!("https://{}", trimmed.trim_end_matches('/')),
    }
}

fn resolve_hf_base_with(
    cli_mirror: Option<&str>,
    get_env: impl Fn(&str) -> Option<String>,
) -> String {
    let non_empty = |v: Option<String>| {
        v.map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };
    if let Some(m) = cli_mirror.map(str::trim).filter(|s| !s.is_empty()) {
        return resolve_mirror_url(m);
    }
    if let Some(ep) = non_empty(get_env("HF_ENDPOINT")) {
        return ep.trim_end_matches('/').to_string();
    }
    if let Some(m) = non_empty(get_env("DANLU_MIRROR")) {
        return resolve_mirror_url(&m);
    }
    DEFAULT_HF_BASE.to_string()
}

pub fn resolve_default_hf_base() -> String {
    let cli_mirror = CLI_MIRROR_OVERRIDE
        .read()
        .ok()
        .and_then(|g| g.clone());
    resolve_hf_base_with(cli_mirror.as_deref(), |key| std::env::var(key).ok())
}

pub fn resolve_modelscope_token() -> Option<String> {
    std::env::var("MODELSCOPE_API_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

#[derive(Clone, Debug)]
pub struct PullOptions {
    pub base_url: String,
    pub concurrency: usize,
    pub segment_bytes: u64,
    pub max_retries: usize,
    pub base_backoff_ms: u64,
    pub bearer_token: Option<String>,
}

impl PullOptions {
    pub fn with_mirror(mut self, mirror: Option<&str>) -> Self {
        if let Some(m) = mirror.map(str::trim).filter(|s| !s.is_empty()) {
            self.base_url = resolve_mirror_url(m);
        }
        self
    }

    pub fn with_base_url(mut self, base_url: &str) -> Self {
        let trimmed = base_url.trim().trim_end_matches('/');
        if !trimmed.is_empty() {
            self.base_url = trimmed.to_string();
        }
        self
    }
}

fn resolve_default_concurrency() -> usize {
    std::env::var("DANLU_PULL_CONCURRENCY")
        .ok()
        .filter(|s| !s.is_empty())
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, 64))
        .unwrap_or(DEFAULT_CONCURRENCY)
}

impl Default for PullOptions {
    fn default() -> Self {
        Self {
            base_url: resolve_default_hf_base(),
            concurrency: resolve_default_concurrency(),
            segment_bytes: SEGMENT,
            max_retries: DEFAULT_MAX_RETRIES,
            base_backoff_ms: 200,
            bearer_token: resolve_hf_token(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PullOutcome {
    pub dest_path: PathBuf,
    pub total_bytes: u64,
    pub bytes_downloaded: u64,
    pub segments_total: usize,
    pub segments_resumed: usize,
    pub sha256_hex: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum HubKind {
    #[default]
    HuggingFace,
    ModelScope,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HfModelSpec {
    pub hub: HubKind,
    pub repo_id: String,
    pub quant_tag: Option<String>,
    pub filename: Option<String>,
    pub revision: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct HfLfsInfo {
    pub oid: String,
    pub size: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct HfTreeEntry {
    #[serde(rename = "type")]
    pub kind: String,
    pub path: String,
    #[serde(default)]
    pub size: Option<u64>,
    #[serde(default)]
    pub lfs: Option<HfLfsInfo>,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct HfBranchRef {
    pub name: String,
    #[serde(default, rename = "targetCommit")]
    pub target_commit: Option<String>,
}

#[derive(Deserialize)]
struct HfRefsResponse {
    #[serde(default)]
    branches: Vec<HfBranchRef>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct HfQuantOption {
    pub name: String,
    pub shards: usize,
    pub total_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct HfBranchOption {
    pub name: String,
    pub bpw: Option<f64>,
    pub is_default: bool,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct HfRepoListing {
    pub repo_id: String,
    pub revision: String,
    pub gguf_quants: Vec<HfQuantOption>,
    pub branches: Vec<HfBranchOption>,
    pub mtp_sidecars: Vec<HfQuantOption>,
    pub has_main_safetensors: bool,
    pub safetensors_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct ResolveHfOptions {
    pub pull: PullOptions,
    pub cache_dir: PathBuf,
    pub offline: bool,
    pub refresh: bool,
}

impl ResolveHfOptions {
    pub fn with_mirror(mut self, mirror: Option<&str>) -> Self {
        self.pull = self.pull.with_mirror(mirror);
        self
    }
}

impl Default for ResolveHfOptions {
    fn default() -> Self {
        Self {
            pull: PullOptions::default(),
            cache_dir: resolve_hf_cache_dir(),
            offline: false,
            refresh: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedModelEntry {
    pub repo_id: String,
    pub revision: String,
    pub snapshot_path: PathBuf,
    pub total_bytes: u64,
    pub files: usize,
}

fn validate_repo_id_parts(org: &str, repo: &str) -> Option<String> {
    let invalid_seg = |seg: &str| {
        seg.is_empty()
            || seg == "."
            || seg == ".."
            || seg.contains([':', '@', '/', '\\', '\0', '?', '#'])
            || seg.chars().any(char::is_whitespace)
    };
    if invalid_seg(org) || invalid_seg(repo) {
        return None;
    }
    let repo_id = format!("{org}/{repo}");
    validate_rel_path(&repo_id).ok()?;
    Some(repo_id)
}

fn parse_repo_quant_rev(
    org: &str,
    repo_part: &str,
    default_rev: &str,
    hub: HubKind,
) -> Option<HfModelSpec> {
    if repo_part.is_empty() || repo_part.contains(['/', '\\', '\0', '?', '#']) {
        return None;
    }
    let (left, rev_raw) = match repo_part.rsplit_once('@') {
        Some((l, r)) => (l, Some(r)),
        None => (repo_part, None),
    };
    if matches!(rev_raw, Some("")) {
        return None;
    }
    let (repo, quant_raw, rev) = match (left.split_once(':'), rev_raw) {
        (Some((repo, quant)), _) => {
            if repo.is_empty() || quant.is_empty() {
                return None;
            }
            (repo, Some(quant), rev_raw)
        }
        (None, Some(r)) => {
            if let Some((rev_only, quant)) = r.split_once(':') {
                if rev_only.is_empty() || quant.is_empty() {
                    return None;
                }
                (left, Some(quant), Some(rev_only))
            } else {
                (left, None, Some(r))
            }
        }
        (None, None) => (left, None, None),
    };
    let repo_id = validate_repo_id_parts(org, repo)?;
    let revision = rev.unwrap_or(default_rev).to_string();
    validate_rel_path(&revision).ok()?;
    Some(HfModelSpec {
        hub,
        repo_id,
        quant_tag: quant_raw.map(str::to_string),
        filename: None,
        revision,
    })
}

pub fn parse_hf_spec(raw: &str) -> Option<HfModelSpec> {
    let s = raw.trim();
    if s.is_empty() || s.contains(['\\', '\0']) || s.chars().any(char::is_whitespace) {
        return None;
    }

    let ms_url_tail = s
        .strip_prefix("https://www.modelscope.cn/models/")
        .or_else(|| s.strip_prefix("http://www.modelscope.cn/models/"))
        .or_else(|| s.strip_prefix("https://modelscope.cn/models/"))
        .or_else(|| s.strip_prefix("http://modelscope.cn/models/"))
        .or_else(|| s.strip_prefix("www.modelscope.cn/models/"))
        .or_else(|| s.strip_prefix("modelscope.cn/models/"));
    if let Some(tail) = ms_url_tail {
        let clean = tail
            .split('#')
            .next()
            .unwrap_or("")
            .split('?')
            .next()
            .unwrap_or("")
            .trim_end_matches('/');
        if clean.is_empty() {
            return None;
        }
        let segs: Vec<&str> = clean.split('/').collect();
        if segs.iter().any(|seg| seg.is_empty()) || segs.len() < 2 {
            return None;
        }
        if segs.len() == 2 {
            return parse_repo_quant_rev(segs[0], segs[1], "master", HubKind::ModelScope);
        }
        let repo_id = validate_repo_id_parts(segs[0], segs[1])?;
        if segs.len() >= 4 && matches!(segs[2], "resolve" | "file" | "files" | "tree") {
            let revision = segs[3].to_string();
            validate_rel_path(&revision).ok()?;
            let filename = if segs.len() > 4 && matches!(segs[2], "resolve" | "file") {
                let joined = segs[4..].join("/");
                validate_rel_path(&joined).ok()?;
                Some(joined)
            } else {
                None
            };
            return Some(HfModelSpec {
                hub: HubKind::ModelScope,
                repo_id,
                quant_tag: None,
                filename,
                revision,
            });
        }
        return None;
    }

    if let Some(after) = s
        .strip_prefix("ms://")
        .or_else(|| s.strip_prefix("modelscope://"))
    {
        let clean = after
            .split('#')
            .next()
            .unwrap_or("")
            .split('?')
            .next()
            .unwrap_or("")
            .trim_end_matches('/');
        let segs: Vec<&str> = clean.split('/').collect();
        if segs.len() != 2 {
            return None;
        }
        return parse_repo_quant_rev(segs[0], segs[1], "master", HubKind::ModelScope);
    }

    let url_tail = s
        .strip_prefix("https://huggingface.co/")
        .or_else(|| s.strip_prefix("http://huggingface.co/"))
        .or_else(|| s.strip_prefix("https://hf.co/"))
        .or_else(|| s.strip_prefix("http://hf.co/"))
        .or_else(|| s.strip_prefix("huggingface.co/"))
        .or_else(|| s.strip_prefix("hf.co/"));
    if let Some(tail) = url_tail {
        let clean = tail
            .split('#')
            .next()
            .unwrap_or("")
            .split('?')
            .next()
            .unwrap_or("")
            .trim_end_matches('/');
        if clean.is_empty() {
            return None;
        }
        let segs: Vec<&str> = clean.split('/').collect();
        if segs.iter().any(|seg| seg.is_empty()) || segs.len() < 2 {
            return None;
        }
        if segs.len() == 2 {
            return parse_repo_quant_rev(segs[0], segs[1], "main", HubKind::HuggingFace);
        }
        let repo_id = validate_repo_id_parts(segs[0], segs[1])?;
        if segs.len() >= 4 && (segs[2] == "blob" || segs[2] == "resolve") {
            let revision = segs[3].to_string();
            validate_rel_path(&revision).ok()?;
            let filename = if segs.len() > 4 {
                let joined = segs[4..].join("/");
                validate_rel_path(&joined).ok()?;
                Some(joined)
            } else {
                None
            };
            return Some(HfModelSpec {
                hub: HubKind::HuggingFace,
                repo_id,
                quant_tag: None,
                filename,
                revision,
            });
        }
        if segs.len() >= 4 && segs[2] == "tree" {
            let revision = segs[3].to_string();
            validate_rel_path(&revision).ok()?;
            return Some(HfModelSpec {
                hub: HubKind::HuggingFace,
                repo_id,
                quant_tag: None,
                filename: None,
                revision,
            });
        }
        return None;
    }

    if let Some(after) = s.strip_prefix("hf://") {
        let clean = after
            .split('#')
            .next()
            .unwrap_or("")
            .split('?')
            .next()
            .unwrap_or("")
            .trim_end_matches('/');
        let segs: Vec<&str> = clean.split('/').collect();
        if segs.len() != 2 {
            return None;
        }
        return parse_repo_quant_rev(segs[0], segs[1], "main", HubKind::HuggingFace);
    }

    if s.contains("://")
        || s.starts_with('.')
        || s.starts_with('/')
        || s.starts_with('~')
        || s.starts_with("synthetic")
    {
        return None;
    }
    let lower = s.to_ascii_lowercase();
    if lower.ends_with(".gguf") || lower.ends_with(".safetensors") {
        return None;
    }
    if Path::new(s).exists() {
        return None;
    }
    let segs: Vec<&str> = s.split('/').collect();
    if segs.len() != 2 {
        return None;
    }
    parse_repo_quant_rev(segs[0], segs[1], "main", HubKind::HuggingFace)
}

pub fn resolve_hf_cache_dir() -> PathBuf {
    resolve_hf_cache_dir_with(|key| std::env::var(key).ok())
}

pub(crate) fn resolve_hf_cache_dir_with(get_env: impl Fn(&str) -> Option<String>) -> PathBuf {
    let non_empty = |k: &str| {
        get_env(k)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    if let Some(p) = non_empty("DANLU_CACHE") {
        return PathBuf::from(p);
    }
    if let Some(p) = non_empty("HF_HUB_CACHE") {
        return PathBuf::from(p);
    }
    if let Some(p) = non_empty("HF_HOME") {
        return PathBuf::from(p).join("hub");
    }
    if let Some(p) = non_empty("XDG_CACHE_HOME") {
        return PathBuf::from(p).join("huggingface").join("hub");
    }
    if let Some(p) = non_empty("HOME").or_else(|| non_empty("USERPROFILE")) {
        return PathBuf::from(p)
            .join(".cache")
            .join("huggingface")
            .join("hub");
    }
    PathBuf::from(".cache").join("huggingface").join("hub")
}

pub fn resolve_hf_token() -> Option<String> {
    if let Ok(tok) = std::env::var("HF_TOKEN") {
        let trimmed = tok.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    for var in ["HOME", "USERPROFILE"] {
        if let Ok(home) = std::env::var(var) {
            let trimmed_home = home.trim();
            if trimmed_home.is_empty() {
                continue;
            }
            let path = Path::new(trimmed_home).join(".cache/huggingface/token");
            if let Ok(raw) = fs::read_to_string(path) {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
    }
    None
}

pub fn validate_rel_path(rel: &str) -> Result<(), PullError> {
    if rel.is_empty() || rel.contains('\0') || rel.contains('\\') {
        return Err(PullError::PathTraversal(rel.to_string()));
    }
    let path = Path::new(rel);
    if path.is_absolute() {
        return Err(PullError::PathTraversal(rel.to_string()));
    }
    let mut saw_normal = false;
    for comp in path.components() {
        match comp {
            Component::Normal(seg) => {
                if seg.is_empty() || seg == "." || seg == ".." {
                    return Err(PullError::PathTraversal(rel.to_string()));
                }
                saw_normal = true;
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(PullError::PathTraversal(rel.to_string()));
            }
            Component::CurDir => {}
        }
    }
    if !saw_normal {
        return Err(PullError::PathTraversal(rel.to_string()));
    }
    Ok(())
}

pub fn safe_join_rel(root: &Path, rel: &str) -> Result<PathBuf, PullError> {
    validate_rel_path(rel)?;
    let mut joined = root.to_path_buf();
    for comp in Path::new(rel).components() {
        if let Component::Normal(seg) = comp {
            joined.push(seg);
        }
    }
    Ok(joined)
}

pub fn hf_resolve_url(
    base_url: &str,
    repo_id: &str,
    revision: &str,
    file: &str,
) -> Result<String, PullError> {
    validate_rel_path(repo_id).map_err(|_| PullError::InvalidRepoId(repo_id.to_string()))?;
    let segs: Vec<&str> = repo_id.split('/').filter(|s| !s.is_empty()).collect();
    if segs.len() != 2 {
        return Err(PullError::InvalidRepoId(repo_id.to_string()));
    }
    validate_rel_path(revision)?;
    validate_rel_path(file)?;
    let base = base_url.trim_end_matches('/');
    Ok(format!("{base}/{repo_id}/resolve/{revision}/{file}"))
}

pub fn ms_resolve_url(
    base_url: &str,
    repo_id: &str,
    revision: &str,
    file: &str,
) -> Result<String, PullError> {
    validate_rel_path(repo_id).map_err(|_| PullError::InvalidRepoId(repo_id.to_string()))?;
    let segs: Vec<&str> = repo_id.split('/').filter(|s| !s.is_empty()).collect();
    if segs.len() != 2 {
        return Err(PullError::InvalidRepoId(repo_id.to_string()));
    }
    validate_rel_path(revision)?;
    validate_rel_path(file)?;
    let base = base_url.trim_end_matches('/');
    Ok(format!("{base}/models/{repo_id}/resolve/{revision}/{file}"))
}

fn resolve_hub_file_url(
    spec: &HfModelSpec,
    base_url: &str,
    revision: &str,
    file: &str,
) -> Result<String, PullError> {
    match spec.hub {
        HubKind::HuggingFace => hf_resolve_url(base_url, &spec.repo_id, revision, file),
        HubKind::ModelScope => ms_resolve_url(base_url, &spec.repo_id, revision, file),
    }
}

fn resolve_effective_hub_base_and_token(
    spec: &HfModelSpec,
    pull_opts: &PullOptions,
) -> (String, Option<String>) {
    match spec.hub {
        HubKind::HuggingFace => (pull_opts.base_url.clone(), pull_opts.bearer_token.clone()),
        HubKind::ModelScope => {
            let trimmed = pull_opts.base_url.trim_end_matches('/');
            let default_hf = resolve_default_hf_base();
            let default_hf_trimmed = default_hf.trim_end_matches('/');
            let is_default_hf = trimmed == DEFAULT_HF_BASE
                || trimmed == DEFAULT_HF_MIRROR_CN
                || trimmed == default_hf_trimmed;
            let base = if is_default_hf {
                std::env::var("MODELSCOPE_ENDPOINT")
                    .ok()
                    .map(|s| s.trim().trim_end_matches('/').to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| DEFAULT_MODELSCOPE_BASE.to_string())
            } else {
                trimmed.to_string()
            };
            (base, resolve_modelscope_token())
        }
    }
}

pub fn part_path_for(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(".part");
    PathBuf::from(s)
}

pub fn bitmap_path_for(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(".part.bitmap");
    PathBuf::from(s)
}

pub fn sha256_sidecar_path_for(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(".sha256.meta");
    PathBuf::from(s)
}

pub fn build_hub_http_client() -> Result<reqwest::Client, PullError> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .build()
        .map_err(PullError::Transport)
}

pub fn build_bulk_http_client() -> Result<reqwest::Client, PullError> {
    reqwest::Client::builder()
        .http1_only()
        .pool_max_idle_per_host(32)
        .tcp_nodelay(true)
        .connect_timeout(Duration::from_secs(20))
        .build()
        .map_err(PullError::Transport)
}

fn url_authority(url: &str) -> Option<&str> {
    let after_scheme = url.split_once("://")?.1;
    let authority = after_scheme.split(['/', '?', '#']).next()?;
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    (!host_port.is_empty()).then_some(host_port)
}

pub(crate) fn should_send_bearer(initial_url: &str, target_url: &str) -> bool {
    match (url_authority(initial_url), url_authority(target_url)) {
        (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
        _ => false,
    }
}

fn file_mtime_ns(meta: &fs::Metadata) -> u128 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

pub fn try_read_verified_sidecar(dest: &Path, expected_sha: Option<&str>) -> Option<(u64, String)> {
    let meta = fs::metadata(dest).ok()?;
    let size = meta.len();
    let mtime_ns = file_mtime_ns(&meta);
    let sidecar_path = sha256_sidecar_path_for(dest);
    let raw = fs::read_to_string(sidecar_path).ok()?;
    let mut parts = raw.trim().split('\t');
    let s_size: u64 = parts.next()?.parse().ok()?;
    let s_mtime: u128 = parts.next()?.parse().ok()?;
    let s_sha = parts.next()?;
    if parts.next().is_some()
        || s_size != size
        || s_mtime != mtime_ns
        || s_sha.len() != 64
        || !s_sha.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return None;
    }
    if let Some(exp) = expected_sha
        && !s_sha.eq_ignore_ascii_case(exp)
    {
        return None;
    }
    Some((size, s_sha.to_ascii_lowercase()))
}

pub fn write_verified_sidecar(dest: &Path, sha256_hex: &str) -> Result<(), PullError> {
    let meta = fs::metadata(dest)?;
    let size = meta.len();
    let mtime_ns = file_mtime_ns(&meta);
    let sidecar_path = sha256_sidecar_path_for(dest);
    let payload = format!("{size}\t{mtime_ns}\t{}\n", sha256_hex.to_ascii_lowercase());
    fs::write(sidecar_path, payload)?;
    Ok(())
}

fn is_retryable_status(status: StatusCode) -> bool {
    matches!(status.as_u16(), 408 | 429 | 500 | 502 | 503 | 504)
}

fn backoff_duration(base_ms: u64, attempt: usize) -> Duration {
    let shift = (attempt as u32).min(6);
    let ms = base_ms.saturating_mul(1u64 << shift).min(15_000);
    Duration::from_millis(ms)
}

fn write_at_file(file: &File, offset: u64, data: &[u8]) -> Result<(), std::io::Error> {
    #[cfg(unix)]
    {
        file.write_all_at(data, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut written = 0usize;
        while written < data.len() {
            match file.seek_write(&data[written..], offset + written as u64) {
                Ok(0) => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::WriteZero,
                        "failed to write whole buffer via seek_write",
                    ));
                }
                Ok(n) => written += n,
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let mut clone = file.try_clone()?;
        clone.seek(SeekFrom::Start(offset))?;
        clone.write_all(data)
    }
}

fn parse_total_from_content_range(header_val: &str) -> Option<u64> {
    let (_, total_str) = header_val.split_once('/')?;
    let trimmed = total_str.trim();
    if trimmed == "*" {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

struct ProbeInfo {
    total_bytes: u64,
    accepts_ranges: bool,
    resolved_url: String,
}

async fn probe_remote(
    client: &reqwest::Client,
    url: &str,
    opts: &PullOptions,
) -> Result<ProbeInfo, PullError> {
    for attempt in 0..=opts.max_retries {
        let mut req = client.head(url);
        if let Some(tok) = &opts.bearer_token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        match req.send().await {
            Ok(resp) => {
                let status = resp.status();
                let resolved_url = resp.url().to_string();
                if status.is_success() {
                    let accepts_ranges = resp
                        .headers()
                        .get(ACCEPT_RANGES)
                        .and_then(|v| v.to_str().ok())
                        .map(|v| !v.eq_ignore_ascii_case("none"))
                        .unwrap_or(true);
                    if let Some(len) = resp
                        .headers()
                        .get(CONTENT_LENGTH)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.parse::<u64>().ok())
                    {
                        return Ok(ProbeInfo {
                            total_bytes: len,
                            accepts_ranges,
                            resolved_url,
                        });
                    }
                    break;
                }
                if status == StatusCode::METHOD_NOT_ALLOWED
                    || status == StatusCode::NOT_IMPLEMENTED
                    || ((status == StatusCode::FORBIDDEN || status == StatusCode::BAD_REQUEST)
                        && resolved_url != url)
                {
                    break;
                }
                if is_retryable_status(status) && attempt < opts.max_retries {
                    tokio::time::sleep(backoff_duration(opts.base_backoff_ms, attempt)).await;
                    continue;
                }
                return Err(http_status_err(status, format!("HEAD {url}")));
            }
            Err(err) => {
                if attempt < opts.max_retries {
                    tokio::time::sleep(backoff_duration(opts.base_backoff_ms, attempt)).await;
                    continue;
                }
                return Err(PullError::Transport(err));
            }
        }
    }

    // Fallback when HEAD omits Content-Length or returns 405/501: probe bytes=0-0.
    for attempt in 0..=opts.max_retries {
        let mut req = client.get(url).header(RANGE, "bytes=0-0");
        if let Some(tok) = &opts.bearer_token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        match req.send().await {
            Ok(resp) => {
                let status = resp.status();
                let resolved_url = resp.url().to_string();
                if status == StatusCode::PARTIAL_CONTENT {
                    let total = resp
                        .headers()
                        .get(CONTENT_RANGE)
                        .and_then(|v| v.to_str().ok())
                        .and_then(parse_total_from_content_range)
                        .ok_or_else(|| PullError::MissingLength(url.to_string()))?;
                    return Ok(ProbeInfo {
                        total_bytes: total,
                        accepts_ranges: true,
                        resolved_url,
                    });
                }
                if status == StatusCode::OK {
                    let len = resp
                        .headers()
                        .get(CONTENT_LENGTH)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.parse::<u64>().ok())
                        .ok_or_else(|| PullError::MissingLength(url.to_string()))?;
                    return Ok(ProbeInfo {
                        total_bytes: len,
                        accepts_ranges: false,
                        resolved_url,
                    });
                }
                if is_retryable_status(status) && attempt < opts.max_retries {
                    tokio::time::sleep(backoff_duration(opts.base_backoff_ms, attempt)).await;
                    continue;
                }
                return Err(http_status_err(status, format!("Range probe {url}")));
            }
            Err(err) => {
                if attempt < opts.max_retries {
                    tokio::time::sleep(backoff_duration(opts.base_backoff_ms, attempt)).await;
                    continue;
                }
                return Err(PullError::Transport(err));
            }
        }
    }
    Err(PullError::MissingLength(url.to_string()))
}

pub fn sha256_file_hex(path: &Path) -> Result<String, PullError> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        // ignore: fmt::Write for String cannot fail.
        let _ = write!(hex, "{b:02x}");
    }
    Ok(hex)
}

struct PullProgress {
    completed_files: AtomicUsize,
    total_files: usize,
    downloaded_bytes: AtomicU64,
    total_bytes: AtomicU64,
}

impl PullProgress {
    fn new(total_files: usize, total_bytes: u64) -> Self {
        Self {
            completed_files: AtomicUsize::new(0),
            total_files,
            downloaded_bytes: AtomicU64::new(0),
            total_bytes: AtomicU64::new(total_bytes),
        }
    }
}

async fn flush_write_batch(
    part_file: &Arc<File>,
    offset: u64,
    mut buf: Vec<u8>,
) -> Result<Vec<u8>, PullError> {
    if buf.is_empty() {
        return Ok(buf);
    }
    let file_ref = Arc::clone(part_file);
    let mut returned = tokio::task::spawn_blocking(move || -> std::io::Result<Vec<u8>> {
        write_at_file(&file_ref, offset, &buf)?;
        buf.clear();
        Ok(buf)
    })
    .await
    .map_err(|e| PullError::Join(e.to_string()))??;
    returned.clear();
    Ok(returned)
}

#[allow(clippy::too_many_arguments)]
async fn download_segment_with_retry(
    client: &reqwest::Client,
    initial_url: &str,
    resolved_url: &Arc<RwLock<String>>,
    seg_idx: usize,
    start: u64,
    end: u64,
    part_file: &Arc<File>,
    opts: &PullOptions,
    progress: Option<&Arc<PullProgress>>,
) -> Result<u64, PullError> {
    let expected_len = end - start + 1;
    let range_hdr = format!("bytes={start}-{end}");
    let batch_cap = WRITE_BATCH_BYTES.min(expected_len as usize).max(1);
    let mut write_buf = Vec::with_capacity(batch_cap);
    let mut reprobed = false;

    for attempt in 0..=opts.max_retries {
        let target_url = resolved_url.read().await.clone();
        let mut req = client.get(&target_url).header(RANGE, &range_hdr);
        if let Some(tok) = &opts.bearer_token
            && should_send_bearer(initial_url, &target_url)
        {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        let resp = match req.send().await {
            Ok(r) => r,
            Err(err) => {
                if attempt < opts.max_retries {
                    tokio::time::sleep(backoff_duration(opts.base_backoff_ms, attempt)).await;
                    continue;
                }
                return Err(PullError::Transport(err));
            }
        };

        let status = resp.status();
        if (status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN)
            && target_url != initial_url
            && !reprobed
        {
            reprobed = true;
            if let Ok(fresh) = probe_remote(client, initial_url, opts).await {
                *resolved_url.write().await = fresh.resolved_url;
                continue;
            }
        }
        if is_retryable_status(status) {
            if attempt < opts.max_retries {
                tokio::time::sleep(backoff_duration(opts.base_backoff_ms, attempt)).await;
                continue;
            }
            return Err(http_status_err(status, format!("GET {target_url} {range_hdr}")));
        }
        if status != StatusCode::PARTIAL_CONTENT && status != StatusCode::OK {
            return Err(http_status_err(status, format!("GET {target_url} {range_hdr}")));
        }
        if status == StatusCode::OK && start > 0 {
            return Err(PullError::RangeMismatch {
                segment: seg_idx,
                detail: "server returned 200 OK instead of 206 Partial Content".into(),
            });
        }

        let mut stream = resp.bytes_stream();
        let mut flushed_cursor = start;
        write_buf.clear();
        let mut stream_err = None;
        while let Some(chunk_res) = stream.next().await {
            match chunk_res {
                Ok(chunk) => {
                    let next_total = flushed_cursor - start + (write_buf.len() + chunk.len()) as u64;
                    if next_total > expected_len {
                        return Err(PullError::RangeMismatch {
                            segment: seg_idx,
                            detail: format!("segment exceeded expected {expected_len} bytes"),
                        });
                    }
                    write_buf.extend_from_slice(&chunk);
                    if write_buf.len() >= WRITE_BATCH_BYTES {
                        let batch_len = write_buf.len() as u64;
                        let buf = std::mem::take(&mut write_buf);
                        write_buf = flush_write_batch(part_file, flushed_cursor, buf).await?;
                        flushed_cursor += batch_len;
                        if let Some(p) = progress {
                            p.downloaded_bytes.fetch_add(batch_len, Ordering::Relaxed);
                        }
                    }
                }
                Err(err) => {
                    stream_err = Some(err);
                    break;
                }
            }
        }
        if let Some(err) = stream_err {
            if attempt < opts.max_retries {
                // Rewind progress delta only if bytes were flushed? We only add to progress on flush,
                // and unflushed write_buf is discarded before retry.
                tokio::time::sleep(backoff_duration(opts.base_backoff_ms, attempt)).await;
                continue;
            }
            return Err(PullError::Transport(err));
        }
        if !write_buf.is_empty() {
            let tail_len = write_buf.len() as u64;
            let buf = std::mem::take(&mut write_buf);
            write_buf = flush_write_batch(part_file, flushed_cursor, buf).await?;
            flushed_cursor += tail_len;
            if let Some(p) = progress {
                p.downloaded_bytes.fetch_add(tail_len, Ordering::Relaxed);
            }
        }

        let written = flushed_cursor - start;
        if written != expected_len {
            if attempt < opts.max_retries {
                tokio::time::sleep(backoff_duration(opts.base_backoff_ms, attempt)).await;
                continue;
            }
            return Err(PullError::RangeMismatch {
                segment: seg_idx,
                detail: format!("wrote {written} bytes, expected {expected_len}"),
            });
        }
        return Ok(written);
    }

    Err(PullError::RangeMismatch {
        segment: seg_idx,
        detail: "exhausted retry attempts".into(),
    })
}

fn select_resume_segment_layout(
    part_p: &Path,
    bmap_p: &Path,
    total_bytes: u64,
    requested_seg: u64,
) -> (u64, usize, bool) {
    if total_bytes == 0 {
        return (requested_seg, 0, false);
    }
    let req_segs = total_bytes.div_ceil(requested_seg) as usize;
    let legacy_segs = total_bytes.div_ceil(LEGACY_SEGMENT) as usize;
    let part_ok = part_p.exists() && fs::metadata(part_p).map(|m| m.len()).unwrap_or(u64::MAX) == total_bytes;
    if part_ok && bmap_p.exists() {
        let bmap_len = fs::metadata(bmap_p).map(|m| m.len()).unwrap_or(u64::MAX);
        if bmap_len == req_segs as u64 {
            return (requested_seg, req_segs, true);
        }
        if bmap_len == legacy_segs as u64 {
            return (LEGACY_SEGMENT, legacy_segs, true);
        }
    }
    (requested_seg, req_segs, false)
}

#[allow(clippy::too_many_arguments)]
async fn download_file_network_stage(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    expected_sha256: Option<&str>,
    opts: &PullOptions,
    shared_sem: Option<Arc<Semaphore>>,
    progress: Option<&Arc<PullProgress>>,
    allow_sidecar: bool,
) -> Result<tokio::task::JoinHandle<Result<PullOutcome, PullError>>, PullError> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }

    if dest.exists()
        && let Some(expected) = expected_sha256
    {
        if allow_sidecar && let Some((sz, hash)) = try_read_verified_sidecar(dest, Some(expected)) {
            if let Some(p) = progress {
                p.downloaded_bytes.fetch_add(sz, Ordering::Relaxed);
                p.completed_files.fetch_add(1, Ordering::Relaxed);
            }
            let dest_out = dest.to_path_buf();
            return Ok(tokio::spawn(async move {
                Ok(PullOutcome {
                    dest_path: dest_out,
                    total_bytes: sz,
                    bytes_downloaded: 0,
                    segments_total: 0,
                    segments_resumed: 0,
                    sha256_hex: hash,
                })
            }));
        }

        let dest_clone = dest.to_path_buf();
        let existing_hash =
            tokio::task::spawn_blocking(move || sha256_file_hex(&dest_clone))
                .await
                .map_err(|e| PullError::Join(e.to_string()))??;
        if existing_hash.eq_ignore_ascii_case(expected) {
            let meta = fs::metadata(dest)?;
            let sz = meta.len();
            let _ = write_verified_sidecar(dest, &existing_hash); // ignore: sidecar cache write is advisory.
            if let Some(p) = progress {
                p.downloaded_bytes.fetch_add(sz, Ordering::Relaxed);
                p.completed_files.fetch_add(1, Ordering::Relaxed);
            }
            let dest_out = dest.to_path_buf();
            return Ok(tokio::spawn(async move {
                Ok(PullOutcome {
                    dest_path: dest_out,
                    total_bytes: sz,
                    bytes_downloaded: 0,
                    segments_total: 0,
                    segments_resumed: 0,
                    sha256_hex: existing_hash,
                })
            }));
        }
    }

    let probe = probe_remote(client, url, opts).await?;
    let total_bytes = probe.total_bytes;
    let requested_seg = opts.segment_bytes.max(1);

    let part_path = part_path_for(dest);
    let bitmap_path = bitmap_path_for(dest);

    let (part_file, bitmap_file, bitmap_state, seg_size, num_segments) = {
        let part_p = part_path.clone();
        let bmap_p = bitmap_path.clone();
        tokio::task::spawn_blocking(move || -> Result<(File, File, Vec<u8>, u64, usize), PullError> {
            let (seg_size, num_segments, valid_resume) =
                select_resume_segment_layout(&part_p, &bmap_p, total_bytes, requested_seg);

            let pf = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(!valid_resume)
                .open(&part_p)?;
            pf.set_len(total_bytes)?;

            let mut bf = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(!valid_resume)
                .open(&bmap_p)?;

            let mut state = vec![0u8; num_segments];
            if valid_resume && num_segments > 0 {
                bf.seek(SeekFrom::Start(0))?;
                bf.read_exact(&mut state)?;
                for b in &mut state {
                    if *b != 1 {
                        *b = 0;
                    }
                }
            } else {
                bf.set_len(num_segments as u64)?;
                if num_segments > 0 {
                    bf.seek(SeekFrom::Start(0))?;
                    bf.write_all(&state)?;
                    bf.sync_data()?;
                }
            }
            Ok((pf, bf, state, seg_size, num_segments))
        })
        .await
        .map_err(|e| PullError::Join(e.to_string()))??
    };

    let part_arc = Arc::new(part_file);
    let bmap_arc = Arc::new(bitmap_file);
    let segments_resumed = bitmap_state.iter().filter(|&&b| b == 1).count();
    if let Some(p) = progress {
        let mut resumed_bytes = 0u64;
        for (idx, &done) in bitmap_state.iter().enumerate() {
            if done == 1 {
                let s = (idx as u64) * seg_size;
                let e = (s + seg_size - 1).min(total_bytes.saturating_sub(1));
                resumed_bytes += e.saturating_sub(s) + 1;
            }
        }
        if resumed_bytes > 0 {
            p.downloaded_bytes.fetch_add(resumed_bytes, Ordering::Relaxed);
        }
    }

    let mut bytes_downloaded = 0u64;
    let resolved_url = Arc::new(RwLock::new(probe.resolved_url));

    if total_bytes > 0 {
        if !probe.accepts_ranges {
            // Single-stream fallback when the upstream rejects Range requests.
            let target_url = resolved_url.read().await.clone();
            let mut req = client.get(&target_url);
            if let Some(tok) = &opts.bearer_token
                && should_send_bearer(url, &target_url)
            {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
            let resp = req.send().await?;
            if !resp.status().is_success() {
                return Err(http_status_err(resp.status(), format!("GET {target_url}")));
            }
            let mut stream = resp.bytes_stream();
            let mut offset = 0u64;
            let mut write_buf = Vec::with_capacity(WRITE_BATCH_BYTES.min(total_bytes as usize).max(1));
            while let Some(chunk) = stream.next().await {
                let chunk = chunk?;
                write_buf.extend_from_slice(&chunk);
                if write_buf.len() >= WRITE_BATCH_BYTES {
                    let batch_len = write_buf.len() as u64;
                    let buf = std::mem::take(&mut write_buf);
                    write_buf = flush_write_batch(&part_arc, offset, buf).await?;
                    offset += batch_len;
                    if let Some(p) = progress {
                        p.downloaded_bytes.fetch_add(batch_len, Ordering::Relaxed);
                    }
                }
            }
            if !write_buf.is_empty() {
                let tail_len = write_buf.len() as u64;
                let buf = std::mem::take(&mut write_buf);
                let _returned = flush_write_batch(&part_arc, offset, buf).await?;
                offset += tail_len;
                if let Some(p) = progress {
                    p.downloaded_bytes.fetch_add(tail_len, Ordering::Relaxed);
                }
            }
            if offset != total_bytes {
                return Err(PullError::RangeMismatch {
                    segment: 0,
                    detail: format!("full stream wrote {offset} != {total_bytes}"),
                });
            }
            bytes_downloaded = offset;
        } else {
            let sem = shared_sem.unwrap_or_else(|| Arc::new(Semaphore::new(opts.concurrency.max(1))));
            let mut handles = Vec::new();
            for (seg_idx, &done) in bitmap_state.iter().enumerate() {
                if done == 1 {
                    continue;
                }
                let start = (seg_idx as u64) * seg_size;
                let end = (start + seg_size - 1).min(total_bytes - 1);
                let permit = sem
                    .clone()
                    .acquire_owned()
                    .await
                    .map_err(|e| PullError::Join(e.to_string()))?;
                let client_c = client.clone();
                let init_url_c = url.to_string();
                let res_url_c = Arc::clone(&resolved_url);
                let part_c = Arc::clone(&part_arc);
                let bmap_c = Arc::clone(&bmap_arc);
                let opts_c = opts.clone();
                let prog_c = progress.cloned();

                handles.push(tokio::spawn(async move {
                    let _permit = permit;
                    let written = download_segment_with_retry(
                        &client_c,
                        &init_url_c,
                        &res_url_c,
                        seg_idx,
                        start,
                        end,
                        &part_c,
                        &opts_c,
                        prog_c.as_ref(),
                    )
                    .await?;
                    tokio::task::spawn_blocking(move || -> Result<(), PullError> {
                        write_at_file(&bmap_c, seg_idx as u64, &[1u8])?;
                        Ok(())
                    })
                    .await
                    .map_err(|e| PullError::Join(e.to_string()))??;
                    Ok::<u64, PullError>(written)
                }));
            }
            for h in handles {
                let n = h.await.map_err(|e| PullError::Join(e.to_string()))??;
                bytes_downloaded += n;
            }
        }
    }

    drop(part_arc);
    drop(bmap_arc);

    let dest_owned = dest.to_path_buf();
    let expected_owned = expected_sha256.map(ToString::to_string);
    let prog_done = progress.cloned();
    Ok(tokio::task::spawn_blocking(move || -> Result<PullOutcome, PullError> {
        let actual_sha = sha256_file_hex(&part_path)?;
        if let Some(ref expected) = expected_owned
            && !actual_sha.eq_ignore_ascii_case(expected)
        {
            let _ = fs::remove_file(&part_path); // ignore: best-effort cleanup of mismatched .part file.
            let _ = fs::remove_file(&bitmap_path); // ignore: best-effort cleanup of mismatched bitmap.
            return Err(PullError::Sha256Mismatch {
                expected: expected.clone(),
                actual: actual_sha,
            });
        }

        // Windows FlushFileBuffers (File::sync_all) requires GENERIC_WRITE on the handle.
        let f = OpenOptions::new().read(true).write(true).open(&part_path)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&part_path, &dest_owned)?;
        if bitmap_path.exists() {
            let _ = fs::remove_file(&bitmap_path); // ignore: final file is already atomically renamed.
        }
        let _ = write_verified_sidecar(&dest_owned, &actual_sha); // ignore: sidecar cache write is advisory.
        if let Some(p) = prog_done {
            p.completed_files.fetch_add(1, Ordering::Relaxed);
        }

        Ok(PullOutcome {
            dest_path: dest_owned,
            total_bytes,
            bytes_downloaded,
            segments_total: num_segments,
            segments_resumed,
            sha256_hex: actual_sha,
        })
    }))
}

pub async fn download_file(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    expected_sha256: Option<&str>,
    opts: &PullOptions,
) -> Result<PullOutcome, PullError> {
    let handle = download_file_network_stage(
        client,
        url,
        dest,
        expected_sha256,
        opts,
        None,
        None,
        true,
    )
    .await?;
    handle.await.map_err(|e| PullError::Join(e.to_string()))?
}

async fn fetch_tree_page(
    client: &reqwest::Client,
    url: &str,
    bearer_token: Option<&str>,
) -> Result<(StatusCode, Option<String>, Option<Vec<HfTreeEntry>>), PullError> {
    let mut req = client.get(url);
    if let Some(tok) = bearer_token {
        req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
    }
    let resp = req.send().await?;
    let status = resp.status();
    let commit = resp
        .headers()
        .get("x-repo-commit")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && validate_rel_path(s).is_ok());
    if !status.is_success() {
        return Ok((status, commit, None));
    }
    let items: Vec<HfTreeEntry> = resp.json().await?;
    Ok((status, commit, Some(items)))
}

pub async fn list_hf_repo_tree(
    client: &reqwest::Client,
    base_url: &str,
    repo_id: &str,
    revision: &str,
    bearer_token: Option<&str>,
) -> Result<(Vec<HfTreeEntry>, Option<String>), PullError> {
    validate_rel_path(repo_id).map_err(|_| PullError::InvalidRepoId(repo_id.to_string()))?;
    validate_rel_path(revision)?;
    let base = base_url.trim_end_matches('/');

    let rec_url = format!("{base}/api/models/{repo_id}/tree/{revision}?recursive=true");
    let (status, mut commit, items_opt) = fetch_tree_page(client, &rec_url, bearer_token).await?;
    let was_recursive = items_opt.is_some();
    let items = if let Some(items) = items_opt {
        items
    } else if matches!(status.as_u16(), 400 | 404 | 422 | 501) {
        let plain_url = format!("{base}/api/models/{repo_id}/tree/{revision}");
        let (p_status, p_commit, p_items_opt) =
            fetch_tree_page(client, &plain_url, bearer_token).await?;
        if commit.is_none() {
            commit = p_commit;
        }
        let Some(p_items) = p_items_opt else {
            return Err(http_status_err(p_status, format!("list tree {plain_url}")));
        };
        p_items
    } else {
        return Err(http_status_err(status, format!("list tree {rec_url}")));
    };

    let mut files = Vec::new();
    let mut seen_paths = BTreeSet::new();
    let mut dirs = VecDeque::new();
    for item in items {
        if item.kind == "file" {
            validate_rel_path(&item.path)?;
            if seen_paths.insert(item.path.clone()) {
                files.push(item);
            }
        } else if !was_recursive && item.kind == "directory" && validate_rel_path(&item.path).is_ok()
        {
            dirs.push_back((item.path, 1usize));
        }
    }

    // Bounded walk only when a non-recursive server returned top-level directory entries.
    if !was_recursive {
        let mut visited = 0usize;
        while let Some((dir_path, depth)) = dirs.pop_front() {
            if depth > 4 || visited >= 64 {
                break;
            }
            visited += 1;
            let sub_url = format!("{base}/api/models/{repo_id}/tree/{revision}/{dir_path}");
            let (_, _, sub_opt) = fetch_tree_page(client, &sub_url, bearer_token).await?;
            let Some(sub_items) = sub_opt else {
                continue;
            };
            for item in sub_items {
                if item.kind == "file" {
                    validate_rel_path(&item.path)?;
                    if seen_paths.insert(item.path.clone()) {
                        files.push(item);
                    }
                } else if item.kind == "directory" && validate_rel_path(&item.path).is_ok() {
                    dirs.push_back((item.path, depth + 1));
                }
            }
        }
    }

    Ok((files, commit))
}

pub async fn list_hf_repo_refs(
    client: &reqwest::Client,
    base_url: &str,
    repo_id: &str,
    bearer_token: Option<&str>,
) -> Result<Vec<HfBranchRef>, PullError> {
    validate_rel_path(repo_id).map_err(|_| PullError::InvalidRepoId(repo_id.to_string()))?;
    let base = base_url.trim_end_matches('/');
    let url = format!("{base}/api/models/{repo_id}/refs");
    let mut req = client.get(&url);
    if let Some(tok) = bearer_token {
        req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
    }
    let resp = req.send().await?;
    let status = resp.status();
    if matches!(status.as_u16(), 400 | 404 | 422 | 501) {
        return Ok(Vec::new());
    }
    if !status.is_success() {
        return Err(http_status_err(status, format!("list refs {url}")));
    }
    let parsed: HfRefsResponse = resp.json().await?;
    Ok(parsed.branches)
}

#[derive(Deserialize)]
struct MsFileEntry {
    #[serde(rename = "Type", alias = "type", default)]
    kind: String,
    #[serde(rename = "Path", alias = "path", default)]
    path: String,
    #[serde(rename = "Size", alias = "size", default)]
    size: Option<u64>,
    #[serde(rename = "Sha256", alias = "sha256", default)]
    sha256: Option<String>,
}

#[derive(Deserialize)]
struct MsDataNode {
    #[serde(rename = "Files", alias = "files", default)]
    files: Vec<MsFileEntry>,
}

#[derive(Deserialize)]
struct MsFilesEnvelope {
    #[serde(rename = "Code", alias = "code", default)]
    code: Option<i64>,
    #[serde(rename = "Message", alias = "message", default)]
    message: Option<String>,
    #[serde(rename = "Data", alias = "data", default)]
    data: Option<MsDataNode>,
}

pub async fn list_ms_repo_tree(
    client: &reqwest::Client,
    base_url: &str,
    repo_id: &str,
    revision: &str,
    bearer_token: Option<&str>,
) -> Result<(Vec<HfTreeEntry>, Option<String>), PullError> {
    validate_rel_path(repo_id).map_err(|_| PullError::InvalidRepoId(repo_id.to_string()))?;
    let segs: Vec<&str> = repo_id.split('/').filter(|s| !s.is_empty()).collect();
    if segs.len() != 2 {
        return Err(PullError::InvalidRepoId(repo_id.to_string()));
    }
    validate_rel_path(revision)?;
    let base = base_url.trim_end_matches('/');
    let url = format!("{base}/api/v1/models/{repo_id}/repo/files?Revision={revision}&Recursive=True");
    let mut req = client.get(&url);
    if let Some(tok) = bearer_token {
        req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
    }
    let resp = req.send().await?;
    let status = resp.status();
    if !status.is_success() {
        return Err(http_status_err(status, format!("list modelscope files {url}")));
    }
    let parsed: MsFilesEnvelope = resp.json().await?;
    if let Some(code) = parsed.code
        && code != 200
    {
        let msg = parsed
            .message
            .unwrap_or_else(|| format!("modelscope api error code {code}"));
        let http_code = u16::try_from(code).unwrap_or(502);
        return Err(PullError::HttpStatus {
            status: http_code,
            detail: msg,
        });
    }
    let Some(data) = parsed.data else {
        return Ok((Vec::new(), None));
    };
    let mut files = Vec::new();
    let mut seen_paths = BTreeSet::new();
    for item in data.files {
        let is_blob = item.kind.eq_ignore_ascii_case("blob") || item.kind.eq_ignore_ascii_case("file");
        if !is_blob || item.path.is_empty() {
            continue;
        }
        validate_rel_path(&item.path)?;
        if seen_paths.insert(item.path.clone()) {
            let lfs = item
                .sha256
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .and_then(|oid| item.size.map(|size| HfLfsInfo { oid, size }));
            files.push(HfTreeEntry {
                kind: "file".to_string(),
                path: item.path,
                size: item.size,
                lfs,
            });
        }
    }
    Ok((files, None))
}

pub async fn list_hf_repo_files(
    client: &reqwest::Client,
    base_url: &str,
    repo_id: &str,
    revision: &str,
    bearer_token: Option<&str>,
) -> Result<Vec<String>, PullError> {
    let (entries, _) =
        list_hf_repo_tree(client, base_url, repo_id, revision, bearer_token).await?;
    Ok(entries.into_iter().map(|e| e.path).collect())
}

struct PullFileTask {
    url: String,
    dest: PathBuf,
    expected_sha256: Option<String>,
    known_size: Option<u64>,
    is_small: bool,
    remove_gguf_header: bool,
}

fn spawn_progress_reporter(
    progress: Arc<PullProgress>,
    stop: Arc<Notify>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let start = Instant::now();
        let mut ticker = tokio::time::interval(Duration::from_millis(500));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let is_tty = std::io::stderr().is_terminal();
        let gib = 1024.0 * 1024.0 * 1024.0;
        let mb = 1024.0 * 1024.0;
        loop {
            tokio::select! {
                _ = stop.notified() => {
                    if is_tty {
                        let _ = writeln!(std::io::stderr()); // ignore: finish progress line cleanly.
                    }
                    break;
                }
                _ = ticker.tick() => {
                    let done_files = progress.completed_files.load(Ordering::Relaxed);
                    let cur = progress.downloaded_bytes.load(Ordering::Relaxed);
                    let tot = progress.total_bytes.load(Ordering::Relaxed).max(cur).max(1);
                    let elapsed = start.elapsed().as_secs_f64().max(0.05);
                    let rate_bps = (cur as f64) / elapsed;
                    let pct = ((cur as f64) * 100.0 / (tot as f64)).min(100.0);
                    let rem_bytes = tot.saturating_sub(cur) as f64;
                    let eta_s = if rate_bps > 1.0 {
                        (rem_bytes / rate_bps).round() as u64
                    } else {
                        0
                    };
                    let bar_width = 20usize;
                    let filled = ((pct / 100.0) * (bar_width as f64)).round() as usize;
                    let filled = filled.min(bar_width);
                    let bar = if filled >= bar_width {
                        "=".repeat(bar_width)
                    } else {
                        format!(
                            "{}>{}",
                            "=".repeat(filled),
                            " ".repeat(bar_width.saturating_sub(filled + 1))
                        )
                    };
                    let mut err = std::io::stderr().lock();
                    if is_tty {
                        let line = format!(
                            "[{bar}] {pct:5.1}% | {:.2}/{:.2} GiB | {:.1} MB/s | ETA {eta_s}s | {done_files}/{} files",
                            (cur as f64) / gib,
                            (tot as f64) / gib,
                            rate_bps / mb,
                            progress.total_files,
                        );
                        let _ = write!(err, "\r{line}\x1b[K"); // ignore: stderr progress write is best-effort.
                        let _ = err.flush(); // ignore: stderr flush is best-effort.
                    } else {
                        let line = format!(
                            "[pull] {done_files}/{} files | {:.2}/{:.2} GiB ({pct:.1}%) | {:.1} MB/s | ETA {eta_s}s",
                            progress.total_files,
                            (cur as f64) / gib,
                            (tot as f64) / gib,
                            rate_bps / mb,
                        );
                        let _ = writeln!(err, "{line}"); // ignore: stderr progress write is best-effort.
                    }
                }
            }
        }
    })
}

async fn execute_pull_tasks(
    bulk_client: &reqwest::Client,
    tasks: Vec<PullFileTask>,
    opts: &PullOptions,
    allow_sidecar: bool,
) -> Result<Vec<PullOutcome>, PullError> {
    if tasks.is_empty() {
        return Ok(Vec::new());
    }

    let known_total: u64 = tasks.iter().filter_map(|t| t.known_size).sum();
    let progress = Arc::new(PullProgress::new(tasks.len(), known_total));
    let stop_notify = Arc::new(Notify::new());
    let progress_handle = (known_total > PROGRESS_THRESHOLD_BYTES)
        .then(|| spawn_progress_reporter(Arc::clone(&progress), Arc::clone(&stop_notify)));

    let global_sem = Arc::new(Semaphore::new(opts.concurrency.max(1)));
    let shard_gate = Arc::new(Semaphore::new(SHARD_PIPELINE_CONCURRENCY));

    let mut small_tasks = Vec::new();
    let mut large_tasks = Vec::new();
    for (idx, t) in tasks.into_iter().enumerate() {
        if t.is_small {
            small_tasks.push((idx, t));
        } else {
            large_tasks.push((idx, t));
        }
    }

    type PullStageHandle = tokio::task::JoinHandle<Result<PullOutcome, PullError>>;
    type IndexedPullStage = (usize, bool, PullStageHandle);

    let mut indexed_outcomes: Vec<(usize, PullOutcome)> = Vec::with_capacity(small_tasks.len() + large_tasks.len());
    let mut bg_handles: Vec<IndexedPullStage> = Vec::new();

    let run_res: Result<(), PullError> = async {
        // 1. Small/metadata files first.
        for (idx, t) in small_tasks {
            let handle = download_file_network_stage(
                bulk_client,
                &t.url,
                &t.dest,
                t.expected_sha256.as_deref(),
                opts,
                Some(Arc::clone(&global_sem)),
                Some(&progress),
                allow_sidecar,
            )
            .await?;
            let outcome = handle.await.map_err(|e| PullError::Join(e.to_string()))??;
            if t.remove_gguf_header {
                let hdr_path = PathBuf::from(format!("{}.header", t.dest.display()));
                if hdr_path.exists() {
                    let _ = fs::remove_file(&hdr_path); // ignore: full gguf replaces metadata header stub.
                }
            }
            indexed_outcomes.push((idx, outcome));
        }

        // 2. Large shards pipelined across up to 4 concurrent shard tasks sharing one global semaphore,
        // overlapping SHA-256 + sync_all + rename in background while subsequent shards download.
        let mut net_handles = Vec::with_capacity(large_tasks.len());
        for (idx, t) in large_tasks {
            let shard_permit = shard_gate
                .clone()
                .acquire_owned()
                .await
                .map_err(|e| PullError::Join(e.to_string()))?;
            let client_c = bulk_client.clone();
            let opts_c = opts.clone();
            let sem_c = Arc::clone(&global_sem);
            let prog_c = Arc::clone(&progress);
            net_handles.push(tokio::spawn(async move {
                let net_res = download_file_network_stage(
                    &client_c,
                    &t.url,
                    &t.dest,
                    t.expected_sha256.as_deref(),
                    &opts_c,
                    Some(sem_c),
                    Some(&prog_c),
                    allow_sidecar,
                )
                .await;
                drop(shard_permit);
                let finalize_handle = net_res?;
                Ok::<_, PullError>((idx, t.remove_gguf_header, finalize_handle))
            }));
        }

        for nh in net_handles {
            let (idx, rm_hdr, fh) = nh.await.map_err(|e| PullError::Join(e.to_string()))??;
            bg_handles.push((idx, rm_hdr, fh));
        }

        for (idx, rm_hdr, fh) in bg_handles {
            let outcome = fh.await.map_err(|e| PullError::Join(e.to_string()))??;
            if rm_hdr {
                let hdr_path = PathBuf::from(format!("{}.header", outcome.dest_path.display()));
                if hdr_path.exists() {
                    let _ = fs::remove_file(&hdr_path); // ignore: full gguf replaces metadata header stub.
                }
            }
            indexed_outcomes.push((idx, outcome));
        }
        Ok(())
    }
    .await;

    stop_notify.notify_waiters();
    if let Some(ph) = progress_handle {
        let _ = ph.await; // ignore: progress reporter task exit on completion.
    }
    run_res?;

    indexed_outcomes.sort_by_key(|(idx, _)| *idx);
    Ok(indexed_outcomes.into_iter().map(|(_, o)| o).collect())
}

pub async fn pull_hf_files(
    repo_id: &str,
    revision: &str,
    files: &[String],
    out_dir: &Path,
    opts: &PullOptions,
) -> Result<Vec<PullOutcome>, PullError> {
    let hub_client = build_hub_http_client()?;
    let bulk_client = build_bulk_http_client()?;

    let (target_files, sizes_map): (Vec<String>, HashMap<String, Option<u64>>) = if files.is_empty() {
        let (entries, _) = list_hf_repo_tree(
            &hub_client,
            &opts.base_url,
            repo_id,
            revision,
            opts.bearer_token.as_deref(),
        )
        .await?;
        let map = entries
            .iter()
            .map(|e| (e.path.clone(), e.lfs.as_ref().map(|l| l.size).or(e.size)))
            .collect();
        (entries.into_iter().map(|e| e.path).collect(), map)
    } else {
        (files.to_vec(), HashMap::new())
    };

    let mut tasks = Vec::with_capacity(target_files.len());
    for rel in &target_files {
        let dest = safe_join_rel(out_dir, rel)?;
        let url = hf_resolve_url(&opts.base_url, repo_id, revision, rel)?;
        let known_size = sizes_map.get(rel).copied().flatten();
        let is_small = is_metadata_or_template_file(rel)
            || known_size.is_some_and(|s| s < LEGACY_SEGMENT);
        tasks.push(PullFileTask {
            url,
            dest,
            expected_sha256: None,
            known_size,
            is_small,
            remove_gguf_header: false,
        });
    }
    execute_pull_tasks(&bulk_client, tasks, opts, true).await
}

fn split_gguf_parts(path: &str) -> Option<(&str, u32, u32)> {
    if path.len() < 5 || !path[path.len() - 5..].eq_ignore_ascii_case(".gguf") {
        return None;
    }
    let stem = &path[..path.len() - 5];
    let (before_of, total_s) = stem.rsplit_once("-of-")?;
    if total_s.is_empty() || !total_s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (prefix, idx_s) = before_of.rsplit_once('-')?;
    if idx_s.is_empty() || !idx_s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx = idx_s.parse::<u32>().ok()?;
    let total = total_s.parse::<u32>().ok()?;
    Some((prefix, idx, total))
}

fn expand_gguf_shards(chosen: &HfTreeEntry, files: &[&HfTreeEntry]) -> Vec<HfTreeEntry> {
    let Some((prefix, _, total)) = split_gguf_parts(&chosen.path) else {
        return vec![chosen.clone()];
    };
    let mut shards: Vec<(u32, HfTreeEntry)> = files
        .iter()
        .filter_map(|e| {
            let (p, idx, tot) = split_gguf_parts(&e.path)?;
            (p == prefix && tot == total).then(|| (idx, (*e).clone()))
        })
        .collect();
    shards.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.path.cmp(&b.1.path)));
    if shards.is_empty() {
        vec![chosen.clone()]
    } else {
        shards.into_iter().map(|(_, e)| e).collect()
    }
}

fn matches_quant_boundary(path_lower: &str, qtag_lower: &str) -> bool {
    if qtag_lower.is_empty() {
        return false;
    }
    let is_sep = |b: u8| matches!(b, b'-' | b'_' | b'.' | b'/');
    let bytes = path_lower.as_bytes();
    let q_bytes = qtag_lower.as_bytes();
    if bytes.len() < q_bytes.len() {
        return false;
    }
    for start in 0..=bytes.len() - q_bytes.len() {
        if &bytes[start..start + q_bytes.len()] != q_bytes {
            continue;
        }
        let left_ok = start == 0 || is_sep(bytes[start - 1]);
        let end = start + q_bytes.len();
        let right_ok = end == bytes.len() || is_sep(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

fn is_skipped_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    for comp in Path::new(&lower).components() {
        if let Component::Normal(seg) = comp {
            let s = seg.to_string_lossy();
            if matches!(s.as_ref(), "original" | ".git" | "__pycache__" | "flax" | "onnx") {
                return true;
            }
        }
    }
    let base = Path::new(&lower)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    if base == "cal_trace.safetensors" {
        return true;
    }
    [
        ".bin", ".pt", ".pth", ".onnx", ".h5", ".tflite", ".ot", ".msgpack", ".ckpt", ".pkl",
        ".tar", ".zip", ".npz", ".npy", ".pb",
    ]
    .iter()
    .any(|ext| lower.ends_with(ext))
}

fn is_metadata_or_template_file(path: &str) -> bool {
    if is_skipped_path(path) {
        return false;
    }
    let lower = path.to_ascii_lowercase();
    let base = Path::new(&lower)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    matches!(
        base,
        "config.json"
            | "generation_config.json"
            | "quantization_config.json"
            | "tokenizer.json"
            | "tokenizer_config.json"
            | "special_tokens_map.json"
            | "added_tokens.json"
            | "vocab.json"
            | "merges.txt"
            | "tokenizer.model"
            | "spiece.model"
            | "chat_template.jinja"
            | "chat_template.json"
            | "preprocessor_config.json"
            | "image_processor_config.json"
            | "video_preprocessor_config.json"
    ) || lower.ends_with(".jinja")
        || lower.ends_with(".safetensors.index.json")
        || lower == "dflash2/config.json"
        || lower == "tokenizer-compat/tokenizer.json"
        || lower == "tokenizer-compat/tokenizer_config.json"
}

pub fn is_mtp_gguf_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        return false;
    }
    for comp in Path::new(&lower).components() {
        if let Component::Normal(seg) = comp {
            let s = seg.to_string_lossy();
            if matches!(s.as_ref(), "mtp" | "dflash" | "dflash2") {
                return true;
            }
        }
    }
    let base = Path::new(&lower)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let stem = base.strip_suffix(".gguf").unwrap_or(base);
    stem.starts_with("mtp-")
        || stem.starts_with("mtp_")
        || stem.contains("-mtp-")
        || stem.contains("_mtp_")
        || stem.ends_with("-mtp")
        || stem.ends_with("_mtp")
        || stem.starts_with("dflash-")
        || stem.starts_with("dflash_")
        || stem.contains("-dflash-")
        || stem.contains("_dflash_")
        || stem.ends_with("-dflash")
        || stem.ends_with("_dflash")
}

pub fn is_auxiliary_gguf_path(path: &str) -> bool {
    if is_mtp_gguf_path(path) {
        return true;
    }
    let lower = path.to_ascii_lowercase();
    for comp in Path::new(&lower).components() {
        if let Component::Normal(seg) = comp {
            let s = seg.to_string_lossy();
            if matches!(s.as_ref(), "mmproj" | "engram" | "ple") {
                return true;
            }
        }
    }
    let base = Path::new(&lower)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let stem = base.strip_suffix(".gguf").unwrap_or(base);
    stem.contains("mmproj")
        || stem.starts_with("engram-")
        || stem.contains("-engram-")
        || stem.ends_with("-engram")
        || stem.starts_with("ple-")
        || stem.contains("-ple-")
        || stem.ends_with("-ple")
}

fn want_auxiliary_gguf(quant_tag_lower: &str) -> bool {
    ["mmproj", "mtp", "dflash", "engram", "ple"]
        .iter()
        .any(|tok| quant_tag_lower.contains(tok))
}

fn format_available_quants(ggufs: &[&HfTreeEntry]) -> Vec<String> {
    let mut labels = BTreeSet::new();
    for entry in ggufs {
        let label = if let Some((prefix, _, _)) = split_gguf_parts(&entry.path) {
            prefix.to_string()
        } else {
            entry
                .path
                .strip_suffix(".gguf")
                .or_else(|| entry.path.strip_suffix(".GGUF"))
                .unwrap_or(&entry.path)
                .to_string()
        };
        labels.insert(label);
    }
    labels.into_iter().collect()
}

pub fn select_repo_files(
    files: &[HfTreeEntry],
    spec: &HfModelSpec,
) -> Result<Vec<HfTreeEntry>, PullError> {
    select_repo_files_with_mtp(files, spec, false)
}

fn select_companion_mtp_entries(
    valid_files: &[&HfTreeEntry],
    quant_tag: Option<&str>,
) -> Vec<HfTreeEntry> {
    let mut mtp_ggufs: Vec<&HfTreeEntry> = valid_files
        .iter()
        .copied()
        .filter(|e| !is_skipped_path(&e.path) && is_mtp_gguf_path(&e.path))
        .collect();
    if mtp_ggufs.is_empty() {
        return Vec::new();
    }
    mtp_ggufs.sort_by(|a, b| a.path.cmp(&b.path));
    let q_lower = quant_tag.map(|q| q.to_ascii_lowercase());
    let chosen = q_lower
        .as_deref()
        .and_then(|ql| {
            mtp_ggufs
                .iter()
                .copied()
                .find(|e| matches_quant_boundary(&e.path.to_ascii_lowercase(), ql))
                .or_else(|| {
                    mtp_ggufs
                        .iter()
                        .copied()
                        .find(|e| e.path.to_ascii_lowercase().contains(ql))
                })
        })
        .or_else(|| {
            mtp_ggufs
                .iter()
                .copied()
                .find(|e| matches_quant_boundary(&e.path.to_ascii_lowercase(), "q8_0"))
        })
        .or_else(|| {
            mtp_ggufs
                .iter()
                .copied()
                .find(|e| matches_quant_boundary(&e.path.to_ascii_lowercase(), "bf16"))
        })
        .or_else(|| {
            mtp_ggufs
                .iter()
                .copied()
                .find(|e| matches_quant_boundary(&e.path.to_ascii_lowercase(), "f16"))
        })
        .unwrap_or(mtp_ggufs[0]);
    expand_gguf_shards(chosen, valid_files)
        .into_iter()
        .filter(|e| e.path.to_ascii_lowercase().ends_with(".gguf"))
        .collect()
}

pub fn select_repo_files_with_mtp(
    files: &[HfTreeEntry],
    spec: &HfModelSpec,
    with_mtp: bool,
) -> Result<Vec<HfTreeEntry>, PullError> {
    let mut valid_files: Vec<&HfTreeEntry> = files
        .iter()
        .filter(|e| e.kind == "file" && validate_rel_path(&e.path).is_ok())
        .collect();
    valid_files.sort_by(|a, b| a.path.cmp(&b.path));

    let mut selected = select_primary_repo_files(&valid_files, spec)?;
    if with_mtp && spec.filename.is_none() {
        let mut seen: BTreeSet<String> = selected.iter().map(|e| e.path.clone()).collect();
        for mtp in select_companion_mtp_entries(&valid_files, spec.quant_tag.as_deref()) {
            if seen.insert(mtp.path.clone()) {
                selected.push(mtp);
            }
        }
        selected.sort_by(|a, b| a.path.cmp(&b.path));
    }
    Ok(selected)
}

fn select_primary_repo_files(
    valid_files: &[&HfTreeEntry],
    spec: &HfModelSpec,
) -> Result<Vec<HfTreeEntry>, PullError> {

    if let Some(fname) = &spec.filename {
        let matched = valid_files.iter().copied().find(|e| e.path == *fname).or_else(|| {
            if fname.contains('/') {
                None
            } else {
                valid_files.iter().copied().find(|e| {
                    Path::new(&e.path)
                        .file_name()
                        .and_then(|s| s.to_str())
                        == Some(fname.as_str())
                })
            }
        });
        let Some(entry) = matched else {
            return Err(PullError::NoMatchingFiles(format!(
                "file {fname:?} not found in {}",
                spec.repo_id
            )));
        };
        return Ok(expand_gguf_shards(entry, valid_files));
    }

    let mut ggufs: Vec<&HfTreeEntry> = valid_files
        .iter()
        .copied()
        .filter(|e| !is_skipped_path(&e.path) && e.path.to_ascii_lowercase().ends_with(".gguf"))
        .collect();

    if let Some(qtag) = &spec.quant_tag {
        let q_lower = qtag.to_ascii_lowercase();
        let want_aux = want_auxiliary_gguf(&q_lower);
        let mut candidates: Vec<&HfTreeEntry> = ggufs
            .iter()
            .copied()
            .filter(|e| want_aux || !is_auxiliary_gguf_path(&e.path))
            .collect();
        candidates.sort_by(|a, b| {
            a.path
                .contains('/')
                .cmp(&b.path.contains('/'))
                .then_with(|| a.path.cmp(&b.path))
        });
        let chosen = candidates
            .iter()
            .copied()
            .find(|e| matches_quant_boundary(&e.path.to_ascii_lowercase(), &q_lower))
            .or_else(|| {
                candidates
                    .iter()
                    .copied()
                    .find(|e| e.path.to_ascii_lowercase().contains(&q_lower))
            });
        let Some(entry) = chosen else {
            let avail = format_available_quants(&candidates);
            return Err(PullError::NoMatchingFiles(format!(
                "no GGUF matching quant {qtag:?} in {}; available: [{}]",
                spec.repo_id,
                avail.join(", ")
            )));
        };
        return Ok(expand_gguf_shards(entry, valid_files));
    }

    let safetensors: Vec<&HfTreeEntry> = valid_files
        .iter()
        .copied()
        .filter(|e| {
            !is_skipped_path(&e.path) && e.path.to_ascii_lowercase().ends_with(".safetensors")
        })
        .collect();
    let st_indices: Vec<&HfTreeEntry> = valid_files
        .iter()
        .copied()
        .filter(|e| {
            !is_skipped_path(&e.path)
                && e.path.to_ascii_lowercase().ends_with(".safetensors.index.json")
        })
        .collect();

    if !safetensors.is_empty() || !st_indices.is_empty() {
        let mut selected: Vec<HfTreeEntry> = valid_files
            .iter()
            .copied()
            .filter(|e| {
                if is_skipped_path(&e.path) {
                    return false;
                }
                let lower = e.path.to_ascii_lowercase();
                lower.ends_with(".safetensors") || is_metadata_or_template_file(&e.path)
            })
            .cloned()
            .collect();
        if selected.is_empty() {
            return Err(PullError::NoMatchingFiles(format!(
                "no safetensors or config files found in {}",
                spec.repo_id
            )));
        }
        selected.sort_by(|a, b| a.path.cmp(&b.path));
        return Ok(selected);
    }

    if !ggufs.is_empty() {
        let non_aux: Vec<&HfTreeEntry> = ggufs
            .iter()
            .copied()
            .filter(|e| !is_auxiliary_gguf_path(&e.path))
            .collect();
        if !non_aux.is_empty() {
            ggufs = non_aux;
        }
        ggufs.sort_by(|a, b| {
            a.path
                .contains('/')
                .cmp(&b.path.contains('/'))
                .then_with(|| a.path.cmp(&b.path))
        });
        let chosen = ggufs
            .iter()
            .copied()
            .find(|e| matches_quant_boundary(&e.path.to_ascii_lowercase(), "q4_k_m"))
            .or_else(|| {
                ggufs
                    .iter()
                    .copied()
                    .find(|e| matches_quant_boundary(&e.path.to_ascii_lowercase(), "q8_0"))
            })
            .unwrap_or(ggufs[0]);
        return Ok(expand_gguf_shards(chosen, valid_files));
    }

    Err(PullError::NoMatchingFiles(format!(
        "no safetensors or gguf model weights found in {}",
        spec.repo_id
    )))
}

pub fn tree_has_model_weights(files: &[HfTreeEntry]) -> bool {
    files.iter().any(|e| {
        if e.kind != "file" || validate_rel_path(&e.path).is_err() || is_skipped_path(&e.path) {
            return false;
        }
        let lower = e.path.to_ascii_lowercase();
        lower.ends_with(".gguf")
            || lower.ends_with(".safetensors")
            || lower.ends_with(".safetensors.index.json")
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BranchScaleMode {
    Plain,
    Sc,
    Scp,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct BranchBpwInfo {
    bpw: f64,
    mode: BranchScaleMode,
}

fn detect_branch_scale_mode(lower: &str) -> BranchScaleMode {
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if tok == "scp" {
            return BranchScaleMode::Scp;
        }
        if tok == "sc" {
            return BranchScaleMode::Sc;
        }
    }
    BranchScaleMode::Plain
}

pub fn parse_branch_bpw(branch: &str) -> Option<f64> {
    parse_branch_bpw_info(branch).map(|info| info.bpw)
}

fn parse_branch_bpw_info(branch: &str) -> Option<BranchBpwInfo> {
    let lower = branch.to_ascii_lowercase();
    for (idx, _) in lower.match_indices("bpw") {
        let prefix = lower[..idx].trim_end_matches(['_', '-']);
        let bytes = prefix.as_bytes();
        let mut start = bytes.len();
        while start > 0 && (bytes[start - 1].is_ascii_digit() || bytes[start - 1] == b'.') {
            start -= 1;
        }
        let num_str = &prefix[start..];
        if !num_str.is_empty()
            && num_str.bytes().any(|b| b.is_ascii_digit())
            && let Ok(bpw) = num_str.parse::<f64>()
            && bpw.is_finite()
            && bpw > 0.0
            && bpw <= 32.0
        {
            return Some(BranchBpwInfo {
                bpw,
                mode: detect_branch_scale_mode(&lower),
            });
        }
    }
    None
}

fn parse_query_bpw_info(query: &str) -> Option<BranchBpwInfo> {
    if let Some(info) = parse_branch_bpw_info(query) {
        return Some(info);
    }
    let lower = query.trim().to_ascii_lowercase();
    let mode = detect_branch_scale_mode(&lower);
    let stripped = lower
        .strip_prefix("scp_")
        .or_else(|| lower.strip_prefix("scp-"))
        .or_else(|| lower.strip_prefix("sc_"))
        .or_else(|| lower.strip_prefix("sc-"))
        .unwrap_or(&lower);
    if !stripped.is_empty()
        && stripped.bytes().all(|b| b.is_ascii_digit() || b == b'.')
        && stripped.bytes().any(|b| b.is_ascii_digit())
        && let Ok(bpw) = stripped.parse::<f64>()
        && bpw.is_finite()
        && (0.5..=16.0).contains(&bpw)
    {
        return Some(BranchBpwInfo { bpw, mode });
    }
    None
}

fn non_main_branches(branches: &[HfBranchRef]) -> Vec<&HfBranchRef> {
    branches
        .iter()
        .filter(|b| !b.name.eq_ignore_ascii_case("main") && validate_rel_path(&b.name).is_ok())
        .collect()
}

pub fn select_matching_branch(branches: &[HfBranchRef], quant_tag: &str) -> Option<String> {
    let candidates = non_main_branches(branches);
    if candidates.is_empty() {
        return None;
    }
    let q_trim = quant_tag.trim();
    if q_trim.is_empty() {
        return None;
    }
    let q_lower = q_trim.to_ascii_lowercase();
    let q_mode = detect_branch_scale_mode(&q_lower);

    // Tier 1: exact case-insensitive branch match.
    if let Some(exact) = candidates
        .iter()
        .find(|b| b.name.eq_ignore_ascii_case(q_trim))
    {
        return Some(exact.name.clone());
    }

    // Tier 2: boundary or prefix match, preferring matching scale mode and shorter canonical names.
    let mut tier2: Vec<(&str, bool, bool, usize)> = candidates
        .iter()
        .filter_map(|b| {
            let b_lower = b.name.to_ascii_lowercase();
            let is_prefix = b_lower.starts_with(&q_lower)
                && b_lower
                    .as_bytes()
                    .get(q_lower.len())
                    .is_none_or(|c| matches!(*c, b'_' | b'-' | b'/' | b'.'));
            let is_boundary = is_prefix || matches_quant_boundary(&b_lower, &q_lower);
            if !is_boundary {
                return None;
            }
            let b_mode = detect_branch_scale_mode(&b_lower);
            Some((b.name.as_str(), b_mode != q_mode, !is_prefix, b.name.len()))
        })
        .collect();
    if !tier2.is_empty() {
        tier2.sort_by(|a, b| {
            a.1.cmp(&b.1)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
                .then_with(|| a.0.cmp(b.0))
        });
        return Some(tier2[0].0.to_string());
    }

    // Tier 3: numeric bpw match within tolerance (<= 0.65), honoring scale mode preference.
    if let Some(q_info) = parse_query_bpw_info(q_trim) {
        let mut tier3: Vec<(&str, bool, f64, usize)> = candidates
            .iter()
            .filter_map(|b| {
                let info = parse_branch_bpw_info(&b.name)?;
                if q_info.mode != BranchScaleMode::Plain && info.mode != q_info.mode {
                    return None;
                }
                let diff = (info.bpw - q_info.bpw).abs();
                if diff > 0.65 + 1e-6 {
                    return None;
                }
                let mode_mismatch = info.mode != q_info.mode;
                Some((b.name.as_str(), mode_mismatch, diff, b.name.len()))
            })
            .collect();
        if !tier3.is_empty() {
            tier3.sort_by(|a, b| {
                a.1.cmp(&b.1)
                    .then_with(|| a.2.total_cmp(&b.2))
                    .then_with(|| a.3.cmp(&b.3))
                    .then_with(|| a.0.cmp(b.0))
            });
            return Some(tier3[0].0.to_string());
        }
    }

    // Tier 4: case-insensitive substring match, preferring matching scale mode and shorter names.
    let mut tier4: Vec<(&str, bool, usize)> = candidates
        .iter()
        .filter_map(|b| {
            let b_lower = b.name.to_ascii_lowercase();
            if b_lower.contains(&q_lower) {
                let b_mode = detect_branch_scale_mode(&b_lower);
                Some((b.name.as_str(), b_mode != q_mode, b.name.len()))
            } else {
                None
            }
        })
        .collect();
    if !tier4.is_empty() {
        tier4.sort_by(|a, b| {
            a.1.cmp(&b.1)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.0.cmp(b.0))
        });
        return Some(tier4[0].0.to_string());
    }

    None
}

pub fn select_default_quant_branch(branches: &[HfBranchRef]) -> Option<String> {
    let candidates = non_main_branches(branches);
    if candidates.is_empty() {
        return None;
    }
    let mut scored: Vec<(&str, bool, f64, usize)> = candidates
        .iter()
        .filter_map(|b| {
            let info = parse_branch_bpw_info(&b.name)?;
            let is_prefixed = info.mode != BranchScaleMode::Plain;
            let dist = (info.bpw - 4.0).abs();
            Some((b.name.as_str(), is_prefixed, dist, b.name.len()))
        })
        .collect();
    if !scored.is_empty() {
        scored.sort_by(|a, b| {
            a.1.cmp(&b.1)
                .then_with(|| a.2.total_cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
                .then_with(|| a.0.cmp(b.0))
        });
        return Some(scored[0].0.to_string());
    }
    Some(candidates[0].name.clone())
}

fn hf_repo_cache_dir(cache_dir: &Path, repo_id: &str) -> Result<PathBuf, PullError> {
    validate_rel_path(repo_id).map_err(|_| PullError::InvalidRepoId(repo_id.to_string()))?;
    let segs: Vec<&str> = repo_id.split('/').filter(|s| !s.is_empty()).collect();
    if segs.len() != 2 {
        return Err(PullError::InvalidRepoId(repo_id.to_string()));
    }
    Ok(cache_dir.join(format!("models--{}--{}", segs[0], segs[1])))
}

fn find_cached_snapshot(repo_cache: &Path, revision: &str) -> Option<PathBuf> {
    let ref_path = safe_join_rel(&repo_cache.join("refs"), revision).ok()?;
    if ref_path.is_file()
        && let Ok(raw) = fs::read_to_string(&ref_path)
    {
        let snap_id = raw.trim();
        if !snap_id.is_empty()
            && validate_rel_path(snap_id).is_ok()
            && let Ok(snap_dir) = safe_join_rel(&repo_cache.join("snapshots"), snap_id)
            && snap_dir.is_dir()
        {
            return Some(snap_dir);
        }
    }
    if validate_rel_path(revision).is_ok()
        && let Ok(direct) = safe_join_rel(&repo_cache.join("snapshots"), revision)
        && direct.is_dir()
    {
        return Some(direct);
    }
    None
}

fn collect_snapshot_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.is_file()
                && !p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.ends_with(".sha256.meta"))
            {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

fn gguf_split_complete(first_gguf: &Path) -> bool {
    let Some(name) = first_gguf.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let Some((prefix, _, total)) = split_gguf_parts(name) else {
        return true;
    };
    let Some(parent) = first_gguf.parent() else {
        return false;
    };
    (1..=total).all(|idx| {
        let shard = parent.join(format!("{prefix}-{idx:05}-of-{total:05}.gguf"));
        shard.is_file()
            && !part_path_for(&shard).exists()
            && !bitmap_path_for(&shard).exists()
    })
}

fn safetensors_index_complete(index_path: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(index_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    let Some(wm) = val.get("weight_map").and_then(|v| v.as_object()) else {
        return false;
    };
    let Some(base_dir) = index_path.parent() else {
        return false;
    };
    let mut seen = BTreeSet::new();
    for shard_val in wm.values() {
        let Some(rel) = shard_val.as_str() else {
            return false;
        };
        if !seen.insert(rel) {
            continue;
        }
        let Ok(p) = safe_join_rel(base_dir, rel) else {
            return false;
        };
        if !p.is_file() || part_path_for(&p).exists() || bitmap_path_for(&p).exists() {
            return false;
        }
    }
    !seen.is_empty()
}

fn snapshot_satisfies_spec(snapshot_dir: &Path, spec: &HfModelSpec) -> bool {
    let files = collect_snapshot_files(snapshot_dir);
    if files.is_empty() {
        return false;
    }
    let no_part = |p: &Path| !part_path_for(p).exists() && !bitmap_path_for(p).exists();

    if let Some(fname) = &spec.filename {
        if let Ok(exact) = safe_join_rel(snapshot_dir, fname)
            && exact.is_file()
            && no_part(&exact)
        {
            return gguf_split_complete(&exact);
        }
        return false;
    }

    if let Some(qtag) = &spec.quant_tag {
        let q_lower = qtag.to_ascii_lowercase();
        let want_aux = want_auxiliary_gguf(&q_lower);
        let mut matched: Vec<&Path> = files
            .iter()
            .filter_map(|p| {
                let rel = p.strip_prefix(snapshot_dir).ok()?.to_string_lossy();
                let lower = rel.to_ascii_lowercase();
                if lower.ends_with(".gguf")
                    && (want_aux || !is_auxiliary_gguf_path(&lower))
                    && (matches_quant_boundary(&lower, &q_lower) || lower.contains(&q_lower))
                    && no_part(p)
                {
                    Some(p.as_path())
                } else {
                    None
                }
            })
            .collect();
        matched.sort();
        return matched.first().is_some_and(|p| gguf_split_complete(p));
    }

    if let Some(idx_path) = files.iter().find(|p| {
        p.file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.to_ascii_lowercase().ends_with(".safetensors.index.json"))
    }) {
        return safetensors_index_complete(idx_path);
    }

    let has_safetensors = files.iter().any(|p| {
        p.extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
            && no_part(p)
    });
    if has_safetensors {
        return true;
    }

    let mut ggufs: Vec<&Path> = files
        .iter()
        .filter_map(|p| {
            let ext = p.extension().and_then(|s| s.to_str())?;
            (ext.eq_ignore_ascii_case("gguf") && no_part(p)).then_some(p.as_path())
        })
        .collect();
    ggufs.sort();
    ggufs.first().is_some_and(|p| gguf_split_complete(p))
}

fn snapshot_has_mtp_gguf(snapshot_dir: &Path) -> bool {
    let files = collect_snapshot_files(snapshot_dir);
    let no_part = |p: &Path| !part_path_for(p).exists() && !bitmap_path_for(p).exists();
    files.iter().any(|p| {
        p.strip_prefix(snapshot_dir)
            .ok()
            .and_then(|rel| rel.to_str())
            .is_some_and(|rel_s| is_mtp_gguf_path(rel_s) && no_part(p) && gguf_split_complete(p))
    })
}

fn snapshot_has_metadata(snapshot_dir: &Path, spec: &HfModelSpec) -> bool {
    let files = collect_snapshot_files(snapshot_dir);
    if files.is_empty() {
        return false;
    }
    if snapshot_dir.join("config.json").is_file() {
        return true;
    }
    files.iter().any(|p| {
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if let Some(qtag) = &spec.quant_tag {
            let q = qtag.to_ascii_lowercase();
            (name.ends_with(".gguf") || name.ends_with(".gguf.header")) && name.contains(&q)
        } else {
            name.ends_with(".gguf") || name.ends_with(".gguf.header")
        }
    })
}

fn write_ref_file(repo_cache: &Path, revision: &str, snapshot_id: &str) -> Result<(), PullError> {
    let ref_path = safe_join_rel(&repo_cache.join("refs"), revision)?;
    if let Some(parent) = ref_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&ref_path, format!("{snapshot_id}\n"))?;
    Ok(())
}

fn quant_alias_ref(qtag: &str) -> String {
    let sanitized: String = qtag
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let sanitized = if sanitized.is_empty() || sanitized == "." || sanitized == ".." {
        "_default".to_string()
    } else {
        sanitized
    };
    format!("_quant/{sanitized}")
}

pub struct ResolvedRemoteTree {
    pub effective_revision: String,
    pub commit: Option<String>,
    pub entries: Vec<HfTreeEntry>,
    pub selected: Vec<HfTreeEntry>,
}

pub async fn resolve_hf_tree_and_files(
    hub_client: &reqwest::Client,
    pull_opts: &PullOptions,
    spec: &HfModelSpec,
) -> Result<ResolvedRemoteTree, PullError> {
    resolve_hf_tree_and_files_with_opts(hub_client, pull_opts, spec, false).await
}

pub async fn resolve_hf_tree_and_files_with_opts(
    hub_client: &reqwest::Client,
    pull_opts: &PullOptions,
    spec: &HfModelSpec,
    with_mtp: bool,
) -> Result<ResolvedRemoteTree, PullError> {
    let (hub_base, hub_token) = resolve_effective_hub_base_and_token(spec, pull_opts);
    let bearer = hub_token.as_deref();
    let (mut entries, mut commit) = match spec.hub {
        HubKind::HuggingFace => {
            list_hf_repo_tree(hub_client, &hub_base, &spec.repo_id, &spec.revision, bearer).await?
        }
        HubKind::ModelScope => {
            list_ms_repo_tree(hub_client, &hub_base, &spec.repo_id, &spec.revision, bearer).await?
        }
    };

    let mut effective_rev = spec.revision.clone();
    let mut selection_spec = spec.clone();
    let can_switch_branch =
        spec.hub == HubKind::HuggingFace && spec.revision == "main" && spec.filename.is_none();

    if let Some(qtag) = &spec.quant_tag {
        match select_repo_files_with_mtp(&entries, &selection_spec, with_mtp) {
            Ok(selected) => {
                return Ok(ResolvedRemoteTree {
                    effective_revision: effective_rev,
                    commit,
                    entries,
                    selected,
                });
            }
            Err(PullError::NoMatchingFiles(orig_msg)) if can_switch_branch => {
                let branches =
                    list_hf_repo_refs(hub_client, &pull_opts.base_url, &spec.repo_id, bearer)
                        .await?;
                if let Some(branch) = select_matching_branch(&branches, qtag) {
                    eprintln!("[pull] resolved {}:{qtag} -> branch '{branch}'", spec.repo_id);
                    let (b_entries, b_commit) = list_hf_repo_tree(
                        hub_client,
                        &pull_opts.base_url,
                        &spec.repo_id,
                        &branch,
                        bearer,
                    )
                    .await?;
                    entries = b_entries;
                    commit = b_commit;
                    effective_rev = branch.clone();
                    selection_spec.revision = branch;
                    selection_spec.quant_tag = None;
                } else {
                    let avail_branches: Vec<&str> = non_main_branches(&branches)
                        .into_iter()
                        .map(|b| b.name.as_str())
                        .collect();
                    let msg = if avail_branches.is_empty() {
                        orig_msg
                    } else {
                        format!(
                            "{orig_msg}; available branches: [{}]",
                            avail_branches.join(", ")
                        )
                    };
                    return Err(PullError::NoMatchingFiles(msg));
                }
            }
            Err(e) => return Err(e),
        }
    } else if can_switch_branch && !tree_has_model_weights(&entries) {
        let branches =
            list_hf_repo_refs(hub_client, &pull_opts.base_url, &spec.repo_id, bearer).await?;
        if let Some(branch) = select_default_quant_branch(&branches) {
            let avail_branches: Vec<&str> = non_main_branches(&branches)
                .into_iter()
                .map(|b| b.name.as_str())
                .collect();
            eprintln!(
                "[pull] main branch of {} has no model weights; auto-selected branch '{branch}' (available: {}). Override with repo:QUANT or repo@BRANCH.",
                spec.repo_id,
                avail_branches.join(", ")
            );
            let (b_entries, b_commit) = list_hf_repo_tree(
                hub_client,
                &pull_opts.base_url,
                &spec.repo_id,
                &branch,
                bearer,
            )
            .await?;
            entries = b_entries;
            commit = b_commit;
            effective_rev = branch.clone();
            selection_spec.revision = branch;
        }
    }

    let selected = select_repo_files_with_mtp(&entries, &selection_spec, with_mtp)?;
    Ok(ResolvedRemoteTree {
        effective_revision: effective_rev,
        commit,
        entries,
        selected,
    })
}

pub async fn inspect_hf_repo_options(
    spec_raw: &str,
    revision_override: Option<&str>,
    pull_opts: &PullOptions,
) -> Result<HfRepoListing, PullError> {
    let spec = if let Some(mut s) = parse_hf_spec(spec_raw) {
        if let Some(rev) = revision_override {
            validate_rel_path(rev)?;
            s.revision = rev.to_string();
        }
        s
    } else {
        validate_rel_path(spec_raw).map_err(|_| PullError::InvalidRepoId(spec_raw.to_string()))?;
        let rev = revision_override.unwrap_or("main");
        validate_rel_path(rev)?;
        HfModelSpec {
            hub: HubKind::HuggingFace,
            repo_id: spec_raw.to_string(),
            quant_tag: None,
            filename: None,
            revision: rev.to_string(),
        }
    };

    let hub_client = build_hub_http_client()?;
    let (hub_base, hub_token) = resolve_effective_hub_base_and_token(&spec, pull_opts);
    let bearer = hub_token.as_deref();
    let (entries, branch_refs) = match spec.hub {
        HubKind::HuggingFace => {
            let (tree_res, refs) = tokio::try_join!(
                list_hf_repo_tree(&hub_client, &hub_base, &spec.repo_id, &spec.revision, bearer),
                list_hf_repo_refs(&hub_client, &hub_base, &spec.repo_id, bearer)
            )?;
            (tree_res.0, refs)
        }
        HubKind::ModelScope => {
            let (entries, _) =
                list_ms_repo_tree(&hub_client, &hub_base, &spec.repo_id, &spec.revision, bearer)
                    .await?;
            (entries, Vec::new())
        }
    };

    let mut gguf_groups: std::collections::BTreeMap<String, (usize, u64)> =
        std::collections::BTreeMap::new();
    let mut mtp_groups: std::collections::BTreeMap<String, (usize, u64)> =
        std::collections::BTreeMap::new();
    let mut has_main_safetensors = false;
    let mut safetensors_bytes = 0u64;

    for e in &entries {
        if e.kind != "file" || validate_rel_path(&e.path).is_err() || is_skipped_path(&e.path) {
            continue;
        }
        let lower = e.path.to_ascii_lowercase();
        let bytes = e.lfs.as_ref().map(|l| l.size).or(e.size).unwrap_or(0);
        if lower.ends_with(".gguf") {
            let key = if let Some((prefix, _, _)) = split_gguf_parts(&e.path) {
                prefix.to_string()
            } else {
                e.path
                    .strip_suffix(".gguf")
                    .or_else(|| e.path.strip_suffix(".GGUF"))
                    .unwrap_or(&e.path)
                    .to_string()
            };
            if is_mtp_gguf_path(&e.path) {
                let entry = mtp_groups.entry(key).or_insert((0, 0));
                entry.0 += 1;
                entry.1 = entry.1.saturating_add(bytes);
                continue;
            }
            if is_auxiliary_gguf_path(&e.path) {
                continue;
            }
            let entry = gguf_groups.entry(key).or_insert((0, 0));
            entry.0 += 1;
            entry.1 = entry.1.saturating_add(bytes);
        } else if lower.ends_with(".safetensors") {
            has_main_safetensors = true;
            safetensors_bytes = safetensors_bytes.saturating_add(bytes);
        }
    }

    let gguf_quants = gguf_groups
        .into_iter()
        .map(|(name, (shards, total_bytes))| HfQuantOption {
            name,
            shards,
            total_bytes,
        })
        .collect();
    let mtp_sidecars = mtp_groups
        .into_iter()
        .map(|(name, (shards, total_bytes))| HfQuantOption {
            name,
            shards,
            total_bytes,
        })
        .collect();

    let default_branch = select_default_quant_branch(&branch_refs);
    let mut branches: Vec<HfBranchOption> = non_main_branches(&branch_refs)
        .into_iter()
        .map(|b| HfBranchOption {
            bpw: parse_branch_bpw(&b.name),
            is_default: default_branch.as_deref() == Some(b.name.as_str()),
            name: b.name.clone(),
        })
        .collect();
    branches.sort_by(|a, b| {
        a.bpw
            .unwrap_or(f64::MAX)
            .total_cmp(&b.bpw.unwrap_or(f64::MAX))
            .then_with(|| a.name.cmp(&b.name))
    });

    Ok(HfRepoListing {
        repo_id: spec.repo_id,
        revision: spec.revision,
        gguf_quants,
        branches,
        mtp_sidecars,
        has_main_safetensors,
        safetensors_bytes,
    })
}

pub fn format_hf_repo_listing(listing: &HfRepoListing) -> String {
    let gib = 1024.0 * 1024.0 * 1024.0;
    let mut out = format!("Repository: {} (tree @ {})\n", listing.repo_id, listing.revision);
    if !listing.gguf_quants.is_empty() {
        out.push_str("GGUF quants:\n");
        for q in &listing.gguf_quants {
            let sz = (q.total_bytes as f64) / gib;
            if q.shards > 1 {
                out.push_str(&format!(
                    "  {}  ({sz:.2} GiB, {} shards)\n",
                    q.name, q.shards
                ));
            } else {
                out.push_str(&format!("  {}  ({sz:.2} GiB)\n", q.name));
            }
        }
    }
    if listing.has_main_safetensors {
        let sz = (listing.safetensors_bytes as f64) / gib;
        out.push_str(&format!(
            "Weights on {}: safetensors ({sz:.2} GiB)\n",
            listing.revision
        ));
    }
    if !listing.branches.is_empty() {
        out.push_str("Quant branches:\n");
        for b in &listing.branches {
            out.push_str(&format!("  {}", b.name));
            if let Some(bpw) = b.bpw {
                out.push_str(&format!("  [{bpw:.2} bpw]"));
            }
            if b.is_default {
                out.push_str("  [default]");
            }
            out.push('\n');
        }
    }
    if !listing.mtp_sidecars.is_empty() {
        out.push_str("Companion MTP sidecars (--with-mtp):\n");
        for m in &listing.mtp_sidecars {
            let sz = (m.total_bytes as f64) / gib;
            if m.shards > 1 {
                out.push_str(&format!("  {}  ({sz:.2} GiB, {} shards)\n", m.name, m.shards));
            } else {
                out.push_str(&format!("  {}  ({sz:.2} GiB)\n", m.name));
            }
        }
    }
    if listing.gguf_quants.is_empty() && listing.branches.is_empty() && !listing.has_main_safetensors {
        out.push_str("No downloadable model weights or quant branches found.\n");
    } else {
        out.push_str(&format!("Pull with: danlu pull {}:<QUANT_OR_BRANCH>\n", listing.repo_id));
    }
    out
}

pub async fn resolve_and_pull_hf(
    spec: &HfModelSpec,
    opts: &ResolveHfOptions,
) -> Result<PathBuf, PullError> {
    resolve_and_pull_hf_with_opts(spec, opts, false).await
}

pub async fn resolve_and_pull_hf_with_opts(
    spec: &HfModelSpec,
    opts: &ResolveHfOptions,
    with_mtp: bool,
) -> Result<PathBuf, PullError> {
    if let Some(fname) = &spec.filename {
        validate_rel_path(fname)?;
    }
    validate_rel_path(&spec.revision)?;
    let repo_cache = hf_repo_cache_dir(&opts.cache_dir, &spec.repo_id)?;

    if !opts.refresh {
        if let Some(cached) = find_cached_snapshot(&repo_cache, &spec.revision)
            && snapshot_satisfies_spec(&cached, spec)
            && (!with_mtp || opts.offline || snapshot_has_mtp_gguf(&cached))
        {
            return Ok(cached);
        }
        if spec.revision == "main"
            && spec.filename.is_none()
            && let Some(qtag) = &spec.quant_tag
            && let Some(cached) = find_cached_snapshot(&repo_cache, &quant_alias_ref(qtag))
        {
            let mut branch_spec = spec.clone();
            branch_spec.quant_tag = None;
            if snapshot_satisfies_spec(&cached, &branch_spec)
                && (!with_mtp || opts.offline || snapshot_has_mtp_gguf(&cached))
            {
                return Ok(cached);
            }
        }
    }

    if opts.offline {
        return Err(PullError::Offline(format!(
            "{} (revision {}) is not in cache {}",
            spec.repo_id,
            spec.revision,
            opts.cache_dir.display()
        )));
    }

    let hub_client = build_hub_http_client()?;
    let bulk_client = build_bulk_http_client()?;
    let (hub_base, hub_token) = resolve_effective_hub_base_and_token(spec, &opts.pull);
    let mut effective_pull_opts = opts.pull.clone();
    effective_pull_opts.base_url = hub_base.clone();
    effective_pull_opts.bearer_token = hub_token;
    let resolved =
        resolve_hf_tree_and_files_with_opts(&hub_client, &effective_pull_opts, spec, with_mtp)
            .await?;

    let snapshot_id = resolved
        .commit
        .unwrap_or_else(|| resolved.effective_revision.clone());
    validate_rel_path(&snapshot_id)?;
    let snapshot_dir = safe_join_rel(&repo_cache.join("snapshots"), &snapshot_id)?;
    let existed_before = snapshot_dir.exists();
    fs::create_dir_all(&snapshot_dir)?;

    let mut tasks = Vec::new();
    for entry in &resolved.selected {
        let dest = safe_join_rel(&snapshot_dir, &entry.path)?;
        let expected_sha = entry.lfs.as_ref().map(|l| l.oid.clone());
        let known_size = entry.lfs.as_ref().map(|l| l.size).or(entry.size);
        if !opts.refresh
            && expected_sha.is_none()
            && dest.is_file()
            && known_size.is_none_or(|sz| fs::metadata(&dest).map(|m| m.len() == sz).unwrap_or(false))
        {
            continue;
        }
        let url = resolve_hub_file_url(
            spec,
            &effective_pull_opts.base_url,
            &resolved.effective_revision,
            &entry.path,
        )?;
        let is_small = is_metadata_or_template_file(&entry.path)
            || known_size.is_some_and(|s| s < LEGACY_SEGMENT);
        tasks.push(PullFileTask {
            url,
            dest,
            expected_sha256: expected_sha,
            known_size,
            is_small,
            remove_gguf_header: entry.path.to_ascii_lowercase().ends_with(".gguf"),
        });
    }

    let pull_res =
        execute_pull_tasks(&bulk_client, tasks, &effective_pull_opts, !opts.refresh)
            .await
            .map(|_| ());

    if let Err(err) = pull_res {
        if !existed_before && collect_snapshot_files(&snapshot_dir).is_empty() {
            let _ = fs::remove_dir_all(&snapshot_dir); // ignore: remove empty snapshot dir after failed pull.
            if repo_cache
                .join("snapshots")
                .read_dir()
                .map(|mut rd| rd.next().is_none())
                .unwrap_or(false)
                && !repo_cache.join("refs").exists()
            {
                let _ = fs::remove_dir_all(&repo_cache); // ignore: remove empty repo cache after failed pull.
            }
        }
        return Err(err);
    }

    write_ref_file(&repo_cache, &resolved.effective_revision, &snapshot_id)?;
    if resolved.effective_revision != spec.revision {
        if let Some(qtag) = &spec.quant_tag {
            write_ref_file(&repo_cache, &quant_alias_ref(qtag), &snapshot_id)?;
        } else {
            write_ref_file(&repo_cache, &spec.revision, &snapshot_id)?;
        }
    }
    Ok(snapshot_dir)
}

fn gguf_scalar_skip(cur: &[u8], pos: &mut usize, ty: u32) -> Result<Option<u32>, PullError> {
    let need = |p: usize, n: usize, buf: &[u8]| -> Result<(), PullError> {
        if p.checked_add(n).is_none_or(|e| e > buf.len()) {
            return Err(PullError::RangeMismatch {
                segment: 0,
                detail: "truncated gguf header".into(),
            });
        }
        Ok(())
    };
    match ty {
        0 | 1 | 7 => {
            need(*pos, 1, cur)?;
            *pos += 1;
            Ok(None)
        }
        2 | 3 => {
            need(*pos, 2, cur)?;
            *pos += 2;
            Ok(None)
        }
        4 => {
            need(*pos, 4, cur)?;
            let v = u32::from_le_bytes(cur[*pos..*pos + 4].try_into().unwrap());
            *pos += 4;
            Ok(Some(v))
        }
        5 | 6 => {
            need(*pos, 4, cur)?;
            *pos += 4;
            Ok(None)
        }
        8 => {
            need(*pos, 8, cur)?;
            let len = u64::from_le_bytes(cur[*pos..*pos + 8].try_into().unwrap()) as usize;
            *pos += 8;
            need(*pos, len, cur)?;
            *pos += len;
            Ok(None)
        }
        10..=12 => {
            need(*pos, 8, cur)?;
            *pos += 8;
            Ok(None)
        }
        9 => {
            need(*pos, 12, cur)?;
            let elem_ty = u32::from_le_bytes(cur[*pos..*pos + 4].try_into().unwrap());
            let count = u64::from_le_bytes(cur[*pos + 4..*pos + 12].try_into().unwrap()) as usize;
            *pos += 12;
            for _ in 0..count {
                gguf_scalar_skip(cur, pos, elem_ty)?;
            }
            Ok(None)
        }
        other => Err(PullError::InvalidSpec(format!(
            "unsupported GGUF KV type {other}"
        ))),
    }
}

fn inspect_gguf_kv_end(buf: &[u8]) -> Result<Option<(usize, usize)>, PullError> {
    if buf.len() < 24 {
        return Ok(None);
    }
    let magic = u32::from_le_bytes(buf[0..4].try_into().unwrap());
    if magic != 0x4655_4747 {
        return Err(PullError::InvalidSpec(format!(
            "bad GGUF magic 0x{magic:08x}"
        )));
    }
    let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
    if version != 2 && version != 3 {
        return Err(PullError::InvalidSpec(format!(
            "unsupported GGUF version {version}"
        )));
    }
    let kv_count = u64::from_le_bytes(buf[16..24].try_into().unwrap()) as usize;
    let mut pos = 24usize;
    let mut alignment = 32usize;

    for _ in 0..kv_count {
        if pos + 8 > buf.len() {
            return Ok(None);
        }
        let klen = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos.checked_add(klen + 4).is_none_or(|e| e > buf.len()) {
            return Ok(None);
        }
        let key = &buf[pos..pos + klen];
        pos += klen;
        let val_ty = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap());
        pos += 4;
        match gguf_scalar_skip(buf, &mut pos, val_ty) {
            Ok(maybe_u32) => {
                if key == b"general.alignment"
                    && let Some(a) = maybe_u32
                    && a.is_power_of_two()
                {
                    alignment = (a as usize).clamp(32, 1 << 20);
                }
            }
            Err(PullError::RangeMismatch { .. }) => return Ok(None),
            Err(e) => return Err(e),
        }
    }

    Ok(Some((pos, alignment)))
}

async fn fetch_gguf_header_file(
    client: &reqwest::Client,
    url: &str,
    header_dest: &Path,
    opts: &PullOptions,
) -> Result<(), PullError> {
    if let Some(parent) = header_dest.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut buf = Vec::<u8>::new();
    let mut offset = 0u64;
    let mut parsed_kv: Option<(usize, usize)> = None;

    while parsed_kv.is_none() && buf.len() < GGUF_HEADER_MAX_BYTES {
        let end = offset + GGUF_HEADER_CHUNK_BYTES - 1;
        let range_hdr = format!("bytes={offset}-{end}");
        let mut req = client.get(url).header(RANGE, &range_hdr);
        if let Some(tok) = &opts.bearer_token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        let resp = req.send().await?;
        let status = resp.status();
        if status != StatusCode::PARTIAL_CONTENT && status != StatusCode::OK {
            return Err(http_status_err(status, format!("GET header {url}")));
        }
        let total_opt = resp
            .headers()
            .get(CONTENT_RANGE)
            .and_then(|v| v.to_str().ok())
            .and_then(parse_total_from_content_range);

        let mut stream = resp.bytes_stream();
        while let Some(chunk_res) = stream.next().await {
            let chunk = chunk_res?;
            let take = chunk.len().min(GGUF_HEADER_MAX_BYTES - buf.len());
            buf.extend_from_slice(&chunk[..take]);
            if let Some(found) = inspect_gguf_kv_end(&buf)? {
                parsed_kv = Some(found);
                break;
            }
            if buf.len() >= GGUF_HEADER_MAX_BYTES {
                break;
            }
        }

        if parsed_kv.is_some() || status == StatusCode::OK {
            break;
        }
        offset = buf.len() as u64;
        if let Some(total) = total_opt
            && offset >= total
        {
            break;
        }
    }

    let Some((kv_end, alignment)) = parsed_kv else {
        return Err(PullError::RangeMismatch {
            segment: 0,
            detail: format!("could not locate complete GGUF KV header within {url}"),
        });
    };

    // Emit a zero-tensor GGUF header file so GgufArchive::open reads KV metadata cleanly without tensor blobs.
    let aligned = kv_end.div_ceil(alignment) * alignment;
    let mut out = Vec::with_capacity(aligned);
    out.extend_from_slice(&buf[..kv_end]);
    out[8..16].copy_from_slice(&0u64.to_le_bytes());
    out.resize(aligned, 0);
    fs::write(header_dest, out)?;
    Ok(())
}

pub async fn fetch_hf_metadata_only(
    spec: &HfModelSpec,
    opts: &ResolveHfOptions,
) -> Result<PathBuf, PullError> {
    if let Some(fname) = &spec.filename {
        validate_rel_path(fname)?;
    }
    validate_rel_path(&spec.revision)?;
    let repo_cache = hf_repo_cache_dir(&opts.cache_dir, &spec.repo_id)?;

    if !opts.refresh {
        if let Some(cached) = find_cached_snapshot(&repo_cache, &spec.revision)
            && snapshot_has_metadata(&cached, spec)
        {
            return Ok(cached);
        }
        if spec.revision == "main"
            && spec.filename.is_none()
            && let Some(qtag) = &spec.quant_tag
            && let Some(cached) = find_cached_snapshot(&repo_cache, &quant_alias_ref(qtag))
        {
            let mut branch_spec = spec.clone();
            branch_spec.quant_tag = None;
            if snapshot_has_metadata(&cached, &branch_spec) {
                return Ok(cached);
            }
        }
    }

    if opts.offline {
        return Err(PullError::Offline(format!(
            "{} (revision {}) metadata is not in cache {}",
            spec.repo_id,
            spec.revision,
            opts.cache_dir.display()
        )));
    }

    let client = build_hub_http_client()?;
    let (hub_base, hub_token) = resolve_effective_hub_base_and_token(spec, &opts.pull);
    let mut effective_pull_opts = opts.pull.clone();
    effective_pull_opts.base_url = hub_base;
    effective_pull_opts.bearer_token = hub_token;
    let resolved = resolve_hf_tree_and_files(&client, &effective_pull_opts, spec).await?;

    let snapshot_id = resolved
        .commit
        .unwrap_or_else(|| resolved.effective_revision.clone());
    validate_rel_path(&snapshot_id)?;
    let snapshot_dir = safe_join_rel(&repo_cache.join("snapshots"), &snapshot_id)?;
    fs::create_dir_all(&snapshot_dir)?;

    let meta_entries: Vec<&HfTreeEntry> = resolved
        .entries
        .iter()
        .filter(|e| e.kind == "file" && is_metadata_or_template_file(&e.path))
        .collect();
    for entry in &meta_entries {
        let dest = safe_join_rel(&snapshot_dir, &entry.path)?;
        if !opts.refresh && dest.is_file() {
            continue;
        }
        let url = resolve_hub_file_url(
            spec,
            &effective_pull_opts.base_url,
            &resolved.effective_revision,
            &entry.path,
        )?;
        download_file(
            &client,
            &url,
            &dest,
            entry.lfs.as_ref().map(|l| l.oid.as_str()),
            &effective_pull_opts,
        )
        .await?;
    }

    if !snapshot_dir.join("config.json").is_file()
        && let Some(gguf_entry) = resolved
            .selected
            .iter()
            .find(|e| e.path.to_ascii_lowercase().ends_with(".gguf"))
    {
        let gguf_dest = safe_join_rel(&snapshot_dir, &gguf_entry.path)?;
        let hdr_dest = PathBuf::from(format!("{}.header", gguf_dest.display()));
        if opts.refresh || (!gguf_dest.is_file() && !hdr_dest.is_file()) {
            let url = resolve_hub_file_url(
                spec,
                &effective_pull_opts.base_url,
                &resolved.effective_revision,
                &gguf_entry.path,
            )?;
            fetch_gguf_header_file(&client, &url, &hdr_dest, &effective_pull_opts).await?;
        }
    }

    write_ref_file(&repo_cache, &resolved.effective_revision, &snapshot_id)?;
    if resolved.effective_revision != spec.revision {
        if let Some(qtag) = &spec.quant_tag {
            write_ref_file(&repo_cache, &quant_alias_ref(qtag), &snapshot_id)?;
        } else {
            write_ref_file(&repo_cache, &spec.revision, &snapshot_id)?;
        }
    }
    Ok(snapshot_dir)
}

pub fn list_cached_models(cache_dir: &Path) -> Result<Vec<CachedModelEntry>, PullError> {
    if !cache_dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for entry in fs::read_dir(cache_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some(rest) = name.strip_prefix("models--") else {
            continue;
        };
        let Some((org, repo)) = rest.split_once("--") else {
            continue;
        };
        if org.is_empty() || repo.is_empty() {
            continue;
        }
        let repo_id = format!("{org}/{repo}");

        let mut snap_to_refs: HashMap<String, Vec<String>> = HashMap::new();
        let refs_dir = path.join("refs");
        if refs_dir.is_dir() {
            for rfile in collect_snapshot_files(&refs_dir) {
                if let Ok(rel) = rfile.strip_prefix(&refs_dir)
                    && let Some(rel_str) = rel.to_str()
                    && !rel_str.starts_with("_quant/")
                    && let Ok(snap) = fs::read_to_string(&rfile)
                {
                    let snap_id = snap.trim().to_string();
                    if !snap_id.is_empty() {
                        snap_to_refs
                            .entry(snap_id)
                            .or_default()
                            .push(rel_str.to_string());
                    }
                }
            }
        }

        let snaps_dir = path.join("snapshots");
        if !snaps_dir.is_dir() {
            continue;
        }
        for s_entry in fs::read_dir(&snaps_dir)? {
            let s_entry = s_entry?;
            let s_path = s_entry.path();
            if !s_path.is_dir() {
                continue;
            }
            let Some(snap_id) = s_path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let files = collect_snapshot_files(&s_path);
            let mut total_bytes = 0u64;
            for f in &files {
                if let Ok(meta) = fs::metadata(f) {
                    total_bytes = total_bytes.saturating_add(meta.len());
                }
            }
            let revision = snap_to_refs
                .get_mut(snap_id)
                .and_then(|v| {
                    v.sort();
                    if v.iter().any(|r| r == "main") {
                        Some("main".to_string())
                    } else {
                        v.first().cloned()
                    }
                })
                .unwrap_or_else(|| snap_id.to_string());

            out.push(CachedModelEntry {
                repo_id: repo_id.clone(),
                revision,
                snapshot_path: s_path,
                total_bytes,
                files: files.len(),
            });
        }
    }
    out.sort_by(|a, b| {
        a.repo_id
            .cmp(&b.repo_id)
            .then_with(|| a.revision.cmp(&b.revision))
            .then_with(|| a.snapshot_path.cmp(&b.snapshot_path))
    });
    Ok(out)
}

pub fn remove_cached_model(cache_dir: &Path, repo_or_all: &str) -> Result<usize, PullError> {
    if !cache_dir.is_dir() {
        return Ok(0);
    }
    let key = repo_or_all.trim();
    if key.is_empty() {
        return Err(PullError::InvalidSpec(repo_or_all.to_string()));
    }

    let count_snapshots = |repo_dir: &Path| -> usize {
        let snaps = repo_dir.join("snapshots");
        if !snaps.is_dir() {
            return 1;
        }
        let n = fs::read_dir(&snaps)
            .map(|rd| rd.flatten().filter(|e| e.path().is_dir()).count())
            .unwrap_or(0);
        n.max(1)
    };

    if key.eq_ignore_ascii_case("all") || key == "--all" || key == "*" {
        let mut removed = 0usize;
        for entry in fs::read_dir(cache_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir()
                && path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with("models--"))
            {
                removed += count_snapshots(&path);
                fs::remove_dir_all(&path)?;
            }
        }
        return Ok(removed);
    }

    let target_dir = if key.starts_with("models--") {
        safe_join_rel(cache_dir, key)?
    } else if let Some(spec) = parse_hf_spec(key) {
        hf_repo_cache_dir(cache_dir, &spec.repo_id)?
    } else {
        hf_repo_cache_dir(cache_dir, key)?
    };
    if !target_dir.exists() {
        return Ok(0);
    }
    let removed = count_snapshots(&target_dir);
    fs::remove_dir_all(&target_dir)?;
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let d = std::env::temp_dir().join(format!(
            "danlu_pull_unit_{tag}_{}_{}",
            std::process::id(),
            nanos ^ (id as u128)
        ));
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn sha256_hex_bytes(data: &[u8]) -> String {
        let digest = Sha256::digest(data);
        let mut out = String::with_capacity(64);
        for b in digest {
            // ignore: fmt::Write for String is infallible.
            let _ = write!(out, "{b:02x}");
        }
        out
    }

    fn file_entry(path: &str, size: u64, oid: Option<&str>) -> HfTreeEntry {
        HfTreeEntry {
            kind: "file".to_string(),
            path: path.to_string(),
            size: Some(size),
            lfs: oid.map(|o| HfLfsInfo {
                oid: o.to_string(),
                size,
            }),
        }
    }

    fn minimal_gguf_bytes() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // GGUF
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count = 1
        buf.extend_from_slice(&2u64.to_le_bytes()); // kv_count = 2
        // KV 1: general.architecture = "llama"
        let k1 = b"general.architecture";
        buf.extend_from_slice(&(k1.len() as u64).to_le_bytes());
        buf.extend_from_slice(k1);
        buf.extend_from_slice(&8u32.to_le_bytes());
        let v1 = b"llama";
        buf.extend_from_slice(&(v1.len() as u64).to_le_bytes());
        buf.extend_from_slice(v1);
        // KV 2: llama.vocab_size = 256
        let k2 = b"llama.vocab_size";
        buf.extend_from_slice(&(k2.len() as u64).to_le_bytes());
        buf.extend_from_slice(k2);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&256u32.to_le_bytes());
        // Trailing fake tensor table + huge payload tail to confirm header fetch stops early.
        buf.extend_from_slice(&vec![0xAAu8; 4096]);
        buf
    }

    #[test]
    fn parse_hf_spec_accepts_urls_uris_and_rejects_local_paths() {
        let s1 = parse_hf_spec("https://huggingface.co/Qwen/Qwen3-8B").unwrap();
        assert_eq!(s1.repo_id, "Qwen/Qwen3-8B");
        assert_eq!(s1.revision, "main");
        assert_eq!(s1.filename, None);
        assert_eq!(s1.quant_tag, None);

        let s2 = parse_hf_spec(
            "https://huggingface.co/bartowski/Llama-3-8B-GGUF/blob/v2/sub/model-Q4_K_M.gguf?download=true",
        )
        .unwrap();
        assert_eq!(s2.repo_id, "bartowski/Llama-3-8B-GGUF");
        assert_eq!(s2.revision, "v2");
        assert_eq!(s2.filename.as_deref(), Some("sub/model-Q4_K_M.gguf"));

        let s3 = parse_hf_spec("https://huggingface.co/Qwen/Qwen3-8B/resolve/rev1/model.safetensors")
            .unwrap();
        assert_eq!(s3.revision, "rev1");
        assert_eq!(s3.filename.as_deref(), Some("model.safetensors"));

        let s4 = parse_hf_spec("https://huggingface.co/Qwen/Qwen3-8B/tree/dev").unwrap();
        assert_eq!(s4.revision, "dev");
        assert_eq!(s4.filename, None);

        let s5 = parse_hf_spec("https://hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M").unwrap();
        assert_eq!(s5.repo_id, "Qwen/Qwen3-8B-GGUF");
        assert_eq!(s5.quant_tag.as_deref(), Some("Q4_K_M"));
        assert_eq!(s5.revision, "main");

        let s6 = parse_hf_spec("hf.co/Qwen/Qwen3-8B-GGUF:Q8_0").unwrap();
        assert_eq!(s6.repo_id, "Qwen/Qwen3-8B-GGUF");
        assert_eq!(s6.quant_tag.as_deref(), Some("Q8_0"));

        let s7 = parse_hf_spec("hf://Qwen/Qwen3-8B-GGUF:Q4_K_M@nightly").unwrap();
        assert_eq!(s7.repo_id, "Qwen/Qwen3-8B-GGUF");
        assert_eq!(s7.quant_tag.as_deref(), Some("Q4_K_M"));
        assert_eq!(s7.revision, "nightly");

        let s8 = parse_hf_spec("Qwen/Qwen3-0.6B:Q6_K@rev3").unwrap();
        assert_eq!(s8.repo_id, "Qwen/Qwen3-0.6B");
        assert_eq!(s8.quant_tag.as_deref(), Some("Q6_K"));
        assert_eq!(s8.revision, "rev3");

        assert!(parse_hf_spec("./org/repo").is_none());
        assert!(parse_hf_spec("/abs/path").is_none());
        assert!(parse_hf_spec("~/cache/model").is_none());
        assert!(parse_hf_spec("org/model.gguf").is_none());
        assert!(parse_hf_spec("org/model.safetensors").is_none());
        assert!(parse_hf_spec("synthetic").is_none());
        assert!(parse_hf_spec("synthetic:moe").is_none());
        assert!(parse_hf_spec("single_segment").is_none());

        let existing_dir = temp_dir("existing_local");
        let existing_sub = existing_dir.join("org").join("repo");
        fs::create_dir_all(&existing_sub).unwrap();
        assert!(parse_hf_spec(existing_sub.to_str().unwrap()).is_none());
        let _ = fs::remove_dir_all(&existing_dir); // ignore: cleanup temp directory.
    }

    #[test]
    fn resolve_hf_cache_dir_precedence() {
        let from_map = |pairs: &[(&str, &str)]| -> PathBuf {
            let map: HashMap<String, String> =
                pairs.iter().map(|(k, v)| ((*k).into(), (*v).into())).collect();
            resolve_hf_cache_dir_with(|k| map.get(k).cloned())
        };
        assert_eq!(
            from_map(&[
                ("DANLU_CACHE", "/z"),
                ("HF_HUB_CACHE", "/b"),
                ("HF_HOME", "/c"),
                ("XDG_CACHE_HOME", "/d"),
                ("HOME", "/e"),
            ]),
            PathBuf::from("/z")
        );
        assert_eq!(
            from_map(&[("HF_HUB_CACHE", "/b"), ("HF_HOME", "/c")]),
            PathBuf::from("/b")
        );
        assert_eq!(
            from_map(&[("HF_HOME", "/c"), ("XDG_CACHE_HOME", "/d")]),
            PathBuf::from("/c/hub")
        );
        assert_eq!(
            from_map(&[("XDG_CACHE_HOME", "/d"), ("HOME", "/e")]),
            PathBuf::from("/d/huggingface/hub")
        );
        assert_eq!(
            from_map(&[("HOME", "/e")]),
            PathBuf::from("/e/.cache/huggingface/hub")
        );
    }

    #[test]
    fn select_repo_files_handles_quants_shards_safetensors_and_fallbacks() {
        let gguf_entries = vec![
            file_entry("README.md", 100, None),
            file_entry("mmproj-f16.gguf", 500, Some("11")),
            file_entry("model-Q8_0-00001-of-00002.gguf", 1000, Some("aa")),
            file_entry("model-Q8_0-00002-of-00002.gguf", 1000, Some("bb")),
            file_entry("model-Q4_K_M-00001-of-00002.gguf", 600, Some("cc")),
            file_entry("model-Q4_K_M-00002-of-00002.gguf", 600, Some("dd")),
        ];

        // Explicit filename expands split shards.
        let spec_fn = HfModelSpec {
            hub: HubKind::HuggingFace,
            repo_id: "org/repo".into(),
            quant_tag: None,
            filename: Some("model-Q8_0-00001-of-00002.gguf".into()),
            revision: "main".into(),
        };
        let sel_fn = select_repo_files(&gguf_entries, &spec_fn).unwrap();
        assert_eq!(
            sel_fn.iter().map(|e| e.path.as_str()).collect::<Vec<_>>(),
            vec![
                "model-Q8_0-00001-of-00002.gguf",
                "model-Q8_0-00002-of-00002.gguf"
            ]
        );

        // Explicit quant tag case-insensitive + shards.
        let spec_q = HfModelSpec {
            hub: HubKind::HuggingFace,
            repo_id: "org/repo".into(),
            quant_tag: Some("q8_0".into()),
            filename: None,
            revision: "main".into(),
        };
        let sel_q = select_repo_files(&gguf_entries, &spec_q).unwrap();
        assert_eq!(sel_q.len(), 2);
        assert!(sel_q[0].path.contains("Q8_0"));

        // Missing quant lists available quants.
        let spec_missing = HfModelSpec {
            hub: HubKind::HuggingFace,
            repo_id: "org/repo".into(),
            quant_tag: Some("IQ4_XS".into()),
            filename: None,
            revision: "main".into(),
        };
        let err = select_repo_files(&gguf_entries, &spec_missing).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("Q4_K_M") && msg.contains("Q8_0"));

        // Multi-GGUF fallback prefers Q4_K_M -> Q8_0 -> first.
        let spec_default = parse_hf_spec("org/repo").unwrap();
        let sel_def = select_repo_files(&gguf_entries, &spec_default).unwrap();
        assert_eq!(sel_def.len(), 2);
        assert!(sel_def[0].path.contains("Q4_K_M"));

        let q8_only = vec![
            file_entry("model-IQ2_XXS.gguf", 200, None),
            file_entry("model-Q8_0.gguf", 900, None),
        ];
        assert_eq!(
            select_repo_files(&q8_only, &spec_default).unwrap()[0].path,
            "model-Q8_0.gguf"
        );

        // Safetensors skips .bin / .pt / .onnx / .h5 / original/.
        let st_entries = vec![
            file_entry("config.json", 50, None),
            file_entry("tokenizer.json", 120, None),
            file_entry("chat_template.jinja", 80, None),
            file_entry("model.safetensors.index.json", 90, None),
            file_entry("model-00001-of-00002.safetensors", 1000, Some("11")),
            file_entry("model-00002-of-00002.safetensors", 1000, Some("22")),
            file_entry("pytorch_model.bin", 1000, None),
            file_entry("weights.pt", 1000, None),
            file_entry("model.onnx", 1000, None),
            file_entry("tf_model.h5", 1000, None),
            file_entry("original/consolidated.00.pth", 1000, None),
            file_entry("original/model.safetensors", 1000, None),
        ];
        let st_sel = select_repo_files(&st_entries, &spec_default).unwrap();
        let st_paths: Vec<&str> = st_sel.iter().map(|e| e.path.as_str()).collect();
        assert_eq!(
            st_paths,
            vec![
                "chat_template.jinja",
                "config.json",
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
                "model.safetensors.index.json",
                "tokenizer.json",
            ]
        );
    }

    async fn spawn_mock_hf(
        tree_json: String,
        files: HashMap<String, Vec<u8>>,
        require_auth: Option<String>,
        commit_sha: Option<String>,
    ) -> (std::net::SocketAddr, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let tree_arc = Arc::new(tree_json);
        let files_arc = Arc::new(files);
        let auth_arc = Arc::new(require_auth);
        let commit_arc = Arc::new(commit_sha);

        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let hits_c = Arc::clone(&hits_srv);
                let tree_c = Arc::clone(&tree_arc);
                let files_c = Arc::clone(&files_arc);
                let auth_c = Arc::clone(&auth_arc);
                let commit_c = Arc::clone(&commit_arc);

                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 2048];
                    loop {
                        let Ok(n) = sock.read(&mut chunk).await else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                            break;
                        }
                    }
                    hits_c.fetch_add(1, Ordering::SeqCst);
                    let req_str = String::from_utf8_lossy(&buf);
                    let first_line = req_str.lines().next().unwrap_or("");
                    let mut parts = first_line.split_whitespace();
                    let method = parts.next().unwrap_or("GET");
                    let target = parts.next().unwrap_or("/");

                    if let Some(expected_tok) = auth_c.as_deref() {
                        let auth_ok = req_str.lines().any(|l| {
                            l.split_once(':').is_some_and(|(k, v)| {
                                k.eq_ignore_ascii_case("authorization")
                                    && v.trim() == format!("Bearer {expected_tok}")
                            })
                        });
                        if !auth_ok {
                            let resp = "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                            let _ = sock.write_all(resp.as_bytes()).await; // ignore: mock response write.
                            return;
                        }
                    }

                    let commit_hdr = commit_c
                        .as_deref()
                        .map(|c| format!("X-Repo-Commit: {c}\r\n"))
                        .unwrap_or_default();

                    if target.starts_with("/api/models/") {
                        if target.contains("?recursive=true") {
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{commit_hdr}Connection: close\r\n\r\n",
                                tree_c.len()
                            );
                            let _ = sock.write_all(hdr.as_bytes()).await; // ignore: mock response write.
                            let _ = sock.write_all(tree_c.as_bytes()).await; // ignore: mock response write.
                            return;
                        }
                        let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        let _ = sock.write_all(resp.as_bytes()).await; // ignore: mock response write.
                        return;
                    }

                    if let Some((_, file_rel)) = target.split_once("/resolve/")
                        && let Some((_, rel_path)) = file_rel.split_once('/')
                        && let Some(payload) = files_c.get(rel_path)
                    {
                        if method == "HEAD" {
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\n{commit_hdr}Connection: close\r\n\r\n",
                                payload.len()
                            );
                            let _ = sock.write_all(hdr.as_bytes()).await; // ignore: mock response write.
                            return;
                        }
                        let range_hdr = req_str.lines().find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.eq_ignore_ascii_case("range")
                                .then(|| v.trim().to_string())
                        });
                        if let Some(rval) = range_hdr.and_then(|s| s.strip_prefix("bytes=").map(str::to_string))
                            && let Some((a, b)) = rval.split_once('-')
                        {
                            let start: usize = a.parse().unwrap_or(0);
                            let end: usize = b
                                .parse::<usize>()
                                .unwrap_or(payload.len().saturating_sub(1))
                                .min(payload.len().saturating_sub(1));
                            let slice = if start <= end && start < payload.len() {
                                &payload[start..=end]
                            } else {
                                &[]
                            };
                            let hdr = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                                slice.len(),
                                start,
                                end,
                                payload.len()
                            );
                            if sock.write_all(hdr.as_bytes()).await.is_ok() {
                                let _ = sock.write_all(slice).await; // ignore: mock body write.
                            }
                            return;
                        }
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                            payload.len()
                        );
                        if sock.write_all(hdr.as_bytes()).await.is_ok() {
                            let _ = sock.write_all(payload).await; // ignore: mock body write.
                        }
                        return;
                    }

                    let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = sock.write_all(resp.as_bytes()).await; // ignore: mock response write.
                });
            }
        });
        (addr, hits, handle)
    }

    #[tokio::test]
    async fn resolve_pull_cache_offline_auth_sha256_metadata_and_list_rm() {
        let cache_dir = temp_dir("hf_cache");
        let cfg_bytes = br#"{"model_type":"llama","vocab_size":256,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4}"#.to_vec();
        let st_bytes = b"STUB_SAFETENSORS_WEIGHTS_BYTES".to_vec();
        let bad_sha = "0".repeat(64);
        let good_sha = sha256_hex_bytes(&st_bytes);

        let tree_ok = serde_json::json!([
            {"type": "file", "path": "config.json", "size": cfg_bytes.len()},
            {"type": "file", "path": "model.safetensors", "size": st_bytes.len(), "lfs": {"oid": good_sha, "size": st_bytes.len()}}
        ])
        .to_string();
        let mut files = HashMap::new();
        files.insert("config.json".into(), cfg_bytes.clone());
        files.insert("model.safetensors".into(), st_bytes.clone());

        let (addr, hits, srv) = spawn_mock_hf(
            tree_ok,
            files.clone(),
            Some("secret-tok".into()),
            Some("deadbeef1234".into()),
        )
        .await;

        let spec = parse_hf_spec("org/test-model").unwrap();

        // 1. Offline mode errors clearly when uncached.
        let offline_opts = ResolveHfOptions {
            pull: PullOptions {
                base_url: format!("http://{addr}"),
                bearer_token: Some("secret-tok".into()),
                ..PullOptions::default()
            },
            cache_dir: cache_dir.clone(),
            offline: true,
            refresh: false,
        };
        let off_err = resolve_and_pull_hf(&spec, &offline_opts).await.unwrap_err();
        assert!(matches!(off_err, PullError::Offline(_)));
        assert_eq!(hits.load(Ordering::SeqCst), 0);

        // 2. Missing token returns 401 with HF_TOKEN guidance.
        let unauth_opts = ResolveHfOptions {
            pull: PullOptions {
                base_url: format!("http://{addr}"),
                bearer_token: None,
                max_retries: 0,
                ..PullOptions::default()
            },
            cache_dir: cache_dir.clone(),
            offline: false,
            refresh: false,
        };
        let auth_err = resolve_and_pull_hf(&spec, &unauth_opts).await.unwrap_err();
        assert!(auth_err.to_string().contains("HF_TOKEN"));

        // 3. Metadata-only pull fetches config.json without model.safetensors.
        let auth_opts = ResolveHfOptions {
            pull: PullOptions {
                base_url: format!("http://{addr}"),
                bearer_token: Some("secret-tok".into()),
                max_retries: 1,
                base_backoff_ms: 5,
                ..PullOptions::default()
            },
            cache_dir: cache_dir.clone(),
            offline: false,
            refresh: false,
        };
        let meta_snap = fetch_hf_metadata_only(&spec, &auth_opts).await.unwrap();
        assert!(meta_snap.ends_with("models--org--test-model/snapshots/deadbeef1234"));
        assert!(meta_snap.join("config.json").is_file());
        assert!(!meta_snap.join("model.safetensors").exists());

        // 4. Full pull recognizes metadata-only is incomplete, downloads weights, and populates cache.
        let full_snap = resolve_and_pull_hf(&spec, &auth_opts).await.unwrap();
        assert_eq!(full_snap, meta_snap);
        assert!(full_snap.join("model.safetensors").is_file());

        // 5. Cache-first hit returns immediately with zero network requests (even offline).
        let hits_before = hits.load(Ordering::SeqCst);
        let cached_snap = resolve_and_pull_hf(&spec, &offline_opts).await.unwrap();
        assert_eq!(cached_snap, full_snap);
        assert_eq!(hits.load(Ordering::SeqCst), hits_before);

        // 6. List and remove cached models.
        let listed = list_cached_models(&cache_dir).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].repo_id, "org/test-model");
        assert_eq!(listed[0].revision, "main");
        assert_eq!(listed[0].files, 2);
        assert_eq!(
            listed[0].total_bytes,
            (cfg_bytes.len() + st_bytes.len()) as u64
        );

        // 7. GGUF metadata-only pull fetches header without full tensor tail.
        let gguf_bytes = minimal_gguf_bytes();
        let tree_gguf = serde_json::json!([
            {"type": "file", "path": "tiny-Q4_K_M.gguf", "size": gguf_bytes.len()}
        ])
        .to_string();
        let mut g_files = HashMap::new();
        g_files.insert("tiny-Q4_K_M.gguf".into(), gguf_bytes.clone());
        let (g_addr, _, g_srv) = spawn_mock_hf(tree_gguf, g_files, None, None).await;
        let g_spec = parse_hf_spec("org/tiny-gguf:Q4_K_M").unwrap();
        let g_opts = ResolveHfOptions {
            pull: PullOptions {
                base_url: format!("http://{g_addr}"),
                bearer_token: None,
                ..PullOptions::default()
            },
            cache_dir: cache_dir.clone(),
            offline: false,
            refresh: false,
        };
        let g_snap = fetch_hf_metadata_only(&g_spec, &g_opts).await.unwrap();
        assert!(!g_snap.join("tiny-Q4_K_M.gguf").exists());
        let hdr_path = g_snap.join("tiny-Q4_K_M.gguf.header");
        assert!(hdr_path.is_file());
        assert!(fs::metadata(&hdr_path).unwrap().len() < gguf_bytes.len() as u64);

        // 8. LFS SHA256 mismatch rejects bad payload and deletes .part files.
        let tree_bad_sha = serde_json::json!([
            {"type": "file", "path": "model.safetensors", "size": st_bytes.len(), "lfs": {"oid": bad_sha, "size": st_bytes.len()}}
        ])
        .to_string();
        let (b_addr, _, b_srv) = spawn_mock_hf(tree_bad_sha, files, None, None).await;
        let b_spec = parse_hf_spec("org/bad-sha").unwrap();
        let b_opts = ResolveHfOptions {
            pull: PullOptions {
                base_url: format!("http://{b_addr}"),
                bearer_token: None,
                ..PullOptions::default()
            },
            cache_dir: cache_dir.clone(),
            offline: false,
            refresh: false,
        };
        let sha_err = resolve_and_pull_hf(&b_spec, &b_opts).await.unwrap_err();
        assert!(matches!(sha_err, PullError::Sha256Mismatch { .. }));

        // Clean up by repo then all.
        assert_eq!(remove_cached_model(&cache_dir, "org/test-model").unwrap(), 1);
        assert_eq!(remove_cached_model(&cache_dir, "all").unwrap(), 1);
        assert!(list_cached_models(&cache_dir).unwrap().is_empty());

        srv.abort();
        g_srv.abort();
        b_srv.abort();
        let _ = fs::remove_dir_all(&cache_dir); // ignore: cleanup temp cache directory.
    }

    #[tokio::test]
    async fn list_hf_repo_tree_falls_back_when_recursive_unsupported() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 1024];
                    loop {
                        let Ok(n) = sock.read(&mut chunk).await else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                            break;
                        }
                    }
                    let req = String::from_utf8_lossy(&buf);
                    let target = req.lines().next().unwrap_or("").split_whitespace().nth(1).unwrap_or("");
                    let (status, body) = if target.contains("?recursive=true") {
                        ("400 Bad Request", String::new())
                    } else if target.ends_with("/tree/main/Q4_K_M") {
                        (
                            "200 OK",
                            serde_json::json!([
                                {"type": "file", "path": "Q4_K_M/model-00001-of-00002.gguf", "size": 100},
                                {"type": "file", "path": "Q4_K_M/model-00002-of-00002.gguf", "size": 100}
                            ])
                            .to_string(),
                        )
                    } else if target.ends_with("/tree/main") {
                        (
                            "200 OK",
                            serde_json::json!([
                                {"type": "file", "path": "config.json", "size": 10},
                                {"type": "directory", "path": "Q4_K_M"}
                            ])
                            .to_string(),
                        )
                    } else {
                        ("404 Not Found", String::new())
                    };
                    let hdr = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = sock.write_all(hdr.as_bytes()).await; // ignore: mock response write.
                    let _ = sock.write_all(body.as_bytes()).await; // ignore: mock response write.
                });
            }
        });

        let client = reqwest::Client::new();
        let (entries, _) = list_hf_repo_tree(
            &client,
            &format!("http://{addr}"),
            "org/repo",
            "main",
            None,
        )
        .await
        .unwrap();
        let paths: Vec<&str> = entries.iter().map(|e| e.path.as_str()).collect();
        assert_eq!(
            paths,
            vec![
                "config.json",
                "Q4_K_M/model-00001-of-00002.gguf",
                "Q4_K_M/model-00002-of-00002.gguf"
            ]
        );
        let spec = parse_hf_spec("org/repo:Q4_K_M").unwrap();
        let sel = select_repo_files(&entries, &spec).unwrap();
        assert_eq!(sel.len(), 2);

        srv.abort();
    }

    async fn read_http_req_headers(sock: &mut tokio::net::TcpStream) -> Option<String> {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 2048];
        loop {
            let n = sock.read(&mut chunk).await.ok()?;
            if n == 0 {
                return None;
            }
            buf.extend_from_slice(&chunk[..n]);
            if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                return Some(String::from_utf8_lossy(&buf).into_owned());
            }
        }
    }

    #[tokio::test]
    async fn redirect_resolution_strips_cross_host_auth_and_reprobes_on_expired_cdn() {
        let payload = Arc::new(vec![0x5Au8; 128 * 1024]);
        let expected_sha = sha256_hex_bytes(&payload);

        let cdn_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let cdn_addr = cdn_listener.local_addr().unwrap();
        let hub_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hub_addr = hub_listener.local_addr().unwrap();

        let hub_hits = Arc::new(AtomicUsize::new(0));
        let cdn_hits = Arc::new(AtomicUsize::new(0));
        let auth_leak_detected = Arc::new(AtomicUsize::new(0));
        let expired_once = Arc::new(AtomicUsize::new(0));

        let hub_hits_s = Arc::clone(&hub_hits);
        let hub_srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = hub_listener.accept().await else {
                    break;
                };
                let hh = Arc::clone(&hub_hits_s);
                tokio::spawn(async move {
                    let Some(req) = read_http_req_headers(&mut sock).await else {
                        return;
                    };
                    let n = hh.fetch_add(1, Ordering::SeqCst);
                    let auth_ok = req.lines().any(|l| {
                        l.split_once(':').is_some_and(|(k, v)| {
                            k.eq_ignore_ascii_case("authorization") && v.trim() == "Bearer hf-secret"
                        })
                    });
                    if !auth_ok {
                        let _ = sock.write_all(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await; // ignore: mock response write.
                        return;
                    }
                    let ver = if n == 0 { "v1" } else { "v2" };
                    let loc = format!("http://{cdn_addr}/{ver}/blob.bin");
                    let resp = format!(
                        "HTTP/1.1 302 Found\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    let _ = sock.write_all(resp.as_bytes()).await; // ignore: mock redirect write.
                });
            }
        });

        let payload_c = Arc::clone(&payload);
        let cdn_hits_s = Arc::clone(&cdn_hits);
        let leak_s = Arc::clone(&auth_leak_detected);
        let exp_s = Arc::clone(&expired_once);
        let cdn_srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = cdn_listener.accept().await else {
                    break;
                };
                let p = Arc::clone(&payload_c);
                let ch = Arc::clone(&cdn_hits_s);
                let lk = Arc::clone(&leak_s);
                let ex = Arc::clone(&exp_s);
                tokio::spawn(async move {
                    let Some(req) = read_http_req_headers(&mut sock).await else {
                        return;
                    };
                    ch.fetch_add(1, Ordering::SeqCst);
                    let has_auth = req.lines().any(|l| {
                        l.split_once(':')
                            .is_some_and(|(k, _)| k.eq_ignore_ascii_case("authorization"))
                    });
                    if has_auth {
                        lk.fetch_add(1, Ordering::SeqCst);
                        let _ = sock.write_all(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await; // ignore: mock reject auth.
                        return;
                    }
                    let first = req.lines().next().unwrap_or("");
                    let mut parts = first.split_whitespace();
                    let method = parts.next().unwrap_or("GET");
                    let path = parts.next().unwrap_or("/");
                    if method == "HEAD" {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                            p.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await; // ignore: mock HEAD write.
                        return;
                    }
                    if path.starts_with("/v1/") && ex.fetch_add(1, Ordering::SeqCst) == 0 {
                        let _ = sock.write_all(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await; // ignore: mock expired signed url.
                        return;
                    }
                    let range_hdr = req.lines().find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("range").then(|| v.trim().to_string())
                    });
                    if let Some(rv) = range_hdr.and_then(|s| s.strip_prefix("bytes=").map(str::to_string))
                        && let Some((a, b)) = rv.split_once('-')
                    {
                        let start: usize = a.parse().unwrap();
                        let end: usize = b.parse::<usize>().unwrap().min(p.len() - 1);
                        let slice = &p[start..=end];
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{end}/{}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                            slice.len(),
                            p.len()
                        );
                        if sock.write_all(hdr.as_bytes()).await.is_ok() {
                            let _ = sock.write_all(slice).await; // ignore: mock range body.
                        }
                    }
                });
            }
        });

        let dir = temp_dir("redirect_cdn");
        let dest = dir.join("blob.bin");
        let client = build_bulk_http_client().unwrap();
        let opts = PullOptions {
            base_url: format!("http://{hub_addr}"),
            concurrency: 4,
            segment_bytes: 32 * 1024,
            max_retries: 2,
            base_backoff_ms: 5,
            bearer_token: Some("hf-secret".into()),
        };
        let url = format!("http://{hub_addr}/org/repo/resolve/main/blob.bin");
        let outcome = download_file(&client, &url, &dest, Some(&expected_sha), &opts)
            .await
            .unwrap();
        assert_eq!(outcome.sha256_hex, expected_sha);
        assert_eq!(auth_leak_detected.load(Ordering::SeqCst), 0);
        // Hub is only hit for initial probe + 1 re-probe on expired /v1/, never per segment.
        assert!(hub_hits.load(Ordering::SeqCst) <= 3);
        assert!(cdn_hits.load(Ordering::SeqCst) >= 5);

        hub_srv.abort();
        cdn_srv.abort();
        let _ = fs::remove_dir_all(&dir); // ignore: cleanup temp dir.
    }

    #[tokio::test]
    async fn write_batching_4mib_flushes_large_segments_and_tail_cleanly() {
        let total_len = 9 * 1024 * 1024;
        let mut payload = vec![0u8; total_len];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i * 131 + 7) % 251) as u8;
        }
        let expected_sha = sha256_hex_bytes(&payload);
        let payload_arc = Arc::new(payload);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let p_srv = Arc::clone(&payload_arc);
        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let p = Arc::clone(&p_srv);
                tokio::spawn(async move {
                    let Some(req) = read_http_req_headers(&mut sock).await else {
                        return;
                    };
                    let method = req.lines().next().unwrap_or("").split_whitespace().next().unwrap_or("GET");
                    if method == "HEAD" {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                            p.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await; // ignore: mock HEAD write.
                        return;
                    }
                    let hdr = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes 0-{}/{}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                        p.len(),
                        p.len() - 1,
                        p.len()
                    );
                    if sock.write_all(hdr.as_bytes()).await.is_ok() {
                        for chunk in p.chunks(64 * 1024) {
                            if sock.write_all(chunk).await.is_err() {
                                break;
                            }
                        }
                    }
                });
            }
        });

        let dir = temp_dir("batch_4mib");
        let dest = dir.join("large.bin");
        let client = build_bulk_http_client().unwrap();
        let opts = PullOptions {
            base_url: format!("http://{addr}"),
            concurrency: 2,
            segment_bytes: 16 * 1024 * 1024,
            max_retries: 1,
            base_backoff_ms: 5,
            bearer_token: None,
        };
        let url = format!("http://{addr}/org/repo/resolve/main/large.bin");
        let outcome = download_file(&client, &url, &dest, Some(&expected_sha), &opts)
            .await
            .unwrap();
        assert_eq!(outcome.total_bytes, total_len as u64);
        assert_eq!(outcome.sha256_hex, expected_sha);
        assert_eq!(fs::read(&dest).unwrap(), *payload_arc);

        srv.abort();
        let _ = fs::remove_dir_all(&dir); // ignore: cleanup temp dir.
    }

    #[tokio::test]
    async fn legacy_16mib_bitmap_resumes_cleanly_under_32mib_default() {
        let total_len = 20 * 1024 * 1024;
        let mut payload = vec![0u8; total_len];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i * 29 + 3) % 241) as u8;
        }
        let expected_sha = sha256_hex_bytes(&payload);
        let payload_arc = Arc::new(payload);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let get_calls = Arc::new(AtomicUsize::new(0));
        let p_srv = Arc::clone(&payload_arc);
        let g_srv = Arc::clone(&get_calls);
        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let p = Arc::clone(&p_srv);
                let g = Arc::clone(&g_srv);
                tokio::spawn(async move {
                    let Some(req) = read_http_req_headers(&mut sock).await else {
                        return;
                    };
                    let method = req.lines().next().unwrap_or("").split_whitespace().next().unwrap_or("GET");
                    if method == "HEAD" {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                            p.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await; // ignore: mock HEAD write.
                        return;
                    }
                    g.fetch_add(1, Ordering::SeqCst);
                    let range_hdr = req.lines().find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("range").then(|| v.trim().to_string())
                    });
                    if let Some(rv) = range_hdr.and_then(|s| s.strip_prefix("bytes=").map(str::to_string))
                        && let Some((a, b)) = rv.split_once('-')
                    {
                        let start: usize = a.parse().unwrap();
                        let end: usize = b.parse::<usize>().unwrap().min(p.len() - 1);
                        let slice = &p[start..=end];
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{end}/{}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                            slice.len(),
                            p.len()
                        );
                        if sock.write_all(hdr.as_bytes()).await.is_ok() {
                            let _ = sock.write_all(slice).await; // ignore: mock range body.
                        }
                    }
                });
            }
        });

        let dir = temp_dir("legacy_16mib");
        let dest = dir.join("shard.bin");
        let part = part_path_for(&dest);
        let bmap = bitmap_path_for(&dest);
        {
            let mut pf = File::create(&part).unwrap();
            pf.set_len(total_len as u64).unwrap();
            pf.write_all(&payload_arc[0..16 * 1024 * 1024]).unwrap();
            // Legacy 16 MiB bitmap has 2 entries for 20 MiB: [1, 0].
            fs::write(&bmap, [1u8, 0u8]).unwrap();
        }

        let client = build_bulk_http_client().unwrap();
        let opts = PullOptions {
            base_url: format!("http://{addr}"),
            bearer_token: None,
            ..PullOptions::default()
        };
        assert_eq!(opts.segment_bytes, 32 * 1024 * 1024);
        let url = format!("http://{addr}/org/repo/resolve/main/shard.bin");
        let outcome = download_file(&client, &url, &dest, Some(&expected_sha), &opts)
            .await
            .unwrap();
        assert_eq!(outcome.segments_total, 2);
        assert_eq!(outcome.segments_resumed, 1);
        assert_eq!(outcome.bytes_downloaded, 4 * 1024 * 1024);
        assert_eq!(outcome.sha256_hex, expected_sha);
        assert_eq!(get_calls.load(Ordering::SeqCst), 1);

        srv.abort();
        let _ = fs::remove_dir_all(&dir); // ignore: cleanup temp dir.
    }

    #[tokio::test]
    async fn verified_sidecar_skips_rehash_and_invalidates_on_modification() {
        let dir = temp_dir("sidecar");
        let dest = dir.join("weights.safetensors");
        let payload = b"WEIGHTS_PAYLOAD_0123456789".to_vec();
        let expected_sha = sha256_hex_bytes(&payload);
        fs::write(&dest, &payload).unwrap();

        assert!(try_read_verified_sidecar(&dest, Some(&expected_sha)).is_none());
        let client = build_bulk_http_client().unwrap();
        let opts = PullOptions {
            base_url: "http://127.0.0.1:9".into(),
            bearer_token: None,
            ..PullOptions::default()
        };
        // First call hashes dest and writes <dest>.sha256.meta.
        let o1 = download_file(&client, "http://127.0.0.1:9/unused", &dest, Some(&expected_sha), &opts)
            .await
            .unwrap();
        assert_eq!(o1.sha256_hex, expected_sha);
        assert!(sha256_sidecar_path_for(&dest).is_file());
        assert_eq!(
            try_read_verified_sidecar(&dest, Some(&expected_sha)).map(|(sz, _)| sz),
            Some(payload.len() as u64)
        );

        // Second call hits sidecar cache directly without touching network.
        let o2 = download_file(&client, "http://127.0.0.1:9/unused", &dest, Some(&expected_sha), &opts)
            .await
            .unwrap();
        assert_eq!(o2.bytes_downloaded, 0);
        assert_eq!(o2.sha256_hex, expected_sha);

        // Mutating dest size invalidates the sidecar entry.
        fs::write(&dest, b"SHORT").unwrap();
        assert!(try_read_verified_sidecar(&dest, Some(&expected_sha)).is_none());

        let _ = fs::remove_dir_all(&dir); // ignore: cleanup temp dir.
    }

    #[tokio::test]
    async fn multi_file_concurrent_pull_pipelines_shards_and_preserves_cache_listing() {
        let cache_dir = temp_dir("multi_shard_cache");
        let cfg_bytes = br#"{"model_type":"llama","vocab_size":256,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4}"#.to_vec();
        let shard1 = vec![0x11u8; 256 * 1024];
        let shard2 = vec![0x22u8; 256 * 1024];
        let s1_sha = sha256_hex_bytes(&shard1);
        let s2_sha = sha256_hex_bytes(&shard2);

        let tree_json = serde_json::json!([
            {"type": "file", "path": "config.json", "size": cfg_bytes.len()},
            {"type": "file", "path": "model-00001-of-00002.safetensors", "size": shard1.len(), "lfs": {"oid": s1_sha, "size": shard1.len()}},
            {"type": "file", "path": "model-00002-of-00002.safetensors", "size": shard2.len(), "lfs": {"oid": s2_sha, "size": shard2.len()}}
        ])
        .to_string();
        let mut files = HashMap::new();
        files.insert("config.json".into(), cfg_bytes.clone());
        files.insert("model-00001-of-00002.safetensors".into(), shard1.clone());
        files.insert("model-00002-of-00002.safetensors".into(), shard2.clone());

        let (addr, _hits, srv) = spawn_mock_hf(tree_json, files, None, Some("snap01".into())).await;
        let spec = parse_hf_spec("org/multi-shard").unwrap();
        let opts = ResolveHfOptions {
            pull: PullOptions {
                base_url: format!("http://{addr}"),
                concurrency: 8,
                segment_bytes: 64 * 1024,
                max_retries: 1,
                base_backoff_ms: 5,
                bearer_token: None,
            },
            cache_dir: cache_dir.clone(),
            offline: false,
            refresh: false,
        };

        let snap = resolve_and_pull_hf(&spec, &opts).await.unwrap();
        assert_eq!(fs::read(snap.join("model-00001-of-00002.safetensors")).unwrap(), shard1);
        assert_eq!(fs::read(snap.join("model-00002-of-00002.safetensors")).unwrap(), shard2);
        assert!(sha256_sidecar_path_for(&snap.join("model-00001-of-00002.safetensors")).is_file());
        assert!(sha256_sidecar_path_for(&snap.join("model-00002-of-00002.safetensors")).is_file());

        // Sidecars must not pollute list_cached_models file count or total_bytes.
        let listed = list_cached_models(&cache_dir).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].files, 3);
        assert_eq!(
            listed[0].total_bytes,
            (cfg_bytes.len() + shard1.len() + shard2.len()) as u64
        );

        srv.abort();
        let _ = fs::remove_dir_all(&cache_dir); // ignore: cleanup temp cache dir.
    }

    #[test]
    fn turboderp_branch_matching_and_bpw_tiers() {
        let branches: Vec<HfBranchRef> = [
            "main",
            "3.00bpw_h4",
            "4.17bpw_h5_ng8",
            "SC_4.00bpw_H5",
            "SCP_4.00bpw",
            "6.00bpw_h6",
        ]
        .iter()
        .map(|name| HfBranchRef {
            name: (*name).to_string(),
            target_commit: None,
        })
        .collect();

        assert_eq!(parse_branch_bpw("4.17bpw_h5_ng8"), Some(4.17));
        assert_eq!(parse_branch_bpw("SC_4.00bpw_H5"), Some(4.0));
        assert_eq!(parse_branch_bpw("main"), None);

        // Tier 1 exact (case-insensitive)
        assert_eq!(
            select_matching_branch(&branches, "sc_4.00bpw_h5").as_deref(),
            Some("SC_4.00bpw_H5")
        );
        // Tier 2 boundary/prefix
        assert_eq!(
            select_matching_branch(&branches, "4.17bpw").as_deref(),
            Some("4.17bpw_h5_ng8")
        );
        // Tier 3 numeric tolerance <= 0.65 preferring plain over SC when none requested
        assert_eq!(
            select_matching_branch(&branches, "4.05bpw").as_deref(),
            Some("4.17bpw_h5_ng8")
        );
        // Tier 3 honoring explicit sc/scp mode
        assert_eq!(
            select_matching_branch(&branches, "sc_3.90bpw").as_deref(),
            Some("SC_4.00bpw_H5")
        );
        assert_eq!(
            select_matching_branch(&branches, "scp_4.10bpw").as_deref(),
            Some("SCP_4.00bpw")
        );
        // Outside 0.65 tolerance fails
        assert_eq!(select_matching_branch(&branches, "8.00bpw"), None);
        // Tier 4 substring
        assert_eq!(
            select_matching_branch(&branches, "ng8").as_deref(),
            Some("4.17bpw_h5_ng8")
        );
        // Default branch ~4.0 bpw sweet spot preferring unprefixed over SC/SCP
        assert_eq!(
            select_default_quant_branch(&branches).as_deref(),
            Some("4.17bpw_h5_ng8")
        );

        let sensenova: Vec<HfBranchRef> = ["main", "4.00bpw", "SC_4.00bpw_H5", "SCP_4.00bpw"]
            .iter()
            .map(|name| HfBranchRef {
                name: (*name).to_string(),
                target_commit: None,
            })
            .collect();
        assert_eq!(
            select_matching_branch(&sensenova, "4.00bpw").as_deref(),
            Some("4.00bpw")
        );
        assert_eq!(
            select_matching_branch(&sensenova, "SC_4.00bpw").as_deref(),
            Some("SC_4.00bpw_H5")
        );
    }

    #[test]
    fn cal_trace_quantization_config_and_auxiliary_gguf_filters() {
        let exl3_main = vec![
            HfTreeEntry {
                kind: "file".into(),
                path: "README.md".into(),
                size: Some(128),
                lfs: None,
            },
            HfTreeEntry {
                kind: "file".into(),
                path: "cal_trace.safetensors".into(),
                size: Some(4096),
                lfs: None,
            },
            HfTreeEntry {
                kind: "file".into(),
                path: "config.json".into(),
                size: Some(64),
                lfs: None,
            },
        ];
        assert!(!tree_has_model_weights(&exl3_main));

        let exl3_branch = vec![
            HfTreeEntry {
                kind: "file".into(),
                path: "config.json".into(),
                size: Some(64),
                lfs: None,
            },
            HfTreeEntry {
                kind: "file".into(),
                path: "quantization_config.json".into(),
                size: Some(64),
                lfs: None,
            },
            HfTreeEntry {
                kind: "file".into(),
                path: "image_processor_config.json".into(),
                size: Some(32),
                lfs: None,
            },
            HfTreeEntry {
                kind: "file".into(),
                path: "video_preprocessor_config.json".into(),
                size: Some(32),
                lfs: None,
            },
            HfTreeEntry {
                kind: "file".into(),
                path: "cal_trace.safetensors".into(),
                size: Some(4096),
                lfs: None,
            },
            HfTreeEntry {
                kind: "file".into(),
                path: "model.safetensors".into(),
                size: Some(8192),
                lfs: None,
            },
        ];
        assert!(tree_has_model_weights(&exl3_branch));
        let exl3_spec = parse_hf_spec("turboderp/Qwen4-35B-A3B-exl3").unwrap();
        let chosen_paths: Vec<String> = select_repo_files(&exl3_branch, &exl3_spec)
            .unwrap()
            .into_iter()
            .map(|e| e.path)
            .collect();
        assert!(chosen_paths.contains(&"model.safetensors".to_string()));
        assert!(chosen_paths.contains(&"quantization_config.json".to_string()));
        assert!(chosen_paths.contains(&"image_processor_config.json".to_string()));
        assert!(chosen_paths.contains(&"video_preprocessor_config.json".to_string()));
        assert!(!chosen_paths.contains(&"cal_trace.safetensors".to_string()));

        // Multi-GGUF repo with MTP/, engram/, PLE, and mmproj must not select auxiliary GGUFs for :Q8_0.
        let unsloth_files = vec![
            HfTreeEntry {
                kind: "file".into(),
                path: "MTP/gemma-4-26B-A4B-it-MTP-Q8_0.gguf".into(),
                size: Some(100),
                lfs: None,
            },
            HfTreeEntry {
                kind: "file".into(),
                path: "engram/gemma-4-26B-A4B-it-Q8_0.gguf".into(),
                size: Some(100),
                lfs: None,
            },
            HfTreeEntry {
                kind: "file".into(),
                path: "gemma-4-26B-A4B-it-PLE-Q8_0.gguf".into(),
                size: Some(100),
                lfs: None,
            },
            HfTreeEntry {
                kind: "file".into(),
                path: "mmproj-Q8_0.gguf".into(),
                size: Some(100),
                lfs: None,
            },
            HfTreeEntry {
                kind: "file".into(),
                path: "gemma-4-26B-A4B-it-Q8_0.gguf".into(),
                size: Some(1000),
                lfs: None,
            },
        ];
        let spec_q8 = parse_hf_spec("unsloth/gemma-4-26B-A4B-it-GGUF:Q8_0").unwrap();
        let selected_q8 = select_repo_files(&unsloth_files, &spec_q8).unwrap();
        assert_eq!(selected_q8.len(), 1);
        assert_eq!(selected_q8[0].path, "gemma-4-26B-A4B-it-Q8_0.gguf");

        let spec_mtp = parse_hf_spec("unsloth/gemma-4-26B-A4B-it-GGUF:MTP-Q8_0").unwrap();
        let selected_mtp = select_repo_files(&unsloth_files, &spec_mtp).unwrap();
        assert_eq!(selected_mtp[0].path, "MTP/gemma-4-26B-A4B-it-MTP-Q8_0.gguf");
    }

    #[tokio::test]
    async fn smart_branch_pull_offline_alias_and_listing() {
        let cache_dir = temp_dir("smart_branch");
        let cfg_bytes = br#"{"model_type":"qwen4","vocab_size":256}"#.to_vec();
        let qcfg_bytes = br#"{"bits":4.17,"method":"exl3"}"#.to_vec();
        let weights = vec![0x77u8; 32 * 1024];
        let weights_sha = sha256_hex_bytes(&weights);
        let shard1 = vec![0x33u8; 4096];
        let shard2 = vec![0x44u8; 4096];

        let refs_json = serde_json::json!({
            "branches": [
                {"name": "main", "targetCommit": "main01"},
                {"name": "4.17bpw_h5_ng8", "targetCommit": "b417"},
                {"name": "SC_4.00bpw_H5", "targetCommit": "bsc4"}
            ]
        })
        .to_string();
        let main_tree = serde_json::json!([
            {"type": "file", "path": "cal_trace.safetensors", "size": 1024},
            {"type": "file", "path": "config.json", "size": cfg_bytes.len()},
            {"type": "directory", "path": "dflash2"}
        ])
        .to_string();
        let branch_tree = serde_json::json!([
            {"type": "file", "path": "config.json", "size": cfg_bytes.len()},
            {"type": "file", "path": "quantization_config.json", "size": qcfg_bytes.len()},
            {"type": "file", "path": "model.safetensors", "size": weights.len(), "lfs": {"oid": weights_sha, "size": weights.len()}},
            {"type": "file", "path": "cal_trace.safetensors", "size": 512}
        ])
        .to_string();
        let gguf_tree = serde_json::json!([
            {"type": "file", "path": "model-Q4_K_M-00001-of-00002.gguf", "size": shard1.len()},
            {"type": "file", "path": "model-Q4_K_M-00002-of-00002.gguf", "size": shard2.len()},
            {"type": "file", "path": "MTP/model-MTP-BF16.gguf", "size": 999}
        ])
        .to_string();

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let tree_hits = Arc::new(AtomicUsize::new(0));
        let tree_hits_s = Arc::clone(&tree_hits);

        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let th = Arc::clone(&tree_hits_s);
                let refs_j = refs_json.clone();
                let main_t = main_tree.clone();
                let br_t = branch_tree.clone();
                let gg_t = gguf_tree.clone();
                let cfg = cfg_bytes.clone();
                let qcfg = qcfg_bytes.clone();
                let w = weights.clone();
                tokio::spawn(async move {
                    let Some(req) = read_http_req_headers(&mut sock).await else {
                        return;
                    };
                    let first_line = req.lines().next().unwrap_or("");
                    let mut parts = first_line.split_whitespace();
                    let method = parts.next().unwrap_or("GET");
                    let target = parts.next().unwrap_or("/");
                    let path_only = target.split('?').next().unwrap_or(target);

                    if path_only == "/api/models/turboderp/Qwen4-exl3/refs" {
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            refs_j.len(),
                            refs_j
                        );
                        let _ = sock.write_all(resp.as_bytes()).await; // ignore: mock refs write.
                        return;
                    }
                    if path_only == "/api/models/org/multi-gguf/refs" {
                        let empty = r#"{"branches":[{"name":"main"}]}"#;
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            empty.len(),
                            empty
                        );
                        let _ = sock.write_all(resp.as_bytes()).await; // ignore: mock gguf refs write.
                        return;
                    }
                    if path_only == "/api/models/turboderp/Qwen4-exl3/tree/main" {
                        th.fetch_add(1, Ordering::SeqCst);
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nx-repo-commit: main01\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            main_t.len(),
                            main_t
                        );
                        let _ = sock.write_all(resp.as_bytes()).await; // ignore: mock main tree write.
                        return;
                    }
                    if path_only == "/api/models/turboderp/Qwen4-exl3/tree/4.17bpw_h5_ng8" {
                        th.fetch_add(1, Ordering::SeqCst);
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nx-repo-commit: b417\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            br_t.len(),
                            br_t
                        );
                        let _ = sock.write_all(resp.as_bytes()).await; // ignore: mock branch tree write.
                        return;
                    }
                    if path_only == "/api/models/org/multi-gguf/tree/main" {
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            gg_t.len(),
                            gg_t
                        );
                        let _ = sock.write_all(resp.as_bytes()).await; // ignore: mock gguf tree write.
                        return;
                    }
                    // Guard against recursive directory re-traversal when ?recursive=true succeeded.
                    if path_only.starts_with("/api/models/turboderp/Qwen4-exl3/tree/main/") {
                        th.fetch_add(100, Ordering::SeqCst);
                        let _ = sock.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await; // ignore: mock unexpected dir walk.
                        return;
                    }

                    let body_opt = match path_only {
                        "/turboderp/Qwen4-exl3/resolve/4.17bpw_h5_ng8/config.json" => Some(cfg),
                        "/turboderp/Qwen4-exl3/resolve/4.17bpw_h5_ng8/quantization_config.json" => {
                            Some(qcfg)
                        }
                        "/turboderp/Qwen4-exl3/resolve/4.17bpw_h5_ng8/model.safetensors" => {
                            Some(w)
                        }
                        _ => None,
                    };
                    let Some(body) = body_opt else {
                        let _ = sock.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await; // ignore: mock 404 write.
                        return;
                    };
                    let range_hdr = req.lines().find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("range")
                            .then(|| v.trim().strip_prefix("bytes=").map(str::to_string))
                            .flatten()
                    });
                    if let Some(range_spec) = range_hdr
                        && let Some((s_str, e_str)) = range_spec.split_once('-')
                        && let Ok(start) = s_str.parse::<usize>()
                    {
                        let end = e_str
                            .parse::<usize>()
                            .unwrap_or(body.len().saturating_sub(1))
                            .min(body.len().saturating_sub(1));
                        let slice = &body[start..=end];
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nAccept-Ranges: bytes\r\nContent-Range: bytes {start}-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len(),
                            slice.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await; // ignore: mock range header write.
                        if method != "HEAD" {
                            let _ = sock.write_all(slice).await; // ignore: mock range body write.
                        }
                        return;
                    }
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nAccept-Ranges: bytes\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = sock.write_all(hdr.as_bytes()).await; // ignore: mock header write.
                    if method != "HEAD" {
                        let _ = sock.write_all(&body).await; // ignore: mock body write.
                    }
                });
            }
        });

        let pull_opts = PullOptions {
            base_url: format!("http://{addr}"),
            concurrency: 4,
            segment_bytes: 16 * 1024,
            max_retries: 1,
            base_backoff_ms: 5,
            bearer_token: None,
        };
        let opts = ResolveHfOptions {
            pull: pull_opts.clone(),
            cache_dir: cache_dir.clone(),
            offline: false,
            refresh: false,
        };

        // 1. Pull with :4.17bpw quant tag resolves to branch 4.17bpw_h5_ng8.
        let spec_q = parse_hf_spec("turboderp/Qwen4-exl3:4.17bpw").unwrap();
        let snap = resolve_and_pull_hf(&spec_q, &opts).await.unwrap();
        assert!(snap.join("model.safetensors").is_file());
        assert!(snap.join("quantization_config.json").is_file());
        assert!(!snap.join("cal_trace.safetensors").exists());
        // ?recursive=true succeeded once on main + once on branch; zero extra dflash2 dir fetches.
        assert_eq!(tree_hits.load(Ordering::SeqCst), 2);

        // 2. Offline alias cache hit works for :4.17bpw and list_cached_models hides _quant/.
        let offline_opts = ResolveHfOptions {
            offline: true,
            ..opts.clone()
        };
        let cached_snap = resolve_and_pull_hf(&spec_q, &offline_opts).await.unwrap();
        assert_eq!(cached_snap, snap);
        let cached = list_cached_models(&cache_dir).unwrap();
        assert_eq!(cached.len(), 1);
        assert_eq!(cached[0].revision, "4.17bpw_h5_ng8");

        // 3. Default pull without :quant auto-selects 4.17bpw_h5_ng8 when main lacks weights.
        let spec_def = parse_hf_spec("turboderp/Qwen4-exl3").unwrap();
        let def_snap = resolve_and_pull_hf(&spec_def, &opts).await.unwrap();
        assert_eq!(def_snap, snap);

        // 4. Listing formats EXL3 branches ([default], bpw) and grouped GGUF shards.
        let exl3_listing = inspect_hf_repo_options("turboderp/Qwen4-exl3", None, &pull_opts)
            .await
            .unwrap();
        let exl3_text = format_hf_repo_listing(&exl3_listing);
        assert!(exl3_text.contains("4.17bpw_h5_ng8  [4.17 bpw]  [default]"));
        assert!(exl3_text.contains("SC_4.00bpw_H5  [4.00 bpw]"));

        let gguf_listing = inspect_hf_repo_options("org/multi-gguf", None, &pull_opts)
            .await
            .unwrap();
        let gguf_text = format_hf_repo_listing(&gguf_listing);
        assert_eq!(gguf_listing.gguf_quants.len(), 1);
        assert_eq!(gguf_listing.gguf_quants[0].name, "model-Q4_K_M");
        assert_eq!(gguf_listing.gguf_quants[0].shards, 2);
        assert_eq!(gguf_listing.gguf_quants[0].total_bytes, 8192);
        assert_eq!(gguf_listing.mtp_sidecars.len(), 1);
        assert!(gguf_text.contains("Companion MTP sidecars (--with-mtp):"));
        assert!(gguf_text.contains("MTP/model-MTP-BF16"));

        srv.abort();
        let _ = fs::remove_dir_all(&cache_dir); // ignore: cleanup temp cache dir.
    }

    #[tokio::test]
    async fn with_mtp_pull_selects_and_upgrades_companion_sidecars() {
        let cache_dir = temp_dir("with_mtp");
        let main_gguf = vec![0x41u8; 4096];
        let main_sha = sha256_hex_bytes(&main_gguf);
        let mtp_q8 = vec![0x42u8; 2048];
        let mtp_q8_sha = sha256_hex_bytes(&mtp_q8);
        let mtp_bf16 = vec![0x43u8; 2048];
        let mtp_bf16_sha = sha256_hex_bytes(&mtp_bf16);

        let tree_entries = vec![
            HfTreeEntry {
                kind: "file".into(),
                path: "gemma-4-26B-A4B-it-Q8_0.gguf".into(),
                size: Some(main_gguf.len() as u64),
                lfs: Some(HfLfsInfo {
                    oid: main_sha.clone(),
                    size: main_gguf.len() as u64,
                }),
            },
            HfTreeEntry {
                kind: "file".into(),
                path: "MTP/gemma-4-26B-A4B-it-MTP-Q8_0.gguf".into(),
                size: Some(mtp_q8.len() as u64),
                lfs: Some(HfLfsInfo {
                    oid: mtp_q8_sha.clone(),
                    size: mtp_q8.len() as u64,
                }),
            },
            HfTreeEntry {
                kind: "file".into(),
                path: "MTP/gemma-4-26B-A4B-it-MTP-BF16.gguf".into(),
                size: Some(mtp_bf16.len() as u64),
                lfs: Some(HfLfsInfo {
                    oid: mtp_bf16_sha.clone(),
                    size: mtp_bf16.len() as u64,
                }),
            },
            HfTreeEntry {
                kind: "file".into(),
                path: "engram/gemma-4-26B-A4B-it-Q8_0.gguf".into(),
                size: Some(1024),
                lfs: None,
            },
            HfTreeEntry {
                kind: "file".into(),
                path: "mmproj-F16.gguf".into(),
                size: Some(1024),
                lfs: None,
            },
        ];
        let spec = parse_hf_spec("unsloth/gemma-4-26B-A4B-it-GGUF:Q8_0").unwrap();

        let without_mtp: Vec<String> = select_repo_files_with_mtp(&tree_entries, &spec, false)
            .unwrap()
            .into_iter()
            .map(|e| e.path)
            .collect();
        assert_eq!(without_mtp, vec!["gemma-4-26B-A4B-it-Q8_0.gguf"]);

        let with_mtp: Vec<String> = select_repo_files_with_mtp(&tree_entries, &spec, true)
            .unwrap()
            .into_iter()
            .map(|e| e.path)
            .collect();
        assert_eq!(
            with_mtp,
            vec![
                "MTP/gemma-4-26B-A4B-it-MTP-Q8_0.gguf",
                "gemma-4-26B-A4B-it-Q8_0.gguf",
            ]
        );

        // First pull without --with-mtp downloads only main model; upgrading with_mtp=true skips
        // re-downloading main model and downloads only MTP/gemma-4-26B-A4B-it-MTP-Q8_0.gguf.
        let tree_json = serde_json::json!([
            {"type": "file", "path": "gemma-4-26B-A4B-it-Q8_0.gguf", "size": main_gguf.len(), "lfs": {"oid": main_sha, "size": main_gguf.len()}},
            {"type": "file", "path": "MTP/gemma-4-26B-A4B-it-MTP-Q8_0.gguf", "size": mtp_q8.len(), "lfs": {"oid": mtp_q8_sha, "size": mtp_q8.len()}},
            {"type": "file", "path": "MTP/gemma-4-26B-A4B-it-MTP-BF16.gguf", "size": mtp_bf16.len(), "lfs": {"oid": mtp_bf16_sha, "size": mtp_bf16.len()}}
        ])
        .to_string();
        let mut files = HashMap::new();
        files.insert("gemma-4-26B-A4B-it-Q8_0.gguf".into(), main_gguf.clone());
        files.insert("MTP/gemma-4-26B-A4B-it-MTP-Q8_0.gguf".into(), mtp_q8.clone());
        files.insert("MTP/gemma-4-26B-A4B-it-MTP-BF16.gguf".into(), mtp_bf16);
        let (addr, hits, srv) = spawn_mock_hf(tree_json, files, None, Some("gemma4rev".into())).await;
        let opts = ResolveHfOptions {
            pull: PullOptions {
                base_url: format!("http://{addr}"),
                concurrency: 4,
                segment_bytes: 64 * 1024,
                max_retries: 1,
                base_backoff_ms: 5,
                bearer_token: None,
            },
            cache_dir: cache_dir.clone(),
            offline: false,
            refresh: false,
        };

        let snap1 = resolve_and_pull_hf_with_opts(&spec, &opts, false)
            .await
            .unwrap();
        assert!(snap1.join("gemma-4-26B-A4B-it-Q8_0.gguf").is_file());
        assert!(!snap1.join("MTP/gemma-4-26B-A4B-it-MTP-Q8_0.gguf").exists());
        let hits_after_main = hits.load(Ordering::SeqCst);

        let snap2 = resolve_and_pull_hf_with_opts(&spec, &opts, true)
            .await
            .unwrap();
        assert_eq!(snap1, snap2);
        assert!(snap2.join("MTP/gemma-4-26B-A4B-it-MTP-Q8_0.gguf").is_file());
        // Sidecar hit skips re-downloading main GGUF; only tree + HEAD/GET for MTP runs.
        assert!(hits.load(Ordering::SeqCst) <= hits_after_main + 4);

        srv.abort();
        let _ = fs::remove_dir_all(&cache_dir); // ignore: cleanup temp cache dir.
    }

    #[test]
    fn hf_endpoint_and_mirror_cn_resolution_precedence() {
        let from_map = |cli_mirror: Option<&str>, pairs: &[(&str, &str)]| -> String {
            let map: HashMap<String, String> =
                pairs.iter().map(|(k, v)| ((*k).into(), (*v).into())).collect();
            resolve_hf_base_with(cli_mirror, |k| map.get(k).cloned())
        };

        assert_eq!(from_map(None, &[]), DEFAULT_HF_BASE);
        assert_eq!(
            from_map(None, &[("HF_ENDPOINT", "https://custom-hf.example.cn/")]),
            "https://custom-hf.example.cn"
        );
        assert_eq!(
            from_map(None, &[("DANLU_MIRROR", "cn")]),
            DEFAULT_HF_MIRROR_CN
        );
        assert_eq!(
            from_map(Some("cn"), &[("HF_ENDPOINT", "https://custom-hf.example.cn/")]),
            DEFAULT_HF_MIRROR_CN
        );
        assert_eq!(
            from_map(Some("hf"), &[("DANLU_MIRROR", "cn")]),
            DEFAULT_HF_BASE
        );
        assert_eq!(
            from_map(Some("https://mirror.local:8443/"), &[]),
            "https://mirror.local:8443"
        );

        let pull_cn = PullOptions::default().with_mirror(Some("cn"));
        assert_eq!(pull_cn.base_url, DEFAULT_HF_MIRROR_CN);
        let opts_cn = ResolveHfOptions::default().with_mirror(Some("cn"));
        assert_eq!(opts_cn.pull.base_url, DEFAULT_HF_MIRROR_CN);
    }

    #[test]
    fn parse_hf_spec_supports_modelscope_uris_and_default_master() {
        let ms = parse_hf_spec("ms://Qwen/Test-GGUF:Q4_K_M").unwrap();
        assert_eq!(ms.hub, HubKind::ModelScope);
        assert_eq!(ms.repo_id, "Qwen/Test-GGUF");
        assert_eq!(ms.quant_tag.as_deref(), Some("Q4_K_M"));
        assert_eq!(ms.revision, "master");

        let ms_scheme = parse_hf_spec("modelscope://deepseek-ai/DeepSeek-V2@v1.0:Q8_0").unwrap();
        assert_eq!(ms_scheme.hub, HubKind::ModelScope);
        assert_eq!(ms_scheme.repo_id, "deepseek-ai/DeepSeek-V2");
        assert_eq!(ms_scheme.revision, "v1.0");
        assert_eq!(ms_scheme.quant_tag.as_deref(), Some("Q8_0"));

        let ms_url = parse_hf_spec("https://modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct").unwrap();
        assert_eq!(ms_url.hub, HubKind::ModelScope);
        assert_eq!(ms_url.repo_id, "Qwen/Qwen2.5-0.5B-Instruct");
        assert_eq!(ms_url.revision, "master");

        let hf = parse_hf_spec("hf://Qwen/Test-GGUF:Q4_K_M").unwrap();
        assert_eq!(hf.hub, HubKind::HuggingFace);
        assert_eq!(hf.revision, "main");
    }

    #[tokio::test]
    async fn modelscope_mock_pull_lists_files_and_downloads_via_range() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let mut payload = vec![0u8; 4096];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i * 7 + 19) & 0xff) as u8;
        }
        let sha_q4 = sha256_hex_bytes(&payload);
        let tok_payload = br#"{"added_tokens":[]}"#.to_vec();
        let sha_tok = sha256_hex_bytes(&tok_payload);

        let files_json = format!(
            r#"{{"Code":200,"Success":true,"Data":{{"Files":[
                {{"Type":"tree","Path":"subdir","Size":0}},
                {{"Type":"blob","Path":"test-Q4_K_M.gguf","Size":{},"Sha256":"{sha_q4}"}},
                {{"Type":"blob","Path":"test-Q8_0.gguf","Size":1234,"Sha256":"0000"}},
                {{"Type":"blob","Path":"tokenizer.json","Size":{},"Sha256":"{sha_tok}"}}
            ]}}}}"#,
            payload.len(),
            tok_payload.len(),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let saw_ms_files_api = Arc::new(AtomicUsize::new(0));
        let saw_ms_resolve = Arc::new(AtomicUsize::new(0));
        let api_flag = Arc::clone(&saw_ms_files_api);
        let res_flag = Arc::clone(&saw_ms_resolve);
        let expected_payload = payload.clone();

        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let files_json = files_json.clone();
                let payload = payload.clone();
                let tok_payload = tok_payload.clone();
                let api_flag = Arc::clone(&api_flag);
                let res_flag = Arc::clone(&res_flag);
                tokio::spawn(async move {
                    let mut buf = [0u8; 8192];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let first_line = req.lines().next().unwrap_or("");
                    let mut parts = first_line.split_whitespace();
                    let method = parts.next().unwrap_or("");
                    let path = parts.next().unwrap_or("");

                    if method == "GET"
                        && path == "/api/v1/models/Qwen/Test-GGUF/repo/files?Revision=master&Recursive=True"
                    {
                        api_flag.fetch_add(1, Ordering::SeqCst);
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            files_json.len()
                        );
                        if sock.write_all(hdr.as_bytes()).await.is_err()
                            || sock.write_all(files_json.as_bytes()).await.is_err()
                        {
                            return;
                        }
                        return;
                    }

                    let (blob, is_gguf) = if path == "/models/Qwen/Test-GGUF/resolve/master/test-Q4_K_M.gguf" {
                        res_flag.fetch_add(1, Ordering::SeqCst);
                        (&payload, true)
                    } else if path == "/models/Qwen/Test-GGUF/resolve/master/tokenizer.json" {
                        (&tok_payload, false)
                    } else {
                        if sock
                            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                            .await
                            .is_err()
                        {
                            return;
                        }
                        return;
                    };

                    if method == "HEAD" {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                            blob.len()
                        );
                        if sock.write_all(hdr.as_bytes()).await.is_err() {
                            return;
                        }
                        return;
                    }

                    let range_hdr = req
                        .lines()
                        .find(|l| l.to_ascii_lowercase().starts_with("range:"))
                        .and_then(|l| l.split_once(':'))
                        .map(|(_, v)| v.trim().to_string());
                    if is_gguf && let Some(rng) = range_hdr
                        && let Some(spec) = rng.strip_prefix("bytes=")
                        && let Some((a, b)) = spec.split_once('-')
                        && let (Ok(start), Ok(end)) = (a.parse::<usize>(), b.parse::<usize>())
                    {
                        let end = end.min(blob.len() - 1);
                        let slice = &blob[start..=end];
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                            slice.len(),
                            start,
                            end,
                            blob.len()
                        );
                        if sock.write_all(hdr.as_bytes()).await.is_err()
                            || sock.write_all(slice).await.is_err()
                        {
                            return;
                        }
                        return;
                    }

                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                        blob.len()
                    );
                    if sock.write_all(hdr.as_bytes()).await.is_err()
                        || sock.write_all(blob).await.is_err()
                    {
                        // Mock test socket closed early.
                    }
                });
            }
        });

        let cache_dir = temp_dir("ms_mock_pull");
        let spec = parse_hf_spec("ms://Qwen/Test-GGUF:Q4_K_M").unwrap();
        let opts = ResolveHfOptions {
            pull: PullOptions {
                base_url: format!("http://{addr}"),
                concurrency: 4,
                segment_bytes: 1024,
                max_retries: 1,
                base_backoff_ms: 5,
                bearer_token: None,
            },
            cache_dir: cache_dir.clone(),
            offline: false,
            refresh: false,
        };

        let snap = resolve_and_pull_hf(&spec, &opts).await.unwrap();
        let downloaded = snap.join("test-Q4_K_M.gguf");
        assert!(downloaded.is_file());
        assert_eq!(fs::read(&downloaded).unwrap(), expected_payload);
        assert!(!snap.join("test-Q8_0.gguf").exists());
        assert!(saw_ms_files_api.load(Ordering::SeqCst) >= 1);
        assert!(saw_ms_resolve.load(Ordering::SeqCst) >= 1);

        srv.abort();
        let _ = fs::remove_dir_all(&cache_dir); // ignore: cleanup temp cache dir.
    }
}

use crate::chat_cli::format_bytes;
use crate::pull::{
    is_auxiliary_gguf_path, is_mtp_gguf_path, list_cached_models, parse_hf_spec,
    resolve_hf_cache_dir_with,
};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

const MAX_CONFIG_JSON_BYTES: u64 = 512 * 1024;
const MAX_OLLAMA_MANIFEST_BYTES: u64 = 64 * 1024;
const MAX_SCAN_DIRS_VISITED: usize = 20_000;
pub const DEFAULT_SCAN_MAX_DEPTH: usize = 6;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalModelRegistry {
    #[serde(default)]
    pub search_dirs: Vec<PathBuf>,
    #[serde(default)]
    pub aliases: BTreeMap<String, PathBuf>,
    #[serde(default)]
    pub remembered: Vec<RememberedModel>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RememberedModel {
    pub name: String,
    pub path: PathBuf,
    #[serde(default)]
    pub format: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalModelSource {
    Alias,
    Remembered,
    LocalDir,
    Ollama,
    LmStudio,
    HfCache,
}

impl LocalModelSource {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Alias => "alias",
            Self::Remembered => "local",
            Self::LocalDir => "dir",
            Self::Ollama => "ollama",
            Self::LmStudio => "lmstudio",
            Self::HfCache => "hf",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalModelEntry {
    pub name: String,
    pub path: PathBuf,
    pub format: String,
    pub size_bytes: u64,
    pub source: LocalModelSource,
    pub is_draft: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LocalResolution {
    Local { path: PathBuf, display_name: String },
    Passthrough(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AddOutcome {
    Aliased {
        alias: String,
        entry: LocalModelEntry,
        registry_path: PathBuf,
    },
    Remembered {
        entry: LocalModelEntry,
        registry_path: PathBuf,
    },
    AddedSearchDir {
        dir: PathBuf,
        discovered: Vec<LocalModelEntry>,
        registry_path: PathBuf,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScanReport {
    pub scanned_roots: Vec<PathBuf>,
    pub entries: Vec<LocalModelEntry>,
    pub added_search_dir: Option<PathBuf>,
    pub newly_remembered: usize,
    pub registry_path: PathBuf,
    pub dry_run: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ClassifiedModel {
    pub name: String,
    pub format: String,
    pub size_bytes: u64,
    pub is_draft: bool,
}

fn non_empty_env(key: &str, get_env: &impl Fn(&str) -> Option<String>) -> Option<String> {
    get_env(key)
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn env_var_lookup(key: &str) -> Option<String> {
    std::env::var(key).ok()
}

pub fn default_registry_path() -> PathBuf {
    default_registry_path_with(env_var_lookup)
}

pub fn default_registry_path_with(get_env: impl Fn(&str) -> Option<String>) -> PathBuf {
    if let Some(p) = non_empty_env("DANLU_MODELS_FILE", &get_env) {
        return PathBuf::from(expand_tilde_with(&p, &get_env));
    }
    #[cfg(windows)]
    {
        if let Some(appdata) = non_empty_env("APPDATA", &get_env) {
            return PathBuf::from(appdata).join("danlu").join("models.toml");
        }
        if let Some(home) =
            non_empty_env("USERPROFILE", &get_env).or_else(|| non_empty_env("HOME", &get_env))
        {
            return PathBuf::from(home)
                .join(".config")
                .join("danlu")
                .join("models.toml");
        }
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = non_empty_env("XDG_CONFIG_HOME", &get_env) {
            return PathBuf::from(xdg).join("danlu").join("models.toml");
        }
        if let Some(home) =
            non_empty_env("HOME", &get_env).or_else(|| non_empty_env("USERPROFILE", &get_env))
        {
            return PathBuf::from(home)
                .join(".config")
                .join("danlu")
                .join("models.toml");
        }
    }
    PathBuf::from(".config").join("danlu").join("models.toml")
}

pub fn expand_tilde(raw: &str) -> String {
    expand_tilde_with(raw, &env_var_lookup)
}

fn expand_tilde_with(raw: &str, get_env: &impl Fn(&str) -> Option<String>) -> String {
    let trimmed = raw.trim();
    if trimmed == "~"
        && let Some(home) =
            non_empty_env("HOME", get_env).or_else(|| non_empty_env("USERPROFILE", get_env))
    {
        return home;
    }
    let rest = trimmed
        .strip_prefix("~/")
        .or_else(|| trimmed.strip_prefix("~\\"));
    if let Some(tail) = rest
        && let Some(home) =
            non_empty_env("HOME", get_env).or_else(|| non_empty_env("USERPROFILE", get_env))
    {
        let mut p = PathBuf::from(home);
        for seg in tail.split(['/', '\\']).filter(|s| !s.is_empty()) {
            p.push(seg);
        }
        return p.to_string_lossy().into_owned();
    }
    trimmed.to_string()
}

pub fn load_registry(path: &Path) -> Result<LocalModelRegistry> {
    if !path.exists() {
        return Ok(LocalModelRegistry::default());
    }
    let raw = fs::read_to_string(path)
        .with_context(|| format!("read local models registry {}", path.display()))?;
    toml::from_str(&raw).with_context(|| format!("parse local models registry {}", path.display()))
}

pub fn save_registry(path: &Path, reg: &LocalModelRegistry) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("create registry dir {}", parent.display()))?;
    }
    let body = toml::to_string_pretty(reg).context("serialize local model registry to TOML")?;
    let tmp_name = format!(
        ".{}.tmp.{}",
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("models.toml"),
        std::process::id()
    );
    let tmp_path = path.with_file_name(tmp_name);
    fs::write(&tmp_path, body.as_bytes())
        .with_context(|| format!("write temp registry {}", tmp_path.display()))?;
    if let Err(rename_err) = fs::rename(&tmp_path, path) {
        if path.exists() {
            let _ = fs::remove_file(path); // ignore: fallback overwrite if destination blocks rename
            if fs::rename(&tmp_path, path).is_ok() {
                return Ok(());
            }
        }
        let _ = fs::remove_file(&tmp_path); // ignore: cleanup temp file on save failure
        return Err(rename_err)
            .with_context(|| format!("save local models registry {}", path.display()));
    }
    Ok(())
}

fn clean_display_path(path: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        let s = path.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path.to_path_buf()
}

fn canonical_or_self(path: &Path) -> PathBuf {
    fs::canonicalize(path)
        .map(|p| clean_display_path(&p))
        .unwrap_or_else(|_| clean_display_path(path))
}

fn has_gguf_magic(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == b"GGUF"
}

fn parse_gguf_shard_suffix(file_name: &str) -> Option<(&str, u32, u32)> {
    let lower = file_name.to_ascii_lowercase();
    let stem = lower.strip_suffix(".gguf")?;
    if stem.len() <= 15 {
        return None;
    }
    let split_at = stem.len() - 15;
    let suffix = &stem[split_at..];
    let bytes = suffix.as_bytes();
    if bytes[0] != b'-' || &bytes[6..10] != b"-of-" {
        return None;
    }
    if !bytes[1..6].iter().all(u8::is_ascii_digit)
        || !bytes[10..15].iter().all(u8::is_ascii_digit)
    {
        return None;
    }
    let idx: u32 = suffix[1..6].parse().ok()?;
    let total: u32 = suffix[10..15].parse().ok()?;
    if idx == 0 || total == 0 || idx > total {
        return None;
    }
    Some((&file_name[..split_at], idx, total))
}

fn extract_gguf_quant_tag(file_name: &str) -> Option<&'static str> {
    let upper = file_name.to_ascii_uppercase();
    const KNOWN_TAGS: &[(&str, &str)] = &[
        ("UD-IQ1_S", "UD-IQ1_S"),
        ("UD-IQ2_XXS", "UD-IQ2_XXS"),
        ("UD-IQ3_XXS", "UD-IQ3_XXS"),
        ("UD-Q4_K_XL", "UD-Q4_K_XL"),
        ("UD-Q4_K_M", "UD-Q4_K_M"),
        ("UD-Q5_K_M", "UD-Q5_K_M"),
        ("UD-Q6_K_XL", "UD-Q6_K_XL"),
        ("Q4_K_M", "Q4_K_M"),
        ("Q4_K_S", "Q4_K_S"),
        ("Q5_K_M", "Q5_K_M"),
        ("Q5_K_S", "Q5_K_S"),
        ("Q6_K", "Q6_K"),
        ("Q8_0", "Q8_0"),
        ("IQ4_XS", "IQ4_XS"),
        ("IQ4_NL", "IQ4_NL"),
        ("Q4_0", "Q4_0"),
        ("Q5_0", "Q5_0"),
        ("MXFP4", "MXFP4"),
        ("NVFP4", "NVFP4"),
        ("FP8", "FP8"),
        ("BF16", "BF16"),
        ("F16", "F16"),
        ("F32", "F32"),
    ];
    for &(needle, label) in KNOWN_TAGS {
        if contains_token(&upper, needle) {
            return Some(label);
        }
    }
    None
}

fn contains_token(haystack: &str, needle: &str) -> bool {
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let left_ok = idx == 0 || !haystack.as_bytes()[idx - 1].is_ascii_alphanumeric();
        let right = idx + needle.len();
        let right_ok =
            right >= haystack.len() || !haystack.as_bytes()[right].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

fn is_ignored_partial_file(name_lower: &str) -> bool {
    name_lower.ends_with(".part")
        || name_lower.ends_with(".bitmap")
        || name_lower.ends_with(".tmp")
        || name_lower.starts_with("ggml-vocab-")
}

fn gguf_total_size(path: &Path, meta_len: u64) -> Option<u64> {
    let name = path.file_name().and_then(|s| s.to_str())?;
    if let Some((stem, idx, total)) = parse_gguf_shard_suffix(name) {
        if idx > 1 {
            return None;
        }
        let Some(parent) = path.parent() else {
            return Some(meta_len);
        };
        let mut sum = 0u64;
        for shard in 1..=total {
            let candidate = parent.join(format!("{stem}-{shard:05}-of-{total:05}.gguf"));
            if let Ok(m) = fs::metadata(&candidate) {
                sum = sum.saturating_add(m.len());
            } else {
                let candidate_upper = parent.join(format!("{stem}-{shard:05}-of-{total:05}.GGUF"));
                if let Ok(m) = fs::metadata(&candidate_upper) {
                    sum = sum.saturating_add(m.len());
                }
            }
        }
        return Some(if sum > 0 { sum } else { meta_len });
    }
    Some(meta_len)
}

fn derive_gguf_display_name(path: &Path) -> String {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf");
    if let Some((stem, _, _)) = parse_gguf_shard_suffix(name) {
        return stem.to_string();
    }
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".gguf") && name.len() > 5 {
        return name[..name.len() - 5].to_string();
    }
    name.to_string()
}

pub(crate) fn classify_model_path(path: &Path) -> Option<ClassifiedModel> {
    let meta = fs::metadata(path).ok()?;
    if meta.is_file() {
        return classify_gguf_file(path, meta.len(), false);
    }
    if meta.is_dir() {
        return classify_checkpoint_dir(path);
    }
    None
}

fn classify_gguf_file(path: &Path, len: u64, allow_extensionless: bool) -> Option<ClassifiedModel> {
    let name = path.file_name().and_then(|s| s.to_str())?;
    let lower = name.to_ascii_lowercase();
    if is_ignored_partial_file(&lower) {
        return None;
    }
    if !allow_extensionless && !lower.ends_with(".gguf") {
        return None;
    }
    let path_str = path.to_string_lossy();
    let is_dflash = lower.contains("dflash");
    let is_mtp = !is_dflash && is_mtp_gguf_path(&path_str);
    let is_draft = is_dflash || is_mtp;
    if !is_draft && is_auxiliary_gguf_path(&path_str) {
        return None;
    }
    if !has_gguf_magic(path) {
        return None;
    }
    let size_bytes = gguf_total_size(path, len)?;
    let format = if is_dflash {
        "GGUF DFlash2".to_string()
    } else if is_mtp {
        "GGUF MTP".to_string()
    } else if let Some(tag) = extract_gguf_quant_tag(name) {
        format!("GGUF {tag}")
    } else {
        "GGUF".to_string()
    };
    Some(ClassifiedModel {
        name: derive_gguf_display_name(path),
        format,
        size_bytes,
        is_draft,
    })
}

fn is_unsupported_safetensors_quant(qmethod: &str, hint_upper: &str) -> bool {
    if matches!(
        qmethod,
        "exl2" | "awq" | "gptq" | "bitsandbytes" | "bnb" | "hqq" | "eetq" | "aqlm" | "marlin"
    ) {
        return true;
    }
    if contains_token(hint_upper, "EXL2") {
        return true;
    }
    if qmethod.is_empty()
        && (contains_token(hint_upper, "AWQ") || contains_token(hint_upper, "GPTQ"))
    {
        return true;
    }
    false
}

fn classify_checkpoint_dir(dir: &Path) -> Option<ClassifiedModel> {
    classify_checkpoint_dir_with_hint(dir, None)
}

fn classify_checkpoint_dir_with_hint(dir: &Path, hint_name: Option<&str>) -> Option<ClassifiedModel> {
    let cfg_path = dir.join("config.json");
    let cfg_meta = fs::metadata(&cfg_path).ok()?;
    if !cfg_meta.is_file() || cfg_meta.len() > MAX_CONFIG_JSON_BYTES {
        return None;
    }
    let entries = fs::read_dir(dir).ok()?;
    let mut safetensors_bytes = 0u64;
    let mut safetensors_count = 0usize;

    for entry in entries.flatten() {
        let item_path = entry.path();
        let Ok(meta) = fs::metadata(&item_path) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let fname = entry.file_name();
        let lower = fname.to_string_lossy().to_ascii_lowercase();
        if is_ignored_partial_file(&lower) {
            continue;
        }
        if lower.ends_with(".safetensors") && meta.len() > 0 {
            safetensors_count += 1;
            safetensors_bytes = safetensors_bytes.saturating_add(meta.len());
        }
    }
    if safetensors_count == 0 {
        return None;
    }

    let raw_cfg = fs::read_to_string(&cfg_path).ok()?;
    let cfg_json: serde_json::Value = serde_json::from_str(&raw_cfg).ok()?;
    let dir_name = dir.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let combined_hint = match hint_name {
        Some(h) if !h.is_empty() => format!("{dir_name} {h}"),
        _ => dir_name.to_string(),
    };
    let hint_lower = combined_hint.to_ascii_lowercase();
    let hint_upper = combined_hint.to_ascii_uppercase();
    let model_type = cfg_json
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let qmethod = cfg_json
        .get("quantization_config")
        .and_then(|q| q.get("quant_method").or_else(|| q.get("quant_type")))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let qcfg_text = cfg_json
        .get("quantization_config")
        .map(std::string::ToString::to_string)
        .unwrap_or_default()
        .to_ascii_lowercase();

    if is_unsupported_safetensors_quant(&qmethod, &hint_upper) {
        return None;
    }

    let parse_mlx_bits = |q: &serde_json::Value, require_explicit_mode: bool| -> Option<u64> {
        if let Some(method) = q
            .get("quant_method")
            .or_else(|| q.get("quant_type"))
            .and_then(|v| v.as_str())
            && !method.eq_ignore_ascii_case("mlx")
        {
            return None;
        }
        let mode_ok = match q.get("mode").and_then(|v| v.as_str()) {
            Some(m) => m.eq_ignore_ascii_case("affine"),
            None => !require_explicit_mode,
        };
        if !mode_ok || q.get("group_size").is_none() {
            return None;
        }
        let bits = q.get("bits").and_then(|v| v.as_u64())?;
        matches!(bits, 2 | 3 | 4 | 6 | 8).then_some(bits)
    };
    let mlx_bits = cfg_json
        .get("quantization")
        .and_then(|q| parse_mlx_bits(q, false))
        .or_else(|| {
            cfg_json
                .get("quantization_config")
                .and_then(|q| parse_mlx_bits(q, true))
        });

    let is_dflash = cfg_json.get("dflash_config").is_some()
        || model_type.contains("dflash")
        || hint_lower.contains("dflash");
    let format = if is_dflash {
        "DFlash2".to_string()
    } else if qmethod == "exl3" || qcfg_text.contains("exl3") || hint_lower.contains("exl3") {
        "EXL3".to_string()
    } else if let Some(bits) = mlx_bits {
        format!("MLX {bits}-bit")
    } else if qmethod.contains("nvfp4")
        || qcfg_text.contains("nvfp4")
        || qcfg_text.contains("modelopt")
        || hint_lower.contains("nvfp4")
    {
        "NVFP4".to_string()
    } else if qmethod == "fp8" || qcfg_text.contains("\"fp8\"") || hint_lower.contains("fp8") {
        "FP8".to_string()
    } else {
        "Safetensors".to_string()
    };

    let display_name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("model")
        .to_string();

    Some(ClassifiedModel {
        name: display_name,
        format,
        size_bytes: safetensors_bytes,
        is_draft: is_dflash,
    })
}

fn should_prune_child_dir(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        ".git"
            | ".hg"
            | ".svn"
            | "node_modules"
            | "target"
            | ".venv"
            | "venv"
            | "__pycache__"
            | ".cargo"
            | ".rustup"
            | ".npm"
            | ".pnpm-store"
            | ".gradle"
            | ".m2"
            | ".work"
            | ".trash"
            | "trash"
            | "$recycle.bin"
            | "system volume information"
            | "windows"
            | "program files"
            | "program files (x86)"
            | "appdata"
            | "library"
            | "applications"
            | "system"
            | "proc"
            | "sys"
            | "dev"
            | "run"
            | "tmp"
            | "snap"
            | ".local"
    )
}

pub fn scan_directory(root: &Path, max_depth: usize, source: LocalModelSource) -> Vec<LocalModelEntry> {
    if !root.exists() {
        return Vec::new();
    }
    if root.is_file() {
        if let Some(meta) = fs::metadata(root).ok()
            && let Some(c) = classify_gguf_file(root, meta.len(), false)
        {
            return vec![LocalModelEntry {
                name: c.name,
                path: clean_display_path(root),
                format: c.format,
                size_bytes: c.size_bytes,
                source,
                is_draft: c.is_draft,
            }];
        }
        return Vec::new();
    }

    let mut results = Vec::new();
    let mut visited_dirs: HashSet<PathBuf> = HashSet::new();
    let mut stack: Vec<(PathBuf, usize)> = vec![(root.to_path_buf(), 0)];
    let mut visited_count = 0usize;

    while let Some((dir, depth)) = stack.pop() {
        if visited_count >= MAX_SCAN_DIRS_VISITED {
            break;
        }
        let canon = canonical_or_self(&dir);
        if !visited_dirs.insert(canon) {
            continue;
        }
        visited_count += 1;

        if let Some(dir_model) = classify_checkpoint_dir(&dir) {
            results.push(LocalModelEntry {
                name: dir_model.name,
                path: clean_display_path(&dir),
                format: dir_model.format,
                size_bytes: dir_model.size_bytes,
                source,
                is_draft: dir_model.is_draft,
            });
            continue;
        }

        let Ok(read_dir) = fs::read_dir(&dir) else {
            continue;
        };
        let mut child_dirs = Vec::new();
        for item in read_dir.flatten() {
            let Ok(ft) = item.file_type() else {
                continue;
            };
            let item_path = item.path();
            if ft.is_file() || ft.is_symlink() {
                if let Ok(meta) = fs::metadata(&item_path)
                    && meta.is_file()
                    && let Some(c) = classify_gguf_file(&item_path, meta.len(), false)
                {
                    results.push(LocalModelEntry {
                        name: c.name,
                        path: clean_display_path(&item_path),
                        format: c.format,
                        size_bytes: c.size_bytes,
                        source,
                        is_draft: c.is_draft,
                    });
                }
            } else if ft.is_dir() && depth < max_depth {
                let child_name = item.file_name().to_string_lossy().into_owned();
                if !should_prune_child_dir(&child_name) {
                    child_dirs.push(item_path);
                }
            }
        }
        child_dirs.sort();
        for c in child_dirs.into_iter().rev() {
            stack.push((c, depth + 1));
        }
    }

    results.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));
    results
}

#[derive(Deserialize)]
struct OllamaManifest {
    #[serde(default)]
    layers: Vec<OllamaLayer>,
}

#[derive(Deserialize)]
struct OllamaLayer {
    #[serde(rename = "mediaType", default)]
    media_type: String,
    #[serde(default)]
    digest: String,
}

fn ollama_name_from_rel(rel: &Path) -> Option<String> {
    let segs: Vec<String> = rel
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect();
    if segs.len() < 2 {
        return None;
    }
    let tag = segs.last()?.clone();
    let model = &segs[segs.len() - 2];
    let prefix = &segs[..segs.len() - 2];
    let stripped = match prefix.first().map(String::as_str) {
        Some("registry.ollama.ai") => &prefix[1..],
        _ => prefix,
    };
    if stripped.is_empty() || stripped == ["library"] {
        Some(format!("{model}:{tag}"))
    } else {
        Some(format!("{}/{model}:{tag}", stripped.join("/")))
    }
}

pub fn discover_ollama_models_in(roots: &[PathBuf]) -> Vec<LocalModelEntry> {
    let mut out = Vec::new();
    for root in roots {
        let manifests_root = root.join("manifests");
        let blobs_root = root.join("blobs");
        if !manifests_root.is_dir() || !blobs_root.is_dir() {
            continue;
        }
        let mut stack = vec![(manifests_root.clone(), 0usize)];
        while let Some((dir, depth)) = stack.pop() {
            let Ok(rd) = fs::read_dir(&dir) else {
                continue;
            };
            for item in rd.flatten() {
                let Ok(ft) = item.file_type() else {
                    continue;
                };
                let p = item.path();
                if ft.is_dir() {
                    if depth < 5 {
                        stack.push((p, depth + 1));
                    }
                    continue;
                }
                if !ft.is_file() {
                    continue;
                }
                let Ok(meta) = item.metadata() else {
                    continue;
                };
                if meta.len() > MAX_OLLAMA_MANIFEST_BYTES {
                    continue;
                }
                let Ok(raw) = fs::read_to_string(&p) else {
                    continue;
                };
                let Ok(manifest) = serde_json::from_str::<OllamaManifest>(&raw) else {
                    continue;
                };
                let Some(layer) = manifest
                    .layers
                    .iter()
                    .find(|l| l.media_type == "application/vnd.ollama.image.model")
                else {
                    continue;
                };
                let Some(hex) = layer.digest.strip_prefix("sha256:") else {
                    continue;
                };
                if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                    continue;
                }
                let blob_path = blobs_root.join(format!("sha256-{hex}"));
                let Ok(blob_meta) = fs::metadata(&blob_path) else {
                    continue;
                };
                if !blob_meta.is_file() || !has_gguf_magic(&blob_path) {
                    continue;
                }
                let Ok(rel) = p.strip_prefix(&manifests_root) else {
                    continue;
                };
                let Some(name) = ollama_name_from_rel(rel) else {
                    continue;
                };
                out.push(LocalModelEntry {
                    name,
                    path: clean_display_path(&blob_path),
                    format: "GGUF".to_string(),
                    size_bytes: blob_meta.len(),
                    source: LocalModelSource::Ollama,
                    is_draft: false,
                });
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));
    out
}

pub fn discover_lmstudio_models_in(roots: &[PathBuf]) -> Vec<LocalModelEntry> {
    let mut out = Vec::new();
    for root in roots {
        if root.is_dir() {
            out.extend(scan_directory(root, 4, LocalModelSource::LmStudio));
        }
    }
    out
}

pub fn discover_hf_cache_models(cache_dir: &Path) -> Vec<LocalModelEntry> {
    let Ok(cached) = list_cached_models(cache_dir) else {
        return Vec::new();
    };
    let mut best_by_name: BTreeMap<String, (u8, LocalModelEntry)> = BTreeMap::new();
    for entry in cached {
        let mut classified =
            classify_checkpoint_dir_with_hint(&entry.snapshot_path, Some(&entry.repo_id));
        let mut chosen_path = entry.snapshot_path.clone();

        if classified.is_none()
            && let Ok(rd) = fs::read_dir(&entry.snapshot_path)
        {
            let mut ggufs: Vec<(PathBuf, ClassifiedModel)> = Vec::new();
            for item in rd.flatten() {
                let p = item.path();
                if let Ok(m) = fs::metadata(&p)
                    && m.is_file()
                    && let Some(c) = classify_gguf_file(&p, m.len(), false)
                {
                    ggufs.push((p, c));
                }
            }
            ggufs.sort_by(|a, b| a.0.cmp(&b.0));
            if let Some((first_p, first_c)) = ggufs.into_iter().next() {
                chosen_path = first_p;
                classified = Some(first_c);
            }
        }

        let Some(c) = classified else {
            continue;
        };
        let rev_rank: u8 = if entry.revision == "main" {
            2
        } else if entry.revision.len() < 40 {
            1
        } else {
            0
        };
        let name = if entry.revision == "main" || entry.revision.len() >= 40 {
            entry.repo_id.clone()
        } else {
            format!("{}:{}", entry.repo_id, entry.revision)
        };
        let candidate = LocalModelEntry {
            name: name.clone(),
            path: clean_display_path(&chosen_path),
            format: c.format,
            size_bytes: c.size_bytes.max(entry.total_bytes),
            source: LocalModelSource::HfCache,
            is_draft: c.is_draft,
        };
        match best_by_name.get(&name) {
            Some((cur_rank, cur_entry))
                if (*cur_rank, cur_entry.size_bytes) >= (rev_rank, candidate.size_bytes) => {}
            _ => {
                best_by_name.insert(name, (rev_rank, candidate));
            }
        }
    }
    best_by_name.into_values().map(|(_, e)| e).collect()
}

fn push_unique_dir(dirs: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !dirs.iter().any(|existing| existing == &candidate) {
        dirs.push(candidate);
    }
}

fn home_candidates(get_env: &impl Fn(&str) -> Option<String>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(h) = non_empty_env("HOME", get_env) {
        push_unique_dir(&mut out, PathBuf::from(h));
    }
    if let Some(u) = non_empty_env("USERPROFILE", get_env) {
        push_unique_dir(&mut out, PathBuf::from(u));
    }
    out
}

pub fn default_ollama_roots_with(get_env: &impl Fn(&str) -> Option<String>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(env_dir) = non_empty_env("OLLAMA_MODELS", get_env) {
        push_unique_dir(&mut out, PathBuf::from(expand_tilde_with(&env_dir, get_env)));
    }
    for home in home_candidates(get_env) {
        push_unique_dir(&mut out, home.join(".ollama").join("models"));
    }
    #[cfg(target_os = "linux")]
    push_unique_dir(&mut out, PathBuf::from("/usr/share/ollama/.ollama/models"));
    out
}

pub fn default_lmstudio_roots_with(get_env: &impl Fn(&str) -> Option<String>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(env_dir) = non_empty_env("LMSTUDIO_MODELS", get_env) {
        push_unique_dir(&mut out, PathBuf::from(expand_tilde_with(&env_dir, get_env)));
    }
    for home in home_candidates(get_env) {
        push_unique_dir(&mut out, home.join(".lmstudio").join("models"));
        push_unique_dir(&mut out, home.join(".cache").join("lm-studio").join("models"));
    }
    out
}

pub fn default_scan_roots_with(get_env: &impl Fn(&str) -> Option<String>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for home in home_candidates(get_env) {
        for sub in ["Models", "models", "Downloads", "Documents"] {
            let candidate = home.join(sub);
            if candidate.is_dir() {
                push_unique_dir(&mut out, candidate);
            }
        }
    }
    out
}

fn env_search_dirs_with(get_env: &impl Fn(&str) -> Option<String>) -> Vec<PathBuf> {
    let Some(raw) = non_empty_env("DANLU_MODELS_DIR", get_env) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for p in std::env::split_paths(&raw) {
        let s = p.to_string_lossy();
        if !s.trim().is_empty() {
            push_unique_dir(&mut out, PathBuf::from(expand_tilde_with(&s, get_env)));
        }
    }
    out
}

pub fn discover_local_models() -> Vec<LocalModelEntry> {
    let reg_path = default_registry_path();
    let hf_cache = resolve_hf_cache_dir_with(env_var_lookup);
    let ollama_roots = default_ollama_roots_with(&env_var_lookup);
    let lmstudio_roots = default_lmstudio_roots_with(&env_var_lookup);
    let env_dirs = env_search_dirs_with(&env_var_lookup);
    discover_local_models_with(&reg_path, &env_dirs, &ollama_roots, &lmstudio_roots, &hf_cache)
}

pub fn discover_local_models_with(
    reg_path: &Path,
    env_dirs: &[PathBuf],
    ollama_roots: &[PathBuf],
    lmstudio_roots: &[PathBuf],
    hf_cache: &Path,
) -> Vec<LocalModelEntry> {
    let reg = load_registry(reg_path).unwrap_or_default();
    let mut entries = Vec::new();
    let mut seen_paths: HashSet<PathBuf> = HashSet::new();

    let mut push_dedup = |entry: LocalModelEntry| {
        let key = canonical_or_self(&entry.path);
        if seen_paths.insert(key) {
            entries.push(entry);
        }
    };

    for (alias, path) in &reg.aliases {
        if let Some(c) = classify_model_path(path) {
            push_dedup(LocalModelEntry {
                name: alias.clone(),
                path: clean_display_path(path),
                format: c.format,
                size_bytes: c.size_bytes,
                source: LocalModelSource::Alias,
                is_draft: c.is_draft,
            });
        }
    }

    for rem in &reg.remembered {
        if let Some(c) = classify_model_path(&rem.path) {
            push_dedup(LocalModelEntry {
                name: rem.name.clone(),
                path: clean_display_path(&rem.path),
                format: c.format,
                size_bytes: c.size_bytes,
                source: LocalModelSource::Remembered,
                is_draft: c.is_draft,
            });
        }
    }

    for dir in reg.search_dirs.iter().chain(env_dirs.iter()) {
        for item in scan_directory(dir, DEFAULT_SCAN_MAX_DEPTH, LocalModelSource::LocalDir) {
            push_dedup(item);
        }
    }

    for item in discover_ollama_models_in(ollama_roots) {
        push_dedup(item);
    }
    for item in discover_lmstudio_models_in(lmstudio_roots) {
        push_dedup(item);
    }
    for item in discover_hf_cache_models(hf_cache) {
        push_dedup(item);
    }

    entries
}

pub fn add_local_path(
    reg_path: &Path,
    input_path: &Path,
    alias: Option<&str>,
) -> Result<AddOutcome> {
    let expanded = PathBuf::from(expand_tilde(&input_path.to_string_lossy()));
    if !expanded.exists() {
        bail!("path does not exist: {}", expanded.display());
    }
    let resolved = canonical_or_self(&expanded);
    let mut reg = load_registry(reg_path)?;

    if let Some(classified) = classify_model_path(&resolved) {
        if let Some(raw_alias) = alias.map(str::trim).filter(|s| !s.is_empty()) {
            reg.aliases.insert(raw_alias.to_string(), resolved.clone());
            save_registry(reg_path, &reg)?;
            return Ok(AddOutcome::Aliased {
                alias: raw_alias.to_string(),
                entry: LocalModelEntry {
                    name: raw_alias.to_string(),
                    path: resolved,
                    format: classified.format,
                    size_bytes: classified.size_bytes,
                    source: LocalModelSource::Alias,
                    is_draft: classified.is_draft,
                },
                registry_path: reg_path.to_path_buf(),
            });
        }

        upsert_remembered(
            &mut reg,
            RememberedModel {
                name: classified.name.clone(),
                path: resolved.clone(),
                format: Some(classified.format.clone()),
            },
        );
        save_registry(reg_path, &reg)?;
        return Ok(AddOutcome::Remembered {
            entry: LocalModelEntry {
                name: classified.name,
                path: resolved,
                format: classified.format,
                size_bytes: classified.size_bytes,
                source: LocalModelSource::Remembered,
                is_draft: classified.is_draft,
            },
            registry_path: reg_path.to_path_buf(),
        });
    }

    if resolved.is_dir() {
        if alias.is_some() {
            bail!(
                "--as requires a single model file or checkpoint directory, not a container folder: {}",
                resolved.display()
            );
        }
        let discovered = scan_directory(&resolved, DEFAULT_SCAN_MAX_DEPTH, LocalModelSource::LocalDir);
        if !reg
            .search_dirs
            .iter()
            .any(|d| canonical_or_self(d) == resolved)
        {
            reg.search_dirs.push(resolved.clone());
            save_registry(reg_path, &reg)?;
        }
        return Ok(AddOutcome::AddedSearchDir {
            dir: resolved,
            discovered,
            registry_path: reg_path.to_path_buf(),
        });
    }

    bail!(
        "{} is neither a recognized GGUF/Safetensors/EXL3 checkpoint nor a directory",
        resolved.display()
    )
}

fn upsert_remembered(reg: &mut LocalModelRegistry, item: RememberedModel) {
    let target_key = canonical_or_self(&item.path);
    if let Some(existing) = reg
        .remembered
        .iter_mut()
        .find(|r| canonical_or_self(&r.path) == target_key)
    {
        *existing = item;
    } else {
        reg.remembered.push(item);
    }
}

pub fn scan_and_register(
    reg_path: &Path,
    dir: Option<&Path>,
    max_depth: usize,
    dry_run: bool,
) -> Result<ScanReport> {
    let hf_cache = resolve_hf_cache_dir_with(env_var_lookup);
    let ollama_roots = default_ollama_roots_with(&env_var_lookup);
    let lmstudio_roots = default_lmstudio_roots_with(&env_var_lookup);
    scan_and_register_with(
        reg_path,
        dir,
        max_depth,
        dry_run,
        &ollama_roots,
        &lmstudio_roots,
        &hf_cache,
    )
}

pub fn scan_and_register_with(
    reg_path: &Path,
    dir: Option<&Path>,
    max_depth: usize,
    dry_run: bool,
    ollama_roots: &[PathBuf],
    lmstudio_roots: &[PathBuf],
    hf_cache: &Path,
) -> Result<ScanReport> {
    let explicit_dir = match dir {
        Some(d) => {
            let expanded = PathBuf::from(expand_tilde(&d.to_string_lossy()));
            if !expanded.exists() {
                bail!("scan path does not exist: {}", expanded.display());
            }
            Some(canonical_or_self(&expanded))
        }
        None => None,
    };

    let roots = match explicit_dir {
        Some(ref d) => vec![d.clone()],
        None => default_scan_roots_with(&env_var_lookup),
    };

    let mut entries = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();
    for root in &roots {
        for item in scan_directory(root, max_depth, LocalModelSource::LocalDir) {
            if seen.insert(canonical_or_self(&item.path)) {
                entries.push(item);
            }
        }
    }

    let mut added_search_dir = None;
    let mut newly_remembered = 0usize;

    if !dry_run && !entries.is_empty() {
        let mut reg = load_registry(reg_path)?;
        let mut changed = false;

        if let Some(ref d) = explicit_dir {
            if d.is_dir() && classify_checkpoint_dir(d).is_none() {
                if !reg.search_dirs.iter().any(|existing| canonical_or_self(existing) == *d) {
                    reg.search_dirs.push(d.clone());
                    added_search_dir = Some(d.clone());
                    changed = true;
                }
            } else if let Some(first) = entries.first() {
                let before = reg.remembered.len();
                upsert_remembered(
                    &mut reg,
                    RememberedModel {
                        name: first.name.clone(),
                        path: first.path.clone(),
                        format: Some(first.format.clone()),
                    },
                );
                if reg.remembered.len() > before {
                    newly_remembered += 1;
                }
                changed = true;
            }
        } else {
            let existing = discover_local_models_with(
                reg_path,
                &env_search_dirs_with(&env_var_lookup),
                ollama_roots,
                lmstudio_roots,
                hf_cache,
            );
            let existing_keys: HashSet<PathBuf> =
                existing.iter().map(|e| canonical_or_self(&e.path)).collect();
            for item in &entries {
                let key = canonical_or_self(&item.path);
                if !existing_keys.contains(&key) {
                    upsert_remembered(
                        &mut reg,
                        RememberedModel {
                            name: item.name.clone(),
                            path: item.path.clone(),
                            format: Some(item.format.clone()),
                        },
                    );
                    newly_remembered += 1;
                    changed = true;
                }
            }
        }

        if changed {
            save_registry(reg_path, &reg)?;
        }
    }

    Ok(ScanReport {
        scanned_roots: roots,
        entries,
        added_search_dir,
        newly_remembered,
        registry_path: reg_path.to_path_buf(),
        dry_run,
    })
}

pub fn forget_local_entry(reg_path: &Path, target: &str) -> Result<Vec<String>> {
    let key = target.trim();
    if key.is_empty() {
        bail!("forget target cannot be empty");
    }
    let expanded_target = canonical_or_self(Path::new(&expand_tilde(key)));
    let mut reg = load_registry(reg_path)?;
    let mut removed = Vec::new();

    let matching_aliases: Vec<String> = reg
        .aliases
        .iter()
        .filter(|(alias, path)| {
            alias.eq_ignore_ascii_case(key) || canonical_or_self(path) == expanded_target
        })
        .map(|(alias, _)| alias.clone())
        .collect();
    for alias in matching_aliases {
        if let Some(path) = reg.aliases.remove(&alias) {
            removed.push(format!("alias {alias} ({})", path.display()));
        }
    }

    let prev_rem = std::mem::take(&mut reg.remembered);
    for item in prev_rem {
        if item.name.eq_ignore_ascii_case(key) || canonical_or_self(&item.path) == expanded_target {
            removed.push(format!("remembered {} ({})", item.name, item.path.display()));
        } else {
            reg.remembered.push(item);
        }
    }

    let prev_dirs = std::mem::take(&mut reg.search_dirs);
    for dir in prev_dirs {
        let norm = canonical_or_self(&dir);
        if dir.to_string_lossy().eq_ignore_ascii_case(key) || norm == expanded_target {
            removed.push(format!("search dir {}", dir.display()));
        } else {
            reg.search_dirs.push(dir);
        }
    }

    if removed.is_empty() {
        bail!("no remembered alias, model, or search directory matched {key:?}");
    }
    save_registry(reg_path, &reg)?;
    Ok(removed)
}

fn path_starts_with_canon(path: &Path, root: &Path) -> bool {
    let p = canonical_or_self(path);
    let r = canonical_or_self(root);
    p == r || p.starts_with(&r)
}

pub fn auto_remember_local_path(path: &Path) {
    #[cfg(unix)]
    if canonical_or_self(path).starts_with("/tmp") {
        return;
    }
    let hf_cache = resolve_hf_cache_dir_with(env_var_lookup);
    let ollama_roots = default_ollama_roots_with(&env_var_lookup);
    let lmstudio_roots = default_lmstudio_roots_with(&env_var_lookup);
    let reg_path = default_registry_path();
    let _res = auto_remember_local_path_with(
        path,
        &reg_path,
        &std::env::temp_dir(),
        &ollama_roots,
        &lmstudio_roots,
        &hf_cache,
    ); // ignore: auto-remember is best-effort and must never fail model execution
}

pub fn auto_remember_local_path_with(
    path: &Path,
    reg_path: &Path,
    temp_root: &Path,
    ollama_roots: &[PathBuf],
    lmstudio_roots: &[PathBuf],
    hf_cache: &Path,
) -> Result<bool> {
    if !path.exists() {
        return Ok(false);
    }
    let resolved = canonical_or_self(path);
    if path_starts_with_canon(&resolved, temp_root) {
        return Ok(false);
    }
    if path_starts_with_canon(&resolved, hf_cache)
        || ollama_roots.iter().any(|r| path_starts_with_canon(&resolved, r))
        || lmstudio_roots
            .iter()
            .any(|r| path_starts_with_canon(&resolved, r))
    {
        return Ok(false);
    }
    let Some(classified) = classify_model_path(&resolved) else {
        return Ok(false);
    };
    let mut reg = load_registry(reg_path).unwrap_or_default();
    if reg.aliases.values().any(|p| canonical_or_self(p) == resolved)
        || reg
            .remembered
            .iter()
            .any(|r| canonical_or_self(&r.path) == resolved)
        || reg
            .search_dirs
            .iter()
            .any(|d| path_starts_with_canon(&resolved, d))
    {
        return Ok(false);
    }
    upsert_remembered(
        &mut reg,
        RememberedModel {
            name: classified.name,
            path: resolved,
            format: Some(classified.format),
        },
    );
    save_registry(reg_path, &reg)?;
    Ok(true)
}

pub fn resolve_local_spec(spec: &str) -> Result<LocalResolution> {
    let entries = discover_local_models();
    resolve_local_spec_from_entries(spec, &entries, env_var_lookup)
}

pub fn resolve_local_spec_from_entries(
    spec: &str,
    entries: &[LocalModelEntry],
    get_env: impl Fn(&str) -> Option<String>,
) -> Result<LocalResolution> {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed.starts_with("synthetic") {
        return Ok(LocalResolution::Passthrough(trimmed.to_string()));
    }

    let expanded = expand_tilde_with(trimmed, &get_env);
    let direct_path = Path::new(&expanded);
    if direct_path.exists() {
        let display_name = classify_model_path(direct_path)
            .map(|c| c.name)
            .or_else(|| {
                direct_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(ToString::to_string)
            })
            .unwrap_or_else(|| trimmed.to_string());
        return Ok(LocalResolution::Local {
            path: direct_path.to_path_buf(),
            display_name,
        });
    }

    let needle = trimmed.to_ascii_lowercase();
    if let Some(exact) = entries.iter().find(|e| {
        e.source != LocalModelSource::HfCache && e.name.to_ascii_lowercase() == needle
    }) {
        return Ok(LocalResolution::Local {
            path: exact.path.clone(),
            display_name: exact.name.clone(),
        });
    }

    if parse_hf_spec(trimmed).is_some() {
        return Ok(LocalResolution::Passthrough(trimmed.to_string()));
    }

    let hf_short_matches: Vec<&LocalModelEntry> = entries
        .iter()
        .filter(|e| {
            if e.source != LocalModelSource::HfCache {
                return false;
            }
            let name_lower = e.name.to_ascii_lowercase();
            let repo_no_rev = name_lower.split(':').next().unwrap_or(&name_lower);
            let short = repo_no_rev.rsplit('/').next().unwrap_or(repo_no_rev);
            name_lower == needle || short == needle
        })
        .collect();
    if hf_short_matches.len() == 1 {
        let m = hf_short_matches[0];
        return Ok(LocalResolution::Local {
            path: m.path.clone(),
            display_name: m.name.clone(),
        });
    } else if hf_short_matches.len() > 1 {
        return Err(ambiguous_local_error(trimmed, &hf_short_matches));
    }

    let prefix_matches: Vec<&LocalModelEntry> = entries
        .iter()
        .filter(|e| {
            !e.is_draft && e.name.to_ascii_lowercase().starts_with(&needle)
        })
        .collect();
    if prefix_matches.len() == 1 {
        let m = prefix_matches[0];
        return Ok(LocalResolution::Local {
            path: m.path.clone(),
            display_name: m.name.clone(),
        });
    } else if prefix_matches.len() > 1 {
        return Err(ambiguous_local_error(trimmed, &prefix_matches));
    }

    let substr_matches: Vec<&LocalModelEntry> = entries
        .iter()
        .filter(|e| !e.is_draft && e.name.to_ascii_lowercase().contains(&needle))
        .collect();
    if substr_matches.len() == 1 {
        let m = substr_matches[0];
        return Ok(LocalResolution::Local {
            path: m.path.clone(),
            display_name: m.name.clone(),
        });
    } else if substr_matches.len() > 1 {
        return Err(ambiguous_local_error(trimmed, &substr_matches));
    }

    Ok(LocalResolution::Passthrough(trimmed.to_string()))
}

fn ambiguous_local_error(spec: &str, matches: &[&LocalModelEntry]) -> anyhow::Error {
    let preview: Vec<String> = matches
        .iter()
        .take(5)
        .map(|m| format!("{} ({})", m.name, m.source.tag()))
        .collect();
    let extra = if matches.len() > 5 {
        format!(", +{} more", matches.len() - 5)
    } else {
        String::new()
    };
    anyhow::anyhow!(
        "ambiguous local model {spec:?}: matches {}{extra}; run 'danlu ls' to pick a name",
        preview.join(", ")
    )
}

fn compact_home_path(raw: &str) -> String {
    for var in ["HOME", "USERPROFILE"] {
        if let Ok(home) = std::env::var(var)
            && !home.is_empty()
            && let Some(rest) = raw.strip_prefix(&home)
        {
            return format!("~{rest}");
        }
    }
    raw.to_string()
}

fn truncate_end(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars || max_chars <= 3 {
        return s.to_string();
    }
    let keep = max_chars - 3;
    let prefix: String = s.chars().take(keep).collect();
    format!("{prefix}...")
}

fn truncate_middle(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars || max_chars <= 5 {
        return s.to_string();
    }
    let head = (max_chars - 3) / 2;
    let tail = max_chars - 3 - head;
    let left: String = s.chars().take(head).collect();
    let right: String = s.chars().skip(count - tail).collect();
    format!("{left}...{right}")
}

pub fn format_local_models_table(entries: &[LocalModelEntry]) -> String {
    if entries.is_empty() {
        return concat!(
            "No local models found.\n",
            "Try one of:\n",
            "  danlu models scan              # find GGUF / Safetensors / EXL3 folders in common dirs\n",
            "  danlu models add <path>        # remember a local checkpoint or folder\n",
            "  danlu pull <owner>/<repo>      # download from Hugging Face\n",
        )
        .to_string();
    }

    const MAX_NAME_W: usize = 36;
    const MAX_PATH_W: usize = 52;

    let names: Vec<String> = entries
        .iter()
        .map(|e| truncate_end(&e.name, MAX_NAME_W))
        .collect();
    let sizes: Vec<String> = entries.iter().map(|e| format_bytes(e.size_bytes)).collect();
    let paths: Vec<String> = entries
        .iter()
        .map(|e| truncate_middle(&compact_home_path(&e.path.display().to_string()), MAX_PATH_W))
        .collect();

    let mut w_name = "NAME".len();
    let mut w_fmt = "FORMAT".len();
    let mut w_size = "SIZE".len();
    let mut w_src = "SOURCE".len();
    let mut w_path = "PATH".len();

    for (((e, name), sz), p) in entries.iter().zip(&names).zip(&sizes).zip(&paths) {
        w_name = w_name.max(name.len());
        w_fmt = w_fmt.max(e.format.len());
        w_size = w_size.max(sz.len());
        w_src = w_src.max(e.source.tag().len());
        w_path = w_path.max(p.len());
    }

    let total_width = w_name + w_fmt + w_size + w_src + w_path + 8;
    let mut out = String::with_capacity((entries.len() + 3) * (total_width + 2));
    // ignore: fmt::Write for String is infallible
    let _ = writeln!(
        out,
        "{:<w_name$}  {:<w_fmt$}  {:>w_size$}  {:<w_src$}  {:<w_path$}",
        "NAME", "FORMAT", "SIZE", "SOURCE", "PATH"
    );
    // ignore: fmt::Write for String is infallible
    let _ = writeln!(out, "{}", "-".repeat(total_width));

    let mut total_bytes = 0u64;
    for (((e, name), sz), p) in entries.iter().zip(&names).zip(&sizes).zip(&paths) {
        total_bytes = total_bytes.saturating_add(e.size_bytes);
        // ignore: fmt::Write for String is infallible
        let _ = writeln!(
            out,
            "{:<w_name$}  {:<w_fmt$}  {:>w_size$}  {:<w_src$}  {:<w_path$}",
            name,
            e.format,
            sz,
            e.source.tag(),
            p
        );
    }
    // ignore: fmt::Write for String is infallible
    let _ = writeln!(
        out,
        "Total: {} local model(s), {}",
        entries.len(),
        format_bytes(total_bytes)
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    struct TempDirGuard(PathBuf);
    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let p = std::env::temp_dir().join(format!(
                "danlu_local_models_{label}_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0)
            ));
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0); // ignore: best-effort test temp cleanup
        }
    }

    fn write_gguf_stub(path: &Path, len: usize) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let mut f = File::create(path).unwrap();
        let mut buf = vec![0u8; len.max(8)];
        buf[..4].copy_from_slice(b"GGUF");
        f.write_all(&buf).unwrap();
    }

    #[test]
    fn scanner_detects_gguf_shards_safetensors_and_prunes_junk() {
        let tmp = TempDirGuard::new("scan");
        let root = &tmp.0;

        write_gguf_stub(&root.join("Qwen3-8B-Q4_K_M.gguf"), 64);
        write_gguf_stub(
            &root.join("DeepSeek-R1-Q4_K_M-00001-of-00002.gguf"),
            100,
        );
        write_gguf_stub(
            &root.join("DeepSeek-R1-Q4_K_M-00002-of-00002.gguf"),
            150,
        );
        write_gguf_stub(&root.join("mmproj-model-f16.gguf"), 64);
        write_gguf_stub(&root.join("model-dflash-Q8_0.gguf"), 64);
        write_gguf_stub(&root.join("partial.gguf.part"), 64);

        let exl3_dir = root.join("Qwen3.8-27B-exl3");
        fs::create_dir_all(&exl3_dir).unwrap();
        fs::write(
            exl3_dir.join("config.json"),
            r#"{"model_type":"qwen3","quantization_config":{"quant_method":"exl3"}}"#,
        )
        .unwrap();
        fs::write(exl3_dir.join("model.safetensors"), b"weights").unwrap();
        write_gguf_stub(&exl3_dir.join("nested_should_not_emit.gguf"), 64);

        write_gguf_stub(&root.join("node_modules/ignored.gguf"), 64);

        let found = scan_directory(root, DEFAULT_SCAN_MAX_DEPTH, LocalModelSource::LocalDir);
        let names: Vec<&str> = found.iter().map(|e| e.name.as_str()).collect();
        assert!(names.contains(&"Qwen3-8B-Q4_K_M"));
        assert!(names.contains(&"DeepSeek-R1-Q4_K_M"));
        assert!(names.contains(&"Qwen3.8-27B-exl3"));
        assert!(names.contains(&"model-dflash-Q8_0"));
        assert!(!names.iter().any(|n| n.contains("00002-of-00002")));
        assert!(!names.iter().any(|n| n.contains("mmproj")));
        assert!(!names.iter().any(|n| n.contains("ignored")));
        assert!(!names.iter().any(|n| n.contains("nested_should_not_emit")));

        let sharded = found.iter().find(|e| e.name == "DeepSeek-R1-Q4_K_M").unwrap();
        assert_eq!(sharded.size_bytes, 250);
        assert_eq!(sharded.format, "GGUF Q4_K_M");

        let exl3 = found.iter().find(|e| e.name == "Qwen3.8-27B-exl3").unwrap();
        assert_eq!(exl3.format, "EXL3");

        let df = found.iter().find(|e| e.name == "model-dflash-Q8_0").unwrap();
        assert!(df.is_draft);
        assert_eq!(df.format, "GGUF DFlash2");
    }

    #[test]
    fn discovers_ollama_and_resolves_aliases_and_ambiguity() {
        let tmp = TempDirGuard::new("ollama_alias");
        let ollama_root = tmp.0.join("ollama");
        let blob_hex = "abcdef0123456789";
        let blob_path = ollama_root.join("blobs").join(format!("sha256-{blob_hex}"));
        write_gguf_stub(&blob_path, 512);

        let manifest_path = ollama_root
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("qwen2.5")
            .join("7b");
        fs::create_dir_all(manifest_path.parent().unwrap()).unwrap();
        fs::write(
            &manifest_path,
            format!(
                r#"{{"layers":[{{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:{blob_hex}"}}]}}"#
            ),
        )
        .unwrap();

        let ollama_models = discover_ollama_models_in(&[ollama_root]);
        assert_eq!(ollama_models.len(), 1);
        assert_eq!(ollama_models[0].name, "qwen2.5:7b");
        assert_eq!(ollama_models[0].source, LocalModelSource::Ollama);

        let reg_path = tmp.0.join("models.toml");
        let direct_file = tmp.0.join("local/MyCoder-Q4_K_M.gguf");
        write_gguf_stub(&direct_file, 128);
        let dir_models = tmp.0.join("folder");
        write_gguf_stub(&dir_models.join("Gemma-4-26B.gguf"), 128);

        let added_alias = add_local_path(&reg_path, &direct_file, Some("coder")).unwrap();
        assert!(matches!(added_alias, AddOutcome::Aliased { .. }));
        let added_dir = add_local_path(&reg_path, &dir_models, None).unwrap();
        assert!(matches!(added_dir, AddOutcome::AddedSearchDir { .. }));

        let all = discover_local_models_with(
            &reg_path,
            &[],
            &[tmp.0.join("ollama")],
            &[],
            &tmp.0.join("hf_empty"),
        );

        let res_alias = resolve_local_spec_from_entries("coder", &all, |_| None).unwrap();
        assert!(matches!(res_alias, LocalResolution::Local { display_name, .. } if display_name == "coder"));

        let res_ollama = resolve_local_spec_from_entries("qwen2.5:7b", &all, |_| None).unwrap();
        assert!(matches!(res_ollama, LocalResolution::Local { display_name, .. } if display_name == "qwen2.5:7b"));

        let res_short = resolve_local_spec_from_entries("gemma-4", &all, |_| None).unwrap();
        assert!(matches!(res_short, LocalResolution::Local { display_name, .. } if display_name == "Gemma-4-26B"));

        let res_hf = resolve_local_spec_from_entries("Qwen/Qwen3-8B:Q4_K_M", &all, |_| None).unwrap();
        assert_eq!(res_hf, LocalResolution::Passthrough("Qwen/Qwen3-8B:Q4_K_M".into()));

        let forgotten = forget_local_entry(&reg_path, "coder").unwrap();
        assert_eq!(forgotten.len(), 1);
        assert!(direct_file.exists(), "forget must never delete files on disk");
    }

    #[test]
    fn ambiguous_short_name_and_tilde_and_registry_path() {
        let p = default_registry_path_with(|k| match k {
            "XDG_CONFIG_HOME" => Some("/tmp/xdg_cfg".into()),
            "APPDATA" => Some(r"C:\Users\alice\AppData\Roaming".into()),
            _ => None,
        });
        #[cfg(windows)]
        assert!(p.ends_with(Path::new("danlu").join("models.toml")));
        #[cfg(not(windows))]
        assert_eq!(p, PathBuf::from("/tmp/xdg_cfg/danlu/models.toml"));

        let expanded = expand_tilde_with("~/Models/foo.gguf", &|k| match k {
            "HOME" => Some("/home/tester".into()),
            _ => None,
        });
        assert_eq!(
            Path::new(&expanded),
            Path::new("/home/tester").join("Models").join("foo.gguf")
        );

        let entries = vec![
            LocalModelEntry {
                name: "Qwen3-8B-Q4_K_M".into(),
                path: PathBuf::from("/a/q1.gguf"),
                format: "GGUF Q4_K_M".into(),
                size_bytes: 100,
                source: LocalModelSource::LocalDir,
                is_draft: false,
            },
            LocalModelEntry {
                name: "Qwen3-32B-Q4_K_M".into(),
                path: PathBuf::from("/b/q2.gguf"),
                format: "GGUF Q4_K_M".into(),
                size_bytes: 200,
                source: LocalModelSource::LocalDir,
                is_draft: false,
            },
        ];
        let err = resolve_local_spec_from_entries("Qwen3", &entries, |_| None).unwrap_err();
        assert!(err.to_string().contains("ambiguous local model"));
    }

    #[test]
    fn auto_remember_skips_temp_dir_and_remembers_non_temp_dir() {
        let tmp = TempDirGuard::new("auto_rem");
        let fake_temp = tmp.0.join("sys_tmp");
        let user_dir = tmp.0.join("user_models");
        let temp_model = fake_temp.join("ephemeral.gguf");
        let user_model = user_dir.join("RealLocal-Q4_K_M.gguf");
        write_gguf_stub(&temp_model, 64);
        write_gguf_stub(&user_model, 64);

        let reg_path = tmp.0.join("models.toml");
        let skipped = auto_remember_local_path_with(
            &temp_model,
            &reg_path,
            &fake_temp,
            &[],
            &[],
            &tmp.0.join("hf"),
        )
        .unwrap();
        assert!(!skipped);

        let kept = auto_remember_local_path_with(
            &user_model,
            &reg_path,
            &fake_temp,
            &[],
            &[],
            &tmp.0.join("hf"),
        )
        .unwrap();
        assert!(kept);
        let loaded = load_registry(&reg_path).unwrap();
        assert_eq!(loaded.remembered.len(), 1);
        assert_eq!(loaded.remembered[0].name, "RealLocal-Q4_K_M");
    }

    #[test]
    fn hf_cache_skips_metadata_only_dedups_snapshots_and_follows_symlinks() {
        let tmp = TempDirGuard::new("hf_filter");
        let cache = tmp.0.join("hub");

        // 1. Metadata-only cache (config + index.json, zero .safetensors files) -> skipped.
        let meta_snap = cache.join("models--Qwen--Qwen3.8-27B/snapshots/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
        fs::create_dir_all(&meta_snap).unwrap();
        fs::write(meta_snap.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
        fs::write(meta_snap.join("model.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();

        // 2. Non-LLM CTranslate2 cache (model.bin only) -> skipped.
        let whisper_snap = cache.join("models--Systran--faster-whisper-base/snapshots/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb");
        fs::create_dir_all(&whisper_snap).unwrap();
        fs::write(whisper_snap.join("config.json"), r#"{"model_type":"whisper"}"#).unwrap();
        fs::write(whisper_snap.join("model.bin"), vec![1u8; 256]).unwrap();

        // 3. Valid EXL3 repo with two commit snapshots (one pointed to by refs/main) -> deduped to 1 entry with EXL3 format.
        let exl3_repo = cache.join("models--org--Demo-exl3-4.0bpw");
        let old_sha = "1111111111111111111111111111111111111111";
        let main_sha = "2222222222222222222222222222222222222222";
        let old_snap = exl3_repo.join("snapshots").join(old_sha);
        let main_snap = exl3_repo.join("snapshots").join(main_sha);
        fs::create_dir_all(&old_snap).unwrap();
        fs::create_dir_all(&main_snap).unwrap();
        fs::create_dir_all(exl3_repo.join("refs")).unwrap();
        fs::write(exl3_repo.join("refs/main"), main_sha).unwrap();

        fs::write(old_snap.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
        fs::write(old_snap.join("model.safetensors"), vec![2u8; 1024]).unwrap();

        fs::write(main_snap.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
        let blobs = exl3_repo.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        let blob_file = blobs.join("deadbeef");
        fs::write(&blob_file, vec![3u8; 4096]).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&blob_file, main_snap.join("model.safetensors")).unwrap();
        #[cfg(not(unix))]
        fs::write(main_snap.join("model.safetensors"), vec![3u8; 4096]).unwrap();

        let found = discover_hf_cache_models(&cache);
        assert_eq!(found.len(), 1, "expected only the valid EXL3 repo, got {found:?}");
        assert_eq!(found[0].name, "org/Demo-exl3-4.0bpw");
        assert_eq!(found[0].format, "EXL3");
        assert!(found[0].size_bytes >= 4096, "expected real blob size, got {}", found[0].size_bytes);
        assert!(found[0].path.ends_with(main_sha), "expected refs/main snapshot to win");
    }

    #[test]
    fn scanner_accepts_mlx_and_skips_unsupported_exl2_awq_checkpoints() {
        let tmp = TempDirGuard::new("unsupported_quant");
        let root = &tmp.0;

        let mlx_cfg = root.join("Qwen3.8-27B-Uncensored-MLX-6bit");
        fs::create_dir_all(&mlx_cfg).unwrap();
        fs::write(
            mlx_cfg.join("config.json"),
            r#"{"model_type":"qwen3","quantization":{"group_size":64,"bits":6,"mode":"affine"}}"#,
        )
        .unwrap();
        fs::write(mlx_cfg.join("model.safetensors"), vec![1u8; 128]).unwrap();

        let exl2 = root.join("Llama-3-70B-bpw4-exl2");
        fs::create_dir_all(&exl2).unwrap();
        fs::write(exl2.join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
        fs::write(exl2.join("model.safetensors"), vec![1u8; 128]).unwrap();

        let awq = root.join("Llama-2-7B-AWQ");
        fs::create_dir_all(&awq).unwrap();
        fs::write(
            awq.join("config.json"),
            r#"{"model_type":"llama","quantization_config":{"quant_method":"awq"}}"#,
        )
        .unwrap();
        fs::write(awq.join("model.safetensors"), vec![1u8; 128]).unwrap();

        let valid = root.join("Qwen3-0.6B");
        fs::create_dir_all(&valid).unwrap();
        fs::write(valid.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
        fs::write(valid.join("model.safetensors"), vec![1u8; 256]).unwrap();

        let mut found = scan_directory(root, DEFAULT_SCAN_MAX_DEPTH, LocalModelSource::LmStudio);
        found.sort_by(|a, b| a.name.cmp(&b.name));
        let pairs: Vec<(&str, &str)> = found
            .iter()
            .map(|e| (e.name.as_str(), e.format.as_str()))
            .collect();
        assert_eq!(
            pairs,
            vec![
                ("Qwen3-0.6B", "Safetensors"),
                ("Qwen3.8-27B-Uncensored-MLX-6bit", "MLX 6-bit"),
            ]
        );
    }
}

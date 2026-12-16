use anyhow::{Context, Result};
use danlu_ir::vram::{CardClass, HostHardwareProfile};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

pub const AUTO_BUDGET_PREFIX: &str = "# danlu:auto-budget=";

fn env_non_empty(key: &str, get: &impl Fn(&str) -> Option<String>) -> Option<String> {
    get(key).filter(|s| !s.is_empty())
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DanluConfig {
    pub model: Option<String>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub idle_unload_sec: Option<u64>,
    pub max_concurrent_slots: Option<u32>,
    pub max_kv_tokens: Option<u64>,
    pub vram_budget_gb: Option<u64>,
    pub ws_idle_timeout_sec: Option<u64>,
    pub synthetic: Option<bool>,
    #[serde(default)]
    pub draft: Option<String>,
    #[serde(default)]
    pub offline: Option<bool>,
    #[serde(default)]
    pub refresh: Option<bool>,
    #[serde(default)]
    pub strict_vram: Option<bool>,
    #[serde(default)]
    pub no_loop_guard: Option<bool>,
    #[serde(default)]
    pub thinking_budget: Option<usize>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub cors: Option<bool>,
    #[serde(default)]
    pub cors_origins: Option<Vec<String>>,
    #[serde(default)]
    pub disk_cache_gb: Option<u64>,
    #[serde(default)]
    pub disk_cache_dir: Option<PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardClassDefaults {
    pub card_class: CardClass,
    pub host: String,
    pub port: u16,
    pub idle_unload_sec: u64,
    pub max_concurrent_slots: u32,
    pub max_kv_tokens: u64,
    pub vram_budget_gb: Option<u64>,
    pub ws_idle_timeout_sec: u64,
}

impl CardClassDefaults {
    pub fn for_hardware(hw: &HostHardwareProfile) -> Self {
        let card_class = hw
            .cards
            .first()
            .map(|c| c.card_class)
            .unwrap_or(CardClass::CpuOnly);
        let (max_concurrent_slots, max_kv_tokens, idle_unload_sec, vram_budget_gb) =
            match card_class {
                CardClass::CpuOnly => (4, 8_192, 0, None),
                CardClass::Rtx12Gb => (4, 16_384, 300, Some(10)),
                CardClass::Rtx16Gb => (8, 32_768, 300, Some(14)),
                CardClass::Rtx24Gb => (8, 65_536, 600, Some(22)),
                CardClass::Rtx5090_32Gb => (16, 131_072, 600, Some(30)),
                CardClass::RtxPro6000_96Gb => (32, 262_144, 0, Some(92)),
            };
        Self {
            card_class,
            host: "127.0.0.1".to_string(),
            port: 8080,
            idle_unload_sec,
            max_concurrent_slots,
            max_kv_tokens,
            vram_budget_gb,
            ws_idle_timeout_sec: 300,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ServeOverrides {
    pub model: Option<String>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub idle_unload_sec: Option<u64>,
    pub synthetic: Option<bool>,
    pub draft: Option<String>,
    pub offline: Option<bool>,
    pub refresh: Option<bool>,
    pub strict_vram: Option<bool>,
    pub no_loop_guard: Option<bool>,
    pub thinking_budget: Option<usize>,
    pub api_key: Option<String>,
    pub cors: Option<bool>,
    pub cors_origins: Option<Vec<String>>,
    pub disk_cache_gb: Option<u64>,
    pub disk_cache_dir: Option<PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedConfig {
    pub model: Option<String>,
    pub host: String,
    pub port: u16,
    pub idle_unload_sec: u64,
    pub max_concurrent_slots: u32,
    pub max_kv_tokens: u64,
    pub vram_budget_gb: Option<u64>,
    pub ws_idle_timeout_sec: u64,
    pub synthetic: bool,
    pub card_class: CardClass,
    pub auto_budget_bytes: Option<u64>,
    pub toml_loaded: bool,
    pub draft: Option<String>,
    pub offline: bool,
    pub refresh: bool,
    pub strict_vram: bool,
    pub no_loop_guard: bool,
    pub thinking_budget: Option<usize>,
    pub api_key: Option<String>,
    pub cors: bool,
    pub cors_origins: Vec<String>,
    pub disk_cache_gb: u64,
    pub disk_cache_dir: Option<PathBuf>,
}

pub fn parse_auto_budget_comment(raw: &str) -> Option<u64> {
    for line in raw.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(AUTO_BUDGET_PREFIX)
            && let Ok(val) = rest.trim().parse::<u64>()
        {
            return Some(val);
        }
    }
    None
}

pub fn render_toml_with_auto_budget(cfg: &DanluConfig, budget_bytes: u64) -> Result<String> {
    let body = toml::to_string_pretty(cfg).context("serialize DanluConfig to TOML")?;
    let mut out = String::with_capacity(body.len() + 64);
    writeln!(out, "{AUTO_BUDGET_PREFIX}{budget_bytes}")?;
    out.push_str(&body);
    Ok(out)
}

pub fn load_toml_config(path: &Path) -> Result<(DanluConfig, Option<u64>)> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("read config file {}", path.display()))?;
    let budget = parse_auto_budget_comment(&raw);
    let parsed: DanluConfig =
        toml::from_str(&raw).with_context(|| format!("parse TOML {}", path.display()))?;
    Ok((parsed, budget))
}

pub fn resolve_config_layered(
    toml_cfg: Option<&DanluConfig>,
    auto_budget_bytes: Option<u64>,
    env_layer: &ServeOverrides,
    cli_layer: &ServeOverrides,
    hw: &HostHardwareProfile,
) -> ResolvedConfig {
    let defaults = CardClassDefaults::for_hardware(hw);
    let file_cfg = toml_cfg.cloned().unwrap_or_default();

    let model = cli_layer
        .model
        .clone()
        .or_else(|| env_layer.model.clone())
        .or(file_cfg.model);
    let host = cli_layer
        .host
        .clone()
        .or_else(|| env_layer.host.clone())
        .or(file_cfg.host)
        .unwrap_or(defaults.host);
    let port = cli_layer
        .port
        .or(env_layer.port)
        .or(file_cfg.port)
        .unwrap_or(defaults.port);
    let idle_unload_sec = cli_layer
        .idle_unload_sec
        .or(env_layer.idle_unload_sec)
        .or(file_cfg.idle_unload_sec)
        .unwrap_or(defaults.idle_unload_sec);
    let synthetic = cli_layer
        .synthetic
        .or(env_layer.synthetic)
        .or(file_cfg.synthetic)
        .unwrap_or(false);
    let draft = cli_layer
        .draft
        .clone()
        .or_else(|| env_layer.draft.clone())
        .or(file_cfg.draft);
    let offline = cli_layer
        .offline
        .or(env_layer.offline)
        .or(file_cfg.offline)
        .unwrap_or(false);
    let refresh = cli_layer
        .refresh
        .or(env_layer.refresh)
        .or(file_cfg.refresh)
        .unwrap_or(false);
    let strict_vram = cli_layer
        .strict_vram
        .or(env_layer.strict_vram)
        .or(file_cfg.strict_vram)
        .unwrap_or(false);
    let no_loop_guard = cli_layer
        .no_loop_guard
        .or(env_layer.no_loop_guard)
        .or(file_cfg.no_loop_guard)
        .unwrap_or(false);
    let thinking_budget = cli_layer
        .thinking_budget
        .or(env_layer.thinking_budget)
        .or(file_cfg.thinking_budget);
    let api_key = cli_layer
        .api_key
        .clone()
        .or_else(|| env_layer.api_key.clone())
        .or(file_cfg.api_key)
        .filter(|s| !s.is_empty());
    let cors_origins = cli_layer
        .cors_origins
        .clone()
        .or_else(|| env_layer.cors_origins.clone())
        .or(file_cfg.cors_origins)
        .unwrap_or_default();
    let cors = cli_layer
        .cors
        .or(env_layer.cors)
        .or(file_cfg.cors)
        .unwrap_or(!cors_origins.is_empty());

    let disk_cache_gb = cli_layer
        .disk_cache_gb
        .or(env_layer.disk_cache_gb)
        .or(file_cfg.disk_cache_gb)
        .unwrap_or(0);
    let disk_cache_dir = cli_layer
        .disk_cache_dir
        .clone()
        .or_else(|| env_layer.disk_cache_dir.clone())
        .or(file_cfg.disk_cache_dir);

    ResolvedConfig {
        model,
        host,
        port,
        idle_unload_sec,
        max_concurrent_slots: file_cfg
            .max_concurrent_slots
            .unwrap_or(defaults.max_concurrent_slots),
        max_kv_tokens: file_cfg.max_kv_tokens.unwrap_or(defaults.max_kv_tokens),
        vram_budget_gb: file_cfg.vram_budget_gb.or(defaults.vram_budget_gb),
        ws_idle_timeout_sec: file_cfg
            .ws_idle_timeout_sec
            .unwrap_or(defaults.ws_idle_timeout_sec),
        synthetic,
        card_class: defaults.card_class,
        auto_budget_bytes,
        toml_loaded: toml_cfg.is_some(),
        draft,
        offline,
        refresh,
        strict_vram,
        no_loop_guard,
        thinking_budget,
        api_key,
        cors,
        cors_origins,
        disk_cache_gb,
        disk_cache_dir,
    }
}

fn default_config_path_in(base: &Path) -> std::path::PathBuf {
    base.join("danlu.toml")
}

fn user_config_path() -> Option<std::path::PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg).join("danlu").join("danlu.toml"));
    }
    if let Some(appdata) = std::env::var_os("APPDATA").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(appdata).join("danlu").join("danlu.toml"));
    }
    for var in ["HOME", "USERPROFILE"] {
        if let Some(home) = std::env::var_os(var).filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(home).join(".config").join("danlu").join("danlu.toml"));
        }
    }
    None
}

fn serve_overrides_from_env_with(get: impl Fn(&str) -> Option<String>) -> ServeOverrides {
    let env_origins = env_non_empty("DANLU_CORS_ORIGINS", &get)
        .map(|raw| {
            raw.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
        })
        .filter(|v| !v.is_empty());

    ServeOverrides {
        model: env_non_empty("DANLU_MODEL", &get),
        host: env_non_empty("DANLU_HOST", &get),
        port: env_non_empty("DANLU_PORT", &get).and_then(|v| v.parse::<u16>().ok()),
        idle_unload_sec: env_non_empty("DANLU_IDLE_UNLOAD_SEC", &get)
            .and_then(|v| v.parse::<u64>().ok()),
        synthetic: env_non_empty("DANLU_SYNTHETIC", &get).and_then(|v| parse_env_bool(&v)),
        draft: env_non_empty("DANLU_DRAFT", &get),
        offline: env_non_empty("DANLU_OFFLINE", &get).and_then(|v| parse_env_bool(&v)),
        refresh: env_non_empty("DANLU_REFRESH", &get).and_then(|v| parse_env_bool(&v)),
        strict_vram: env_non_empty("DANLU_STRICT_VRAM", &get).and_then(|v| parse_env_bool(&v)),
        no_loop_guard: env_non_empty("DANLU_NO_LOOP_GUARD", &get)
            .and_then(|v| parse_env_bool(&v)),
        thinking_budget: env_non_empty("DANLU_THINKING_BUDGET", &get)
            .and_then(|v| v.parse::<usize>().ok()),
        api_key: env_non_empty("DANLU_API_KEY", &get),
        cors: env_non_empty("DANLU_CORS", &get).and_then(|v| parse_env_bool(&v)),
        cors_origins: env_origins,
        disk_cache_gb: env_non_empty("DANLU_DISK_CACHE_GB", &get)
            .and_then(|v| v.parse::<u64>().ok()),
        disk_cache_dir: env_non_empty("DANLU_DISK_CACHE_DIR", &get).map(PathBuf::from),
    }
}

pub fn load_and_resolve_config(
    explicit_path: Option<&Path>,
    cli_layer: &ServeOverrides,
    hw: &HostHardwareProfile,
) -> Result<ResolvedConfig> {
    let candidate = explicit_path
        .map(|p| (p.to_path_buf(), true))
        .or_else(|| {
            std::env::var_os("DANLU_CONFIG")
                .filter(|v| !v.is_empty())
                .map(|p| (p.into(), true))
        })
        .unwrap_or_else(|| {
            let local = default_config_path_in(Path::new("."));
            if local.exists() {
                (local, false)
            } else if let Some(user_cfg) = user_config_path().filter(|p| p.exists()) {
                (user_cfg, false)
            } else {
                (local, false)
            }
        });

    let (toml_cfg, auto_budget) = if candidate.0.exists() {
        let (cfg, budget) = load_toml_config(&candidate.0)?;
        (Some(cfg), budget)
    } else if candidate.1 {
        anyhow::bail!("config file not found: {}", candidate.0.display());
    } else {
        (None, None)
    };

    let env_layer = serve_overrides_from_env_with(|k| std::env::var(k).ok());

    Ok(resolve_config_layered(
        toml_cfg.as_ref(),
        auto_budget,
        &env_layer,
        cli_layer,
        hw,
    ))
}

fn parse_env_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn danlu_env_vars_override_config() {
        let mut map = HashMap::new();
        map.insert("DANLU_HOST", "127.0.0.2");
        map.insert("DANLU_PORT", "9090");
        map.insert("DANLU_API_KEY", "test-secret");
        map.insert("DANLU_CORS", "true");
        let ov = serve_overrides_from_env_with(|k| map.get(k).map(|v| (*v).to_string()));
        assert_eq!(ov.host.as_deref(), Some("127.0.0.2"));
        assert_eq!(ov.port, Some(9090));
        assert_eq!(ov.api_key.as_deref(), Some("test-secret"));
        assert_eq!(ov.cors, Some(true));
    }

    #[test]
    fn danlu_auto_budget_and_toml_discovery() {
        let dir = std::env::temp_dir().join(format!("danlu_cfg_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir); // ignore: clean stale temp dir.
        fs::create_dir_all(&dir).unwrap();

        let danlu_toml = dir.join("danlu.toml");
        assert_eq!(default_config_path_in(&dir), danlu_toml);
        let seed_cfg = DanluConfig {
            port: Some(8181),
            ..Default::default()
        };
        let rendered = render_toml_with_auto_budget(&seed_cfg, 8192).unwrap();
        assert!(rendered.starts_with("# danlu:auto-budget=8192\n"));
        fs::write(&danlu_toml, rendered).unwrap();
        let (cfg, budget) = load_toml_config(&danlu_toml).unwrap();
        assert_eq!(cfg.port, Some(8181));
        assert_eq!(budget, Some(8192));

        let _ = fs::remove_dir_all(&dir); // ignore: cleanup temp directory.
    }

    #[test]
    fn disk_cache_config_precedence_and_env() {
        use danlu_ir::vram::{HardwareProbe, SyntheticHardwareProbe};
        let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
            .probe()
            .unwrap();
        let defaults = resolve_config_layered(
            None,
            None,
            &ServeOverrides::default(),
            &ServeOverrides::default(),
            &hw,
        );
        assert_eq!(defaults.disk_cache_gb, 0);
        assert_eq!(defaults.disk_cache_dir, None);

        let toml_cfg = DanluConfig {
            disk_cache_gb: Some(8),
            disk_cache_dir: Some(PathBuf::from("/tmp/toml-kv")),
            ..Default::default()
        };
        let mut map = HashMap::new();
        map.insert("DANLU_DISK_CACHE_GB", "16");
        map.insert("DANLU_DISK_CACHE_DIR", "/tmp/env-kv");
        let env_layer = serve_overrides_from_env_with(|k| map.get(k).map(|v| (*v).to_string()));
        let env_wins =
            resolve_config_layered(Some(&toml_cfg), None, &env_layer, &ServeOverrides::default(), &hw);
        assert_eq!(env_wins.disk_cache_gb, 16);
        assert_eq!(env_wins.disk_cache_dir, Some(PathBuf::from("/tmp/env-kv")));

        let cli_layer = ServeOverrides {
            disk_cache_gb: Some(32),
            disk_cache_dir: Some(PathBuf::from("/tmp/cli-kv")),
            ..Default::default()
        };
        let cli_wins =
            resolve_config_layered(Some(&toml_cfg), None, &env_layer, &cli_layer, &hw);
        assert_eq!(cli_wins.disk_cache_gb, 32);
        assert_eq!(cli_wins.disk_cache_dir, Some(PathBuf::from("/tmp/cli-kv")));
    }
}

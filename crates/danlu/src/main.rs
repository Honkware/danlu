use anyhow::Result;
use danlu::commands::{
    CliBackend, CliModelOptions, CliUnifiedQuant, bench_cmd, cache_list_cmd, cache_rm_cmd,
    chat_cmd, doctor_cmd, kernel_check_cmd, models_add_cmd, models_forget_cmd, models_ls_cmd,
    models_scan_cmd, parity_cmd, parse_ser_spec, pick_chat_model_interactive, probe_hardware,
    ps_cmd, pull_cmd, resolve_cli_model_target_and_id, run_once, tune_cmd,
};
use danlu::config::{ServeOverrides, load_and_resolve_config};
use danlu::eval_cli::{EvalSuite, eval_cmd};
use danlu::lifecycle::{LiveModelLoader, ModelPool, ModelSupervisor, ModelTarget};
use danlu::pull::ResolveHfOptions;
use danlu::qwen4_cli::{CliSpecMode, Qwen4CliArgs};
use danlu::server::{AppState, ServerConfig, serve_listener};
use danlu::top_ui::top_cmd;
use danlu_ir::model::ArchitectureKind;
use danlu_runtime::UnifiedOptions;
use clap::{CommandFactory, Parser, Subcommand};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(
    name = "danlu",
    version,
    about = "danlu: fast local LLM inference and serving in Rust",
    after_help = "Examples:\n  danlu doctor                              Probe GPUs, RAM, and runtime backends\n  danlu ls                                  List local and cached models\n  danlu pull org/repo-GGUF:Q4_K_M           Download a quantized model\n  danlu run org/repo-GGUF -p \"Hello\"        Stream a one-shot completion (or pipe stdin)\n  danlu chat                                Pick a model and start interactive chat\n  danlu serve org/repo-GGUF --port 8080     Start OpenAI / Anthropic / Ollama API server\n  danlu ps                                  Show models loaded on a running server\n  danlu top                                 Open live terminal monitor for a server"
)]
struct Cli {
    /// Hub mirror (cn, hf, or custom base URL)
    #[arg(long, global = true, value_name = "MIRROR")]
    mirror: Option<String>,
    /// Enable verbose info-level logs on stderr
    #[arg(short = 'v', long, global = true)]
    verbose: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum CacheCommand {
    /// List cached models and artifacts
    List {
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Remove a cached model repository
    Rm {
        /// Repository ID or cache target to remove
        target: String,
    },
}

#[derive(Subcommand)]
enum ModelsCommand {
    /// List discovered and remembered local models (alias: `danlu ls`)
    Ls {
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Remember a local model file, checkpoint directory, or folder of models
    Add {
        /// Path to a GGUF file, checkpoint directory, or folder containing models
        path: PathBuf,
        /// Optional short alias name for a single model (e.g. --as fast)
        #[arg(long = "as")]
        alias: Option<String>,
    },
    /// Scan common folders (or DIR) for GGUF / Safetensors / EXL3 checkpoints
    Scan {
        /// Directory to scan (defaults to ~/Models, ~/models, ~/Downloads, ~/Documents)
        dir: Option<PathBuf>,
        /// Show discovered models without updating ~/.config/danlu/models.toml
        #[arg(long)]
        dry_run: bool,
        /// Maximum subdirectory depth to descend
        #[arg(long, default_value_t = 6)]
        max_depth: usize,
    },
    /// Forget a remembered model, alias, or search directory (never deletes files on disk)
    Forget {
        /// Model name, alias, or path to forget
        target: String,
    },
}

#[derive(Subcommand)]
enum Command {
    /// Generate a completion or chat response for a single prompt
    Run {
        /// Local path, alias, Hugging Face repo (org/repo), or ms:// ModelScope repo
        model: String,
        /// Input prompt text (reads from piped stdin when omitted)
        #[arg(short = 'p', long, help_heading = "Generation")]
        prompt: Option<String>,
        /// Maximum number of tokens to generate
        #[arg(short = 'n', long, default_value_t = 128, help_heading = "Generation")]
        max_tokens: u32,
        /// Sampling temperature (0.0 for greedy decoding)
        #[arg(long, alias = "temp", default_value_t = 0.0, help_heading = "Sampling")]
        temperature: f32,
        /// JSON Schema string or file path for constrained output
        #[arg(long, help_heading = "Generation")]
        schema: Option<String>,
        /// Disable automatic chat template formatting
        #[arg(long, help_heading = "Generation")]
        raw: bool,
        /// Companion draft model for speculative decoding
        #[arg(long, help_heading = "Speculative Decoding")]
        draft: Option<String>,
        /// Use locally cached model files only
        #[arg(long, help_heading = "Download & Cache")]
        offline: bool,
        /// Re-validate and refresh cached model files from remote
        #[arg(long, help_heading = "Download & Cache")]
        refresh: bool,
        /// Enforce strict memory limits during weight loading
        #[arg(long, help_heading = "Hardware & Context")]
        strict_vram: bool,
        /// Disable repetition loop detection guard
        #[arg(long, help_heading = "Generation")]
        no_loop_guard: bool,
        /// Disable speculative decoding
        #[arg(long, help_heading = "Speculative Decoding")]
        no_spec: bool,
        /// Maximum reasoning token budget
        #[arg(long, help_heading = "Generation")]
        thinking_budget: Option<usize>,
        #[arg(long, hide = true)]
        synthetic: bool,
        #[arg(long, hide = true)]
        suffix_corpus: Option<PathBuf>,
        #[arg(long, hide = true)]
        ctx_checkpoints: bool,
        #[arg(long, value_parser = parse_ser_spec, hide = true)]
        ser: Option<(usize, f32)>,
        /// Execution backend
        #[arg(long, value_enum, default_value_t = CliBackend::Auto, help_heading = "Hardware & Context")]
        backend: CliBackend,
        /// Target weight quantization format
        #[arg(long, value_enum, default_value_t = CliUnifiedQuant::Auto, help_heading = "Hardware & Context")]
        quant: CliUnifiedQuant,
        /// Maximum concurrent KV cache slots
        #[arg(long, default_value_t = 1, help_heading = "Hardware & Context")]
        max_slots: usize,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    /// Start an interactive multi-turn chat session in the terminal
    Chat {
        /// Local path, alias, Hugging Face repo (org/repo), or ms:// ModelScope repo
        model: Option<String>,
        /// System prompt prepended to the conversation
        #[arg(long, help_heading = "Generation")]
        system: Option<String>,
        /// Maximum number of tokens per turn
        #[arg(short = 'n', long, default_value_t = 2048, help_heading = "Generation")]
        max_tokens: u32,
        /// Sampling temperature (0.0 for greedy decoding)
        #[arg(long, alias = "temp", default_value_t = 0.6, help_heading = "Sampling")]
        temperature: f32,
        /// Disable thinking mode for reasoning models
        #[arg(long, help_heading = "Generation")]
        no_thinking: bool,
        /// Companion draft model for speculative decoding
        #[arg(long, help_heading = "Speculative Decoding")]
        draft: Option<String>,
        /// Use locally cached model files only
        #[arg(long, help_heading = "Download & Cache")]
        offline: bool,
        /// Re-validate and refresh cached model files from remote
        #[arg(long, help_heading = "Download & Cache")]
        refresh: bool,
        /// Enforce strict memory limits during weight loading
        #[arg(long, help_heading = "Hardware & Context")]
        strict_vram: bool,
        /// Disable repetition loop detection guard
        #[arg(long, help_heading = "Generation")]
        no_loop_guard: bool,
        /// Disable speculative decoding
        #[arg(long, help_heading = "Speculative Decoding")]
        no_spec: bool,
        /// Maximum reasoning token budget
        #[arg(long, help_heading = "Generation")]
        thinking_budget: Option<usize>,
        #[arg(long, hide = true)]
        synthetic: bool,
        #[arg(long, hide = true)]
        suffix_corpus: Option<PathBuf>,
        #[arg(long, hide = true)]
        ctx_checkpoints: bool,
        #[arg(long, value_parser = parse_ser_spec, hide = true)]
        ser: Option<(usize, f32)>,
        /// Execution backend
        #[arg(long, value_enum, default_value_t = CliBackend::Auto, help_heading = "Hardware & Context")]
        backend: CliBackend,
        /// Target weight quantization format
        #[arg(long, value_enum, default_value_t = CliUnifiedQuant::Auto, help_heading = "Hardware & Context")]
        quant: CliUnifiedQuant,
        /// Maximum concurrent KV cache slots
        #[arg(long, default_value_t = 1, help_heading = "Hardware & Context")]
        max_slots: usize,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    /// Run the OpenAI, Anthropic, Ollama, and WebSocket inference server
    Serve {
        /// Initial model to load on startup
        model: Option<String>,
        /// Bind IP address or hostname
        #[arg(long, env = "DANLU_HOST", help_heading = "Server")]
        host: Option<String>,
        /// TCP port to listen on
        #[arg(long, env = "DANLU_PORT", help_heading = "Server")]
        port: Option<u16>,
        /// Unload idle models after this many seconds (0 disables)
        #[arg(long, env = "DANLU_IDLE_UNLOAD_SEC", help_heading = "Server")]
        idle_unload_sec: Option<u64>,
        /// Path to danlu.toml configuration file
        #[arg(long, env = "DANLU_CONFIG", help_heading = "Server")]
        config: Option<PathBuf>,
        /// Companion draft model for speculative decoding
        #[arg(long, help_heading = "Speculative Decoding")]
        draft: Option<String>,
        /// Use locally cached model files only
        #[arg(long, help_heading = "Download & Cache")]
        offline: bool,
        /// Re-validate and refresh cached model files from remote
        #[arg(long, help_heading = "Download & Cache")]
        refresh: bool,
        /// Disk budget in GiB for spilled KV/GDN checkpoints (0 disables)
        #[arg(long, help_heading = "Download & Cache")]
        disk_cache_gb: Option<u64>,
        /// Directory for spilled KV/GDN context checkpoints
        #[arg(long, help_heading = "Download & Cache")]
        disk_cache_dir: Option<PathBuf>,
        /// Enforce strict memory limits during weight loading
        #[arg(long, help_heading = "Hardware & Context")]
        strict_vram: bool,
        /// Disable default repetition loop guard
        #[arg(long, help_heading = "Generation")]
        no_loop_guard: bool,
        /// Disable speculative decoding
        #[arg(long, help_heading = "Speculative Decoding")]
        no_spec: bool,
        /// Default reasoning token budget
        #[arg(long, help_heading = "Generation")]
        thinking_budget: Option<usize>,
        /// Bearer API key required for HTTP requests
        #[arg(long, env = "DANLU_API_KEY", help_heading = "Server")]
        api_key: Option<String>,
        /// Enable permissive CORS headers
        #[arg(long, help_heading = "Server")]
        cors: bool,
        /// Explicit allowed CORS origin (repeatable)
        #[arg(long = "cors-origin", help_heading = "Server")]
        cors_origin: Vec<String>,
        #[arg(long, hide = true)]
        synthetic: bool,
        /// Enable built-in web console routes
        #[arg(long, help_heading = "Server")]
        ui: bool,
        /// Maximum models retained concurrently in the pool
        #[arg(long, help_heading = "Server")]
        models_max: Option<usize>,
        /// Pin model in memory against LRU eviction (repeatable)
        #[arg(long = "pin-model", help_heading = "Server")]
        pin_models: Vec<String>,
        #[arg(long, hide = true)]
        suffix_corpus: Option<PathBuf>,
        #[arg(long, hide = true)]
        ctx_checkpoints: bool,
        #[arg(long, value_parser = parse_ser_spec, hide = true)]
        ser: Option<(usize, f32)>,
        /// Execution backend
        #[arg(long, value_enum, default_value_t = CliBackend::Auto, help_heading = "Hardware & Context")]
        backend: CliBackend,
        /// Target weight quantization format
        #[arg(long, value_enum, default_value_t = CliUnifiedQuant::Auto, help_heading = "Hardware & Context")]
        quant: CliUnifiedQuant,
        /// Maximum concurrent KV cache slots
        #[arg(long, default_value_t = 4, help_heading = "Hardware & Context")]
        max_slots: usize,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    /// Download model weights and tokenizers from Hugging Face or ModelScope
    Pull {
        /// Model spec (repo[:quant_or_branch], ms://org/repo, or full URL)
        spec: String,
        /// Explicit branch, tag, or commit revision
        #[arg(long)]
        revision: Option<String>,
        /// Download only specific files (repeatable)
        #[arg(long = "file")]
        files: Vec<String>,
        /// Write downloaded files into a specific directory
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Resolve from local cache only
        #[arg(long)]
        offline: bool,
        /// Re-fetch repository file list and refresh cache
        #[arg(long)]
        refresh: bool,
        /// List available files and quants without downloading
        #[arg(long)]
        list: bool,
        /// Also download companion MTP draft weights if present
        #[arg(long)]
        with_mtp: bool,
        /// Output download summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// List discovered and remembered local models
    Ls {
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Discover, remember, alias, or forget local models on disk
    Models {
        #[command(subcommand)]
        action: Option<ModelsCommand>,
    },
    /// Inspect or clean cached model files
    Cache {
        #[command(subcommand)]
        action: CacheCommand,
    },
    /// Benchmark prefill and decode throughput
    Bench {
        #[arg(value_name = "MODEL_POS", conflicts_with = "model")]
        model_pos: Option<String>,
        /// Model path or repo ID
        #[arg(long)]
        model: Option<String>,
        /// Companion draft model for speculative decoding
        #[arg(long, help_heading = "Speculative Decoding")]
        draft: Option<String>,
        /// Use locally cached model files only
        #[arg(long, help_heading = "Download & Cache")]
        offline: bool,
        /// Re-validate and refresh cached model files from remote
        #[arg(long, help_heading = "Download & Cache")]
        refresh: bool,
        #[arg(long, hide = true)]
        synthetic: bool,
        /// Number of benchmark repetitions
        #[arg(long, default_value_t = 3)]
        reps: usize,
        /// Number of tokens to generate per benchmark iteration
        #[arg(long, default_value_t = 128)]
        bench_tokens: usize,
        /// Custom benchmark prompt text
        #[arg(long)]
        bench_prompt: Option<String>,
        /// Write JSON benchmark summary to path
        #[arg(long)]
        out: Option<PathBuf>,
        /// Write CSV benchmark summary to path
        #[arg(long)]
        csv: Option<PathBuf>,
        /// Directory for detailed trace output
        #[arg(long)]
        trace_dir: Option<PathBuf>,
        #[arg(long, hide = true)]
        suffix_corpus: Option<PathBuf>,
        #[arg(long, hide = true)]
        ctx_checkpoints: bool,
        #[arg(long, value_parser = parse_ser_spec, hide = true)]
        ser: Option<(usize, f32)>,
        /// Execution backend
        #[arg(long, value_enum, default_value_t = CliBackend::Auto, help_heading = "Hardware & Context")]
        backend: CliBackend,
        /// Target weight quantization format
        #[arg(long, value_enum, default_value_t = CliUnifiedQuant::Auto, help_heading = "Hardware & Context")]
        quant: CliUnifiedQuant,
        /// Disable speculative decoding
        #[arg(long, help_heading = "Speculative Decoding")]
        no_spec: bool,
        /// Run multi-slice speculative ceiling sweep
        #[arg(long)]
        ceiling: bool,
        /// Maximum concurrent KV cache slots
        #[arg(long, default_value_t = 1, help_heading = "Hardware & Context")]
        max_slots: usize,
        /// Output benchmark receipt as JSON
        #[arg(long)]
        json: bool,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    /// Verify greedy and logit parity against CPU or reference outputs
    Parity {
        #[arg(value_name = "MODEL_POS", conflicts_with = "model")]
        model_pos: Option<String>,
        /// Model path or repo ID
        #[arg(long)]
        model: Option<String>,
        /// Companion draft model for speculative decoding
        #[arg(long, help_heading = "Speculative Decoding")]
        draft: Option<String>,
        /// Use locally cached model files only
        #[arg(long, help_heading = "Download & Cache")]
        offline: bool,
        /// Re-validate and refresh cached model files from remote
        #[arg(long, help_heading = "Download & Cache")]
        refresh: bool,
        #[arg(long, hide = true)]
        synthetic: bool,
        /// Directory containing reference parity outputs
        #[arg(long)]
        reference_dir: Option<PathBuf>,
        /// Dump intermediate layer tensors to directory
        #[arg(long)]
        dump_layers: Option<PathBuf>,
        /// Path to custom test geometry file
        #[arg(long)]
        geometry: Option<PathBuf>,
        /// Compare CPU and GPU outputs token-for-token
        #[arg(long)]
        compare_cpu_gpu: bool,
        /// Number of decode tokens for parity check
        #[arg(long, default_value_t = 128)]
        bench_tokens: usize,
        /// Custom parity check prompt text
        #[arg(long)]
        bench_prompt: Option<String>,
        /// Execution backend
        #[arg(long, value_enum, default_value_t = CliBackend::Auto, help_heading = "Hardware & Context")]
        backend: CliBackend,
        /// Target weight quantization format
        #[arg(long, value_enum, default_value_t = CliUnifiedQuant::Auto, help_heading = "Hardware & Context")]
        quant: CliUnifiedQuant,
        /// Maximum concurrent KV cache slots
        #[arg(long, default_value_t = 1, help_heading = "Hardware & Context")]
        max_slots: usize,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    /// Run built-in PTX, MSL, and GPU kernel self-checks
    KernelCheck {
        /// Skip slower exhaustive checks
        #[arg(long)]
        fast: bool,
        /// Run only comma-separated check categories (e.g. msl,metal)
        #[arg(long)]
        only: Option<String>,
        /// Fail if expected kernel manifest entries are missing
        #[arg(long)]
        require_manifest: bool,
        /// Output check report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Auto-tune configuration defaults for the current hardware
    Tune {
        /// Optional model path or config directory
        model_or_config_dir: Option<String>,
        /// Override detected device memory in GiB
        #[arg(long)]
        vram_gb: Option<u64>,
        /// Probe host memory bandwidth and compute capabilities
        #[arg(long)]
        profile_hw: bool,
        /// Write tuned danlu.toml to path
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Run perplexity and coherence quality evaluation suites
    Eval {
        /// Model path or repo ID
        model: String,
        /// Evaluation suite selector
        #[arg(long, value_enum, default_value_t = EvalSuite::All)]
        suite: EvalSuite,
        /// Custom evaluation text file
        #[arg(long)]
        text: Option<PathBuf>,
        /// Maximum context tokens scored for perplexity
        #[arg(long, default_value_t = 96)]
        max_eval_tokens: usize,
        /// Maximum tokens generated during generation eval
        #[arg(long, default_value_t = 48)]
        max_gen_tokens: usize,
        /// Use locally cached model files only
        #[arg(long, help_heading = "Download & Cache")]
        offline: bool,
        /// Re-validate and refresh cached model files from remote
        #[arg(long, help_heading = "Download & Cache")]
        refresh: bool,
        #[arg(long, hide = true)]
        synthetic: bool,
        /// Output report as JSON
        #[arg(long)]
        json: bool,
        /// Execution backend
        #[arg(long, value_enum, default_value_t = CliBackend::Auto, help_heading = "Hardware & Context")]
        backend: CliBackend,
        /// Target weight quantization format
        #[arg(long, value_enum, default_value_t = CliUnifiedQuant::Auto, help_heading = "Hardware & Context")]
        quant: CliUnifiedQuant,
        /// Maximum concurrent KV cache slots
        #[arg(long, default_value_t = 1, help_heading = "Hardware & Context")]
        max_slots: usize,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    /// Live terminal monitor for a running danlu server
    Top {
        /// Base URL of the running danlu server
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        /// Refresh interval in milliseconds
        #[arg(long, default_value_t = 500)]
        interval_ms: u64,
        /// Bearer API key if server authentication is enabled
        #[arg(long, env = "DANLU_API_KEY")]
        api_key: Option<String>,
        /// Print a single snapshot and exit
        #[arg(long)]
        once: bool,
    },
    /// Show models currently loaded on a running danlu server
    Ps {
        /// Base URL of the running danlu server
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        /// Bearer API key if server authentication is enabled
        #[arg(long, env = "DANLU_API_KEY")]
        api_key: Option<String>,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Generate shell completion script for bash, zsh, fish, or powershell
    Completions {
        /// Target shell
        shell: clap_complete::Shell,
    },
    /// Probe host CPUs, GPUs, memory bandwidth, and runtime libraries
    Doctor {
        /// Output hardware report as JSON
        #[arg(long)]
        json: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let default_level = if cli.verbose || matches!(cli.command, Command::Serve { .. }) {
        "info"
    } else {
        "warn"
    };
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_level));
    let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init(); // ignore: subscriber may already be installed.

    danlu::pull::set_cli_mirror_override(cli.mirror.as_deref());
    match cli.command {
        Command::Run {
            model,
            prompt,
            max_tokens,
            temperature,
            schema,
            raw,
            draft,
            offline,
            refresh,
            strict_vram,
            no_loop_guard,
            no_spec,
            thinking_budget,
            synthetic,
            suffix_corpus,
            ctx_checkpoints,
            ser,
            backend,
            quant,
            max_slots,
            mut qwen4,
        } => {
            if no_spec {
                qwen4.spec = CliSpecMode::Off;
            }
            run_once(
                &model,
                prompt.as_deref(),
                max_tokens,
                temperature,
                schema.as_deref(),
                synthetic,
                backend,
                quant,
                max_slots,
                &qwen4,
                &CliModelOptions {
                    draft,
                    draft_policy: qwen4.draft_policy.into(),
                    offline,
                    refresh,
                    strict_vram,
                    no_loop_guard,
                    no_spec,
                    raw,
                    bench_ceiling: false,
                    thinking_budget,
                    suffix_corpus,
                    ctx_checkpoints,
                    ser,
                },
            )
        }
        Command::Chat {
            model,
            system,
            max_tokens,
            temperature,
            no_thinking,
            draft,
            offline,
            refresh,
            strict_vram,
            no_loop_guard,
            no_spec,
            thinking_budget,
            synthetic,
            suffix_corpus,
            ctx_checkpoints,
            ser,
            backend,
            quant,
            max_slots,
            mut qwen4,
        } => {
            if no_spec {
                qwen4.spec = CliSpecMode::Off;
            }
            let model_spec = match model {
                Some(m) => m,
                None => pick_chat_model_interactive()?,
            };
            chat_cmd(
                &model_spec,
                system,
                max_tokens,
                temperature,
                !no_thinking,
                synthetic,
                backend,
                quant,
                max_slots,
                &qwen4,
                &CliModelOptions {
                    draft,
                    draft_policy: qwen4.draft_policy.into(),
                    offline,
                    refresh,
                    strict_vram,
                    no_loop_guard,
                    no_spec,
                    raw: false,
                    bench_ceiling: false,
                    thinking_budget,
                    suffix_corpus,
                    ctx_checkpoints,
                    ser,
                },
            )
        }
        Command::Serve {
            model,
            host,
            port,
            idle_unload_sec,
            config,
            draft,
            offline,
            refresh,
            disk_cache_gb,
            disk_cache_dir,
            strict_vram,
            no_loop_guard,
            no_spec,
            thinking_budget,
            api_key,
            cors,
            cors_origin,
            synthetic,
            ui,
            models_max,
            pin_models,
            suffix_corpus: _suffix_corpus,
            ctx_checkpoints,
            ser,
            backend,
            quant,
            max_slots,
            mut qwen4,
        } => {
            if no_spec {
                qwen4.spec = CliSpecMode::Off;
            }
            let hw = probe_hardware(synthetic);
            let cli_layer = ServeOverrides {
                model,
                host,
                port,
                idle_unload_sec,
                synthetic: synthetic.then_some(true),
                draft,
                offline: offline.then_some(true),
                refresh: refresh.then_some(true),
                strict_vram: strict_vram.then_some(true),
                no_loop_guard: no_loop_guard.then_some(true),
                thinking_budget,
                api_key,
                cors: cors.then_some(true),
                cors_origins: (!cors_origin.is_empty()).then_some(cors_origin),
                disk_cache_gb,
                disk_cache_dir,
            };
            let resolved = load_and_resolve_config(config.as_deref(), &cli_layer, &hw)?;
            let unified_opts = UnifiedOptions {
                device_ordinal: 0,
                max_seq_len: qwen4.max_seq,
                max_slots: max_slots.clamp(1, 32),
                quant: quant.to_pref(),
                kv_cache: qwen4.kv_cache.to_unified(),
                use_graphs: !qwen4.no_graphs,
                use_pdl: !qwen4.no_pdl,
                memory_budget_bytes: qwen4.memory_budget_bytes(),
                spec_enabled: !no_spec && qwen4.spec != CliSpecMode::Off,
                companion_mtp_path: None,
                dflash_dir: None,
            };
            let resolve_opts = ResolveHfOptions {
                offline: resolved.offline,
                refresh: resolved.refresh,
                ..ResolveHfOptions::default()
            };
            let loader = Arc::new(LiveModelLoader {
                qwen4_opts: qwen4.to_options(),
                unified_opts,
                backend: backend.to_pref(),
                resolve_opts,
                strict_vram: resolved.strict_vram,
                draft_policy: qwen4.draft_policy.into(),
            });
            let pool_loader: Arc<dyn danlu::lifecycle::EngineSlot> = loader.clone();
            let supervisor = if let Some(spec) = &resolved.model {
                let (model_id, target) = resolve_cli_model_target_and_id(
                    spec,
                    resolved.draft.as_deref(),
                    resolved.synthetic,
                )?;
                ModelSupervisor::start_with(loader, hw.clone(), model_id, target).await?
            } else if resolved.synthetic {
                let target = ModelTarget::Synthetic(ArchitectureKind::DenseTransformer);
                ModelSupervisor::start_with(loader, hw.clone(), target.display_id(), target).await?
            } else {
                ModelSupervisor::new_unloaded(loader, hw.clone(), None)
            };

            let effective_models_max = models_max.unwrap_or(1).max(1);
            let mut pool_val = ModelPool::new(
                supervisor,
                pool_loader,
                hw,
                effective_models_max,
            );
            pool_val.set_on_demand_local(true);
            if resolved.model.is_none() && pin_models.is_empty() && !resolved.synthetic {
                pool_val.set_expose_discovered_local(true);
            }
            let pool = Arc::new(pool_val);
            for pin_spec in &pin_models {
                let (pin_id, target) =
                    resolve_cli_model_target_and_id(pin_spec, None, resolved.synthetic)?;
                pool.register_model(pin_id, target, true, true).await?;
            }

            let srv_cfg = ServerConfig {
                ws_idle_timeout: Duration::from_secs(resolved.ws_idle_timeout_sec),
                idle_unload_after: Duration::from_secs(resolved.idle_unload_sec),
                api_key: resolved.api_key,
                cors_enabled: resolved.cors,
                cors_origins: resolved.cors_origins,
                default_loop_guard: !resolved.no_loop_guard,
                default_thinking_budget: resolved.thinking_budget,
                ui_enabled: ui,
                ctx_checkpoints,
                ser_config: ser,
                disk_cache_gb: resolved.disk_cache_gb,
                disk_cache_dir: resolved.disk_cache_dir,
                ..ServerConfig::default()
            };
            let auth_label = if srv_cfg.api_key.as_deref().is_some_and(|k| !k.is_empty()) {
                "api-key"
            } else {
                "open"
            };
            let cors_label = if srv_cfg.cors_enabled {
                "enabled"
            } else {
                "disabled"
            };
            let model_label = resolved
                .model
                .clone()
                .or_else(|| pool.primary().active_model_id())
                .unwrap_or_else(|| "on-demand (local models)".to_string());
            let state = AppState::with_pool(pool, srv_cfg);
            let bind_addr = format!("{}:{}", resolved.host, resolved.port);
            let listener = tokio::net::TcpListener::bind(&bind_addr).await?;
            let bound = listener.local_addr()?;
            eprintln!("danlu server listening on http://{bound}");
            eprintln!("  Model:     {model_label} ({:?})", resolved.card_class);
            eprintln!("  OpenAI:    http://{bound}/v1");
            eprintln!("  Anthropic: http://{bound}/v1/messages");
            eprintln!("  Ollama:    http://{bound}/api");
            eprintln!("  Metrics:   http://{bound}/metrics  (auth={auth_label}, cors={cors_label})");
            eprintln!("  Monitor:   danlu top --url http://{bound}");
            serve_listener(listener, state).await
        }
        Command::Pull {
            spec,
            revision,
            files,
            out_dir,
            offline,
            refresh,
            list,
            with_mtp,
            json,
        } => {
            pull_cmd(
                &spec,
                revision.as_deref(),
                &files,
                out_dir.as_deref(),
                offline,
                refresh,
                list,
                with_mtp,
                json,
            )
            .await
        }
        Command::Ls { json } => models_ls_cmd(json),
        Command::Models { action } => match action {
            Some(ModelsCommand::Ls { json }) => models_ls_cmd(json),
            Some(ModelsCommand::Add { path, alias }) => {
                models_add_cmd(&path, alias.as_deref())
            }
            Some(ModelsCommand::Scan {
                dir,
                dry_run,
                max_depth,
            }) => models_scan_cmd(dir.as_deref(), dry_run, max_depth),
            Some(ModelsCommand::Forget { target }) => models_forget_cmd(&target),
            None => models_ls_cmd(false),
        },
        Command::Cache { action } => match action {
            CacheCommand::List { json } => cache_list_cmd(json),
            CacheCommand::Rm { target } => cache_rm_cmd(&target),
        },
        Command::Bench {
            model_pos,
            model,
            draft,
            offline,
            refresh,
            synthetic,
            reps,
            bench_tokens,
            bench_prompt,
            out,
            csv,
            trace_dir,
            suffix_corpus,
            ctx_checkpoints,
            ser,
            backend,
            quant,
            no_spec,
            ceiling,
            max_slots,
            json,
            mut qwen4,
        } => {
            if no_spec {
                qwen4.spec = CliSpecMode::Off;
            }
            qwen4.bench_tokens = bench_tokens;
            qwen4.bench_prompt = bench_prompt;
            let model = model.or(model_pos);
            bench_cmd(
                model.as_deref(),
                synthetic,
                reps,
                out.as_deref(),
                csv.as_deref(),
                trace_dir.as_deref(),
                backend,
                quant,
                max_slots,
                &qwen4,
                &CliModelOptions {
                    draft,
                    draft_policy: qwen4.draft_policy.into(),
                    offline,
                    refresh,
                    no_spec,
                    bench_ceiling: ceiling,
                    suffix_corpus,
                    ctx_checkpoints,
                    ser,
                    ..CliModelOptions::default()
                },
                json,
            )
        }
        Command::Parity {
            model_pos,
            model,
            draft,
            offline,
            refresh,
            synthetic,
            reference_dir,
            dump_layers,
            geometry,
            compare_cpu_gpu,
            bench_tokens,
            bench_prompt,
            backend,
            quant,
            max_slots,
            mut qwen4,
        } => {
            qwen4.bench_tokens = bench_tokens;
            qwen4.bench_prompt = bench_prompt;
            let model = model.or(model_pos);
            parity_cmd(
                model.as_deref(),
                synthetic,
                reference_dir.as_deref(),
                dump_layers.as_deref(),
                geometry.as_deref(),
                backend,
                compare_cpu_gpu,
                quant,
                max_slots,
                &qwen4,
                &CliModelOptions {
                    draft,
                    draft_policy: qwen4.draft_policy.into(),
                    offline,
                    refresh,
                    ..CliModelOptions::default()
                },
            )
        }
        Command::KernelCheck {
            fast,
            only,
            require_manifest,
            json,
        } => kernel_check_cmd(fast, only.as_deref(), require_manifest, json),
        Command::Tune {
            model_or_config_dir,
            vram_gb,
            profile_hw,
            out,
        } => tune_cmd(
            model_or_config_dir.as_deref(),
            vram_gb,
            profile_hw,
            out.as_deref(),
        ),
        Command::Eval {
            model,
            suite,
            text,
            max_eval_tokens,
            max_gen_tokens,
            offline,
            refresh,
            synthetic,
            json,
            backend,
            quant,
            max_slots,
            qwen4,
        } => eval_cmd(
            &model,
            suite,
            text.as_ref(),
            max_eval_tokens,
            max_gen_tokens,
            synthetic,
            backend,
            quant,
            max_slots,
            &qwen4,
            &CliModelOptions {
                draft_policy: qwen4.draft_policy.into(),
                offline,
                refresh,
                ..CliModelOptions::default()
            },
            json,
        ),
        Command::Top {
            url,
            interval_ms,
            api_key,
            once,
        } => {
            let api_key = api_key.filter(|s| !s.is_empty());
            top_cmd(&url, interval_ms, api_key.as_deref(), once).await
        }
        Command::Ps { url, api_key, json } => {
            let api_key = api_key.filter(|s| !s.is_empty());
            ps_cmd(&url, api_key.as_deref(), json).await
        }
        Command::Completions { shell } => {
            let mut cmd = Cli::command();
            clap_complete::generate(shell, &mut cmd, "danlu", &mut std::io::stdout());
            Ok(())
        }
        Command::Doctor { json } => doctor_cmd(json),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn cli_aliases_xtc_adaptive_and_bench_scoping() {
        Cli::command().debug_assert();

        let parsed = Cli::try_parse_from([
            "danlu",
            "run",
            "org/model",
            "-p",
            "hello",
            "-n",
            "64",
            "--temp",
            "0.7",
            "-c",
            "8192",
            "--repeat-penalty",
            "1.1",
            "-s",
            "42",
            "--xtc-probability",
            "0.5",
            "--xtc-threshold",
            "0.1",
            "--adaptive-target",
            "0.6",
            "--adaptive-decay",
            "0.85",
            "--l2-cap-mb",
            "128",
        ])
        .expect("run CLI aliases and hidden flags must parse");

        let Command::Run {
            prompt,
            max_tokens,
            temperature,
            qwen4,
            ..
        } = parsed.command
        else {
            panic!("expected Run");
        };
        assert_eq!(prompt.as_deref(), Some("hello"));
        assert_eq!(max_tokens, 64);
        assert_eq!(temperature, 0.7);
        assert_eq!(qwen4.max_seq, 8192);
        assert_eq!(qwen4.repetition_penalty, 1.1);
        assert_eq!(qwen4.seed, 42);
        assert_eq!(qwen4.l2_cap_mb, 128);
        let sp = qwen4.to_interactive_sampling_params(temperature);
        assert_eq!(sp.xtc_probability, 0.5);
        assert_eq!(sp.xtc_threshold, 0.1);
        assert_eq!(sp.adaptive_target, 0.6);
        assert_eq!(sp.adaptive_decay, 0.85);

        let ctx_alias = Cli::try_parse_from(["danlu", "chat", "org/model", "--ctx-size", "4096"])
            .expect("--ctx-size alias must parse on chat");
        let Command::Chat { qwen4, .. } = ctx_alias.command else {
            panic!("expected Chat");
        };
        assert_eq!(qwen4.max_seq, 4096);

        assert!(
            Cli::try_parse_from(["danlu", "run", "org/model", "--bench-tokens", "10"]).is_err(),
            "bench-only flags must not leak into danlu run"
        );
        assert!(
            Cli::try_parse_from(["danlu", "bench", "org/model", "--bench-tokens", "32"]).is_ok(),
            "bench-tokens must be accepted on danlu bench"
        );

        assert!(
            Cli::try_parse_from(["danlu", "ls"]).is_ok(),
            "danlu ls must parse"
        );
        assert!(
            Cli::try_parse_from(["danlu", "models"]).is_ok(),
            "bare danlu models must parse"
        );
        assert!(
            Cli::try_parse_from(["danlu", "models", "add", "/tmp/m.gguf", "--as", "fast"]).is_ok(),
            "danlu models add --as must parse"
        );
        assert!(
            Cli::try_parse_from(["danlu", "models", "scan", "--dry-run", "--max-depth", "4"]).is_ok(),
            "danlu models scan must parse"
        );
        assert!(
            Cli::try_parse_from(["danlu", "models", "forget", "fast"]).is_ok(),
            "danlu models forget must parse"
        );
        let bare_chat = Cli::try_parse_from(["danlu", "chat"]).expect("bare danlu chat must parse");
        assert!(matches!(
            bare_chat.command,
            Command::Chat { model: None, .. }
        ));
    }
}

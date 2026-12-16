use anyhow::Result;
use athanor::commands::{
    CliBackend, CliModelOptions, CliUnifiedQuant, bench_cmd, cache_list_cmd, cache_rm_cmd,
    chat_cmd, doctor_cmd, kernel_check_cmd, parity_cmd, parse_ser_spec, probe_hardware, pull_cmd,
    run_once, tune_cmd,
};
use athanor::config::{ServeOverrides, load_and_resolve_config};
use athanor::eval_cli::{EvalSuite, eval_cmd};
use athanor::lifecycle::{LiveModelLoader, ModelPool, ModelSupervisor, ModelTarget};
use athanor::pull::ResolveHfOptions;
use athanor::qwen4_cli::{CliSpecMode, Qwen4CliArgs};
use athanor::server::{AppState, ServerConfig, serve_listener};
use athanor::top_ui::top_cmd;
use athanor_ir::model::ArchitectureKind;
use athanor_runtime::UnifiedOptions;
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(name = "athanor", version, about = "Athanor local LLM inference engine")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum CacheCommand {
    List {
        #[arg(long)]
        json: bool,
    },
    Rm {
        target: String,
    },
}

#[derive(Subcommand)]
enum Command {
    Run {
        model: String,
        #[arg(long, default_value = "Hello")]
        prompt: String,
        #[arg(long, default_value_t = 128)]
        max_tokens: u32,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long)]
        schema: Option<String>,
        #[arg(long)]
        raw: bool,
        #[arg(long)]
        draft: Option<String>,
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        refresh: bool,
        #[arg(long)]
        strict_vram: bool,
        #[arg(long)]
        no_loop_guard: bool,
        #[arg(long)]
        no_spec: bool,
        #[arg(long)]
        thinking_budget: Option<usize>,
        #[arg(long)]
        synthetic: bool,
        #[arg(long)]
        suffix_corpus: Option<PathBuf>,
        #[arg(long)]
        ctx_checkpoints: bool,
        #[arg(long, value_parser = parse_ser_spec)]
        ser: Option<(usize, f32)>,
        #[arg(long, value_enum, default_value_t = CliBackend::Auto)]
        backend: CliBackend,
        #[arg(long, value_enum, default_value_t = CliUnifiedQuant::Auto)]
        quant: CliUnifiedQuant,
        #[arg(long, default_value_t = 1)]
        max_slots: usize,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    Chat {
        model: String,
        #[arg(long)]
        system: Option<String>,
        #[arg(long, default_value_t = 2048)]
        max_tokens: u32,
        #[arg(long, default_value_t = 0.6)]
        temperature: f32,
        #[arg(long)]
        no_thinking: bool,
        #[arg(long)]
        draft: Option<String>,
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        refresh: bool,
        #[arg(long)]
        strict_vram: bool,
        #[arg(long)]
        no_loop_guard: bool,
        #[arg(long)]
        no_spec: bool,
        #[arg(long)]
        thinking_budget: Option<usize>,
        #[arg(long)]
        synthetic: bool,
        #[arg(long)]
        suffix_corpus: Option<PathBuf>,
        #[arg(long)]
        ctx_checkpoints: bool,
        #[arg(long, value_parser = parse_ser_spec)]
        ser: Option<(usize, f32)>,
        #[arg(long, value_enum, default_value_t = CliBackend::Auto)]
        backend: CliBackend,
        #[arg(long, value_enum, default_value_t = CliUnifiedQuant::Auto)]
        quant: CliUnifiedQuant,
        #[arg(long, default_value_t = 1)]
        max_slots: usize,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    Serve {
        model: Option<String>,
        #[arg(long, env = "ATHANOR_HOST")]
        host: Option<String>,
        #[arg(long, env = "ATHANOR_PORT")]
        port: Option<u16>,
        #[arg(long, env = "ATHANOR_IDLE_UNLOAD_SEC")]
        idle_unload_sec: Option<u64>,
        #[arg(long, env = "ATHANOR_CONFIG")]
        config: Option<PathBuf>,
        #[arg(long)]
        draft: Option<String>,
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        refresh: bool,
        #[arg(long)]
        strict_vram: bool,
        #[arg(long)]
        no_loop_guard: bool,
        #[arg(long)]
        no_spec: bool,
        #[arg(long)]
        thinking_budget: Option<usize>,
        #[arg(long, env = "ATHANOR_API_KEY")]
        api_key: Option<String>,
        #[arg(long)]
        cors: bool,
        #[arg(long = "cors-origin")]
        cors_origin: Vec<String>,
        #[arg(long)]
        synthetic: bool,
        #[arg(long)]
        ui: bool,
        #[arg(long)]
        models_max: Option<usize>,
        #[arg(long = "pin-model")]
        pin_models: Vec<String>,
        #[arg(long)]
        suffix_corpus: Option<PathBuf>,
        #[arg(long)]
        ctx_checkpoints: bool,
        #[arg(long, value_parser = parse_ser_spec)]
        ser: Option<(usize, f32)>,
        #[arg(long, value_enum, default_value_t = CliBackend::Auto)]
        backend: CliBackend,
        #[arg(long, value_enum, default_value_t = CliUnifiedQuant::Auto)]
        quant: CliUnifiedQuant,
        #[arg(long, default_value_t = 4)]
        max_slots: usize,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    Pull {
        spec: String,
        #[arg(long)]
        revision: Option<String>,
        #[arg(long = "file")]
        files: Vec<String>,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        refresh: bool,
        #[arg(long)]
        list: bool,
        #[arg(long)]
        with_mtp: bool,
    },
    Cache {
        #[command(subcommand)]
        action: CacheCommand,
    },
    Bench {
        #[arg(value_name = "MODEL_POS", conflicts_with = "model")]
        model_pos: Option<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        draft: Option<String>,
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        refresh: bool,
        #[arg(long)]
        synthetic: bool,
        #[arg(long, default_value_t = 3)]
        reps: usize,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        csv: Option<PathBuf>,
        #[arg(long)]
        trace_dir: Option<PathBuf>,
        #[arg(long)]
        suffix_corpus: Option<PathBuf>,
        #[arg(long)]
        ctx_checkpoints: bool,
        #[arg(long, value_parser = parse_ser_spec)]
        ser: Option<(usize, f32)>,
        #[arg(long, value_enum, default_value_t = CliBackend::Auto)]
        backend: CliBackend,
        #[arg(long, value_enum, default_value_t = CliUnifiedQuant::Auto)]
        quant: CliUnifiedQuant,
        #[arg(long)]
        no_spec: bool,
        #[arg(long)]
        ceiling: bool,
        #[arg(long, default_value_t = 1)]
        max_slots: usize,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    Parity {
        #[arg(value_name = "MODEL_POS", conflicts_with = "model")]
        model_pos: Option<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        draft: Option<String>,
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        refresh: bool,
        #[arg(long)]
        synthetic: bool,
        #[arg(long)]
        reference_dir: Option<PathBuf>,
        #[arg(long)]
        dump_layers: Option<PathBuf>,
        #[arg(long)]
        geometry: Option<PathBuf>,
        #[arg(long)]
        compare_cpu_gpu: bool,
        #[arg(long, value_enum, default_value_t = CliBackend::Auto)]
        backend: CliBackend,
        #[arg(long, value_enum, default_value_t = CliUnifiedQuant::Auto)]
        quant: CliUnifiedQuant,
        #[arg(long, default_value_t = 1)]
        max_slots: usize,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    KernelCheck {
        #[arg(long)]
        fast: bool,
        #[arg(long)]
        only: Option<String>,
        #[arg(long)]
        require_manifest: bool,
    },
    Tune {
        model_or_config_dir: Option<String>,
        #[arg(long)]
        vram_gb: Option<u64>,
        #[arg(long)]
        profile_hw: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    Eval {
        model: String,
        #[arg(long, value_enum, default_value_t = EvalSuite::All)]
        suite: EvalSuite,
        #[arg(long)]
        text: Option<PathBuf>,
        #[arg(long, default_value_t = 96)]
        max_eval_tokens: usize,
        #[arg(long, default_value_t = 48)]
        max_gen_tokens: usize,
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        refresh: bool,
        #[arg(long)]
        synthetic: bool,
        #[arg(long)]
        json: bool,
        #[arg(long, value_enum, default_value_t = CliBackend::Auto)]
        backend: CliBackend,
        #[arg(long, value_enum, default_value_t = CliUnifiedQuant::Auto)]
        quant: CliUnifiedQuant,
        #[arg(long, default_value_t = 1)]
        max_slots: usize,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    Top {
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        #[arg(long, default_value_t = 500)]
        interval_ms: u64,
        #[arg(long, env = "ATHANOR_API_KEY")]
        api_key: Option<String>,
        #[arg(long)]
        once: bool,
    },
    Doctor,
}

#[tokio::main]
async fn main() -> Result<()> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init(); // ignore: subscriber may already be installed.

    let cli = Cli::parse();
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
                &prompt,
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
            chat_cmd(
                &model,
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
            let pool_loader: Arc<dyn athanor::lifecycle::EngineSlot> = loader.clone();
            let supervisor = if let Some(spec) = &resolved.model {
                let target = ModelTarget::parse_with_draft(
                    spec,
                    resolved.draft.as_deref(),
                    resolved.synthetic,
                );
                ModelSupervisor::start_with(loader, hw.clone(), target.display_id(), target).await?
            } else if resolved.synthetic {
                let target = ModelTarget::Synthetic(ArchitectureKind::DenseTransformer);
                ModelSupervisor::start_with(loader, hw.clone(), target.display_id(), target).await?
            } else {
                ModelSupervisor::new_unloaded(loader, hw.clone(), None)
            };

            let effective_models_max = models_max.unwrap_or(1).max(1);
            let pool = Arc::new(ModelPool::new(
                supervisor,
                pool_loader,
                hw,
                effective_models_max,
            ));
            for pin_spec in &pin_models {
                let target = ModelTarget::parse(pin_spec, resolved.synthetic);
                pool.register_model(target.display_id(), target, true, true)
                    .await?;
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
                ..ServerConfig::default()
            };
            let state = AppState::with_pool(pool, srv_cfg);
            let bind_addr = format!("{}:{}", resolved.host, resolved.port);
            let listener = tokio::net::TcpListener::bind(&bind_addr).await?;
            tracing::info!(
                addr = %listener.local_addr()?,
                card_class = ?resolved.card_class,
                idle_unload_sec = resolved.idle_unload_sec,
                "athanor HTTP/WS server listening"
            );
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
            )
            .await
        }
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
            mut qwen4,
        } => {
            if no_spec {
                qwen4.spec = CliSpecMode::Off;
            }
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
            backend,
            compare_cpu_gpu,
            quant,
            max_slots,
            qwen4,
        } => {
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
        } => kernel_check_cmd(fast, only.as_deref(), require_manifest),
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
        } => top_cmd(&url, interval_ms, api_key.as_deref(), once).await,
        Command::Doctor => doctor_cmd(),
    }
}

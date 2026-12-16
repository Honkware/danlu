use danlu::chat_cli::{
    ChatSession, ChatStreamPrinter, ChatVerbosity, SlashCommand, SlashEffect, TurnSummary,
    parse_slash_command,
};
use danlu::chat_template::{
    ChatMessage, ChatRenderOptions, ChatTemplateFamily, ChatToolCall, ResolvedChatTemplate,
    normalize_tools_for_template, render_chat_prompt,
};
use danlu::commands::{HwProfile, parse_ser_spec, run_hw_profile_benchmark};
use danlu::config::{
    DanluConfig, ServeOverrides, parse_auto_budget_comment, render_toml_with_auto_budget,
    resolve_config_layered,
};
use danlu::eval_cli::{EvalConfig, EvalSuite, run_eval_on_model};
use danlu::lifecycle::{
    CountedBody, EngineSlot, LifecycleError, LiveModelLoader, ModelPool, ModelSupervisor,
    ModelTarget, SupervisorState, SwitchStage, SyntheticTestLoader,
};
use danlu::pull::{
    PullError, PullOptions, ResolveHfOptions, bitmap_path_for, download_file, hf_resolve_url,
    part_path_for, safe_join_rel, sha256_file_hex,
};
use danlu::qwen4_cli::{DEFAULT_L2_CAP_MB, Qwen4CliArgs, is_qwen4_model_dir, stats_to_json};
use danlu::server::{AppState, CancelStream, ServerConfig, build_router, normalize_tool_history};
use danlu::tool_stream::{STOPS, ToolStreamEmitter, ToolStreamEvent};
use danlu_ir::model::{ArchitectureKind, GgufMetaValue, ModelConfig};
use danlu_ir::vram::{CardClass, HardwareProbe, SyntheticHardwareProbe};
use danlu_quant::checkpoint::{
    GgmlType, GgufArchive, TensorSource, write_gguf_file_with_arrays,
};
use danlu_runtime::engine::build_synthetic_gguf_bytes;
use danlu_runtime::qwen4::{Qwen4RunStats, Qwen4SamplingParams};
use danlu_runtime::{BackendPreference, LoadedModel, UnifiedOptions};
use clap::Parser;
use futures_util::StreamExt;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

fn temp_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("danlu_it_{tag}_{}_{}", std::process::id(), nanos));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[tokio::test]
async fn oracle_pull_range_resume_and_sha256_cleanup() {
    let dir = temp_test_dir("pull");
    let mut payload = vec![0u8; 200 * 1024];
    for (idx, b) in payload.iter_mut().enumerate() {
        *b = ((idx * 31 + 17) % 251) as u8;
    }
    let payload_arc = Arc::new(payload);
    let mut hasher = Sha256::new();
    hasher.update(payload_arc.as_slice());
    let expected_sha: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let get_calls = Arc::new(AtomicUsize::new(0));
    let injected_503 = Arc::new(AtomicUsize::new(0));

    let p_srv = Arc::clone(&payload_arc);
    let calls_srv = Arc::clone(&get_calls);
    let fail_srv = Arc::clone(&injected_503);
    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let p_c = Arc::clone(&p_srv);
            let calls_c = Arc::clone(&calls_srv);
            let fail_c = Arc::clone(&fail_srv);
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
                let req_str = String::from_utf8_lossy(&buf);
                let first_line = req_str.lines().next().unwrap_or("");
                let method = first_line.split_whitespace().next().unwrap_or("GET");
                let range_hdr = req_str
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        if k.eq_ignore_ascii_case("range") {
                            Some(v.trim().to_string())
                        } else {
                            None
                        }
                    });

                if method == "HEAD" {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                        p_c.len()
                    );
                    let _ = sock.write_all(hdr.as_bytes()).await; // ignore: loopback peer may close early.
                    return;
                }

                calls_c.fetch_add(1, Ordering::SeqCst);
                if fail_c.fetch_add(1, Ordering::SeqCst) == 0 {
                    let resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = sock.write_all(resp.as_bytes()).await; // ignore: client retries on 503.
                    return;
                }

                if let Some(rval) = range_hdr.and_then(|s| s.strip_prefix("bytes=").map(str::to_string))
                    && let Some((a, b)) = rval.split_once('-')
                {
                    let start: usize = a.parse().unwrap_or(0);
                    let end: usize = b.parse::<usize>().unwrap_or(p_c.len() - 1).min(p_c.len() - 1);
                    let slice = &p_c[start..=end];
                    let hdr = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                        slice.len(),
                        start,
                        end,
                        p_c.len()
                    );
                    if sock.write_all(hdr.as_bytes()).await.is_ok() {
                        let _ = sock.write_all(slice).await; // ignore: write completes response body to loopback peer.
                    }
                    return;
                }

                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                    p_c.len()
                );
                if sock.write_all(hdr.as_bytes()).await.is_ok() {
                    let _ = sock.write_all(&p_c).await; // ignore: write completes full body to loopback peer.
                }
            });
        }
    });

    // Pre-seed .part with segments 0 and 2 completed in bitmap [1, 0, 1, 0].
    let seg_bytes = 64 * 1024u64;
    let dest = dir.join("model.bin");
    let part = part_path_for(&dest);
    let bmap = bitmap_path_for(&dest);
    {
        let mut pf = fs::File::create(&part).expect("create part");
        pf.set_len(payload_arc.len() as u64).expect("set len");
        use std::io::Seek;
        pf.seek(std::io::SeekFrom::Start(0)).unwrap();
        pf.write_all(&payload_arc[0..64 * 1024]).unwrap();
        pf.seek(std::io::SeekFrom::Start(128 * 1024)).unwrap();
        pf.write_all(&payload_arc[128 * 1024..192 * 1024]).unwrap();
        fs::write(&bmap, [1u8, 0u8, 1u8, 0u8]).expect("write bitmap");
    }

    let client = reqwest::Client::new();
    let url = format!("http://{addr}/org/repo/resolve/main/model.bin");
    let opts = PullOptions {
        base_url: format!("http://{addr}"),
        concurrency: 2,
        segment_bytes: seg_bytes,
        max_retries: 3,
        base_backoff_ms: 5,
        bearer_token: None,
    };

    let outcome = download_file(&client, &url, &dest, Some(&expected_sha), &opts)
        .await
        .expect("resumed download succeeds");

    assert_eq!(outcome.segments_total, 4);
    assert_eq!(outcome.segments_resumed, 2);
    assert_eq!(outcome.bytes_downloaded, (64 * 1024 + 8 * 1024) as u64);
    assert_eq!(outcome.sha256_hex, expected_sha);
    assert!(dest.exists());
    assert!(!part.exists());
    assert!(!bmap.exists());
    // 2 missing segments + 1 retried 503 = 3 GET requests.
    assert_eq!(get_calls.load(Ordering::SeqCst), 3);
    assert_eq!(sha256_file_hex(&dest).unwrap(), expected_sha);

    // SHA-256 mismatch must delete .part and .part.bitmap and not create final dest.
    let bad_dest = dir.join("bad.bin");
    let bad_err = download_file(
        &client,
        &url,
        &bad_dest,
        Some("0000000000000000000000000000000000000000000000000000000000000000"),
        &opts,
    )
    .await
    .expect_err("sha256 mismatch must error");
    assert!(matches!(bad_err, PullError::Sha256Mismatch { .. }));
    assert!(!bad_dest.exists());
    assert!(!part_path_for(&bad_dest).exists());
    assert!(!bitmap_path_for(&bad_dest).exists());

    // Path traversal checks.
    assert!(safe_join_rel(&dir, "../escape").is_err());
    assert!(safe_join_rel(&dir, "/abs/path").is_err());
    assert!(safe_join_rel(&dir, "sub\\bad").is_err());
    assert!(hf_resolve_url("https://huggingface.co", "a/b/c", "main", "f.bin").is_err());
    assert_eq!(
        hf_resolve_url("https://huggingface.co/", "org/model", "main", "config.json").unwrap(),
        "https://huggingface.co/org/model/resolve/main/config.json"
    );

    srv.abort();
    let _ = fs::remove_dir_all(&dir); // ignore: cleanup temporary test files.
}

#[tokio::test]
async fn lifecycle_switch_fallback_and_idle_unload_race() {
    let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
        .probe()
        .unwrap();
    let loader = Arc::new(SyntheticTestLoader::new());
    let sup = ModelSupervisor::start_with(
        loader.clone(),
        hw,
        "m1".into(),
        ModelTarget::Synthetic(ArchitectureKind::DenseTransformer),
    )
    .await
    .expect("start m1");

    assert_eq!(sup.state(), SupervisorState::Serving);
    assert_eq!(sup.active_model_id().as_deref(), Some("m1"));

    // Successful 5-stage switch.
    let active_m2 = sup
        .switch_model(
            "m2".into(),
            ModelTarget::Synthetic(ArchitectureKind::MixtureOfExperts),
        )
        .await
        .expect("switch to m2");
    assert_eq!(active_m2.id, "m2");
    assert_eq!(
        sup.stage_history(),
        vec![
            SwitchStage::Gate,
            SwitchStage::CpuPrepare,
            SwitchStage::Drain,
            SwitchStage::TeardownAndJoin,
            SwitchStage::Load,
        ]
    );

    // Failed Stage 5 GPU load must restore previous model m2.
    loader.fail_load_for("m3_oom");
    let switch_err = sup
        .switch_model(
            "m3_oom".into(),
            ModelTarget::Synthetic(ArchitectureKind::HybridAttentionGdn),
        )
        .await
        .err()
        .expect("m3_oom should fail load");
    assert!(matches!(
        switch_err,
        LifecycleError::SwitchedBackAfterLoadFailure { .. }
    ));
    assert_eq!(sup.state(), SupervisorState::Serving);
    assert_eq!(sup.active_model_id().as_deref(), Some("m2"));
    assert!(sup.stage_history().contains(&SwitchStage::FallbackReload));

    // Active CountedBody holding InUseGuard must block idle_unload.
    let (_model, guard) = sup.acquire_for_request().await.expect("acquire");
    let mut counted = CountedBody::new(futures_util::stream::iter(vec![1u8, 2u8]), guard);
    assert_eq!(sup.usage_tracker().active_count(), 1);
    tokio::time::sleep(Duration::from_millis(25)).await;
    assert!(
        !sup.try_idle_unload(Duration::from_millis(10))
            .await
            .expect("try_idle_unload")
    );
    assert_eq!(sup.state(), SupervisorState::Serving);
    assert_eq!(counted.next().await, Some(1));
    drop(counted);
    assert_eq!(sup.usage_tracker().active_count(), 0);

    tokio::time::sleep(Duration::from_millis(25)).await;
    assert!(
        sup.try_idle_unload(Duration::from_millis(10))
            .await
            .expect("idle unload now succeeds")
    );
    assert_eq!(sup.state(), SupervisorState::Unloaded);

    // Next request transparently reloads m2.
    let (reloaded, g2) = sup.acquire_for_request().await.expect("transparent reload");
    assert_eq!(reloaded.id, "m2");
    assert_eq!(sup.state(), SupervisorState::Serving);
    drop(g2);
}

#[test]
fn oracle_tool_stream_monotonic_concat_all_splits() {
    let raw = "<think>check</par path</think>Hi 2 < 3!\n\
               <tool_call>\n\
               <function=write_file>\n\
               <parameter=path>src/lib.rs</parameter>\n\
               <parameter=content>let s = \"</par\";\n// </function> fake\n2 < 3</parameter>\n\
               </function>\n\
               </tool_call>";

    let expected_json: Value = json!({
        "path": "src/lib.rs",
        "content": "let s = \"</par\";\n// </function> fake\n2 < 3"
    });

    for chunk_size in [1usize, 2, 3, 5, 11, raw.len()] {
        let mut emitter = ToolStreamEmitter::new();
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut arg_deltas: HashMap<usize, String> = HashMap::new();

        for chunk in raw.as_bytes().chunks(chunk_size) {
            let s = std::str::from_utf8(chunk).expect("ascii test input");
            for ev in emitter.push_str(s) {
                match ev {
                    ToolStreamEvent::TextDelta(t) => text.push_str(&t),
                    ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                    ToolStreamEvent::ToolArgumentsDelta { index, delta } => {
                        arg_deltas.entry(index).or_default().push_str(&delta);
                    }
                    _ => {}
                }
            }
        }
        for ev in emitter.finish() {
            match ev {
                ToolStreamEvent::TextDelta(t) => text.push_str(&t),
                ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                ToolStreamEvent::ToolArgumentsDelta { index, delta } => {
                    arg_deltas.entry(index).or_default().push_str(&delta);
                }
                _ => {}
            }
        }

        assert_eq!(reasoning, "check</par path");
        assert_eq!(text, "Hi 2 < 3!\n");
        for stop in STOPS {
            assert!(!reasoning.contains(stop));
        }

        let calls = emitter.into_completed_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write_file");
        assert_eq!(arg_deltas.get(&0).map(String::as_str), Some(calls[0].arguments.as_str()));
        let parsed: Value = serde_json::from_str(&calls[0].arguments).expect("valid tool JSON");
        assert_eq!(parsed, expected_json);
    }
}

#[test]
fn config_layering_and_auto_budget_provenance() {
    let hw = SyntheticHardwareProbe::with_single_card(24, 32, (8, 9))
        .probe()
        .unwrap();
    let cfg = DanluConfig {
        model: Some("toml-model".into()),
        host: Some("0.0.0.0".into()),
        port: Some(9001),
        idle_unload_sec: Some(120),
        ..Default::default()
    };
    let rendered = render_toml_with_auto_budget(&cfg, 12_345_678).unwrap();
    assert_eq!(parse_auto_budget_comment(&rendered), Some(12_345_678));

    let env_layer = ServeOverrides {
        port: Some(9002),
        host: Some("127.0.0.2".into()),
        ..Default::default()
    };
    let cli_layer = ServeOverrides {
        port: Some(9003),
        ..Default::default()
    };
    let resolved = resolve_config_layered(Some(&cfg), Some(12_345_678), &env_layer, &cli_layer, &hw);
    assert_eq!(resolved.port, 9003);
    assert_eq!(resolved.host, "127.0.0.2");
    assert_eq!(resolved.model.as_deref(), Some("toml-model"));
    assert_eq!(resolved.idle_unload_sec, 120);
    assert_eq!(resolved.card_class, CardClass::Rtx24Gb);
    assert_eq!(resolved.auto_budget_bytes, Some(12_345_678));
}

struct WsClient {
    stream: TcpStream,
    buf: Vec<u8>,
}

impl WsClient {
    async fn connect(addr: std::net::SocketAddr, path: &str) -> Self {
        let mut stream = TcpStream::connect(addr).await.expect("ws tcp connect");
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        stream.write_all(req.as_bytes()).await.expect("ws handshake write");

        let mut buf = Vec::new();
        let mut tmp = [0u8; 1024];
        loop {
            let n = stream.read(&mut tmp).await.expect("ws handshake read");
            assert!(n > 0, "eof during ws handshake");
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let hdr = String::from_utf8_lossy(&buf[..pos]);
                assert!(hdr.contains("101 Switching Protocols"), "unexpected hdr: {hdr}");
                buf.drain(..pos + 4);
                break;
            }
        }
        Self { stream, buf }
    }

    async fn send_frame(&mut self, opcode: u8, payload: &[u8]) {
        self.try_send_frame(opcode, payload)
            .await
            .expect("ws send frame");
    }

    async fn try_send_frame(&mut self, opcode: u8, payload: &[u8]) -> std::io::Result<()> {
        let mut frame = Vec::with_capacity(14 + payload.len());
        frame.push(0x80 | (opcode & 0x0F));
        let len = payload.len();
        if len < 126 {
            frame.push(0x80 | (len as u8));
        } else if len <= u16::MAX as usize {
            frame.push(0x80 | 126);
            frame.extend_from_slice(&(len as u16).to_be_bytes());
        } else {
            frame.push(0x80 | 127);
            frame.extend_from_slice(&(len as u64).to_be_bytes());
        }
        let mask = [0x13u8, 0x37, 0x42, 0x99];
        frame.extend_from_slice(&mask);
        for (i, &b) in payload.iter().enumerate() {
            frame.push(b ^ mask[i & 3]);
        }
        self.stream.write_all(&frame).await
    }

    async fn ensure_bytes(&mut self, needed: usize) -> bool {
        let mut tmp = [0u8; 2048];
        while self.buf.len() < needed {
            match self.stream.read(&mut tmp).await {
                Ok(0) | Err(_) => return false,
                Ok(n) => self.buf.extend_from_slice(&tmp[..n]),
            }
        }
        true
    }

    async fn recv_frame(&mut self) -> Option<(u8, Vec<u8>)> {
        if !self.ensure_bytes(2).await {
            return None;
        }
        let b0 = self.buf[0];
        let b1 = self.buf[1];
        let opcode = b0 & 0x0F;
        let masked = (b1 & 0x80) != 0;
        let len_tag = b1 & 0x7F;
        let mut header_len = 2usize;
        let payload_len = if len_tag == 126 {
            header_len += 2;
            if !self.ensure_bytes(header_len).await {
                return None;
            }
            u16::from_be_bytes([self.buf[2], self.buf[3]]) as usize
        } else if len_tag == 127 {
            header_len += 8;
            if !self.ensure_bytes(header_len).await {
                return None;
            }
            u64::from_be_bytes(self.buf[2..10].try_into().unwrap()) as usize
        } else {
            len_tag as usize
        };
        if masked {
            header_len += 4;
        }
        if !self.ensure_bytes(header_len + payload_len).await {
            return None;
        }
        let mut data = self.buf[header_len..header_len + payload_len].to_vec();
        if masked {
            let m = &self.buf[header_len - 4..header_len];
            for (i, byte) in data.iter_mut().enumerate() {
                *byte ^= m[i & 3];
            }
        }
        self.buf.drain(..header_len + payload_len);
        Some((opcode, data))
    }
}

#[tokio::test]
async fn server_openai_anthropic_and_ws_responses() {
    let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
        .probe()
        .unwrap();
    let loader = Arc::new(SyntheticTestLoader::new());
    let supervisor = ModelSupervisor::start_with(
        loader,
        hw,
        "synthetic-dense".into(),
        ModelTarget::Synthetic(ArchitectureKind::DenseTransformer),
    )
    .await
    .expect("start supervisor");

    let srv_cfg = ServerConfig {
        ws_idle_timeout: Duration::from_millis(160),
        idle_unload_after: Duration::ZERO,
        ..ServerConfig::default()
    };
    let state = AppState::new(supervisor.clone(), srv_cfg);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let router = build_router(state);
    let srv_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await; // ignore: test server terminates on abort.
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // 1. OpenAI models & completions & chat with JSON schema constraint.
    let models_resp: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models_resp["data"][0]["id"], "synthetic-dense");

    let chat_resp: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "synthetic-dense",
            "messages": [{"role": "user", "content": "ok"}],
            "max_tokens": 256,
            "temperature": 0.0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "status",
                    "schema": {
                        "type": "object",
                        "properties": { "ok": { "type": "boolean" } },
                        "required": ["ok"],
                        "additionalProperties": false
                    }
                }
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let content_str = chat_resp["choices"][0]["message"]["content"]
        .as_str()
        .expect("chat json content");
    let parsed_schema_out: Value = serde_json::from_str(content_str)
        .unwrap_or_else(|e| panic!("valid schema output failed ({e}) for {content_str:?}"));
    assert!(parsed_schema_out["ok"].is_boolean());

    let chat_sse = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 6,
            "stream": true
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(chat_sse.contains("data: [DONE]"));

    let cmpl_resp: Value = client
        .post(format!("{base}/v1/completions"))
        .json(&json!({
            "prompt": "hello",
            "max_tokens": 6
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cmpl_resp["object"], "text_completion");

    // 2. Anthropic /v1/messages SSE strict sequence + count_tokens + exact overflow HTTP 400.
    let msg_sse = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "max_tokens": 6,
            "stream": true,
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let event_names: Vec<&str> = msg_sse
        .lines()
        .filter_map(|l| l.strip_prefix("event:"))
        .map(str::trim)
        .collect();
    assert_eq!(event_names.first().copied(), Some("message_start"));
    assert!(event_names.contains(&"content_block_start"));
    assert!(event_names.contains(&"content_block_stop"));
    let stop_idx = event_names.iter().position(|&e| e == "content_block_stop").unwrap();
    let msg_delta_idx = event_names.iter().position(|&e| e == "message_delta").unwrap();
    let msg_stop_idx = event_names.iter().position(|&e| e == "message_stop").unwrap();
    assert!(stop_idx < msg_delta_idx && msg_delta_idx < msg_stop_idx);

    let count_resp: Value = client
        .post(format!("{base}/v1/messages/count_tokens"))
        .json(&json!({
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(count_resp["input_tokens"].as_u64().unwrap() > 0);

    // Exceed tiny_dense max_seq_len (512).
    let long_prompt = "a".repeat(600);
    let overflow_http = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "max_tokens": 8,
            "messages": [{"role": "user", "content": long_prompt}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(overflow_http.status(), reqwest::StatusCode::BAD_REQUEST);
    let overflow_json: Value = overflow_http.json().await.unwrap();
    let overflow_msg = overflow_json["error"]["message"].as_str().unwrap();
    assert!(
        overflow_msg.starts_with("prompt is too long: ") && overflow_msg.ends_with(" > 512 maximum"),
        "unexpected overflow message: {overflow_msg}"
    );

    // 3. Lifecycle HTTP endpoints: unload -> transparent reload via count_tokens -> switch.
    let unload_resp: Value = client
        .post(format!("{base}/v1/models/unload"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(unload_resp["status"], "unloaded");

    let health_unloaded: Value = client
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health_unloaded["state"], "unloaded");

    let count_reloaded: Value = client
        .post(format!("{base}/v1/messages/count_tokens"))
        .json(&json!({
            "messages": [{"role": "user", "content": "wake"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(count_reloaded["input_tokens"].as_u64().unwrap() > 0);
    assert_eq!(supervisor.state(), SupervisorState::Serving);

    let sw_resp: Value = client
        .post(format!("{base}/v1/models/switch"))
        .json(&json!({ "model": "synthetic:moe", "id": "moe-live" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(sw_resp["model"], "moe-live");

    // 4. WebSocket /v1/responses: multiplexed stream_id, previous_response_id, cancel, slot cap, idle close unaffected by pings.
    let mut ws = WsClient::connect(addr, "/v1/responses").await;

    let req1 = json!({
        "type": "response.create",
        "stream_id": "s1",
        "response": { "input": "first turn", "max_output_tokens": 4 }
    });
    ws.send_frame(0x01, req1.to_string().as_bytes()).await;

    let mut first_response_id = None;
    while let Some((op, data)) = ws.recv_frame().await {
        if op == 0x01 {
            let ev: Value = serde_json::from_slice(&data).unwrap();
            assert_eq!(ev["stream_id"], "s1");
            if ev["type"] == "response.completed" {
                first_response_id = ev["response"]["id"].as_str().map(str::to_string);
                break;
            }
        }
    }
    let prev_id = first_response_id.expect("received first response id");

    // Follow-up using previous_response_id on numeric stream_id 3.
    let req2 = json!({
        "type": "response.create",
        "stream_id": 3,
        "response": {
            "input": "second turn",
            "previous_response_id": prev_id,
            "max_output_tokens": 4
        }
    });
    ws.send_frame(0x01, req2.to_string().as_bytes()).await;
    let mut saw_completed_2 = false;
    while let Some((op, data)) = ws.recv_frame().await {
        if op == 0x01 {
            let ev: Value = serde_json::from_slice(&data).unwrap();
            assert_eq!(ev["stream_id"], 3);
            if ev["type"] == "response.completed" {
                saw_completed_2 = true;
                break;
            }
        }
    }
    assert!(saw_completed_2);

    // Numeric stream_id == 32 exceeds max multiplexed stream slots (32).
    let bad_stream = json!({
        "type": "response.create",
        "stream_id": 32,
        "response": { "input": "oob", "max_output_tokens": 2 }
    });
    ws.send_frame(0x01, bad_stream.to_string().as_bytes()).await;
    let (op, data) = ws.recv_frame().await.expect("error frame");
    assert_eq!(op, 0x01);
    let err_ev: Value = serde_json::from_slice(&data).unwrap();
    assert_eq!(err_ev["type"], "error");
    assert_eq!(err_ev["error"]["code"], "invalid_stream_id");

    // Cancel path.
    let cancel_req = json!({
        "type": "response.create",
        "stream_id": "s_cancel",
        "response": { "input": "long", "max_output_tokens": 64 }
    });
    ws.send_frame(0x01, cancel_req.to_string().as_bytes()).await;
    ws.send_frame(
        0x01,
        json!({ "type": "response.cancel", "stream_id": "s_cancel" })
            .to_string()
            .as_bytes(),
    )
    .await;
    loop {
        let Some((op, data)) = ws.recv_frame().await else {
            panic!("unexpected ws close during cancel");
        };
        if op == 0x01 {
            let ev: Value = serde_json::from_slice(&data).unwrap();
            if matches!(
                ev["type"].as_str(),
                Some("response.cancelled" | "response.completed")
            ) {
                break;
            }
        }
    }

    // Idle close unaffected by pings: keep pinging every 35ms across > 160ms ws_idle_timeout.
    let mut saw_pong = false;
    let mut closed_by_idle = false;
    let deadline = tokio::time::Instant::now() + Duration::from_millis(600);
    while tokio::time::Instant::now() < deadline {
        if ws.try_send_frame(0x09, b"hb").await.is_err()
            || ws.try_send_frame(0x01, br#"{"type":"ping"}"#).await.is_err()
        {
            closed_by_idle = true;
            break;
        }
        match tokio::time::timeout(Duration::from_millis(45), ws.recv_frame()).await {
            Ok(Some((0x0A, _))) => saw_pong = true,
            Ok(Some((0x08, _))) | Ok(None) => {
                closed_by_idle = true;
                break;
            }
            Ok(Some((0x01, data))) => {
                let ev: Value = serde_json::from_slice(&data).unwrap_or(Value::Null);
                if ev["type"] == "pong" {
                    saw_pong = true;
                }
            }
            _ => {}
        }
    }
    assert!(saw_pong, "pings should receive pongs while idle");
    assert!(closed_by_idle, "idle timeout must close WS even while pings arrive");

    srv_handle.abort();
}

#[derive(Parser)]
struct Qwen4CliWrap {
    #[command(flatten)]
    qwen4: Qwen4CliArgs,
}

#[test]
fn qwen4_cli_sampling_detection_and_stats_contract() {
    assert_eq!(DEFAULT_L2_CAP_MB, 96);

    let defaults = Qwen4CliWrap::try_parse_from(["danlu"])
        .expect("default parse")
        .qwen4;
    assert_eq!(defaults.l2_cap_mb, DEFAULT_L2_CAP_MB);
    assert_eq!(defaults.top_k, 0);
    assert_eq!(defaults.top_p, 1.0);
    assert_eq!(defaults.repetition_penalty, 1.0);
    assert_eq!(defaults.seed, 0x4154_484E_4F52_0001);
    assert_eq!(
        defaults.to_sampling_params(0.0),
        Qwen4SamplingParams::default()
    );

    let custom = Qwen4CliWrap::try_parse_from([
        "danlu",
        "--top-k",
        "16",
        "--top-p",
        "0.85",
        "--repetition-penalty",
        "1.15",
        "--seed",
        "12345",
        "--l2-cap-mb",
        "64",
    ])
    .expect("custom parse")
    .qwen4;
    assert_eq!(custom.to_options().l2_cap_mb, 64);
    assert_eq!(
        custom.to_sampling_params(0.7),
        Qwen4SamplingParams {
            temperature: 0.7,
            top_k: 16,
            top_p: 0.85,
            repetition_penalty: 1.15,
            seed: 12345,
            ..Qwen4SamplingParams::default()
        }
    );

    let root = temp_test_dir("qwen4_detect");
    let qwen4_dir = root.join("qwen4_model");
    let llama_dir = root.join("llama_model");
    fs::create_dir_all(&qwen4_dir).unwrap();
    fs::create_dir_all(&llama_dir).unwrap();
    fs::write(
        qwen4_dir.join("config.json"),
        json!({
            "model_type": "qwen4_moe",
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "vocab_size": 1024
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        llama_dir.join("config.json"),
        json!({
            "model_type": "llama",
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "vocab_size": 1024
        })
        .to_string(),
    )
    .unwrap();

    assert!(is_qwen4_model_dir(&qwen4_dir));
    assert!(!is_qwen4_model_dir(&llama_dir));
    assert!(!is_qwen4_model_dir(&root.join("missing")));
    let _ = fs::remove_dir_all(&root); // ignore: temporary test directory cleanup.

    let stats = Qwen4RunStats {
        prompt_tokens: 12,
        generated_tokens: 32,
        ttft_ms: 9.5,
        decode_ms: 36.0,
        decode_tps: 888.88,
        active_bytes_per_token: 4_000_000,
        effective_bw_gb_s: 3.55,
        vram_used_bytes: 2 * 1024 * 1024 * 1024,
        vram_total_bytes: 32 * 1024 * 1024 * 1024,
        device_name: "Test Device".into(),
        sm_count: 64,
        measured_d2d_gb_s: 1500.0,
        theoretical_bw_gb_s: 1700.0,
        mean_accept_len: 4.0,
        decode_rounds: 8,
        true_round_ms: 4.5,
        profile: None,
    };
    let json_val = stats_to_json(&stats);
    assert_eq!(json_val["decode_rounds"], 8);
    assert_eq!(json_val["true_round_ms"], 4.5);
    assert_eq!(json_val["vram_used_gib"], 2.0);
    let dumped = json_val.to_string().to_lowercase();
    assert!(!dumped.contains("5090"));
    assert!(!dumped.contains("imput"));
}

#[test]
fn danlu_crate_has_zero_extrapolated_bench_refs() {
    fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
        if let Ok(rd) = fs::read_dir(dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    collect_rs(&p, out);
                } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
                    out.push(p);
                }
            }
        }
    }

    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs(&src_dir, &mut files);
    assert!(!files.is_empty());

    let pat_rtx_imp = concat!("rtx5090", "_imputation");
    let pat_imp_5090 = concat!("imputed_", "5090");
    let pat_spec_tps = concat!("5090_", "spec_tps");

    for path in files {
        let content = fs::read_to_string(&path).expect("read source file").to_lowercase();
        assert!(
            !content.contains(pat_rtx_imp)
                && !content.contains(pat_imp_5090)
                && !content.contains(pat_spec_tps),
            "forbidden imputed 5090 reference found in {}",
            path.display()
        );
        if path.file_name().and_then(|s| s.to_str()) == Some("qwen4_cli.rs") {
            assert!(
                !content.contains("5090") && !content.contains("imput"),
                "qwen4_cli.rs must contain zero 5090/imputation references"
            );
        }
    }
}

#[tokio::test]
async fn server_sampling_sse_schema_and_stop_truncation() {
    let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
        .probe()
        .unwrap();
    let loader = Arc::new(SyntheticTestLoader::new());
    let supervisor = ModelSupervisor::start_with(
        loader,
        hw,
        "synthetic-dense".into(),
        ModelTarget::Synthetic(ArchitectureKind::DenseTransformer),
    )
    .await
    .expect("start supervisor");

    let state = AppState::new(supervisor, ServerConfig::default());
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let router = build_router(state);
    let srv_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await; // ignore: test server terminates on abort.
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // Seeded OpenAI chat completion determinism across non-stream and SSE streaming.
    let mut chosen_seed = 42u64;
    let mut baseline_text = String::new();
    for cand_seed in 42u64..106u64 {
        let resp: Value = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({
                "model": "synthetic-dense",
                "messages": [{"role": "user", "content": "sample"}],
                "max_tokens": 16,
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 8,
                "seed": cand_seed
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let txt = resp["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .to_string();
        if txt.chars().count() >= 2 {
            chosen_seed = cand_seed;
            baseline_text = txt;
            break;
        }
    }
    assert!(
        baseline_text.chars().count() >= 2,
        "expected >= 2 chars from synthetic seeded generation"
    );

    let repeat_resp: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "synthetic-dense",
            "messages": [{"role": "user", "content": "sample"}],
            "max_tokens": 16,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 8,
            "seed": chosen_seed
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        repeat_resp["choices"][0]["message"]["content"].as_str(),
        Some(baseline_text.as_str())
    );

    let sse_text = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "synthetic-dense",
            "messages": [{"role": "user", "content": "sample"}],
            "max_tokens": 16,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 8,
            "seed": chosen_seed,
            "stream": true
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(sse_text.contains("data: [DONE]"));
    let mut streamed = String::new();
    for line in sse_text.lines() {
        let Some(payload) = line.strip_prefix("data:") else {
            continue;
        };
        let trimmed = payload.trim();
        if trimmed == "[DONE]" {
            continue;
        }
        let chunk: Value = serde_json::from_str(trimmed).unwrap();
        if let Some(delta) = chunk["choices"][0]["delta"]["content"].as_str() {
            streamed.push_str(delta);
        }
    }
    assert_eq!(streamed, baseline_text);

    // Stop sequence truncation on OpenAI /v1/chat/completions.
    let stop_char: String = baseline_text.chars().nth(1).unwrap().to_string();
    let expected_prefix: String = baseline_text
        .split_once(&stop_char)
        .map(|(head, _)| head.to_string())
        .unwrap_or_default();
    let stopped_resp: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "synthetic-dense",
            "messages": [{"role": "user", "content": "sample"}],
            "max_tokens": 16,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 8,
            "seed": chosen_seed,
            "stop": [stop_char]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(stopped_resp["choices"][0]["finish_reason"], "stop");
    let stopped_content = stopped_resp["choices"][0]["message"]["content"]
        .as_str()
        .unwrap();
    assert_eq!(stopped_content, expected_prefix);

    // Sampled JSON schema response_format check.
    let schema_resp: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "synthetic-dense",
            "messages": [{"role": "user", "content": "ok"}],
            "max_tokens": 256,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 8,
            "seed": 42,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "status",
                    "schema": {
                        "type": "object",
                        "properties": { "ok": { "type": "boolean" } },
                        "required": ["ok"],
                        "additionalProperties": false
                    }
                }
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let schema_str = schema_resp["choices"][0]["message"]["content"]
        .as_str()
        .expect("schema json string");
    let parsed_schema: Value = serde_json::from_str(schema_str).expect("valid schema json");
    assert!(parsed_schema["ok"].is_boolean());

    // Anthropic /v1/messages sampling + stop_sequences truncation.
    let mut anth_seed = 42u64;
    let mut anth_base = String::new();
    for cand_seed in 42u64..106u64 {
        let anth_resp: Value = client
            .post(format!("{base}/v1/messages"))
            .json(&json!({
                "max_tokens": 16,
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 8,
                "seed": cand_seed,
                "messages": [{"role": "user", "content": "sample"}]
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let txt = anth_resp["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .to_string();
        if txt.chars().count() >= 2 {
            anth_seed = cand_seed;
            anth_base = txt;
            break;
        }
    }
    assert!(anth_base.chars().count() >= 2);
    let anth_stop: String = anth_base.chars().nth(1).unwrap().to_string();
    let anth_prefix: String = anth_base
        .split_once(&anth_stop)
        .map(|(head, _)| head.to_string())
        .unwrap_or_default();
    let anth_stopped: Value = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "max_tokens": 16,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 8,
            "seed": anth_seed,
            "stop_sequences": [anth_stop],
            "messages": [{"role": "user", "content": "sample"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(anth_stopped["stop_reason"], "stop_sequence");
    assert_eq!(
        anth_stopped["content"][0]["text"].as_str(),
        Some(anth_prefix.as_str())
    );

    srv_handle.abort();
}

fn build_gguf_bytes_with_template(
    cfg: &ModelConfig,
    seed: u64,
    chat_template: Option<&str>,
    tag: &str,
) -> Vec<u8> {
    let base = build_synthetic_gguf_bytes(cfg, seed).expect("build synthetic gguf");
    let Some(tmpl) = chat_template else {
        return base;
    };
    let arch = GgufArchive::from_bytes(base).expect("parse synthetic gguf");
    let mut kv: Vec<(String, GgufMetaValue)> = arch
        .kv_metadata()
        .iter()
        .filter(|(k, _)| arch.kv_string_array(k).is_none())
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    kv.push((
        "tokenizer.chat_template".to_string(),
        GgufMetaValue::String(tmpl.to_string()),
    ));
    let kv_refs: Vec<(&str, GgufMetaValue)> =
        kv.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();

    let tok_arr = arch
        .kv_string_array("tokenizer.ggml.tokens")
        .map(|arr| arr.iter().map(String::as_str).collect::<Vec<_>>())
        .unwrap_or_default();
    let str_arrays: Vec<(&str, &[&str])> = if tok_arr.is_empty() {
        Vec::new()
    } else {
        vec![("tokenizer.ggml.tokens", tok_arr.as_slice())]
    };

    let names = arch.tensor_names();
    let mut tensor_storage: Vec<(&str, GgmlType, &[u64], &[u8])> = Vec::with_capacity(names.len());
    for name in names {
        let meta = arch.tensor_meta(name).expect("tensor meta");
        let gtype = meta.ggml_type.unwrap_or(GgmlType::F32);
        let bytes = arch.tensor_bytes(name).expect("tensor bytes");
        tensor_storage.push((name, gtype, meta.shape.as_slice(), bytes));
    }

    let tmp_dir = temp_test_dir(tag);
    let gguf_path = tmp_dir.join("out.gguf");
    write_gguf_file_with_arrays(&gguf_path, &kv_refs, &str_arrays, &tensor_storage)
        .expect("write gguf with chat_template");
    let bytes = fs::read(&gguf_path).expect("read gguf bytes");
    let _ = fs::remove_dir_all(&tmp_dir); // ignore: temp test dir cleanup.
    bytes
}

fn parse_metric_value(metrics_body: &str, name: &str) -> Option<f64> {
    for line in metrics_body.lines() {
        if let Some(rest) = line.strip_prefix(name)
            && rest.starts_with(' ')
        {
            return rest.trim().parse::<f64>().ok();
        }
    }
    None
}

#[tokio::test]
async fn server_auth_cors_metrics_and_tool_choice() {
    let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
        .probe()
        .unwrap();
    let loader = Arc::new(SyntheticTestLoader::new());
    let supervisor = ModelSupervisor::start_with(
        loader,
        hw,
        "synthetic-dense".into(),
        ModelTarget::Synthetic(ArchitectureKind::DenseTransformer),
    )
    .await
    .expect("start supervisor");

    let srv_cfg = ServerConfig {
        api_key: Some("sk-test-secret".into()),
        cors_enabled: true,
        cors_origins: vec!["https://ui.example".into()],
        default_loop_guard: true,
        ..ServerConfig::default()
    };
    let state = AppState::new(supervisor, srv_cfg);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let router = build_router(state);
    let srv_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await; // ignore: test server terminates on abort.
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // /health stays open without API key and returns CORS headers for allowed Origin.
    let health = client
        .get(format!("{base}/health"))
        .header("Origin", "https://ui.example")
        .send()
        .await
        .unwrap();
    assert_eq!(health.status(), reqwest::StatusCode::OK);
    assert_eq!(
        health
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("https://ui.example")
    );

    // OPTIONS preflight succeeds without API key.
    let preflight = client
        .request(reqwest::Method::OPTIONS, format!("{base}/v1/chat/completions"))
        .header("Origin", "https://ui.example")
        .send()
        .await
        .unwrap();
    assert_eq!(preflight.status(), reqwest::StatusCode::NO_CONTENT);
    assert_eq!(
        preflight
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("https://ui.example")
    );

    // Unauthenticated /v1/* and /metrics return 401.
    let unauth_models = client.get(format!("{base}/v1/models")).send().await.unwrap();
    assert_eq!(unauth_models.status(), reqwest::StatusCode::UNAUTHORIZED);
    let unauth_metrics = client.get(format!("{base}/metrics")).send().await.unwrap();
    assert_eq!(unauth_metrics.status(), reqwest::StatusCode::UNAUTHORIZED);
    let unauth_anth = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({ "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}] }))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth_anth.status(), reqwest::StatusCode::UNAUTHORIZED);
    let unauth_anth_json: Value = unauth_anth.json().await.unwrap();
    assert_eq!(unauth_anth_json["type"], "error");

    // Both x-api-key and Bearer auth work.
    let auth_xkey = client
        .get(format!("{base}/v1/models"))
        .header("x-api-key", "sk-test-secret")
        .send()
        .await
        .unwrap();
    assert_eq!(auth_xkey.status(), reqwest::StatusCode::OK);

    let weather_tool = json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": { "ok": { "type": "boolean" } },
                "required": ["ok"],
                "additionalProperties": false
            }
        }
    });

    // tool_choice: "none" must not return tool_calls.
    let tc_none: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("sk-test-secret")
        .json(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [weather_tool],
            "tool_choice": "none",
            "max_tokens": 12
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_ne!(tc_none["choices"][0]["finish_reason"], "tool_calls");
    assert!(tc_none["choices"][0]["message"]["tool_calls"].is_null());

    // tool_choice named function forces schema-constrained tool call.
    let tc_named: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("sk-test-secret")
        .json(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [weather_tool],
            "tool_choice": { "type": "function", "function": { "name": "get_weather" } },
            "max_tokens": 256,
            "temperature": 0.0
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        tc_named["choices"][0]["finish_reason"],
        "tool_calls",
        "tc_named body: {tc_named}"
    );
    let call0 = &tc_named["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(call0["function"]["name"], "get_weather");
    let parsed_args: Value =
        serde_json::from_str(call0["function"]["arguments"].as_str().unwrap()).unwrap();
    assert!(parsed_args["ok"].is_boolean());

    // tool_choice: "required" in SSE stream emits tool_calls delta + finish_reason tool_calls.
    let tc_sse = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("sk-test-secret")
        .json(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [weather_tool],
            "tool_choice": "required",
            "max_tokens": 256,
            "stream": true
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(tc_sse.contains("\"tool_calls\""));
    assert!(tc_sse.contains("\"finish_reason\":\"tool_calls\""));

    // Anthropic tool_choice {"type": "tool", "name": "get_weather"} emits tool_use block.
    let anth_tool = json!({
        "name": "get_weather",
        "input_schema": {
            "type": "object",
            "properties": { "ok": { "type": "boolean" } },
            "required": ["ok"],
            "additionalProperties": false
        }
    });
    let anth_tc: Value = client
        .post(format!("{base}/v1/messages"))
        .header("x-api-key", "sk-test-secret")
        .json(&json!({
            "max_tokens": 256,
            "tools": [anth_tool],
            "tool_choice": { "type": "tool", "name": "get_weather" },
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(anth_tc["stop_reason"], "tool_use");
    let blocks = anth_tc["content"].as_array().unwrap();
    assert!(blocks.iter().any(|b| b["type"] == "tool_use" && b["name"] == "get_weather"));

    // Prometheus /metrics reflects completed requests, token counts, and zero active requests.
    let metrics_text = client
        .get(format!("{base}/metrics"))
        .bearer_auth("sk-test-secret")
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(parse_metric_value(&metrics_text, "danlu_requests_total").unwrap() >= 4.0);
    assert!(parse_metric_value(&metrics_text, "danlu_prompt_tokens_total").unwrap() > 0.0);
    assert!(parse_metric_value(&metrics_text, "danlu_completion_tokens_total").unwrap() > 0.0);
    assert!(parse_metric_value(&metrics_text, "danlu_ttft_ms_count").unwrap() >= 4.0);
    assert_eq!(parse_metric_value(&metrics_text, "danlu_active_requests"), Some(0.0));
    assert_eq!(parse_metric_value(&metrics_text, "danlu_model_loaded"), Some(1.0));

    srv_handle.abort();
}

#[tokio::test]
async fn server_gguf_dir_template_thinking_budget_and_speculative_switch() {
    let root = temp_test_dir("spec_switch");
    let target_dir = root.join("target_gguf");
    let draft_dir = root.join("draft_gguf");
    let bad_draft_dir = root.join("bad_draft_gguf");
    fs::create_dir_all(&target_dir).unwrap();
    fs::create_dir_all(&draft_dir).unwrap();
    fs::create_dir_all(&bad_draft_dir).unwrap();

    let think_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant:\n{% if enable_thinking is not defined or enable_thinking %}<think>\n{% endif %}{% endif %}";
    let cfg = ModelConfig::tiny_dense();
    let target_bytes = build_gguf_bytes_with_template(&cfg, 0x1111, Some(think_template), "gguf_t");
    let draft_bytes = build_synthetic_gguf_bytes(&cfg, 0x2222).unwrap();
    let mut bad_cfg = ModelConfig::tiny_dense();
    bad_cfg.vocab_size = 512;
    let bad_draft_bytes = build_synthetic_gguf_bytes(&bad_cfg, 0x3333).unwrap();

    fs::write(target_dir.join("model.gguf"), &target_bytes).unwrap();
    fs::write(draft_dir.join("draft.gguf"), &draft_bytes).unwrap();
    fs::write(bad_draft_dir.join("bad_draft.gguf"), &bad_draft_bytes).unwrap();

    let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
        .probe()
        .unwrap();

    // Opening a directory containing .gguf extracts tokenizer.chat_template automatically.
    let loaded = LoadedModel::open_path_with_options(
        &target_dir,
        &hw,
        BackendPreference::Cpu,
        UnifiedOptions::default(),
    )
    .expect("open gguf directory");
    assert_eq!(loaded.gguf_chat_template(), Some(think_template));
    drop(loaded);

    let loader = Arc::new(LiveModelLoader {
        backend: BackendPreference::Cpu,
        ..LiveModelLoader::default()
    });
    let supervisor = ModelSupervisor::start_with(
        loader,
        hw,
        "target-gguf".into(),
        ModelTarget::Path(target_dir.clone()),
    )
    .await
    .expect("start target");

    let state = AppState::new(supervisor, ServerConfig::default());
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let router = build_router(state);
    let srv_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await; // ignore: test server terminates on abort.
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // Incompatible draft must fail 400 in prepare while preserving active model.
    let bad_sw = client
        .post(format!("{base}/v1/models/switch"))
        .json(&json!({
            "model": target_dir.display().to_string(),
            "draft": bad_draft_dir.display().to_string(),
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_sw.status(), reqwest::StatusCode::BAD_REQUEST);
    let health_after_bad: Value = client
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health_after_bad["state"], "serving");
    assert_eq!(health_after_bad["model"], "target-gguf");

    // Compatible standalone draft switch succeeds and activates speculative serving.
    let ok_sw = client
        .post(format!("{base}/v1/models/switch"))
        .json(&json!({
            "model": target_dir.display().to_string(),
            "draft": draft_dir.display().to_string(),
            "id": "spec-live"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(ok_sw.status(), reqwest::StatusCode::OK);
    let sw_json: Value = ok_sw.json().await.unwrap();
    assert_eq!(sw_json["model"], "spec-live");
    assert!(sw_json["draft"].is_string());

    // thinking_budget: 0 on a template that opens <think> triggers ThinkingBudgetReached header & metric.
    let chat_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "messages": [{"role": "user", "content": "hello"}],
            "enable_thinking": true,
            "thinking_budget": 0,
            "max_tokens": 12,
            "temperature": 0.0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(chat_resp.status(), reqwest::StatusCode::OK);
    assert_eq!(
        chat_resp
            .headers()
            .get("x-danlu-loop-event")
            .and_then(|v| v.to_str().ok()),
        Some("thinking_budget_reached")
    );
    let _chat_body: Value = chat_resp.json().await.unwrap();

    // Think-first deferred tool_choice: thinking_budget=0 closes </think> before schema constrains tool JSON.
    let ping_tool = json!({
        "type": "function",
        "function": {
            "name": "ping",
            "parameters": {
                "type": "object",
                "properties": { "ok": { "type": "boolean" } },
                "required": ["ok"],
                "additionalProperties": false
            }
        }
    });
    let think_tc_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "messages": [{"role": "user", "content": "ping"}],
            "tools": [ping_tool],
            "tool_choice": "required",
            "enable_thinking": true,
            "thinking_budget": 0,
            "max_tokens": 256,
            "temperature": 0.0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        think_tc_resp
            .headers()
            .get("x-danlu-loop-event")
            .and_then(|v| v.to_str().ok()),
        Some("thinking_budget_reached")
    );
    let think_tc_body: Value = think_tc_resp.json().await.unwrap();
    assert_eq!(
        think_tc_body["choices"][0]["finish_reason"],
        "tool_calls",
        "think_tc_body: {think_tc_body}"
    );
    assert_eq!(
        think_tc_body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "ping"
    );

    let metrics_text = client
        .get(format!("{base}/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(parse_metric_value(&metrics_text, "danlu_loop_thinking_budget_total").unwrap() >= 2.0);
    assert!(parse_metric_value(&metrics_text, "danlu_speculative_drafted_total").unwrap() > 0.0);

    srv_handle.abort();
    let _ = fs::remove_dir_all(&root); // ignore: temporary test directory cleanup.
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn live_loader_hf_mock_cache_offline_and_metadata_preflight() {
    let root = temp_test_dir("hf_loader");
    let cache_dir = root.join("hf_cache");
    fs::create_dir_all(&cache_dir).unwrap();

    let cfg = ModelConfig::tiny_dense();
    let target_gguf = Arc::new(build_synthetic_gguf_bytes(&cfg, 0x4444).unwrap());

    let bad_draft_cfg = Arc::new(
        json!({
            "model_type": "llama",
            "vocab_size": 512,
            "hidden_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 4
        })
        .to_string()
        .into_bytes(),
    );
    let tight_draft_cfg = Arc::new(
        json!({
            "model_type": "llama",
            "vocab_size": 256,
            "hidden_size": 8192,
            "num_hidden_layers": 32,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "intermediate_size": 28672
        })
        .to_string()
        .into_bytes(),
    );
    let dummy_weights = Arc::new(vec![0u8; 256]);
    let bad_weight_hits = Arc::new(AtomicUsize::new(0));
    let tight_weight_hits = Arc::new(AtomicUsize::new(0));

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");

    let tg_c = Arc::clone(&target_gguf);
    let bd_cfg_c = Arc::clone(&bad_draft_cfg);
    let td_cfg_c = Arc::clone(&tight_draft_cfg);
    let dw_c = Arc::clone(&dummy_weights);
    let bad_hits_srv = Arc::clone(&bad_weight_hits);
    let tight_hits_srv = Arc::clone(&tight_weight_hits);

    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let tg = Arc::clone(&tg_c);
            let bd_cfg = Arc::clone(&bd_cfg_c);
            let td_cfg = Arc::clone(&td_cfg_c);
            let dw = Arc::clone(&dw_c);
            let bad_hits = Arc::clone(&bad_hits_srv);
            let tight_hits = Arc::clone(&tight_hits_srv);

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
                let req_str = String::from_utf8_lossy(&buf);
                let mut parts = req_str.lines().next().unwrap_or("").split_whitespace();
                let method = parts.next().unwrap_or("GET");
                let req_path = parts.next().unwrap_or("/");
                let req_path = req_path.split('?').next().unwrap_or(req_path);

                let range_hdr = req_str.lines().find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.eq_ignore_ascii_case("range").then(|| v.trim().to_string())
                });

                let (ctype, body_bytes): (&str, Vec<u8>) = match req_path {
                    "/api/models/org/target/tree/main" => (
                        "application/json",
                        json!([{ "type": "file", "path": "model.gguf", "size": tg.len() }])
                            .to_string()
                            .into_bytes(),
                    ),
                    "/org/target/resolve/main/model.gguf" => ("application/octet-stream", (*tg).clone()),
                    "/api/models/org/bad-draft/tree/main" => (
                        "application/json",
                        json!([
                            { "type": "file", "path": "config.json", "size": bd_cfg.len() },
                            { "type": "file", "path": "model.safetensors", "size": dw.len() }
                        ])
                        .to_string()
                        .into_bytes(),
                    ),
                    "/org/bad-draft/resolve/main/config.json" => ("application/json", (*bd_cfg).clone()),
                    "/org/bad-draft/resolve/main/model.safetensors" => {
                        bad_hits.fetch_add(1, Ordering::SeqCst);
                        ("application/octet-stream", (*dw).clone())
                    }
                    "/api/models/org/tight-draft/tree/main" => (
                        "application/json",
                        json!([
                            { "type": "file", "path": "config.json", "size": td_cfg.len() },
                            { "type": "file", "path": "model.safetensors", "size": dw.len() }
                        ])
                        .to_string()
                        .into_bytes(),
                    ),
                    "/org/tight-draft/resolve/main/config.json" => ("application/json", (*td_cfg).clone()),
                    "/org/tight-draft/resolve/main/model.safetensors" => {
                        tight_hits.fetch_add(1, Ordering::SeqCst);
                        ("application/octet-stream", (*dw).clone())
                    }
                    _ => {
                        let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        let _ = sock.write_all(resp.as_bytes()).await; // ignore: loopback 404 response.
                        return;
                    }
                };

                if method == "HEAD" {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                        body_bytes.len()
                    );
                    let _ = sock.write_all(hdr.as_bytes()).await; // ignore: loopback HEAD response.
                    return;
                }

                if let Some(rval) = range_hdr.and_then(|s| s.strip_prefix("bytes=").map(str::to_string))
                    && let Some((a, b)) = rval.split_once('-')
                {
                    let start: usize = a.parse().unwrap_or(0);
                    let end: usize = b
                        .parse::<usize>()
                        .unwrap_or(body_bytes.len().saturating_sub(1))
                        .min(body_bytes.len().saturating_sub(1));
                    let slice = &body_bytes[start..=end];
                    let hdr = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{end}/{}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                        slice.len(),
                        body_bytes.len()
                    );
                    if sock.write_all(hdr.as_bytes()).await.is_ok() {
                        let _ = sock.write_all(slice).await; // ignore: loopback range body.
                    }
                    return;
                }

                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                    body_bytes.len()
                );
                if sock.write_all(hdr.as_bytes()).await.is_ok() {
                    let _ = sock.write_all(&body_bytes).await; // ignore: loopback body.
                }
            });
        }
    });

    let base_url = format!("http://{addr}");
    let pull_opts = PullOptions {
        base_url: base_url.clone(),
        concurrency: 2,
        segment_bytes: 64 * 1024,
        max_retries: 2,
        base_backoff_ms: 5,
        bearer_token: None,
    };
    let hw_cpu = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
        .probe()
        .unwrap();

    // 1. Metadata-only preflight rejects incompatible draft BEFORE downloading draft weights.
    let loader = LiveModelLoader {
        backend: BackendPreference::Cpu,
        resolve_opts: ResolveHfOptions {
            pull: pull_opts.clone(),
            cache_dir: cache_dir.clone(),
            offline: false,
            refresh: false,
        },
        strict_vram: false,
        ..LiveModelLoader::default()
    };
    let bad_target = ModelTarget::parse_with_draft("hf://org/target", Some("org/bad-draft"), false);
    let bad_err = match loader.prepare("hf-bad", &bad_target, &hw_cpu) {
        Err(e) => e,
        Ok(_) => panic!("expected vocab mismatch failure"),
    };
    assert!(matches!(bad_err, LifecycleError::PrepareFailed { .. }));
    assert!(bad_err.to_string().contains("vocab_size"));
    assert_eq!(
        bad_weight_hits.load(Ordering::SeqCst),
        0,
        "incompatible draft weights must not be downloaded"
    );

    // 2. strict_vram rejects tight/exceeded VRAM draft BEFORE downloading draft weights.
    let hw_1gb = SyntheticHardwareProbe::with_single_card(1, 16, (8, 9))
        .probe()
        .unwrap();
    let strict_loader = LiveModelLoader {
        strict_vram: true,
        ..loader.clone()
    };
    let tight_target =
        ModelTarget::parse_with_draft("hf://org/target", Some("org/tight-draft"), false);
    let strict_err = match strict_loader.prepare("hf-strict", &tight_target, &hw_1gb) {
        Err(e) => e,
        Ok(_) => panic!("expected strict_vram rejection"),
    };
    assert!(strict_err.to_string().contains("strict_vram"));
    assert_eq!(
        tight_weight_hits.load(Ordering::SeqCst),
        0,
        "strict_vram-rejected draft weights must not be downloaded"
    );

    // 3. Offline mode loads already-cached target without hitting server, and rejects uncached repo.
    srv.abort();
    let offline_loader = LiveModelLoader {
        backend: BackendPreference::Cpu,
        resolve_opts: ResolveHfOptions {
            pull: pull_opts,
            cache_dir: cache_dir.clone(),
            offline: true,
            refresh: false,
        },
        ..LiveModelLoader::default()
    };
    let cached_target = ModelTarget::parse("hf://org/target", false);
    let prepared = offline_loader
        .prepare("hf-cached", &cached_target, &hw_cpu)
        .expect("offline cache hit succeeds");
    let active = offline_loader
        .load(prepared, &hw_cpu)
        .expect("load cached target");
    assert_eq!(active.config.vocab_size, cfg.vocab_size);

    let uncached = ModelTarget::parse("hf://org/uncached", false);
    assert!(offline_loader.prepare("hf-miss", &uncached, &hw_cpu).is_err());

    let _ = fs::remove_dir_all(&root); // ignore: temp test directory cleanup.
}

#[tokio::test]
async fn openai_stream_options_usage_and_anthropic_multiturn_tool_history() {
    let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
        .probe()
        .unwrap();
    let loader = Arc::new(SyntheticTestLoader::new());
    let supervisor = ModelSupervisor::start_with(
        loader,
        hw,
        "synthetic-dense".into(),
        ModelTarget::Synthetic(ArchitectureKind::DenseTransformer),
    )
    .await
    .expect("start supervisor");

    let state = AppState::new(supervisor, ServerConfig::default());
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let router = build_router(state);
    let srv_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await; // ignore: test server stops on abort.
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // 1. OpenAI chat completions streaming with stream_options.include_usage=true + multi-turn tool history.
    let sse_text = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "synthetic-dense",
            "reasoning_effort": "low",
            "stream": true,
            "stream_options": { "include_usage": true },
            "max_tokens": 8,
            "temperature": 0.0,
            "messages": [
                { "role": "developer", "content": "Be brief." },
                { "role": "user", "content": "Read a.rs" },
                {
                    "role": "assistant",
                    "content": null,
                    "reasoning_content": "Calling read_file",
                    "tool_calls": [{
                        "id": "call_0",
                        "type": "function",
                        "function": { "name": "read_file", "arguments": "{\"path\":\"a.rs\"}" }
                    }]
                },
                { "role": "tool", "tool_call_id": "call_0", "name": "read_file", "content": "fn main() {}" }
            ]
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();

    let mut saw_usage_chunk = false;
    let mut saw_done = false;
    for line in sse_text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            saw_done = true;
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(data)
            && v["choices"].as_array().is_some_and(Vec::is_empty)
            && v["usage"]["prompt_tokens"].as_u64().is_some_and(|n| n > 0)
            && v["usage"]["total_tokens"].as_u64().is_some_and(|n| n > 0)
        {
            saw_usage_chunk = true;
        }
    }
    assert!(saw_usage_chunk, "missing final usage chunk in SSE: {sse_text}");
    assert!(saw_done, "missing [DONE] marker in SSE");

    // 2. Anthropic multi-turn tool_use + tool_result (array content + is_error) + count_tokens.
    let anth_tools = json!([{
        "name": "rf",
        "input_schema": { "type": "object" }
    }]);
    let anth_messages = json!([
        { "role": "user", "content": [{ "type": "text", "text": "a" }] },
        {
            "role": "assistant",
            "content": [
                { "type": "thinking", "thinking": "k" },
                { "type": "tool_use", "id": "t1", "name": "rf", "input": { "p": "a" } }
            ]
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "is_error": true,
                    "content": [{ "type": "text", "text": "e" }]
                },
                { "type": "text", "text": "b" }
            ]
        }
    ]);
    let count_resp: Value = client
        .post(format!("{base}/v1/messages/count_tokens"))
        .json(&json!({
            "model": "synthetic-dense",
            "system": [{ "type": "text", "text": "sys" }],
            "tools": anth_tools,
            "messages": anth_messages
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(count_resp["input_tokens"].as_u64().unwrap_or(0) > 10, "count_resp={count_resp}");

    let anth_resp: Value = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": "synthetic-dense",
            "max_tokens": 8,
            "temperature": 0.0,
            "system": [{ "type": "text", "text": "sys" }],
            "tools": anth_tools,
            "messages": anth_messages
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(anth_resp["type"], "message", "anth_resp={anth_resp}");
    assert_eq!(anth_resp["role"], "assistant");
    assert!(anth_resp["usage"]["input_tokens"].as_u64().unwrap_or(0) > 10);
    assert!(matches!(
        anth_resp["stop_reason"].as_str(),
        Some("end_turn" | "max_tokens" | "tool_use")
    ));

    // 3. HTTP POST /v1/responses (forced function_call) + GET /v1/responses/{id} + chained SSE function_call_output.
    let resp_tool = json!({
        "type": "function",
        "name": "ping",
        "parameters": {
            "type": "object",
            "properties": { "ok": { "type": "boolean" } },
            "required": ["ok"],
            "additionalProperties": false
        }
    });
    let r1: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "model": "synthetic-dense",
            "instructions": "Be brief.",
            "reasoning": { "effort": "low" },
            "input": "ping now",
            "tools": [resp_tool],
            "tool_choice": { "type": "function", "name": "ping" },
            "max_output_tokens": 256,
            "temperature": 0.0
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r1["object"], "response", "r1={r1}");
    let r1_id = r1["id"].as_str().expect("r1 id");
    let fc = r1["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["type"] == "function_call")
        .unwrap_or_else(|| panic!("expected function_call output item, got r1={r1}"));
    assert_eq!(fc["name"], "ping");
    let call_id = fc["call_id"].as_str().expect("call_id");
    let fc_args: Value = serde_json::from_str(fc["arguments"].as_str().unwrap()).unwrap();
    assert!(fc_args["ok"].is_boolean());

    let fetched: Value = client
        .get(format!("{base}/v1/responses/{r1_id}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(fetched["id"], r1_id);

    let missing = client
        .get(format!("{base}/v1/responses/resp_does_not_exist"))
        .send()
        .await
        .unwrap();
    assert_eq!(missing.status(), reqwest::StatusCode::NOT_FOUND);

    let r2_sse = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "model": "synthetic-dense",
            "previous_response_id": r1_id,
            "stream": true,
            "max_output_tokens": 8,
            "temperature": 0.0,
            "input": [{
                "type": "function_call_output",
                "call_id": call_id,
                "output": "pong"
            }]
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(r2_sse.contains("event: response.created"), "r2_sse={r2_sse}");
    assert!(r2_sse.contains("event: response.in_progress"), "r2_sse={r2_sse}");
    assert!(r2_sse.contains("event: response.completed"), "r2_sse={r2_sse}");

    srv_handle.abort();
}

#[tokio::test]
async fn agentic_server_hardening_telemetry_cancellation_and_ux() {
    // 1. CancelStream sets atomic flag on Drop.
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut cs = CancelStream::new(futures_util::stream::iter(vec![10u8, 20u8]), Arc::clone(&cancelled));
    assert!(!cancelled.load(Ordering::Relaxed));
    assert_eq!(cs.next().await, Some(10u8));
    assert!(!cancelled.load(Ordering::Relaxed));
    drop(cs);
    assert!(cancelled.load(Ordering::Relaxed));

    // 2. Start server with synthetic dense model.
    let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
        .probe()
        .unwrap();
    let loader = Arc::new(SyntheticTestLoader::new());
    let supervisor = ModelSupervisor::start_with(
        loader,
        hw.clone(),
        "synthetic-dense".into(),
        ModelTarget::Synthetic(ArchitectureKind::DenseTransformer),
    )
    .await
    .expect("start supervisor");

    let state = AppState::new(supervisor, ServerConfig::default());
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let router = build_router(state);
    let srv_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await; // ignore: test server stops on abort.
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // 3. Enriched /v1/models with all 4 context-window aliases and capability metadata.
    let models_json: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let m0 = &models_json["data"][0];
    assert_eq!(m0["mode"], "chat");
    assert_eq!(m0["max_model_len"], 512);
    assert_eq!(m0["context_length"], 512);
    assert_eq!(m0["context_window"], 512);
    assert_eq!(m0["meta"]["n_ctx"], 512);
    assert_eq!(m0["input_modalities"], json!(["text"]));
    assert_eq!(m0["output_modalities"], json!(["text"]));
    assert!(
        m0["supported_parameters"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|v| v == "parallel_tool_calls"))
    );

    // 4. OpenAI /v1/chat/completions usage details + omitted max_tokens (4096 default clamped cleanly).
    let chat_ok: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "synthetic-dense",
            "messages": [{"role": "user", "content": "hi"}],
            "store": false,
            "prompt_cache_key": "k-1",
            "parallel_tool_calls": true,
            "reasoning_effort": "none",
            "temperature": 0.0
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(chat_ok["usage"]["prompt_tokens_details"]["cached_tokens"].is_u64());
    assert!(chat_ok["usage"]["completion_tokens_details"]["reasoning_tokens"].is_u64());

    // 5. HTTP SSE disconnect cancels active stream cleanly and returns active_requests to 0.
    let mut sse_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "synthetic-dense",
            "messages": [{"role": "user", "content": "stream"}],
            "max_tokens": 128,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    let _first_chunk = sse_resp.chunk().await.unwrap();
    drop(sse_resp);
    let mut active_zero = false;
    for _ in 0..40 {
        let h: Value = client
            .get(format!("{base}/health"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        if h["active_requests"].as_u64() == Some(0) {
            active_zero = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    assert!(active_zero, "dropped SSE client should release active request");

    // 6. Anthropic /v1/messages/count_tokens + cache_read_input_tokens + x-should-retry: false on 400.
    let anth_count: Value = client
        .post(format!("{base}/v1/messages/count_tokens"))
        .json(&json!({
            "model": "synthetic-dense",
            "max_tokens": 64,
            "system": "Be terse.",
            "tools": [{ "name": "rf", "input_schema": { "type": "object" } }],
            "tool_choice": { "type": "auto" },
            "messages": [{"role": "user", "content": "count me"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(anth_count["input_tokens"].as_u64().unwrap_or(0) > 0);

    let anth_msg: Value = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(anth_msg["usage"]["cache_read_input_tokens"].is_u64());

    let bad_anth = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "max_tokens": 8,
            "tool_choice": "invalid_choice",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_anth.status(), reqwest::StatusCode::BAD_REQUEST);
    assert_eq!(
        bad_anth
            .headers()
            .get("x-should-retry")
            .and_then(|v| v.to_str().ok()),
        Some("false")
    );

    // 7. OpenAI /v1/responses hardening: previous_response_not_found, custom apply_patch, extra fields, 404 retry header.
    let missing_prev = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "previous_response_id": "resp_missing_999",
            "input": "hello"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(missing_prev.status(), reqwest::StatusCode::BAD_REQUEST);
    assert_eq!(
        missing_prev
            .headers()
            .get("x-should-retry")
            .and_then(|v| v.to_str().ok()),
        Some("false")
    );
    let missing_prev_json: Value = missing_prev.json().await.unwrap();
    assert_eq!(
        missing_prev_json["error"]["code"],
        "previous_response_not_found"
    );

    let not_found = client
        .get(format!("{base}/v1/responses/resp_missing_999"))
        .send()
        .await
        .unwrap();
    assert_eq!(not_found.status(), reqwest::StatusCode::NOT_FOUND);
    assert_eq!(
        not_found
            .headers()
            .get("x-should-retry")
            .and_then(|v| v.to_str().ok()),
        Some("false")
    );

    let custom_resp = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "model": "synthetic-dense",
            "store": false,
            "prompt_cache_key": "codex-key",
            "cache_control": { "type": "ephemeral" },
            "parallel_tool_calls": true,
            "reasoning": { "effort": "minimal", "encrypted_content": "enc_blob" },
            "tools": [{
                "type": "custom",
                "name": "apply_patch",
                "description": "Applies unified patch"
            }],
            "input": [
                { "type": "reasoning", "id": "rs_0", "encrypted_content": "enc_old", "summary": [] },
                { "role": "user", "content": "patch file" }
            ],
            "max_output_tokens": 8
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(custom_resp.status(), reqwest::StatusCode::OK);
    let custom_json: Value = custom_resp.json().await.unwrap();
    assert!(custom_json["usage"]["input_tokens_details"]["cached_tokens"].is_u64());
    assert!(custom_json["usage"]["output_tokens_details"]["reasoning_tokens"].is_u64());

    srv_handle.abort();

    // 8. Transient 503 attaches x-should-retry: true and Retry-After: 1.
    let fail_loader = Arc::new(SyntheticTestLoader::new());
    fail_loader.fail_load_for("m-fail");
    let fail_sup = ModelSupervisor::new_unloaded(
        fail_loader,
        hw,
        Some((
            "m-fail".to_string(),
            ModelTarget::Synthetic(ArchitectureKind::DenseTransformer),
        )),
    );
    let fail_router = build_router(AppState::new(fail_sup, ServerConfig::default()));
    let fail_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let fail_addr = fail_listener.local_addr().expect("addr");
    let fail_srv = tokio::spawn(async move {
        let _ = axum::serve(fail_listener, fail_router).await; // ignore: test server terminates on abort.
    });
    let err_503 = client
        .post(format!("http://{fail_addr}/v1/chat/completions"))
        .json(&json!({ "messages": [{"role": "user", "content": "hi"}] }))
        .send()
        .await
        .unwrap();
    assert_eq!(err_503.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        err_503
            .headers()
            .get("x-should-retry")
            .and_then(|v| v.to_str().ok()),
        Some("true")
    );
    assert_eq!(
        err_503
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok()),
        Some("1")
    );
    fail_srv.abort();

    // 9. normalize_tool_history: dangling tool_calls, whitespace tool content, thought retention & clearing, mid-turn system hoisting.
    let history = vec![
        ChatMessage::text("user", "turn 1"),
        ChatMessage {
            role: "assistant".to_string(),
            content: "done".to_string(),
            reasoning_content: Some("old thought".to_string()),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        },
        ChatMessage::text("user", "turn 2"),
        ChatMessage {
            role: "assistant".to_string(),
            content: String::new(),
            reasoning_content: Some("active cycle thought".to_string()),
            tool_calls: vec![
                ChatToolCall {
                    id: Some("c1".to_string()),
                    name: "read".to_string(),
                    arguments: json!({}),
                },
                ChatToolCall {
                    id: Some("c2".to_string()),
                    name: "write".to_string(),
                    arguments: json!({}),
                },
            ],
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "tool".to_string(),
            content: "   \n ".to_string(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: Some("c1".to_string()),
            name: Some("read".to_string()),
        },
        ChatMessage::text("system", "mid-turn policy update"),
    ];
    let normalized = normalize_tool_history(&history);
    assert_eq!(normalized[1].reasoning_content, None);
    assert_eq!(
        normalized[3].reasoning_content.as_deref(),
        Some("active cycle thought")
    );
    assert_eq!(normalized[4].content, "(no tool output)");
    assert_eq!(normalized[5].role, "tool");
    assert_eq!(normalized[5].tool_call_id.as_deref(), Some("c2"));
    assert_eq!(normalized[5].content, "Tool result missing");

    let strict_jinja = concat!(
        "{%- for m in messages -%}",
        "{%- if m.role == 'system' and not loop.first -%}",
        "{{ raise_exception('non-leading system') }}",
        "{%- endif -%}",
        "{{ m.role }}: {{ m.content }}\n",
        "{%- endfor -%}"
    );
    let tmpl = ResolvedChatTemplate {
        family: ChatTemplateFamily::Generic,
        jinja_source: Some(strict_jinja.to_string()),
        bos_token: String::new(),
        eos_token: String::new(),
    };
    let custom_tools = normalize_tools_for_template(&[json!({
        "type": "custom",
        "name": "apply_patch"
    })]);
    let rendered = render_chat_prompt(
        &tmpl,
        &normalized,
        &ChatRenderOptions {
            tools: Some(&custom_tools),
            ..ChatRenderOptions::default()
        },
    );
    assert!(rendered.contains("[System context]\nmid-turn policy update\n[/System context]"));

    // 10. tool_stream </think> strip & JSON salvage + chat_cli /verbosity & footer.
    let mut emitter = ToolStreamEmitter::new();
    let mut events = emitter.push_str("ok</think><tool_call>{\"name\":\"edit\",\"arguments\":{\"x\":1,}}</tool_call></think>");
    events.extend(emitter.finish());
    let txt: String = events
        .iter()
        .filter_map(|e| match e {
            ToolStreamEvent::TextDelta(s) => Some(s.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(txt, "ok");
    assert!(!STOPS.is_empty());
    let calls = emitter.into_completed_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments_value().unwrap(), json!({ "x": 1 }));

    let mut sess = ChatSession::new(None, true);
    assert_eq!(
        parse_slash_command("/verbosity everything"),
        Some(Ok(SlashCommand::SetVerbosity(ChatVerbosity::Everything)))
    );
    assert_eq!(
        sess.apply_command(&SlashCommand::SetVerbosity(ChatVerbosity::Everything)),
        SlashEffect::Output("Verbosity set to everything.".to_string())
    );
    let mut printer = ChatStreamPrinter::with_verbosity(false, sess.verbosity);
    let mut out = Vec::new();
    printer
        .push_event(&ToolStreamEvent::ReasoningDelta("r".to_string()), &mut out)
        .unwrap();
    printer
        .push_event(&ToolStreamEvent::TextDelta("a".to_string()), &mut out)
        .unwrap();
    printer.finish(&mut out).unwrap();
    assert!(String::from_utf8(out).unwrap().contains("[thinking]"));
    let footer = sess
        .format_turn_footer(&TurnSummary {
            model: "synthetic-dense".to_string(),
            prompt_tokens: 32,
            cached_tokens: 16,
            generated_tokens: 8,
            elapsed: Duration::from_millis(250),
            thinking_tokens: 3,
        })
        .expect("footer");
    assert!(footer.contains("synthetic-dense"));
    assert!(footer.contains("32/16/8 toks"));
}

#[tokio::test]
async fn ollama_shim_cache_diff_embeddings_rerank_ui_and_pool() {
    let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
        .probe()
        .unwrap();
    let loader = Arc::new(SyntheticTestLoader::new());
    let primary = ModelSupervisor::start_with(
        loader.clone(),
        hw.clone(),
        "primary-model".into(),
        ModelTarget::Synthetic(ArchitectureKind::DenseTransformer),
    )
    .await
    .expect("start primary");

    let pool = Arc::new(ModelPool::new(primary, loader, hw, 2));
    pool.register_model(
        "embed-helper".into(),
        ModelTarget::Synthetic(ArchitectureKind::DenseTransformer),
        true,
        true,
    )
    .await
    .expect("register pinned embed helper");

    let cfg = ServerConfig {
        ui_enabled: true,
        ..ServerConfig::default()
    };
    let state = AppState::with_pool(Arc::clone(&pool), cfg);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let router = build_router(state);
    let srv_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await; // ignore: test server terminates on abort.
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // 1. Embedded web UI on GET / and GET /ui (including gzip encoding).
    let ui_plain = client
        .get(format!("{base}/ui"))
        .header("Accept-Encoding", "identity")
        .send()
        .await
        .unwrap();
    assert_eq!(ui_plain.status(), reqwest::StatusCode::OK);
    let ui_html = ui_plain.text().await.unwrap();
    assert!(ui_html.contains("/v1/chat/completions"));

    let ui_root = client.get(format!("{base}/")).send().await.unwrap();
    assert_eq!(ui_root.status(), reqwest::StatusCode::OK);

    // 2. Multi-model /v1/models lists both co-resident models.
    let models_json: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ids: Vec<&str> = models_json["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v["id"].as_str())
        .collect();
    assert!(ids.contains(&"primary-model"));
    assert!(ids.contains(&"embed-helper"));

    // 3. Zero-KV /v1/embeddings (with Matryoshka dimension truncation + L2 norm) and /v1/rerank.
    let emb_resp: Value = client
        .post(format!("{base}/v1/embeddings"))
        .json(&json!({
            "model": "embed-helper",
            "input": ["alpha retrieval", "beta verification"],
            "dimensions": 16
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(emb_resp["model"], "embed-helper");
    let vec0 = emb_resp["data"][0]["embedding"].as_array().unwrap();
    assert_eq!(vec0.len(), 16);
    let norm: f64 = vec0
        .iter()
        .map(|v| v.as_f64().unwrap())
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    assert!((norm - 1.0).abs() < 1e-3, "expected unit norm, got {norm}");

    let rerank_resp: Value = client
        .post(format!("{base}/v1/rerank"))
        .json(&json!({
            "model": "primary-model",
            "query": "paged kv cache",
            "documents": ["doc zero", {"text": "doc one"}],
            "top_n": 2
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let rr = rerank_resp["results"].as_array().unwrap();
    assert_eq!(rr.len(), 2);
    assert!(rr[0]["relevance_score"].as_f64().unwrap() >= rr[1]["relevance_score"].as_f64().unwrap());

    // 4. Live KV-Cache Diff Debugger headers on cold miss vs prefix divergence.
    let long_prefix = "shared system prefix telemetry block ".repeat(6);
    let r_cold = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "primary-model",
            "prompt_cache_key": "sess-diff",
            "cache_control": {"type": "ephemeral"},
            "messages": [{"role": "user", "content": format!("{long_prefix} tail A")}],
            "max_tokens": 4
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_cold.headers().get("x-danlu-cache-hit-tokens").and_then(|v| v.to_str().ok()),
        Some("0")
    );
    assert_eq!(
        r_cold.headers().get("x-danlu-cache-miss-pos").and_then(|v| v.to_str().ok()),
        Some("0")
    );
    assert_eq!(
        r_cold.headers().get("x-danlu-cache-section").and_then(|v| v.to_str().ok()),
        Some("cold_tree")
    );

    let r_div = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "primary-model",
            "prompt_cache_key": "sess-diff",
            "messages": [{"role": "user", "content": format!("{long_prefix} tail B")}],
            "max_tokens": 4
        }))
        .send()
        .await
        .unwrap();
    let hit_toks: usize = r_div
        .headers()
        .get("x-danlu-cache-hit-tokens")
        .unwrap()
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    let miss_pos: usize = r_div
        .headers()
        .get("x-danlu-cache-miss-pos")
        .unwrap()
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!(hit_toks >= 32, "expected >= 32 hit tokens, got {hit_toks}");
    assert!(miss_pos >= hit_toks, "miss_pos={miss_pos} < hit_toks={hit_toks}");
    assert_eq!(
        r_div.headers().get("x-danlu-cache-miss-reason").and_then(|v| v.to_str().ok()),
        Some("token_mismatch")
    );
    assert_eq!(
        r_div.headers().get("x-danlu-cache-section").and_then(|v| v.to_str().ok()),
        Some("token_divergence")
    );

    // 5. Ollama /api/* drop-in endpoints.
    let ver: Value = client
        .get(format!("{base}/api/version"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(ver["version"].as_str().is_some());

    let tags: Value = client
        .get(format!("{base}/api/tags"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(!tags["models"].as_array().unwrap().is_empty());

    let ps: Value = client
        .get(format!("{base}/api/ps"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(!ps["models"].as_array().unwrap().is_empty());

    let show: Value = client
        .post(format!("{base}/api/show"))
        .json(&json!({ "model": "primary-model" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let caps = show["capabilities"].as_array().unwrap();
    assert!(caps.iter().any(|c| c == "completion"));
    assert!(caps.iter().any(|c| c == "tools"));
    assert!(caps.iter().any(|c| c == "thinking"));
    assert!(show["model_info"].is_object());

    // Ollama /api/chat defaults to stream: true with application/x-ndjson.
    let chat_ndjson_resp = client
        .post(format!("{base}/api/chat"))
        .json(&json!({
            "model": "primary-model",
            "messages": [{"role": "user", "content": "hi"}],
            "options": { "num_predict": 6, "temperature": 0.0 }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        chat_ndjson_resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("application/x-ndjson")
    );
    let ndjson_body = chat_ndjson_resp.text().await.unwrap();
    let frames: Vec<Value> = ndjson_body
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<Value>(l).expect("valid ndjson line"))
        .collect();
    assert!(!frames.is_empty());
    let last_frame = frames.last().unwrap();
    assert_eq!(last_frame["done"], true);
    assert!(last_frame["total_duration"].is_u64());
    assert!(last_frame["prompt_eval_duration"].is_u64());
    assert!(last_frame["eval_duration"].is_u64());

    // Ollama /api/embed supports both string and Vec<string>.
    let embed_single: Value = client
        .post(format!("{base}/api/embed"))
        .json(&json!({
            "model": "embed-helper",
            "input": "single text"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(embed_single["embeddings"].as_array().unwrap().len(), 1);

    let embed_batch: Value = client
        .post(format!("{base}/api/embed"))
        .json(&json!({
            "model": "embed-helper",
            "input": ["one", "two"]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(embed_batch["embeddings"].as_array().unwrap().len(), 2);

    // Ollama /api/generate with keep_alive: 0 unloads the target model after completion.
    let gen_resp: Value = client
        .post(format!("{base}/api/generate"))
        .json(&json!({
            "model": "primary-model",
            "prompt": "hello",
            "stream": false,
            "keep_alive": 0,
            "options": { "num_predict": 4 }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(gen_resp["done"], true);
    assert!(gen_resp["total_duration"].is_u64());

    let mut unloaded = false;
    for _ in 0..40 {
        let h: Value = client
            .get(format!("{base}/health"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        if h["state"] == "unloaded" {
            unloaded = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    assert!(unloaded, "keep_alive=0 should unload model");

    srv_handle.abort();
}

#[test]
fn eval_cli_harness_hw_profile_roundtrip_and_ser_parser() {
    let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
        .probe()
        .unwrap();
    let mut model = LoadedModel::synthetic_tiny(ArchitectureKind::DenseTransformer, &hw).unwrap();
    let report = run_eval_on_model(
        &mut model,
        &EvalConfig {
            suite: EvalSuite::All,
            corpus_text: None,
            max_eval_tokens: 20,
            max_gen_tokens: 32,
        },
    )
    .unwrap();
    assert!(report.ppl.as_ref().is_some_and(|p| p.perplexity.is_finite()));
    assert!(report.bf16_kld.as_ref().is_some_and(|k| k.mean_kl >= 0.0));
    assert!(report.ruler.as_ref().is_some_and(|r| r.schema_valid == 3));
    assert_eq!(report.bfcl.as_ref().map(|b| b.passed), Some(2));

    let root = temp_test_dir("hw_prof");
    let profile_path = root.join("hw_profile.json");
    let prof = run_hw_profile_benchmark(true).expect("fast hw profile");
    assert!(prof.bw_eff_gbps > 0.0);
    assert!(prof.t_launch_us >= 0.0);
    prof.save_to(&profile_path).unwrap();
    let reloaded = HwProfile::load_from(&profile_path).unwrap();
    assert_eq!(prof.schema_version, reloaded.schema_version);
    assert_eq!(prof.device_name, reloaded.device_name);
    assert_eq!(prof.backend, reloaded.backend);
    assert_eq!(prof.m_gemv_to_mt, reloaded.m_gemv_to_mt);
    assert_eq!(prof.m_mt_to_mma, reloaded.m_mt_to_mma);
    for (label, expected, actual) in [
        ("bw_eff_gbps", prof.bw_eff_gbps, reloaded.bw_eff_gbps),
        ("t_launch_us", prof.t_launch_us, reloaded.t_launch_us),
        ("l_intercept_us", prof.l_intercept_us, reloaded.l_intercept_us),
        ("l_slope_b_us", prof.l_slope_b_us, reloaded.l_slope_b_us),
        ("l_slope_t_us", prof.l_slope_t_us, reloaded.l_slope_t_us),
    ] {
        let tol = 1e-12 * expected.abs().max(actual.abs()).max(1.0);
        assert!(
            (expected - actual).abs() <= tol,
            "{label} mismatch after JSON roundtrip: {expected} vs {actual}"
        );
    }
    let _ = fs::remove_dir_all(&root); // ignore: temp dir cleanup.

    assert_eq!(parse_ser_spec("4:0.05").unwrap(), (4, 0.05));
    assert!(parse_ser_spec("0:0.1").is_err());
    assert!(parse_ser_spec("2:1.5").is_err());
}

#[tokio::test]
async fn server_turn_cache_ephemeral_isolation_and_checkpoint_endpoints() {
    use danlu_runtime::disk_checkpoint::{CheckpointSalt, SlotCheckpointPayload};
    use danlu_sched::radix::CachePriority;

    let ckpt_dir = temp_test_dir("srv_ckpt");
    let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
        .probe()
        .unwrap();
    let loader = Arc::new(SyntheticTestLoader::new());
    let supervisor = ModelSupervisor::start_with(
        loader,
        hw,
        "synthetic-dense".into(),
        ModelTarget::Synthetic(ArchitectureKind::DenseTransformer),
    )
    .await
    .expect("start supervisor");

    let srv_cfg = ServerConfig {
        api_key: Some("test-ckpt-secret".into()),
        disk_cache_gb: 1,
        disk_cache_dir: Some(ckpt_dir.clone()),
        ..ServerConfig::default()
    };
    let state = AppState::new(supervisor, srv_cfg);

    // Seed a synthetic disk checkpoint to test REST listing and deletion.
    let salt = CheckpointSalt {
        model_id: "synthetic-dense".into(),
        arch: "DenseTransformer".into(),
        kv_codec: "cpu-f32".into(),
        num_layers: 2,
        hidden_size: 64,
        max_seq_len: 512,
        quant_tag: "Silu-2".into(),
    };
    let make_payload = |toks: Vec<u32>| SlotCheckpointPayload {
        backend_kind: 0,
        tokens: toks,
        seq_len: 4,
        num_pages: 1,
        k_pages: vec![1, 2, 3, 4],
        v_pages: vec![5, 6, 7, 8],
        gdn_conv: Vec::new(),
        gdn_s: Vec::new(),
        hq_residual: Vec::new(),
    };
    let meta1 = state
        .disk_checkpoints
        .as_ref()
        .unwrap()
        .lock()
        .unwrap()
        .put(&salt, &make_payload(vec![10, 11, 12, 13]))
        .unwrap()
        .expect("checkpoint 1 written");

    let cache_tracker_ref = Arc::clone(&state.cache_tracker);
    let store_ref = state.disk_checkpoints.as_ref().unwrap().clone();
    let router = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let srv_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await; // ignore: test server aborts on exit.
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // 1. Auth enforcement on /v1/cache/checkpoints + GET/DELETE lifecycle.
    let unauth_ckpt = client
        .get(format!("{base}/v1/cache/checkpoints"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth_ckpt.status(), reqwest::StatusCode::UNAUTHORIZED);

    let list_res: Value = client
        .get(format!("{base}/v1/cache/checkpoints"))
        .bearer_auth("test-ckpt-secret")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list_res["enabled"], true);
    assert_eq!(list_res["count"], 1);
    assert_eq!(list_res["checkpoints"][0]["id"], meta1.id);

    let del_one = client
        .delete(format!("{base}/v1/cache/checkpoints/{}", meta1.id))
        .bearer_auth("test-ckpt-secret")
        .send()
        .await
        .unwrap();
    assert_eq!(del_one.status(), reqwest::StatusCode::OK);
    let del_one_body: Value = del_one.json().await.unwrap();
    assert_eq!(del_one_body["deleted"], true);

    store_ref
        .lock()
        .unwrap()
        .put(&salt, &make_payload(vec![20, 21, 22, 23]))
        .unwrap()
        .expect("checkpoint 2");
    store_ref
        .lock()
        .unwrap()
        .put(&salt, &make_payload(vec![30, 31, 32, 33]))
        .unwrap()
        .expect("checkpoint 3");
    let del_all: Value = client
        .delete(format!("{base}/v1/cache/checkpoints"))
        .bearer_auth("test-ckpt-secret")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(del_all["cleared"], 2);

    // 2. Multi-turn /v1/chat/completions exact token turn cache (miss -> hit despite client think stripping).
    let turn1_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("test-ckpt-secret")
        .json(&json!({
            "model": "synthetic-dense",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 6,
            "temperature": 0.0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(turn1_resp.status(), reqwest::StatusCode::OK);
    assert_eq!(
        turn1_resp
            .headers()
            .get("x-danlu-turn-cache")
            .and_then(|v| v.to_str().ok()),
        Some("miss")
    );
    assert_eq!(
        turn1_resp
            .headers()
            .get("x-danlu-cache-class")
            .and_then(|v| v.to_str().ok()),
        Some("normal")
    );
    let turn1_body: Value = turn1_resp.json().await.unwrap();
    let asst_content = turn1_body["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    let completion_cnt = turn1_body["usage"]["completion_tokens"].as_u64().unwrap_or(0);
    if completion_cnt > 0 {
        let turn2_resp = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth("test-ckpt-secret")
            .json(&json!({
                "model": "synthetic-dense",
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": format!("  <think>client noise</think>\n{asst_content}  ")},
                    {"role": "user", "content": "Follow up"}
                ],
                "max_tokens": 4,
                "temperature": 0.0
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(turn2_resp.status(), reqwest::StatusCode::OK);
        assert_eq!(
            turn2_resp
                .headers()
                .get("x-danlu-turn-cache")
                .and_then(|v| v.to_str().ok()),
            Some("hit")
        );
    }

    // 3. Explicit ephemeral header + automatic <512-token side-request isolation when >=4096 warm prefix exists.
    let explicit_eph = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("test-ckpt-secret")
        .header("X-Danlu-Cache-Class", "ephemeral")
        .json(&json!({
            "model": "synthetic-dense",
            "messages": [{"role": "user", "content": "summarize title"}],
            "max_tokens": 2,
            "temperature": 0.0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(explicit_eph.status(), reqwest::StatusCode::OK);
    assert_eq!(
        explicit_eph
            .headers()
            .get("x-danlu-cache-class")
            .and_then(|v| v.to_str().ok()),
        Some("ephemeral")
    );

    let warm_tokens: Vec<u32> = (0u32..4096u32).map(|i| (i % 199) + 10).collect();
    {
        let mut tracker = cache_tracker_ref.lock().unwrap();
        let _ = tracker.diagnose_and_record(
            "synthetic-dense",
            false,
            &warm_tokens,
            CachePriority::SessionAffinity,
            Some("agent-session"),
        ); // ignore: seeding warm prefix for side-request isolation test.
        assert!(tracker.has_warm_prefix("synthetic-dense", 4096));
    }

    let auto_side = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("test-ckpt-secret")
        .json(&json!({
            "model": "synthetic-dense",
            "messages": [{"role": "user", "content": "short classifier call"}],
            "max_tokens": 2,
            "temperature": 0.0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(auto_side.status(), reqwest::StatusCode::OK);
    assert_eq!(
        auto_side
            .headers()
            .get("x-danlu-cache-class")
            .and_then(|v| v.to_str().ok()),
        Some("ephemeral")
    );
    assert!(
        cache_tracker_ref
            .lock()
            .unwrap()
            .has_warm_prefix("synthetic-dense", 4096)
    );

    let metrics_text = client
        .get(format!("{base}/metrics"))
        .bearer_auth("test-ckpt-secret")
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        metrics_text.contains("danlu_disk_checkpoint_spills_total 5\n"),
        "expected spills_total=5 (3 seeded + 2 non-ephemeral turns) in metrics:\n{metrics_text}"
    );
    assert!(
        metrics_text.contains("danlu_disk_checkpoint_hits_total 1\n"),
        "expected disk_checkpoint_hits_total=1 in metrics:\n{metrics_text}"
    );
    assert!(
        metrics_text.contains("danlu_turn_cache_hits_total 1\n"),
        "expected turn_cache_hits_total=1 in metrics:\n{metrics_text}"
    );
    assert!(
        metrics_text.contains("danlu_ephemeral_requests_total 2\n"),
        "expected ephemeral_requests_total=2 in metrics:\n{metrics_text}"
    );

    srv_handle.abort();
    let _ = fs::remove_dir_all(&ckpt_dir); // ignore: temp dir cleanup.
}



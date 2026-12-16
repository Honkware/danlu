use crate::commands::probe_hardware;
use anyhow::{Result, bail};
use axum::body::Body;
use axum::http::header::{CONTENT_ENCODING, CONTENT_TYPE, VARY};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::Response;
use crossterm::cursor::{Hide, MoveTo, Show};
use crossterm::event::{self, Event, KeyCode, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    Clear, ClearType, EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode,
    enable_raw_mode,
};
use danlu_ir::vram::HostHardwareProfile;
use std::collections::HashMap;
use std::io::{self, IsTerminal, Write as _};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PrometheusSnapshot {
    pub requests_total: u64,
    pub requests_errors: u64,
    pub active_requests: u64,
    pub prompt_tokens_total: u64,
    pub completion_tokens_total: u64,
    pub ttft_ms_sum: f64,
    pub ttft_observations: u64,
    pub speculative_drafted_total: u64,
    pub speculative_accepted_total: u64,
    pub active_slots: u64,
    pub max_slots: u64,
    pub model_loaded: bool,
    pub cache_hits_total: u64,
    pub cache_misses_total: u64,
    pub cache_hit_tokens_total: u64,
    pub cache_prompt_tokens_total: u64,
    pub turn_cache_hits_total: u64,
    pub turn_cache_misses_total: u64,
    pub loop_thinking_broken_total: u64,
    pub loop_thinking_budget_total: u64,
    pub loop_repetition_stop_total: u64,
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub host_ram_bytes: u64,
    pub device_name: Option<String>,
    pub model_name: Option<String>,
}

impl PrometheusSnapshot {
    pub fn kv_hit_pct(&self) -> f64 {
        if self.cache_prompt_tokens_total > 0 {
            (self.cache_hit_tokens_total as f64 * 100.0) / (self.cache_prompt_tokens_total as f64)
        } else {
            let total = self.cache_hits_total + self.cache_misses_total;
            if total > 0 {
                (self.cache_hits_total as f64 * 100.0) / (total as f64)
            } else {
                0.0
            }
        }
    }

    pub fn spec_acceptance_pct(&self) -> f64 {
        if self.speculative_drafted_total > 0 {
            (self.speculative_accepted_total as f64 * 100.0)
                / (self.speculative_drafted_total as f64)
        } else {
            0.0
        }
    }

    pub fn mean_ttft_ms(&self) -> f64 {
        if self.ttft_observations > 0 {
            self.ttft_ms_sum / (self.ttft_observations as f64)
        } else {
            0.0
        }
    }

    pub fn turn_cache_hit_pct(&self) -> f64 {
        let total = self.turn_cache_hits_total + self.turn_cache_misses_total;
        if total > 0 {
            (self.turn_cache_hits_total as f64 * 100.0) / (total as f64)
        } else {
            0.0
        }
    }
}

fn parse_prom_label(labels: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    let start = labels.find(&needle)? + needle.len();
    let rest = &labels[start..];
    let mut out = String::new();
    let mut escaped = false;
    for ch in rest.chars() {
        if escaped {
            out.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

pub fn parse_prometheus_metrics(body: &str) -> PrometheusSnapshot {
    let mut vals: HashMap<&str, f64> = HashMap::new();
    let mut device_name: Option<String> = None;
    let mut model_name: Option<String> = None;
    for line in body.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let Some((name_part, val_part)) = t.rsplit_once(char::is_whitespace) else {
            continue;
        };
        let metric_name = name_part.split('{').next().unwrap_or(name_part).trim();
        if metric_name == "danlu_device_info"
            && let Some((_, labels)) = name_part.split_once('{')
        {
            device_name = parse_prom_label(labels, "name").filter(|s| !s.is_empty());
            model_name = parse_prom_label(labels, "model").filter(|s| !s.is_empty() && s != "none");
        }
        if let Ok(v) = val_part.trim().parse::<f64>() {
            vals.insert(metric_name, v);
        }
    }

    let get_u64 = |k: &str| vals.get(k).copied().unwrap_or(0.0).max(0.0) as u64;
    let get_f64 = |k: &str| vals.get(k).copied().unwrap_or(0.0);

    PrometheusSnapshot {
        requests_total: get_u64("danlu_requests_total"),
        requests_errors: get_u64("danlu_requests_errors_total"),
        active_requests: get_u64("danlu_active_requests"),
        prompt_tokens_total: get_u64("danlu_prompt_tokens_total"),
        completion_tokens_total: get_u64("danlu_completion_tokens_total"),
        ttft_ms_sum: get_f64("danlu_ttft_ms_sum"),
        ttft_observations: get_u64("danlu_ttft_ms_count"),
        speculative_drafted_total: get_u64("danlu_speculative_drafted_total"),
        speculative_accepted_total: get_u64("danlu_speculative_accepted_total"),
        active_slots: get_u64("danlu_active_slots"),
        max_slots: get_u64("danlu_max_slots"),
        model_loaded: get_u64("danlu_model_loaded") > 0,
        cache_hits_total: get_u64("danlu_cache_hits_total"),
        cache_misses_total: get_u64("danlu_cache_misses_total"),
        cache_hit_tokens_total: get_u64("danlu_cache_hit_tokens_total"),
        cache_prompt_tokens_total: get_u64("danlu_cache_prompt_tokens_total"),
        turn_cache_hits_total: get_u64("danlu_turn_cache_hits_total"),
        turn_cache_misses_total: get_u64("danlu_turn_cache_misses_total"),
        loop_thinking_broken_total: get_u64("danlu_loop_thinking_broken_total"),
        loop_thinking_budget_total: get_u64("danlu_loop_thinking_budget_total"),
        loop_repetition_stop_total: get_u64("danlu_loop_repetition_stop_total"),
        vram_used_bytes: get_u64("danlu_vram_used_bytes"),
        vram_total_bytes: get_u64("danlu_vram_total_bytes"),
        host_ram_bytes: get_u64("danlu_host_ram_bytes"),
        device_name,
        model_name,
    }
}

fn pct_bar(pct: f64, width: usize) -> String {
    let clamped = pct.clamp(0.0, 100.0);
    let filled = ((clamped / 100.0) * (width as f64)).round() as usize;
    let filled = filled.min(width);
    format!("{}{}", "#".repeat(filled), ".".repeat(width - filled))
}

pub fn render_top_frame(
    url: &str,
    snap: &PrometheusSnapshot,
    hw: &HostHardwareProfile,
    prev_completion_tokens: Option<u64>,
    dt_secs: f64,
) -> String {
    let tok_s = match prev_completion_tokens {
        Some(prev) if dt_secs > 0.0 => {
            snap.completion_tokens_total.saturating_sub(prev) as f64 / dt_secs
        }
        _ => 0.0,
    };
    let gib = 1024.0 * 1024.0 * 1024.0;
    let ram_gib = if snap.host_ram_bytes > 0 {
        (snap.host_ram_bytes as f64) / gib
    } else {
        (hw.total_ram_bytes as f64) / gib
    };
    let (vram_used_gib, vram_total_gib, gpu_name) = if snap.vram_total_bytes > 0 {
        (
            (snap.vram_used_bytes as f64) / gib,
            (snap.vram_total_bytes as f64) / gib,
            snap.device_name.as_deref().unwrap_or("GPU"),
        )
    } else if let Some(c) = hw.cards.first() {
        let total = (c.total_vram_bytes as f64) / gib;
        let free = (c.free_vram_bytes as f64) / gib;
        ((total - free).max(0.0), total, c.name.as_str())
    } else {
        (0.0, 0.0, snap.device_name.as_deref().unwrap_or("CPU-only"))
    };
    let vram_pct = if vram_total_gib > 0.0 {
        (vram_used_gib * 100.0 / vram_total_gib).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let model_label = snap.model_name.as_deref().unwrap_or("none");

    let mut out = String::with_capacity(896);
    out.push_str(&format!("=== danlu top ({url}) ===\n"));
    out.push_str(&format!(
        "Model:      {model_label} ({})\n",
        if snap.model_loaded { "SERVING" } else { "UNLOADED" }
    ));
    out.push_str(&format!(
        "Device:     {gpu_name} | Host RAM: {ram_gib:.1} GiB\n"
    ));
    out.push_str(&format!(
        "VRAM/Mem:   [{}] {:5.1}%  ({vram_used_gib:.2}/{vram_total_gib:.2} GiB)\n",
        pct_bar(vram_pct, 20),
        vram_pct
    ));
    out.push_str(&format!(
        "Engine:     Slots {}/{} | Active Reqs {} | Total Reqs {} (err {})\n",
        snap.active_slots,
        snap.max_slots,
        snap.active_requests,
        snap.requests_total,
        snap.requests_errors
    ));
    out.push_str(&format!(
        "Throughput: {tok_s:.2} tok/s | Mean TTFT: {:.2} ms | Tokens: prompt={} comp={}\n",
        snap.mean_ttft_ms(),
        snap.prompt_tokens_total,
        snap.completion_tokens_total
    ));
    out.push_str(&format!(
        "KV Prefix:  [{}] {:5.1}%  ({}/{} toks)\n",
        pct_bar(snap.kv_hit_pct(), 20),
        snap.kv_hit_pct(),
        snap.cache_hit_tokens_total,
        snap.cache_prompt_tokens_total
    ));
    out.push_str(&format!(
        "Spec/Turn:  Spec [{spec_bar}] {:5.1}% ({}/{}) | Turn [{turn_bar}] {:5.1}%\n",
        snap.spec_acceptance_pct(),
        snap.speculative_accepted_total,
        snap.speculative_drafted_total,
        snap.turn_cache_hit_pct(),
        spec_bar = pct_bar(snap.spec_acceptance_pct(), 12),
        turn_bar = pct_bar(snap.turn_cache_hit_pct(), 12),
    ));
    out.push_str(&format!(
        "LoopGuard:  think_broken={} think_budget={} rep_stop={}\n",
        snap.loop_thinking_broken_total,
        snap.loop_thinking_budget_total,
        snap.loop_repetition_stop_total
    ));
    out
}

struct AltScreenGuard {
    active: bool,
}

impl AltScreenGuard {
    fn enter(enable: bool) -> Result<Self> {
        if !enable {
            return Ok(Self { active: false });
        }
        enable_raw_mode()?;
        let mut out = io::stdout();
        execute!(out, EnterAlternateScreen, Hide, Clear(ClearType::All))?;
        Ok(Self { active: true })
    }
}

impl Drop for AltScreenGuard {
    fn drop(&mut self) {
        if self.active {
            let mut out = io::stdout();
            let _ = execute!(out, Show, LeaveAlternateScreen); // ignore: best-effort terminal restore on drop.
            let _ = disable_raw_mode(); // ignore: best-effort raw-mode restore on drop.
        }
    }
}

pub async fn top_cmd(
    url: &str,
    interval_ms: u64,
    api_key: Option<&str>,
    once: bool,
) -> Result<()> {
    let base = url.trim_end_matches('/');
    let metrics_url = format!("{base}/metrics");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()?;
    let hw = probe_hardware(false);
    let interval = Duration::from_millis(interval_ms.clamp(100, 30_000));
    let interactive = !once && io::stdout().is_terminal();
    let _guard = AltScreenGuard::enter(interactive)?;

    let mut prev_comp: Option<u64> = None;
    let mut prev_at = Instant::now();
    let mut last_snap: Option<PrometheusSnapshot> = None;

    loop {
        let mut req = client.get(&metrics_url);
        if let Some(key) = api_key.filter(|k| !k.is_empty()) {
            req = req.bearer_auth(key);
        }
        let fetch_res: Result<String> = match req.send().await {
            Ok(resp) if resp.status().is_success() => resp.text().await.map_err(Into::into),
            Ok(resp) => Err(anyhow::anyhow!(
                "{metrics_url} returned HTTP {}",
                resp.status()
            )),
            Err(e) => Err(anyhow::anyhow!(e).context(format!("fetch {metrics_url}"))),
        };

        let mut frame = match fetch_res {
            Ok(body) => {
                let snap = parse_prometheus_metrics(&body);
                let dt = prev_at.elapsed().as_secs_f64();
                let rendered = render_top_frame(base, &snap, &hw, prev_comp, dt);
                prev_comp = Some(snap.completion_tokens_total);
                prev_at = Instant::now();
                last_snap = Some(snap);
                rendered
            }
            Err(err) => {
                if once {
                    bail!(err);
                }
                let mut f = if let Some(ref s) = last_snap {
                    render_top_frame(base, s, &hw, prev_comp, 0.0)
                } else {
                    format!("=== danlu top ({base}) ===\n")
                };
                f.push_str(&format!("\nReconnecting... ({err})\n"));
                f
            }
        };
        if interactive {
            frame.push_str("\nKeys: [q] quit   [r] refresh\n");
        }

        let mut stdout = io::stdout().lock();
        if interactive {
            execute!(stdout, MoveTo(0, 0), Clear(ClearType::All))?;
            for line in frame.lines() {
                write!(stdout, "{line}\r\n")?;
            }
        } else {
            write!(stdout, "{frame}")?;
        }
        stdout.flush()?;

        if once {
            break;
        }
        if interactive {
            let deadline = Instant::now() + interval;
            let mut should_quit = false;
            while Instant::now() < deadline {
                let rem = deadline.saturating_duration_since(Instant::now());
                let step = rem.min(Duration::from_millis(50));
                if event::poll(step)?
                    && let Event::Key(k) = event::read()?
                {
                    match (k.code, k.modifiers) {
                        (KeyCode::Char('q') | KeyCode::Esc, _) => {
                            should_quit = true;
                            break;
                        }
                        (KeyCode::Char('c'), m) if m.contains(KeyModifiers::CONTROL) => {
                            should_quit = true;
                            break;
                        }
                        (KeyCode::Char('r'), _) => break,
                        _ => {}
                    }
                }
            }
            if should_quit {
                break;
            }
        } else {
            tokio::select! {
                _ = tokio::time::sleep(interval) => {}
                _ = tokio::signal::ctrl_c() => break,
            }
        }
    }
    Ok(())
}

pub const EMBEDDED_UI_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>danlu Console</title>
<style>
:root{--bg:#0d1117;--panel:#161b22;--border:#30363d;--text:#e6edf3;--muted:#8b949e;--accent:#58a6ff;--user:#1f6feb;--think:#1b222c}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 ui-sans-serif,system-ui,-apple-system,sans-serif;display:flex;flex-direction:column;height:100vh}
header{display:flex;align-items:center;justify-content:space-between;padding:10px 16px;background:var(--panel);border-bottom:1px solid var(--border);gap:12px}
header h1{margin:0;font-size:15px;letter-spacing:.04em;text-transform:uppercase}
.controls{display:flex;gap:8px;align-items:center;font-size:12px;color:var(--muted)}
select,input,button,textarea{background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px 10px;font:inherit}
button{cursor:pointer;background:var(--panel)}
button.primary{background:var(--accent);color:#0b1017;border-color:var(--accent);font-weight:600}
main{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:12px;max-width:920px;width:100%;margin:0 auto}
.msg{padding:10px 14px;border-radius:8px;border:1px solid var(--border);background:var(--panel);white-space:pre-wrap;word-break:break-word}
.msg.user{align-self:flex-end;background:var(--user);border-color:var(--user);max-width:82%}
.msg.assistant{align-self:stretch}
.think{background:var(--think);border-left:2px solid var(--muted);padding:6px 10px;margin-bottom:8px;color:var(--muted);font-family:ui-monospace,SFMono-Regular,monospace;font-size:12px}
footer{padding:12px 16px;background:var(--panel);border-top:1px solid var(--border)}
form{display:flex;gap:8px;max-width:920px;margin:0 auto}
textarea{flex:1;resize:none;min-height:42px;max-height:140px}
</style>
</head>
<body>
<header>
  <h1>danlu</h1>
  <div class="controls">
    <span id="model-badge">loading...</span>
    <label>Temp <input id="temp" type="number" step="0.1" min="0" max="2" value="0.6" style="width:62px"></label>
    <label><input id="think" type="checkbox" checked> Think</label>
    <button id="clear-btn" type="button">Clear</button>
  </div>
</header>
<main id="log"></main>
<footer>
  <form id="chat-form">
    <textarea id="prompt" placeholder="Message danlu... (Enter to send, Shift+Enter for newline)"></textarea>
    <button class="primary" id="send-btn" type="submit">Send</button>
  </form>
</footer>
<script>
const logEl=document.getElementById('log'),form=document.getElementById('chat-form'),promptEl=document.getElementById('prompt');
const modelBadge=document.getElementById('model-badge'),tempEl=document.getElementById('temp'),thinkEl=document.getElementById('think');
let history=[];
async function refreshModels(){
  try{const r=await fetch('/v1/models');const d=await r.json();modelBadge.textContent=(d.data&&d.data[0]&&d.data[0].id)||'danlu';}
  catch(_){modelBadge.textContent='offline';}
}
refreshModels();
document.getElementById('clear-btn').onclick=()=>{history=[];logEl.innerHTML='';};
promptEl.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();form.requestSubmit();}});
function addMsg(role){const el=document.createElement('div');el.className='msg '+role;logEl.appendChild(el);logEl.scrollTop=logEl.scrollHeight;return el;}
form.addEventListener('submit',async e=>{
  e.preventDefault();
  const txt=promptEl.value.trim();if(!txt)return;
  promptEl.value='';
  history.push({role:'user',content:txt});
  addMsg('user').textContent=txt;
  const box=addMsg('assistant');
  let thinkElBox=null,ansEl=document.createElement('div');box.appendChild(ansEl);
  let full='',reason='';
  const res=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({messages:history,stream:true,temperature:parseFloat(tempEl.value)||0,enable_thinking:thinkEl.checked})});
  if(!res.ok){ansEl.textContent='HTTP '+res.status+': '+(await res.text());return;}
  const reader=res.body.getReader(),dec=new TextDecoder();let buf='';
  while(true){
    const {value,done}=await reader.read();if(done)break;
    buf+=dec.decode(value,{stream:true});
    const lines=buf.split('\n');buf=lines.pop()||'';
    for(const line of lines){
      if(!line.startsWith('data:'))continue;
      const payload=line.slice(5).trim();if(!payload||payload==='[DONE]')continue;
      try{
        const obj=JSON.parse(payload),d=obj.choices&&obj.choices[0]&&obj.choices[0].delta;
        if(!d)continue;
        if(d.reasoning_content){
          if(!thinkElBox){thinkElBox=document.createElement('div');thinkElBox.className='think';box.insertBefore(thinkElBox,ansEl);}
          reason+=d.reasoning_content;thinkElBox.textContent=reason;
        }
        if(d.content){full+=d.content;ansEl.textContent=full;}
        logEl.scrollTop=logEl.scrollHeight;
      }catch(_){}
    }
  }
  history.push({role:'assistant',content:full});
});
</script>
</body>
</html>"#;

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Encodes `raw` into a valid RFC-1952 gzip byte stream using uncompressed DEFLATE stored blocks.
pub fn gzip_stored(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() + 32);
    // Gzip header: ID1, ID2, CM=8 (deflate), FLG=0, MTIME=0, XFL=0, OS=255.
    out.extend_from_slice(&[0x1F, 0x8B, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0xFF]);
    let chunks: Vec<&[u8]> = if raw.is_empty() {
        vec![&[][..]]
    } else {
        raw.chunks(65_535).collect()
    };
    for (idx, chunk) in chunks.iter().enumerate() {
        let is_final = u8::from(idx + 1 == chunks.len());
        out.push(is_final);
        let len = chunk.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    let crc = crc32_ieee(raw);
    let isize_u32 = (raw.len() as u64 & 0xFFFF_FFFF) as u32;
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&isize_u32.to_le_bytes());
    out
}

static GZIPPED_UI_BYTES: OnceLock<Vec<u8>> = OnceLock::new();

pub fn serve_ui_html(req_headers: &HeaderMap) -> Response {
    let accepts_gzip = req_headers
        .get(axum::http::header::ACCEPT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|enc| enc.contains("gzip"));

    if accepts_gzip {
        let gz = GZIPPED_UI_BYTES.get_or_init(|| gzip_stored(EMBEDDED_UI_HTML.as_bytes()));
        let mut resp = Response::new(Body::from(gz.clone()));
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            CONTENT_TYPE,
            HeaderValue::from_static("text/html; charset=utf-8"),
        );
        resp.headers_mut()
            .insert(CONTENT_ENCODING, HeaderValue::from_static("gzip"));
        resp.headers_mut()
            .insert(VARY, HeaderValue::from_static("Accept-Encoding"));
        resp
    } else {
        let mut resp = Response::new(Body::from(EMBEDDED_UI_HTML));
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            CONTENT_TYPE,
            HeaderValue::from_static("text/html; charset=utf-8"),
        );
        resp.headers_mut()
            .insert(VARY, HeaderValue::from_static("Accept-Encoding"));
        resp
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use danlu_ir::vram::{HardwareProbe, SyntheticHardwareProbe};

    #[test]
    fn parse_prometheus_and_render_top_frame() {
        let raw = "\
# HELP danlu_requests_total Total
# TYPE danlu_requests_total counter
danlu_requests_total 10
danlu_requests_errors_total 1
danlu_active_requests 2
danlu_prompt_tokens_total 500
danlu_completion_tokens_total 200
danlu_ttft_ms_sum 100.000
danlu_ttft_ms_count 4
danlu_speculative_drafted_total 50
danlu_speculative_accepted_total 40
danlu_active_slots 1
danlu_max_slots 4
danlu_model_loaded 1
danlu_cache_hits_total 8
danlu_cache_misses_total 2
danlu_cache_hit_tokens_total 300
danlu_cache_prompt_tokens_total 500
";
        let snap = parse_prometheus_metrics(raw);
        assert_eq!(snap.requests_total, 10);
        assert_eq!(snap.active_slots, 1);
        assert!(snap.model_loaded);
        assert!((snap.kv_hit_pct() - 60.0).abs() < 1e-6);
        assert!((snap.spec_acceptance_pct() - 80.0).abs() < 1e-6);
        assert!((snap.mean_ttft_ms() - 25.0).abs() < 1e-6);

        let hw = SyntheticHardwareProbe::with_single_card(0, 32, (8, 9))
            .probe()
            .unwrap();
        let frame = render_top_frame("http://127.0.0.1:8080", &snap, &hw, Some(150), 2.0);
        assert!(frame.contains("SERVING"));
        assert!(frame.contains("25.00 tok/s"));
        assert!(frame.contains("60.0%"));
        assert!(frame.contains("80.0%"));
    }

    #[test]
    fn gzip_stored_emits_valid_rfc1952_frame() {
        let gz = gzip_stored(EMBEDDED_UI_HTML.as_bytes());
        assert_eq!(&gz[..3], &[0x1F, 0x8B, 0x08]);
        let n = gz.len();
        let tail_size = u32::from_le_bytes([gz[n - 4], gz[n - 3], gz[n - 2], gz[n - 1]]);
        assert_eq!(tail_size as usize, EMBEDDED_UI_HTML.len());
    }
}

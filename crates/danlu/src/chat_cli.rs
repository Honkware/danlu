use crate::chat_template::ChatMessage;
use crate::tool_stream::ToolStreamEvent;
use std::fmt::Write as _;
use std::io::{self, Write};
use std::time::Duration;

pub const SLASH_HELP: &str = concat!(
    "Commands:\n",
    "  /clear           Clear conversation turns while keeping the system prompt\n",
    "  /system <text>   Replace the active system prompt\n",
    "  /thinking        Toggle thinking mode (or pass /thinking on|off)\n",
    "  /verbosity <lvl> Set output verbosity (quiet|default|everything)\n",
    "  /temp <val>      Set sampling temperature (e.g. /temp 0.6)\n",
    "  /max-tokens <n>  Set maximum tokens generated per turn\n",
    "  /retry           Regenerate the last assistant response\n",
    "  /save <path>     Save conversation transcript to a JSON file\n",
    "  /load <path>     Load conversation transcript from a JSON file\n",
    "  /stats           Show active session settings and cumulative token stats\n",
    "  /help            Show this command summary\n",
    "  /exit, /quit     Leave interactive chat\n",
);

pub const SLASH_COMMAND_NAMES: &[&str] = &[
    "/clear",
    "/system",
    "/thinking",
    "/verbosity",
    "/temp",
    "/max-tokens",
    "/retry",
    "/save",
    "/load",
    "/stats",
    "/help",
    "/exit",
    "/quit",
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChatVerbosity {
    Quiet,
    #[default]
    Default,
    Everything,
}

impl ChatVerbosity {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Quiet => "quiet",
            Self::Default => "default",
            Self::Everything => "everything",
        }
    }

    pub const fn shows_thinking(self) -> bool {
        !matches!(self, Self::Quiet)
    }

    pub const fn shows_footer(self) -> bool {
        !matches!(self, Self::Quiet)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TurnSummary {
    pub model: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub generated_tokens: usize,
    pub elapsed: Duration,
    pub thinking_tokens: usize,
}

pub fn format_turn_footer(verbosity: ChatVerbosity, summary: &TurnSummary) -> Option<String> {
    if !verbosity.shows_footer() {
        return None;
    }
    let secs = summary.elapsed.as_secs_f64();
    let tps = if secs > 0.0 {
        summary.generated_tokens as f64 / secs
    } else {
        0.0
    };
    let line = if verbosity == ChatVerbosity::Everything && summary.thinking_tokens > 0 {
        format!(
            "[{} | {}/{}/{} toks (think {}) | {:.1} tok/s | {:.2}s]",
            summary.model,
            summary.prompt_tokens,
            summary.cached_tokens,
            summary.generated_tokens,
            summary.thinking_tokens,
            tps,
            secs,
        )
    } else {
        format!(
            "[{} | {}/{}/{} toks | {:.1} tok/s | {:.2}s]",
            summary.model,
            summary.prompt_tokens,
            summary.cached_tokens,
            summary.generated_tokens,
            tps,
            secs,
        )
    };
    Some(line)
}

#[derive(Clone, Debug, PartialEq)]
pub enum SlashCommand {
    Clear,
    SetSystem(String),
    ToggleThinking(Option<bool>),
    SetVerbosity(ChatVerbosity),
    SetTemp(f32),
    SetMaxTokens(u32),
    Retry,
    Save(String),
    Load(String),
    Stats,
    Help,
    Exit,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SlashEffect {
    Output(String),
    SetTemp(f32),
    SetMaxTokens(u32),
    Retry,
    Save(String),
    Load(String),
    Stats,
    Exit,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatSession {
    pub system_prompt: Option<String>,
    pub enable_thinking: bool,
    pub verbosity: ChatVerbosity,
    pub turns: Vec<ChatMessage>,
}

impl ChatSession {
    pub fn new(system_prompt: Option<String>, enable_thinking: bool) -> Self {
        let system_prompt = system_prompt.and_then(|s| {
            let t = s.trim();
            (!t.is_empty()).then(|| t.to_string())
        });
        Self {
            system_prompt,
            enable_thinking,
            verbosity: ChatVerbosity::Default,
            turns: Vec::new(),
        }
    }

    pub fn format_turn_footer(&self, summary: &TurnSummary) -> Option<String> {
        format_turn_footer(self.verbosity, summary)
    }

    pub fn push_user(&mut self, content: impl Into<String>) {
        self.turns.push(ChatMessage::text("user", content));
    }

    pub fn push_assistant(&mut self, content: impl Into<String>) {
        self.turns.push(ChatMessage::text("assistant", content));
    }

    pub fn clear(&mut self) {
        self.turns.clear();
    }

    pub fn set_system(&mut self, prompt: impl Into<String>) {
        let text = prompt.into();
        let trimmed = text.trim();
        self.system_prompt = (!trimmed.is_empty()).then(|| trimmed.to_string());
    }

    pub fn messages(&self) -> Vec<ChatMessage> {
        let mut out = Vec::with_capacity(self.turns.len() + usize::from(self.system_prompt.is_some()));
        if let Some(sys) = self.system_prompt.as_ref().filter(|s| !s.is_empty()) {
            out.push(ChatMessage::text("system", sys.clone()));
        }
        out.extend(self.turns.iter().cloned());
        out
    }

    pub fn apply_command(&mut self, cmd: &SlashCommand) -> SlashEffect {
        match cmd {
            SlashCommand::Clear => {
                self.clear();
                SlashEffect::Output("Conversation cleared.".to_string())
            }
            SlashCommand::SetSystem(text) => {
                self.set_system(text.clone());
                SlashEffect::Output("System prompt updated.".to_string())
            }
            SlashCommand::ToggleThinking(explicit) => {
                self.enable_thinking = explicit.unwrap_or(!self.enable_thinking);
                let state = if self.enable_thinking {
                    "enabled"
                } else {
                    "disabled"
                };
                SlashEffect::Output(format!("Thinking {state}."))
            }
            SlashCommand::SetVerbosity(level) => {
                self.verbosity = *level;
                SlashEffect::Output(format!("Verbosity set to {}.", level.as_str()))
            }
            SlashCommand::SetTemp(t) => SlashEffect::SetTemp(*t),
            SlashCommand::SetMaxTokens(n) => SlashEffect::SetMaxTokens(*n),
            SlashCommand::Retry => SlashEffect::Retry,
            SlashCommand::Save(path) => SlashEffect::Save(path.clone()),
            SlashCommand::Load(path) => SlashEffect::Load(path.clone()),
            SlashCommand::Stats => SlashEffect::Stats,
            SlashCommand::Help => SlashEffect::Output(SLASH_HELP.trim_end().to_string()),
            SlashCommand::Exit => SlashEffect::Exit,
        }
    }

    pub fn pop_last_exchange(&mut self) -> Option<String> {
        if matches!(self.turns.last(), Some(m) if m.role == "assistant") {
            self.turns.pop();
        }
        if matches!(self.turns.last(), Some(m) if m.role == "user") {
            self.turns.pop().map(|m| m.content)
        } else {
            None
        }
    }
}

pub fn chat_history_path() -> Option<std::path::PathBuf> {
    if let Some(dir) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        return Some(std::path::PathBuf::from(dir).join("danlu").join("chat_history"));
    }
    if let Some(dir) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        return Some(std::path::PathBuf::from(dir).join("danlu").join("chat_history"));
    }
    for var in ["HOME", "USERPROFILE"] {
        if let Some(home) = std::env::var_os(var).filter(|v| !v.is_empty()) {
            return Some(
                std::path::PathBuf::from(home)
                    .join(".cache")
                    .join("danlu")
                    .join("chat_history"),
            );
        }
    }
    None
}

pub struct SlashCompleter;

impl rustyline::completion::Completer for SlashCompleter {
    type Candidate = rustyline::completion::Pair;

    fn complete(
        &self,
        line: &str,
        pos: usize,
        _ctx: &rustyline::Context<'_>,
    ) -> rustyline::Result<(usize, Vec<Self::Candidate>)> {
        let prefix = &line[..pos];
        if !prefix.starts_with('/') || prefix.contains(char::is_whitespace) {
            return Ok((0, Vec::new()));
        }
        let matches = SLASH_COMMAND_NAMES
            .iter()
            .filter(|cmd| cmd.starts_with(prefix))
            .map(|cmd| rustyline::completion::Pair {
                display: (*cmd).to_string(),
                replacement: (*cmd).to_string(),
            })
            .collect();
        Ok((0, matches))
    }
}

impl rustyline::hint::Hinter for SlashCompleter {
    type Hint = String;
}

impl rustyline::highlight::Highlighter for SlashCompleter {}

impl rustyline::validate::Validator for SlashCompleter {}

impl rustyline::Helper for SlashCompleter {}

pub fn parse_slash_command(line: &str) -> Option<Result<SlashCommand, String>> {
    let trimmed = line.trim();
    if !trimmed.starts_with('/') {
        return None;
    }

    let (head, rest) = match trimmed.split_once(char::is_whitespace) {
        Some((h, r)) => (h, r.trim()),
        None => (trimmed, ""),
    };

    Some(match head {
        "/clear" => Ok(SlashCommand::Clear),
        "/system" => {
            if rest.is_empty() {
                Err("usage: /system <text>".to_string())
            } else {
                Ok(SlashCommand::SetSystem(rest.to_string()))
            }
        }
        "/thinking" => match rest.to_ascii_lowercase().as_str() {
            "" => Ok(SlashCommand::ToggleThinking(None)),
            "on" | "true" | "1" => Ok(SlashCommand::ToggleThinking(Some(true))),
            "off" | "false" | "0" => Ok(SlashCommand::ToggleThinking(Some(false))),
            _ => Err("usage: /thinking [on|off]".to_string()),
        },
        "/verbosity" => match rest.to_ascii_lowercase().as_str() {
            "quiet" => Ok(SlashCommand::SetVerbosity(ChatVerbosity::Quiet)),
            "default" => Ok(SlashCommand::SetVerbosity(ChatVerbosity::Default)),
            "everything" => Ok(SlashCommand::SetVerbosity(ChatVerbosity::Everything)),
            _ => Err("usage: /verbosity <quiet|default|everything>".to_string()),
        },
        "/temp" | "/temperature" => match rest.parse::<f32>() {
            Ok(v) if v.is_finite() && (0.0..=5.0).contains(&v) => Ok(SlashCommand::SetTemp(v)),
            _ => Err("usage: /temp <0.0..5.0>".to_string()),
        },
        "/max-tokens" => match rest.parse::<u32>() {
            Ok(n) if n > 0 => Ok(SlashCommand::SetMaxTokens(n)),
            _ => Err("usage: /max-tokens <positive integer>".to_string()),
        },
        "/retry" => Ok(SlashCommand::Retry),
        "/save" => {
            if rest.is_empty() {
                Err("usage: /save <path.json>".to_string())
            } else {
                Ok(SlashCommand::Save(rest.to_string()))
            }
        }
        "/load" => {
            if rest.is_empty() {
                Err("usage: /load <path.json>".to_string())
            } else {
                Ok(SlashCommand::Load(rest.to_string()))
            }
        }
        "/stats" => Ok(SlashCommand::Stats),
        "/help" => Ok(SlashCommand::Help),
        "/exit" | "/quit" => Ok(SlashCommand::Exit),
        other => Err(format!("unknown command {other} (try /help)")),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamSection {
    Idle,
    Thinking,
    Answer,
}

pub struct ChatStreamPrinter {
    use_color: bool,
    verbosity: ChatVerbosity,
    section: StreamSection,
    trailing_newline: bool,
    thinking_buf: String,
    answer_buf: String,
}

impl ChatStreamPrinter {
    pub fn new(use_color: bool) -> Self {
        Self::with_verbosity(use_color, ChatVerbosity::Default)
    }

    pub fn with_verbosity(use_color: bool, verbosity: ChatVerbosity) -> Self {
        Self {
            use_color,
            verbosity,
            section: StreamSection::Idle,
            trailing_newline: true,
            thinking_buf: String::new(),
            answer_buf: String::new(),
        }
    }

    pub fn set_verbosity(&mut self, verbosity: ChatVerbosity) {
        self.verbosity = verbosity;
    }

    pub fn verbosity(&self) -> ChatVerbosity {
        self.verbosity
    }

    pub fn push_event<W: Write>(
        &mut self,
        event: &ToolStreamEvent,
        out: &mut W,
    ) -> io::Result<()> {
        match event {
            ToolStreamEvent::ReasoningDelta(chunk) if !chunk.is_empty() => {
                self.thinking_buf.push_str(chunk);
                if !self.verbosity.shows_thinking() {
                    return Ok(());
                }
                if self.section != StreamSection::Thinking {
                    if self.section == StreamSection::Answer && !self.trailing_newline {
                        out.write_all(b"\n")?;
                    }
                    if self.use_color {
                        out.write_all(b"\x1b[2m[thinking]\n")?;
                    } else {
                        out.write_all(b"[thinking]\n")?;
                    }
                    self.section = StreamSection::Thinking;
                    self.trailing_newline = true;
                }
                out.write_all(chunk.as_bytes())?;
                out.flush()?;
                self.trailing_newline = chunk.ends_with('\n');
            }
            ToolStreamEvent::TextDelta(chunk) if !chunk.is_empty() => {
                if self.section == StreamSection::Thinking {
                    if !self.trailing_newline {
                        out.write_all(b"\n")?;
                    }
                    if self.use_color {
                        out.write_all(b"[/thinking]\x1b[0m\n")?;
                    } else {
                        out.write_all(b"[/thinking]\n")?;
                    }
                }
                self.section = StreamSection::Answer;
                out.write_all(chunk.as_bytes())?;
                out.flush()?;
                self.answer_buf.push_str(chunk);
                self.trailing_newline = chunk.ends_with('\n');
            }
            ToolStreamEvent::ToolCallError(err) => {
                if !self.trailing_newline {
                    out.write_all(b"\n")?;
                }
                let name = err.name.as_deref().unwrap_or("unknown");
                writeln!(out, "[tool_call_error({name}): {}]", err.reason)?;
                out.flush()?;
                self.trailing_newline = true;
            }
            _ => {}
        }
        Ok(())
    }

    pub fn finish<W: Write>(&mut self, out: &mut W) -> io::Result<()> {
        match self.section {
            StreamSection::Idle => {}
            StreamSection::Thinking => {
                if !self.trailing_newline {
                    out.write_all(b"\n")?;
                }
                if self.use_color {
                    out.write_all(b"[/thinking]\x1b[0m\n")?;
                } else {
                    out.write_all(b"[/thinking]\n")?;
                }
            }
            StreamSection::Answer => {
                if !self.trailing_newline {
                    out.write_all(b"\n")?;
                }
            }
        }
        self.section = StreamSection::Idle;
        self.trailing_newline = true;
        out.flush()
    }

    pub fn thinking_text(&self) -> &str {
        &self.thinking_buf
    }

    pub fn answer_text(&self) -> &str {
        &self.answer_buf
    }

    pub fn reset(&mut self) {
        self.section = StreamSection::Idle;
        self.trailing_newline = true;
        self.thinking_buf.clear();
        self.answer_buf.clear();
    }
}

pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    const TIB: f64 = GIB * 1024.0;

    let b = bytes as f64;
    if bytes < 1024 {
        format!("{bytes} B")
    } else if b < MIB {
        format!("{:.1} KiB", b / KIB)
    } else if b < GIB {
        format!("{:.1} MiB", b / MIB)
    } else if b < TIB {
        format!("{:.2} GiB", b / GIB)
    } else {
        format!("{:.2} TiB", b / TIB)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheTableRow {
    pub repo_id: String,
    pub revision: String,
    pub total_bytes: u64,
    pub files: usize,
    pub snapshot_path: String,
}

fn compact_cache_home(raw: &str) -> String {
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

fn truncate_cache_col(s: &str, max_chars: usize) -> String {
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

pub fn format_cache_table(rows: &[CacheTableRow]) -> String {
    if rows.is_empty() {
        return "No cached models.\n".to_string();
    }

    const MAX_REPO_W: usize = 38;
    const MAX_PATH_W: usize = 48;

    let formatted: Vec<(String, String, String, String)> = rows
        .iter()
        .map(|r| {
            (
                truncate_cache_col(&r.repo_id, MAX_REPO_W),
                r.files.to_string(),
                format_bytes(r.total_bytes),
                truncate_cache_col(&compact_cache_home(&r.snapshot_path), MAX_PATH_W),
            )
        })
        .collect();

    let mut w_repo = "MODEL".len();
    let mut w_rev = "REVISION".len();
    let mut w_files = "FILES".len();
    let mut w_size = "SIZE".len();
    let mut w_path = "PATH".len();

    for (r, (repo_s, files_s, size_s, path_s)) in rows.iter().zip(&formatted) {
        w_repo = w_repo.max(repo_s.len());
        w_rev = w_rev.max(r.revision.len());
        w_files = w_files.max(files_s.len());
        w_size = w_size.max(size_s.len());
        w_path = w_path.max(path_s.len());
    }

    let total_width = w_repo + w_rev + w_files + w_size + w_path + 8;
    let mut out = String::with_capacity((rows.len() + 4) * (total_width + 2));

    // ignore: fmt::Write for String is infallible.
    let _ = writeln!(
        out,
        "{:<w_repo$}  {:<w_rev$}  {:>w_files$}  {:>w_size$}  {:<w_path$}",
        "MODEL", "REVISION", "FILES", "SIZE", "PATH"
    );
    // ignore: fmt::Write for String is infallible.
    let _ = writeln!(out, "{}", "-".repeat(total_width));

    let mut total_bytes = 0u64;
    for (r, (repo_s, files_s, size_s, path_s)) in rows.iter().zip(&formatted) {
        total_bytes = total_bytes.saturating_add(r.total_bytes);
        // ignore: fmt::Write for String is infallible.
        let _ = writeln!(
            out,
            "{:<w_repo$}  {:<w_rev$}  {:>w_files$}  {:>w_size$}  {:<w_path$}",
            repo_s, r.revision, files_s, size_s, path_s
        );
    }

    // ignore: fmt::Write for String is infallible.
    let _ = writeln!(
        out,
        "Total: {} {} ({})",
        rows.len(),
        if rows.len() == 1 { "model" } else { "models" },
        format_bytes(total_bytes)
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_session_tracks_turns_system_and_clear() {
        let mut sess = ChatSession::new(Some("  Be concise.  ".to_string()), true);
        sess.push_user("Hello");
        sess.push_assistant("Hi.");
        let msgs = sess.messages();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[0].content, "Be concise.");
        assert_eq!(msgs[1].role, "user");
        assert_eq!(msgs[2].role, "assistant");

        assert_eq!(
            sess.apply_command(&SlashCommand::Clear),
            SlashEffect::Output("Conversation cleared.".to_string())
        );
        assert!(sess.turns.is_empty());
        assert_eq!(sess.messages().len(), 1);
        assert_eq!(sess.messages()[0].content, "Be concise.");
    }

    #[test]
    fn slash_command_parser_and_effects() {
        assert!(parse_slash_command("hello world").is_none());
        assert_eq!(parse_slash_command("/clear"), Some(Ok(SlashCommand::Clear)));
        assert_eq!(
            parse_slash_command("  /system   Answer in Rust.  "),
            Some(Ok(SlashCommand::SetSystem("Answer in Rust.".to_string())))
        );
        assert!(matches!(parse_slash_command("/system   "), Some(Err(_))));
        assert_eq!(
            parse_slash_command("/thinking"),
            Some(Ok(SlashCommand::ToggleThinking(None)))
        );
        assert_eq!(
            parse_slash_command("/thinking off"),
            Some(Ok(SlashCommand::ToggleThinking(Some(false))))
        );
        assert_eq!(parse_slash_command("/exit"), Some(Ok(SlashCommand::Exit)));
        assert_eq!(parse_slash_command("/quit"), Some(Ok(SlashCommand::Exit)));
        assert_eq!(parse_slash_command("/help"), Some(Ok(SlashCommand::Help)));
        assert!(matches!(parse_slash_command("/unknown"), Some(Err(_))));

        let mut sess = ChatSession::new(None, false);
        assert_eq!(
            sess.apply_command(&SlashCommand::ToggleThinking(None)),
            SlashEffect::Output("Thinking enabled.".to_string())
        );
        assert!(sess.enable_thinking);
        assert_eq!(
            sess.apply_command(&SlashCommand::SetSystem("New sys".to_string())),
            SlashEffect::Output("System prompt updated.".to_string())
        );
        assert_eq!(sess.system_prompt.as_deref(), Some("New sys"));
        assert_eq!(sess.apply_command(&SlashCommand::Exit), SlashEffect::Exit);
    }

    #[test]
    fn stream_printer_separates_thinking_and_answer_cleanly() {
        let mut printer = ChatStreamPrinter::new(false);
        let mut out = Vec::new();
        printer
            .push_event(&ToolStreamEvent::ReasoningDelta("plan 1".to_string()), &mut out)
            .unwrap();
        printer
            .push_event(&ToolStreamEvent::ReasoningDelta(", plan 2".to_string()), &mut out)
            .unwrap();
        printer
            .push_event(&ToolStreamEvent::TextDelta("Final ".to_string()), &mut out)
            .unwrap();
        printer
            .push_event(&ToolStreamEvent::TextDelta("answer".to_string()), &mut out)
            .unwrap();
        printer.finish(&mut out).unwrap();

        let rendered = String::from_utf8(out).unwrap();
        assert_eq!(
            rendered,
            "[thinking]\nplan 1, plan 2\n[/thinking]\nFinal answer\n"
        );
        assert_eq!(printer.thinking_text(), "plan 1, plan 2");
        assert_eq!(printer.answer_text(), "Final answer");
    }

    #[test]
    fn format_bytes_and_cache_table_render_cleanly() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(1536), "1.5 KiB");
        assert_eq!(format_bytes(4 * 1024 * 1024), "4.0 MiB");
        assert_eq!(format_bytes(2 * 1024 * 1024 * 1024), "2.00 GiB");
        assert_eq!(format_bytes(3 * 1024 * 1024 * 1024 * 1024), "3.00 TiB");

        assert_eq!(format_cache_table(&[]), "No cached models.\n");

        let rows = vec![
            CacheTableRow {
                repo_id: "Qwen/Qwen4-35B-A3B".to_string(),
                revision: "main".to_string(),
                total_bytes: 2 * 1024 * 1024 * 1024,
                files: 12,
                snapshot_path: "/cache/qwen4/snapshots/abc".to_string(),
            },
            CacheTableRow {
                repo_id: "meta-llama/Llama-3.2".to_string(),
                revision: "v1".to_string(),
                total_bytes: 512 * 1024 * 1024,
                files: 4,
                snapshot_path: "/cache/llama/snapshots/def".to_string(),
            },
        ];
        let table = format_cache_table(&rows);
        assert!(table.contains("MODEL"));
        assert!(table.contains("Qwen/Qwen4-35B-A3B"));
        assert!(table.contains("2.00 GiB"));
        assert!(table.contains("512.0 MiB"));
        assert!(table.contains("Total: 2 models (2.50 GiB)"));
    }

    #[test]
    fn verbosity_command_controls_thinking_and_turn_footer() {
        let mut sess = ChatSession::new(None, true);
        assert_eq!(sess.verbosity, ChatVerbosity::Default);

        assert_eq!(
            parse_slash_command("/verbosity quiet"),
            Some(Ok(SlashCommand::SetVerbosity(ChatVerbosity::Quiet)))
        );
        assert_eq!(
            parse_slash_command("/verbosity EVERYTHING"),
            Some(Ok(SlashCommand::SetVerbosity(ChatVerbosity::Everything)))
        );
        assert!(matches!(parse_slash_command("/verbosity loud"), Some(Err(_))));

        assert_eq!(
            sess.apply_command(&SlashCommand::SetVerbosity(ChatVerbosity::Quiet)),
            SlashEffect::Output("Verbosity set to quiet.".to_string())
        );
        assert_eq!(sess.verbosity, ChatVerbosity::Quiet);

        let mut printer = ChatStreamPrinter::with_verbosity(false, sess.verbosity);
        let mut out = Vec::new();
        printer
            .push_event(&ToolStreamEvent::ReasoningDelta("hidden".to_string()), &mut out)
            .unwrap();
        printer
            .push_event(&ToolStreamEvent::TextDelta("visible".to_string()), &mut out)
            .unwrap();
        printer.finish(&mut out).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), "visible\n");
        assert_eq!(printer.thinking_text(), "hidden");

        let summary = TurnSummary {
            model: "qwen4".to_string(),
            prompt_tokens: 120,
            cached_tokens: 64,
            generated_tokens: 40,
            elapsed: Duration::from_millis(500),
            thinking_tokens: 12,
        };
        assert_eq!(sess.format_turn_footer(&summary), None);

        sess.apply_command(&SlashCommand::SetVerbosity(ChatVerbosity::Default));
        let default_footer = sess.format_turn_footer(&summary).expect("default footer");
        assert!(default_footer.contains("qwen4"));
        assert!(default_footer.contains("120/64/40 toks"));
        assert!(default_footer.contains("80.0 tok/s"));
        assert!(default_footer.contains("0.50s"));
        assert!(!default_footer.contains("think 12"));

        sess.apply_command(&SlashCommand::SetVerbosity(ChatVerbosity::Everything));
        let full_footer = sess.format_turn_footer(&summary).expect("everything footer");
        assert!(full_footer.contains("think 12"));
    }
}

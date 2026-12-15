use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};

pub const STOPS: &[&str] = &["</parameter>", "</function>", "</tool_call>", "</think>"];
const TOOL_OPEN_TAG: &str = "<tool_call>";
const MISTRAL_OPEN_TAG: &str = "[TOOL_CALLS]";
const TOOL_BODY_TAGS: &[&str] = &["</tool_call>", "<function="];
const FN_BODY_TAGS: &[&str] = &["</function>", "<parameter="];
const STRAY_THINK_CLOSE: &str = "</think>";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolStreamEvent {
    TextDelta(String),
    ReasoningDelta(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolArgumentsDelta {
        index: usize,
        delta: String,
    },
    ToolCallEnd {
        index: usize,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl ParsedToolCall {
    pub fn arguments_value(&self) -> Result<Value, serde_json::Error> {
        serde_json::from_str(&self.arguments)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParseMode {
    Text,
    InThink,
    InToolCall,
    InFunction,
    InParameter,
    InMistralStart,
    InToolJson { from_mistral: bool },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct JsonScanState {
    cursor: usize,
    depth: usize,
    in_string: bool,
    escaped: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParamEncoding {
    /// Stream immediately as a JSON string value (`"..."`).
    StreamString,
    /// Buffer until `</parameter>` so numeric/boolean/object/array JSON literals
    /// can be emitted unquoted when valid JSON.
    BufferTypedJson,
}

struct ActiveToolCall {
    index: usize,
    id: String,
    name: String,
    args_json: String,
    param_count: usize,
    current_param_value: String,
    param_encoding: ParamEncoding,
    strip_leading_nl: bool,
    pending_leading_cr: bool,
    pending_trailing_nl: String,
}

pub struct ToolStreamEmitter {
    mode: ParseMode,
    buf: String,
    active: Option<ActiveToolCall>,
    completed: Vec<ParsedToolCall>,
    think_open: String,
    think_close: String,
    tools_enabled: bool,
    json_scan: JsonScanState,
    typed_params: HashMap<(String, String), bool>,
}

impl Default for ToolStreamEmitter {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolStreamEmitter {
    pub fn new() -> Self {
        Self::with_thinking_tags("<think>", "</think>")
    }

    pub fn with_thinking_tags(open: impl Into<String>, close: impl Into<String>) -> Self {
        Self {
            mode: ParseMode::Text,
            buf: String::new(),
            active: None,
            completed: Vec::new(),
            think_open: open.into(),
            think_close: close.into(),
            tools_enabled: true,
            json_scan: JsonScanState::default(),
            typed_params: HashMap::new(),
        }
    }

    pub fn new_in_thinking(open: impl Into<String>, close: impl Into<String>) -> Self {
        let open = open.into();
        let close = close.into();
        let mode = if close.is_empty() {
            ParseMode::Text
        } else {
            ParseMode::InThink
        };
        Self {
            mode,
            buf: String::new(),
            active: None,
            completed: Vec::new(),
            think_open: open,
            think_close: close,
            tools_enabled: true,
            json_scan: JsonScanState::default(),
            typed_params: HashMap::new(),
        }
    }

    pub fn set_tools_enabled(&mut self, enabled: bool) {
        self.tools_enabled = enabled;
    }

    /// Register OpenAI or Anthropic tool schemas so non-string XML parameter values
    /// (integers, numbers, booleans, arrays, objects) are emitted as native JSON literals.
    pub fn set_tool_schemas(&mut self, tools: &[Value]) {
        self.typed_params.clear();
        for tool in tools {
            let Some((tool_name, Some(params))) = extract_tool_spec(tool) else {
                continue;
            };
            let Some(props) = params.get("properties").and_then(Value::as_object) else {
                continue;
            };
            for (param_name, prop_schema) in props {
                let is_non_string = match prop_schema.get("type").and_then(Value::as_str) {
                    Some("integer" | "number" | "boolean" | "array" | "object" | "null") => true,
                    _ => false,
                };
                if is_non_string {
                    self.typed_params
                        .insert((tool_name.to_string(), param_name.clone()), true);
                }
            }
        }
    }

    pub fn push_str(&mut self, chunk: &str) -> Vec<ToolStreamEvent> {
        self.buf.push_str(chunk);
        let mut events = Vec::new();

        loop {
            match self.mode {
                ParseMode::Text => {
                    let think_active =
                        !self.think_open.is_empty() && !self.think_close.is_empty();
                    let mut earliest: Option<(usize, usize, Option<ParseMode>)> = None;

                    if think_active && let Some(idx) = self.buf.find(&self.think_open) {
                        earliest = Some((idx, self.think_open.len(), Some(ParseMode::InThink)));
                    }
                    if !self.think_close.is_empty()
                        && let Some(idx) = self.buf.find(&self.think_close)
                        && earliest.is_none_or(|(best, _, _)| idx < best)
                    {
                        earliest = Some((idx, self.think_close.len(), None));
                    }
                    if self.think_close != STRAY_THINK_CLOSE
                        && let Some(idx) = self.buf.find(STRAY_THINK_CLOSE)
                        && earliest.is_none_or(|(best, _, _)| idx < best)
                    {
                        earliest = Some((idx, STRAY_THINK_CLOSE.len(), None));
                    }
                    if self.tools_enabled {
                        if let Some(idx) = self.buf.find(TOOL_OPEN_TAG)
                            && earliest.is_none_or(|(best, _, _)| idx < best)
                        {
                            earliest =
                                Some((idx, TOOL_OPEN_TAG.len(), Some(ParseMode::InToolCall)));
                        }
                        if let Some(idx) = self.buf.find(MISTRAL_OPEN_TAG)
                            && earliest.is_none_or(|(best, _, _)| idx < best)
                        {
                            earliest = Some((
                                idx,
                                MISTRAL_OPEN_TAG.len(),
                                Some(ParseMode::InMistralStart),
                            ));
                        }
                    }

                    if let Some((idx, tag_len, next_mode)) = earliest {
                        if idx > 0 {
                            events.push(ToolStreamEvent::TextDelta(self.buf[..idx].to_string()));
                        }
                        self.buf.drain(..idx + tag_len);
                        self.json_scan = JsonScanState::default();
                        if let Some(mode) = next_mode {
                            self.mode = mode;
                        }
                        continue;
                    }

                    let mut open_tags: [&str; 5] = ["", "", "", "", ""];
                    let mut tag_count = 0usize;
                    if think_active {
                        open_tags[tag_count] = self.think_open.as_str();
                        tag_count += 1;
                    }
                    if !self.think_close.is_empty() {
                        open_tags[tag_count] = self.think_close.as_str();
                        tag_count += 1;
                    }
                    if self.think_close != STRAY_THINK_CLOSE {
                        open_tags[tag_count] = STRAY_THINK_CLOSE;
                        tag_count += 1;
                    }
                    if self.tools_enabled {
                        open_tags[tag_count] = TOOL_OPEN_TAG;
                        tag_count += 1;
                        open_tags[tag_count] = MISTRAL_OPEN_TAG;
                        tag_count += 1;
                    }
                    let hold = trailing_prefix_len(&self.buf, &open_tags[..tag_count]);
                    let safe_end = self.buf.len() - hold;
                    if safe_end > 0 {
                        events.push(ToolStreamEvent::TextDelta(self.buf[..safe_end].to_string()));
                        self.buf.drain(..safe_end);
                    }
                    break;
                }
                ParseMode::InThink => {
                    if self.think_close.is_empty() {
                        self.mode = ParseMode::Text;
                        continue;
                    }
                    if let Some(idx) = self.buf.find(&self.think_close) {
                        if idx > 0 {
                            events.push(ToolStreamEvent::ReasoningDelta(
                                self.buf[..idx].to_string(),
                            ));
                        }
                        self.buf.drain(..idx + self.think_close.len());
                        self.mode = ParseMode::Text;
                        continue;
                    }
                    let close_patterns = [self.think_close.as_str()];
                    let hold = trailing_prefix_len(&self.buf, &close_patterns);
                    let safe_end = self.buf.len() - hold;
                    if safe_end > 0 {
                        events.push(ToolStreamEvent::ReasoningDelta(
                            self.buf[..safe_end].to_string(),
                        ));
                        self.buf.drain(..safe_end);
                    }
                    break;
                }
                ParseMode::InMistralStart => {
                    if self.strip_leading_stray_think() {
                        continue;
                    }
                    let first_non_ws = self
                        .buf
                        .as_bytes()
                        .iter()
                        .position(|b| !matches!(b, b' ' | b'\n' | b'\r' | b'\t'));
                    let Some(pos) = first_non_ws else {
                        break;
                    };
                    let after_ws = &self.buf[pos..];
                    if self.is_stray_think_prefix(after_ws) {
                        break;
                    }
                    if after_ws.starts_with(STRAY_THINK_CLOSE) {
                        self.buf.drain(..pos + STRAY_THINK_CLOSE.len());
                        continue;
                    }
                    if !self.think_close.is_empty() && after_ws.starts_with(&self.think_close) {
                        self.buf.drain(..pos + self.think_close.len());
                        continue;
                    }
                    let lead = self.buf.as_bytes()[pos];
                    if lead == b'{' || lead == b'[' {
                        self.buf.drain(..pos);
                        self.json_scan = JsonScanState::default();
                        self.mode = ParseMode::InToolJson { from_mistral: true };
                        continue;
                    }
                    let mut literal = String::with_capacity(MISTRAL_OPEN_TAG.len() + pos);
                    literal.push_str(MISTRAL_OPEN_TAG);
                    literal.push_str(&self.buf[..pos]);
                    events.push(ToolStreamEvent::TextDelta(literal));
                    self.buf.drain(..pos);
                    self.mode = ParseMode::Text;
                    continue;
                }
                ParseMode::InToolCall => {
                    trim_leading_ascii_ws(&mut self.buf);
                    if self.buf.is_empty() {
                        break;
                    }
                    if self.strip_leading_stray_think() {
                        continue;
                    }
                    if self.buf.starts_with("</tool_call>") {
                        self.buf.drain(.."</tool_call>".len());
                        self.mode = ParseMode::Text;
                        continue;
                    }
                    if let Some(after) = self.buf.strip_prefix("<function=") {
                        if let Some(rel_gt) = after.find('>') {
                            let name = after[..rel_gt].trim().to_string();
                            let drain_len = "<function=".len() + rel_gt + 1;
                            self.buf.drain(..drain_len);
                            let index = self.completed.len();
                            let id = format!("call_{index}");
                            events.push(ToolStreamEvent::ToolCallStart {
                                index,
                                id: id.clone(),
                                name: name.clone(),
                            });
                            events.push(ToolStreamEvent::ToolArgumentsDelta {
                                index,
                                delta: "{".to_string(),
                            });
                            self.active = Some(ActiveToolCall {
                                index,
                                id,
                                name,
                                args_json: "{".to_string(),
                                param_count: 0,
                                current_param_value: String::new(),
                                param_encoding: ParamEncoding::StreamString,
                                strip_leading_nl: false,
                                pending_leading_cr: false,
                                pending_trailing_nl: String::new(),
                            });
                            self.mode = ParseMode::InFunction;
                            continue;
                        }
                        break;
                    }
                    if self.buf.starts_with('{') || self.buf.starts_with('[') {
                        self.json_scan = JsonScanState::default();
                        self.mode = ParseMode::InToolJson {
                            from_mistral: false,
                        };
                        continue;
                    }
                    if is_prefix_of_any(&self.buf, TOOL_BODY_TAGS)
                        || self.is_stray_think_prefix(&self.buf)
                    {
                        break;
                    }
                    if let Some(pos) = self.buf.find(['<', '{', '[']) {
                        if pos > 0 {
                            self.buf.drain(..pos);
                            continue;
                        }
                        self.buf.drain(..1);
                        continue;
                    }
                    self.buf.clear();
                    break;
                }
                ParseMode::InToolJson { from_mistral } => {
                    let bytes = self.buf.as_bytes();
                    let mut completed_end = None;
                    while self.json_scan.cursor < bytes.len() {
                        let b = bytes[self.json_scan.cursor];
                        self.json_scan.cursor += 1;
                        if self.json_scan.in_string {
                            if self.json_scan.escaped {
                                self.json_scan.escaped = false;
                            } else if b == b'\\' {
                                self.json_scan.escaped = true;
                            } else if b == b'"' {
                                self.json_scan.in_string = false;
                            }
                        } else {
                            match b {
                                b'"' => self.json_scan.in_string = true,
                                b'{' | b'[' => self.json_scan.depth += 1,
                                b'}' | b']' => {
                                    self.json_scan.depth = self.json_scan.depth.saturating_sub(1);
                                    if self.json_scan.depth == 0 {
                                        completed_end = Some(self.json_scan.cursor);
                                        break;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }

                    let Some(end) = completed_end else {
                        break;
                    };

                    if let Some(val) = parse_json_with_salvage(&self.buf[..end], false) {
                        self.emit_json_tool_calls(&val, &mut events);
                    }
                    self.buf.drain(..end);
                    self.json_scan = JsonScanState::default();
                    self.mode = if from_mistral {
                        ParseMode::Text
                    } else {
                        ParseMode::InToolCall
                    };
                    continue;
                }
                ParseMode::InFunction => {
                    trim_leading_ascii_ws(&mut self.buf);
                    if self.buf.is_empty() {
                        break;
                    }
                    if self.strip_leading_stray_think() {
                        continue;
                    }
                    if self.buf.starts_with("</function>") {
                        self.buf.drain(.."</function>".len());
                        self.close_active_function(&mut events);
                        self.mode = ParseMode::InToolCall;
                        continue;
                    }
                    if let Some(after) = self.buf.strip_prefix("<parameter=") {
                        if let Some(rel_gt) = after.find('>') {
                            let key = after[..rel_gt].trim().to_string();
                            let drain_len = "<parameter=".len() + rel_gt + 1;
                            self.buf.drain(..drain_len);

                            let is_typed_json = self.active.as_ref().is_some_and(|active| {
                                self.typed_params
                                    .contains_key(&(active.name.clone(), key.clone()))
                            });
                            if let Some(active) = self.active.as_mut() {
                                let quoted_key = serde_json::to_string(&key).unwrap_or_default();
                                let mut delta = String::with_capacity(quoted_key.len() + 4);
                                if active.param_count > 0 {
                                    delta.push(',');
                                }
                                delta.push_str(&quoted_key);
                                if is_typed_json {
                                    delta.push(':');
                                    active.param_encoding = ParamEncoding::BufferTypedJson;
                                } else {
                                    delta.push_str(":\"");
                                    active.param_encoding = ParamEncoding::StreamString;
                                }
                                active.args_json.push_str(&delta);
                                active.param_count += 1;
                                active.current_param_value.clear();
                                active.strip_leading_nl = true;
                                active.pending_leading_cr = false;
                                active.pending_trailing_nl.clear();
                                events.push(ToolStreamEvent::ToolArgumentsDelta {
                                    index: active.index,
                                    delta,
                                });
                            }
                            self.mode = ParseMode::InParameter;
                            continue;
                        }
                        break;
                    }
                    if is_prefix_of_any(&self.buf, FN_BODY_TAGS)
                        || self.is_stray_think_prefix(&self.buf)
                    {
                        break;
                    }
                    if let Some(lt) = self.buf.find('<') {
                        if lt > 0 {
                            self.buf.drain(..lt);
                            continue;
                        }
                        self.buf.drain(..1);
                        continue;
                    }
                    self.buf.clear();
                    break;
                }
                ParseMode::InParameter => {
                    let close_pos = self.buf.find("</parameter>");
                    let mut think_hit: Option<(usize, usize)> = None;
                    if let Some(idx) = self.buf.find(STRAY_THINK_CLOSE)
                        && close_pos.is_none_or(|p| idx < p)
                    {
                        think_hit = Some((idx, STRAY_THINK_CLOSE.len()));
                    }
                    if !self.think_close.is_empty()
                        && self.think_close != STRAY_THINK_CLOSE
                        && let Some(idx) = self.buf.find(&self.think_close)
                        && close_pos.is_none_or(|p| idx < p)
                        && think_hit.is_none_or(|(best, _)| idx < best)
                    {
                        think_hit = Some((idx, self.think_close.len()));
                    }
                    if let Some((idx, len)) = think_hit {
                        if idx > 0 {
                            let raw_val = self.buf[..idx].to_string();
                            self.emit_param_fragment(&raw_val, &mut events);
                        }
                        self.buf.drain(..idx + len);
                        continue;
                    }

                    if let Some(idx) = close_pos {
                        let raw_val = self.buf[..idx].to_string();
                        self.emit_param_fragment(&raw_val, &mut events);
                        self.close_active_param(true, &mut events);
                        self.buf.drain(..idx + "</parameter>".len());
                        self.mode = ParseMode::InFunction;
                        continue;
                    }

                    let mut stop_pats: [&str; 5] = [
                        STOPS[0],
                        STOPS[1],
                        STOPS[2],
                        STOPS[3],
                        "",
                    ];
                    let pat_len = if !self.think_close.is_empty()
                        && self.think_close != STRAY_THINK_CLOSE
                    {
                        stop_pats[4] = self.think_close.as_str();
                        5
                    } else {
                        4
                    };
                    let hold = trailing_prefix_len(&self.buf, &stop_pats[..pat_len]);
                    let safe_end = self.buf.len() - hold;
                    if safe_end > 0 {
                        let raw_val = self.buf[..safe_end].to_string();
                        self.emit_param_fragment(&raw_val, &mut events);
                        self.buf.drain(..safe_end);
                    }
                    break;
                }
            }
        }

        events
    }

    fn strip_leading_stray_think(&mut self) -> bool {
        if self.buf.starts_with(STRAY_THINK_CLOSE) {
            self.buf.drain(..STRAY_THINK_CLOSE.len());
            return true;
        }
        if !self.think_close.is_empty() && self.buf.starts_with(&self.think_close) {
            self.buf.drain(..self.think_close.len());
            return true;
        }
        false
    }

    fn is_stray_think_prefix(&self, s: &str) -> bool {
        STRAY_THINK_CLOSE.starts_with(s)
            || (!self.think_close.is_empty() && self.think_close.starts_with(s))
    }

    pub fn finish(&mut self) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        match self.mode {
            ParseMode::Text => {
                if !self.buf.is_empty() {
                    events.push(ToolStreamEvent::TextDelta(std::mem::take(&mut self.buf)));
                }
            }
            ParseMode::InThink => {
                if !self.buf.is_empty() {
                    events.push(ToolStreamEvent::ReasoningDelta(std::mem::take(
                        &mut self.buf,
                    )));
                }
                self.mode = ParseMode::Text;
            }
            ParseMode::InMistralStart => {
                let mut literal = String::from(MISTRAL_OPEN_TAG);
                literal.push_str(&self.buf);
                self.buf.clear();
                events.push(ToolStreamEvent::TextDelta(literal));
                self.mode = ParseMode::Text;
            }
            ParseMode::InToolJson { .. } => {
                let raw = std::mem::take(&mut self.buf);
                let cleaned = raw.replace(STRAY_THINK_CLOSE, "");
                if let Some(val) = parse_json_with_salvage(cleaned.trim(), true) {
                    self.emit_json_tool_calls(&val, &mut events);
                }
                self.json_scan = JsonScanState::default();
                self.mode = ParseMode::Text;
            }
            ParseMode::InParameter => {
                let tail = std::mem::take(&mut self.buf);
                self.emit_param_fragment(&tail, &mut events);
                self.close_active_param(false, &mut events);
                self.close_active_function(&mut events);
                self.mode = ParseMode::Text;
            }
            ParseMode::InFunction => {
                self.buf.clear();
                self.close_active_function(&mut events);
                self.mode = ParseMode::Text;
            }
            ParseMode::InToolCall => {
                self.buf.clear();
                self.mode = ParseMode::Text;
            }
        }
        events
    }

    pub fn completed_calls(&self) -> &[ParsedToolCall] {
        &self.completed
    }

    pub fn into_completed_calls(self) -> Vec<ParsedToolCall> {
        self.completed
    }

    fn emit_json_tool_calls(&mut self, val: &Value, events: &mut Vec<ToolStreamEvent>) {
        let items: &[Value] = match val {
            Value::Array(arr) => arr.as_slice(),
            Value::Object(_) => std::slice::from_ref(val),
            _ => return,
        };
        for item in items {
            let Some(obj) = item.as_object() else {
                continue;
            };
            let (name, raw_args) = if let Some(n) = obj.get("name").and_then(Value::as_str) {
                (n, obj.get("arguments"))
            } else if let Some(func) = obj.get("function").and_then(Value::as_object)
                && let Some(n) = func.get("name").and_then(Value::as_str)
            {
                (n, func.get("arguments"))
            } else {
                continue;
            };
            if name.trim().is_empty() {
                continue;
            }

            let arguments = match raw_args {
                None | Some(Value::Null) => "{}".to_string(),
                Some(Value::String(s)) => {
                    let trimmed = s.trim();
                    if trimmed.is_empty() {
                        "{}".to_string()
                    } else if serde_json::from_str::<Value>(trimmed).is_ok() {
                        trimmed.to_string()
                    } else if let Some(val) = parse_json_with_salvage(trimmed, true) {
                        val.to_string()
                    } else {
                        Value::String(s.clone()).to_string()
                    }
                }
                Some(other) => other.to_string(),
            };

            let index = self.completed.len();
            let id = obj
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("call_{index}"));

            events.push(ToolStreamEvent::ToolCallStart {
                index,
                id: id.clone(),
                name: name.to_string(),
            });
            events.push(ToolStreamEvent::ToolArgumentsDelta {
                index,
                delta: arguments.clone(),
            });
            events.push(ToolStreamEvent::ToolCallEnd { index });
            self.completed.push(ParsedToolCall {
                index,
                id,
                name: name.to_string(),
                arguments,
            });
        }
    }

    fn emit_param_fragment(&mut self, fragment: &str, events: &mut Vec<ToolStreamEvent>) {
        if fragment.is_empty() {
            return;
        }
        let Some(active) = self.active.as_mut() else {
            return;
        };

        let mut s = fragment;
        if active.strip_leading_nl {
            if active.pending_leading_cr {
                active.pending_leading_cr = false;
                active.strip_leading_nl = false;
                if let Some(rest) = s.strip_prefix('\n') {
                    s = rest;
                } else {
                    Self::push_param_payload(active, "\r", events);
                }
            } else if let Some(rest) = s.strip_prefix("\r\n") {
                active.strip_leading_nl = false;
                s = rest;
            } else if let Some(rest) = s.strip_prefix('\n') {
                active.strip_leading_nl = false;
                s = rest;
            } else if s == "\r" {
                active.pending_leading_cr = true;
                return;
            } else if let Some(rest) = s.strip_prefix('\r') {
                active.strip_leading_nl = false;
                Self::push_param_payload(active, "\r", events);
                s = rest;
            } else {
                active.strip_leading_nl = false;
            }
        }
        if s.is_empty() {
            return;
        }

        // Hold at most one trailing `\r`, `\n`, or `\r\n` so Qwen4's framing
        // newline before `</parameter>` can be dropped without breaking streaming.
        if active.pending_trailing_nl == "\r" && s.starts_with('\n') {
            active.pending_trailing_nl.push('\n');
            s = &s[1..];
            if s.is_empty() {
                return;
            }
        }
        if !active.pending_trailing_nl.is_empty() {
            let prev = std::mem::take(&mut active.pending_trailing_nl);
            Self::push_param_payload(active, &prev, events);
        }

        if let Some(body) = s.strip_suffix("\r\n") {
            Self::push_param_payload(active, body, events);
            active.pending_trailing_nl.push_str("\r\n");
        } else if let Some(body) = s.strip_suffix('\n') {
            Self::push_param_payload(active, body, events);
            active.pending_trailing_nl.push('\n');
        } else if let Some(body) = s.strip_suffix('\r') {
            Self::push_param_payload(active, body, events);
            active.pending_trailing_nl.push('\r');
        } else {
            Self::push_param_payload(active, s, events);
        }
    }

    fn push_param_payload(
        active: &mut ActiveToolCall,
        payload: &str,
        events: &mut Vec<ToolStreamEvent>,
    ) {
        if payload.is_empty() {
            return;
        }
        active.current_param_value.push_str(payload);
        if active.param_encoding == ParamEncoding::StreamString {
            let escaped = escape_json_str_inner(payload);
            if !escaped.is_empty() {
                active.args_json.push_str(&escaped);
                events.push(ToolStreamEvent::ToolArgumentsDelta {
                    index: active.index,
                    delta: escaped,
                });
            }
        }
    }

    fn close_active_param(&mut self, saw_close_tag: bool, events: &mut Vec<ToolStreamEvent>) {
        let Some(active) = self.active.as_mut() else {
            return;
        };
        if active.pending_leading_cr {
            active.pending_leading_cr = false;
            if !saw_close_tag {
                Self::push_param_payload(active, "\r", events);
            }
        }
        let trailing = std::mem::take(&mut active.pending_trailing_nl);
        if !saw_close_tag && !trailing.is_empty() {
            Self::push_param_payload(active, &trailing, events);
        }

        match active.param_encoding {
            ParamEncoding::StreamString => {
                active.args_json.push('"');
                events.push(ToolStreamEvent::ToolArgumentsDelta {
                    index: active.index,
                    delta: "\"".to_string(),
                });
            }
            ParamEncoding::BufferTypedJson => {
                let trimmed = active.current_param_value.trim();
                let rendered = match parse_json_with_salvage(trimmed, false) {
                    Some(v) if !v.is_string() => v.to_string(),
                    _ => serde_json::to_string(&active.current_param_value)
                        .unwrap_or_else(|_| "\"\"".to_string()),
                };
                active.args_json.push_str(&rendered);
                events.push(ToolStreamEvent::ToolArgumentsDelta {
                    index: active.index,
                    delta: rendered,
                });
            }
        }
        active.current_param_value.clear();
        active.strip_leading_nl = false;
    }

    fn close_active_function(&mut self, events: &mut Vec<ToolStreamEvent>) {
        if let Some(mut active) = self.active.take() {
            active.args_json.push('}');
            let final_args = if serde_json::from_str::<Value>(&active.args_json).is_ok() {
                active.args_json.clone()
            } else if let Some(salvaged) = parse_json_with_salvage(&active.args_json, true) {
                salvaged.to_string()
            } else {
                active.args_json.clone()
            };
            events.push(ToolStreamEvent::ToolArgumentsDelta {
                index: active.index,
                delta: "}".to_string(),
            });
            events.push(ToolStreamEvent::ToolCallEnd {
                index: active.index,
            });
            self.completed.push(ParsedToolCall {
                index: active.index,
                id: active.id,
                name: active.name,
                arguments: final_args,
            });
        }
    }
}

fn extract_tool_spec(tool: &Value) -> Option<(&str, Option<&Value>)> {
    if let Some(func) = tool.get("function").and_then(Value::as_object) {
        let name = func.get("name").and_then(Value::as_str).filter(|s| !s.is_empty())?;
        let params = func.get("parameters").or_else(|| func.get("input_schema"));
        return Some((name, params));
    }
    if let Some(custom) = tool.get("custom").and_then(Value::as_object) {
        let name = custom
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())?;
        let params = custom.get("parameters").or_else(|| custom.get("input_schema"));
        return Some((name, params));
    }
    let obj = tool.as_object()?;
    let name = obj.get("name").and_then(Value::as_str).filter(|s| !s.is_empty())?;
    let params = obj.get("parameters").or_else(|| obj.get("input_schema"));
    Some((name, params))
}

fn collect_defs(src: &Map<String, Value>, root: &mut Map<String, Value>) -> bool {
    for defs_key in ["$defs", "definitions"] {
        if let Some(Value::Object(src_defs)) = src.get(defs_key) {
            let entry = root
                .entry(defs_key)
                .or_insert_with(|| Value::Object(Map::new()));
            let Some(dst_defs) = entry.as_object_mut() else {
                return false;
            };
            for (k, v) in src_defs {
                if let Some(existing) = dst_defs.get(k) {
                    if existing != v {
                        return false;
                    }
                } else {
                    dst_defs.insert(k.clone(), v.clone());
                }
            }
        }
    }
    true
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum JsonStartClass {
    Object,
    Array,
    String,
    Bool,
    Number,
    Null,
    Ambiguous,
}

fn schema_start_class(schema: &Value) -> JsonStartClass {
    let Some(obj) = schema.as_object() else {
        return JsonStartClass::Ambiguous;
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("object") => JsonStartClass::Object,
        Some("array") => JsonStartClass::Array,
        Some("string") => JsonStartClass::String,
        Some("boolean") => JsonStartClass::Bool,
        Some("integer" | "number") => JsonStartClass::Number,
        Some("null") => JsonStartClass::Null,
        _ => JsonStartClass::Ambiguous,
    }
}

fn merge_multi_tool_arguments(params_list: &[Value], root: &mut Map<String, Value>) -> Value {
    if params_list.windows(2).all(|w| w[0] == w[1]) {
        if let Some(obj) = params_list[0].as_object() {
            let _ = collect_defs(obj, root); // ignore: single-tool schema definitions copy cannot conflict.
        }
        return params_list[0].clone();
    }

    let mut prop_variants: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    let mut all_forbid_additional = true;
    let mut common_required: Option<HashSet<String>> = None;

    for schema in params_list {
        let Some(obj) = schema.as_object() else {
            return json!({ "type": "object" });
        };
        if !collect_defs(obj, root) {
            return json!({ "type": "object" });
        }
        let type_ok = match obj.get("type").and_then(Value::as_str) {
            Some("object") => true,
            None => obj.contains_key("properties"),
            Some(_) => false,
        };
        if !type_ok {
            return json!({ "type": "object" });
        }
        if obj.get("additionalProperties").and_then(Value::as_bool) != Some(false) {
            all_forbid_additional = false;
        }

        if let Some(props) = obj.get("properties").and_then(Value::as_object) {
            for (k, v) in props {
                let list = prop_variants.entry(k.clone()).or_default();
                if !list.contains(v) {
                    list.push(v.clone());
                }
            }
        } else {
            all_forbid_additional = false;
        }

        let tool_req: HashSet<String> = obj
            .get("required")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default();
        common_required = Some(match common_required {
            None => tool_req,
            Some(prev) => prev.intersection(&tool_req).cloned().collect(),
        });
    }

    // JsonSchemaAutomaton enforces a hard 128-property limit per object schema.
    if prop_variants.len() > 128 {
        return json!({ "type": "object" });
    }

    let mut merged_props = Map::new();
    for (key, variants) in prop_variants {
        let merged = if variants.len() == 1 {
            variants.into_iter().next().unwrap_or(Value::Bool(true))
        } else {
            // JsonSchemaAutomaton picks the first union branch matching the first byte.
            let mut classes = Vec::with_capacity(variants.len());
            let mut disjoint = true;
            for v in &variants {
                let cls = schema_start_class(v);
                if cls == JsonStartClass::Ambiguous || classes.contains(&cls) {
                    disjoint = false;
                    break;
                }
                classes.push(cls);
            }
            if disjoint {
                json!({ "anyOf": variants })
            } else {
                Value::Bool(true)
            }
        };
        merged_props.insert(key, merged);
    }

    let mut out = Map::new();
    out.insert("type".to_string(), Value::String("object".to_string()));
    out.insert("properties".to_string(), Value::Object(merged_props));
    if let Some(req) = common_required
        && !req.is_empty()
    {
        let mut req_list: Vec<String> = req.into_iter().collect();
        req_list.sort();
        out.insert(
            "required".to_string(),
            Value::Array(req_list.into_iter().map(Value::String).collect()),
        );
    }
    if all_forbid_additional {
        out.insert("additionalProperties".to_string(), Value::Bool(false));
    }
    Value::Object(out)
}

/// Generates a JSON Schema string compatible with `JsonSchemaAutomaton` constraining
/// `{"name": <const or enum>, "arguments": <parameters schema>}`.
pub fn build_tool_choice_schema(tools: &[Value], forced_name: Option<&str>) -> Option<String> {
    if tools.is_empty() {
        return None;
    }

    let mut specs: Vec<(&str, Value)> = Vec::new();
    let mut seen = HashSet::new();
    for tool in tools {
        let Some((name, params_opt)) = extract_tool_spec(tool) else {
            continue;
        };
        if !seen.insert(name) {
            continue;
        }
        let params = match params_opt {
            Some(v) if v.is_object() || v.is_boolean() => v.clone(),
            _ => json!({ "type": "object" }),
        };
        specs.push((name, params));
    }
    if specs.is_empty() {
        return None;
    }

    let mut root = Map::new();
    let (name_schema, args_schema) = if let Some(target) = forced_name {
        let (_, params) = specs.into_iter().find(|(n, _)| *n == target)?;
        if let Some(obj) = params.as_object()
            && !collect_defs(obj, &mut root)
        {
            return None;
        }
        (json!({ "const": target }), params)
    } else if specs.len() == 1 {
        let (name, params) = specs.into_iter().next()?;
        if let Some(obj) = params.as_object()
            && !collect_defs(obj, &mut root)
        {
            return None;
        }
        (json!({ "enum": [name] }), params)
    } else {
        let names: Vec<Value> = specs.iter().map(|(n, _)| Value::String((*n).to_string())).collect();
        let params_list: Vec<Value> = specs.into_iter().map(|(_, p)| p).collect();
        let mut defs_root = Map::new();
        let merged = merge_multi_tool_arguments(&params_list, &mut defs_root);
        for (k, v) in defs_root {
            root.insert(k, v);
        }
        (json!({ "enum": names }), merged)
    };

    root.insert("type".to_string(), Value::String("object".to_string()));
    root.insert(
        "properties".to_string(),
        json!({
            "name": name_schema,
            "arguments": args_schema,
        }),
    );
    root.insert("required".to_string(), json!(["name", "arguments"]));
    root.insert("additionalProperties".to_string(), Value::Bool(false));

    serde_json::to_string(&Value::Object(root)).ok()
}

/// Incremental UTF-8 decoder that buffers incomplete multi-byte sequences across token boundaries.
#[derive(Default)]
pub struct Utf8ChunkDecoder {
    pending: Vec<u8>,
}

impl Utf8ChunkDecoder {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid = std::str::from_utf8(&self.pending[..valid_up_to])
                            .unwrap_or_default();
                        out.push_str(valid);
                        self.pending.drain(..valid_up_to);
                    }
                    if let Some(invalid_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..invalid_len);
                    } else {
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

fn escape_json_str_inner(s: &str) -> String {
    let quoted = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string());
    quoted[1..quoted.len() - 1].to_string()
}

/// Escapes literal control characters inside JSON string literals and strips trailing
/// commas before `}` or `]` outside strings, returning `Some(Value)` on recovery.
pub fn parse_json_with_salvage(raw: &str, close_truncated: bool) -> Option<Value> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return Some(v);
    }

    // Pass 1: escape literal newlines, tabs, and control chars inside JSON string literals.
    let mut escaped_pass = String::with_capacity(trimmed.len() + 16);
    let mut in_string = false;
    let mut escaped = false;
    for ch in trimmed.chars() {
        if in_string {
            if escaped {
                escaped_pass.push(ch);
                escaped = false;
            } else if ch == '\\' {
                escaped_pass.push(ch);
                escaped = true;
            } else if ch == '"' {
                escaped_pass.push(ch);
                in_string = false;
            } else if ch == '\n' {
                escaped_pass.push_str("\\n");
            } else if ch == '\r' {
                escaped_pass.push_str("\\r");
            } else if ch == '\t' {
                escaped_pass.push_str("\\t");
            } else if (ch as u32) < 0x20 {
                escaped_pass.push_str(&format!("\\u{:04x}", ch as u32));
            } else {
                escaped_pass.push(ch);
            }
        } else {
            if ch == '"' {
                in_string = true;
            }
            escaped_pass.push(ch);
        }
    }

    // Pass 2: strip trailing commas immediately preceding `}` or `]` outside strings.
    let mut cleaned = String::with_capacity(escaped_pass.len());
    let mut iter = escaped_pass.char_indices().peekable();
    in_string = false;
    escaped = false;
    let mut open_stack: Vec<char> = Vec::new();
    while let Some((idx, ch)) = iter.next() {
        if in_string {
            cleaned.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        if ch == '"' {
            in_string = true;
            cleaned.push(ch);
            continue;
        }
        if ch == ',' {
            let rest = &escaped_pass[idx + 1..];
            if let Some(next_non_ws) = rest.chars().find(|c| !c.is_ascii_whitespace())
                && matches!(next_non_ws, '}' | ']')
            {
                continue;
            }
        }
        match ch {
            '{' => open_stack.push('}'),
            '[' => open_stack.push(']'),
            '}' | ']' => {
                if open_stack.last() == Some(&ch) {
                    open_stack.pop();
                }
            }
            _ => {}
        }
        cleaned.push(ch);
    }

    if let Ok(v) = serde_json::from_str::<Value>(&cleaned) {
        return Some(v);
    }

    if close_truncated && (!open_stack.is_empty() || in_string) {
        let mut closed = cleaned;
        if in_string {
            if escaped {
                closed.push('\\');
            }
            closed.push('"');
        }
        while closed.ends_with(',') || closed.ends_with(char::is_whitespace) {
            if closed.ends_with(',') {
                closed.pop();
                break;
            }
            closed.pop();
        }
        while let Some(closer) = open_stack.pop() {
            closed.push(closer);
        }
        if let Ok(v) = serde_json::from_str::<Value>(&closed) {
            return Some(v);
        }
    }

    None
}

fn trim_leading_ascii_ws(s: &mut String) {
    let offset = s
        .as_bytes()
        .iter()
        .position(|b| !matches!(b, b' ' | b'\n' | b'\r' | b'\t'))
        .unwrap_or(s.len());
    if offset > 0 {
        s.drain(..offset);
    }
}

fn trailing_prefix_len(buf: &str, patterns: &[&str]) -> usize {
    let bytes = buf.as_bytes();
    let max_check = patterns
        .iter()
        .map(|p| p.len().saturating_sub(1))
        .max()
        .unwrap_or(0)
        .min(bytes.len());
    for len in (1..=max_check).rev() {
        let suffix = &bytes[bytes.len() - len..];
        if patterns.iter().any(|p| p.as_bytes().starts_with(suffix)) {
            return len;
        }
    }
    0
}

fn is_prefix_of_any(buf: &str, patterns: &[&str]) -> bool {
    patterns.iter().any(|p| p.starts_with(buf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use athanor_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, TokTrie};
    use std::sync::Arc;

    fn collect_stream(mut emitter: ToolStreamEmitter, raw: &str, chunk_size: usize) -> (String, String, Vec<ParsedToolCall>) {
        let mut text = String::new();
        let mut reasoning = String::new();
        for chunk in raw.as_bytes().chunks(chunk_size) {
            let s = std::str::from_utf8(chunk).expect("ascii test input");
            for ev in emitter.push_str(s) {
                match ev {
                    ToolStreamEvent::TextDelta(t) => text.push_str(&t),
                    ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                    _ => {}
                }
            }
        }
        for ev in emitter.finish() {
            match ev {
                ToolStreamEvent::TextDelta(t) => text.push_str(&t),
                ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                _ => {}
            }
        }
        (text, reasoning, emitter.into_completed_calls())
    }

    fn byte_trie() -> Arc<TokTrie> {
        let mut vocab: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
        vocab.push(b"</s>".to_vec());
        let eos = (vocab.len() - 1) as u32;
        Arc::new(TokTrie::from_bytes(vocab, &[eos]).expect("byte trie"))
    }

    fn automaton_accepts(schema_json: &str, candidate: &str) -> bool {
        let trie = byte_trie();
        let mut auto = JsonSchemaAutomaton::new(schema_json, Arc::clone(&trie)).expect("valid schema");
        for &b in candidate.as_bytes() {
            if !auto.try_accept_token(b as u32).expect("step") {
                return false;
            }
        }
        auto.is_accepting()
    }

    #[test]
    fn xml_hermes_json_and_mistral_tool_calls_across_chunk_splits() {
        let xml = "pre<tool_call><function=lookup><parameter=key>a\"b</parameter></function></tool_call>post";
        let hermes_obj = "pre<tool_call>\n{\"name\":\"lookup\",\"arguments\":{\"key\":\"a\\\"b\",\"n\":2}}\n</tool_call>post";
        let hermes_str_args = "<tool_call>{\"name\":\"lookup\",\"arguments\":\"{\\\"key\\\": \\\"v\\\"}\"}</tool_call>";
        let hermes_arr = "<tool_call>[{\"name\":\"a\",\"arguments\":{\"x\":1}},{\"name\":\"b\",\"arguments\":{\"y\":2}}]</tool_call>";
        let mistral_arr = "ok[TOOL_CALLS] [{\"name\":\"a\",\"arguments\":{\"x\":\"hello [1]\"}}]done";
        let mistral_obj = "[TOOL_CALLS]{\"name\":\"ping\"}";

        for cs in [1usize, 3, 7, 64] {
            let (t, _, c) = collect_stream(ToolStreamEmitter::new(), xml, cs);
            assert_eq!(t, "prepost");
            assert_eq!(c.len(), 1);
            assert_eq!(c[0].name, "lookup");
            assert_eq!(c[0].arguments_value().unwrap(), json!({ "key": "a\"b" }));

            let (t, _, c) = collect_stream(ToolStreamEmitter::new(), hermes_obj, cs);
            assert_eq!(t, "prepost");
            assert_eq!(c.len(), 1);
            assert_eq!(c[0].name, "lookup");
            assert_eq!(c[0].arguments_value().unwrap(), json!({ "key": "a\"b", "n": 2 }));

            let (_, _, c) = collect_stream(ToolStreamEmitter::new(), hermes_str_args, cs);
            assert_eq!(c.len(), 1);
            assert_eq!(c[0].arguments_value().unwrap(), json!({ "key": "v" }));

            let (_, _, c) = collect_stream(ToolStreamEmitter::new(), hermes_arr, cs);
            assert_eq!(c.len(), 2);
            assert_eq!(c[0].name, "a");
            assert_eq!(c[1].name, "b");

            let (t, _, c) = collect_stream(ToolStreamEmitter::new(), mistral_arr, cs);
            assert_eq!(t, "okdone");
            assert_eq!(c.len(), 1);
            assert_eq!(c[0].name, "a");
            assert_eq!(c[0].arguments_value().unwrap(), json!({ "x": "hello [1]" }));

            let (t, _, c) = collect_stream(ToolStreamEmitter::new(), mistral_obj, cs);
            assert_eq!(t, "");
            assert_eq!(c.len(), 1);
            assert_eq!(c[0].name, "ping");
            assert_eq!(c[0].arguments_value().unwrap(), json!({}));
        }
    }

    #[test]
    fn custom_thinking_tags_and_prompt_prefilled_mode() {
        let raw_thought = "before<thought>step A\nstep B</thought>after";
        let (t, r, c) = collect_stream(
            ToolStreamEmitter::with_thinking_tags("<thought>", "</thought>"),
            raw_thought,
            2,
        );
        assert_eq!(r, "step A\nstep B");
        assert_eq!(t, "beforeafter");
        assert!(c.is_empty());

        let raw_pipe = "reasoning trace<|/thought|>final answer";
        let (t, r, _) = collect_stream(
            ToolStreamEmitter::new_in_thinking("<|thought|>", "<|/thought|>"),
            raw_pipe,
            1,
        );
        assert_eq!(r, "reasoning trace");
        assert_eq!(t, "final answer");
    }

    #[test]
    fn tools_disabled_emits_tool_markup_as_plain_text() {
        let mut emitter = ToolStreamEmitter::with_thinking_tags("<think>", "</think>");
        emitter.set_tools_enabled(false);
        let raw = "<think>ok</think>hi <tool_call>{\"name\":\"x\"}</tool_call> [TOOL_CALLS][{\"name\":\"y\"}]";
        let (t, r, c) = collect_stream(emitter, raw, 2);
        assert_eq!(r, "ok");
        assert_eq!(
            t,
            "hi <tool_call>{\"name\":\"x\"}</tool_call> [TOOL_CALLS][{\"name\":\"y\"}]"
        );
        assert!(c.is_empty());
    }

    #[test]
    fn build_tool_choice_schema_matches_automaton_for_forced_and_multi_tool() {
        assert!(build_tool_choice_schema(&[], None).is_none());

        let tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "$defs": { "Unit": { "type": "string", "enum": ["c", "f"] } },
                        "type": "object",
                        "properties": {
                            "city": { "type": "string" },
                            "unit": { "$ref": "#/$defs/Unit" }
                        },
                        "required": ["city"],
                        "additionalProperties": false
                    }
                }
            }),
            json!({
                "name": "add_numbers",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "a": { "type": "integer" },
                        "b": { "type": "integer" }
                    },
                    "required": ["a", "b"],
                    "additionalProperties": false
                }
            }),
        ];

        assert!(build_tool_choice_schema(&tools, Some("missing")).is_none());

        let forced = build_tool_choice_schema(&tools, Some("get_weather")).expect("forced schema");
        assert!(automaton_accepts(
            &forced,
            r#"{"name":"get_weather","arguments":{"city":"Tokyo","unit":"c"}}"#
        ));
        assert!(!automaton_accepts(
            &forced,
            r#"{"name":"add_numbers","arguments":{"a":1,"b":2}}"#
        ));
        assert!(!automaton_accepts(
            &forced,
            r#"{"name":"get_weather","arguments":{"unit":"c"}}"#
        ));

        let choice = build_tool_choice_schema(&tools, None).expect("multi-tool schema");
        assert!(automaton_accepts(
            &choice,
            r#"{"name":"get_weather","arguments":{"city":"Paris","unit":"f"}}"#
        ));
        assert!(automaton_accepts(
            &choice,
            r#"{"name":"add_numbers","arguments":{"a":3,"b":4}}"#
        ));
        assert!(!automaton_accepts(
            &choice,
            r#"{"name":"unknown_fn","arguments":{}}"#
        ));
        assert!(!automaton_accepts(
            &choice,
            r#"{"name":"add_numbers","arguments":{"bogus":1}}"#
        ));
    }

    #[test]
    fn qwen4_xml_framing_newlines_and_typed_parameters_all_splits() {
        let tools = vec![json!({
            "name": "search_files",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "limit": { "type": "integer" },
                    "recursive": { "type": "boolean" },
                    "tags": { "type": "array", "items": { "type": "string" } },
                    "code": { "type": "string" }
                }
            }
        })];
        let raw = "<think>checking</think><tool_call>\n\
                   <function=search_files>\n\
                   <parameter=path>\nsrc/lib.rs\n</parameter>\n\
                   <parameter=limit>\n50\n</parameter>\n\
                   <parameter=recursive>\ntrue\n</parameter>\n\
                   <parameter=tags>\n[\"rust\",\"gpu\"]\n</parameter>\n\
                   <parameter=code>\nfn a() {}\nfn b() {}\n\n</parameter>\n\
                   </function>\n\
                   </tool_call>";

        let expected = json!({
            "path": "src/lib.rs",
            "limit": 50,
            "recursive": true,
            "tags": ["rust", "gpu"],
            "code": "fn a() {}\nfn b() {}\n"
        });

        for chunk_size in [1usize, 2, 3, 5, 11, raw.len()] {
            let mut emitter = ToolStreamEmitter::new();
            emitter.set_tool_schemas(&tools);
            let mut arg_deltas = String::new();
            let mut reasoning = String::new();

            for chunk in raw.as_bytes().chunks(chunk_size) {
                let s = std::str::from_utf8(chunk).expect("ascii");
                for ev in emitter.push_str(s) {
                    match ev {
                        ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                        ToolStreamEvent::ToolArgumentsDelta { delta, .. } => {
                            arg_deltas.push_str(&delta);
                        }
                        _ => {}
                    }
                }
            }
            for ev in emitter.finish() {
                match ev {
                    ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                    ToolStreamEvent::ToolArgumentsDelta { delta, .. } => {
                        arg_deltas.push_str(&delta);
                    }
                    _ => {}
                }
            }

            assert_eq!(reasoning, "checking");
            let calls = emitter.into_completed_calls();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].name, "search_files");
            assert_eq!(arg_deltas, calls[0].arguments, "chunk_size={chunk_size}");
            let parsed: Value = serde_json::from_str(&calls[0].arguments).expect("valid json");
            assert_eq!(parsed, expected, "chunk_size={chunk_size}");
        }
    }

    #[test]
    fn strips_stray_think_close_inside_and_outside_tool_calls() {
        let raw = "hello</think> world\
                   <tool_call></think>\n\
                   <function=read_file></think>\n\
                   <parameter=path>src/main.rs</think></parameter>\n\
                   </function></think>\n\
                   </tool_call></think>!";
        for cs in [1usize, 2, 5, 19, raw.len()] {
            let (t, r, c) = collect_stream(ToolStreamEmitter::new(), raw, cs);
            assert_eq!(r, "", "chunk_size={cs}");
            assert_eq!(t, "hello world!", "chunk_size={cs}");
            assert_eq!(c.len(), 1);
            assert_eq!(c[0].name, "read_file");
            assert_eq!(
                c[0].arguments_value().unwrap(),
                json!({ "path": "src/main.rs" })
            );
        }
    }

    #[test]
    fn salvages_malformed_json_tool_arguments_and_falls_back_gracefully() {
        let trailing_comma = "<tool_call>{\"name\":\"edit\",\"arguments\":{\"a\":1,}}</tool_call>";
        let (_, _, c1) = collect_stream(ToolStreamEmitter::new(), trailing_comma, 3);
        assert_eq!(c1.len(), 1);
        assert_eq!(c1[0].name, "edit");
        assert_eq!(c1[0].arguments_value().unwrap(), json!({ "a": 1 }));

        let literal_nl = "<tool_call>{\"name\":\"edit\",\"arguments\":{\"code\":\"line1\nline2\",}}</tool_call>";
        let (_, _, c2) = collect_stream(ToolStreamEmitter::new(), literal_nl, 4);
        assert_eq!(c2.len(), 1);
        assert_eq!(c2[0].arguments_value().unwrap(), json!({ "code": "line1\nline2" }));

        let stringified_broken = "<tool_call>{\"name\":\"edit\",\"arguments\":\"{\\\"k\\\":\\\"a\nb\\\",}\"}</tool_call>";
        let (_, _, c3) = collect_stream(ToolStreamEmitter::new(), stringified_broken, 5);
        assert_eq!(c3.len(), 1);
        assert_eq!(c3[0].arguments_value().unwrap(), json!({ "k": "a\nb" }));

        let unrecoverable = "<tool_call>{\"name\":\"edit\",\"arguments\":\"raw non-json {[\"}</tool_call>";
        let (_, _, c4) = collect_stream(ToolStreamEmitter::new(), unrecoverable, 7);
        assert_eq!(c4.len(), 1);
        assert_eq!(c4[0].arguments_value().unwrap(), json!("raw non-json {["));

        let custom_tools = vec![json!({
            "type": "custom",
            "name": "apply_patch",
            "description": "Patch files"
        })];
        let schema = build_tool_choice_schema(&custom_tools, Some("apply_patch"))
            .expect("custom tool schema");
        assert!(automaton_accepts(
            &schema,
            r#"{"name":"apply_patch","arguments":{"input":"*** Begin Patch"}}"#
        ));
    }
}

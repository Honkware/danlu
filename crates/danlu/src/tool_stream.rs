use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};

pub const STOPS: &[&str] = &[
    "</parameter>",
    "</function>",
    "</tool_call>",
    "</arg_value>",
    "</｜DSML｜parameter>",
    "</|DSML|parameter>",
    "}|>",
    "</think>",
];
const TOOL_OPEN_TAG: &str = "<tool_call>";
const MISTRAL_OPEN_TAG: &str = "[TOOL_CALLS]";
const DSML_OPEN_FW: &str = "<\u{FF5C}DSML\u{FF5C}function_calls>";
const DSML_OPEN_ASCII: &str = "<|DSML|function_calls>";
const GEMMA_OPEN_TAG: &str = "<|call:";
const GEMMA_STR_DELIM: &str = "<|\"|>";
const GEMMA_CLOSE_TAG: &str = "}|>";
const TOOL_BODY_TAGS: &[&str] = &["</tool_call>", "<function=", "<arg_key>"];
const FN_BODY_TAGS: &[&str] = &["</function>", "<parameter="];
const GLM_BODY_TAGS: &[&str] = &["</tool_call>", "<arg_key>"];
const DSML_INVOKE_OPEN_FW: &str = "<\u{FF5C}DSML\u{FF5C}invoke";
const DSML_INVOKE_OPEN_ASCII: &str = "<|DSML|invoke";
const DSML_CALLS_CLOSE_FW: &str = "</\u{FF5C}DSML\u{FF5C}function_calls>";
const DSML_CALLS_CLOSE_ASCII: &str = "</|DSML|function_calls>";
const DSML_INVOKE_CLOSE_FW: &str = "</\u{FF5C}DSML\u{FF5C}invoke>";
const DSML_INVOKE_CLOSE_ASCII: &str = "</|DSML|invoke>";
const DSML_PARAM_OPEN_FW: &str = "<\u{FF5C}DSML\u{FF5C}parameter";
const DSML_PARAM_OPEN_ASCII: &str = "<|DSML|parameter";
const DSML_PARAM_CLOSE_FW: &str = "</\u{FF5C}DSML\u{FF5C}parameter>";
const DSML_PARAM_CLOSE_ASCII: &str = "</|DSML|parameter>";
const STRAY_THINK_CLOSE: &str = "</think>";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallError {
    pub name: Option<String>,
    pub raw_arguments: String,
    pub reason: String,
}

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
    ToolCallError(ToolCallError),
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
    InGlmFunction,
    InGlmArgKey,
    InGlmArgWaitValue,
    InGlmArgValue,
    InDsmlCalls,
    InDsmlInvoke,
    InDsmlParam,
    InMistralStart,
    InToolJson { from_mistral: bool },
    InGemmaCall,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct JsonScanState {
    cursor: usize,
    depth: usize,
    in_string: bool,
    escaped: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParamKind {
    String,
    NullableString,
    TypedJson,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParamEncoding {
    /// Stream immediately as a JSON string value (`"..."`).
    StreamString,
    /// Buffer until close tag and emit quoted string unless literal `"null"`.
    BufferNullableString,
    /// Buffer until close tag so numeric/boolean/object/array JSON literals
    /// can be emitted unquoted when valid JSON.
    BufferTypedJson,
}

impl ParamKind {
    fn to_encoding(self) -> ParamEncoding {
        match self {
            ParamKind::String => ParamEncoding::StreamString,
            ParamKind::NullableString => ParamEncoding::BufferNullableString,
            ParamKind::TypedJson => ParamEncoding::BufferTypedJson,
        }
    }
}

#[derive(Default)]
struct GemmaCallState {
    containers: Vec<char>,
    in_string: bool,
    expect_key: bool,
    key_buf: String,
    cur_key: Option<String>,
    val_buf: String,
}

struct ActiveToolCall {
    index: usize,
    id: String,
    name: String,
    args_json: String,
    param_count: usize,
    current_param_value: String,
    param_encoding: ParamEncoding,
    strip_framing_nl: bool,
    strip_leading_nl: bool,
    pending_leading_cr: bool,
    pending_trailing_nl: String,
}

pub struct ToolStreamEmitter {
    mode: ParseMode,
    buf: String,
    active: Option<ActiveToolCall>,
    completed: Vec<ParsedToolCall>,
    errors: Vec<ToolCallError>,
    think_open: String,
    think_close: String,
    tools_enabled: bool,
    json_scan: JsonScanState,
    known_tools: HashSet<String>,
    strict_validation: bool,
    param_kinds: HashMap<(String, String), ParamKind>,
    pending_glm_key: Option<String>,
    pending_named_json: Option<String>,
    gemma: Option<GemmaCallState>,
}

impl Default for ToolStreamEmitter {
    fn default() -> Self {
        Self::new()
    }
}

fn classify_type_name(t: &str) -> Option<(bool, bool)> {
    match t {
        "string" => Some((true, false)),
        "integer" | "number" | "boolean" | "array" | "object" => Some((false, true)),
        "null" => Some((false, false)),
        _ => None,
    }
}

fn classify_param_schema(schema: &Value) -> ParamKind {
    let Some(obj) = schema.as_object() else {
        return ParamKind::String;
    };
    if let Some(tval) = obj.get("type") {
        match tval {
            Value::String(s) => match s.as_str() {
                "integer" | "number" | "boolean" | "array" | "object" | "null" => {
                    return ParamKind::TypedJson;
                }
                _ => return ParamKind::String,
            },
            Value::Array(arr) => {
                let mut has_string = false;
                let mut has_null = false;
                let mut has_non_string = false;
                for item in arr {
                    if let Some(s) = item.as_str() {
                        if s == "null" {
                            has_null = true;
                        } else if let Some((is_str, is_non_str)) = classify_type_name(s) {
                            has_string |= is_str;
                            has_non_string |= is_non_str;
                        }
                    }
                }
                if has_string && !has_non_string {
                    return if has_null {
                        ParamKind::NullableString
                    } else {
                        ParamKind::String
                    };
                }
                if !has_string && (has_non_string || has_null) {
                    return ParamKind::TypedJson;
                }
                return ParamKind::String;
            }
            _ => {}
        }
    }
    for union_key in ["anyOf", "oneOf"] {
        if let Some(branches) = obj.get(union_key).and_then(Value::as_array) {
            let mut has_string = false;
            let mut has_null = false;
            let mut has_non_string = false;
            for br in branches {
                match classify_param_schema(br) {
                    ParamKind::String => has_string = true,
                    ParamKind::NullableString => {
                        has_string = true;
                        has_null = true;
                    }
                    ParamKind::TypedJson => {
                        let is_null_only = br
                            .get("type")
                            .and_then(Value::as_str)
                            .is_some_and(|s| s == "null");
                        if is_null_only {
                            has_null = true;
                        } else {
                            has_non_string = true;
                        }
                    }
                }
            }
            if has_string && !has_non_string {
                return if has_null {
                    ParamKind::NullableString
                } else {
                    ParamKind::String
                };
            }
            if !has_string && (has_non_string || has_null) {
                return ParamKind::TypedJson;
            }
            return ParamKind::String;
        }
    }
    ParamKind::String
}

fn parse_xml_attr(attrs: &str, attr_name: &str) -> Option<String> {
    let bytes = attrs.as_bytes();
    let needle = attr_name.as_bytes();
    let mut i = 0usize;
    while i + needle.len() < bytes.len() {
        let boundary_ok = i == 0 || bytes[i - 1].is_ascii_whitespace();
        if boundary_ok && &bytes[i..i + needle.len()] == needle {
            let mut j = i + needle.len();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'=' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && (bytes[j] == b'"' || bytes[j] == b'\'') {
                    let quote = bytes[j];
                    let val_start = j + 1;
                    if let Some(rel_end) = attrs[val_start..].find(quote as char) {
                        return Some(attrs[val_start..val_start + rel_end].to_string());
                    }
                }
            }
        }
        i += 1;
    }
    None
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
            errors: Vec::new(),
            think_open: open.into(),
            think_close: close.into(),
            tools_enabled: true,
            json_scan: JsonScanState::default(),
            known_tools: HashSet::new(),
            strict_validation: false,
            param_kinds: HashMap::new(),
            pending_glm_key: None,
            pending_named_json: None,
            gemma: None,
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
            errors: Vec::new(),
            think_open: open,
            think_close: close,
            tools_enabled: true,
            json_scan: JsonScanState::default(),
            known_tools: HashSet::new(),
            strict_validation: false,
            param_kinds: HashMap::new(),
            pending_glm_key: None,
            pending_named_json: None,
            gemma: None,
        }
    }

    pub fn set_tools_enabled(&mut self, enabled: bool) {
        self.tools_enabled = enabled;
    }

    /// Register OpenAI or Anthropic tool schemas so non-string parameter values
    /// (integers, numbers, booleans, arrays, objects) are emitted as native JSON literals,
    /// declared string / nullable-string fields stay quoted, and unknown tools fail closed.
    pub fn set_tool_schemas(&mut self, tools: &[Value]) {
        self.param_kinds.clear();
        self.known_tools.clear();
        for tool in tools {
            let Some((tool_name, params_opt)) = extract_tool_spec(tool) else {
                continue;
            };
            self.known_tools.insert(tool_name.to_string());
            let Some(params) = params_opt else {
                continue;
            };
            let Some(props) = params.get("properties").and_then(Value::as_object) else {
                continue;
            };
            for (param_name, prop_schema) in props {
                let kind = classify_param_schema(prop_schema);
                self.param_kinds
                    .insert((tool_name.to_string(), param_name.clone()), kind);
            }
        }
        self.strict_validation = !self.known_tools.is_empty();
    }

    fn is_valid_tool_name(&self, name: &str) -> bool {
        let trimmed = name.trim();
        !trimmed.is_empty() && (!self.strict_validation || self.known_tools.contains(trimmed))
    }

    fn record_error(
        &mut self,
        name: Option<String>,
        raw_arguments: impl Into<String>,
        reason: impl Into<String>,
        events: &mut Vec<ToolStreamEvent>,
    ) {
        let err = ToolCallError {
            name,
            raw_arguments: raw_arguments.into(),
            reason: reason.into(),
        };
        self.errors.push(err.clone());
        events.push(ToolStreamEvent::ToolCallError(err));
    }

    fn param_kind_for(&self, tool_name: &str, key: &str) -> Option<ParamKind> {
        self.param_kinds
            .get(&(tool_name.to_string(), key.to_string()))
            .copied()
    }

    fn begin_active_call(
        &mut self,
        name: String,
        strip_framing_nl: bool,
        events: &mut Vec<ToolStreamEvent>,
    ) -> bool {
        let clean = name.trim().to_string();
        if !self.is_valid_tool_name(&clean) {
            self.record_error(
                (!clean.is_empty()).then_some(clean.clone()),
                "",
                format!("unknown or disallowed tool name: {clean}"),
                events,
            );
            self.active = None;
            return false;
        }
        let index = self.completed.len();
        let id = format!("call_{index}");
        events.push(ToolStreamEvent::ToolCallStart {
            index,
            id: id.clone(),
            name: clean.clone(),
        });
        events.push(ToolStreamEvent::ToolArgumentsDelta {
            index,
            delta: "{".to_string(),
        });
        self.active = Some(ActiveToolCall {
            index,
            id,
            name: clean,
            args_json: "{".to_string(),
            param_count: 0,
            current_param_value: String::new(),
            param_encoding: ParamEncoding::StreamString,
            strip_framing_nl,
            strip_leading_nl: false,
            pending_leading_cr: false,
            pending_trailing_nl: String::new(),
        });
        true
    }

    fn open_active_param(
        &mut self,
        key: String,
        dsml_string_attr: Option<bool>,
        events: &mut Vec<ToolStreamEvent>,
    ) {
        let encoding = if let Some(active) = self.active.as_ref() {
            match self.param_kind_for(&active.name, &key) {
                Some(kind) => kind.to_encoding(),
                None => match dsml_string_attr {
                    Some(false) => ParamEncoding::BufferTypedJson,
                    Some(true) | None => ParamEncoding::StreamString,
                },
            }
        } else {
            return;
        };

        if let Some(active) = self.active.as_mut() {
            let quoted_key = serde_json::to_string(&key).unwrap_or_default();
            let mut delta = String::with_capacity(quoted_key.len() + 4);
            if active.param_count > 0 {
                delta.push(',');
            }
            delta.push_str(&quoted_key);
            if encoding == ParamEncoding::StreamString {
                delta.push_str(":\"");
            } else {
                delta.push(':');
            }
            active.param_encoding = encoding;
            active.args_json.push_str(&delta);
            active.param_count += 1;
            active.current_param_value.clear();
            active.strip_leading_nl = active.strip_framing_nl;
            active.pending_leading_cr = false;
            active.pending_trailing_nl.clear();
            events.push(ToolStreamEvent::ToolArgumentsDelta {
                index: active.index,
                delta,
            });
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
                        if let Some(idx) = self.buf.find(DSML_OPEN_FW)
                            && earliest.is_none_or(|(best, _, _)| idx < best)
                        {
                            earliest =
                                Some((idx, DSML_OPEN_FW.len(), Some(ParseMode::InDsmlCalls)));
                        }
                        if let Some(idx) = self.buf.find(DSML_OPEN_ASCII)
                            && earliest.is_none_or(|(best, _, _)| idx < best)
                        {
                            earliest = Some((
                                idx,
                                DSML_OPEN_ASCII.len(),
                                Some(ParseMode::InDsmlCalls),
                            ));
                        }
                        if let Some(idx) = self.buf.find(GEMMA_OPEN_TAG)
                            && earliest.is_none_or(|(best, _, _)| idx < best)
                        {
                            if let Some(rel_brace) =
                                self.buf[idx + GEMMA_OPEN_TAG.len()..].find('{')
                            {
                                let fn_name = self.buf
                                    [idx + GEMMA_OPEN_TAG.len()..idx + GEMMA_OPEN_TAG.len() + rel_brace]
                                    .to_string();
                                if idx > 0 {
                                    events.push(ToolStreamEvent::TextDelta(
                                        self.buf[..idx].to_string(),
                                    ));
                                }
                                let drain_len = idx + GEMMA_OPEN_TAG.len() + rel_brace + 1;
                                self.buf.drain(..drain_len);
                                self.begin_active_call(fn_name, false, &mut events);
                                self.gemma = Some(GemmaCallState {
                                    expect_key: true,
                                    ..GemmaCallState::default()
                                });
                                self.mode = ParseMode::InGemmaCall;
                                continue;
                            }
                            if idx > 0 {
                                events.push(ToolStreamEvent::TextDelta(self.buf[..idx].to_string()));
                                self.buf.drain(..idx);
                            }
                            break;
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

                    let mut open_tags: [&str; 8] = [""; 8];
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
                        for tag in [
                            TOOL_OPEN_TAG,
                            MISTRAL_OPEN_TAG,
                            DSML_OPEN_FW,
                            DSML_OPEN_ASCII,
                            GEMMA_OPEN_TAG,
                        ] {
                            open_tags[tag_count] = tag;
                            tag_count += 1;
                        }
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
                        self.pending_named_json = None;
                        self.mode = ParseMode::InToolJson { from_mistral: true };
                        continue;
                    }
                    if let Some(args_rel) = after_ws.find("[ARGS]") {
                        let fn_name = after_ws[..args_rel].trim().to_string();
                        self.buf.drain(..pos + args_rel + "[ARGS]".len());
                        self.json_scan = JsonScanState::default();
                        self.pending_named_json = Some(fn_name);
                        self.mode = ParseMode::InToolJson { from_mistral: true };
                        continue;
                    }
                    if after_ws.len() < 128 && !after_ws.contains(char::is_whitespace) {
                        break;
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
                            self.begin_active_call(name, true, &mut events);
                            self.mode = ParseMode::InFunction;
                            continue;
                        }
                        break;
                    }
                    if self.buf.starts_with('{') || self.buf.starts_with('[') {
                        self.json_scan = JsonScanState::default();
                        self.pending_named_json = None;
                        self.mode = ParseMode::InToolJson {
                            from_mistral: false,
                        };
                        continue;
                    }
                    // GLM-4.5/4.7/5.x embeds `<tool_call>func_name\n<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`.
                    if let Some(ak_pos) = self.buf.find("<arg_key>") {
                        let fn_name = self.buf[..ak_pos].trim().to_string();
                        self.buf.drain(..ak_pos);
                        if !fn_name.is_empty() {
                            self.begin_active_call(fn_name, true, &mut events);
                        }
                        self.mode = ParseMode::InGlmFunction;
                        continue;
                    }
                    if let Some(close_pos) = self.buf.find("</tool_call>") {
                        let body = self.buf[..close_pos].trim().to_string();
                        self.buf.drain(..close_pos + "</tool_call>".len());
                        if !body.is_empty() && self.is_valid_tool_name(&body) {
                            if self.begin_active_call(body, true, &mut events) {
                                self.close_active_function(&mut events);
                            }
                        } else if !body.is_empty() && self.strict_validation {
                            self.record_error(
                                Some(body.clone()),
                                "",
                                format!("unknown or malformed tool call: {body}"),
                                &mut events,
                            );
                        }
                        self.mode = ParseMode::Text;
                        continue;
                    }
                    if is_prefix_of_any(&self.buf, TOOL_BODY_TAGS)
                        || self.is_stray_think_prefix(&self.buf)
                        || self.buf.find('<').is_some_and(|i| i > 0)
                        || !self.buf.contains('<')
                    {
                        break;
                    }
                    self.buf.drain(..1);
                    continue;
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
                        if let Some(close_pos) = self.buf.find("</tool_call>")
                            && !from_mistral
                        {
                            let bad_raw = self.buf[..close_pos].trim().to_string();
                            self.buf.drain(..close_pos + "</tool_call>".len());
                            self.json_scan = JsonScanState::default();
                            let named = self.pending_named_json.take();
                            if let Some(val) = parse_json_with_salvage(&bad_raw, true) {
                                if let Some(fn_name) = named {
                                    self.emit_named_json_tool_call(&fn_name, &val, &mut events);
                                } else {
                                    self.emit_json_tool_calls(&val, &mut events);
                                }
                            } else if self.strict_validation {
                                self.record_error(
                                    named,
                                    bad_raw,
                                    "malformed JSON tool call payload",
                                    &mut events,
                                );
                            }
                            self.mode = ParseMode::Text;
                            continue;
                        }
                        break;
                    };

                    let raw_slice = self.buf[..end].to_string();
                    self.buf.drain(..end);
                    self.json_scan = JsonScanState::default();
                    let named = self.pending_named_json.take();
                    if let Some(val) = parse_json_with_salvage(&raw_slice, false) {
                        if let Some(fn_name) = named {
                            self.emit_named_json_tool_call(&fn_name, &val, &mut events);
                        } else {
                            self.emit_json_tool_calls(&val, &mut events);
                        }
                    } else if self.strict_validation {
                        self.record_error(
                            named,
                            raw_slice,
                            "unparseable JSON tool call arguments",
                            &mut events,
                        );
                    }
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
                            self.open_active_param(key, None, &mut events);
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

                    let mut stop_pats: [&str; 5] = [STOPS[0], STOPS[1], STOPS[2], STOPS[7], ""];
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
                ParseMode::InGlmFunction => {
                    trim_leading_ascii_ws(&mut self.buf);
                    if self.buf.is_empty() {
                        break;
                    }
                    if self.strip_leading_stray_think() {
                        continue;
                    }
                    if self.buf.starts_with("</tool_call>") {
                        self.buf.drain(.."</tool_call>".len());
                        self.close_active_function(&mut events);
                        self.mode = ParseMode::Text;
                        continue;
                    }
                    if self.buf.starts_with("<arg_key>") {
                        self.buf.drain(.."<arg_key>".len());
                        self.mode = ParseMode::InGlmArgKey;
                        continue;
                    }
                    if is_prefix_of_any(&self.buf, GLM_BODY_TAGS)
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
                ParseMode::InGlmArgKey => {
                    if let Some(pos) = self.buf.find("</arg_key>") {
                        let key = self.buf[..pos].trim().to_string();
                        self.buf.drain(..pos + "</arg_key>".len());
                        self.pending_glm_key = Some(key);
                        self.mode = ParseMode::InGlmArgWaitValue;
                        continue;
                    }
                    break;
                }
                ParseMode::InGlmArgWaitValue => {
                    trim_leading_ascii_ws(&mut self.buf);
                    if self.buf.is_empty() {
                        break;
                    }
                    if self.strip_leading_stray_think() {
                        continue;
                    }
                    if self.buf.starts_with("<arg_value>") {
                        self.buf.drain(.."<arg_value>".len());
                        let key = self.pending_glm_key.take().unwrap_or_default();
                        self.open_active_param(key, None, &mut events);
                        self.mode = ParseMode::InGlmArgValue;
                        continue;
                    }
                    if self.buf.starts_with("</tool_call>") {
                        self.pending_glm_key = None;
                        self.mode = ParseMode::InGlmFunction;
                        continue;
                    }
                    if is_prefix_of_any(&self.buf, &["<arg_value>", "</tool_call>"])
                        || self.is_stray_think_prefix(&self.buf)
                    {
                        break;
                    }
                    self.buf.drain(..1);
                    continue;
                }
                ParseMode::InGlmArgValue => {
                    let close_pos = self.buf.find("</arg_value>");
                    let mut think_hit: Option<(usize, usize)> = None;
                    if let Some(idx) = self.buf.find(STRAY_THINK_CLOSE)
                        && close_pos.is_none_or(|p| idx < p)
                    {
                        think_hit = Some((idx, STRAY_THINK_CLOSE.len()));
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
                        self.buf.drain(..idx + "</arg_value>".len());
                        self.mode = ParseMode::InGlmFunction;
                        continue;
                    }
                    let hold = trailing_prefix_len(&self.buf, &["</arg_value>", STRAY_THINK_CLOSE]);
                    let safe_end = self.buf.len() - hold;
                    if safe_end > 0 {
                        let raw_val = self.buf[..safe_end].to_string();
                        self.emit_param_fragment(&raw_val, &mut events);
                        self.buf.drain(..safe_end);
                    }
                    break;
                }
                ParseMode::InDsmlCalls => {
                    trim_leading_ascii_ws(&mut self.buf);
                    if self.buf.is_empty() {
                        break;
                    }
                    if let Some(rest) = self
                        .buf
                        .strip_prefix(DSML_CALLS_CLOSE_FW)
                        .or_else(|| self.buf.strip_prefix(DSML_CALLS_CLOSE_ASCII))
                    {
                        let drain_len = self.buf.len() - rest.len();
                        self.buf.drain(..drain_len);
                        self.mode = ParseMode::Text;
                        continue;
                    }
                    let invoke_tag_len = if self.buf.starts_with(DSML_INVOKE_OPEN_FW) {
                        Some(DSML_INVOKE_OPEN_FW.len())
                    } else if self.buf.starts_with(DSML_INVOKE_OPEN_ASCII) {
                        Some(DSML_INVOKE_OPEN_ASCII.len())
                    } else {
                        None
                    };
                    if let Some(pfx_len) = invoke_tag_len {
                        let after = &self.buf[pfx_len..];
                        if let Some(rel_gt) = after.find('>') {
                            let attrs = &after[..rel_gt];
                            let fn_name = parse_xml_attr(attrs, "name").unwrap_or_default();
                            self.buf.drain(..pfx_len + rel_gt + 1);
                            self.begin_active_call(fn_name, false, &mut events);
                            self.mode = ParseMode::InDsmlInvoke;
                            continue;
                        }
                        break;
                    }
                    if is_prefix_of_any(
                        &self.buf,
                        &[
                            DSML_CALLS_CLOSE_FW,
                            DSML_CALLS_CLOSE_ASCII,
                            DSML_INVOKE_OPEN_FW,
                            DSML_INVOKE_OPEN_ASCII,
                        ],
                    ) {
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
                ParseMode::InDsmlInvoke => {
                    trim_leading_ascii_ws(&mut self.buf);
                    if self.buf.is_empty() {
                        break;
                    }
                    if let Some(rest) = self
                        .buf
                        .strip_prefix(DSML_INVOKE_CLOSE_FW)
                        .or_else(|| self.buf.strip_prefix(DSML_INVOKE_CLOSE_ASCII))
                    {
                        let drain_len = self.buf.len() - rest.len();
                        self.buf.drain(..drain_len);
                        self.close_active_function(&mut events);
                        self.mode = ParseMode::InDsmlCalls;
                        continue;
                    }
                    let param_tag_len = if self.buf.starts_with(DSML_PARAM_OPEN_FW) {
                        Some(DSML_PARAM_OPEN_FW.len())
                    } else if self.buf.starts_with(DSML_PARAM_OPEN_ASCII) {
                        Some(DSML_PARAM_OPEN_ASCII.len())
                    } else {
                        None
                    };
                    if let Some(pfx_len) = param_tag_len {
                        let after = &self.buf[pfx_len..];
                        if let Some(rel_gt) = after.find('>') {
                            let attrs = &after[..rel_gt];
                            let key = parse_xml_attr(attrs, "name").unwrap_or_default();
                            let str_attr = parse_xml_attr(attrs, "string")
                                .map(|s| s.eq_ignore_ascii_case("true"));
                            self.buf.drain(..pfx_len + rel_gt + 1);
                            self.open_active_param(key, str_attr, &mut events);
                            self.mode = ParseMode::InDsmlParam;
                            continue;
                        }
                        break;
                    }
                    if is_prefix_of_any(
                        &self.buf,
                        &[
                            DSML_INVOKE_CLOSE_FW,
                            DSML_INVOKE_CLOSE_ASCII,
                            DSML_PARAM_OPEN_FW,
                            DSML_PARAM_OPEN_ASCII,
                        ],
                    ) {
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
                ParseMode::InDsmlParam => {
                    let close_hit = self
                        .buf
                        .find(DSML_PARAM_CLOSE_FW)
                        .map(|p| (p, DSML_PARAM_CLOSE_FW.len()))
                        .or_else(|| {
                            self.buf
                                .find(DSML_PARAM_CLOSE_ASCII)
                                .map(|p| (p, DSML_PARAM_CLOSE_ASCII.len()))
                        });
                    if let Some((idx, close_len)) = close_hit {
                        let raw_val = self.buf[..idx].to_string();
                        self.emit_param_fragment(&raw_val, &mut events);
                        self.close_active_param(true, &mut events);
                        self.buf.drain(..idx + close_len);
                        self.mode = ParseMode::InDsmlInvoke;
                        continue;
                    }
                    let hold = trailing_prefix_len(
                        &self.buf,
                        &[DSML_PARAM_CLOSE_FW, DSML_PARAM_CLOSE_ASCII],
                    );
                    let safe_end = self.buf.len() - hold;
                    if safe_end > 0 {
                        let raw_val = self.buf[..safe_end].to_string();
                        self.emit_param_fragment(&raw_val, &mut events);
                        self.buf.drain(..safe_end);
                    }
                    break;
                }
                ParseMode::InGemmaCall => {
                    if self.step_gemma_call(&mut events) {
                        continue;
                    }
                    break;
                }
            }
        }

        events
    }

    fn emit_gemma_delta(&mut self, piece: &str, events: &mut Vec<ToolStreamEvent>) {
        if piece.is_empty() {
            return;
        }
        if let Some(active) = self.active.as_mut() {
            active.args_json.push_str(piece);
            events.push(ToolStreamEvent::ToolArgumentsDelta {
                index: active.index,
                delta: piece.to_string(),
            });
        }
    }

    fn flush_gemma_primitive(&mut self, events: &mut Vec<ToolStreamEvent>) {
        let Some(ref mut g) = self.gemma else {
            return;
        };
        let raw = std::mem::take(&mut g.val_buf);
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }
        let cur_key = g.cur_key.clone();
        let top_level = g.containers.is_empty();
        let rendered = if top_level
            && let Some(ref key) = cur_key
            && let Some(ref active) = self.active
            && let Some(kind) = self.param_kind_for(&active.name, key)
        {
            match kind {
                ParamKind::String => serde_json::to_string(trimmed).unwrap_or_default(),
                ParamKind::NullableString => {
                    if trimmed == "null" {
                        "null".to_string()
                    } else {
                        serde_json::to_string(trimmed).unwrap_or_default()
                    }
                }
                ParamKind::TypedJson => trimmed.to_string(),
            }
        } else {
            trimmed.to_string()
        };
        self.emit_gemma_delta(&rendered, events);
    }

    fn step_gemma_call(&mut self, events: &mut Vec<ToolStreamEvent>) -> bool {
        let in_string = self.gemma.as_ref().is_some_and(|g| g.in_string);
        if in_string {
            if let Some(end_idx) = self.buf.find(GEMMA_STR_DELIM) {
                let raw = self.buf[..end_idx].to_string();
                self.buf.drain(..end_idx + GEMMA_STR_DELIM.len());
                let escaped = escape_json_str_inner(&raw);
                let mut piece = String::with_capacity(escaped.len() + 1);
                piece.push_str(&escaped);
                piece.push('"');
                self.emit_gemma_delta(&piece, events);
                if let Some(ref mut g) = self.gemma {
                    g.in_string = false;
                }
                return true;
            }
            let hold = trailing_prefix_len(&self.buf, &[GEMMA_STR_DELIM]);
            let safe_end = self.buf.len() - hold;
            if safe_end > 0 {
                let raw = self.buf[..safe_end].to_string();
                self.buf.drain(..safe_end);
                let escaped = escape_json_str_inner(&raw);
                self.emit_gemma_delta(&escaped, events);
            }
            return false;
        }

        if self.buf.is_empty() {
            return false;
        }
        let containers_empty = self.gemma.as_ref().is_none_or(|g| g.containers.is_empty());

        if containers_empty && self.buf.starts_with(GEMMA_CLOSE_TAG) {
            self.flush_gemma_primitive(events);
            self.buf.drain(..GEMMA_CLOSE_TAG.len());
            self.gemma = None;
            self.close_active_function(events);
            self.mode = ParseMode::Text;
            return true;
        }
        if self.buf.starts_with(GEMMA_STR_DELIM) {
            self.flush_gemma_primitive(events);
            self.buf.drain(..GEMMA_STR_DELIM.len());
            if let Some(ref mut g) = self.gemma {
                g.in_string = true;
                g.expect_key = false;
            }
            self.emit_gemma_delta("\"", events);
            return true;
        }

        let hold = trailing_prefix_len(&self.buf, &[GEMMA_STR_DELIM, GEMMA_CLOSE_TAG]);
        let next_delim = self
            .buf
            .find(GEMMA_STR_DELIM)
            .into_iter()
            .chain(self.buf.find(GEMMA_CLOSE_TAG))
            .min();
        let mut safe_end = match next_delim {
            Some(pos) => pos,
            None => self.buf.len() - hold,
        };
        if safe_end == 0 && !containers_empty && self.buf.starts_with(GEMMA_CLOSE_TAG) {
            safe_end = self.buf.chars().next().map_or(1, char::len_utf8);
        }
        if safe_end == 0 {
            return false;
        }

        let chunk = self.buf[..safe_end].to_string();
        self.buf.drain(..safe_end);
        for ch in chunk.chars() {
            let (expect_key, last_container) = self
                .gemma
                .as_ref()
                .map_or((false, None), |g| (g.expect_key, g.containers.last().copied()));
            if expect_key {
                match ch {
                    c if c.is_ascii_whitespace() => {}
                    ':' => {
                        let key = if let Some(ref mut g) = self.gemma {
                            let k = g.key_buf.trim().to_string();
                            g.key_buf.clear();
                            if g.containers.is_empty() {
                                g.cur_key = Some(k.clone());
                            }
                            g.expect_key = false;
                            k
                        } else {
                            String::new()
                        };
                        let mut delta = serde_json::to_string(&key).unwrap_or_default();
                        delta.push(':');
                        self.emit_gemma_delta(&delta, events);
                    }
                    '}' if last_container == Some('{') => {
                        if let Some(ref mut g) = self.gemma {
                            g.key_buf.clear();
                            g.containers.pop();
                            g.expect_key = false;
                        }
                        self.emit_gemma_delta("}", events);
                    }
                    _ => {
                        if let Some(ref mut g) = self.gemma {
                            g.key_buf.push(ch);
                        }
                    }
                }
            } else {
                match ch {
                    c if c.is_ascii_whitespace() => {}
                    '{' => {
                        self.flush_gemma_primitive(events);
                        if let Some(ref mut g) = self.gemma {
                            g.containers.push('{');
                            g.expect_key = true;
                        }
                        self.emit_gemma_delta("{", events);
                    }
                    '[' => {
                        self.flush_gemma_primitive(events);
                        if let Some(ref mut g) = self.gemma {
                            g.containers.push('[');
                            g.expect_key = false;
                        }
                        self.emit_gemma_delta("[", events);
                    }
                    '}' if last_container == Some('{') => {
                        self.flush_gemma_primitive(events);
                        if let Some(ref mut g) = self.gemma {
                            g.containers.pop();
                            g.expect_key = false;
                        }
                        self.emit_gemma_delta("}", events);
                    }
                    ']' if last_container == Some('[') => {
                        self.flush_gemma_primitive(events);
                        if let Some(ref mut g) = self.gemma {
                            g.containers.pop();
                            g.expect_key = false;
                        }
                        self.emit_gemma_delta("]", events);
                    }
                    ',' => {
                        self.flush_gemma_primitive(events);
                        if let Some(ref mut g) = self.gemma {
                            g.expect_key = g.containers.last() != Some(&'[');
                            if g.containers.is_empty() {
                                g.cur_key = None;
                            }
                        }
                        self.emit_gemma_delta(",", events);
                    }
                    _ => {
                        if let Some(ref mut g) = self.gemma {
                            g.val_buf.push(ch);
                        }
                    }
                }
            }
        }
        true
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
                let named = self.pending_named_json.take();
                if let Some(val) = parse_json_with_salvage(cleaned.trim(), true) {
                    if let Some(fn_name) = named {
                        self.emit_named_json_tool_call(&fn_name, &val, &mut events);
                    } else {
                        self.emit_json_tool_calls(&val, &mut events);
                    }
                } else if self.strict_validation && !cleaned.trim().is_empty() {
                    self.record_error(
                        named,
                        cleaned,
                        "truncated or malformed JSON tool call payload",
                        &mut events,
                    );
                }
                self.json_scan = JsonScanState::default();
                self.mode = ParseMode::Text;
            }
            ParseMode::InParameter | ParseMode::InGlmArgValue | ParseMode::InDsmlParam => {
                let tail = std::mem::take(&mut self.buf);
                self.emit_param_fragment(&tail, &mut events);
                self.close_active_param(false, &mut events);
                self.close_active_function(&mut events);
                self.mode = ParseMode::Text;
            }
            ParseMode::InFunction
            | ParseMode::InGlmFunction
            | ParseMode::InGlmArgKey
            | ParseMode::InGlmArgWaitValue
            | ParseMode::InDsmlInvoke => {
                self.buf.clear();
                self.pending_glm_key = None;
                self.close_active_function(&mut events);
                self.mode = ParseMode::Text;
            }
            ParseMode::InGemmaCall => {
                let in_str = self.gemma.as_ref().is_some_and(|g| g.in_string);
                if in_str {
                    let tail = std::mem::take(&mut self.buf);
                    let escaped = escape_json_str_inner(&tail);
                    let mut piece = escaped;
                    piece.push('"');
                    self.emit_gemma_delta(&piece, &mut events);
                } else {
                    self.flush_gemma_primitive(&mut events);
                    self.buf.clear();
                }
                self.gemma = None;
                self.close_active_function(&mut events);
                self.mode = ParseMode::Text;
            }
            ParseMode::InToolCall | ParseMode::InDsmlCalls => {
                self.buf.clear();
                self.mode = ParseMode::Text;
            }
        }
        events
    }

    pub fn completed_calls(&self) -> &[ParsedToolCall] {
        &self.completed
    }

    pub fn errors(&self) -> &[ToolCallError] {
        &self.errors
    }

    pub fn into_completed_calls(self) -> Vec<ParsedToolCall> {
        self.completed
    }

    pub fn into_results(self) -> (Vec<ParsedToolCall>, Vec<ToolCallError>) {
        (self.completed, self.errors)
    }

    fn emit_named_json_tool_call(
        &mut self,
        fn_name: &str,
        args_val: &Value,
        events: &mut Vec<ToolStreamEvent>,
    ) {
        let synthetic = json!({
            "name": fn_name,
            "arguments": args_val,
        });
        self.emit_json_tool_calls(&synthetic, events);
    }

    fn emit_json_tool_calls(&mut self, val: &Value, events: &mut Vec<ToolStreamEvent>) {
        let items: &[Value] = match val {
            Value::Array(arr) => arr.as_slice(),
            Value::Object(_) => std::slice::from_ref(val),
            _ => {
                if self.strict_validation {
                    self.record_error(
                        None,
                        val.to_string(),
                        "expected JSON tool call object or array",
                        events,
                    );
                }
                return;
            }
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
                if self.strict_validation {
                    self.record_error(
                        None,
                        item.to_string(),
                        "tool call object missing function name",
                        events,
                    );
                }
                continue;
            };
            if !self.is_valid_tool_name(name) {
                self.record_error(
                    (!name.trim().is_empty()).then(|| name.trim().to_string()),
                    raw_args.map_or_else(String::new, Value::to_string),
                    format!("unknown or disallowed tool name: {}", name.trim()),
                    events,
                );
                continue;
            }

            let arguments = match raw_args {
                None | Some(Value::Null) => "{}".to_string(),
                Some(Value::String(s)) => {
                    let trimmed = s.trim();
                    if trimmed.is_empty() {
                        "{}".to_string()
                    } else if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                        if self.strict_validation && !v.is_object() {
                            self.record_error(
                                Some(name.trim().to_string()),
                                s.clone(),
                                "tool call arguments must be a JSON object",
                                events,
                            );
                            continue;
                        }
                        trimmed.to_string()
                    } else if let Some(v) = parse_json_with_salvage(trimmed, !self.strict_validation)
                    {
                        if self.strict_validation && !v.is_object() {
                            self.record_error(
                                Some(name.trim().to_string()),
                                s.clone(),
                                "tool call arguments must be a JSON object",
                                events,
                            );
                            continue;
                        }
                        v.to_string()
                    } else if self.strict_validation {
                        self.record_error(
                            Some(name.trim().to_string()),
                            s.clone(),
                            "unparseable tool call JSON arguments",
                            events,
                        );
                        continue;
                    } else {
                        Value::String(s.clone()).to_string()
                    }
                }
                Some(other) => {
                    if self.strict_validation && !other.is_object() {
                        self.record_error(
                            Some(name.trim().to_string()),
                            other.to_string(),
                            "tool call arguments must be a JSON object",
                            events,
                        );
                        continue;
                    }
                    other.to_string()
                }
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
                name: name.trim().to_string(),
            });
            events.push(ToolStreamEvent::ToolArgumentsDelta {
                index,
                delta: arguments.clone(),
            });
            events.push(ToolStreamEvent::ToolCallEnd { index });
            self.completed.push(ParsedToolCall {
                index,
                id,
                name: name.trim().to_string(),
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

        if !active.strip_framing_nl {
            Self::push_param_payload(active, s, events);
            return;
        }

        // Hold at most one trailing `\r`, `\n`, or `\r\n` so framing
        // newline before close tag can be dropped without breaking streaming.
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
            ParamEncoding::BufferNullableString => {
                let trimmed = active.current_param_value.trim();
                let rendered = if trimmed == "null" {
                    "null".to_string()
                } else {
                    serde_json::to_string(&active.current_param_value)
                        .unwrap_or_else(|_| "\"\"".to_string())
                };
                active.args_json.push_str(&rendered);
                events.push(ToolStreamEvent::ToolArgumentsDelta {
                    index: active.index,
                    delta: rendered,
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
            let (final_args, valid_obj) = match serde_json::from_str::<Value>(&active.args_json) {
                Ok(v) => (active.args_json.clone(), v.is_object()),
                Err(_) => match parse_json_with_salvage(&active.args_json, !self.strict_validation)
                {
                    Some(v) => (v.to_string(), v.is_object()),
                    None => (active.args_json.clone(), false),
                },
            };
            if self.strict_validation && !valid_obj {
                self.record_error(
                    Some(active.name),
                    active.args_json,
                    "unparseable structured tool call arguments",
                    events,
                );
                return;
            }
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
    in_string = false;
    escaped = false;
    let mut open_stack: Vec<char> = Vec::new();
    for (idx, ch) in escaped_pass.char_indices() {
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
            '}' | ']' if open_stack.last() == Some(&ch) => {
                open_stack.pop();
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
    use danlu_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, TokTrie};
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

    fn collect_char_stream(
        mut emitter: ToolStreamEmitter,
        raw: &str,
        chunk_chars: usize,
    ) -> (String, String, Vec<ParsedToolCall>, Vec<ToolCallError>) {
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut errors = Vec::new();
        let chars: Vec<char> = raw.chars().collect();
        for group in chars.chunks(chunk_chars.max(1)) {
            let chunk: String = group.iter().collect();
            for ev in emitter.push_str(&chunk) {
                match ev {
                    ToolStreamEvent::TextDelta(t) => text.push_str(&t),
                    ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                    ToolStreamEvent::ToolCallError(err) => errors.push(err),
                    _ => {}
                }
            }
        }
        for ev in emitter.finish() {
            match ev {
                ToolStreamEvent::TextDelta(t) => text.push_str(&t),
                ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                ToolStreamEvent::ToolCallError(err) => errors.push(err),
                _ => {}
            }
        }
        let (calls, stored_errors) = emitter.into_results();
        assert_eq!(errors, stored_errors);
        (text, reasoning, calls, stored_errors)
    }

    #[test]
    fn glm_xml_kv_tool_calls_across_chunk_splits() {
        let schema = vec![json!({
            "type": "function",
            "function": {
                "name": "search_files",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "max_results": { "type": "integer" },
                        "case_sensitive": { "type": "boolean" }
                    }
                }
            }
        })];
        let raw = "checking\n<tool_call>search_files\n\
                   <arg_key>query</arg_key><arg_value>fn main\n\t042</arg_value>\n\
                   <arg_key>max_results</arg_key><arg_value>15</arg_value>\n\
                   <arg_key>case_sensitive</arg_key><arg_value>false</arg_value>\n\
                   </tool_call>done";
        for cs in [1usize, 2, 5, raw.len()] {
            let mut em = ToolStreamEmitter::new();
            em.set_tool_schemas(&schema);
            let (t, r, calls, errs) = collect_char_stream(em, raw, cs);
            assert!(errs.is_empty(), "cs={cs}: {errs:?}");
            assert_eq!(r, "", "cs={cs}");
            assert_eq!(t, "checking\ndone", "cs={cs}");
            assert_eq!(calls.len(), 1, "cs={cs}");
            assert_eq!(calls[0].name, "search_files");
            assert_eq!(
                calls[0].arguments_value().unwrap(),
                json!({
                    "query": "fn main\n\t042",
                    "max_results": 15,
                    "case_sensitive": false
                })
            );
        }
    }

    #[test]
    fn deepseek_dsml_fullwidth_and_ascii_with_multibyte_char_chunks() {
        let schema = vec![json!({
            "type": "function",
            "function": {
                "name": "run_cmd",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cmd": { "type": "string" },
                        "timeout_s": { "type": "integer" },
                        "dry_run": { "type": "boolean" }
                    }
                }
            }
        })];
        let fw = "pre<｜DSML｜function_calls>\
                  <｜DSML｜invoke name=\"run_cmd\">\
                  <｜DSML｜parameter name=\"cmd\" string=\"true\">007</｜DSML｜parameter>\
                  <｜DSML｜parameter name=\"timeout_s\" string=\"false\">30</｜DSML｜parameter>\
                  <｜DSML｜parameter name=\"dry_run\" string=\"false\">true</｜DSML｜parameter>\
                  </｜DSML｜invoke></｜DSML｜function_calls>post";
        let ascii = "pre<|DSML|function_calls>\
                     <|DSML|invoke name=\"run_cmd\">\
                     <|DSML|parameter name=\"cmd\" string=\"true\">007</|DSML|parameter>\
                     <|DSML|parameter name=\"timeout_s\" string=\"false\">30</|DSML|parameter>\
                     <|DSML|parameter name=\"dry_run\" string=\"false\">true</|DSML|parameter>\
                     </|DSML|invoke></|DSML|function_calls>post";

        for raw in [fw, ascii] {
            for cs in [1usize, 3, 7, raw.chars().count()] {
                let mut em = ToolStreamEmitter::new();
                em.set_tool_schemas(&schema);
                let (t, _, calls, errs) = collect_char_stream(em, raw, cs);
                assert!(errs.is_empty(), "cs={cs}: {errs:?}");
                assert_eq!(t, "prepost", "cs={cs}");
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].name, "run_cmd");
                assert_eq!(
                    calls[0].arguments_value().unwrap(),
                    json!({ "cmd": "007", "timeout_s": 30, "dry_run": true })
                );
            }
        }
    }

    #[test]
    fn mistral_args_and_array_across_chunk_splits() {
        let named = "start[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Boston\",\"days\":3}end";
        let arr = "[TOOL_CALLS][{\"name\":\"ping\",\"arguments\":{\"n\":1}}]";
        for cs in [1usize, 2, 7, named.len()] {
            let (t, _, calls, errs) = collect_char_stream(ToolStreamEmitter::new(), named, cs);
            assert!(errs.is_empty(), "cs={cs}: {errs:?}");
            assert_eq!(t, "startend");
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].name, "get_weather");
            assert_eq!(
                calls[0].arguments_value().unwrap(),
                json!({ "city": "Boston", "days": 3 })
            );

            let (t2, _, c2, e2) = collect_char_stream(ToolStreamEmitter::new(), arr, cs);
            assert!(e2.is_empty());
            assert_eq!(t2, "");
            assert_eq!(c2.len(), 1);
            assert_eq!(c2[0].name, "ping");
            assert_eq!(c2[0].arguments_value().unwrap(), json!({ "n": 1 }));
        }
    }

    #[test]
    fn gemma4_call_nested_containers_and_schema_string_preservation() {
        let schema = vec![json!({
            "type": "function",
            "function": {
                "name": "edit",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "zip": { "type": "string" },
                        "edits": { "type": "array" },
                        "count": { "type": "integer" }
                    }
                }
            }
        })];
        let raw = "before<|call:edit{zip:02138,edits:[{old:<|\"|>a<|\"|>,new:<|\"|>b<|\"|>}],count:2}|>after";
        for cs in [1usize, 2, 5, raw.len()] {
            let mut em = ToolStreamEmitter::new();
            em.set_tool_schemas(&schema);
            let (t, _, calls, errs) = collect_char_stream(em, raw, cs);
            assert!(errs.is_empty(), "cs={cs}: {errs:?}");
            assert_eq!(t, "beforeafter", "cs={cs}");
            assert_eq!(calls.len(), 1, "cs={cs}");
            assert_eq!(calls[0].name, "edit");
            assert_eq!(
                calls[0].arguments_value().unwrap(),
                json!({
                    "zip": "02138",
                    "edits": [{ "old": "a", "new": "b" }],
                    "count": 2
                })
            );
        }
    }

    #[test]
    fn json_schema_type_arrays_and_union_classification() {
        let schema = vec![json!({
            "type": "function",
            "function": {
                "name": "record_item",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": { "type": ["string"] },
                        "note": { "type": ["string", "null"] },
                        "limit": { "type": ["integer", "null"] },
                        "tag": { "anyOf": [{ "type": "string" }, { "type": "null" }] },
                        "alt_id": { "oneOf": [{ "type": "string" }, { "type": "integer" }] }
                    }
                }
            }
        })];
        let raw = "<tool_call><function=record_item>\
                   <parameter=code>0042</parameter>\
                   <parameter=note>null</parameter>\
                   <parameter=limit>9</parameter>\
                   <parameter=tag>123</parameter>\
                   <parameter=alt_id>456</parameter>\
                   </function></tool_call>";
        let mut em = ToolStreamEmitter::new();
        em.set_tool_schemas(&schema);
        let (t, _, calls, errs) = collect_char_stream(em, raw, 4);
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(t, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].arguments_value().unwrap(),
            json!({
                "code": "0042",
                "note": null,
                "limit": 9,
                "tag": "123",
                "alt_id": "456"
            })
        );
    }

    #[test]
    fn strict_validation_fails_closed_without_text_leakage() {
        let schema = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" }
                    }
                }
            }
        })];

        // 1. Unknown tool name
        let unknown_xml = "ok <tool_call><function=rm_rf><parameter=path>/</parameter></function></tool_call> done";
        let mut em1 = ToolStreamEmitter::new();
        em1.set_tool_schemas(&schema);
        let (t1, _, c1, e1) = collect_char_stream(em1, unknown_xml, 3);
        assert_eq!(t1, "ok  done");
        assert!(c1.is_empty());
        assert_eq!(e1.len(), 1);
        assert_eq!(e1[0].name.as_deref(), Some("rm_rf"));

        // 2. Unparseable JSON args inside known tool
        let bad_json = "ok <tool_call>{\"name\":\"read_file\",\"arguments\":\"{not valid json\"}</tool_call> done";
        let mut em2 = ToolStreamEmitter::new();
        em2.set_tool_schemas(&schema);
        let (t2, _, c2, e2) = collect_char_stream(em2, bad_json, 4);
        assert_eq!(t2, "ok  done");
        assert!(c2.is_empty());
        assert_eq!(e2.len(), 1);
        assert_eq!(e2[0].name.as_deref(), Some("read_file"));

        // 3. Non-object JSON arguments
        let non_obj = "<tool_call>{\"name\":\"read_file\",\"arguments\":[1,2,3]}</tool_call>";
        let mut em3 = ToolStreamEmitter::new();
        em3.set_tool_schemas(&schema);
        let (t3, _, c3, e3) = collect_char_stream(em3, non_obj, 5);
        assert_eq!(t3, "");
        assert!(c3.is_empty());
        assert_eq!(e3.len(), 1);
    }
}

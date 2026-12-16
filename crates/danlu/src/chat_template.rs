use danlu_ir::model::ModelConfig;
use minijinja::Environment;
use minijinja::syntax::SyntaxConfig;
use minijinja_contrib::pycompat::unknown_method_callback;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatTemplateFamily {
    ChatMl,
    Llama3,
    Mistral,
    Gemma,
    Glm,
    DeepSeek,
    Kimi,
    Generic,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: Value,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ChatToolCall>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedChatTemplate {
    pub family: ChatTemplateFamily,
    pub jinja_source: Option<String>,
    pub bos_token: String,
    pub eos_token: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChatRenderOptions<'a> {
    pub tools: Option<&'a [Value]>,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<&'a str>,
    pub add_generation_prompt: bool,
}

impl Default for ChatRenderOptions<'_> {
    fn default() -> Self {
        Self {
            tools: None,
            enable_thinking: None,
            reasoning_effort: None,
            add_generation_prompt: true,
        }
    }
}

fn inspect_template_text(raw: &str) -> Option<ChatTemplateFamily> {
    if raw.contains("<|im_user|>") || raw.contains("<|im_assistant|>") || raw.contains("<|im_middle|>") {
        Some(ChatTemplateFamily::Kimi)
    } else if raw.contains("<｜begin▁of▁sentence｜>")
        || raw.contains("<｜User｜>")
        || raw.contains("<｜Assistant｜>")
    {
        Some(ChatTemplateFamily::DeepSeek)
    } else if raw.contains("<|im_start|>") {
        Some(ChatTemplateFamily::ChatMl)
    } else if raw.contains("<|start_header_id|>") {
        Some(ChatTemplateFamily::Llama3)
    } else if raw.contains("<start_of_turn>") || raw.contains("<|turn>") {
        Some(ChatTemplateFamily::Gemma)
    } else if raw.contains("[gMASK]<sop>")
        || (raw.contains("<|user|>") && raw.contains("<|assistant|>"))
    {
        Some(ChatTemplateFamily::Glm)
    } else if raw.contains("[INST]") {
        Some(ChatTemplateFamily::Mistral)
    } else {
        None
    }
}

fn extract_tokenizer_chat_template(val: &Value) -> Option<&str> {
    let ct = val.get("chat_template")?;
    match ct {
        Value::String(s) if !s.trim().is_empty() => Some(s.as_str()),
        Value::Array(items) => {
            if let Some(default_tmpl) = items.iter().find_map(|item| {
                let is_default = item.get("name").and_then(Value::as_str) == Some("default");
                let tmpl = item
                    .get("template")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())?;
                is_default.then_some(tmpl)
            }) {
                return Some(default_tmpl);
            }
            items.iter().find_map(|item| {
                item.get("template")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
            })
        }
        _ => None,
    }
}

fn extract_special_token(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Object(map)) => map
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        _ => String::new(),
    }
}

pub fn detect_template_family(
    cfg: &ModelConfig,
    tokenizer_config_json: Option<&str>,
) -> ChatTemplateFamily {
    if let Some(raw_json) = tokenizer_config_json {
        if let Ok(val) = serde_json::from_str::<Value>(raw_json)
            && let Some(tmpl) = extract_tokenizer_chat_template(&val)
            && let Some(family) = inspect_template_text(tmpl)
        {
            return family;
        }
        if let Some(family) = inspect_template_text(raw_json) {
            return family;
        }
    }

    match cfg.model_type.to_ascii_lowercase().as_str() {
        "qwen2" | "qwen2_moe" | "qwen3" | "qwen3_moe" | "qwen3_next" | "qwen35"
        | "qwen35moe" | "qwen3_5" | "qwen4_moe" | "qwen4_moe_text" | "qwen4exp" | "yi"
        | "internlm2" => ChatTemplateFamily::ChatMl,
        "llama" | "llama3" => ChatTemplateFamily::Llama3,
        "mistral" | "mixtral" => ChatTemplateFamily::Mistral,
        "glm" | "glm4" | "glm4_moe" | "chatglm" => ChatTemplateFamily::Glm,
        other if other.starts_with("deepseek") => ChatTemplateFamily::DeepSeek,
        other if other.starts_with("kimi") || other.starts_with("moonshot") => {
            ChatTemplateFamily::Kimi
        }
        other if other.starts_with("gemma") => ChatTemplateFamily::Gemma,
        _ => ChatTemplateFamily::Generic,
    }
}

pub fn resolve_chat_template(
    cfg: &ModelConfig,
    tokenizer_config_json: Option<&str>,
    gguf_chat_template: Option<&str>,
    standalone_jinja: Option<&str>,
) -> ResolvedChatTemplate {
    let parsed_tok = tokenizer_config_json.and_then(|raw| serde_json::from_str::<Value>(raw).ok());
    let bos_token = extract_special_token(parsed_tok.as_ref().and_then(|v| v.get("bos_token")));
    let eos_token = extract_special_token(parsed_tok.as_ref().and_then(|v| v.get("eos_token")));

    let jinja_source = standalone_jinja
        .filter(|s| !s.trim().is_empty())
        .map(ToString::to_string)
        .or_else(|| {
            parsed_tok
                .as_ref()
                .and_then(extract_tokenizer_chat_template)
                .map(ToString::to_string)
        })
        .or_else(|| {
            gguf_chat_template
                .filter(|s| !s.trim().is_empty())
                .map(ToString::to_string)
        });

    let family = jinja_source
        .as_deref()
        .and_then(inspect_template_text)
        .unwrap_or_else(|| detect_template_family(cfg, tokenizer_config_json));

    ResolvedChatTemplate {
        family,
        jinja_source,
        bos_token,
        eos_token,
    }
}

fn raise_exception(msg: String) -> Result<String, minijinja::Error> {
    Err(minijinja::Error::new(
        minijinja::ErrorKind::InvalidOperation,
        msg,
    ))
}

fn strftime_now(fmt: String) -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    // Howard Hinnant civil-from-days algorithm over UTC epoch.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);

    const MONTHS_SHORT: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    const MONTHS_FULL: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let m_idx = (month as usize).saturating_sub(1).min(11);

    fmt.replace("%Y", &format!("{year:04}"))
        .replace("%m", &format!("{month:02}"))
        .replace("%d", &format!("{day:02}"))
        .replace("%b", MONTHS_SHORT[m_idx])
        .replace("%B", MONTHS_FULL[m_idx])
        .replace("%H", &format!("{hour:02}"))
        .replace("%M", &format!("{minute:02}"))
        .replace("%S", &format!("{second:02}"))
        .replace("%F", &format!("{year:04}-{month:02}-{day:02}"))
        .replace("%T", &format!("{hour:02}:{minute:02}:{second:02}"))
}

fn filter_dictsort(
    val: minijinja::Value,
) -> Result<Vec<(minijinja::Value, minijinja::Value)>, minijinja::Error> {
    let mut pairs = Vec::new();
    if let Ok(iter) = val.try_iter() {
        for k in iter {
            if let Ok(v) = val.get_item(&k) {
                pairs.push((k, v));
            }
        }
    }
    pairs.sort_by_key(|a| a.0.to_string());
    Ok(pairs)
}

fn jinja_value_to_json(val: &minijinja::Value) -> Value {
    use minijinja::value::ValueKind;
    match val.kind() {
        ValueKind::Undefined | ValueKind::None => Value::Null,
        ValueKind::Bool => Value::Bool(val.is_true()),
        ValueKind::Number => {
            if let Some(i) = val.as_i64() {
                Value::from(i)
            } else if let Ok(u) = u64::try_from(val.clone()) {
                Value::from(u)
            } else if let Ok(f) = f64::try_from(val.clone()) {
                serde_json::Number::from_f64(f).map_or(Value::Null, Value::Number)
            } else {
                Value::Null
            }
        }
        ValueKind::String => Value::String(val.as_str().unwrap_or_default().to_string()),
        ValueKind::Bytes => Value::String(
            String::from_utf8_lossy(val.as_bytes().unwrap_or_default()).into_owned(),
        ),
        ValueKind::Seq | ValueKind::Iterable => {
            let mut items = Vec::new();
            if let Ok(iter) = val.try_iter() {
                for item in iter {
                    items.push(jinja_value_to_json(&item));
                }
            }
            Value::Array(items)
        }
        ValueKind::Map => {
            let mut map = serde_json::Map::new();
            if let Ok(iter) = val.try_iter() {
                for k in iter {
                    if let Ok(v) = val.get_item(&k) {
                        map.insert(k.to_string(), jinja_value_to_json(&v));
                    }
                }
            }
            Value::Object(map)
        }
        _ => Value::String(val.to_string()),
    }
}

fn filter_tojson_compat(
    val: minijinja::Value,
    kwargs: minijinja::value::Kwargs,
) -> Result<String, minijinja::Error> {
    let indent_val: Option<minijinja::Value> = kwargs.get("indent").ok();
    let _ensure_ascii: Option<bool> = kwargs.get("ensure_ascii").ok(); // ignore: Rust serde_json outputs valid UTF-8 cleanly.
    kwargs.assert_all_used()?;
    let json_val = jinja_value_to_json(&val);
    let indent = indent_val.and_then(|v| {
        if let Some(n) = v.as_usize() {
            Some(n)
        } else if v.is_true() {
            Some(2)
        } else {
            None
        }
    });
    if let Some(ind) = indent {
        let pad = vec![b' '; ind];
        let mut buf = Vec::new();
        let fmt = serde_json::ser::PrettyFormatter::with_indent(&pad);
        let mut ser = serde_json::Serializer::with_formatter(&mut buf, fmt);
        serde::Serialize::serialize(&json_val, &mut ser).map_err(|e| {
            minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
        })?;
        Ok(String::from_utf8(buf).unwrap_or_default())
    } else {
        serde_json::to_string(&json_val).map_err(|e| {
            minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
        })
    }
}

fn chat_jinja_env() -> &'static Environment<'static> {
    static ENV: OnceLock<Environment<'static>> = OnceLock::new();
    ENV.get_or_init(|| {
        let mut env = Environment::new();
        // Match HuggingFace ImmutableSandboxedEnvironment whitespace settings.
        if let Ok(syntax) = SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
        {
            env.set_syntax(syntax);
        }
        env.set_auto_escape_callback(|_| minijinja::AutoEscape::None);
        env.set_unknown_method_callback(unknown_method_callback);
        env.add_function("raise_exception", raise_exception);
        env.add_function("strftime_now", strftime_now);
        env.add_filter("dictsort", filter_dictsort);
        env.add_filter("tojson", filter_tojson_compat);
        env
    })
}

fn json_to_jinja(v: &Value) -> minijinja::Value {
    match v {
        Value::Null => minijinja::Value::from(()),
        Value::Bool(b) => minijinja::Value::from(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                minijinja::Value::from(i)
            } else if let Some(u) = n.as_u64() {
                minijinja::Value::from(u)
            } else {
                minijinja::Value::from(n.as_f64().unwrap_or(0.0))
            }
        }
        Value::String(s) => minijinja::Value::from(s.as_str()),
        Value::Array(items) => minijinja::Value::from(
            items.iter().map(json_to_jinja).collect::<Vec<_>>(),
        ),
        Value::Object(map) => {
            let sorted: BTreeMap<&String, &Value> = map.iter().collect();
            minijinja::Value::from_pairs(
                sorted.into_iter().map(|(k, val)| (k.as_str(), json_to_jinja(val))),
            )
        }
    }
}

pub fn canonicalize_json_value(v: &Value) -> Value {
    match v {
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json_value).collect()),
        Value::Object(map) => {
            let sorted: BTreeMap<&String, &Value> = map.iter().collect();
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, val) in sorted {
                out.insert(k.clone(), canonicalize_json_value(val));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// Strip HuggingFace `{% generation %}` / `{% endgeneration %}` extension tags
/// (including whitespace-control `-` variants) that standard MiniJinja does not parse.
fn strip_hf_generation_tags(source: &str) -> Cow<'_, str> {
    if !source.contains("generation") {
        return Cow::Borrowed(source);
    }
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    let mut modified = false;
    while let Some(open) = rest.find("{%") {
        let after_open = &rest[open + 2..];
        if let Some(close_rel) = after_open.find("%}") {
            let inner = after_open[..close_rel]
                .trim_start_matches('-')
                .trim_end_matches('-')
                .trim();
            if inner == "generation" || inner == "endgeneration" {
                out.push_str(&rest[..open]);
                rest = &after_open[close_rel + 2..];
                modified = true;
                continue;
            }
            out.push_str(&rest[..open + 2 + close_rel + 2]);
            rest = &after_open[close_rel + 2..];
        } else {
            break;
        }
    }
    if !modified {
        return Cow::Borrowed(source);
    }
    out.push_str(rest);
    Cow::Owned(out)
}

/// Normalize Anthropic-style `{name, description, input_schema}` and OpenAI
/// Responses-style `{type: "custom", ...}` tool definitions into canonical
/// OpenAI/Jinja-compatible `{type: "function", function: {name, description, parameters}}`
/// with deterministic sorted JSON key ordering for radix KV prefix caching.
pub fn normalize_tools_for_template(tools: &[Value]) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            let Some(obj) = tool.as_object() else {
                return canonicalize_json_value(tool);
            };
            let kind = obj.get("type").and_then(Value::as_str);
            if kind == Some("function")
                && let Some(func) = obj.get("function").and_then(Value::as_object)
            {
                if func.contains_key("parameters") || !func.contains_key("input_schema") {
                    return canonicalize_json_value(tool);
                }
                let mut new_func = func.clone();
                if let Some(schema) = new_func.remove("input_schema") {
                    new_func.insert("parameters".to_string(), schema);
                }
                let mut new_obj = obj.clone();
                new_obj.insert("function".to_string(), Value::Object(new_func));
                return canonicalize_json_value(&Value::Object(new_obj));
            }
            if kind == Some("custom") {
                let inner = obj.get("custom").and_then(Value::as_object).unwrap_or(obj);
                if let Some(name) = inner.get("name").and_then(Value::as_str) {
                    let mut func = serde_json::Map::new();
                    func.insert("name".to_string(), Value::String(name.to_string()));
                    if let Some(desc) = inner.get("description").or_else(|| obj.get("description")) {
                        func.insert("description".to_string(), desc.clone());
                    }
                    let params = inner
                        .get("parameters")
                        .or_else(|| inner.get("input_schema"))
                        .or_else(|| obj.get("parameters"))
                        .or_else(|| obj.get("input_schema"))
                        .cloned()
                        .unwrap_or_else(|| serde_json::json!({ "type": "object", "properties": {} }));
                    func.insert("parameters".to_string(), params);
                    let mut wrapped = serde_json::Map::new();
                    wrapped.insert("type".to_string(), Value::String("function".to_string()));
                    wrapped.insert("function".to_string(), Value::Object(func));
                    return canonicalize_json_value(&Value::Object(wrapped));
                }
            }
            if let Some(name) = obj.get("name").and_then(Value::as_str) {
                let mut func = serde_json::Map::new();
                func.insert("name".to_string(), Value::String(name.to_string()));
                if let Some(desc) = obj.get("description") {
                    func.insert("description".to_string(), desc.clone());
                }
                if let Some(params) = obj.get("parameters").or_else(|| obj.get("input_schema")) {
                    func.insert("parameters".to_string(), params.clone());
                } else {
                    func.insert(
                        "parameters".to_string(),
                        serde_json::json!({ "type": "object", "properties": {} }),
                    );
                }
                let mut wrapped = serde_json::Map::new();
                wrapped.insert("type".to_string(), Value::String("function".to_string()));
                wrapped.insert("function".to_string(), Value::Object(func));
                return canonicalize_json_value(&Value::Object(wrapped));
            }
            canonicalize_json_value(tool)
        })
        .collect()
}

fn is_system_like_role(role: &str) -> bool {
    role.eq_ignore_ascii_case("system") || role.eq_ignore_ascii_case("developer")
}

/// Folds multiple leading `system`/`developer` messages into a single leading message
/// and converts mid-conversation `system`/`developer` injections into cleanly
/// delimited `[System context]` blocks inside `user` messages so strict Jinja
/// templates never fail or drop mid-turn instructions.
pub fn normalize_messages_for_template(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut out: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    let mut seen_non_system = false;
    let mut pending_user_prefix: Option<String> = None;

    for msg in messages {
        if is_system_like_role(&msg.role) {
            let trimmed = msg.content.trim();
            if trimmed.is_empty() {
                continue;
            }
            if !seen_non_system {
                if let Some(first) = out.first_mut() {
                    if !first.content.is_empty() {
                        first.content.push_str("\n\n");
                    }
                    first.content.push_str(trimmed);
                    if msg.role.eq_ignore_ascii_case("system") {
                        first.role = "system".to_string();
                    }
                } else {
                    let mut copy = msg.clone();
                    copy.content = trimmed.to_string();
                    out.push(copy);
                }
                continue;
            }

            let block = format!("[System context]\n{trimmed}\n[/System context]");
            if let Some(last) = out.last_mut()
                && last.role.eq_ignore_ascii_case("user")
                && last.tool_calls.is_empty()
            {
                if !last.content.trim().is_empty() {
                    last.content.push_str("\n\n");
                }
                last.content.push_str(&block);
            } else if let Some(prev) = pending_user_prefix.as_mut() {
                prev.push_str("\n\n");
                prev.push_str(&block);
            } else {
                pending_user_prefix = Some(block);
            }
            continue;
        }

        seen_non_system = true;
        if let Some(prefix) = pending_user_prefix.take() {
            if msg.role.eq_ignore_ascii_case("user") && msg.tool_calls.is_empty() {
                let mut merged = msg.clone();
                merged.content = if merged.content.trim().is_empty() {
                    prefix
                } else {
                    format!("{prefix}\n\n{}", merged.content)
                };
                out.push(merged);
                continue;
            }
            out.push(ChatMessage::text("user", prefix));
        }
        out.push(msg.clone());
    }

    if let Some(trailing) = pending_user_prefix {
        out.push(ChatMessage::text("user", trailing));
    }
    out
}

fn fold_leading_system_into_user(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(messages.len());
    let mut pending_sys = String::new();
    for msg in messages {
        if is_system_like_role(&msg.role) {
            let trimmed = msg.content.trim();
            if !trimmed.is_empty() {
                if !pending_sys.is_empty() {
                    pending_sys.push_str("\n\n");
                }
                pending_sys.push_str(trimmed);
            }
        } else if !pending_sys.is_empty() && msg.role.eq_ignore_ascii_case("user") {
            let mut merged = msg.clone();
            let block = format!("[System context]\n{pending_sys}\n[/System context]");
            pending_sys.clear();
            merged.content = if merged.content.trim().is_empty() {
                block
            } else {
                format!("{block}\n\n{}", merged.content)
            };
            out.push(merged);
        } else {
            if !pending_sys.is_empty() {
                let block = format!("[System context]\n{pending_sys}\n[/System context]");
                pending_sys.clear();
                out.push(ChatMessage::text("user", block));
            }
            out.push(msg.clone());
        }
    }
    if !pending_sys.is_empty() {
        out.push(ChatMessage::text(
            "user",
            format!("[System context]\n{pending_sys}\n[/System context]"),
        ));
    }
    out
}

fn tool_call_to_jinja(call: &ChatToolCall) -> minijinja::Value {
    let args_val = match &call.arguments {
        Value::Object(_) => json_to_jinja(&call.arguments),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                minijinja::Value::from_pairs(std::iter::empty::<(&str, minijinja::Value)>())
            } else if let Ok(parsed @ Value::Object(_)) = serde_json::from_str::<Value>(trimmed) {
                json_to_jinja(&parsed)
            } else {
                minijinja::Value::from(s.as_str())
            }
        }
        Value::Null => minijinja::Value::from_pairs(std::iter::empty::<(&str, minijinja::Value)>()),
        other => json_to_jinja(other),
    };
    let func = minijinja::Value::from_pairs([
        ("name", minijinja::Value::from(call.name.as_str())),
        ("arguments", args_val),
    ]);
    let mut pairs: Vec<(&str, minijinja::Value)> = vec![
        ("type", minijinja::Value::from("function")),
        ("function", func),
    ];
    if let Some(id) = call.id.as_deref() {
        pairs.push(("id", minijinja::Value::from(id)));
    }
    minijinja::Value::from_pairs(pairs)
}

fn message_to_jinja(m: &ChatMessage) -> minijinja::Value {
    let mut pairs: Vec<(&str, minijinja::Value)> = vec![
        ("role", minijinja::Value::from(m.role.as_str())),
        ("content", minijinja::Value::from(m.content.as_str())),
    ];
    if let Some(rc) = m.reasoning_content.as_deref() {
        pairs.push(("reasoning_content", minijinja::Value::from(rc)));
    }
    if let Some(tc_id) = m.tool_call_id.as_deref() {
        pairs.push(("tool_call_id", minijinja::Value::from(tc_id)));
    }
    if let Some(name) = m.name.as_deref() {
        pairs.push(("name", minijinja::Value::from(name)));
    }
    if !m.tool_calls.is_empty() {
        let calls: Vec<minijinja::Value> = m.tool_calls.iter().map(tool_call_to_jinja).collect();
        pairs.push(("tool_calls", minijinja::Value::from(calls)));
    }
    minijinja::Value::from_pairs(pairs)
}

pub fn render_chat_prompt(
    tmpl: &ResolvedChatTemplate,
    messages: &[ChatMessage],
    opts: &ChatRenderOptions<'_>,
) -> String {
    let normalized = normalize_messages_for_template(messages);
    if let Some(raw_source) = tmpl.jinja_source.as_deref() {
        let source = strip_hf_generation_tags(raw_source);
        if let Ok(compiled) = chat_jinja_env().template_from_str(source.as_ref()) {
            let render_with = |msgs: &[ChatMessage]| -> Result<String, minijinja::Error> {
                let msg_vals: Vec<minijinja::Value> = msgs.iter().map(message_to_jinja).collect();

                let mut ctx_pairs: Vec<(&str, minijinja::Value)> = vec![
                    ("messages", minijinja::Value::from(msg_vals)),
                    (
                        "add_generation_prompt",
                        minijinja::Value::from(opts.add_generation_prompt),
                    ),
                    ("bos_token", minijinja::Value::from(tmpl.bos_token.as_str())),
                    ("eos_token", minijinja::Value::from(tmpl.eos_token.as_str())),
                ];
                if let Some(enable_thinking) = opts.enable_thinking {
                    ctx_pairs.push(("enable_thinking", minijinja::Value::from(enable_thinking)));
                }
                if let Some(effort) = opts.reasoning_effort {
                    ctx_pairs.push(("reasoning_effort", minijinja::Value::from(effort)));
                }
                if let Some(tools) = opts.tools.filter(|t| !t.is_empty()) {
                    let tool_vals: Vec<minijinja::Value> =
                        tools.iter().map(json_to_jinja).collect();
                    ctx_pairs.push(("tools", minijinja::Value::from(tool_vals)));
                }
                compiled.render(minijinja::Value::from_pairs(ctx_pairs))
            };

            if let Ok(rendered) = render_with(&normalized) {
                return rendered;
            }
            if normalized
                .iter()
                .any(|m| m.role.eq_ignore_ascii_case("developer"))
            {
                let mut dev_as_sys = normalized.clone();
                for m in &mut dev_as_sys {
                    if m.role.eq_ignore_ascii_case("developer") {
                        m.role = "system".to_string();
                    }
                }
                if let Ok(rendered) = render_with(&dev_as_sys) {
                    return rendered;
                }
            }
            if normalized.iter().any(|m| is_system_like_role(&m.role)) {
                let folded = fold_leading_system_into_user(&normalized);
                if let Ok(rendered) = render_with(&folded) {
                    return rendered;
                }
            }
        }
    }

    let tools_json = opts
        .tools
        .filter(|t| !t.is_empty())
        .and_then(|t| {
            let canonical: Vec<Value> = t.iter().map(canonicalize_json_value).collect();
            serde_json::to_string(&canonical).ok()
        });
    format_chat_prompt(tmpl.family, &normalized, tools_json.as_deref())
}

pub fn stop_strings(family: ChatTemplateFamily) -> &'static [&'static str] {
    match family {
        ChatTemplateFamily::ChatMl => &["<|im_end|>", "<|endoftext|>"],
        ChatTemplateFamily::Llama3 => &["<|eot_id|>"],
        ChatTemplateFamily::Mistral => &["</s>"],
        ChatTemplateFamily::Gemma => &["<end_of_turn>", "<turn|>"],
        ChatTemplateFamily::Glm => &["<|user|>", "<|endoftext|>", "<|observation|>"],
        ChatTemplateFamily::DeepSeek => &["<｜end▁of▁sentence｜>"],
        ChatTemplateFamily::Kimi => &["<|im_end|>", "[EOT]"],
        ChatTemplateFamily::Generic => &[],
    }
}

pub fn encode_prompt_without_double_bos(
    tok: &danlu_quant::Tokenizer,
    prompt_str: &str,
) -> Vec<u32> {
    let without_bos = tok.encode(prompt_str, false);
    if let Some(bos) = tok.bos_id()
        && without_bos.first().copied() != Some(bos)
    {
        return tok.encode(prompt_str, true);
    }
    without_bos
}

pub fn prepare_run_prompt(
    tmpl: &ResolvedChatTemplate,
    user_prompt: &str,
    raw: bool,
    thinking_budget: Option<usize>,
) -> String {
    if raw {
        return user_prompt.to_string();
    }
    render_chat_prompt(
        tmpl,
        &[ChatMessage::text("user", user_prompt)],
        &ChatRenderOptions {
            tools: None,
            enable_thinking: thinking_budget.map(|b| b > 0),
            reasoning_effort: None,
            add_generation_prompt: true,
        },
    )
}

fn render_fallback_message_body(msg: &ChatMessage) -> String {
    if msg.tool_calls.is_empty() {
        return msg.content.clone();
    }
    let mut out = msg.content.clone();
    for call in &msg.tool_calls {
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str("<tool_call>\n<function=");
        out.push_str(&call.name);
        out.push_str(">\n");
        if let Some(map) = call.arguments.as_object() {
            for (k, v) in map {
                out.push_str("<parameter=");
                out.push_str(k);
                out.push_str(">\n");
                match v {
                    Value::String(s) => out.push_str(s),
                    other => out.push_str(&other.to_string()),
                }
                out.push_str("\n</parameter>\n");
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    out
}

fn prepare_messages(messages: &[ChatMessage], tools_json: Option<&str>) -> Vec<ChatMessage> {
    let mut out: Vec<ChatMessage> = messages
        .iter()
        .map(|m| {
            let mut copy = m.clone();
            if !copy.tool_calls.is_empty() {
                copy.content = render_fallback_message_body(&copy);
                copy.tool_calls.clear();
            }
            copy
        })
        .collect();
    let Some(tools) = tools_json.map(str::trim).filter(|t| !t.is_empty()) else {
        return out;
    };
    let tool_block = format!("Available tools:\n{tools}");
    if let Some(first_sys) = out
        .iter_mut()
        .find(|m| m.role.eq_ignore_ascii_case("system") || m.role.eq_ignore_ascii_case("developer"))
    {
        if first_sys.content.trim().is_empty() {
            first_sys.content = tool_block;
        } else {
            first_sys.content = format!("{}\n\n{tool_block}", first_sys.content);
        }
    } else {
        out.insert(0, ChatMessage::text("system", tool_block));
    }
    out
}

pub fn format_chat_prompt(
    family: ChatTemplateFamily,
    messages: &[ChatMessage],
    tools_json: Option<&str>,
) -> String {
    let prepared = prepare_messages(messages, tools_json);
    let mut prompt = String::new();

    match family {
        ChatTemplateFamily::ChatMl => {
            for msg in &prepared {
                let role = if msg.role.eq_ignore_ascii_case("developer") {
                    "system"
                } else {
                    msg.role.as_str()
                };
                prompt.push_str("<|im_start|>");
                prompt.push_str(role);
                prompt.push('\n');
                prompt.push_str(&msg.content);
                prompt.push_str("<|im_end|>\n");
            }
            prompt.push_str("<|im_start|>assistant\n");
        }
        ChatTemplateFamily::Llama3 => {
            for msg in &prepared {
                let role = if msg.role.eq_ignore_ascii_case("developer") {
                    "system"
                } else {
                    msg.role.as_str()
                };
                prompt.push_str("<|start_header_id|>");
                prompt.push_str(role);
                prompt.push_str("<|end_header_id|>\n\n");
                prompt.push_str(&msg.content);
                prompt.push_str("<|eot_id|>");
            }
            prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        }
        ChatTemplateFamily::Mistral => {
            let mut pending_sys = String::new();
            for msg in &prepared {
                if msg.role.eq_ignore_ascii_case("system")
                    || msg.role.eq_ignore_ascii_case("developer")
                {
                    if !msg.content.is_empty() {
                        if !pending_sys.is_empty() {
                            pending_sys.push_str("\n\n");
                        }
                        pending_sys.push_str(&msg.content);
                    }
                } else if msg.role.eq_ignore_ascii_case("assistant") {
                    prompt.push_str(&msg.content);
                    prompt.push_str("</s>");
                } else {
                    prompt.push_str("[INST] ");
                    if !pending_sys.is_empty() {
                        prompt.push_str(&pending_sys);
                        pending_sys.clear();
                        if !msg.content.is_empty() {
                            prompt.push_str("\n\n");
                        }
                    }
                    prompt.push_str(&msg.content);
                    prompt.push_str(" [/INST]");
                }
            }
            if !pending_sys.is_empty() {
                prompt.push_str("[INST] ");
                prompt.push_str(&pending_sys);
                prompt.push_str(" [/INST]");
            }
        }
        ChatTemplateFamily::Gemma => {
            let mut pending_sys = String::new();
            for msg in &prepared {
                if msg.role.eq_ignore_ascii_case("system")
                    || msg.role.eq_ignore_ascii_case("developer")
                {
                    if !msg.content.is_empty() {
                        if !pending_sys.is_empty() {
                            pending_sys.push_str("\n\n");
                        }
                        pending_sys.push_str(&msg.content);
                    }
                } else {
                    let role = if msg.role.eq_ignore_ascii_case("assistant") {
                        "model"
                    } else {
                        "user"
                    };
                    prompt.push_str("<start_of_turn>");
                    prompt.push_str(role);
                    prompt.push('\n');
                    if !pending_sys.is_empty() && role == "user" {
                        prompt.push_str(&pending_sys);
                        pending_sys.clear();
                        if !msg.content.is_empty() {
                            prompt.push_str("\n\n");
                        }
                    }
                    prompt.push_str(&msg.content);
                    prompt.push_str("<end_of_turn>\n");
                }
            }
            if !pending_sys.is_empty() {
                prompt.push_str("<start_of_turn>user\n");
                prompt.push_str(&pending_sys);
                prompt.push_str("<end_of_turn>\n");
            }
            prompt.push_str("<start_of_turn>model\n");
        }
        ChatTemplateFamily::Glm => {
            prompt.push_str("[gMASK]<sop>");
            for msg in &prepared {
                let role = if msg.role.eq_ignore_ascii_case("developer") {
                    "system"
                } else {
                    msg.role.as_str()
                };
                prompt.push_str("<|");
                prompt.push_str(role);
                prompt.push_str("|>\n");
                prompt.push_str(&msg.content);
                if !msg.content.ends_with('\n') {
                    prompt.push('\n');
                }
            }
            prompt.push_str("<|assistant|>\n");
        }
        ChatTemplateFamily::DeepSeek => {
            prompt.push_str("<｜begin▁of▁sentence｜>");
            let mut pending_sys = String::new();
            for msg in &prepared {
                if msg.role.eq_ignore_ascii_case("system")
                    || msg.role.eq_ignore_ascii_case("developer")
                {
                    if !pending_sys.is_empty() {
                        pending_sys.push_str("\n\n");
                    }
                    pending_sys.push_str(&msg.content);
                } else if msg.role.eq_ignore_ascii_case("assistant") {
                    prompt.push_str(&render_fallback_message_body(msg));
                    prompt.push_str("<｜end▁of▁sentence｜>");
                } else {
                    if !pending_sys.is_empty() {
                        prompt.push_str(&pending_sys);
                        prompt.push_str("\n\n");
                        pending_sys.clear();
                    }
                    prompt.push_str("<｜User｜>");
                    prompt.push_str(&msg.content);
                    prompt.push_str("<｜Assistant｜>");
                }
            }
            if !pending_sys.is_empty() {
                prompt.push_str(&pending_sys);
                prompt.push_str("\n\n<｜Assistant｜>");
            } else if !prompt.ends_with("<｜Assistant｜>") {
                prompt.push_str("<｜Assistant｜>");
            }
        }
        ChatTemplateFamily::Kimi => {
            for msg in &prepared {
                if msg.role.eq_ignore_ascii_case("system")
                    || msg.role.eq_ignore_ascii_case("developer")
                {
                    prompt.push_str("<|im_system|>system<|im_middle|>");
                    prompt.push_str(&msg.content);
                    prompt.push_str("<|im_end|>");
                } else if msg.role.eq_ignore_ascii_case("assistant") {
                    prompt.push_str("<|im_assistant|>assistant<|im_middle|>");
                    prompt.push_str(&render_fallback_message_body(msg));
                    prompt.push_str("<|im_end|>");
                } else {
                    prompt.push_str("<|im_user|>user<|im_middle|>");
                    prompt.push_str(&msg.content);
                    prompt.push_str("<|im_end|>");
                }
            }
            prompt.push_str("<|im_assistant|>assistant<|im_middle|>");
        }
        ChatTemplateFamily::Generic => {
            for msg in &prepared {
                prompt.push_str("<|");
                prompt.push_str(&msg.role);
                prompt.push_str("|>\n");
                prompt.push_str(&msg.content);
                prompt.push('\n');
            }
            prompt.push_str("<|assistant|>\n");
        }
    }

    prompt
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_cfg(model_type: &str) -> ModelConfig {
        ModelConfig {
            model_type: model_type.to_string(),
            ..ModelConfig::default()
        }
    }

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage::text(role, content)
    }

    #[test]
    fn detect_prefers_tokenizer_config_over_model_type() {
        let cfg = sample_cfg("llama");
        assert_eq!(detect_template_family(&cfg, None), ChatTemplateFamily::Llama3);

        let gemma_override =
            r#"{"chat_template": "{% for m in messages %}<start_of_turn>{{ m.role }}"}"#;
        assert_eq!(
            detect_template_family(&cfg, Some(gemma_override)),
            ChatTemplateFamily::Gemma
        );

        let chatml_override = r#"{"chat_template": "<|im_start|>user\n{{ content }}<|im_end|>"}"#;
        assert_eq!(
            detect_template_family(&sample_cfg("mistral"), Some(chatml_override)),
            ChatTemplateFamily::ChatMl
        );

        assert_eq!(
            detect_template_family(&sample_cfg("qwen3_moe"), None),
            ChatTemplateFamily::ChatMl
        );
        assert_eq!(
            detect_template_family(&sample_cfg("mistral"), None),
            ChatTemplateFamily::Mistral
        );
        assert_eq!(
            detect_template_family(&sample_cfg("gemma4_text"), None),
            ChatTemplateFamily::Gemma
        );
        assert_eq!(
            detect_template_family(&sample_cfg("unknown_arch"), None),
            ChatTemplateFamily::Generic
        );
    }

    #[test]
    fn formats_all_five_template_families_and_folds_system_and_tools() {
        let msgs = vec![
            msg("system", "Be concise."),
            msg("user", "Hello"),
            msg("assistant", "Hi!"),
            msg("user", "Call check"),
        ];
        let tools = Some(r#"[{"name":"check"}]"#);

        let chatml = format_chat_prompt(ChatTemplateFamily::ChatMl, &msgs, tools);
        assert!(chatml.starts_with(
            "<|im_start|>system\nBe concise.\n\nAvailable tools:\n[{\"name\":\"check\"}]<|im_end|>\n"
        ));
        assert!(chatml.ends_with("<|im_start|>assistant\n"));
        assert_eq!(
            stop_strings(ChatTemplateFamily::ChatMl),
            &["<|im_end|>", "<|endoftext|>"]
        );

        let llama3 = format_chat_prompt(ChatTemplateFamily::Llama3, &msgs, None);
        assert!(!llama3.contains("<|begin_of_text|>"));
        assert!(
            llama3.starts_with("<|start_header_id|>system<|end_header_id|>\n\nBe concise.<|eot_id|>")
        );
        assert!(llama3.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
        assert_eq!(stop_strings(ChatTemplateFamily::Llama3), &["<|eot_id|>"]);

        let mistral = format_chat_prompt(ChatTemplateFamily::Mistral, &msgs, tools);
        assert_eq!(
            mistral,
            "[INST] Be concise.\n\nAvailable tools:\n[{\"name\":\"check\"}]\n\nHello [/INST]Hi!</s>[INST] Call check [/INST]"
        );
        assert_eq!(stop_strings(ChatTemplateFamily::Mistral), &["</s>"]);

        let gemma = format_chat_prompt(ChatTemplateFamily::Gemma, &msgs, tools);
        assert!(!gemma.contains("<start_of_turn>system"));
        assert_eq!(
            gemma,
            "<start_of_turn>user\nBe concise.\n\nAvailable tools:\n[{\"name\":\"check\"}]\n\nHello<end_of_turn>\n<start_of_turn>model\nHi!<end_of_turn>\n<start_of_turn>user\nCall check<end_of_turn>\n<start_of_turn>model\n"
        );
        assert_eq!(
            stop_strings(ChatTemplateFamily::Gemma),
            &["<end_of_turn>", "<turn|>"]
        );

        let glm = format_chat_prompt(ChatTemplateFamily::Glm, &msgs, None);
        assert_eq!(
            glm,
            "[gMASK]<sop><|system|>\nBe concise.\n<|user|>\nHello\n<|assistant|>\nHi!\n<|user|>\nCall check\n<|assistant|>\n"
        );
        assert_eq!(
            stop_strings(ChatTemplateFamily::Glm),
            &["<|user|>", "<|endoftext|>", "<|observation|>"]
        );

        let generic = format_chat_prompt(ChatTemplateFamily::Generic, &msgs, None);
        assert_eq!(
            generic,
            "<|system|>\nBe concise.\n<|user|>\nHello\n<|assistant|>\nHi!\n<|user|>\nCall check\n<|assistant|>\n"
        );
        assert!(stop_strings(ChatTemplateFamily::Generic).is_empty());
    }

    #[test]
    fn resolve_chat_template_precedence_and_tokens() {
        let cfg = sample_cfg("llama");
        let tok_cfg = json!({
            "bos_token": { "content": "<s>" },
            "eos_token": "</s>",
            "chat_template": [
                { "name": "tool_use", "template": "<|im_start|>tool\n{{ messages }}<|im_end|>" },
                { "name": "default", "template": "[INST] {{ messages[0].content }} [/INST]" }
            ]
        })
        .to_string();

        let from_tok = resolve_chat_template(
            &cfg,
            Some(&tok_cfg),
            Some("<start_of_turn>user\n{{ messages }}<end_of_turn>"),
            None,
        );
        assert_eq!(from_tok.family, ChatTemplateFamily::Mistral);
        assert_eq!(from_tok.bos_token, "<s>");
        assert_eq!(from_tok.eos_token, "</s>");
        assert_eq!(
            from_tok.jinja_source.as_deref(),
            Some("[INST] {{ messages[0].content }} [/INST]")
        );

        let from_standalone = resolve_chat_template(
            &cfg,
            Some(&tok_cfg),
            Some("[INST] gguf [/INST]"),
            Some("<|im_start|>user\n{{ messages[0].content }}<|im_end|>"),
        );
        assert_eq!(from_standalone.family, ChatTemplateFamily::ChatMl);
        assert_eq!(
            from_standalone.jinja_source.as_deref(),
            Some("<|im_start|>user\n{{ messages[0].content }}<|im_end|>")
        );

        let from_gguf = resolve_chat_template(
            &cfg,
            None,
            Some("<start_of_turn>user\n{{ messages[0].content }}<end_of_turn>"),
            None,
        );
        assert_eq!(from_gguf.family, ChatTemplateFamily::Gemma);
        assert_eq!(from_gguf.bos_token, "");
        assert_eq!(from_gguf.eos_token, "");
    }

    #[test]
    fn jinja_renders_qwen3_chatml_thinking_and_tools() {
        let tmpl_src = r#"{%- if tools -%}
{{- '<|im_start|>system\n' }}
{%- if messages[0].role == 'system' %}{{ messages[0].content }}{% endif -%}
{{- '\n<tools>' }}
{%- for tool in tools %}
{{- '\n' }}{{ tool|tojson }}
{%- endfor %}
{{- '\n</tools><|im_end|>\n' }}
{%- endif -%}
{%- for message in messages -%}
{%- if not (loop.first and tools and message.role == 'system') -%}
{{- '<|im_start|>' + message.role + '\n' + message.content.strip() + '<|im_end|>\n' }}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' }}
{%- if enable_thinking is defined and enable_thinking is false %}
{{- '<think>\n\n</think>\n\n' }}
{%- else %}
{{- '<think>\n' }}
{%- endif -%}
{%- endif -%}"#;

        let resolved = ResolvedChatTemplate {
            family: ChatTemplateFamily::ChatMl,
            jinja_source: Some(tmpl_src.to_string()),
            bos_token: String::new(),
            eos_token: "<|im_end|>".to_string(),
        };
        let msgs = vec![
            msg("system", "Be terse."),
            msg("user", "  Check Paris weather  "),
        ];
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": { "type": "object", "properties": { "city": { "type": "string" } } }
            }
        })];

        let with_think = render_chat_prompt(
            &resolved,
            &msgs,
            &ChatRenderOptions {
                tools: Some(&tools),
                enable_thinking: Some(true),
                reasoning_effort: None,
                add_generation_prompt: true,
            },
        );
        assert!(with_think.contains("<tools>"));
        assert!(with_think.contains("\"get_weather\""));
        assert!(with_think.contains("<|im_start|>user\nCheck Paris weather<|im_end|>"));
        assert!(with_think.ends_with("<|im_start|>assistant\n<think>\n"));

        let default_think = render_chat_prompt(
            &resolved,
            &msgs,
            &ChatRenderOptions {
                tools: None,
                enable_thinking: None,
                reasoning_effort: None,
                add_generation_prompt: true,
            },
        );
        assert!(default_think.ends_with("<|im_start|>assistant\n<think>\n"));

        let no_think = render_chat_prompt(
            &resolved,
            &msgs,
            &ChatRenderOptions {
                tools: None,
                enable_thinking: Some(false),
                reasoning_effort: None,
                add_generation_prompt: true,
            },
        );
        assert!(no_think.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        let no_gen_prompt = render_chat_prompt(
            &resolved,
            &msgs,
            &ChatRenderOptions {
                tools: None,
                enable_thinking: Some(false),
                reasoning_effort: None,
                add_generation_prompt: false,
            },
        );
        assert!(!no_gen_prompt.contains("<|im_start|>assistant"));
    }

    #[test]
    fn jinja_renders_llama3_mistral_and_gemma_templates() {
        let llama3_src = concat!(
            "{{ bos_token }}",
            "{% for message in messages %}",
            "<|start_header_id|>{{ message.role }}<|end_header_id|>\n\n",
            "{{ message.content.strip() }}<|eot_id|>",
            "{% endfor %}",
            "{% if add_generation_prompt %}",
            "<|start_header_id|>assistant<|end_header_id|>\n\n",
            "{% endif %}"
        );
        let llama3_tok = json!({
            "bos_token": "<|begin_of_text|>",
            "eos_token": "<|eot_id|>",
            "chat_template": llama3_src,
        })
        .to_string();
        let llama3 = resolve_chat_template(&sample_cfg("llama"), Some(&llama3_tok), None, None);
        let msgs = vec![msg("user", " hi ")];
        let llama3_out = render_chat_prompt(&llama3, &msgs, &ChatRenderOptions::default());
        assert_eq!(
            llama3_out,
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );

        let mistral_src = concat!(
            "{{ bos_token }}",
            "{% for message in messages %}",
            "{% if message.role == 'user' %}",
            "[INST] {{ message.content }} [/INST]",
            "{% elif message.role == 'assistant' %}",
            " {{ message.content }}{{ eos_token }}",
            "{% endif %}",
            "{% endfor %}"
        );
        let mistral = ResolvedChatTemplate {
            family: ChatTemplateFamily::Mistral,
            jinja_source: Some(mistral_src.to_string()),
            bos_token: "<s>".to_string(),
            eos_token: "</s>".to_string(),
        };
        let mistral_msgs = vec![
            msg("user", "1+1?"),
            msg("assistant", "2"),
            msg("user", "2+2?"),
        ];
        assert_eq!(
            render_chat_prompt(&mistral, &mistral_msgs, &ChatRenderOptions::default()),
            "<s>[INST] 1+1? [/INST] 2</s>[INST] 2+2? [/INST]"
        );

        let gemma_src = concat!(
            "{{ bos_token }}",
            "{% for message in messages %}",
            "{% set role = 'model' if message.role == 'assistant' else 'user' %}",
            "<start_of_turn>{{ role }}\n{{ message.content }}<end_of_turn>\n",
            "{% endfor %}",
            "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
        );
        let gemma = ResolvedChatTemplate {
            family: ChatTemplateFamily::Gemma,
            jinja_source: Some(gemma_src.to_string()),
            bos_token: "<bos>".to_string(),
            eos_token: "<eos>".to_string(),
        };
        assert_eq!(
            render_chat_prompt(
                &gemma,
                &[msg("user", "ping"), msg("assistant", "pong"), msg("user", "next")],
                &ChatRenderOptions::default()
            ),
            "<bos><start_of_turn>user\nping<end_of_turn>\n<start_of_turn>model\npong<end_of_turn>\n<start_of_turn>user\nnext<end_of_turn>\n<start_of_turn>model\n"
        );
    }

    #[test]
    fn malformed_or_raising_jinja_falls_back_to_format_chat_prompt() {
        let msgs = vec![msg("user", "Hello")];
        let broken_syntax = ResolvedChatTemplate {
            family: ChatTemplateFamily::ChatMl,
            jinja_source: Some("{% for m in messages ".to_string()),
            bos_token: String::new(),
            eos_token: String::new(),
        };
        let expected = format_chat_prompt(ChatTemplateFamily::ChatMl, &msgs, None);
        assert_eq!(
            render_chat_prompt(&broken_syntax, &msgs, &ChatRenderOptions::default()),
            expected
        );

        let raises = ResolvedChatTemplate {
            family: ChatTemplateFamily::Llama3,
            jinja_source: Some("{{ raise_exception('unsupported role') }}".to_string()),
            bos_token: String::new(),
            eos_token: String::new(),
        };
        assert_eq!(
            render_chat_prompt(&raises, &msgs, &ChatRenderOptions::default()),
            format_chat_prompt(ChatTemplateFamily::Llama3, &msgs, None)
        );
    }

    #[test]
    fn jinja_strips_hf_generation_tags_and_renders_qwen4_multiturn_tools() {
        let qwen4_like = r#"{{- '<|im_start|>system\nReasoning effort is set to ' + (reasoning_effort | default('high')) + '.' -}}
{%- if tools -%}
{{- '\n<tools>\n' -}}
{%- for tool in tools -%}
{{- tool | tojson + '\n' -}}
{%- endfor -%}
{{- '</tools>' -}}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- for message in messages -%}
{%- set role = 'system' if message.get('role') == 'developer' else message.get('role') -%}
{%- if role == 'assistant' -%}
{{- '<|im_start|>assistant\n<think>' -}}
{%- generation -%}
{{- (message.get('reasoning_content') or '') + '</think>' + message.get('content', '') -}}
{%- for tc in message.get('tool_calls') or [] -%}
{{- '<tool_call>\n<function=' + tc.function.name + '>\n' -}}
{%- for k, v in tc.function.arguments | items -%}
{{- '<parameter=' + k + '>\n' + (v if v is string else v | tojson) + '\n</parameter>\n' -}}
{%- endfor -%}
{{- '</function>\n</tool_call>' -}}
{%- endfor -%}
{{- '<|im_end|>' -}}
{%- endgeneration -%}
{{- '\n' -}}
{%- elif role == 'tool' -%}
{{- '<|im_start|>tool\n[' + (message.get('tool_call_id') or '') + '] ' + message.get('content', '') + '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + role + '\n' + message.get('content', '') + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n<think>' -}}
{%- endif -%}"#;

        let resolved = ResolvedChatTemplate {
            family: ChatTemplateFamily::ChatMl,
            jinja_source: Some(qwen4_like.to_string()),
            bos_token: String::new(),
            eos_token: "<|im_end|>".to_string(),
        };

        let anth_tools = vec![json!({
            "name": "read_file",
            "description": "Read a file",
            "input_schema": {
                "type": "object",
                "properties": { "path": { "type": "string" }, "limit": { "type": "integer" } },
                "required": ["path"]
            }
        })];
        let normalized_tools = normalize_tools_for_template(&anth_tools);
        assert_eq!(normalized_tools[0]["type"], "function");
        assert_eq!(normalized_tools[0]["function"]["name"], "read_file");
        assert!(normalized_tools[0]["function"]["parameters"].is_object());
        assert!(normalized_tools[0]["function"].get("input_schema").is_none());

        let msgs = vec![
            ChatMessage::text("developer", "Follow workspace rules."),
            ChatMessage::text("user", "Inspect Cargo.toml"),
            ChatMessage {
                role: "assistant".to_string(),
                content: String::new(),
                reasoning_content: Some("Need to read Cargo.toml first.".to_string()),
                tool_calls: vec![ChatToolCall {
                    id: Some("call_0".to_string()),
                    name: "read_file".to_string(),
                    arguments: Value::String(r#"{"path":"Cargo.toml","limit":20}"#.to_string()),
                }],
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "tool".to_string(),
                content: "[workspace]\nmembers = []".to_string(),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("call_0".to_string()),
                name: Some("read_file".to_string()),
            },
        ];

        let rendered = render_chat_prompt(
            &resolved,
            &msgs,
            &ChatRenderOptions {
                tools: Some(&normalized_tools),
                enable_thinking: Some(true),
                reasoning_effort: Some("low"),
                add_generation_prompt: true,
            },
        );
        assert!(rendered.contains("Reasoning effort is set to low."));
        assert!(rendered.contains("<tools>"));
        assert!(rendered.contains("\"parameters\""));
        assert!(rendered.contains("<|im_start|>system\nFollow workspace rules.<|im_end|>"));
        assert!(rendered.contains("<think>Need to read Cargo.toml first.</think>"));
        assert!(rendered.contains("<function=read_file>\n"));
        assert!(rendered.contains("<parameter=path>\nCargo.toml\n</parameter>"));
        assert!(rendered.contains("<parameter=limit>\n20\n</parameter>"));
        assert!(rendered.contains("<|im_start|>tool\n[call_0] [workspace]\nmembers = []<|im_end|>"));
        assert!(rendered.ends_with("<|im_start|>assistant\n<think>"));
    }

    #[test]
    fn normalize_tools_sorts_keys_deterministically_and_handles_custom_tools() {
        let mut p1 = serde_json::Map::new();
        p1.insert("z_flag".to_string(), json!({ "type": "boolean" }));
        p1.insert("a_path".to_string(), json!({ "type": "string" }));
        let mut s1 = serde_json::Map::new();
        s1.insert("properties".to_string(), Value::Object(p1));
        s1.insert("type".to_string(), json!("object"));

        let mut p2 = serde_json::Map::new();
        p2.insert("a_path".to_string(), json!({ "type": "string" }));
        p2.insert("z_flag".to_string(), json!({ "type": "boolean" }));
        let mut s2 = serde_json::Map::new();
        s2.insert("type".to_string(), json!("object"));
        s2.insert("properties".to_string(), Value::Object(p2));

        let t1 = normalize_tools_for_template(&[json!({
            "type": "function",
            "function": { "name": "edit", "parameters": Value::Object(s1) }
        })]);
        let t2 = normalize_tools_for_template(&[json!({
            "type": "function",
            "function": { "name": "edit", "parameters": Value::Object(s2) }
        })]);
        assert_eq!(
            serde_json::to_string(&t1).unwrap(),
            serde_json::to_string(&t2).unwrap()
        );

        let custom = normalize_tools_for_template(&[json!({
            "type": "custom",
            "name": "apply_patch",
            "description": "Applies a patch"
        })]);
        assert_eq!(custom[0]["type"], "function");
        assert_eq!(custom[0]["function"]["name"], "apply_patch");
        assert!(custom[0]["function"]["parameters"].is_object());
    }

    #[test]
    fn mid_turn_system_and_developer_messages_fold_into_user_context_for_strict_jinja() {
        let strict_src = concat!(
            "{%- for message in messages -%}",
            "{%- if message.role in ['system', 'developer'] and not loop.first -%}",
            "{{ raise_exception('System message must be at the beginning') }}",
            "{%- endif -%}",
            "{%- if message.role == 'developer' -%}",
            "{{ raise_exception('Developer role unsupported') }}",
            "{%- endif -%}",
            "<|{{ message.role }}|>{{ message.content }}<|end|>",
            "{%- endfor -%}"
        );
        let tmpl = ResolvedChatTemplate {
            family: ChatTemplateFamily::Generic,
            jinja_source: Some(strict_src.to_string()),
            bos_token: String::new(),
            eos_token: String::new(),
        };
        let msgs = vec![
            ChatMessage::text("system", "Lead rule."),
            ChatMessage::text("user", "Hello"),
            ChatMessage::text("assistant", "Hi"),
            ChatMessage::text("developer", "Updated workspace rule."),
            ChatMessage::text("user", "Continue"),
        ];
        let rendered = render_chat_prompt(&tmpl, &msgs, &ChatRenderOptions::default());
        assert!(rendered.starts_with("<|system|>Lead rule.<|end|>"));
        assert!(rendered.contains("[System context]\nUpdated workspace rule.\n[/System context]\n\nContinue"));
        assert!(!rendered.contains("<|developer|>"));
    }

    #[test]
    fn frontier_models_template_detection_stop_tokens_and_zero_double_bos() {
        use danlu_quant::Tokenizer;

        // 1. RadixArk/Qwen4-35B-A3B-NVFP4 & unsloth/Qwen4-35B-A3B-GGUF
        let qwen4_cfg = sample_cfg("qwen4_moe");
        let qwen4_nvfp4_tc = json!({ "chat_template": "", "eos_token": "<|im_end|>" }).to_string();
        let qwen4_tmpl = resolve_chat_template(&qwen4_cfg, Some(&qwen4_nvfp4_tc), None, None);
        assert_eq!(qwen4_tmpl.family, ChatTemplateFamily::ChatMl);
        let qwen4_rendered = prepare_run_prompt(&qwen4_tmpl, "Write a script", false, None);
        assert_eq!(
            qwen4_rendered,
            "<|im_start|>user\nWrite a script<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            prepare_run_prompt(&qwen4_tmpl, "Write a script", true, None),
            "Write a script"
        );
        assert_eq!(
            stop_strings(qwen4_tmpl.family),
            &["<|im_end|>", "<|endoftext|>"]
        );

        let qwen4_exp_cfg = sample_cfg("qwen4exp");
        assert_eq!(
            detect_template_family(&qwen4_exp_cfg, None),
            ChatTemplateFamily::ChatMl
        );

        // 2. turboderp/Qwen3.8-27B-exl3 (qwen3_5 ChatML with thinking toggle)
        let qwen38_jinja = concat!(
            "{%- for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{%- endfor %}",
            "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}",
            "{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}",
            "{%- else %}{{- '<think>\n' }}{%- endif %}{%- endif %}"
        );
        let qwen38_tmpl =
            resolve_chat_template(&sample_cfg("qwen3_5"), None, None, Some(qwen38_jinja));
        assert_eq!(qwen38_tmpl.family, ChatTemplateFamily::ChatMl);
        assert!(
            prepare_run_prompt(&qwen38_tmpl, "hi", false, Some(256))
                .ends_with("<|im_start|>assistant\n<think>\n")
        );
        assert!(
            prepare_run_prompt(&qwen38_tmpl, "hi", false, Some(0))
                .ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        );

        // 3. unsloth/gemma-4-26B-A4B-it-GGUF (<|turn>, <turn|>, <|channel>thought, bos_id without double BOS)
        let gemma4_jinja = concat!(
            "{{- bos_token -}}",
            "{%- if tools %}{%- for k, v in tools[0].function.parameters | dictsort %}{{ k }}{%- endfor %}{%- endif -%}",
            "{%- for m in messages -%}{{- '<|turn>' + m.role + '\n' + m.content + '<turn|>\n' -}}{%- endfor -%}",
            "{%- if add_generation_prompt -%}{{- '<|turn>model\n' -}}",
            "{%- if not enable_thinking -%}{{- '<|channel>thought\n<channel|>' -}}{%- endif -%}{%- endif -%}"
        );
        let gemma4_hf_tc = json!({ "bos_token": "<bos>", "eos_token": "<turn|>" }).to_string();
        let gemma4_tmpl = resolve_chat_template(
            &sample_cfg("gemma4"),
            Some(&gemma4_hf_tc),
            Some(gemma4_jinja),
            None,
        );
        assert_eq!(gemma4_tmpl.family, ChatTemplateFamily::Gemma);
        assert_eq!(
            stop_strings(gemma4_tmpl.family),
            &["<end_of_turn>", "<turn|>"]
        );
        let gemma4_think = prepare_run_prompt(&gemma4_tmpl, "hi", false, Some(128));
        assert!(gemma4_think.starts_with("<bos><|turn>user\nhi<turn|>\n"));
        assert!(gemma4_think.ends_with("<|turn>model\n"));
        let gemma4_nothink = prepare_run_prompt(&gemma4_tmpl, "hi", false, Some(0));
        assert!(gemma4_nothink.ends_with("<|turn>model\n<|channel>thought\n<channel|>"));

        let gemma4_tok_json = json!({
            "version": "1.0",
            "model": {
                "type": "BPE",
                "vocab": { "<unk>": 0, "<bos>": 2, "h": 3, "i": 4, "<|turn>": 5, "<turn|>": 6, "user": 7, "\n": 8, "model": 9 },
                "merges": []
            },
            "added_tokens": [
                { "id": 2, "content": "<bos>", "special": true },
                { "id": 5, "content": "<|turn>", "special": true },
                { "id": 6, "content": "<turn|>", "special": true }
            ]
        })
        .to_string();
        let gemma4_tok = Tokenizer::from_hf_json(&gemma4_tok_json).unwrap();
        let gemma4_ids = encode_prompt_without_double_bos(&gemma4_tok, &gemma4_think);
        assert_eq!(gemma4_ids[0], 2);
        assert_ne!(gemma4_ids.get(1).copied(), Some(2));
        // GGUF template with empty bos_token string prepends exactly one BOS id.
        let gemma4_gguf_tmpl =
            resolve_chat_template(&sample_cfg("gemma4"), None, Some(gemma4_jinja), None);
        let gemma4_gguf_prompt = prepare_run_prompt(&gemma4_gguf_tmpl, "hi", false, Some(128));
        let gemma4_gguf_ids = encode_prompt_without_double_bos(&gemma4_tok, &gemma4_gguf_prompt);
        assert_eq!(gemma4_gguf_ids[0], 2);
        assert_ne!(gemma4_gguf_ids.get(1).copied(), Some(2));

        // 4. unsloth/GLM-4.7-Flash-GGUF ([gMASK]<sop><|user|>...<|assistant|>, deepseek_v2 arch)
        let glm_jinja = concat!(
            "[gMASK]<sop>{%- if tools -%}{% for t in tools %}{{ t | tojson(ensure_ascii=False) }}{% endfor %}{%- endif -%}",
            "{%- for m in messages -%}",
            "{%- if m.role == 'user' -%}<|user|>{{ m.content }}{%- endif -%}",
            "{%- endfor -%}",
            "{%- if add_generation_prompt -%}<|assistant|>{{- '</think>' if (enable_thinking is defined and not enable_thinking) else '<think>' -}}{%- endif -%}"
        );
        let glm_tmpl =
            resolve_chat_template(&sample_cfg("deepseek_v2"), None, Some(glm_jinja), None);
        assert_eq!(glm_tmpl.family, ChatTemplateFamily::Glm);
        assert_eq!(
            stop_strings(glm_tmpl.family),
            &["<|user|>", "<|endoftext|>", "<|observation|>"]
        );
        let glm_rendered = prepare_run_prompt(&glm_tmpl, "hi", false, None);
        assert_eq!(glm_rendered, "[gMASK]<sop><|user|>hi<|assistant|><think>");
        let glm_nothink = prepare_run_prompt(&glm_tmpl, "hi", false, Some(0));
        assert_eq!(glm_nothink, "[gMASK]<sop><|user|>hi<|assistant|></think>");
        let glm_with_tools = render_chat_prompt(
            &glm_tmpl,
            &[ChatMessage::text("user", "hi")],
            &ChatRenderOptions {
                tools: Some(&[json!({"name": "ping"})]),
                ..ChatRenderOptions::default()
            },
        );
        assert!(glm_with_tools.contains("\"name\":\"ping\""));

        let glm_gguf_path = std::env::temp_dir().join(format!(
            "danlu_glm_ct_tok_{}.gguf",
            std::process::id()
        ));
        let glm_vocab = [
            "<|endoftext|>",
            "[gMASK]",
            "<sop>",
            "<|user|>",
            "<|assistant|>",
            "<think>",
            "h",
            "i",
        ];
        // token_type: 3=CONTROL (hidden on decode), 4=USER_DEFINED (visible on decode), 1=NORMAL
        let glm_token_types = vec![3u32, 3, 3, 3, 3, 4, 1, 1];
        danlu_quant::checkpoint::write_gguf_file_with_arrays(
            &glm_gguf_path,
            &[
                (
                    "general.architecture",
                    danlu_ir::model::GgufMetaValue::String("llama".into()),
                ),
                (
                    "tokenizer.ggml.bos_token_id",
                    danlu_ir::model::GgufMetaValue::U32(1),
                ),
                (
                    "tokenizer.ggml.eos_token_id",
                    danlu_ir::model::GgufMetaValue::U32(0),
                ),
                (
                    "tokenizer.ggml.token_type",
                    danlu_ir::model::GgufMetaValue::U32Array(glm_token_types),
                ),
            ],
            &[("tokenizer.ggml.tokens", &glm_vocab)],
            &[(
                "dummy",
                danlu_quant::GgmlType::F32,
                &[4],
                &[0u8; 16],
            )],
        )
        .unwrap();
        let glm_ar = danlu_quant::checkpoint::GgufArchive::open(&glm_gguf_path).unwrap();
        let glm_tok = Tokenizer::from_gguf(&glm_ar).unwrap();
        let _ = std::fs::remove_file(&glm_gguf_path); // ignore: cleanup temp GGUF tokenizer file.
        let glm_ids = encode_prompt_without_double_bos(&glm_tok, &glm_rendered);
        assert_eq!(glm_ids, vec![1, 2, 3, 6, 7, 4, 5]);
        assert_eq!(glm_tok.decode(&glm_ids), "hi<think>");

        // Gemma-4 GGUF token_type check: <|turn> & <turn|> are control(3), <|channel> & <channel|> are user_defined(4).
        let gemma4_gguf_path = std::env::temp_dir().join(format!(
            "danlu_gemma4_ct_tok_{}.gguf",
            std::process::id()
        ));
        let gemma4_vocab = [
            "<eos>",
            "<bos>",
            "<|turn>",
            "<turn|>",
            "<|channel>",
            "<channel|>",
            "\n",
            "h",
            "i",
        ];
        let gemma4_token_types = vec![3u32, 3, 3, 3, 4, 4, 1, 1, 1];
        danlu_quant::checkpoint::write_gguf_file_with_arrays(
            &gemma4_gguf_path,
            &[
                (
                    "general.architecture",
                    danlu_ir::model::GgufMetaValue::String("gemma4".into()),
                ),
                (
                    "tokenizer.ggml.bos_token_id",
                    danlu_ir::model::GgufMetaValue::U32(1),
                ),
                (
                    "tokenizer.ggml.eos_token_id",
                    danlu_ir::model::GgufMetaValue::U32(3),
                ),
                (
                    "tokenizer.ggml.token_type",
                    danlu_ir::model::GgufMetaValue::U32Array(gemma4_token_types),
                ),
            ],
            &[("tokenizer.ggml.tokens", &gemma4_vocab)],
            &[(
                "dummy",
                danlu_quant::GgmlType::F32,
                &[4],
                &[0u8; 16],
            )],
        )
        .unwrap();
        let gemma4_ar = danlu_quant::checkpoint::GgufArchive::open(&gemma4_gguf_path).unwrap();
        let gemma4_gguf_tok = Tokenizer::from_gguf(&gemma4_ar).unwrap();
        let _ = std::fs::remove_file(&gemma4_gguf_path); // ignore: cleanup temp GGUF tokenizer file.
        let gemma4_ids = encode_prompt_without_double_bos(
            &gemma4_gguf_tok,
            "<bos><|turn>h\nhi<turn|>\n<|turn>i\n<|channel>hi\n<channel|>",
        );
        assert_eq!(gemma4_ids, vec![1, 2, 7, 6, 7, 8, 3, 6, 2, 8, 6, 4, 7, 8, 6, 5]);
        assert_eq!(gemma4_gguf_tok.decode(&[4, 7, 8, 5]), "<|channel>hi<channel|>");
        assert_eq!(gemma4_gguf_tok.decode(&[1, 2, 7, 6, 7, 8, 3]), "h\nhi");
    }

    #[test]
    fn deepseek_and_kimi_templates_stop_strings_and_zero_double_bos() {
        for arch in ["deepseek2", "deepseek_v3", "deepseek_v32", "deepseek_v4"] {
            assert_eq!(
                detect_template_family(&sample_cfg(arch), None),
                ChatTemplateFamily::DeepSeek
            );
        }
        for arch in ["kimi_k2", "kimi_k25", "moonshot"] {
            assert_eq!(
                detect_template_family(&sample_cfg(arch), None),
                ChatTemplateFamily::Kimi
            );
        }

        let ds_tmpl = resolve_chat_template(&sample_cfg("deepseek_v4"), None, None, None);
        assert_eq!(ds_tmpl.family, ChatTemplateFamily::DeepSeek);
        assert_eq!(stop_strings(ds_tmpl.family), &["<｜end▁of▁sentence｜>"]);
        let ds_prompt = prepare_run_prompt(&ds_tmpl, "hi", false, None);
        assert_eq!(ds_prompt, "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜>");

        let ds_gguf_path = std::env::temp_dir().join(format!(
            "danlu_deepseek_ct_tok_{}.gguf",
            std::process::id()
        ));
        let ds_vocab = [
            "<｜end▁of▁sentence｜>",
            "<｜begin▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "h",
            "i",
        ];
        danlu_quant::checkpoint::write_gguf_file_with_arrays(
            &ds_gguf_path,
            &[
                (
                    "general.architecture",
                    danlu_ir::model::GgufMetaValue::String("deepseek2".into()),
                ),
                (
                    "tokenizer.ggml.bos_token_id",
                    danlu_ir::model::GgufMetaValue::U32(1),
                ),
                (
                    "tokenizer.ggml.eos_token_id",
                    danlu_ir::model::GgufMetaValue::U32(0),
                ),
            ],
            &[("tokenizer.ggml.tokens", &ds_vocab)],
            &[(
                "dummy",
                danlu_quant::GgmlType::F32,
                &[4],
                &[0u8; 16],
            )],
        )
        .unwrap();
        let ds_ar = danlu_quant::checkpoint::GgufArchive::open(&ds_gguf_path).unwrap();
        let ds_tok = danlu_quant::Tokenizer::from_gguf(&ds_ar).unwrap();
        let _ = std::fs::remove_file(&ds_gguf_path); // ignore: cleanup temp GGUF tokenizer file.
        let ds_ids = encode_prompt_without_double_bos(&ds_tok, &ds_prompt);
        assert_eq!(ds_ids, vec![1, 2, 4, 5, 3]);

        let kimi_jinja = "<|im_user|>user<|im_middle|>hi<|im_end|>";
        let kimi_tmpl = resolve_chat_template(&sample_cfg("kimi_k25"), None, Some(kimi_jinja), None);
        assert_eq!(kimi_tmpl.family, ChatTemplateFamily::Kimi);
        assert_eq!(stop_strings(kimi_tmpl.family), &["<|im_end|>", "[EOT]"]);
        let kimi_formatted = format_chat_prompt(
            ChatTemplateFamily::Kimi,
            &[msg("system", "Brief."), msg("user", "hi")],
            None,
        );
        assert_eq!(
            kimi_formatted,
            "<|im_system|>system<|im_middle|>Brief.<|im_end|><|im_user|>user<|im_middle|>hi<|im_end|><|im_assistant|>assistant<|im_middle|>"
        );

        let kimi_gguf_path = std::env::temp_dir().join(format!(
            "danlu_kimi_ct_tok_{}.gguf",
            std::process::id()
        ));
        let kimi_vocab = [
            "<|im_end|>",
            "<|im_system|>",
            "<|im_user|>",
            "<|im_assistant|>",
            "<|im_middle|>",
            "system",
            "user",
            "assistant",
            "Brief.",
            "h",
            "i",
        ];
        danlu_quant::checkpoint::write_gguf_file_with_arrays(
            &kimi_gguf_path,
            &[
                (
                    "general.architecture",
                    danlu_ir::model::GgufMetaValue::String("kimi_k2".into()),
                ),
                (
                    "tokenizer.ggml.bos_token_id",
                    danlu_ir::model::GgufMetaValue::U32(1),
                ),
                (
                    "tokenizer.ggml.eos_token_id",
                    danlu_ir::model::GgufMetaValue::U32(0),
                ),
                (
                    "tokenizer.ggml.add_bos_token",
                    danlu_ir::model::GgufMetaValue::Bool(false),
                ),
            ],
            &[("tokenizer.ggml.tokens", &kimi_vocab)],
            &[(
                "dummy",
                danlu_quant::GgmlType::F32,
                &[4],
                &[0u8; 16],
            )],
        )
        .unwrap();
        let kimi_ar = danlu_quant::checkpoint::GgufArchive::open(&kimi_gguf_path).unwrap();
        let kimi_tok = danlu_quant::Tokenizer::from_gguf(&kimi_ar).unwrap();
        let _ = std::fs::remove_file(&kimi_gguf_path); // ignore: cleanup temp GGUF tokenizer file.
        let kimi_ids = encode_prompt_without_double_bos(&kimi_tok, "<|im_user|>user<|im_middle|>hi<|im_end|><|im_assistant|>assistant<|im_middle|>");
        assert_eq!(kimi_ids[0], 2);
        assert!(kimi_ids.contains(&4));
    }
}

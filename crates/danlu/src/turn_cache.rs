use crate::chat_template::{
    ChatMessage, ChatRenderOptions, ChatToolCall, ResolvedChatTemplate, render_chat_prompt,
};
use crate::tool_stream::ParsedToolCall;
use danlu_quant::Tokenizer;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, VecDeque};
use std::hash::{Hash, Hasher};

const DEFAULT_TURN_CACHE_CAP: usize = 256;
const SPLICE_SENTINEL: &str = "__DANLU_TURN_SPLICE_SENTINEL__";

#[derive(Clone, Debug)]
struct TurnRecord {
    model_id: String,
    prompt_hash: u64,
    prompt_tokens: Vec<u32>,
    generated_tokens: Vec<u32>,
    visible_norm: String,
    tool_sig: String,
}

pub struct TurnTokenCache {
    cap: usize,
    records: VecDeque<TurnRecord>,
}

impl Default for TurnTokenCache {
    fn default() -> Self {
        Self::new(DEFAULT_TURN_CACHE_CAP)
    }
}

fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    tokens.len().hash(&mut hasher);
    tokens.hash(&mut hasher);
    hasher.finish()
}

fn canonicalize_value(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let sorted: BTreeMap<&str, Value> = map
                .iter()
                .map(|(k, v)| (k.as_str(), canonicalize_value(v)))
                .collect();
            let mut out = Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k.to_string(), v);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_value).collect()),
        other => other.clone(),
    }
}

pub fn normalize_visible_text(raw: &str) -> String {
    let mut s = raw.replace("\r\n", "\n");
    while let Some(start) = s.find("<think>") {
        let after = &s[start + "<think>".len()..];
        let Some(rel_end) = after.find("</think>") else {
            break;
        };
        let end = start + "<think>".len() + rel_end + "</think>".len();
        s.replace_range(start..end, "");
    }
    s.trim().to_string()
}

fn signature_from_chat_calls(calls: &[ChatToolCall]) -> String {
    if calls.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    for call in calls {
        out.push_str(call.name.trim());
        out.push(':');
        out.push_str(&canonicalize_value(&call.arguments).to_string());
        out.push(';');
    }
    out
}

fn signature_from_parsed_calls(calls: &[ParsedToolCall]) -> String {
    if calls.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    for call in calls {
        out.push_str(call.name.trim());
        out.push(':');
        let args_val = serde_json::from_str::<Value>(&call.arguments)
            .unwrap_or_else(|_| Value::String(call.arguments.clone()));
        out.push_str(&canonicalize_value(&args_val).to_string());
        out.push(';');
    }
    out
}

impl TurnTokenCache {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            records: VecDeque::with_capacity(cap.min(256)),
        }
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn record(
        &mut self,
        model_id: &str,
        prompt_tokens: Vec<u32>,
        generated_tokens: Vec<u32>,
        visible_text: &str,
        tool_calls: &[ParsedToolCall],
    ) {
        if prompt_tokens.is_empty() || generated_tokens.is_empty() {
            return;
        }
        let visible_norm = normalize_visible_text(visible_text);
        let tool_sig = signature_from_parsed_calls(tool_calls);
        let prompt_hash = hash_tokens(&prompt_tokens);

        // Deduplicate exact repeat turns while keeping newest turn order at the back.
        self.records.retain(|rec| {
            !(rec.model_id == model_id
                && rec.prompt_hash == prompt_hash
                && rec.prompt_tokens == prompt_tokens
                && rec.visible_norm == visible_norm
                && rec.tool_sig == tool_sig)
        });
        while self.records.len() >= self.cap {
            self.records.pop_front();
        }
        self.records.push_back(TurnRecord {
            model_id: model_id.to_string(),
            prompt_hash,
            prompt_tokens,
            generated_tokens,
            visible_norm,
            tool_sig,
        });
    }

    fn find_match(
        &self,
        model_id: &str,
        prefix_tokens: &[u32],
        visible_norm: &str,
        tool_sig: &str,
    ) -> Option<&TurnRecord> {
        let prefix_hash = hash_tokens(prefix_tokens);
        self.records.iter().rev().find(|rec| {
            rec.model_id == model_id
                && rec.prompt_hash == prefix_hash
                && rec.visible_norm == visible_norm
                && rec.tool_sig == tool_sig
                && rec.prompt_tokens == prefix_tokens
        })
    }

    /// Resolves prompt token IDs for `messages`, splicing exact previously generated
    /// assistant tokens (including `<think>` and BPE boundaries) wherever an assistant turn
    /// matches a recorded generation. Returns `(tokens, hit_any_turn)`.
    pub fn resolve_prompt_tokens(
        &self,
        model_id: &str,
        messages: &[ChatMessage],
        template: &ResolvedChatTemplate,
        opts: &ChatRenderOptions<'_>,
        tokenizer: &Tokenizer,
    ) -> (Vec<u32>, bool) {
        let render_full = || -> Vec<u32> {
            let prompt_str = render_chat_prompt(template, messages, opts);
            tokenizer.encode(&prompt_str, true)
        };
        if self.records.is_empty() || messages.is_empty() {
            return (render_full(), false);
        }

        let asst_indices: Vec<usize> = messages
            .iter()
            .enumerate()
            .filter_map(|(i, m)| m.role.eq_ignore_ascii_case("assistant").then_some(i))
            .collect();
        if asst_indices.is_empty() {
            return (render_full(), false);
        }

        let mut cur_prefix: Option<Vec<u32>> = None;
        let mut matched_any = false;

        for (pos_in_list, &ai) in asst_indices.iter().enumerate() {
            let prefix_tokens = match cur_prefix.take() {
                Some(toks) => toks,
                None => {
                    let sub_opts = ChatRenderOptions {
                        tools: opts.tools,
                        enable_thinking: opts.enable_thinking,
                        reasoning_effort: opts.reasoning_effort,
                        add_generation_prompt: true,
                    };
                    let s = render_chat_prompt(template, &messages[..ai], &sub_opts);
                    tokenizer.encode(&s, true)
                }
            };

            let asst_msg = &messages[ai];
            let visible_norm = normalize_visible_text(&asst_msg.content);
            let tool_sig = signature_from_chat_calls(&asst_msg.tool_calls);

            let Some(rec) = self.find_match(model_id, &prefix_tokens, &visible_norm, &tool_sig)
            else {
                continue;
            };

            let next_end = asst_indices
                .get(pos_in_list + 1)
                .copied()
                .unwrap_or(messages.len());
            let mut sentinel_msgs = Vec::with_capacity(next_end - ai);
            sentinel_msgs.push(ChatMessage::text("assistant", SPLICE_SENTINEL));
            sentinel_msgs.extend_from_slice(&messages[ai + 1..next_end]);

            let seg_opts = ChatRenderOptions {
                tools: opts.tools,
                enable_thinking: opts.enable_thinking,
                reasoning_effort: opts.reasoning_effort,
                add_generation_prompt: if pos_in_list + 1 < asst_indices.len() {
                    true
                } else {
                    opts.add_generation_prompt
                },
            };
            let rendered_seg = render_chat_prompt(template, &sentinel_msgs, &seg_opts);
            let Some(s_pos) = rendered_seg.find(SPLICE_SENTINEL) else {
                continue;
            };
            let after_sentinel = &rendered_seg[s_pos + SPLICE_SENTINEL.len()..];
            let suffix_toks = tokenizer.encode(after_sentinel, false);

            let mut spliced =
                Vec::with_capacity(rec.prompt_tokens.len() + rec.generated_tokens.len() + suffix_toks.len());
            spliced.extend_from_slice(&rec.prompt_tokens);
            spliced.extend_from_slice(&rec.generated_tokens);
            spliced.extend_from_slice(&suffix_toks);

            cur_prefix = Some(spliced);
            matched_any = true;
        }

        match cur_prefix {
            Some(exact) if matched_any => (exact, true),
            _ => (render_full(), false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_template::ChatTemplateFamily;

    fn byte_tokenizer() -> Tokenizer {
        Tokenizer::byte_fallback_default(512)
    }

    fn chatml_template() -> ResolvedChatTemplate {
        ResolvedChatTemplate {
            family: ChatTemplateFamily::ChatMl,
            jinja_source: None,
            bos_token: String::new(),
            eos_token: "<|im_end|>".to_string(),
        }
    }

    #[test]
    fn turn_cache_splices_exact_reasoning_and_tokens_across_multiple_turns() {
        let tok = byte_tokenizer();
        let tmpl = chatml_template();
        let opts = ChatRenderOptions::default();
        let mut cache = TurnTokenCache::new(16);

        // Turn 1: system + user_1
        let m1 = vec![
            ChatMessage::text("system", "You are concise."),
            ChatMessage::text("user", "Hello"),
        ];
        let (p1, hit1) = cache.resolve_prompt_tokens("m1", &m1, &tmpl, &opts, &tok);
        assert!(!hit1);

        // Simulate model generating `<think>\nhidden plan\n</think>\nHi there!` (with extra space/think).
        let g1_str = "<think>\nhidden plan\n</think>\nHi there!  ";
        let g1_toks = tok.encode(g1_str, false);
        cache.record("m1", p1.clone(), g1_toks.clone(), "Hi there!  ", &[]);

        // Turn 2: client stripped `<think>` and trimmed whitespace on assistant reply.
        let m2 = vec![
            ChatMessage::text("system", "You are concise."),
            ChatMessage::text("user", "Hello"),
            ChatMessage::text("assistant", "Hi there!"),
            ChatMessage::text("user", "Second question"),
        ];
        let (p2, hit2) = cache.resolve_prompt_tokens("m1", &m2, &tmpl, &opts, &tok);
        assert!(hit2);
        let mut expected_prefix2 = p1.clone();
        expected_prefix2.extend_from_slice(&g1_toks);
        assert!(
            p2.starts_with(&expected_prefix2),
            "turn 2 must keep exact P1 + G1 tokens including stripped <think>"
        );

        // Record Turn 2 generation and verify Turn 3 preserves both P1+G1 and P2+G2!
        let g2_str = "<think>step 2</think>\nAnswer 2";
        let g2_toks = tok.encode(g2_str, false);
        cache.record("m1", p2.clone(), g2_toks.clone(), "Answer 2", &[]);

        let m3 = vec![
            ChatMessage::text("system", "You are concise."),
            ChatMessage::text("user", "Hello"),
            ChatMessage::text("assistant", "Hi there!"),
            ChatMessage::text("user", "Second question"),
            ChatMessage::text("assistant", "  Answer 2 \n"),
            ChatMessage::text("user", "Third question"),
        ];
        let (p3, hit3) = cache.resolve_prompt_tokens("m1", &m3, &tmpl, &opts, &tok);
        assert!(hit3);
        let mut expected_prefix3 = p2.clone();
        expected_prefix3.extend_from_slice(&g2_toks);
        assert!(p3.starts_with(&expected_prefix3));

        // Edited assistant reply invalidates splice cleanly (hit == false).
        let m2_edited = vec![
            ChatMessage::text("system", "You are concise."),
            ChatMessage::text("user", "Hello"),
            ChatMessage::text("assistant", "Hi edited!"),
            ChatMessage::text("user", "Second question"),
        ];
        let (_, hit_edited) = cache.resolve_prompt_tokens("m1", &m2_edited, &tmpl, &opts, &tok);
        assert!(!hit_edited);
    }

    #[test]
    fn turn_cache_matches_tool_calls_with_reordered_json_keys() {
        let tok = byte_tokenizer();
        let tmpl = chatml_template();
        let opts = ChatRenderOptions::default();
        let mut cache = TurnTokenCache::new(16);

        let m1 = vec![ChatMessage::text("user", "Find weather in NYC")];
        let (p1, _) = cache.resolve_prompt_tokens("m1", &m1, &tmpl, &opts, &tok);
        let g1_toks = tok.encode(
            "<tool_call>\n<function=get_weather>\n<parameter=unit>\ncelsius\n</parameter>\n<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call>",
            false,
        );
        let parsed = vec![ParsedToolCall {
            index: 0,
            id: "call_0".to_string(),
            name: "get_weather".to_string(),
            arguments: r#"{"unit":"celsius","city":"NYC"}"#.to_string(),
        }];
        cache.record("m1", p1.clone(), g1_toks.clone(), "", &parsed);

        let m2 = vec![
            ChatMessage::text("user", "Find weather in NYC"),
            ChatMessage {
                role: "assistant".to_string(),
                content: String::new(),
                reasoning_content: None,
                tool_calls: vec![ChatToolCall {
                    id: Some("call_0".to_string()),
                    name: "get_weather".to_string(),
                    // Different key insertion order than original JSON:
                    arguments: serde_json::json!({"city": "NYC", "unit": "celsius"}),
                }],
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "tool".to_string(),
                content: "{\"temp\":20}".to_string(),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("call_0".to_string()),
                name: Some("get_weather".to_string()),
            },
        ];
        let (p2, hit2) = cache.resolve_prompt_tokens("m1", &m2, &tmpl, &opts, &tok);
        assert!(hit2);
        let mut expected = p1;
        expected.extend_from_slice(&g1_toks);
        assert!(p2.starts_with(&expected));
    }
}

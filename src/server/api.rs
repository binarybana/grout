//! OpenAI chat-completions request handling: parsing, normalization into
//! what the chat template expects, and response chunk builders.

use serde::Deserialize;
use serde_json::{Map, Value as Json, json};

/// A client error, reported as HTTP 400 with an OpenAI-style error body.
#[derive(Debug)]
pub struct BadRequest(pub String);

impl std::fmt::Display for BadRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

fn bad(msg: impl Into<String>) -> BadRequest {
    BadRequest(msg.into())
}

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<Json>,
    #[serde(default)]
    pub tools: Option<Vec<Json>>,
    #[serde(default)]
    pub tool_choice: Option<Json>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i64>,
    /// min-p truncation (vLLM / llama.cpp extension).
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    /// A named level (`none`..`max`) or a number in `[0, 0.99]`.
    #[serde(default)]
    pub reasoning_effort: Option<Json>,
    /// Extra template variables (vLLM / llama.cpp extension).
    #[serde(default)]
    pub chat_template_kwargs: Option<Map<String, Json>>,
    #[serde(default)]
    pub n: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

impl ChatRequest {
    pub fn max_new_tokens(&self) -> Option<usize> {
        self.max_completion_tokens.or(self.max_tokens)
    }

    /// The template context: normalized `messages`, `tools`,
    /// `add_generation_prompt` and template kwargs. `default_effort` applies
    /// when the request sets none. With `image_on`, image content parts are
    /// kept (the template renders one ` content` placeholder per part; the
    /// server expands that into the image's LM tokens).
    pub fn template_context(&self, default_effort: Option<&Json>, image_on: bool) -> Result<Map<String, Json>, BadRequest> {
        if self.n.is_some_and(|n| n != 1) {
            return Err(bad("only n=1 is supported"));
        }
        if self.messages.is_empty() {
            return Err(bad("messages must not be empty"));
        }
        let mut ctx = self.chat_template_kwargs.clone().unwrap_or_default();
        let messages = self.messages.iter().map(|m| normalize_message(m, image_on)).collect::<Result<Vec<_>, _>>()?;
        ctx.insert("messages".into(), Json::Array(messages));
        let tools_off = matches!(&self.tool_choice, Some(Json::String(s)) if s == "none");
        if let Some(tools) = self.tools.as_ref().filter(|t| !t.is_empty() && !tools_off) {
            ctx.insert("tools".into(), Json::Array(tools.clone()));
        }
        ctx.insert("add_generation_prompt".into(), Json::Bool(true));
        if let Some(e) = self.reasoning_effort.as_ref().or(default_effort) {
            ctx.insert("reasoning_effort".into(), e.clone());
        }
        Ok(ctx)
    }
}

/// Maps an OpenAI message onto what the chat template accepts:
/// - `developer` is a system message;
/// - assistant `reasoning` (another server convention) is `reasoning_content`;
/// - tool-call `arguments` arrive as JSON strings; the template needs objects;
/// - image content parts are rejected unless the server runs with `--image`.
fn normalize_message(m: &Json, image_on: bool) -> Result<Json, BadRequest> {
    let Some(obj) = m.as_object() else {
        return Err(bad("each message must be an object"));
    };
    let mut obj = obj.clone();
    let role = obj.get("role").and_then(|r| r.as_str()).ok_or_else(|| bad("message is missing `role`"))?;
    match role {
        "developer" => {
            obj.insert("role".into(), "system".into());
        }
        "system" | "user" | "assistant" | "tool" => {}
        other => return Err(bad(format!("unsupported message role `{other}`"))),
    }
    if let Some(Json::Array(parts)) = obj.get("content") {
        for p in parts {
            let ty = p.get("type").and_then(|t| t.as_str()).unwrap_or("text");
            if matches!(ty, "image" | "input_image" | "image_url") && image_on {
                continue; // The template emits one placeholder per image part.
            }
            if !matches!(ty, "text" | "input_text") {
                let hint = if matches!(ty, "image" | "input_image" | "image_url") {
                    "; start grout-server with --image"
                } else {
                    ""
                };
                return Err(bad(format!(
                    "content part type `{ty}` is not supported (grout's Inkling engine is text-only{hint})"
                )));
            }
        }
    }
    if obj.get("role").and_then(|r| r.as_str()) == Some("assistant") {
        if !obj.contains_key("reasoning_content")
            && let Some(r) = obj.get("reasoning").cloned()
        {
            obj.insert("reasoning_content".into(), r);
        }
        if let Some(Json::Array(calls)) = obj.get_mut("tool_calls") {
            for tc in calls {
                let Some(f) = tc.get_mut("function").and_then(|f| f.as_object_mut()) else {
                    return Err(bad("tool call is missing `function`"));
                };
                if let Some(Json::String(s)) = f.get("arguments") {
                    let parsed: Json = if s.trim().is_empty() {
                        json!({})
                    } else {
                        serde_json::from_str(s)
                            .map_err(|e| bad(format!("tool call arguments are not valid JSON ({e}): {s}")))?
                    };
                    if !parsed.is_object() {
                        return Err(bad(format!("tool call arguments must be a JSON object: {s}")));
                    }
                    f.insert("arguments".into(), parsed);
                }
            }
        }
    }
    Ok(Json::Object(obj))
}

/// OpenAI error body.
pub fn error_body(message: &str, ty: &str, code: Option<&str>) -> Json {
    json!({"error": {"message": message, "type": ty, "param": null, "code": code}})
}

pub fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    /// Prompt tokens reused from the previous request's KV state.
    pub cached_tokens: usize,
}

impl Usage {
    pub fn to_json(&self) -> Json {
        json!({
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": self.cached_tokens},
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::template::ChatTemplate;
    use std::path::Path;

    /// Renders the cases from `scripts/chat_template_reference.py` (made by
    /// transformers' `apply_chat_template`) and compares text and token ids.
    #[test]
    fn inkling_template_matches_transformers() {
        use crate::tok::TokenizerExt;
        let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("../hf_models/inkling_2_mini");
        if !model.join("chat_template.jinja").exists() {
            eprintln!("skipping: {} not found", model.display());
            return;
        }
        let tmpl = ChatTemplate::from_model_dir(&model).unwrap();
        let tok = crate::tok::load(model.join("tokenizer.json")).unwrap();
        let cases: Vec<Json> =
            serde_json::from_str(include_str!("testdata/chat_template_cases.json")).unwrap();
        for case in cases {
            let name = case["name"].as_str().unwrap();
            // Feed the request the way an OpenAI client would: arguments as
            // JSON strings, which normalization parses back.
            let mut messages = case["messages"].clone();
            for m in messages.as_array_mut().unwrap() {
                if let Some(calls) = m.get_mut("tool_calls").and_then(|c| c.as_array_mut()) {
                    for tc in calls {
                        let args = tc["function"]["arguments"].to_string();
                        tc["function"]["arguments"] = Json::String(args);
                    }
                }
            }
            let mut req = json!({"messages": messages});
            if let Some(t) = case.get("tools") {
                req["tools"] = t.clone();
            }
            if let Some(Json::Object(kw)) = case.get("kwargs") {
                req["chat_template_kwargs"] = Json::Object(kw.clone());
            }
            let req: ChatRequest = serde_json::from_value(req).unwrap();
            let text = tmpl.render(&req.template_context(None, false).unwrap()).unwrap();
            assert_eq!(text, case["expected"].as_str().unwrap(), "case {name}");
            let ids = tok.encode_ids(text.as_str(), false).unwrap();
            let want: Vec<u32> = serde_json::from_value(case["expected_ids"].clone()).unwrap();
            assert_eq!(ids, want, "case {name} token ids");
        }
    }

    #[test]
    fn normalization() {
        let req: ChatRequest = serde_json::from_value(json!({
            "messages": [
                {"role": "developer", "content": "sys"},
                {"role": "assistant", "content": null, "reasoning": "r",
                 "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": "{\"b\":1}"}}]},
            ],
            "reasoning_effort": "low",
            "tool_choice": "none",
            "tools": [{"type": "function", "function": {"name": "f"}}],
        }))
        .unwrap();
        let ctx = req.template_context(None, false).unwrap();
        assert_eq!(ctx["messages"][0]["role"], "system");
        assert_eq!(ctx["messages"][1]["reasoning_content"], "r");
        assert_eq!(ctx["messages"][1]["tool_calls"][0]["function"]["arguments"], json!({"b": 1}));
        assert_eq!(ctx["reasoning_effort"], "low");
        assert!(!ctx.contains_key("tools"));

        let img: ChatRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]
        }))
        .unwrap();
        assert!(img.template_context(None, false).is_err());
        let err = img.template_context(None, false).unwrap_err().to_string();
        assert!(err.contains("--image"), "{err}");
        // With --image on, the part is kept.
        let ctx = img.template_context(None, true).unwrap();
        assert_eq!(ctx["messages"][0]["content"][0]["type"], "image_url");
    }
}

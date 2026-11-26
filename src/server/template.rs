//! Renders a checkpoint's `chat_template.jinja` the way transformers'
//! `apply_chat_template` does, on minijinja.
//!
//! transformers renders with a jinja2 environment that differs from stock
//! minijinja in a few ways this module reproduces:
//! - `trim_blocks` and `lstrip_blocks` are on;
//! - `tojson` is `json.dumps(x, ensure_ascii=False, indent=, separators=,
//!   sort_keys=)` (minijinja's own takes only `indent` and HTML-escapes);
//! - `raise_exception(msg)` aborts rendering;
//! - `{% generation %}...{% endgeneration %}` (assistant-mask markers) is a
//!   transformers extension; it renders its body unchanged, so the tags are
//!   stripped before compiling.
//!
//! Python string/dict/list methods (`.strip()`, `.items()`, ...) come from
//! minijinja-contrib's pycompat callback.

use anyhow::{Context, Result, anyhow};
use minijinja::value::{Kwargs, Serde, Value};
use minijinja::{Environment, Error, ErrorKind};
use serde_json::Value as Json;
use std::path::Path;

pub struct ChatTemplate {
    env: Environment<'static>,
}

impl ChatTemplate {
    /// Loads `chat_template.jinja`, or the `chat_template` string in
    /// `tokenizer_config.json`.
    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        let jinja = model_dir.join("chat_template.jinja");
        let source = if jinja.exists() {
            std::fs::read_to_string(&jinja).with_context(|| format!("failed to read {}", jinja.display()))?
        } else {
            let path = model_dir.join("tokenizer_config.json");
            let text = std::fs::read_to_string(&path).with_context(|| format!("failed to read {}", path.display()))?;
            let cfg: Json = serde_json::from_str(&text)?;
            cfg.get("chat_template")
                .and_then(|t| t.as_str())
                .ok_or_else(|| anyhow!("no chat_template.jinja or tokenizer_config.json chat_template in {}", model_dir.display()))?
                .to_string()
        };
        Self::from_source(&source)
    }

    pub fn from_source(source: &str) -> Result<Self> {
        let mut env = Environment::new();
        env.set_syntax(
            minijinja::syntax::SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .expect("default delimiters"),
        );
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", |msg: String| -> Result<Value, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_template_owned("chat", strip_generation_tags(source))
            .map_err(|e| anyhow!("failed to compile chat template: {e:#}"))?;
        Ok(Self { env })
    }

    /// Renders the template. `ctx` holds `messages`, `tools`,
    /// `add_generation_prompt` and any template kwargs.
    pub fn render(&self, ctx: &serde_json::Map<String, Json>) -> Result<String> {
        let tmpl = self.env.get_template("chat").expect("template registered in from_source");
        tmpl.render(Value::from(Serde(ctx))).map_err(|e| {
            // raise_exception messages are the useful part for API clients.
            let detail = e.detail().map(str::to_string).unwrap_or_else(|| e.to_string());
            anyhow!("chat template: {detail}")
        })
    }
}

/// Removes `{% generation %}` / `{% endgeneration %}` tags (any whitespace
/// control), keeping their bodies.
fn strip_generation_tags(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(open) = rest.find("{%") {
        let Some(close) = rest[open..].find("%}") else { break };
        let tag = &rest[open + 2..open + close];
        let name = tag.trim_matches(|c: char| c == '-' || c == '+' || c.is_whitespace());
        out.push_str(&rest[..open]);
        if name != "generation" && name != "endgeneration" {
            out.push_str(&rest[open..open + close + 2]);
        }
        rest = &rest[open + close + 2..];
    }
    out.push_str(rest);
    out
}

/// `tojson` with Python `json.dumps` semantics (`ensure_ascii=False`).
fn tojson(value: Value, indent: Option<Value>, kwargs: Kwargs) -> Result<Value, Error> {
    let indent = match indent {
        Some(v) => Some(v),
        None => kwargs.get::<Option<Value>>("indent")?,
    };
    let indent = match indent {
        Some(v) if v.is_none() || v.is_undefined() => None,
        Some(v) => Some(usize::try_from(v)?),
        None => None,
    };
    let sort_keys = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let separators = kwargs.get::<Option<Vec<String>>>("separators")?;
    // ensure_ascii is accepted for compatibility; output is always UTF-8.
    let _ = kwargs.get::<Option<bool>>("ensure_ascii")?;
    kwargs.assert_all_used()?;
    let (item_sep, key_sep) = match separators {
        Some(s) if s.len() == 2 => (s[0].clone(), s[1].clone()),
        Some(_) => return Err(Error::new(ErrorKind::InvalidOperation, "separators must be a pair")),
        // Python's defaults: ", " without indent, "," with it.
        None if indent.is_some() => (",".into(), ": ".into()),
        None => (", ".into(), ": ".into()),
    };
    let json = serde_json::to_value(&value)
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("cannot serialize to JSON: {e}")))?;
    let mut out = String::new();
    let style = JsonStyle { item_sep: &item_sep, key_sep: &key_sep, indent, sort_keys };
    write_json(&json, &style, 0, &mut out);
    Ok(Value::from_safe_string(out))
}

pub struct JsonStyle<'a> {
    pub item_sep: &'a str,
    pub key_sep: &'a str,
    pub indent: Option<usize>,
    pub sort_keys: bool,
}

/// Serializes like Python's `json.dumps` (non-ASCII kept as is; serde_json
/// escapes strings and formats numbers the same way for JSON-origin data).
pub fn write_json(v: &Json, style: &JsonStyle, depth: usize, out: &mut String) {
    let newline = |out: &mut String, depth: usize| {
        if let Some(n) = style.indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', n * depth));
        }
    };
    match v {
        Json::Array(items) if !items.is_empty() => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(style.item_sep);
                }
                newline(out, depth + 1);
                write_json(item, style, depth + 1, out);
            }
            newline(out, depth);
            out.push(']');
        }
        Json::Object(map) if !map.is_empty() => {
            let mut entries: Vec<(&String, &Json)> = map.iter().collect();
            if style.sort_keys {
                entries.sort_by(|a, b| a.0.cmp(b.0));
            }
            out.push('{');
            for (i, (k, item)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(style.item_sep);
                }
                newline(out, depth + 1);
                out.push_str(&serde_json::to_string(k).unwrap());
                out.push_str(style.key_sep);
                write_json(item, style, depth + 1, out);
            }
            newline(out, depth);
            out.push('}');
        }
        other => out.push_str(&serde_json::to_string(other).unwrap()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn render(src: &str, ctx: Json) -> String {
        ChatTemplate::from_source(src).unwrap().render(ctx.as_object().unwrap()).unwrap()
    }

    #[test]
    fn tojson_matches_python() {
        let ctx = json!({"x": {"b": [1, 2.5, "é\n"], "a": null}});
        assert_eq!(render("{{ x | tojson }}", ctx.clone()), r#"{"b": [1, 2.5, "é\n"], "a": null}"#);
        assert_eq!(
            render(r#"{{ x | tojson(sort_keys=true, separators=(",", ":")) }}"#, ctx.clone()),
            r#"{"a":null,"b":[1,2.5,"é\n"]}"#
        );
        assert_eq!(render("{{ x | tojson(indent=2) }}", json!({"x": {"a": [1]}})), "{\n  \"a\": [\n    1\n  ]\n}");
        assert_eq!(render("{{ x | tojson }}", json!({"x": "<&>"})), r#""<&>""#);
    }

    #[test]
    fn generation_tags_are_stripped() {
        assert_eq!(render("a{%- generation -%}b{%- endgeneration -%}c", json!({})), "abc");
        assert_eq!(strip_generation_tags("{% if x %}{% generation %}y{% endgeneration %}{% endif %}"), "{% if x %}y{% endif %}");
    }

    #[test]
    fn raise_exception_surfaces_message() {
        let t = ChatTemplate::from_source("{{ raise_exception('bad role') }}").unwrap();
        let err = t.render(&serde_json::Map::new()).unwrap_err();
        assert!(format!("{err}").contains("bad role"), "{err}");
    }

    #[test]
    fn python_compat_bits() {
        assert_eq!(render("{{ 0.9 }} {{ 0.0 }} {{ 1 | float }}", json!({})), "0.9 0.0 1.0");
        assert_eq!(render("{{ ([1] + [2]) | length }}", json!({})), "2");
        assert_eq!(render("{{ ' x '.strip() }}", json!({})), "x");
        assert_eq!(
            render("{% for k, v in d | dictsort(case_sensitive=true) %}{{ k }}{% endfor %}", json!({"d": {"b": 1, "B": 2, "a": 3}})),
            "Bab"
        );
    }
}

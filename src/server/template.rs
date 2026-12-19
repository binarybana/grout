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
//!   stripped before compiling;
//! - `strftime_now(format)` is the local time, from an injectable [`Clock`]
//!   (tests freeze it);
//! - floats print as Python's `repr` (`1e-05`, `1e+16`), in `tojson` and in
//!   the `string` filter.
//!
//! `case_sensitive` on `sort` / `unique` and the `sameas` test are stock
//! minijinja.
//!
//! Python string/dict/list methods (`.strip()`, `.items()`, ...) come from
//! minijinja-contrib's pycompat callback.

use crate::server::qwen_chat::py_float;
use anyhow::{Context, Result, anyhow};
use minijinja::value::{Kwargs, Serde, Value};
use minijinja::{Environment, Error, ErrorKind};
use serde_json::Value as Json;
use std::path::Path;
use std::sync::Arc;

/// Broken-down local time for `strftime_now`.
pub type Clock = Arc<dyn Fn() -> libc::tm + Send + Sync>;

/// The system's local time.
pub fn system_clock() -> Clock {
    Arc::new(|| {
        // SAFETY: plain libc calls on owned memory; `tm` is valid all-zero.
        unsafe {
            let now = libc::time(std::ptr::null_mut());
            let mut tm: libc::tm = std::mem::zeroed();
            libc::localtime_r(&now, &mut tm);
            tm
        }
    })
}

/// A clock that always reads `year-month-day hour:min:sec` (tests).
pub fn fixed_clock(year: i32, month: i32, day: i32, hour: i32, min: i32, sec: i32) -> Clock {
    Arc::new(move || {
        // SAFETY: as above; `timegm` fills in the week and year days.
        unsafe {
            let mut tm: libc::tm = std::mem::zeroed();
            (tm.tm_year, tm.tm_mon, tm.tm_mday) = (year - 1900, month - 1, day);
            (tm.tm_hour, tm.tm_min, tm.tm_sec) = (hour, min, sec);
            libc::timegm(&mut tm);
            tm
        }
    })
}

/// C `strftime` (what Python's `datetime.strftime` calls).
fn strftime(format: &str, tm: &libc::tm) -> Result<String, Error> {
    let bad = |m: &str| Error::new(ErrorKind::InvalidOperation, format!("strftime_now: {m}"));
    // The leading character tells an empty result from a too-small buffer.
    let fmt = std::ffi::CString::new(format!(" {format}")).map_err(|_| bad("NUL in format"))?;
    let mut buf = vec![0u8; 256 + 16 * format.len()];
    // SAFETY: the buffer length is passed, `fmt` is NUL-terminated.
    let n = unsafe { libc::strftime(buf.as_mut_ptr().cast(), buf.len(), fmt.as_ptr(), tm) };
    if n == 0 {
        return Err(bad("result too long"));
    }
    String::from_utf8(buf[1..n].to_vec()).map_err(|_| bad("result is not UTF-8"))
}

pub struct ChatTemplate {
    env: Environment<'static>,
}

impl ChatTemplate {
    /// Loads `chat_template.jinja`, or the `chat_template` string in
    /// `tokenizer_config.json`.
    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        Self::from_model_dir_with_clock(model_dir, system_clock())
    }

    pub fn from_model_dir_with_clock(model_dir: &Path, clock: Clock) -> Result<Self> {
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
        Self::from_source_with_clock(&source, clock)
    }

    pub fn from_source(source: &str) -> Result<Self> {
        Self::from_source_with_clock(source, system_clock())
    }

    pub fn from_source_with_clock(source: &str, clock: Clock) -> Result<Self> {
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
        env.add_filter("string", string);
        env.add_function("strftime_now", move |format: String| strftime(&format, &clock()));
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

/// `string`: Python's `str(x)`; differs from minijinja's for floats.
fn string(value: Value) -> Value {
    if value.as_str().is_some() {
        return value;
    }
    if value.is_number() && !value.is_integer()
        && let Ok(x) = f64::try_from(value.clone())
    {
        return Value::from(py_float(x));
    }
    Value::from(value.to_string())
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
/// escapes strings the same way; floats go through [`py_float`]).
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
        Json::Number(n) if n.is_f64() => out.push_str(&py_float(n.as_f64().unwrap())),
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

    #[test]
    fn python_floats_and_clock() {
        let ctx = json!({"x": [1.0, 1e-5, 1e-4, 1e16, 0.1, 3]});
        assert_eq!(render("{{ x | tojson }}", ctx.clone()), "[1.0, 1e-05, 0.0001, 1e+16, 0.1, 3]");
        assert_eq!(render("{% for v in x %}{{ v | string }} {% endfor %}", ctx), "1.0 1e-05 0.0001 1e+16 0.1 3 ");
        let t = ChatTemplate::from_source_with_clock(
            "{{ strftime_now('%Y-%m-%d') }}|{{ strftime_now('%a %H:%M:%S %j') }}|{{ strftime_now('') }}",
            fixed_clock(2026, 3, 9, 14, 5, 6),
        )
        .unwrap();
        assert_eq!(t.render(&serde_json::Map::new()).unwrap(), "2026-03-09|Mon 14:05:06 068|");
        let today = render("{{ strftime_now('%Y-%m-%d') }}", json!({}));
        assert!(today.len() == 10 && today.as_str() >= "2025", "{today}");
    }

    #[test]
    fn jinja_parity_bits() {
        let names = json!({"n": ["b", "B", "a", "b", "A"], "m": {"items": [1], "get": "g"}, "u": {}});
        assert_eq!(
            render("{{ n | unique(case_sensitive=true) | sort(case_sensitive=true) | join(',') }}", names.clone()),
            "A,B,a,b"
        );
        assert_eq!(
            render("{{ u.x is sameas false }} {{ false is sameas false }} {{ 0 is sameas false }}", names.clone()),
            "False True False"
        );
        // Keys named like dict methods do not shadow the methods.
        assert_eq!(render("{% for k, v in m.items() %}{{ k }}{% endfor %} {{ m.get('get') }}", names), "itemsget g");
    }
}

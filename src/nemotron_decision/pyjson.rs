//! Byte-exact Python `json.dumps(value, ensure_ascii=False)` for `serde_json::Value`.
//!
//! The decision prompt is built from `json.dumps` output (`decision_utils.prepare_decisions`), so every byte must
//! match CPython's encoder: separators `", "` / `": "`, insertion-ordered objects (serde_json `preserve_order`),
//! Python `float.__repr__` (shortest round-trip digits, exponent form when the decimal point position is <= -4 or
//! > 16, `1.0` for integral floats, `-0.0`), and `py_encode_basestring` string escaping (only `"`, `\` and
//! U+0000..U+001F are escaped, with `\n \r \t \b \f` short forms and lowercase `\u00XX` otherwise; non-ASCII and
//! U+007F are written raw).
//!
//! Limits, by construction of `serde_json::Value` (see REFERENCE.md "Prompt preparation and answers"):
//! - NaN / Infinity cannot occur (serde_json rejects them; upstream rejects them with `allow_nan=False` too).
//! - Lone surrogates cannot occur in a Rust `String` (serde_json rejects `"\ud800"`); Python would accept them.
//! - Integers outside i64/u64 are parsed by serde_json as f64 and would print as floats, while Python keeps
//!   arbitrary-precision ints, and the integer literal `-0` would become the float `-0.0`. Parse request bodies with
//!   [`parse_python_compatible`], which rejects the former and fixes the latter.
//! - Float literals must be parsed correctly rounded, like Python: grout enables serde_json's `float_roundtrip`
//!   feature (the default parser is off by an ulp on some 17-digit inputs).

use serde_json::Value;
use std::fmt::Write;

/// `json.dumps(value, ensure_ascii=False)`.
pub fn dumps(value: &Value) -> String {
    let mut out = String::new();
    write_value(&mut out, value);
    out
}

/// Appends `json.dumps(value, ensure_ascii=False)` to `out`.
pub fn write_value(out: &mut String, value: &Value) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                write!(out, "{i}").unwrap();
            } else if let Some(u) = n.as_u64() {
                write!(out, "{u}").unwrap();
            } else {
                out.push_str(&float_repr(n.as_f64().expect("serde_json number is i64, u64 or f64")));
            }
        }
        Value::String(s) => write_str(out, s),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_value(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_str(out, k);
                out.push_str(": ");
                write_value(out, v);
            }
            out.push('}');
        }
    }
}

/// Python's `py_encode_basestring` (the `ensure_ascii=False` string encoder), quotes included.
pub fn write_str(out: &mut String, s: &str) {
    out.reserve(s.len() + 2);
    out.push('"');
    // Every escaped character is ASCII (`"`, `\`, U+0000..U+001F), so scan bytes and copy the runs between them;
    // UTF-8 continuation and lead bytes are >= 0x80 and never split.
    let b = s.as_bytes();
    let mut run = 0;
    for (i, &c) in b.iter().enumerate() {
        let esc = match c {
            b'"' => "\\\"",
            b'\\' => "\\\\",
            b'\n' => "\\n",
            b'\r' => "\\r",
            b'\t' => "\\t",
            0x08 => "\\b",
            0x0c => "\\f",
            c if c < 0x20 => "",
            _ => continue,
        };
        out.push_str(&s[run..i]);
        if esc.is_empty() {
            write!(out, "\\u{:04x}", c).unwrap();
        } else {
            out.push_str(esc);
        }
        run = i + 1;
    }
    out.push_str(&s[run..]);
    out.push('"');
}

/// Python `repr(float)` / `json.dumps(float)` for a finite f64 (`NaN`, `Infinity`, `-Infinity` otherwise, as
/// Python's `allow_nan=True` would print; the decision path never reaches them).
pub fn float_repr(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    // Rust's `{:e}` prints the shortest round-trip digits, like Python's repr (David Gay / mode 0).
    let e = format!("{f:e}");
    let (neg, e) = match e.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, e.as_str()),
    };
    let (mant, exp) = e.split_once('e').expect("{:e} has an exponent");
    let exp: i32 = exp.parse().expect("exponent");
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let digits = digits.trim_end_matches('0');
    let digits = if digits.is_empty() { "0" } else { digits };
    let n = digits.len() as i32;
    let decpt = exp + 1; // value = 0.DIGITS * 10^decpt
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if -4 < decpt && decpt <= 16 {
        if decpt <= 0 {
            out.push_str("0.");
            for _ in 0..-decpt {
                out.push('0');
            }
            out.push_str(digits);
        } else if decpt >= n {
            out.push_str(digits);
            for _ in 0..decpt - n {
                out.push('0');
            }
            out.push_str(".0");
        } else {
            out.push_str(&digits[..decpt as usize]);
            out.push('.');
            out.push_str(&digits[decpt as usize..]);
        }
    } else {
        out.push_str(&digits[..1]);
        if n > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let x = decpt - 1;
        write!(out, "e{}{:02}", if x < 0 { '-' } else { '+' }, x.abs()).unwrap();
    }
    out
}

/// Parse a raw JSON document (a request body) into the `Value` that Python's `json.loads` would produce, as far
/// as `json.dumps` can tell: integral literals outside i64/u64 are rejected (Python would keep them exact; serde_json
/// would turn them into floats), and the integral literal `-0` becomes `0` (Python int; serde_json would give
/// `-0.0`). Float literals parse correctly rounded (serde_json `float_roundtrip` feature), like Python.
pub fn parse_python_compatible(raw: &str) -> Result<Value, String> {
    let fixed = check_raw_numbers(raw)?;
    serde_json::from_str(fixed.as_deref().unwrap_or(raw)).map_err(|e| e.to_string())
}

/// Scan raw JSON text for integer literals that `serde_json::Value` cannot hold exactly (outside i64 and u64);
/// returns the first such literal as the error. Returns `Ok(Some(text))` with integral `-0` literals rewritten to
/// `0` when there are any. The scan skips string contents, so it works on any syntactically valid JSON document;
/// malformed number-like tokens are left alone for serde_json to reject with a syntax error.
pub fn check_raw_numbers(raw: &str) -> Result<Option<String>, String> {
    let b = raw.as_bytes();
    let mut neg_zero = Vec::new();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'"' => {
                i += 1;
                while i < b.len() && b[i] != b'"' {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
                i += 1;
            }
            b'-' | b'0'..=b'9' => {
                let start = i;
                i += 1;
                let mut integral = true;
                while i < b.len() && matches!(b[i], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
                    if matches!(b[i], b'.' | b'e' | b'E') {
                        integral = false;
                    }
                    i += 1;
                }
                let lit = &raw[start..i];
                // Only judge well-formed integer literals (`-?(0|[1-9][0-9]*)`); anything else (`-`, `1--2`, `01`)
                // is a syntax error that serde_json reports with its position.
                if integral && is_json_int(lit) {
                    if lit == "-0" {
                        neg_zero.push(start);
                    } else if lit.parse::<i64>().is_err() && lit.parse::<u64>().is_err() {
                        return Err(lit.to_string());
                    }
                }
            }
            _ => i += 1,
        }
    }
    if neg_zero.is_empty() {
        return Ok(None);
    }
    let mut out = String::with_capacity(raw.len());
    let mut last = 0;
    for p in neg_zero {
        out.push_str(&raw[last..p]);
        out.push(' '); // keep byte offsets: "-0" -> " 0"
        last = p + 1;
    }
    out.push_str(&raw[last..]);
    Ok(Some(out))
}

/// JSON integer syntax: `-?(0|[1-9][0-9]*)`.
fn is_json_int(lit: &str) -> bool {
    let d = lit.strip_prefix('-').unwrap_or(lit).as_bytes();
    match d {
        [b'0'] => true,
        [b'1'..=b'9', rest @ ..] => rest.iter().all(u8::is_ascii_digit),
        _ => false,
    }
}

/// Python `repr(str)`, used only to mirror upstream error messages (`sorted(unknown)`, `list(labels)`).
/// Approximate for non-printable non-ASCII characters (Python escapes those; this writes them raw).
pub fn py_str_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::new();
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => write!(out, "\\x{:02x}", c as u32).unwrap(),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python `repr(list_of_str)`.
pub fn py_list_repr<'a>(items: impl IntoIterator<Item = &'a str>) -> String {
    let parts: Vec<String> = items.into_iter().map(py_str_repr).collect();
    format!("[{}]", parts.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats() {
        for (f, s) in [
            (1.0, "1.0"),
            (-0.0, "-0.0"),
            (0.0, "0.0"),
            (0.1, "0.1"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (1e-4, "0.0001"),
            (1e-5, "1e-05"),
            (1.5e300, "1.5e+300"),
            (5e-324, "5e-324"),
            (123456789.123, "123456789.123"),
            (0.30000000000000004, "0.30000000000000004"),
            (-2.5e-7, "-2.5e-07"),
            (1e22, "1e+22"),
            (9999999999999998.0, "9999999999999998.0"),
        ] {
            assert_eq!(float_repr(f), s, "{f:e}");
        }
    }

    #[test]
    fn strings_and_structure() {
        let v: Value = serde_json::from_str(r#"{"b": [1, 2.0, "x\n\u0001é\""], "a": {}, "c": []}"#).unwrap();
        assert_eq!(dumps(&v), "{\"b\": [1, 2.0, \"x\\n\\u0001é\\\"\"], \"a\": {}, \"c\": []}");
    }

    #[test]
    fn raw_numbers() {
        assert_eq!(
            check_raw_numbers(r#"{"a": 18446744073709551615, "b": -9223372036854775808, "c": "99999999999999999999"}"#),
            Ok(None)
        );
        assert_eq!(check_raw_numbers("[18446744073709551616]"), Err("18446744073709551616".into()));
        assert_eq!(check_raw_numbers("[1e300, 123456789012345678901234567890.0]"), Ok(None));
        assert_eq!(check_raw_numbers(r#"[-0, -0.0, "-0"]"#), Ok(Some(r#"[ 0, -0.0, "-0"]"#.into())));
        assert_eq!(dumps(&parse_python_compatible("[-0, -0.0, -0e0]").unwrap()), "[0, -0.0, -0.0]");
    }

    #[test]
    fn malformed_numbers_are_syntax_errors() {
        // Review 1.10: these used to come back as the bare token ("-", "1--2") instead of a JSON syntax error.
        for raw in [r#"{"a": -}"#, r#"{"a": 1--2}"#, "[01]", "[-01]", "[--5]", "[1-]", "[00000000000000000000000]"] {
            assert_eq!(check_raw_numbers(raw), Ok(None), "{raw}");
            let e = parse_python_compatible(raw).unwrap_err();
            assert!(e.contains("line 1 column"), "{raw}: {e}");
        }
        // Well-formed but out of range: still rejected by the scan, with the literal.
        assert_eq!(check_raw_numbers("[-9223372036854775809]"), Err("-9223372036854775809".into()));
        assert_eq!(check_raw_numbers("[-0]"), Ok(Some("[ 0]".into())));
    }

    #[test]
    fn write_str_escapes() {
        let s: String = (0u32..0x80).filter_map(char::from_u32).chain("é\u{7f}\u{F0000}\"\\".chars()).collect();
        let mut got = String::new();
        write_str(&mut got, &s);
        let mut want = String::from("\"");
        for c in s.chars() {
            match c {
                '"' => want.push_str("\\\""),
                '\\' => want.push_str("\\\\"),
                '\n' => want.push_str("\\n"),
                '\r' => want.push_str("\\r"),
                '\t' => want.push_str("\\t"),
                '\u{08}' => want.push_str("\\b"),
                '\u{0c}' => want.push_str("\\f"),
                c if (c as u32) < 0x20 => want.push_str(&format!("\\u{:04x}", c as u32)),
                c => want.push(c),
            }
        }
        want.push('"');
        assert_eq!(got, want);
    }
}

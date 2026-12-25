//! Minimal RFC-8259 JSON formatter for forensic snapshot artifacts (`state.json`,
//! `passes.json`, `targets_manifest.json`) with zero external crate dependencies.

use std::fmt::Write as _;

/// Streaming pretty-printed (or single-line compact) JSON builder.
pub(crate) struct JsonWriter {
    buf: String,
    depth: usize,
    need_comma: Vec<bool>,
    compact: bool,
}

impl JsonWriter {
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self {
            buf: String::with_capacity(cap),
            depth: 0,
            need_comma: Vec::with_capacity(16),
            compact: false,
        }
    }

    /// Creates a single-line compact JSON writer suitable for `.jsonl` records.
    pub(crate) fn compact(cap: usize) -> Self {
        Self {
            buf: String::with_capacity(cap),
            depth: 0,
            need_comma: Vec::with_capacity(16),
            compact: true,
        }
    }

    pub(crate) fn into_string(self) -> String {
        self.buf
    }

    fn write_indent(&mut self) {
        if self.compact {
            return;
        }
        for _ in 0..self.depth {
            self.buf.push_str("  ");
        }
    }

    fn before_item(&mut self) {
        if let Some(comma) = self.need_comma.last_mut() {
            if *comma {
                if self.compact {
                    self.buf.push(',');
                } else {
                    self.buf.push_str(",\n");
                }
            } else {
                if !self.compact {
                    self.buf.push('\n');
                }
                *comma = true;
            }
            self.write_indent();
        }
    }

    fn write_escaped_str(&mut self, s: &str) {
        self.buf.push('"');
        for ch in s.chars() {
            match ch {
                '"' => self.buf.push_str("\\\""),
                '\\' => self.buf.push_str("\\\\"),
                '\n' => self.buf.push_str("\\n"),
                '\r' => self.buf.push_str("\\r"),
                '\t' => self.buf.push_str("\\t"),
                '\x08' => self.buf.push_str("\\b"),
                '\x0C' => self.buf.push_str("\\f"),
                c if (c as u32) < 0x20 => {
                    let _ = write!(self.buf, "\\u{:04x}", c as u32);
                }
                c => self.buf.push(c),
            }
        }
        self.buf.push('"');
    }

    pub(crate) fn begin_object(&mut self) {
        self.before_item();
        self.buf.push('{');
        self.depth += 1;
        self.need_comma.push(false);
    }

    pub(crate) fn end_object(&mut self) {
        let had_items = self.need_comma.pop().unwrap_or(false);
        self.depth = self.depth.saturating_sub(1);
        if had_items && !self.compact {
            self.buf.push('\n');
            self.write_indent();
        }
        self.buf.push('}');
    }

    pub(crate) fn end_array(&mut self) {
        let had_items = self.need_comma.pop().unwrap_or(false);
        self.depth = self.depth.saturating_sub(1);
        if had_items && !self.compact {
            self.buf.push('\n');
            self.write_indent();
        }
        self.buf.push(']');
    }

    fn write_key(&mut self, key: &str) {
        self.before_item();
        self.write_escaped_str(key);
        if self.compact {
            self.buf.push(':');
        } else {
            self.buf.push_str(": ");
        }
    }

    pub(crate) fn key_object(&mut self, key: &str) {
        self.write_key(key);
        self.buf.push('{');
        self.depth += 1;
        self.need_comma.push(false);
    }

    pub(crate) fn key_array(&mut self, key: &str) {
        self.write_key(key);
        self.buf.push('[');
        self.depth += 1;
        self.need_comma.push(false);
    }

    pub(crate) fn key_str(&mut self, key: &str, value: &str) {
        self.write_key(key);
        self.write_escaped_str(value);
    }

    pub(crate) fn key_opt_str(&mut self, key: &str, value: Option<&str>) {
        self.write_key(key);
        match value {
            Some(v) => self.write_escaped_str(v),
            None => self.buf.push_str("null"),
        }
    }

    pub(crate) fn key_bool(&mut self, key: &str, value: bool) {
        self.write_key(key);
        self.buf.push_str(if value { "true" } else { "false" });
    }

    pub(crate) fn key_u64(&mut self, key: &str, value: u64) {
        self.write_key(key);
        let _ = write!(self.buf, "{value}");
    }

    pub(crate) fn key_opt_u64(&mut self, key: &str, value: Option<u64>) {
        self.write_key(key);
        match value {
            Some(v) => {
                let _ = write!(self.buf, "{v}");
            }
            None => self.buf.push_str("null"),
        }
    }

    pub(crate) fn key_i64(&mut self, key: &str, value: i64) {
        self.write_key(key);
        let _ = write!(self.buf, "{value}");
    }

    pub(crate) fn key_f64(&mut self, key: &str, value: f64) {
        self.write_key(key);
        if value.is_finite() {
            let _ = write!(self.buf, "{value:.4}");
        } else {
            self.buf.push_str("null");
        }
    }

    pub(crate) fn key_opt_f64(&mut self, key: &str, value: Option<f64>) {
        self.write_key(key);
        match value.filter(|v| v.is_finite()) {
            Some(v) => {
                let _ = write!(self.buf, "{v:.4}");
            }
            None => self.buf.push_str("null"),
        }
    }

    pub(crate) fn key_null(&mut self, key: &str) {
        self.write_key(key);
        self.buf.push_str("null");
    }

    pub(crate) fn key_u32_array(&mut self, key: &str, values: &[u32]) {
        self.write_key(key);
        self.buf.push('[');
        for (i, v) in values.iter().enumerate() {
            if i != 0 {
                self.buf.push_str(if self.compact { "," } else { ", " });
            }
            let _ = write!(self.buf, "{v}");
        }
        self.buf.push(']');
    }

    pub(crate) fn key_opt_u32_array(&mut self, key: &str, values: Option<&[u32]>) {
        match values {
            Some(vs) => self.key_u32_array(key, vs),
            None => self.key_null(key),
        }
    }

    pub(crate) fn key_f32_array(&mut self, key: &str, values: &[f32]) {
        self.write_key(key);
        self.buf.push('[');
        for (i, &v) in values.iter().enumerate() {
            if i != 0 {
                self.buf.push_str(", ");
            }
            if v.is_finite() {
                let _ = write!(self.buf, "{v:.4}");
            } else {
                self.buf.push_str("null");
            }
        }
        self.buf.push(']');
    }
}

#[cfg(test)]
mod tests {
    use super::JsonWriter;

    #[test]
    fn escapes_strings_and_handles_non_finite_floats() {
        let mut w = JsonWriter::with_capacity(256);
        w.begin_object();
        w.key_str("msg", "a\"b\\c\n\t\x01");
        w.key_f64("nan_val", f64::NAN);
        w.key_f64("inf_val", f64::INFINITY);
        w.key_f64("ok_val", 12.3456);
        w.key_opt_str("none_str", None);
        w.key_u32_array("dims", &[3840, 2160]);
        w.end_object();
        let out = w.into_string();
        assert!(out.contains("\"msg\": \"a\\\"b\\\\c\\n\\t\\u0001\""));
        assert!(out.contains("\"nan_val\": null"));
        assert!(out.contains("\"inf_val\": null"));
        assert!(out.contains("\"ok_val\": 12.3456"));
        assert!(out.contains("\"none_str\": null"));
        assert!(out.contains("\"dims\": [3840, 2160]"));
    }
}

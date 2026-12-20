//! Clean-room zero-dependency RFC 8259 JSON parser used for Forgejo / GTAHub API responses.

use thiserror::Error;

const MAX_NESTING: usize = 64;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum JsonError {
    #[error("unexpected end of JSON input at byte {0}")]
    UnexpectedEof(usize),
    #[error("unexpected token at byte {pos}: {msg}")]
    Syntax { pos: usize, msg: &'static str },
    #[error("JSON nesting depth exceeded ({MAX_NESTING})")]
    DepthExceeded,
}

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Number(n) if *n >= 0.0 && *n < u64::MAX as f64 && n.fract() == 0.0 => {
                Some(*n as u64)
            }
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(pairs) => pairs.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
}

pub fn parse(input: &str) -> Result<JsonValue, JsonError> {
    let mut parser = Parser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    parser.skip_ws();
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(JsonError::Syntax {
            pos: parser.pos,
            msg: "trailing characters after root value",
        });
    }
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Result<u8, JsonError> {
        let b = self.peek().ok_or(JsonError::UnexpectedEof(self.pos))?;
        self.pos += 1;
        Ok(b)
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth >= MAX_NESTING {
            return Err(JsonError::DepthExceeded);
        }
        self.skip_ws();
        match self.peek().ok_or(JsonError::UnexpectedEof(self.pos))? {
            b'n' => {
                self.expect_literal(b"null")?;
                Ok(JsonValue::Null)
            }
            b't' => {
                self.expect_literal(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            b'f' => {
                self.expect_literal(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            b'"' => self.parse_string().map(JsonValue::String),
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_object(depth + 1),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(JsonError::Syntax {
                pos: self.pos,
                msg: "unexpected value start",
            }),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), JsonError> {
        let start = self.pos;
        if self.bytes.get(start..start + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(JsonError::Syntax {
                pos: start,
                msg: "invalid keyword literal",
            })
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        let mut val = 0u16;
        for _ in 0..4 {
            let b = self.next()?;
            let digit = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => {
                    return Err(JsonError::Syntax {
                        pos: self.pos - 1,
                        msg: "invalid unicode hex escape",
                    });
                }
            };
            val = (val << 4) | digit;
        }
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        if self.next()? != b'"' {
            return Err(JsonError::Syntax {
                pos: self.pos - 1,
                msg: "expected opening quote",
            });
        }
        let mut out = String::new();
        loop {
            let b = self.next()?;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.next()?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                // UTF-16 surrogate pair
                                if self.next()? != b'\\' || self.next()? != b'u' {
                                    return Err(JsonError::Syntax {
                                        pos: self.pos,
                                        msg: "unpaired high surrogate",
                                    });
                                }
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(JsonError::Syntax {
                                        pos: self.pos,
                                        msg: "invalid low surrogate",
                                    });
                                }
                                let cp = 0x10000
                                    + ((u32::from(code - 0xD800) << 10) | u32::from(low - 0xDC00));
                                let ch = char::from_u32(cp).ok_or(JsonError::Syntax {
                                    pos: self.pos,
                                    msg: "invalid unicode scalar",
                                })?;
                                out.push(ch);
                            } else {
                                let ch =
                                    char::from_u32(u32::from(code)).ok_or(JsonError::Syntax {
                                        pos: self.pos,
                                        msg: "invalid unicode scalar",
                                    })?;
                                out.push(ch);
                            }
                        }
                        _ => {
                            return Err(JsonError::Syntax {
                                pos: self.pos - 1,
                                msg: "invalid string escape",
                            });
                        }
                    }
                }
                0x00..=0x1F => {
                    return Err(JsonError::Syntax {
                        pos: self.pos - 1,
                        msg: "unescaped control char in string",
                    });
                }
                _ => {
                    // Valid UTF-8 sequence starting at `self.pos - 1`.
                    let start = self.pos - 1;
                    while let Some(c) = self.peek() {
                        if c == b'"' || c == b'\\' || c < 0x20 {
                            break;
                        }
                        self.pos += 1;
                    }
                    let slice =
                        std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| {
                            JsonError::Syntax {
                                pos: start,
                                msg: "invalid UTF-8 in string",
                            }
                        })?;
                    out.push_str(slice);
                }
            }
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(JsonError::Syntax {
                    pos: self.pos,
                    msg: "invalid number",
                });
            }
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::Syntax {
                    pos: self.pos,
                    msg: "expected digit after decimal point",
                });
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::Syntax {
                    pos: self.pos,
                    msg: "expected exponent digit",
                });
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s =
            std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| JsonError::Syntax {
                pos: start,
                msg: "invalid number utf8",
            })?;
        let n = s.parse::<f64>().map_err(|_| JsonError::Syntax {
            pos: start,
            msg: "unparseable float",
        })?;
        Ok(JsonValue::Number(n))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.next()? {
                b',' => continue,
                b']' => return Ok(JsonValue::Array(items)),
                _ => {
                    return Err(JsonError::Syntax {
                        pos: self.pos - 1,
                        msg: "expected ',' or ']' in array",
                    });
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        self.pos += 1; // '{'
        let mut pairs = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(pairs));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next()? != b':' {
                return Err(JsonError::Syntax {
                    pos: self.pos - 1,
                    msg: "expected ':' after object key",
                });
            }
            let val = self.parse_value(depth)?;
            pairs.push((key, val));
            self.skip_ws();
            match self.next()? {
                b',' => continue,
                b'}' => {
                    // Reject ambiguous release metadata, including escaped duplicate keys.
                    let mut keys = std::collections::HashSet::new();
                    if pairs.iter().any(|(key, _)| !keys.insert(key)) {
                        return Err(JsonError::Syntax {
                            pos: self.pos,
                            msg: "duplicate object key",
                        });
                    }
                    return Ok(JsonValue::Object(pairs));
                }
                _ => {
                    return Err(JsonError::Syntax {
                        pos: self.pos - 1,
                        msg: "expected ',' or '}' in object",
                    });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_forgejo_release_array() {
        let raw = r#"[
            {
                "tag_name": "v2.5.0",
                "name": "PegasusVI v2.5.0 — Native Launcher",
                "prerelease": false,
                "published_at": "2026-12-13T18:00:00Z",
                "body": "Line 1\n## Checksums (SHA-256)\n`aaaa` pegasus.zip\n\u2014 \uD83D\uDE80",
                "assets": [
                    {
                        "name": "PegasusVI-v2.5.0-win64.zip",
                        "size": 12345678,
                        "browser_download_url": "https://example.invalid/sample/PegasusVI/releases/download/v2.5.0/PegasusVI-v2.5.0-win64.zip"
                    }
                ]
            }
        ]"#;
        let doc = parse(raw).unwrap();
        let arr = doc.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(
            arr[0].get("tag_name").and_then(JsonValue::as_str),
            Some("v2.5.0")
        );
        assert_eq!(
            arr[0].get("prerelease").and_then(JsonValue::as_bool),
            Some(false)
        );
        assert!(
            arr[0]
                .get("body")
                .and_then(JsonValue::as_str)
                .unwrap()
                .contains('\u{1F680}')
        );
        let assets = arr[0].get("assets").and_then(JsonValue::as_array).unwrap();
        assert_eq!(
            assets[0].get("size").and_then(JsonValue::as_u64),
            Some(12345678)
        );
    }

    #[test]
    fn rejects_malformed_json() {
        assert!(parse("{unquoted: 1}").is_err());
        assert!(parse("[1, 2,]").is_err());
        assert!(parse("123 trailing").is_err());
        assert!(parse(r#"{"size":1,"\u0073ize":2}"#).is_err());
        assert_eq!(parse("1.5").unwrap().as_u64(), None);
    }
}

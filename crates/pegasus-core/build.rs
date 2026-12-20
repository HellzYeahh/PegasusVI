//! Build-time compiler for PegasusVI localization catalogs (`locales/*.json`).
//!
//! Validates every JSON catalog against the English source catalog and generates
//! static sorted lookup tables into `$OUT_DIR/locales.rs`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

const LOCALES_REL_DIR: &str = "../../locales";
const UTF8_BOM: char = '\u{feff}';

#[derive(Debug)]
struct ParsedCatalog {
    file_path: PathBuf,
    code: String,
    label: String,
    fallbacks: Vec<String>,
    entries: BTreeMap<String, String>,
}

struct JsonCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> JsonCursor<'a> {
    fn from_str(raw: &'a str) -> Self {
        let trimmed = raw.strip_prefix(UTF8_BOM).unwrap_or(raw);
        Self {
            bytes: trimmed.as_bytes(),
            offset: 0,
        }
    }

    fn skip_spaces(&mut self) {
        while let Some(&ch) = self.bytes.get(self.offset) {
            match ch {
                b' ' | b'\n' | b'\r' | b'\t' => self.offset += 1,
                _ => break,
            }
        }
    }

    fn next_byte(&mut self) -> Option<u8> {
        self.skip_spaces();
        self.bytes.get(self.offset).copied()
    }

    fn take_byte(&mut self, wanted: u8) -> Result<(), String> {
        self.skip_spaces();
        match self.bytes.get(self.offset).copied() {
            Some(found) if found == wanted => {
                self.offset += 1;
                Ok(())
            }
            Some(found) => Err(format!(
                "byte {}: expected '{}' but found '{}'",
                self.offset, wanted as char, found as char
            )),
            None => Err(format!(
                "unexpected end of input while expecting '{}'",
                wanted as char
            )),
        }
    }

    fn read_hex_u16(&mut self) -> Result<u16, String> {
        let end = self
            .offset
            .checked_add(4)
            .filter(|&e| e <= self.bytes.len())
            .ok_or_else(|| "truncated \\uXXXX escape".to_owned())?;
        let mut accum = 0u16;
        for &byte in &self.bytes[self.offset..end] {
            let nibble = match byte {
                b'0'..=b'9' => byte - b'0',
                b'a'..=b'f' => byte - b'a' + 10,
                b'A'..=b'F' => byte - b'A' + 10,
                _ => {
                    return Err(format!(
                        "byte {}: invalid hex character '{}'",
                        self.offset, byte as char
                    ));
                }
            };
            accum = (accum << 4) | u16::from(nibble);
        }
        self.offset = end;
        Ok(accum)
    }

    fn read_escaped_char(&mut self) -> Result<char, String> {
        let code = self
            .bytes
            .get(self.offset)
            .copied()
            .ok_or_else(|| "trailing backslash before end of input".to_owned())?;
        self.offset += 1;
        let decoded = match code {
            b'"' => '"',
            b'\\' => '\\',
            b'/' => '/',
            b'b' => '\u{0008}',
            b'f' => '\u{000c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => {
                let first = self.read_hex_u16()?;
                if (0xD800..=0xDBFF).contains(&first) {
                    let prefix = self.bytes.get(self.offset..self.offset + 2);
                    if prefix != Some(b"\\u") {
                        return Err(format!(
                            "byte {}: high surrogate 0x{first:04X} lacks low surrogate",
                            self.offset
                        ));
                    }
                    self.offset += 2;
                    let second = self.read_hex_u16()?;
                    if !(0xDC00..=0xDFFF).contains(&second) {
                        return Err(format!(
                            "byte {}: invalid low surrogate 0x{second:04X}",
                            self.offset
                        ));
                    }
                    let hi = u32::from(first - 0xD800) << 10;
                    let lo = u32::from(second - 0xDC00);
                    char::from_u32(0x1_0000 + (hi | lo))
                        .ok_or_else(|| "surrogate pair outside Unicode range".to_owned())?
                } else {
                    char::from_u32(u32::from(first))
                        .ok_or_else(|| format!("invalid scalar 0x{first:04X}"))?
                }
            }
            bad => {
                return Err(format!(
                    "byte {}: unsupported escape sequence '\\{}'",
                    self.offset, bad as char
                ));
            }
        };
        Ok(decoded)
    }

    fn read_string(&mut self) -> Result<String, String> {
        self.take_byte(b'"')?;
        let mut buf = String::new();
        while let Some(&byte) = self.bytes.get(self.offset) {
            match byte {
                b'"' => {
                    self.offset += 1;
                    return Ok(buf);
                }
                b'\\' => {
                    self.offset += 1;
                    buf.push(self.read_escaped_char()?);
                }
                0x00..=0x1F => {
                    return Err(format!(
                        "byte {}: raw control byte 0x{byte:02X} inside JSON string",
                        self.offset
                    ));
                }
                _ => {
                    let tail = std::str::from_utf8(&self.bytes[self.offset..])
                        .map_err(|err| format!("byte {}: malformed UTF-8: {err}", self.offset))?;
                    let ch = tail.chars().next().expect("non-empty UTF-8 slice");
                    buf.push(ch);
                    self.offset += ch.len_utf8();
                }
            }
        }
        Err("unterminated JSON string literal".to_owned())
    }

    fn read_string_list(&mut self) -> Result<Vec<String>, String> {
        self.take_byte(b'[')?;
        let mut items = Vec::new();
        if self.next_byte() == Some(b']') {
            self.offset += 1;
            return Ok(items);
        }
        loop {
            items.push(self.read_string()?);
            match self.next_byte() {
                Some(b',') => self.offset += 1,
                Some(b']') => {
                    self.offset += 1;
                    return Ok(items);
                }
                found => {
                    return Err(format!(
                        "byte {}: expected ',' or ']' in string array, got {found:?}",
                        self.offset
                    ));
                }
            }
        }
    }

    fn read_kv_map(&mut self) -> Result<BTreeMap<String, String>, String> {
        self.take_byte(b'{')?;
        let mut table = BTreeMap::new();
        if self.next_byte() == Some(b'}') {
            self.offset += 1;
            return Ok(table);
        }
        loop {
            let key = self.read_string()?;
            self.take_byte(b':')?;
            let value = self.read_string()?;
            if table.insert(key.clone(), value).is_some() {
                return Err(format!("duplicate localization key {key:?}"));
            }
            match self.next_byte() {
                Some(b',') => self.offset += 1,
                Some(b'}') => {
                    self.offset += 1;
                    return Ok(table);
                }
                found => {
                    return Err(format!(
                        "byte {}: expected ',' or '}}' in messages object, got {found:?}",
                        self.offset
                    ));
                }
            }
        }
    }

    fn read_catalog(&mut self, file_path: PathBuf) -> Result<ParsedCatalog, String> {
        self.take_byte(b'{')?;
        let mut code = None;
        let mut label = None;
        let mut fallbacks = Vec::new();
        let mut entries = None;

        if self.next_byte() == Some(b'}') {
            self.offset += 1;
        } else {
            loop {
                let prop = self.read_string()?;
                self.take_byte(b':')?;
                match prop.as_str() {
                    "tag" => code = Some(self.read_string()?),
                    "name" => label = Some(self.read_string()?),
                    "aliases" => fallbacks = self.read_string_list()?,
                    "messages" => entries = Some(self.read_kv_map()?),
                    unknown => return Err(format!("unrecognized locale property {unknown:?}")),
                }
                match self.next_byte() {
                    Some(b',') => self.offset += 1,
                    Some(b'}') => {
                        self.offset += 1;
                        break;
                    }
                    found => {
                        return Err(format!(
                            "byte {}: expected ',' or '}}' in top-level object, got {found:?}",
                            self.offset
                        ));
                    }
                }
            }
        }

        if self.next_byte().is_some() {
            return Err(format!(
                "unexpected trailing tokens at byte {}",
                self.offset
            ));
        }

        Ok(ParsedCatalog {
            file_path,
            code: code.ok_or_else(|| "locale file omits required \"tag\"".to_owned())?,
            label: label.ok_or_else(|| "locale file omits required \"name\"".to_owned())?,
            fallbacks,
            entries: entries.ok_or_else(|| "locale file omits required \"messages\"".to_owned())?,
        })
    }
}

fn is_valid_key(key: &str) -> bool {
    let mut segment_count = 0usize;
    for part in key.split('.') {
        if part.is_empty()
            || !part
                .bytes()
                .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_'))
        {
            return false;
        }
        segment_count += 1;
    }
    segment_count >= 2
}

fn collect_locale_files(dir: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|err| panic!("failed to enumerate {}: {err}", dir.display()))
        .map(|item| item.expect("directory entry").path())
        .filter(|path| path.extension().and_then(|e| e.to_str()) == Some("json"))
        .collect();
    paths.sort();
    paths
}

fn emit_rust_tables(catalogs: &[ParsedCatalog], en_idx: usize) -> String {
    let base_entries = &catalogs[en_idx].entries;
    let mut code = String::with_capacity(64 * 1024);
    writeln!(code, "const DEFAULT_LOCALE_IDX: usize = {en_idx};").unwrap();
    code.push_str("const LOCALE_TABLES: &[LocaleTable] = &[\n");

    for (idx, cat) in catalogs.iter().enumerate() {
        let display_path = cat.file_path.display();
        assert!(
            !cat.code.trim().is_empty() && !cat.label.trim().is_empty(),
            "{display_path}: locale tag and display name must be non-empty"
        );
        assert!(
            !catalogs[..idx]
                .iter()
                .any(|prior| prior.code.eq_ignore_ascii_case(&cat.code)),
            "{display_path}: duplicate locale code {:?}",
            cat.code
        );
        writeln!(
            code,
            "    LocaleTable {{ code: {:?}, label: {:?}, fallbacks: &{:?}, entries: &[",
            cat.code, cat.label, cat.fallbacks
        )
        .unwrap();
        for (msg_key, msg_text) in &cat.entries {
            assert!(
                is_valid_key(msg_key),
                "{display_path}: malformed localization key {msg_key:?}"
            );
            assert!(
                base_entries.contains_key(msg_key),
                "{display_path}: key {msg_key:?} is absent from the English catalog"
            );
            writeln!(code, "        ({msg_key:?}, {msg_text:?}),").unwrap();
        }
        code.push_str("    ]},\n");
    }

    code.push_str("];\n");
    code
}

fn main() {
    let locales_dir = Path::new(LOCALES_REL_DIR);
    println!("cargo:rerun-if-changed={}", locales_dir.display());

    let files = collect_locale_files(locales_dir);
    let mut catalogs = Vec::with_capacity(files.len());
    for file in files {
        println!("cargo:rerun-if-changed={}", file.display());
        let source = fs::read_to_string(&file)
            .unwrap_or_else(|err| panic!("failed reading {}: {err}", file.display()));
        let parsed = JsonCursor::from_str(&source)
            .read_catalog(file.clone())
            .unwrap_or_else(|err| panic!("invalid locale {}: {err}", file.display()));
        catalogs.push(parsed);
    }

    let en_idx = catalogs
        .iter()
        .position(|cat| cat.code == "en")
        .expect("English (\"en\") localization catalog is required");

    let generated = emit_rust_tables(&catalogs, en_idx);
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR missing"));
    fs::write(out_dir.join("locales.rs"), generated).expect("write generated locales.rs");
}

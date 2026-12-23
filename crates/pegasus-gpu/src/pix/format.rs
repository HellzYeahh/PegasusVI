//! PegasusVI bounded printf-style formatter for PIX3 serialized event arguments.
//!
//! Parses C/Win32 format strings (including `%N$` positional indices and dynamic
//! `*` width/precision), pulls typed scalar and encoded string arguments from a
//! [`BlobCursor`], and renders into a character-capped output sink.

use std::fmt;

use super::wire as pix_wire;

const SPECIFIER_CAP: usize = 64;
const WIDTH_PREC_CAP: usize = 256;
const POSITIONAL_SLOT_CAP: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
enum IntWidth {
    Normal32,
    Byte8,
    Half16,
    Long32,
    Quad64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CountSpec {
    Const(usize),
    FromArg(Option<usize>),
}

#[derive(Clone)]
struct Directive {
    slot: Option<usize>,
    align_left: bool,
    force_sign: bool,
    blank_sign: bool,
    alt_form: bool,
    pad_zero: bool,
    min_width: Option<CountSpec>,
    prec: Option<CountSpec>,
    int_width: IntWidth,
    conv: char,
}

enum Token<'a> {
    Raw(&'a str),
    LiteralPercent,
    Format(Directive),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WireArgType {
    Numeric,
    StrVal,
}

enum DecodedArg {
    Numeric(u64),
    StrVal(Option<String>),
}

struct CappedString {
    storage: String,
    char_len: usize,
}

impl CappedString {
    fn new() -> Self {
        Self {
            storage: String::new(),
            char_len: 0,
        }
    }

    fn saturated(&self) -> bool {
        self.char_len >= pix_wire::OUTPUT_CHAR_LIMIT
    }

    fn finish(self) -> String {
        self.storage
    }

    fn write_str(&mut self, fragment: &str) {
        for ch in fragment.chars() {
            if self.char_len >= pix_wire::OUTPUT_CHAR_LIMIT {
                break;
            }
            if ch > '\0' {
                self.storage.push(ch);
                self.char_len += 1;
            }
        }
    }

    fn write_fill(&mut self, ch: char, count: usize) {
        let avail = pix_wire::OUTPUT_CHAR_LIMIT.saturating_sub(self.char_len);
        let actual = count.min(avail);
        for _ in 0..actual {
            self.storage.push(ch);
        }
        self.char_len += actual;
    }

    fn write_aligned(&mut self, lead: &str, payload: &str, width: usize, left: bool, zeros: bool) {
        let content_len = lead.chars().count() + payload.chars().count();
        let pad_len = width.saturating_sub(content_len).min(WIDTH_PREC_CAP);
        if left {
            self.write_str(lead);
            self.write_str(payload);
            self.write_fill(' ', pad_len);
        } else if zeros {
            self.write_str(lead);
            self.write_fill('0', pad_len);
            self.write_str(payload);
        } else {
            self.write_fill(' ', pad_len);
            self.write_str(lead);
            self.write_str(payload);
        }
    }
}

struct FormatScanner<'a> {
    src: &'a str,
    raw: &'a [u8],
    offset: usize,
}

impl<'a> FormatScanner<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            raw: src.as_bytes(),
            offset: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.raw.get(self.offset).copied()
    }

    fn read_decimal(&mut self) -> Option<usize> {
        let origin = self.offset;
        let mut parsed: usize = 0;
        while let Some(b) = self.peek()
            && b.is_ascii_digit()
        {
            parsed = usize::from(b - b'0').saturating_add(parsed.saturating_mul(10));
            self.offset += 1;
        }
        (self.offset > origin).then_some(parsed)
    }

    fn try_positional_index(&mut self) -> Option<usize> {
        let checkpoint = self.offset;
        if let Some(num) = self.read_decimal()
            && self.peek() == Some(b'$')
        {
            self.offset += 1;
            return Some(num);
        }
        self.offset = checkpoint;
        None
    }

    fn scan_dynamic_or_digits(
        &mut self,
        saw_pos: &mut bool,
        allow_empty_zero: bool,
    ) -> Option<CountSpec> {
        if self.peek() == Some(b'*') {
            self.offset += 1;
            if let Some(slot) = self.try_positional_index() {
                *saw_pos = true;
                return Some(CountSpec::FromArg(Some(slot)));
            }
            return Some(CountSpec::FromArg(None));
        }
        if let Some(val) = self.read_decimal() {
            Some(CountSpec::Const(val.min(WIDTH_PREC_CAP)))
        } else if allow_empty_zero {
            Some(CountSpec::Const(0))
        } else {
            None
        }
    }

    fn scan_length_mod(&mut self) -> IntWidth {
        let rem = &self.raw[self.offset..];
        if rem.starts_with(b"hh") {
            self.offset += 2;
            return IntWidth::Byte8;
        }
        if rem.starts_with(b"ll") {
            self.offset += 2;
            return IntWidth::Quad64;
        }
        if rem.starts_with(b"I64") {
            self.offset += 3;
            return IntWidth::Quad64;
        }
        if rem.starts_with(b"I32") {
            self.offset += 3;
            return IntWidth::Normal32;
        }
        let Some(ch) = self.peek() else {
            return IntWidth::Normal32;
        };
        let (step, kind) = match ch {
            b'h' => (1, IntWidth::Half16),
            b'l' | b'w' => (1, IntWidth::Long32),
            b'I' | b'z' | b't' | b'j' | b'q' => (1, IntWidth::Quad64),
            b'L' => (1, IntWidth::Normal32),
            _ => (0, IntWidth::Normal32),
        };
        self.offset += step;
        kind
    }

    fn tokenize(mut self) -> (Vec<Token<'a>>, bool) {
        let mut tokens = Vec::new();
        let mut uses_positional = false;
        let mut chunk_start = 0usize;
        let mut seen_specs = 0usize;

        while self.offset < self.raw.len() {
            if self.raw[self.offset] != b'%' {
                self.offset += 1;
                continue;
            }
            if self.offset > chunk_start {
                tokens.push(Token::Raw(&self.src[chunk_start..self.offset]));
            }
            let pct_pos = self.offset;
            self.offset += 1;

            match self.peek() {
                None => {
                    tokens.push(Token::LiteralPercent);
                    chunk_start = self.offset;
                    break;
                }
                Some(b'%') => {
                    tokens.push(Token::LiteralPercent);
                    self.offset += 1;
                    chunk_start = self.offset;
                    continue;
                }
                _ => {}
            }

            if seen_specs >= SPECIFIER_CAP {
                tokens.push(Token::Raw(&self.src[pct_pos..]));
                chunk_start = self.raw.len();
                break;
            }

            let mut explicit_slot = None;
            if let Some(pos_idx) = self.try_positional_index()
                && pos_idx > 0
            {
                explicit_slot = Some(pos_idx);
                uses_positional = true;
            }

            let mut align_left = false;
            let mut force_sign = false;
            let mut blank_sign = false;
            let mut alt_form = false;
            let mut pad_zero = false;
            while let Some(flag_b) = self.peek() {
                match flag_b {
                    b'-' => align_left = true,
                    b'+' => force_sign = true,
                    b' ' => blank_sign = true,
                    b'#' => alt_form = true,
                    b'0' => pad_zero = true,
                    _ => break,
                }
                self.offset += 1;
            }

            let min_width = self.scan_dynamic_or_digits(&mut uses_positional, false);
            let prec = if self.peek() == Some(b'.') {
                self.offset += 1;
                self.scan_dynamic_or_digits(&mut uses_positional, true)
            } else {
                None
            };
            let int_width = self.scan_length_mod();

            let Some(conv_byte) = self.peek() else {
                tokens.push(Token::Raw(&self.src[pct_pos..]));
                chunk_start = self.raw.len();
                break;
            };
            let conv = conv_byte as char;
            if is_supported_conv(conv) {
                self.offset += 1;
                seen_specs += 1;
                tokens.push(Token::Format(Directive {
                    slot: explicit_slot,
                    align_left,
                    force_sign,
                    blank_sign,
                    alt_form,
                    pad_zero,
                    min_width,
                    prec,
                    int_width,
                    conv,
                }));
                chunk_start = self.offset;
            } else {
                let char_end = self.src[self.offset..]
                    .chars()
                    .next()
                    .map_or(self.raw.len(), |c| self.offset + c.len_utf8());
                tokens.push(Token::Raw(&self.src[pct_pos..char_end]));
                self.offset = char_end;
                chunk_start = self.offset;
            }
        }

        if chunk_start < self.raw.len() {
            tokens.push(Token::Raw(&self.src[chunk_start..]));
        }
        (tokens, uses_positional)
    }
}

/// The printf conversion letters the console's PIX runtime accepts.
const SUPPORTED_CONVERSIONS: &str = "sSdiuoxXpfFeEgGcCn";

fn is_supported_conv(ch: char) -> bool {
    SUPPORTED_CONVERSIONS.contains(ch)
}

fn pull_wire_arg(kind: WireArgType, cursor: &mut pix_wire::BlobCursor<'_>) -> Option<DecodedArg> {
    let qword = cursor.next_qword()?;
    match kind {
        WireArgType::Numeric => Some(DecodedArg::Numeric(qword)),
        WireArgType::StrVal => {
            if qword == 0 {
                return Some(DecodedArg::StrVal(None));
            }
            let lead_align =
                ((qword >> pix_wire::STR_ALIGN_SHIFT) & pix_wire::STR_ALIGN_MASK) as usize;
            let chunk_sz =
                ((qword >> pix_wire::STR_CHUNK_SHIFT) & pix_wire::STR_CHUNK_MASK) as usize;
            let ansi = (qword & pix_wire::STR_ANSI_FLAG) != 0;
            let shortcut = (qword & pix_wire::STR_SHORTCUT_FLAG) != 0;
            if shortcut {
                return Some(DecodedArg::StrVal(Some(String::from("<shortcut>"))));
            }
            if chunk_sz == 0 {
                return Some(DecodedArg::StrVal(Some(format!("<0x{qword:x}>"))));
            }
            let decoded = cursor.read_string(ansi, lead_align, chunk_sz);
            Some(DecodedArg::StrVal(Some(decoded)))
        }
    }
}

fn interpret_dynamic_width(word: u64) -> (usize, bool) {
    let val = word as i32;
    if val < 0 {
        (val.unsigned_abs().min(WIDTH_PREC_CAP as u32) as usize, true)
    } else {
        ((val as usize).min(WIDTH_PREC_CAP), false)
    }
}

fn interpret_dynamic_prec(word: u64) -> Option<usize> {
    let val = word as i32;
    (val >= 0).then(|| (val as usize).min(WIDTH_PREC_CAP))
}

/// Formats `fmt_str` consuming serialized arguments from `cursor`.
pub(super) fn render_pix_format(fmt_str: &str, cursor: &mut pix_wire::BlobCursor<'_>) -> String {
    let (tokens, positional) = FormatScanner::new(fmt_str).tokenize();
    let mut writer = CappedString::new();

    if !positional {
        for tok in &tokens {
            if writer.saturated() {
                break;
            }
            match tok {
                Token::Raw(t) => writer.write_str(t),
                Token::LiteralPercent => writer.write_str("%"),
                Token::Format(dir) => {
                    let w = match dir.min_width {
                        Some(CountSpec::Const(n)) => Some((n, false)),
                        Some(CountSpec::FromArg(_)) => {
                            cursor.next_qword().map(interpret_dynamic_width)
                        }
                        None => None,
                    };
                    let p = match dir.prec {
                        Some(CountSpec::Const(n)) => Some(n),
                        Some(CountSpec::FromArg(_)) => {
                            cursor.next_qword().and_then(interpret_dynamic_prec)
                        }
                        None => None,
                    };
                    let kind = if matches!(dir.conv, 's' | 'S') {
                        WireArgType::StrVal
                    } else {
                        WireArgType::Numeric
                    };
                    let arg = pull_wire_arg(kind, cursor);
                    emit_directive(&mut writer, dir, w, p, arg.as_ref());
                }
            }
        }
        return writer.finish();
    }

    let mut slot_types: Vec<WireArgType> = Vec::new();
    let mut seq_slot = 1usize;
    let mut claim_slot = |explicit: Option<usize>, ty: WireArgType| -> usize {
        let s = explicit.unwrap_or_else(|| {
            let cur = seq_slot;
            seq_slot += 1;
            cur
        });
        if s > 0 && s <= POSITIONAL_SLOT_CAP {
            if s > slot_types.len() {
                slot_types.resize(s, WireArgType::Numeric);
            }
            slot_types[s - 1] = ty;
        }
        s
    };

    let mut binding_plan: Vec<(Option<usize>, Option<usize>, usize)> = Vec::new();
    for tok in &tokens {
        if let Token::Format(dir) = tok {
            let w_slot = match dir.min_width {
                Some(CountSpec::FromArg(s)) => Some(claim_slot(s, WireArgType::Numeric)),
                _ => None,
            };
            let p_slot = match dir.prec {
                Some(CountSpec::FromArg(s)) => Some(claim_slot(s, WireArgType::Numeric)),
                _ => None,
            };
            let ty = if matches!(dir.conv, 's' | 'S') {
                WireArgType::StrVal
            } else {
                WireArgType::Numeric
            };
            let v_slot = claim_slot(dir.slot, ty);
            binding_plan.push((w_slot, p_slot, v_slot));
        }
    }

    let decoded_slots: Vec<Option<DecodedArg>> = slot_types
        .into_iter()
        .map(|ty| pull_wire_arg(ty, cursor))
        .collect();

    let numeric_at = |slot_opt: Option<usize>| -> Option<u64> {
        let idx = slot_opt?.checked_sub(1)?;
        match decoded_slots.get(idx)?.as_ref()? {
            DecodedArg::Numeric(v) => Some(*v),
            DecodedArg::StrVal(_) => None,
        }
    };

    let mut plan_idx = 0usize;
    for tok in &tokens {
        if writer.saturated() {
            break;
        }
        match tok {
            Token::Raw(t) => writer.write_str(t),
            Token::LiteralPercent => writer.write_str("%"),
            Token::Format(dir) => {
                let (w_slot, p_slot, v_slot) = binding_plan[plan_idx];
                plan_idx += 1;
                let w = match dir.min_width {
                    Some(CountSpec::Const(n)) => Some((n, false)),
                    Some(CountSpec::FromArg(_)) => numeric_at(w_slot).map(interpret_dynamic_width),
                    None => None,
                };
                let p = match dir.prec {
                    Some(CountSpec::Const(n)) => Some(n),
                    Some(CountSpec::FromArg(_)) => {
                        numeric_at(p_slot).and_then(interpret_dynamic_prec)
                    }
                    None => None,
                };
                let val = v_slot
                    .checked_sub(1)
                    .and_then(|i| decoded_slots.get(i))
                    .and_then(Option::as_ref);
                emit_directive(&mut writer, dir, w, p, val);
            }
        }
    }
    writer.finish()
}

fn emit_directive(
    out: &mut CappedString,
    dir: &Directive,
    width_info: Option<(usize, bool)>,
    prec: Option<usize>,
    arg: Option<&DecodedArg>,
) {
    if dir.conv == 'n' {
        return;
    }
    let Some(arg) = arg else {
        out.write_str("<missing>");
        return;
    };
    let (width, dyn_left) = width_info.unwrap_or((0, false));
    let left = dir.align_left || dyn_left;

    if matches!(dir.conv, 's' | 'S') {
        let text_cow: std::borrow::Cow<'_, str> = match arg {
            DecodedArg::StrVal(Some(s)) => std::borrow::Cow::Borrowed(s.as_str()),
            DecodedArg::StrVal(None) => std::borrow::Cow::Borrowed("(null)"),
            DecodedArg::Numeric(v) => std::borrow::Cow::Owned(format!("<0x{v:x}>")),
        };
        // A number given for `%s` prints whole: the precision clips text only.
        let clipped: String = match prec {
            Some(limit) if !matches!(arg, DecodedArg::Numeric(_)) => {
                text_cow.chars().take(limit).collect()
            }
            _ => text_cow.into_owned(),
        };
        out.write_aligned("", &clipped, width, left, false);
        return;
    }

    let DecodedArg::Numeric(raw) = *arg else {
        return;
    };

    if matches!(dir.conv, 'c' | 'C') {
        let cp = if dir.int_width == IntWidth::Byte8 {
            u32::from(raw as u8)
        } else {
            u32::from(raw as u16)
        };
        let mut single = String::new();
        if cp != 0
            && let Some(ch) = char::from_u32(cp)
        {
            single.push(ch);
        }
        out.write_aligned("", &single, width, left, false);
    } else if matches!(dir.conv, 'd' | 'i') {
        let val = match dir.int_width {
            IntWidth::Quad64 => raw as i64,
            IntWidth::Half16 => i64::from(raw as i16),
            IntWidth::Byte8 => i64::from(raw as i8),
            IntWidth::Normal32 | IntWidth::Long32 => i64::from(raw as i32),
        };
        let sign_prefix = if val < 0 {
            "-"
        } else if dir.force_sign {
            "+"
        } else if dir.blank_sign {
            " "
        } else {
            ""
        };
        let abs_digits = render_unsigned(val.unsigned_abs(), 10, false, prec);
        out.write_aligned(
            sign_prefix,
            &abs_digits,
            width,
            left,
            dir.pad_zero && prec.is_none(),
        );
    } else if matches!(dir.conv, 'u' | 'o' | 'x' | 'X') {
        let val = match dir.int_width {
            IntWidth::Quad64 => raw,
            IntWidth::Half16 => u64::from(raw as u16),
            IntWidth::Byte8 => u64::from(raw as u8),
            IntWidth::Normal32 | IntWidth::Long32 => u64::from(raw as u32),
        };
        let (base, upper) = if dir.conv == 'o' {
            (8u32, false)
        } else if dir.conv == 'x' {
            (16u32, false)
        } else if dir.conv == 'X' {
            (16u32, true)
        } else {
            (10u32, false)
        };
        let mut digits = render_unsigned(val, base, upper, prec);
        let lead = if dir.alt_form && val != 0 {
            if dir.conv == 'x' {
                "0x"
            } else if dir.conv == 'X' {
                "0X"
            } else if dir.conv == 'o' && !digits.starts_with('0') {
                digits.insert(0usize, '0');
                ""
            } else {
                ""
            }
        } else if dir.alt_form && dir.conv == 'o' && prec == Some(0) && val == 0 {
            "0"
        } else {
            ""
        };
        out.write_aligned(lead, &digits, width, left, dir.pad_zero && prec.is_none());
    } else if dir.conv == 'p' {
        let hex = format!("{raw:016x}");
        out.write_aligned("0x", &hex, width, left, dir.pad_zero);
    } else if matches!(dir.conv, 'f' | 'F' | 'e' | 'E' | 'g' | 'G') {
        let num = f64::from_bits(raw);
        let upper = matches!(dir.conv, 'F' | 'E' | 'G');
        let parts = render_float(
            num,
            dir.conv,
            prec,
            dir.force_sign,
            dir.blank_sign,
            dir.alt_form,
            upper,
        );
        out.write_aligned(
            parts.lead,
            &parts.body,
            width,
            left,
            dir.pad_zero && num.is_finite(),
        );
    }
}

fn render_unsigned(val: u64, base: u32, upper: bool, prec: Option<usize>) -> String {
    if prec == Some(0) && val == 0 {
        return String::new();
    }
    let digits = if base == 8 {
        format!("{val:o}")
    } else if base == 16 && upper {
        format!("{val:X}")
    } else if base == 16 {
        format!("{val:x}")
    } else {
        format!("{val}")
    };
    let Some(min_digits) = prec.filter(|&p| p > digits.len()) else {
        return digits;
    };
    let extra = min_digits.saturating_sub(digits.len()).min(WIDTH_PREC_CAP);
    let mut padded = String::with_capacity(extra + digits.len());
    for _ in 0..extra {
        padded.push('0');
    }
    padded.push_str(&digits);
    padded
}

struct FloatParts {
    lead: &'static str,
    body: String,
}

fn render_float(
    num: f64,
    conv: char,
    prec: Option<usize>,
    force_sign: bool,
    blank_sign: bool,
    alt_form: bool,
    upper: bool,
) -> FloatParts {
    let lead = if num.is_sign_negative() {
        "-"
    } else if force_sign {
        "+"
    } else if blank_sign {
        " "
    } else {
        ""
    };
    if num.is_nan() {
        return FloatParts {
            lead,
            body: String::from(if upper { "NAN" } else { "nan" }),
        };
    }
    let mag = num.abs();
    if !mag.is_finite() {
        return FloatParts {
            lead,
            body: String::from(if upper { "INF" } else { "inf" }),
        };
    }
    let p = prec.unwrap_or(6).min(32);
    let mut rendered = if matches!(conv, 'f' | 'F') {
        if mag >= 1.0e18 {
            render_exponent(mag, p, upper, alt_form)
        } else {
            let mut txt = format!("{mag:.p$}");
            if alt_form && p == 0 && !txt.contains('.') {
                txt.push('.');
            }
            txt
        }
    } else if matches!(conv, 'e' | 'E') {
        render_exponent(mag, p, upper, alt_form)
    } else {
        let sig = p.max(1);
        // Zero (and anything not above it) has no decimal exponent of its own.
        let exp = if mag > 0.0 {
            mag.log10().floor() as i32
        } else {
            0
        };
        if exp < -4i32 || exp >= sig as i32 {
            let mut txt = render_exponent(mag, sig - 1, upper, alt_form);
            if !alt_form {
                strip_sci_trailing_zeros(&mut txt);
            }
            txt
        } else {
            let frac = ((sig as i32) - 1 - exp).max(0) as usize;
            let mut txt = format!("{mag:.frac$}");
            if !alt_form && txt.contains('.') {
                let trimmed = txt.trim_end_matches('0').trim_end_matches('.');
                txt.truncate(trimmed.len());
            } else if alt_form && !txt.contains('.') {
                txt.push('.');
            }
            txt
        }
    };
    if rendered.len() > pix_wire::OUTPUT_CHAR_LIMIT
        && let Some((cut, _)) = rendered.char_indices().nth(pix_wire::OUTPUT_CHAR_LIMIT)
    {
        rendered.truncate(cut);
    }
    FloatParts {
        lead,
        body: rendered,
    }
}

fn render_exponent(mag: f64, prec: usize, upper: bool, alt_form: bool) -> String {
    let raw = if upper {
        format!("{mag:.prec$E}")
    } else {
        format!("{mag:.prec$e}")
    };
    let Some(split_pos) = raw.rfind(['e', 'E']) else {
        return raw;
    };
    let mut mantissa = raw[..split_pos].to_owned();
    if alt_form && prec == 0 && !mantissa.contains('.') {
        mantissa.push('.');
    }
    let exp_slice = &raw[split_pos + 1..];
    let (sign_ch, digit_str) = match exp_slice.strip_prefix('-') {
        Some(rest) => ('-', rest),
        None => ('+', exp_slice.strip_prefix('+').unwrap_or(exp_slice)),
    };
    let exp_num: u32 = digit_str.parse().unwrap_or(0);
    let marker = if upper { 'E' } else { 'e' };
    let mut out = String::with_capacity(mantissa.len() + 6);
    let _ = fmt::Write::write_fmt(
        &mut out,
        format_args!("{mantissa}{marker}{sign_ch}{exp_num:02}"),
    );
    out
}

fn strip_sci_trailing_zeros(buf: &mut String) {
    let Some(exp_pos) = buf.rfind(['e', 'E']) else {
        return;
    };
    let suffix = buf[exp_pos..].to_owned();
    let trimmed = if buf[..exp_pos].contains('.') {
        buf[..exp_pos].trim_end_matches('0').trim_end_matches('.')
    } else {
        &buf[..exp_pos]
    };
    let rebuilt = format!("{trimmed}{suffix}");
    *buf = rebuilt;
}

#[cfg(test)]
mod tests {
    use super::{pix_wire, render_pix_format};
    use std::fmt::Write;

    #[test]
    fn utf8_multibyte_char_cap_is_exact() {
        let mut pattern = String::new();
        let mut raw = Vec::new();
        for n in 0..40u64 {
            let _ = write!(pattern, "é日a%020d");
            raw.extend_from_slice(&n.to_le_bytes());
        }
        while pattern.chars().count() < pix_wire::OUTPUT_CHAR_LIMIT + 128 {
            pattern.push('日');
        }
        let mut cursor = pix_wire::BlobCursor::new(&raw, raw.len());
        let out = render_pix_format(&pattern, &mut cursor);
        assert_eq!(out.chars().count(), pix_wire::OUTPUT_CHAR_LIMIT);
    }

    /// A slot read as a number and also named by `%s` prints as `<0x..>`
    /// whole; the precision does not clip it.
    #[test]
    fn numeric_slot_under_precise_s_is_not_clipped() {
        let raw = 42u64.to_le_bytes();
        let mut cursor = pix_wire::BlobCursor::new(&raw, raw.len());
        assert_eq!(render_pix_format("%1$.3s %1$d", &mut cursor), "<0x2a> 42");
    }
}

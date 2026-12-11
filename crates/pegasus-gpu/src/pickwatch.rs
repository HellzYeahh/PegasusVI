//! PegasusVI dynamic descriptor-pick diagnostic watcher (`PEGASUS_WATCH_PICKS`).
//!
//! Parses a concise watch specification and logs state transitions for dynamic
//! bindless material descriptor indices (and optional 4-float stipple vectors)
//! sampled during draw recording for a target shader hash prefix.
//!
//! Format: `<hash>:u<reg>:s<root>+<dword>:<off1>[,<off2>...][:s<root>+<dword>@<byte>]`

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Root parameter index paired with a dword offset inside that table.
pub(crate) type SlotRef = (u8, u32);
pub(crate) use SlotRef as Named;

/// Parsed `PEGASUS_WATCH_PICKS` filter specification.
pub(crate) struct PickSpec {
    pub(crate) hash: String,                      // lowercase shader hash prefix
    pub(crate) user: u32,                         // root user-data register index
    pub(crate) heap_view: SlotRef,                // bindless heap table descriptor
    pub(crate) offsets: Vec<u32>,                 // byte offsets inside pick table
    pub(crate) constants: Option<(SlotRef, u32)>, // optional 4-float stipple target
}

type PickKey = (u64, usize, u64, u8);
type LastPick = (u32, PickKey);

const LOG_BUDGET: u64 = 20_000;
static EMITTED_LOGS: AtomicU64 = AtomicU64::new(0);

fn pick_cache() -> &'static Mutex<HashMap<(u64, u32), LastPick>> {
    static CACHE: OnceLock<Mutex<HashMap<(u64, u32), LastPick>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn float_cache() -> &'static Mutex<HashMap<u64, [u32; 4]>> {
    static CACHE: OnceLock<Mutex<HashMap<u64, [u32; 4]>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn parse_named_slot(token: &str) -> Option<SlotRef> {
    let body = token.strip_prefix('s')?;
    let (root_str, dword_str) = body.split_once('+')?;
    Some((root_str.parse::<u8>().ok()?, dword_str.parse::<u32>().ok()?))
}

fn parse_spec(spec: &str) -> Option<PickSpec> {
    let fields: Vec<&str> = spec.split(':').collect();
    if fields.len() != 4 && fields.len() != 5 {
        return None;
    }
    let hash_raw = fields[0].trim();
    if hash_raw.is_empty() {
        return None;
    }
    let user = fields[1].strip_prefix('u')?.parse::<u32>().ok()?;
    let heap_view = parse_named_slot(fields[2])?;
    let mut offsets = Vec::new();
    for item in fields[3].split(',') {
        offsets.push(item.parse::<u32>().ok()?);
    }
    if offsets.is_empty() {
        return None;
    }
    let constants = if let Some(extra) = fields.get(4) {
        let (slot_part, byte_part) = extra.split_once('@')?;
        Some((parse_named_slot(slot_part)?, byte_part.parse::<u32>().ok()?))
    } else {
        None
    };
    Some(PickSpec {
        hash: hash_raw.to_ascii_lowercase(),
        user,
        heap_view,
        offsets,
        constants,
    })
}

/// Returns the active `PEGASUS_WATCH_PICKS` configuration, if configured and valid.
pub(crate) use active_spec as wanted;

pub(crate) fn active_spec() -> Option<&'static PickSpec> {
    static CONFIG: OnceLock<Option<PickSpec>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let env_val = pegasus_core::env::var("PEGASUS_WATCH_PICKS").ok()?;
            let parsed = parse_spec(env_val.trim());
            if let Some(cfg) = &parsed {
                tracing::debug!(
                    shader = %cfg.hash,
                    user_reg = cfg.user,
                    offsets = ?cfg.offsets,
                    "pegasus pick-watch enabled"
                );
            } else {
                tracing::warn!(
                    value = %env_val,
                    "invalid PEGASUS_WATCH_PICKS spec; expected <hash>:u<reg>:s<root>+<dword>:<off>[,...][:s<root>+<dword>@<byte>]"
                );
            }
            parsed
        })
        .as_ref()
}

/// Safely reads a copyable POD value from guest title memory at `addr`.
pub(crate) fn peek<T: Copy + Default>(addr: u64) -> Option<T> {
    if addr == 0 {
        return None;
    }
    let mut out = T::default();
    let dst_slice = unsafe {
        // SAFETY: `out` is POD (`Copy + Default`) and exclusively owned here.
        std::slice::from_raw_parts_mut(
            std::ptr::addr_of_mut!(out).cast::<u8>(),
            std::mem::size_of::<T>(),
        )
    };
    crate::host::read_title(addr as *const u8, dst_slice).then_some(out)
}

fn take_log_slot() -> bool {
    let seq = EMITTED_LOGS.fetch_add(1, Ordering::Relaxed);
    if seq == LOG_BUDGET {
        tracing::debug!(
            limit = LOG_BUDGET,
            "pick-watch log budget reached; suppressing further output"
        );
    }
    seq < LOG_BUDGET
}

/// Records the latest slot/key observed at `(table, offset)` and returns `true` on change.
pub(crate) fn pick_changed(table: u64, offset: u32, slot: u32, key: PickKey) -> bool {
    let mut map = pick_cache().lock().unwrap_or_else(|p| p.into_inner());
    let next = (slot, key);
    map.insert((table, offset), next) != Some(next)
}

/// Logs a changed descriptor pick with its resolved host description.
pub(crate) fn say_pick(
    shader_id: &str,
    table_addr: u64,
    offset: u32,
    slot: u32,
    description: &str,
) {
    if !take_log_slot() {
        return;
    }
    let pres_idx = crate::queue::presented();
    tracing::debug!(
        frame = crate::frame::frame_index(),
        pres_idx,
        shader = shader_id,
        addr = format_args!("{table_addr:#x}"),
        offset,
        slot,
        description,
        "pick-watch transition"
    );
}

/// Tracks four stipple/threshold floats and logs transitions below/above `1.0`.
pub(crate) fn floats(shader_id: &str, table_addr: u64, values: [f32; 4]) {
    let raw_bits = values.map(f32::to_bits);
    let any_sub_one = values.iter().any(|&v| !(v >= 1.0));
    let mut map = float_cache().lock().unwrap_or_else(|p| p.into_inner());

    let should_log = if any_sub_one {
        map.insert(table_addr, raw_bits) != Some(raw_bits)
    } else {
        map.remove(&table_addr).is_some()
    };
    if !should_log || !take_log_slot() {
        return;
    }
    let pres_idx = crate::queue::presented();
    tracing::debug!(
        frame = crate::frame::frame_index(),
        pres_idx,
        shader = shader_id,
        addr = format_args!("{table_addr:#x}"),
        values = ?values,
        sub_one = any_sub_one,
        "pick-watch constant vector transition"
    );
}

#[cfg(test)]
mod tests {
    use super::parse_spec;

    #[test]
    fn parses_pick_watch_spec_with_and_without_constants() {
        let basic = parse_spec("AbCd1234:u14:s0+672:0,4,20").expect("valid basic spec");
        assert_eq!(basic.hash, "abcd1234");
        assert_eq!(basic.user, 14);
        assert_eq!(basic.heap_view, (0, 672));
        assert_eq!(basic.offsets, vec![0, 4, 20]);
        assert!(basic.constants.is_none());

        let with_c = parse_spec("deadbeef:u2:s1+16:8:s3+4@32").expect("valid extended spec");
        assert_eq!(with_c.constants, Some(((3, 4), 32)));
        assert!(parse_spec("bad:spec").is_none());
    }
}

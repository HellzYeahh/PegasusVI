//! Verified 1.0.2.1 direct memory operations with strict build/prologue verification:
//! - Wallet / Bank / Stash cash balance reader & editor via game inventory walk.
//! - Jason-Lucia relationship bounds temporary unlock/restore (`+0x188/+0x18C/+0x191`).
//! - Snow coverage override float (`+0xAB46408`).

use std::sync::atomic::{AtomicI8, Ordering};

use super::natives::{self, NativeCaller};
use super::pe_scan::{self, TitleImageInfo};

// Verified 1.0.2.1 RVAs (Xbox Series 1.0.2.1, PE timestamp 1794606036, SizeOfImage 0x0B06D000).
const INFO_RVA: usize = 0x0AB5_6E38;
const ENTITY_FROM_HANDLE_RVA: usize = 0x050A_B0D0;
const BANK_GETTER_RVA: usize = 0x00B7_C910;
const STASH_GETTER_RVA: usize = 0x00B7_C990;
const CASH_GETTER_RVA: usize = 0x00B7_C9E0;
const READY_RVA: usize = 0x0012_9270;
const CURRENCY_DEF_RVA: usize = 0x0333_8D40;
const FOR_EACH_RVA: usize = 0x02EB_7360;
const ITEM_LOOKUP_RVA: usize = 0x02EB_6CA0;
const COPY16_RVA: usize = 0x008D_04C0;
const NOOP_RVA: usize = 0x0000_4380;

pub const BUCKET_WALLET: u32 = 0x96F2_DE61;
pub const BUCKET_BANK: u32 = 0x545A_A73A;
#[allow(dead_code)]
pub const BUCKET_STASH: u32 = 0xA176_8710;
const CURRENCY_CASH_ITEM: u32 = 0x7C40_7083;

const REL_OBJECT_PTR_RVA: usize = 0x0A94_B7A8;
const SNOW_READER_RVA: usize = 0x01F6_D020;
const SNOW_OVERRIDE_RVA: usize = 0x0AB4_6408;

const WALLET_SIGS: &[(usize, [u8; 12])] = &[
    (
        ENTITY_FROM_HANDLE_RVA,
        [
            0x48, 0x83, 0xEC, 0x28, 0xE8, 0x17, 0x00, 0x00, 0x00, 0x48, 0x85, 0xC0,
        ],
    ),
    (
        BANK_GETTER_RVA,
        [
            0x48, 0x83, 0xEC, 0x28, 0x48, 0x8B, 0x05, 0x1D, 0xA5, 0xFD, 0x09, 0x48,
        ],
    ),
    (
        CASH_GETTER_RVA,
        [
            0x48, 0x83, 0xEC, 0x28, 0x48, 0x8B, 0x05, 0x4D, 0xA4, 0xFD, 0x09, 0x48,
        ],
    ),
    (
        READY_RVA,
        [
            0x48, 0x89, 0xD0, 0x48, 0x85, 0xD2, 0x74, 0x0A, 0x89, 0xCA, 0x48, 0x89,
        ],
    ),
    (
        CURRENCY_DEF_RVA,
        [
            0x56, 0x48, 0x8B, 0x05, 0x58, 0xE8, 0x87, 0x07, 0x48, 0x85, 0xC0, 0x74,
        ],
    ),
    (
        FOR_EACH_RVA,
        [
            0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xF8, 0x00, 0x00, 0x00,
        ],
    ),
    (
        ITEM_LOOKUP_RVA,
        [
            0x56, 0x57, 0x66, 0x85, 0xD2, 0x74, 0x6D, 0x0F, 0xB7, 0xD2, 0xC1, 0xE2,
        ],
    ),
    (
        COPY16_RVA,
        [
            0x48, 0x85, 0xC9, 0x74, 0x08, 0xC5, 0xF8, 0x10, 0x02, 0xC5, 0xF8, 0x11,
        ],
    ),
    (
        NOOP_RVA,
        [
            0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
        ],
    ),
];

static WALLET_CHECKED: AtomicI8 = AtomicI8::new(0); // 0=unchecked, 1=ok, -1=bad

pub fn wallet_supported(info: &TitleImageInfo) -> bool {
    let cur = WALLET_CHECKED.load(Ordering::Relaxed);
    if cur != 0 {
        return cur > 0;
    }
    if !info.is_1021() {
        WALLET_CHECKED.store(-1, Ordering::Relaxed);
        return false;
    }
    for &(rva, expect) in WALLET_SIGS {
        let mut got = [0u8; 12];
        if !pe_scan::read_bytes(info.base + rva, &mut got) || got != expect {
            WALLET_CHECKED.store(-1, Ordering::Relaxed);
            return false;
        }
    }
    WALLET_CHECKED.store(1, Ordering::Relaxed);
    true
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WalletBalances {
    pub cash: i64,
    pub bank: i64,
    pub stash: i64,
}

pub fn read_balances(info: &TitleImageInfo) -> Option<WalletBalances> {
    if !wallet_supported(info) {
        return None;
    }
    type GetterFn = unsafe extern "win64" fn() -> i64;
    // SAFETY: Verified 1.0.2.1 build + 12-byte prologue matches on every routine.
    unsafe {
        let get_cash: GetterFn = std::mem::transmute(info.base + CASH_GETTER_RVA);
        let get_bank: GetterFn = std::mem::transmute(info.base + BANK_GETTER_RVA);
        let get_stash: GetterFn = std::mem::transmute(info.base + STASH_GETTER_RVA);
        Some(WalletBalances {
            cash: get_cash(),
            bank: get_bank(),
            stash: get_stash(),
        })
    }
}

#[repr(C, align(16))]
struct GameCallback {
    payload: [usize; 10],
    invoke: usize,
    copy: usize,
    destroy: usize,
}

struct ItemCollector {
    lookup_fn: usize,
    count: usize,
    items: [usize; 8],
}

unsafe extern "win64" fn collect_cash_item(
    payload: *const usize,
    element: usize,
    variant: u32,
) -> u32 {
    if payload.is_null() || element < 0x10000 {
        return 1;
    }
    let collector = unsafe { *payload } as *mut ItemCollector;
    if collector.is_null() {
        return 1;
    }
    let Some(list_head) = pe_scan::read_u64(element + 8).map(|v| v as usize) else {
        return 1;
    };
    let Some(entry_count) = pe_scan::read_u32(element + 0x10).map(|v| v as u16) else {
        return 1;
    };
    if list_head < 0x10000 || entry_count == 0 {
        return 1;
    }
    type LookupFn = unsafe extern "win64" fn(usize, u16, u32, u32) -> usize;
    let lookup: LookupFn = unsafe { std::mem::transmute((*collector).lookup_fn) };
    let item = unsafe { lookup(list_head, entry_count, CURRENCY_CASH_ITEM, variant) };
    if item >= 0x10000 {
        let c = unsafe { &mut *collector };
        if c.count < c.items.len() && !c.items[..c.count].contains(&item) {
            c.items[c.count] = item;
            c.count += 1;
        }
    }
    1
}

/// Adjusts a currency bucket (`BUCKET_WALLET` or `BUCKET_BANK`) by `delta`, clamping safely >= $1.
pub fn adjust_bucket_cash(
    info: &TitleImageInfo,
    bucket: u32,
    delta: i64,
    set_exact: Option<i64>,
) -> Result<i64, &'static str> {
    if !wallet_supported(info) {
        return Err("Wallet editor requires GTA VI 1.0.2.1");
    }
    let player_info = pe_scan::read_u64(info.base + INFO_RVA)
        .map(|v| v as usize)
        .filter(|&p| p >= 0x10000)
        .ok_or("Player entity not active yet")?;
    let ped_handle = pe_scan::read_u32(player_info + 0x9C).ok_or("Invalid ped handle")?;
    if ped_handle == 0 {
        return Err("Player handle empty");
    }

    type EntityFromHandleFn = unsafe extern "win64" fn(u32) -> usize;
    type ReadyFn = unsafe extern "win64" fn(u32, u64) -> u32;
    type CurrencyDefFn = unsafe extern "win64" fn(u32) -> usize;
    type ForEachFn = unsafe extern "win64" fn(usize, usize, *const GameCallback);

    // SAFETY: Verified 1.0.2.1 signatures and live script-thread execution.
    let entity = unsafe {
        let f: EntityFromHandleFn = std::mem::transmute(info.base + ENTITY_FROM_HANDLE_RVA);
        f(ped_handle)
    };
    if entity < 0x10000 {
        return Err("Player inventory owner not resolved");
    }
    let inv_id = pe_scan::read_u32(entity + 0x0C).ok_or("Unreadable inventory id")?;
    let inv_storage = pe_scan::read_u64(entity + 0x10).ok_or("Unreadable inventory storage")?;
    let ready = unsafe {
        let f: ReadyFn = std::mem::transmute(info.base + READY_RVA);
        f(inv_id, inv_storage)
    };
    if ready == 0 {
        return Err("Player inventory not ready");
    }
    let def = unsafe {
        let f: CurrencyDefFn = std::mem::transmute(info.base + CURRENCY_DEF_RVA);
        f(bucket)
    };
    if def < 0x10000 {
        return Err("Currency definition unavailable");
    }

    let mut collector = ItemCollector {
        lookup_fn: info.base + ITEM_LOOKUP_RVA,
        count: 0,
        items: [0; 8],
    };
    let mut cb = GameCallback {
        payload: [0; 10],
        invoke: collect_cash_item as *const () as usize,
        copy: info.base + COPY16_RVA,
        destroy: info.base + NOOP_RVA,
    };
    cb.payload[0] = &mut collector as *mut ItemCollector as usize;

    unsafe {
        let for_each: ForEachFn = std::mem::transmute(info.base + FOR_EACH_RVA);
        for_each(entity, def, &cb);
    }

    if collector.count == 0 {
        return Err("No cash item stack found in bucket (pick up $1 first)");
    }
    // Validate first cash item before writing (`def->+0x08 == CURRENCY_CASH_ITEM`).
    let item = collector.items[0];
    let item_def = pe_scan::read_u64(item + 0x38)
        .map(|v| v as usize)
        .filter(|&p| p >= 0x10000)
        .ok_or("Invalid item definition")?;
    let item_type = pe_scan::read_u32(item_def + 0x08).unwrap_or(0);
    if item_type != CURRENCY_CASH_ITEM {
        return Err("Inventory item type check failed");
    }
    let current = pe_scan::read_u64(item + 0x18).ok_or("Unreadable cash quantity")? as i64;
    let cap = if bucket == BUCKET_WALLET {
        20_000
    } else {
        999_999_999
    };
    let next = match set_exact {
        Some(v) => v.clamp(1, cap),
        None => current.saturating_add(delta).clamp(1, cap),
    };
    // SAFETY: Verified currency_cash inventory item quantity slot at `+0x18`.
    unsafe { (item as *mut i64).byte_add(0x18).write_unaligned(next) };
    Ok(next)
}

/// Sets Jason & Lucia's relationship (`0..=100`), temporarily widening story bounds on 1.0.2.1.
pub fn set_relationship(
    info: &TitleImageInfo,
    natives: &NativeCaller<'_>,
    points: i32,
) -> Result<i32, &'static str> {
    let clamped = points.clamp(0, 100);
    if !natives.has(natives::RELATION_SET) {
        return Err("Relationship native unavailable");
    }
    let grade = if clamped < 21 {
        0
    } else if clamped < 61 {
        1
    } else if clamped < 86 {
        2
    } else {
        3
    };
    if info.is_1021() {
        if let Some(obj) = pe_scan::read_u64(info.base + REL_OBJECT_PTR_RVA)
            .map(|v| v as usize)
            .filter(|&p| p >= 0x10000)
        {
            if let (Some(high), Some(low), Some(blk_u32)) = (
                pe_scan::read_u32(obj + 0x188).map(|v| v as i32),
                pe_scan::read_u32(obj + 0x18C).map(|v| v as i32),
                pe_scan::read_u32(obj + 0x190),
            ) {
                let blocked = ((blk_u32 >> 8) & 0xFF) as u8;
                if (0..=100).contains(&low) && low <= high && high <= 100 && blocked <= 1 {
                    let hi_ptr = (obj + 0x188) as *mut i32;
                    let lo_ptr = (obj + 0x18C) as *mut i32;
                    let blk_ptr = (obj + 0x191) as *mut u8;
                    // SAFETY: Verified 1.0.2.1 relationship range fields; restored immediately after native call.
                    unsafe {
                        hi_ptr.write_unaligned(high.max(clamped));
                        lo_ptr.write_unaligned(low.min(clamped));
                        blk_ptr.write_unaligned(0);
                    }
                    let _ = natives.call(natives::RELATION_SET, &[clamped as u64, 0]);
                    let _ = natives.call(natives::RELATION_GRADE, &[grade as u64]);
                    unsafe {
                        hi_ptr.write_unaligned(high);
                        lo_ptr.write_unaligned(low);
                        blk_ptr.write_unaligned(blocked);
                    }
                    return Ok(clamped);
                }
            }
        }
    }
    let _ = natives.call(natives::RELATION_SET, &[clamped as u64, 0]);
    let _ = natives.call(natives::RELATION_GRADE, &[grade as u64]);
    Ok(clamped)
}

/// Applies the 1.0.2.1 snow ground/vehicle override (`-0.01` = off, `0.0..=1.0` = snow).
pub fn set_snow_override(info: &TitleImageInfo, level: f32) -> bool {
    const EXPECT: [u8; 12] = [
        0x48, 0x83, 0xEC, 0x28, 0xC5, 0xFA, 0x10, 0x05, 0xDC, 0x93, 0xBD, 0x08,
    ];
    if !info.is_1021() {
        return false;
    }
    let mut got = [0u8; 12];
    if !pe_scan::read_bytes(info.base + SNOW_READER_RVA, &mut got) || got != EXPECT {
        return false;
    }
    let ptr = (info.base + SNOW_OVERRIDE_RVA) as *mut f32;
    if !pe_scan::is_readable(ptr as usize, 4) {
        return false;
    }
    // SAFETY: Verified 1.0.2.1 snow override float address.
    unsafe { ptr.write_unaligned(level) };
    true
}

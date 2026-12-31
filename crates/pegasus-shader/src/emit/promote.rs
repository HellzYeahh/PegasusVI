//! Clean-room `64-DW space2` direct promoted root binding analysis & policy
//! (Compiler 3.0 — Pillar 3).
//!
//! Promotes unambiguously static 32-byte-aligned descriptor-table entries from
//! indirect `t252` heap-slot table loads into direct SM 6.6 `space2` bindings:
//! - **Tier-1 Direct Root CBVs** (`b0..b3, space2`, up to 4 per stage):
//!   fixed-offset `s_buffer_load_*` constant buffers with proven `<= 64 KiB`
//!   static extent and zero dynamic-offset reads.
//! - **Tier-2 Compact Texture SRV/UAV Tables** (`t0..tM`, `u0..uU, space2`, up
//!   to 32 combined per stage): non-MSAA sampled/gathered/stored textures with
//!   one consistent `(kind, dxil_shape, comp_ty)` across every access.
//!
//! Strictly excludes:
//! - `half_views`, `root_indexed_views`, `waterfall` loads, dynamic table offsets,
//!   non-32B-aligned table dwords (`dword % 8 != 0`), merged `Phi`/`Select`/
//!   `Fetched`/`Lanes`/`LanePhi` sources, descriptors read as integer data,
//!   raw/structured/typed buffers, `image_get_resinfo` (`getDimensions` RDNA4
//!   isolation), `image_bvh*` (RTAS), `image_atomic_*`, ROVs, globally-coherent
//!   UAVs, MSAA textures, and mixed-kind/mixed-shape entries.
//!
//! Controlled by `PEGASUS_SPACE2` (default ON; `0` disables) and
//! `PEGASUS_BIND_SKIP` (comma-separated 16-hex hashes or `*`; malformed input
//! fails closed to all-off).

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use crate::gfx10::{Fields, NULL, Operand};
use crate::native::{ResourceType, RootType, UsedResource};
use crate::resource::{Address, Role, Site, Source};

use super::lower::{Parts, ReaderIndex};

/// D3D12 register space reserved for Compiler 3.0 direct promoted bindings.
pub const PROMOTED_SPACE: u32 = 2;
/// Maximum Tier-1 direct Root CBVs (`b0..b7, space2`) promoted per compute stage.
pub const MAX_PROMOTED_CBVS: usize = 8;
/// Maximum graphics Direct Iron Root `ByteAddressBuffer` SRVs (`t0..tN, space2`) promoted per stage.
pub const MAX_PROMOTED_GFX_RAW_CBVS: usize = 4;
/// Upper bound of Tier-1 root promoted constant views (`Cbv` or `RawCbvSrv`) on a single stage.
pub const MAX_PROMOTED_ROOT_VIEWS: usize = if MAX_PROMOTED_CBVS >= MAX_PROMOTED_GFX_RAW_CBVS {
    MAX_PROMOTED_CBVS
} else {
    MAX_PROMOTED_GFX_RAW_CBVS
};
/// Maximum Tier-2 compact texture SRV + UAV views (`t*/u*, space2`) promoted per stage.
pub const MAX_PROMOTED_VIEWS: usize = 32;
/// Maximum CBV static byte extent eligible for direct root/table CBV promotion.
pub const MAX_PROMOTED_CBV_BYTES: u32 = 65536;
/// Standard 4-channel float DXIL element annotation (`4` components, `9` = F32).
const ELEMENTS_F32X4: u32 = 0x409;

/// Resource class of a promoted `space2` binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PromotedKind {
    Cbv = 0,
    Srv = 1,
    Uav = 2,
    /// Graphics-stage constant buffer promoted as a direct Root `ByteAddressBuffer` SRV
    /// (`t<reg>, space2`, 4-byte aligned zero-copy fed-heap bind, `rawBufferLoad.f32`).
    RawCbvSrv = 3,
}

/// One statically reflected `space2` binding shared between `pegasus-shader` and `pegasus-gpu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PromotedBinding {
    /// Title root parameter slot of the source `RootType::Table`.
    pub table_slot: u8,
    /// Exact 32-byte-aligned dword offset within the source table (`table_dword % 8 == 0`).
    pub table_dword: u32,
    /// Resource class in [`PROMOTED_SPACE`].
    pub kind: PromotedKind,
    /// Assigned register index in [`PROMOTED_SPACE`] (`b<reg>`, `t<reg>`, or `u<reg>`).
    pub register: u32,
    /// DXIL resource shape (`13` CBV; `1, 2, 4, 5, 6, 7` non-MS texture shapes).
    pub dxil_shape: u32,
    /// DXIL annotation secondary word (`cbv_bytes` for CBVs, `0x409` for float textures).
    pub comp_ty: u32,
    /// For CBVs: `align_up(max_static_end, 16)` in bytes (`0` for textures).
    pub cbv_bytes: u32,
}

impl PromotedBinding {
    /// Returns the expected `(kind_word, secondary_word)` annotation tuple for this binding.
    #[inline]
    pub fn expected_props(&self) -> (u32, u32) {
        match self.kind {
            PromotedKind::Cbv => (13, self.cbv_bytes),
            PromotedKind::Srv => (self.dxil_shape, self.comp_ty),
            PromotedKind::Uav => (self.dxil_shape | 0x1000, self.comp_ty),
            PromotedKind::RawCbvSrv => (11, 0),
        }
    }

    /// Checks whether a lowering handle request `props` matches this promoted binding.
    #[inline]
    pub fn matches_props(&self, props: (u32, u32)) -> bool {
        match self.kind {
            PromotedKind::Cbv => props.0 == 13,
            PromotedKind::Srv => props.0 == self.dxil_shape && props.1 == self.comp_ty,
            PromotedKind::Uav => props.0 == (self.dxil_shape | 0x1000) && props.1 == self.comp_ty,
            PromotedKind::RawCbvSrv => props.0 == 11 && props.1 == 0,
        }
    }
}

impl super::HostShader {
    /// Validate both fresh and cached reflection before allocating plans from its offsets.
    pub fn valid_promotions(&self) -> bool {
        if self.promoted.len() > MAX_PROMOTED_ROOT_VIEWS + MAX_PROMOTED_VIEWS {
            return false;
        }
        for (i, b) in self.promoted.iter().enumerate() {
            let source = (b.table_slot, b.table_dword);
            if b.table_dword % 8 != 0
                || self
                    .root_indexed_views
                    .iter()
                    .any(|v| v.table_slot == b.table_slot)
                || self.half_views.contains(&source)
                || self.promoted[..i]
                    .iter()
                    .any(|p| (p.table_slot, p.table_dword) == source)
            {
                return false;
            }
            let extent =
                (16..=MAX_PROMOTED_CBV_BYTES).contains(&b.cbv_bytes) && b.cbv_bytes % 16 == 0;
            let valid = match b.kind {
                PromotedKind::Cbv => {
                    extent
                        && b.dxil_shape == 13
                        && b.comp_ty == b.cbv_bytes
                        && b.register < MAX_PROMOTED_CBVS as u32
                }
                PromotedKind::RawCbvSrv => {
                    extent
                        && b.dxil_shape == 11
                        && b.comp_ty == 0
                        && b.register < MAX_PROMOTED_GFX_RAW_CBVS as u32
                }
                PromotedKind::Srv | PromotedKind::Uav => {
                    let srv = b.kind == PromotedKind::Srv;
                    let registers =
                        MAX_PROMOTED_VIEWS + if srv { MAX_PROMOTED_GFX_RAW_CBVS } else { 0 };
                    b.cbv_bytes == 0
                        && b.comp_ty == ELEMENTS_F32X4
                        && (matches!(b.dxil_shape, 1 | 2 | 4 | 6 | 7) || (srv && b.dxil_shape == 5))
                        && b.register < registers as u32
                }
            };
            if !valid {
                return false;
            }
        }
        true
    }
}

/// Stage scope enabled for Compiler 3.0–6.0 direct `space2` binding promotion.
///
/// Defaults to [`PromoteScope::ComputeOnly`] (`promote_textures = false`,
/// `graphics_scalar_cbv = false`), keeping Tier-1 direct Root CBVs on compute
/// shaders while avoiding the dual-PSO graphics/compact-table memory and
/// submission overhead (`+2,100`–`+3,900` extra companion PSOs, `+1.1 GiB` RAM,
/// `+3 ms` CPU recording wall).
///
/// Set `PEGASUS_C6_TABLES=1` (or `PEGASUS_SPACE2=all` / `c6-tables`) to opt into
/// [`PromoteScope::All`] with `promote_textures = true` and `graphics_scalar_cbv = true`,
/// or override explicitly with `PEGASUS_SPACE2`: `0`/`off`, `compute-only`,
/// `compute-full`, `direct-iron`, or `all`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromoteScope {
    Off,
    ComputeOnly,
    DirectIron,
    All,
}

/// Immutable process-wide promotion policy resolved from `PEGASUS_SPACE2`,
/// `PEGASUS_BIND_SKIP`, and `PEGASUS_C6_TABLES`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromotePolicy {
    pub enabled: bool,
    pub scope: PromoteScope,
    /// Enables Tier-2 compact texture SRV/UAV descriptor tables (`t*/u*, space2`).
    pub promote_textures: bool,
    /// When `true`, graphics stages (`VS`/`MS`/`PS`) promote static table CBVs as
    /// hardware scalar-cache `PromotedKind::Cbv` (`b#, space2`, demotable into
    /// `PromotedTable` under 64-DW budget pressure) instead of root-only `RawCbvSrv`.
    pub graphics_scalar_cbv: bool,
    pub skip_hashes: HashSet<u64>,
}

/// Unset defaults to compute-only (`false`) to avoid dual-PSO graphics/compact-table
/// bloat until replaced by 1-PSO identity-heap direct tables. Explicit `1`/`on`/`true`
/// opts into all-stage promotion.
pub fn parse_c6_tables(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

/// Returns whether Compiler 6.0 all-stage scalar-cache descriptor promotion is enabled
/// (default `false` / compute-only; set `PEGASUS_C6_TABLES=1` to opt in).
#[inline]
pub fn c6_tables_enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = C6_TABLES_TEST_OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("PEGASUS_C6_TABLES") {
        Ok(value) => parse_c6_tables(Some(&value)),
        Err(std::env::VarError::NotPresent) => parse_c6_tables(None),
        Err(std::env::VarError::NotUnicode(_)) => false,
    })
}

/// Parses the policy with the same default as an unset `PEGASUS_C6_TABLES`.
pub fn parse_promote_policy(space2_raw: Option<&str>, skip_raw: Option<&str>) -> PromotePolicy {
    parse_promote_policy_with_c6(space2_raw, skip_raw, parse_c6_tables(None))
}

/// Parses `PEGASUS_SPACE2`, `PEGASUS_BIND_SKIP`, and `PEGASUS_C6_TABLES` with strict
/// fail-closed validation.
///
/// - `PEGASUS_SPACE2=0` / `off` disables all promotion.
/// - Unset + `c6_tables = false` (`PEGASUS_C6_TABLES=0`) uses `ComputeOnly` Tier-1 CBVs.
/// - Unset + `c6_tables = true` (default) enables Compiler 6.0 All-Stage
///   Scalar-Cache Descriptor Promotion (`PromoteScope::All`, `promote_textures = true`,
///   `graphics_scalar_cbv = true`).
/// - `PEGASUS_SPACE2=compute-only` / `compute` / `1` enables Compute-Only Tier-1 Direct Root CBVs.
/// - `PEGASUS_SPACE2=direct-iron` enables Compute Tier-1 Root CBVs + Graphics Root-Only `RawCbvSrv`.
/// - `PEGASUS_SPACE2=compute-full` enables Compute-Only Tier-1 Root CBVs + Tier-2 compact texture tables.
/// - `PEGASUS_SPACE2=all` / `all-tables` / `c6-tables` enables All-Stage Tier-1 + Tier-2 `space2` promotion.
/// - `PEGASUS_BIND_SKIP=*` disables all promotion; malformed tokens fail closed to `enabled = false`.
pub fn parse_promote_policy_with_c6(
    space2_raw: Option<&str>,
    skip_raw: Option<&str>,
    c6_tables: bool,
) -> PromotePolicy {
    let disabled = || PromotePolicy {
        enabled: false,
        scope: PromoteScope::Off,
        promote_textures: false,
        graphics_scalar_cbv: false,
        skip_hashes: HashSet::new(),
    };
    let (scope, promote_textures, graphics_scalar_cbv) = match space2_raw.map(str::trim) {
        None | Some("") => {
            if c6_tables {
                (PromoteScope::All, true, true)
            } else {
                (PromoteScope::ComputeOnly, false, false)
            }
        }
        Some(raw)
            if raw.eq_ignore_ascii_case("direct-iron")
                || raw.eq_ignore_ascii_case("direct_iron") =>
        {
            (PromoteScope::DirectIron, false, false)
        }
        Some(raw) if raw.eq_ignore_ascii_case("0") || raw.eq_ignore_ascii_case("off") => {
            (PromoteScope::Off, false, false)
        }
        Some(raw)
            if raw.eq_ignore_ascii_case("1")
                || raw.eq_ignore_ascii_case("compute")
                || raw.eq_ignore_ascii_case("compute-only")
                || raw.eq_ignore_ascii_case("compute_only") =>
        {
            (PromoteScope::ComputeOnly, false, false)
        }
        Some(raw) if raw.eq_ignore_ascii_case("compute-full") => {
            (PromoteScope::ComputeOnly, true, false)
        }
        Some(raw)
            if raw.eq_ignore_ascii_case("all")
                || raw.eq_ignore_ascii_case("all-tables")
                || raw.eq_ignore_ascii_case("c6-tables") =>
        {
            (
                PromoteScope::All,
                true,
                c6_tables || !raw.eq_ignore_ascii_case("all"),
            )
        }
        Some(_) => (PromoteScope::Off, false, false),
    };
    if scope == PromoteScope::Off {
        return disabled();
    }
    let Some(skip_text) = skip_raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return PromotePolicy {
            enabled: true,
            scope,
            promote_textures,
            graphics_scalar_cbv,
            skip_hashes: HashSet::new(),
        };
    };
    if skip_text == "*" {
        return disabled();
    }
    let mut skip_hashes = HashSet::new();
    for raw_tok in skip_text.split(',') {
        let tok = raw_tok.trim();
        if tok.len() != 16 || !tok.bytes().all(|b| b.is_ascii_hexdigit()) {
            return disabled();
        }
        let Ok(parsed) = u64::from_str_radix(tok, 16) else {
            return disabled();
        };
        skip_hashes.insert(parsed);
    }
    PromotePolicy {
        enabled: true,
        scope,
        promote_textures,
        graphics_scalar_cbv,
        skip_hashes,
    }
}

/// Process-wide resolved promotion policy.
pub fn policy() -> &'static PromotePolicy {
    static POLICY: OnceLock<PromotePolicy> = OnceLock::new();
    POLICY.get_or_init(|| {
        parse_promote_policy_with_c6(
            crate::env_var("PEGASUS_SPACE2").ok().as_deref(),
            crate::env_var("PEGASUS_BIND_SKIP").ok().as_deref(),
            c6_tables_enabled(),
        )
    })
}

#[cfg(test)]
#[derive(Clone, Copy)]
enum TestPromoteOverride {
    /// Legacy boolean override (`true` => DirectIron `RawCbvSrv` + textures; `false` => Off).
    LegacyBool(bool),
    /// Explicit `(scope, promote_textures, graphics_scalar_cbv)` override.
    Explicit(PromoteScope, bool, bool),
}

thread_local! {
    /// Forces baseline (`space0`/`space1`) translation inside `with_baseline_bindings`.
    static FORCE_BASELINE: Cell<bool> = const { Cell::new(false) };
    #[cfg(test)]
    static PROMOTE_TEST_OVERRIDE: Cell<Option<TestPromoteOverride>> = const { Cell::new(None) };
    #[cfg(test)]
    static C6_TABLES_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Returns `true` when `space2` promotion is allowed on the current thread.
#[inline]
pub(crate) fn active_for_lowering() -> bool {
    if FORCE_BASELINE.with(Cell::get) {
        return false;
    }
    #[cfg(test)]
    if let Some(forced) = PROMOTE_TEST_OVERRIDE.with(Cell::get) {
        return match forced {
            TestPromoteOverride::LegacyBool(on) => on,
            TestPromoteOverride::Explicit(scope, _, _) => scope != PromoteScope::Off,
        };
    }
    policy().enabled
}

/// Returns `true` when graphics-stage (`VS`/`MS`/`PS`) promotion is allowed on the current thread.
#[inline]
fn promote_graphics_for_lowering() -> bool {
    if FORCE_BASELINE.with(Cell::get) {
        return false;
    }
    #[cfg(test)]
    if let Some(forced) = PROMOTE_TEST_OVERRIDE.with(Cell::get) {
        return match forced {
            TestPromoteOverride::LegacyBool(on) => on,
            TestPromoteOverride::Explicit(scope, _, _) => {
                matches!(scope, PromoteScope::DirectIron | PromoteScope::All)
            }
        };
    }
    matches!(policy().scope, PromoteScope::DirectIron | PromoteScope::All)
}

/// Returns `true` when graphics stages promote CBVs as scalar-cache `PromotedKind::Cbv`
/// (`b#, space2`, demotable to `PromotedTable`) rather than root-only `RawCbvSrv`.
#[inline]
fn graphics_scalar_cbv_for_lowering() -> bool {
    if FORCE_BASELINE.with(Cell::get) {
        return false;
    }
    #[cfg(test)]
    if let Some(forced) = PROMOTE_TEST_OVERRIDE.with(Cell::get) {
        return match forced {
            TestPromoteOverride::LegacyBool(_) => false,
            TestPromoteOverride::Explicit(_, _, scalar_cbv) => scalar_cbv,
        };
    }
    policy().graphics_scalar_cbv
}

/// Returns `true` when Tier-2 compact texture SRV/UAV tables are allowed on the current thread.
#[inline]
fn promote_textures_for_lowering() -> bool {
    if FORCE_BASELINE.with(Cell::get) {
        return false;
    }
    #[cfg(test)]
    if let Some(forced) = PROMOTE_TEST_OVERRIDE.with(Cell::get) {
        return match forced {
            TestPromoteOverride::LegacyBool(on) => on,
            TestPromoteOverride::Explicit(_, textures, _) => textures,
        };
    }
    policy().promote_textures
}

/// Runs `f` with `space2` promotion forced OFF (pure baseline `space0`/`space1` output).
pub fn with_baseline_bindings<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            FORCE_BASELINE.with(|flag| flag.set(self.0));
        }
    }
    let prev = FORCE_BASELINE.with(|flag| flag.replace(true));
    let _reset = Reset(prev);
    f()
}

#[cfg(test)]
pub(crate) fn with_promote_override<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<TestPromoteOverride>);
    impl Drop for Reset {
        fn drop(&mut self) {
            PROMOTE_TEST_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let prev = PROMOTE_TEST_OVERRIDE
        .with(|slot| slot.replace(Some(TestPromoteOverride::LegacyBool(enabled))));
    let _reset = Reset(prev);
    f()
}

#[cfg(test)]
pub(crate) fn with_promote_mode<R>(
    scope: PromoteScope,
    promote_textures: bool,
    graphics_scalar_cbv: bool,
    f: impl FnOnce() -> R,
) -> R {
    struct Reset(Option<TestPromoteOverride>);
    impl Drop for Reset {
        fn drop(&mut self) {
            PROMOTE_TEST_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let prev = PROMOTE_TEST_OVERRIDE.with(|slot| {
        slot.replace(Some(TestPromoteOverride::Explicit(
            scope,
            promote_textures,
            graphics_scalar_cbv,
        )))
    });
    let _reset = Reset(prev);
    f()
}

#[cfg(test)]
pub(crate) fn with_c6_tables<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            C6_TABLES_TEST_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let prev = C6_TABLES_TEST_OVERRIDE.with(|slot| slot.replace(Some(enabled)));
    let _reset = Reset(prev);
    f()
}

/// Checks whether `space2` promotion is permitted for `(stage, orig_hash, effective_hash)`.
pub fn promote_enabled_for_stage(stage: &str, orig_hash: &str, effective_hash: &str) -> bool {
    if !["compute", "vertex", "mesh", "pixel"]
        .iter()
        .any(|name| stage.eq_ignore_ascii_case(name))
    {
        return false;
    }
    let pol = policy();
    match pol.scope {
        PromoteScope::Off => return false,
        PromoteScope::ComputeOnly if !stage.eq_ignore_ascii_case("compute") => return false,
        PromoteScope::ComputeOnly | PromoteScope::DirectIron | PromoteScope::All => {}
    }
    promote_enabled_for_hash(orig_hash, effective_hash)
}

/// Checks whether `space2` promotion is permitted for a shader with `(orig_hash, effective_hash)`.
pub fn promote_enabled_for_hash(orig_hash: &str, effective_hash: &str) -> bool {
    let pol = policy();
    if !pol.enabled {
        return false;
    }
    if pol.skip_hashes.is_empty() {
        return true;
    }
    let matches_skip = |hex: &str| {
        let trimmed = hex.trim();
        trimmed.len() == 16
            && u64::from_str_radix(trimmed, 16).is_ok_and(|val| pol.skip_hashes.contains(&val))
    };
    !matches_skip(orig_hash) && !matches_skip(effective_hash)
}

/// Computes total D3D12 root-signature DWORD cost for a multi-stage lineup:
/// `base_dw + sum_s (2 * root_cbvs_s + [table_views_s > 0])`.
#[inline]
pub fn root_signature_dwords(base_dw: u32, stages: &[(u32, u32)]) -> u32 {
    let extra: u32 = stages
        .iter()
        .map(|&(root_cbvs, table_views)| {
            root_cbvs
                .saturating_mul(2)
                .saturating_add(u32::from(table_views > 0))
        })
        .fold(0u32, u32::saturating_add);
    base_dw.saturating_add(extra)
}

/// Pre-lowering promotion plan mapping `(table_slot, table_dword)` to its [`PromotedBinding`].
#[derive(Debug, Default, Clone)]
pub(crate) struct PromotionPlan {
    by_entry: HashMap<(u8, u32), PromotedBinding>,
}

impl PromotionPlan {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.by_entry.is_empty()
    }

    #[inline]
    pub(crate) fn get(&self, table_slot: u8, table_dword: u32) -> Option<PromotedBinding> {
        self.by_entry.get(&(table_slot, table_dword)).copied()
    }
}

/// Resolves the fixed `(table_slot, table_dword)` of a single `Source::Loaded`, returning
/// `None` if not a static 32B-aligned table entry.
fn fixed_table_entry<S: std::hash::BuildHasher>(
    x: &Parts<'_>,
    scalar: &HashMap<Site, Address, S>,
    load: &Site,
    first: u8,
) -> Option<(u8, u32)> {
    if x.res.waterfall.loads.contains(load) {
        return None;
    }
    let addr = scalar.get(load)?;
    if addr.dynamic.is_some() {
        return None;
    }
    let rp = x.native.layout.get(addr.param)?;
    if rp.root != RootType::Table {
        return None;
    }
    if addr.offset % 4 != 0 {
        return None;
    }
    let dword = (addr.offset / 4) + u32::from(first);
    if dword % 8 != 0 {
        return None;
    }
    Some((rp.slot, dword))
}

/// Looks up the `UsedResource` covering `(table_slot, table_dword)` in `native.used`.
fn used_entry_at<'a>(
    x: &'a Parts<'_>,
    table_slot: u8,
    table_dword: u32,
) -> Option<&'a UsedResource> {
    x.native
        .used
        .iter()
        .filter(|u| {
            u.root == RootType::Table
                && u.slot == table_slot
                && u.table_offset_dwords <= table_dword
        })
        .max_by_key(|u| u.table_offset_dwords)
}

/// Checks if a descriptor scalar load's written dwords are ever consumed as ordinary numbers
/// (i.e. anything other than a tracked descriptor operand).
fn load_dwords_read_as_numbers(x: &Parts<'_>, readers: &ReaderIndex, load: Site) -> bool {
    let inst = &x.p.blocks[load.0].insts[load.1];
    let as_desc = readers.taken.get(&load);
    let mut seen: HashSet<crate::ir::Value> = HashSet::new();
    let mut work: Vec<crate::ir::Value> = inst.writes.iter().map(|&(_, v)| v).collect();
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(phis) = readers.phis.get(&v) {
            work.extend(phis.iter().copied());
        }
        if let Some(sites) = readers.insts.get(&v) {
            for &use_site in sites {
                if !as_desc.is_some_and(|set| set.contains(&use_site)) {
                    return true;
                }
            }
        }
    }
    false
}

/// Analyzes a stage's descriptor table accesses and selects up to [`MAX_PROMOTED_CBVS`]
/// Tier-1 Root CBVs and up to [`MAX_PROMOTED_VIEWS`] Tier-2 compact texture SRVs/UAVs.
pub(super) fn analyze_promotions<S: std::hash::BuildHasher>(
    x: &Parts<'_>,
    scalar: &HashMap<Site, Address, S>,
    half_entries: &HashSet<(u8, u32)>,
    readers: &ReaderIndex,
    ordered_views: bool,
) -> PromotionPlan {
    if !active_for_lowering() {
        return PromotionPlan::default();
    }
    use crate::native::HwStage;
    let is_compute = match x.native.stage {
        HwStage::Cs => true,
        HwStage::Vs | HwStage::Ms | HwStage::Ps if promote_graphics_for_lowering() => false,
        _ => return PromotionPlan::default(),
    };
    let cbv_kind = if is_compute || graphics_scalar_cbv_for_lowering() {
        PromotedKind::Cbv
    } else {
        PromotedKind::RawCbvSrv
    };
    let cbv_shape = if cbv_kind == PromotedKind::Cbv {
        13u32
    } else {
        11u32
    };

    // Any table slot targeted by `root_indexed_views` is excluded wholesale.
    let mut excluded_tables: HashSet<u8> = HashSet::new();
    for riv in &x.res.root_indexed_views {
        excluded_tables.insert(riv.table_slot);
    }

    let mut excluded: HashSet<(u8, u32)> = HashSet::new();
    let exclude_all_leaves = |src: &Source, excl: &mut HashSet<(u8, u32)>| {
        for leaf in src.leaves() {
            if let Source::Loaded { load, first } | Source::Fetched { load, first } = leaf
                && let Some(addr) = scalar.get(load)
                && let Some(rp) = x.native.layout.get(addr.param)
                && rp.root == RootType::Table
            {
                let dw = (addr.offset / 4) + u32::from(*first);
                excl.insert((rp.slot, dw & !7));
            }
        }
    };

    #[derive(Clone, Copy)]
    struct Cand {
        kind: PromotedKind,
        dxil_shape: u32,
        comp_ty: u32,
        max_end: u32,
        uses: u32,
    }
    let mut cands: HashMap<(u8, u32), Cand> = HashMap::new();

    for desc in &x.res.descriptors {
        // Samplers and merged/non-static sources disqualify every table entry they touch.
        let Source::Loaded { load, first } = &desc.source else {
            exclude_all_leaves(&desc.source, &mut excluded);
            continue;
        };
        let Some((slot, dword)) = fixed_table_entry(x, scalar, load, *first) else {
            exclude_all_leaves(&desc.source, &mut excluded);
            continue;
        };
        let key = (slot, dword);
        if desc.role == Role::Sampler
            || excluded_tables.contains(&slot)
            || half_entries.contains(&(slot, dword / 8))
            || load_dwords_read_as_numbers(x, readers, *load)
        {
            excluded.insert(key);
            continue;
        }

        let inst = &x.p.blocks[desc.site.0].insts[desc.site.1];
        let name = inst.name();
        match &inst.fields {
            Fields::Smem {
                offset, soffset, ..
            } => {
                // Only fixed-offset `s_buffer_load_*` on a `ResourceType::Cbv` table entry.
                let is_cbv =
                    used_entry_at(x, slot, dword).is_some_and(|u| u.kind == ResourceType::Cbv);
                let count = match name {
                    "s_buffer_load_dword" => Some(1u32),
                    "s_buffer_load_dwordx2" => Some(2),
                    "s_buffer_load_dwordx4" => Some(4),
                    "s_buffer_load_dwordx8" => Some(8),
                    "s_buffer_load_dwordx16" => Some(16),
                    _ => None,
                };
                let is_static = matches!(soffset, Operand::Scalar { code, .. } if *code == NULL)
                    && *offset >= 0
                    && (*offset % 4 == 0);
                let Some(n_dw) = count.filter(|_| is_cbv && is_static) else {
                    excluded.insert(key);
                    continue;
                };
                let end = (*offset as u32).saturating_add(n_dw.saturating_mul(4));
                if end == 0 || end.next_multiple_of(16) > MAX_PROMOTED_CBV_BYTES {
                    excluded.insert(key);
                    continue;
                }
                match cands.get_mut(&key) {
                    Some(c) if c.kind == cbv_kind => {
                        c.max_end = c.max_end.max(end);
                        c.uses = c.uses.saturating_add(1);
                    }
                    Some(_) => {
                        excluded.insert(key);
                    }
                    None => {
                        cands.insert(
                            key,
                            Cand {
                                kind: cbv_kind,
                                dxil_shape: cbv_shape,
                                comp_ty: 0,
                                max_end: end,
                                uses: 1,
                            },
                        );
                    }
                }
            }
            Fields::Image {
                dim,
                d16,
                tfe,
                lwe,
                dmask,
                cache,
                ..
            } => {
                // Strictly exclude `getDimensions` (`image_get_resinfo`), BVH/RTAS, atomics,
                // `image_load*` (float-vs-int texel ambiguity), d16/tfe/lwe, MSAA dims, and glc.
                if *d16 || *tfe || *lwe || cache.glc {
                    excluded.insert(key);
                    continue;
                }
                let is_store = name == "image_store" && *dmask == 0xF;
                let is_sample_or_gather =
                    name.starts_with("image_sample") || name.starts_with("image_gather4");
                if !is_store && !is_sample_or_gather {
                    excluded.insert(key);
                    continue;
                }
                let dxil_shape = match *dim {
                    0 => 1,                        // Texture1D
                    1 => 2,                        // Texture2D
                    2 => 4,                        // Texture3D
                    3 if is_sample_or_gather => 5, // TextureCube
                    4 => 6,                        // Texture1DArray
                    5 => 7,                        // Texture2DArray
                    _ => {
                        excluded.insert(key);
                        continue;
                    }
                };
                let used_entry = used_entry_at(x, slot, dword);
                // Strictly exclude aliased/mixed-kind slots declared as CBV or Sampler.
                if used_entry
                    .is_some_and(|u| matches!(u.kind, ResourceType::Cbv | ResourceType::Sampler))
                {
                    excluded.insert(key);
                    continue;
                }
                let used_is_uav = used_entry.is_some_and(|u| u.kind == ResourceType::Uav);
                let is_uav = is_store || used_is_uav;
                if is_uav && (!is_store || ordered_views) {
                    // Never sample a UAV, and keep ROV UAVs on the ordered heap path.
                    excluded.insert(key);
                    continue;
                }
                let pkind = if is_uav {
                    PromotedKind::Uav
                } else {
                    PromotedKind::Srv
                };
                match cands.get_mut(&key) {
                    Some(c)
                        if c.kind == pkind
                            && c.dxil_shape == dxil_shape
                            && c.comp_ty == ELEMENTS_F32X4 =>
                    {
                        c.uses = c.uses.saturating_add(1);
                    }
                    Some(_) => {
                        excluded.insert(key);
                    }
                    None => {
                        cands.insert(
                            key,
                            Cand {
                                kind: pkind,
                                dxil_shape,
                                comp_ty: ELEMENTS_F32X4,
                                max_end: 0,
                                uses: 1,
                            },
                        );
                    }
                }
            }
            // Buffer/Flat/other descriptor uses disqualify this table entry from space2 promotion.
            _ => {
                excluded.insert(key);
            }
        }
    }

    let allow_textures = promote_textures_for_lowering();
    let mut cbv_cands: Vec<((u8, u32), Cand)> = Vec::new();
    let mut view_cands: Vec<((u8, u32), Cand)> = Vec::new();
    for (key, cand) in cands {
        if excluded.contains(&key) {
            continue;
        }
        match cand.kind {
            PromotedKind::Cbv | PromotedKind::RawCbvSrv => cbv_cands.push((key, cand)),
            PromotedKind::Srv | PromotedKind::Uav if allow_textures => {
                view_cands.push((key, cand));
            }
            PromotedKind::Srv | PromotedKind::Uav => {}
        }
    }

    // Deterministic priority: highest static access count first, then `(table_slot, table_dword)`.
    let rank = |a: &((u8, u32), Cand), b: &((u8, u32), Cand)| {
        b.1.uses.cmp(&a.1.uses).then_with(|| a.0.cmp(&b.0))
    };
    let cbv_cap = if is_compute {
        if super::p24_opt() & super::P24_CS_CBVS_8 != 0 {
            MAX_PROMOTED_CBVS
        } else {
            4
        }
    } else {
        MAX_PROMOTED_GFX_RAW_CBVS
    };
    cbv_cands.sort_by(rank);
    cbv_cands.truncate(cbv_cap);
    // Assign registers in stable table order so shader/host register numbering is deterministic.
    cbv_cands.sort_by_key(|&(key, _)| key);

    view_cands.sort_by(rank);
    view_cands.truncate(MAX_PROMOTED_VIEWS);
    view_cands.sort_by_key(|&(key, cand)| (cand.kind, key));

    let mut by_entry = HashMap::with_capacity(cbv_cands.len() + view_cands.len());
    let mut raw_cbv_srv_count = 0u32;
    for (idx, ((table_slot, table_dword), cand)) in cbv_cands.into_iter().enumerate() {
        let cbv_bytes = cand.max_end.next_multiple_of(16);
        let (dxil_shape, comp_ty) = match cand.kind {
            PromotedKind::Cbv => (13, cbv_bytes),
            PromotedKind::RawCbvSrv => {
                raw_cbv_srv_count += 1;
                (11, 0)
            }
            PromotedKind::Srv | PromotedKind::Uav => unreachable!(),
        };
        by_entry.insert(
            (table_slot, table_dword),
            PromotedBinding {
                table_slot,
                table_dword,
                kind: cand.kind,
                register: idx as u32,
                dxil_shape,
                comp_ty,
                cbv_bytes,
            },
        );
    }

    // Keep Tier-2 texture SRV registers strictly disjoint from `RawCbvSrv` (`t<reg>, space2`).
    let mut next_srv = raw_cbv_srv_count;
    let mut next_uav = 0u32;
    for ((table_slot, table_dword), cand) in view_cands {
        let register = match cand.kind {
            PromotedKind::Srv => {
                let r = next_srv;
                next_srv += 1;
                r
            }
            PromotedKind::Uav => {
                let r = next_uav;
                next_uav += 1;
                r
            }
            PromotedKind::Cbv | PromotedKind::RawCbvSrv => unreachable!(),
        };
        by_entry.insert(
            (table_slot, table_dword),
            PromotedBinding {
                table_slot,
                table_dword,
                kind: cand.kind,
                register,
                dxil_shape: cand.dxil_shape,
                comp_ty: cand.comp_ty,
                cbv_bytes: 0,
            },
        );
    }

    PromotionPlan { by_entry }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_parses_defaults_disable_wildcard_hashes_and_fails_closed_on_malformed() {
        let def = parse_promote_policy(None, None);
        assert!(
            def.enabled
                && def.scope == PromoteScope::ComputeOnly
                && !def.promote_textures
                && !def.graphics_scalar_cbv
                && def.skip_hashes.is_empty()
        );
        let opt_out = parse_promote_policy_with_c6(None, None, false);
        assert!(opt_out.enabled && opt_out.scope == PromoteScope::ComputeOnly);
        assert!(!opt_out.promote_textures && !opt_out.graphics_scalar_cbv);

        let c6_on = parse_promote_policy_with_c6(None, None, true);
        assert!(
            c6_on.enabled
                && c6_on.scope == PromoteScope::All
                && c6_on.promote_textures
                && c6_on.graphics_scalar_cbv
                && c6_on.skip_hashes.is_empty()
        );
        assert!(!parse_c6_tables(None));
        assert!(!parse_c6_tables(Some("")));
        assert!(parse_c6_tables(Some("1")));
        assert!(parse_c6_tables(Some("on")));
        assert!(parse_c6_tables(Some("true")));
        assert!(!parse_c6_tables(Some("0")));
        assert!(!parse_c6_tables(Some("off")));
        assert!(!parse_c6_tables(Some("false")));
        assert!(!parse_c6_tables(Some("bogus")));
        assert!(!with_c6_tables(false, c6_tables_enabled));
        assert!(with_c6_tables(true, c6_tables_enabled));

        let direct = parse_promote_policy(Some("direct-iron"), None);
        assert!(
            direct.enabled
                && direct.scope == PromoteScope::DirectIron
                && !direct.promote_textures
                && !direct.graphics_scalar_cbv
        );

        let compute = parse_promote_policy(Some("compute-only"), None);
        assert!(
            compute.enabled
                && compute.scope == PromoteScope::ComputeOnly
                && !compute.promote_textures
                && !compute.graphics_scalar_cbv
        );

        let compute_legacy = parse_promote_policy(Some("compute"), None);
        assert!(
            compute_legacy.enabled
                && compute_legacy.scope == PromoteScope::ComputeOnly
                && !compute_legacy.promote_textures
        );

        let compute_full = parse_promote_policy(Some("compute-full"), None);
        assert!(
            compute_full.enabled
                && compute_full.scope == PromoteScope::ComputeOnly
                && compute_full.promote_textures
                && !compute_full.graphics_scalar_cbv
        );

        let all = parse_promote_policy_with_c6(Some("all"), None, false);
        assert!(
            all.enabled
                && all.scope == PromoteScope::All
                && all.promote_textures
                && !all.graphics_scalar_cbv
        );

        let all_c6 = parse_promote_policy_with_c6(Some("all"), None, true);
        assert!(
            all_c6.enabled
                && all_c6.scope == PromoteScope::All
                && all_c6.promote_textures
                && all_c6.graphics_scalar_cbv
        );

        let c6_tables_mode = parse_promote_policy(Some("c6-tables"), None);
        assert!(
            c6_tables_mode.enabled
                && c6_tables_mode.scope == PromoteScope::All
                && c6_tables_mode.promote_textures
                && c6_tables_mode.graphics_scalar_cbv
        );

        let off = parse_promote_policy(Some("0"), None);
        assert!(!off.enabled && off.scope == PromoteScope::Off);

        let off_word = parse_promote_policy(Some("off"), None);
        assert!(!off_word.enabled && off_word.scope == PromoteScope::Off);

        let bad_mode = parse_promote_policy(Some("bogus"), None);
        assert!(!bad_mode.enabled && bad_mode.scope == PromoteScope::Off);

        let star = parse_promote_policy(None, Some(" * "));
        assert!(!star.enabled && star.scope == PromoteScope::Off);

        let list = parse_promote_policy(Some("1"), Some("0123456789ABCDEF, fedcba9876543210"));
        assert!(list.enabled && list.scope == PromoteScope::ComputeOnly);
        assert!(list.skip_hashes.contains(&0x0123_4567_89AB_CDEF));
        assert!(list.skip_hashes.contains(&0xFEDC_BA98_7654_3210));
        assert_eq!(list.skip_hashes.len(), 2);

        // Malformed inputs MUST fail closed to all-off.
        assert!(!parse_promote_policy(None, Some("short")).enabled);
        assert!(!parse_promote_policy(None, Some("0123456789abcdeg")).enabled);
        assert!(!parse_promote_policy(None, Some("0123456789abcdef,")).enabled);
    }

    #[test]
    fn d47_space2_unknown_stages_never_enter_the_promoted_cache_namespace() {
        for stage in ["", "hull", "geometry", "domain", "amplification", "invalid"] {
            assert!(!promote_enabled_for_stage(stage, "", ""), "{stage}");
        }
    }

    #[test]
    fn root_signature_dwords_matches_exact_budget_formula() {
        // B=56, VS(2 root CBVs, 1 table) + PS(2 root CBVs, 1 table) = 56 + 5 + 5 = 66 DW (over!).
        assert_eq!(root_signature_dwords(56, &[(2, 4), (2, 4)]), 66);
        // Demoting PS b1 into PS's existing table leaves VS(2,4) + PS(1,5) = 56 + 5 + 3 = 64 DW!
        assert_eq!(root_signature_dwords(56, &[(2, 4), (1, 5)]), 64);
        // Pure baseline: 0 extra DW.
        assert_eq!(root_signature_dwords(48, &[(0, 0), (0, 0)]), 48);
        // Compute with 8 promoted Tier-1 CBVs (Pass 24B): 48 + 16 = 64 DW.
        assert_eq!(MAX_PROMOTED_CBVS, 8);
        assert_eq!(MAX_PROMOTED_GFX_RAW_CBVS, 4);
        assert_eq!(MAX_PROMOTED_ROOT_VIEWS, 8);
        assert_eq!(root_signature_dwords(48, &[(8, 0)]), 64);
    }
}

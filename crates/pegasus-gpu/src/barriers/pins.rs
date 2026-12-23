//! Pins of the translation tables and the global-barrier decisions, taken
//! from the code before the rewrite. Each test feeds a wide, fixed set of
//! inputs through one function and folds every answer into a 64-bit FNV-1a
//! digest; the expected digests were read from the earlier code, so any
//! answer that changes for any input in the set fails the test.
//!
//! The tests reach the module only through [`api`]: the inputs the title
//! hands over are built at the byte offsets of the D3D12 structures, and the
//! barriers the module makes are read back through the D3D12 structures, so
//! the ABI is pinned as well as the values.

/// FNV-1a over the answers, one `u32` at a time.
struct Digest(u64);

impl Digest {
    fn new() -> Self {
        Digest(0xcbf2_9ce4_8422_2325)
    }
    fn put(&mut self, value: u32) {
        for byte in value.to_le_bytes() {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn flag(&mut self, value: bool) {
        self.put(u32::from(value));
    }
    fn global(&mut self, g: &api::G) {
        g.sync.iter().chain(&g.access).for_each(|&v| self.put(v));
    }
    fn texture(&mut self, t: &api::Tex) {
        t.sync
            .iter()
            .chain(&t.access)
            .chain(&t.layout)
            .chain(&t.sub)
            .for_each(|&v| self.put(v));
        self.put(t.flags);
        self.put(t.resource as u32);
    }
}

/// A small xorshift generator, so the sample is the same on every run.
struct Dice(u64);

impl Dice {
    fn roll(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
}

/// The only place the tests touch the module's own names: a rewrite that
/// renames them changes this module and nothing else.
mod api {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_GLOBAL_BARRIER, D3D12_TEXTURE_BARRIER, ID3D12Resource,
    };
    use windows::core::Interface;

    /// A global barrier: syncs and accesses, before and after.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) struct G {
        pub(super) sync: [u32; 2],
        pub(super) access: [u32; 2],
    }

    /// A texture barrier, as plain values.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) struct Tex {
        pub(super) sync: [u32; 2],
        pub(super) access: [u32; 2],
        pub(super) layout: [u32; 2],
        pub(super) resource: usize,
        pub(super) sub: [u32; 6],
        pub(super) flags: u32,
    }

    /// `D3D12_TEXTURE_BARRIER` written out field by field, at its offsets.
    #[repr(C)]
    struct TextureWords {
        sync_before: u32,
        sync_after: u32,
        access_before: u32,
        access_after: u32,
        layout_before: u32,
        layout_after: u32,
        pointer: usize,
        range: [u32; 6],
        flags: u32,
    }

    /// The `D3D12_BARRIER_GROUP` a title call hands over.
    #[repr(C)]
    pub(super) struct TitleGroup {
        pub(super) kind: u32,
        pub(super) count: u32,
        pub(super) records: *const u8,
    }

    /// The `D3D12_BUFFER_BARRIER` of a title group.
    #[repr(C)]
    pub(super) struct TitleBuffer {
        pub(super) sync_before: u32,
        pub(super) sync_after: u32,
        pub(super) access_before: u32,
        pub(super) access_after: u32,
        pub(super) resource: usize,
        pub(super) offset: u64,
        pub(super) size: u64,
    }

    /// The `D3D12_TEXTURE_BARRIER` of a title group.
    #[repr(C)]
    pub(super) struct TitleTexture {
        pub(super) sync_before: u32,
        pub(super) sync_after: u32,
        pub(super) access_before: u32,
        pub(super) access_after: u32,
        pub(super) layout_before: u32,
        pub(super) layout_after: u32,
        pub(super) resource: usize,
        pub(super) range: [u32; 6],
        pub(super) flags: u32,
        pub(super) pad: u32,
    }

    const _: () = assert!(size_of::<TitleGroup>() == 16);
    const _: () = assert!(size_of::<TitleBuffer>() == 40);
    const _: () = assert!(size_of::<TitleTexture>() == 64);
    const _: () = assert!(size_of::<TextureWords>() == size_of::<D3D12_TEXTURE_BARRIER>());

    pub(super) const GROUP_TEXTURE: u32 = 1;
    pub(super) const GROUP_BUFFER: u32 = 2;
    pub(super) const MOST_GROUPS: u32 = 256;
    pub(super) const WHOLE: [u32; 6] = [u32::MAX, 0, 0, 0, 0, 0];

    fn to_global(g: G) -> super::super::GlobalBarrier {
        let d3d = D3D12_GLOBAL_BARRIER {
            SyncBefore: windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_SYNC(g.sync[0] as i32),
            SyncAfter: windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_SYNC(g.sync[1] as i32),
            AccessBefore: windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_ACCESS(
                g.access[0] as i32,
            ),
            AccessAfter: windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_ACCESS(
                g.access[1] as i32,
            ),
        };
        // SAFETY: the module's global barrier has D3D12_GLOBAL_BARRIER's layout.
        unsafe { std::mem::transmute(d3d) }
    }

    fn from_global(g: &super::super::GlobalBarrier) -> G {
        // SAFETY: as in `to_global`.
        let d3d = unsafe { &*std::ptr::from_ref(g).cast::<D3D12_GLOBAL_BARRIER>() };
        G {
            sync: [d3d.SyncBefore.0 as u32, d3d.SyncAfter.0 as u32],
            access: [d3d.AccessBefore.0 as u32, d3d.AccessAfter.0 as u32],
        }
    }

    fn to_texture(t: Tex) -> super::super::TextureBarrier {
        let words = TextureWords {
            sync_before: t.sync[0],
            sync_after: t.sync[1],
            access_before: t.access[0],
            access_after: t.access[1],
            layout_before: t.layout[0],
            layout_after: t.layout[1],
            pointer: t.resource,
            range: t.sub,
            flags: t.flags,
        };
        // SAFETY: the module's texture barrier has D3D12_TEXTURE_BARRIER's layout.
        unsafe { std::mem::transmute(words) }
    }

    fn from_texture(t: &super::super::TextureBarrier) -> Tex {
        // SAFETY: as in `to_texture`; the resource is only read as a pointer.
        let d3d = unsafe { &*std::ptr::from_ref(t).cast::<D3D12_TEXTURE_BARRIER>() };
        let r = &d3d.Subresources;
        Tex {
            sync: [d3d.SyncBefore.0 as u32, d3d.SyncAfter.0 as u32],
            access: [d3d.AccessBefore.0 as u32, d3d.AccessAfter.0 as u32],
            layout: [d3d.LayoutBefore.0 as u32, d3d.LayoutAfter.0 as u32],
            resource: d3d.pResource.as_ref().map_or(0, |p| p.as_raw() as usize),
            sub: [
                r.IndexOrFirstMipLevel,
                r.NumMipLevels,
                r.FirstArraySlice,
                r.NumArraySlices,
                r.FirstPlane,
                r.NumPlanes,
            ],
            flags: d3d.Flags.0 as u32,
        }
    }

    pub(super) fn side(layout: u32, access: u32, sync: u32, depth: bool) -> (u32, u32, u32) {
        super::super::tables::side(layout, access, sync, depth)
    }
    pub(super) fn made_in(layout: u32, depth: bool) -> u32 {
        super::super::tables::made_in(layout, depth)
    }
    pub(super) fn state_layout(state: u32) -> u32 {
        super::super::tables::state_layout(state)
    }
    pub(super) fn holds(layout: u32, access: u32) -> bool {
        super::super::tables::holds(layout, access)
    }
    pub(super) fn written_layout(layout: u32) -> bool {
        super::super::tables::written_layout(layout)
    }
    pub(super) fn sanitize_layout(layout: u32) -> u32 {
        super::super::tables::compute_layout(layout)
    }
    pub(super) fn sanitize_sync(sync: u32, access: u32) -> u32 {
        super::super::tables::compute_sync(sync, access)
    }
    pub(super) fn sanitize_access(sync: u32, access: u32, texture: bool) -> u32 {
        super::super::tables::compute_access(sync, access, texture)
    }
    pub(super) fn sanitize_texture(t: Tex) -> Tex {
        from_texture(&to_texture(t).for_compute())
    }
    pub(super) fn sanitize_global(g: G) -> G {
        from_global(&to_global(g).for_compute())
    }
    pub(super) fn orders_indirect(g: G) -> bool {
        to_global(g).feeds_indirect()
    }
    pub(super) fn global_takes(g: G) -> bool {
        to_global(g).d3d12_takes()
    }
    pub(super) fn known(g: G) -> bool {
        to_global(g).is_titles()
    }
    pub(super) fn full() -> G {
        from_global(&super::super::FULL)
    }

    /// The waits of the layer's own, in a fixed order.
    pub(super) fn waits() -> Vec<super::super::OwnWait> {
        use super::super::OwnWait;
        vec![
            OwnWait::AfterClamp,
            OwnWait::AheadOfCopy,
            OwnWait::BetweenCopies,
            OwnWait::BehindCopy,
        ]
    }
    pub(super) fn wait_global(wait: super::super::OwnWait, compute: bool) -> G {
        from_global(&wait.global_for(compute))
    }
    #[cfg(feature = "diagnostics")]
    pub(super) fn dump_wait() -> super::super::OwnWait {
        super::super::OwnWait::AheadOfDump
    }

    pub(super) fn coalesce(globals: &[G]) -> Vec<G> {
        let mut read = super::super::title::Translation {
            globals: globals.iter().map(|&g| to_global(g)).collect(),
            ..Default::default()
        };
        read.coalesce();
        read.globals.iter().map(from_global).collect()
    }

    /// What a title call reads as, before and after coalescing.
    pub(super) struct Outcome {
        pub(super) orders_indirect: bool,
        pub(super) dropped: [u32; 2],
        pub(super) widened: u32,
        pub(super) any_access: u32,
        pub(super) refused: u32,
        pub(super) kept: Vec<G>,
        pub(super) coalesced: Vec<G>,
    }

    /// Scratch reused from call to call, as the module reuses its own.
    #[derive(Default)]
    pub(super) struct Scratch(super::super::title::Translation);

    /// A title call read, widened and given host access, as `title_groups`
    /// does before it records; then coalesced.
    pub(super) fn read_call(
        count: u32,
        groups: *const u8,
        compute: bool,
        scratch: &mut Scratch,
    ) -> Outcome {
        let call = &mut scratch.0;
        super::super::title::read(count, groups, call, compute);
        call.widen();
        call.fit_globals();
        let kept = call.globals.iter().map(from_global).collect();
        let (orders_indirect, dropped, widened, any_access, refused) = (
            call.orders_indirect,
            call.skipped,
            call.widened,
            call.any_access,
            call.refused,
        );
        call.coalesce();
        Outcome {
            orders_indirect,
            dropped,
            widened,
            any_access,
            refused,
            kept,
            coalesced: call.globals.iter().map(from_global).collect(),
        }
    }

    /// A stand-in texture whose pointer is only read back, never released.
    pub(super) fn stand_in(at: usize) -> std::mem::ManuallyDrop<ID3D12Resource> {
        // SAFETY: the object is never called; ManuallyDrop keeps it from
        // being released.
        std::mem::ManuallyDrop::new(unsafe { ID3D12Resource::from_raw(at as *mut _) })
    }
    pub(super) fn around_for(
        texture: &ID3D12Resource,
        range: [u32; 6],
        layout: u32,
        access: u32,
        compute: bool,
    ) -> [Tex; 2] {
        super::super::around_for(texture, range, layout, access, compute).map(|t| from_texture(&t))
    }
    pub(super) fn around(
        texture: &ID3D12Resource,
        range: [u32; 6],
        layout: u32,
        access: u32,
    ) -> [Tex; 2] {
        super::super::around(texture, range, layout, access).map(|t| from_texture(&t))
    }

    pub(super) fn named_by_debug_layer(resource: usize) {
        super::super::named_by_debug_layer(resource);
    }
    /// A barrier of `resource` passed through the debug hook as the title's.
    pub(super) fn note_title_barrier(resource: usize) {
        let barrier = to_texture(Tex {
            sync: [1, 1],
            access: [0, 0],
            layout: [0, 1],
            resource,
            sub: super::super::WHOLE,
            flags: 0,
        });
        super::super::named::note("title", &barrier, None, 0);
    }
    /// The textures the hook names now, each with its notes so far.
    pub(super) fn named() -> Vec<(usize, u32)> {
        super::super::named::NAMED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn layout_holds(layout: u32) -> u32 {
        super::super::diag::layout_holds(layout)
    }
    #[cfg(feature = "diagnostics")]
    pub(super) fn text(g: G) -> String {
        to_global(g).ops_text()
    }
    #[cfg(feature = "diagnostics")]
    pub(super) fn layout_name(layout: u32) -> String {
        super::super::diag::layout_name(layout)
    }
    /// One use counted at a site of the test's own; the counts of that site.
    #[cfg(feature = "diagnostics")]
    pub(super) fn count_use(said: Option<u32>, needs: u32, line: u32) -> [u64; 7] {
        use super::super::tallies::Moved;
        let site = ("pins.rs", line);
        super::super::diag::count_move(
            said,
            needs,
            site,
            [Moved::Stated, Moved::Other, Moved::Ranged],
        );
        let moved = super::super::tallies::MOVED
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        moved
            .as_ref()
            .and_then(|m| m.get(&site).copied())
            .unwrap_or([0; 7])
    }
}

use api::{G, Tex};

/// One value per bit, from bit positions.
const fn bits<const N: usize>(positions: [u32; N]) -> [u32; N] {
    let mut out = [0; N];
    let mut i = 0;
    while i < N {
        out[i] = 1 << positions[i];
        i += 1;
    }
    out
}
const SYNC_BITS: [u32; 19] = bits([
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 23, 24, 31,
]);
const ACCESS_BITS: [u32; 18] = bits([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 31]);

/// Sync values: none, each bit alone, hand-picked mixes, an unknown bit,
/// and random mixes of the known bits.
fn syncs() -> Vec<u32> {
    let mut out = vec![0];
    out.extend(SYNC_BITS);
    out.extend([
        0x1 | 0x200,
        0x1000 | 0x200,
        0x2000 | 0x2,
        0x10 | 0x80,
        0x4 | 0x400,
        0x2 | 0x4,
        0x1000 | 0x2000,
        0x800 | 0x80,
        0x10_0000,
        0x8000_0000 | 0x80,
    ]);
    let known = SYNC_BITS.iter().fold(0, |all, b| all | b);
    let mut dice = Dice(0x9e37_79b9_7f4a_7c15);
    out.extend((0..40).map(|_| dice.roll() & (known | 0x10_0000)));
    out
}

/// Access values, built as [`syncs`].
fn accesses() -> Vec<u32> {
    let mut out = vec![0];
    out.extend(ACCESS_BITS);
    out.extend([
        0x80 | 0x800,
        0x200 | 0x80,
        0x10 | 0x80,
        0x20 | 0x40,
        0x8 | 0x20,
        0x400 | 0x800,
        0x2_0000,
        0x8000_0000 | 0x10,
    ]);
    let known = ACCESS_BITS.iter().fold(0, |all, b| all | b) & !0x8000_0000;
    let mut dice = Dice(0x2545_f491_4f6c_dd1d);
    out.extend((0..40).map(|_| dice.roll() & (known | 0x2_0000)));
    out
}

/// Every layout value up to 32, and UNDEFINED.
fn layouts() -> Vec<u32> {
    (0..=32).chain([u32::MAX]).collect()
}

#[test]
fn side_and_made_in_answer_as_before() {
    let mut d = Digest::new();
    let (syncs, accesses) = (syncs(), accesses());
    for layout in layouts() {
        for depth in [false, true] {
            d.put(api::made_in(layout, depth));
            for &access in &accesses {
                for &sync in &syncs {
                    let (l, a, s) = api::side(layout, access, sync, depth);
                    d.put(l);
                    d.put(a);
                    d.put(s);
                }
            }
        }
    }
    assert_eq!(d.0, 0xd4ef7ca042ec49ea, "side digest");
}

#[test]
fn layout_tables_answer_as_before() {
    let mut d = Digest::new();
    let mut states: Vec<u32> = (0..32).map(|bit| 1 << bit).collect();
    states.extend([
        0,
        0x40 | 0x80,
        0xc0 | 0x800,
        0x20 | 0x40,
        0x20 | 0x800,
        0x1 | 0x2,
        0x100 | 0x40,
        0xac3,
    ]);
    let mut dice = Dice(0x1234_5678_9abc_def1);
    states.extend((0..64).map(|_| dice.roll() & 0x0100_3fff));
    for one in states {
        d.put(api::state_layout(one));
    }
    for layout in layouts() {
        d.put(api::sanitize_layout(layout));
        d.flag(api::written_layout(layout));
        for access in accesses() {
            d.flag(api::holds(layout, access));
        }
    }
    assert_eq!(d.0, 0x3043bb34420e61bf, "layout tables digest");
}

#[test]
fn compute_sanitizing_answers_as_before() {
    let mut d = Digest::new();
    let (syncs, accesses) = (syncs(), accesses());
    for &sync in &syncs {
        for &access in &accesses {
            d.put(api::sanitize_sync(sync, access));
            d.put(api::sanitize_access(sync, access, false));
            d.put(api::sanitize_access(sync, access, true));
        }
    }
    let layouts = layouts();
    let mut dice = Dice(0x0dd5_eed0_c0ff_ee11);
    for _ in 0..20000 {
        let pick = |dice: &mut Dice, from: &[u32]| from[dice.roll() as usize % from.len()];
        let texture = Tex {
            sync: [pick(&mut dice, &syncs), pick(&mut dice, &syncs)],
            access: [pick(&mut dice, &accesses), pick(&mut dice, &accesses)],
            layout: [pick(&mut dice, &layouts), pick(&mut dice, &layouts)],
            resource: 0,
            sub: api::WHOLE,
            flags: dice.roll() & 1,
        };
        d.texture(&api::sanitize_texture(texture));
        let global = G {
            sync: texture.sync,
            access: texture.access,
        };
        d.global(&api::sanitize_global(global));
    }
    assert_eq!(d.0, 0xb8e1fd6179c51274, "compute sanitizing digest");
}

#[test]
fn global_tests_answer_as_before() {
    let mut d = Digest::new();
    let (syncs, accesses) = (syncs(), accesses());
    let mut dice = Dice(0x5151_7272_9393_b4b4);
    for _ in 0..60_000 {
        let pick = |dice: &mut Dice, from: &[u32]| from[dice.roll() as usize % from.len()];
        let g = G {
            sync: [pick(&mut dice, &syncs), pick(&mut dice, &syncs)],
            access: [pick(&mut dice, &accesses), pick(&mut dice, &accesses)],
        };
        d.flag(api::orders_indirect(g));
        d.flag(api::global_takes(g));
        d.flag(api::known(g));
    }
    for wait in api::waits() {
        for compute in [false, true] {
            d.global(&api::wait_global(wait, compute));
        }
    }
    d.global(&api::full());
    assert_eq!(d.0, 0x73dbb16e827bb524, "global tests digest");
}

#[test]
fn coalescing_answers_as_before() {
    // A small pool, so that equal scopes and duplicates come up often.
    let pool_sync = [0x80, 0x200, 0x1, 0x800, 0x1000, 0x80 | 0x200];
    let pool_access = [
        0,
        0x10,
        0x80,
        0x400,
        0x800,
        0x200,
        0x20,
        0x8000_0000,
        0x80 | 0x800,
    ];
    let mut d = Digest::new();
    let mut dice = Dice(0x7777_1111_3333_5555);
    for _ in 0..8_000 {
        let mut kept = Vec::new();
        let len = 1 + dice.roll() as usize % 8;
        for _ in 0..len as u32 {
            let mut roll = |from: &[u32]| from[dice.roll() as usize % from.len()];
            let g = if roll(&[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
            ]) == 0
            {
                api::full()
            } else {
                G {
                    sync: [roll(&pool_sync), roll(&pool_sync)],
                    access: [roll(&pool_access), roll(&pool_access)],
                }
            };
            kept.push(g);
        }
        let kept = api::coalesce(&kept);
        d.put(kept.len() as u32);
        kept.iter().for_each(|g| d.global(g));
    }
    assert_eq!(d.0, 0x15865fa3050a190c, "coalesce digest");
}

/// A title call built of buffer groups (and some malformed ones) read,
/// widened, given host access and coalesced, as `title_groups` does
/// before it records. The groups are laid out as the title lays them out.
#[test]
fn reading_title_calls_answers_as_before() {
    use api::{TitleBuffer, TitleGroup, TitleTexture};
    let (syncs, accesses) = (syncs(), accesses());
    let mut d = Digest::new();
    let mut dice = Dice(0xabcd_ef01_2345_6789);
    let mut scratch = api::Scratch::default();
    for call in 0..3_000 {
        let pick = |dice: &mut Dice, from: &[u32]| from[dice.roll() as usize % from.len()];
        let group_count = 1 + dice.roll() % 4;
        let mut records: Vec<Vec<TitleBuffer>> = Vec::new();
        let mut textures: Vec<Vec<TitleTexture>> = Vec::new();
        let mut groups: Vec<TitleGroup> = Vec::new();
        for _ in 0..group_count {
            let shape = dice.roll() % 16;
            let n = 1 + dice.roll() % 5;
            if shape == 0 {
                // A texture group naming no resource: refused.
                textures.push(
                    (0..n)
                        .map(|_| TitleTexture {
                            sync_before: pick(&mut dice, &syncs),
                            sync_after: pick(&mut dice, &syncs),
                            access_before: pick(&mut dice, &accesses),
                            access_after: pick(&mut dice, &accesses),
                            layout_before: 1,
                            layout_after: 3,
                            resource: 0,
                            range: api::WHOLE,
                            flags: 0,
                            pad: u32::MIN,
                        })
                        .collect(),
                );
                let last = textures.last().unwrap();
                groups.push(TitleGroup {
                    kind: api::GROUP_TEXTURE,
                    count: n,
                    records: last.as_ptr().cast(),
                });
                continue;
            }
            records.push(
                (0..n)
                    .map(|_| TitleBuffer {
                        sync_before: pick(&mut dice, &syncs),
                        sync_after: pick(&mut dice, &syncs),
                        access_before: pick(&mut dice, &accesses),
                        access_after: pick(&mut dice, &accesses),
                        resource: 0x1000,
                        offset: 0,
                        size: u64::MAX,
                    })
                    .collect(),
            );
            let last = records.last().unwrap();
            let group = match shape {
                1 => TitleGroup {
                    kind: 7,
                    count: n,
                    records: last.as_ptr().cast(),
                },
                2 => TitleGroup {
                    kind: api::GROUP_BUFFER,
                    count: 0,
                    records: last.as_ptr().cast(),
                },
                3 => TitleGroup {
                    kind: api::GROUP_BUFFER,
                    count: n,
                    records: std::ptr::null(),
                },
                _ => TitleGroup {
                    kind: api::GROUP_BUFFER,
                    count: n,
                    records: last.as_ptr().cast(),
                },
            };
            groups.push(group);
        }
        let compute = call % 3 == 0;
        let (count, at) = match call % 97 {
            0 => (groups.len() as u32, std::ptr::null()),
            1 => (api::MOST_GROUPS + 1, groups.as_ptr().cast()),
            _ => (groups.len() as u32, groups.as_ptr().cast::<u8>()),
        };
        let out = api::read_call(count, at, compute, &mut scratch);
        d.flag(out.orders_indirect);
        d.put(out.dropped[0]);
        d.put(out.dropped[1]);
        d.put(out.widened);
        d.put(out.any_access);
        d.put(out.refused);
        d.put(out.kept.len() as u32);
        out.kept.iter().for_each(|g| d.global(g));
        d.put(out.coalesced.len() as u32);
        out.coalesced.iter().for_each(|g| d.global(g));
    }
    assert_eq!(d.0, 0xb56ecae80747663d, "read digest");
}

/// The pair of barriers around a use of the layer's own, for every layout,
/// access and kind of list, on a stand-in texture pointer.
#[test]
fn brackets_answer_as_before() {
    let stand_in = api::stand_in(0x5000);
    let mut d = Digest::new();
    let subs = [api::WHOLE, [3, 0, 0, 0, 0, 0], [0, 2, 1, 1, 0, 1]];
    for layout in layouts() {
        for access in [0x800, 0x400, 0x80, 0x10, 0x2] {
            for compute in [false, true] {
                for sub in subs {
                    let pair = api::around_for(&stand_in, sub, layout, access, compute);
                    pair.iter().for_each(|t| d.texture(t));
                    if !compute {
                        let plain = api::around(&stand_in, sub, layout, access);
                        d.flag(plain.iter().zip(&pair).all(|(a, b)| {
                            a.sync == b.sync
                                && a.access == b.access
                                && a.layout == b.layout
                                && a.sub == b.sub
                        }));
                    }
                }
            }
        }
    }
    assert_eq!(d.0, 0x8f1fc8bb3f266529, "brackets digest");
}

/// The barriers the module makes land at the D3D12 structures' offsets:
/// one written out by hand, read back through `D3D12_TEXTURE_BARRIER`.
#[test]
fn barriers_have_the_d3d12_layout() {
    let stand_in = api::stand_in(0x7000);
    let [there, back] = api::around_for(&stand_in, [2, 1, 0, 3, 1, 1], 4, 0x800, false);
    assert_eq!(
        there,
        Tex {
            sync: [0x1, 0x200],
            access: [0, 0x800],
            layout: [4, 7],
            resource: 0x7000,
            sub: [2, 1, 0, 3, 1, 1],
            flags: 0,
        }
    );
    assert_eq!(
        back,
        Tex {
            sync: [0x200, 0x1],
            access: [0x800, 0],
            layout: [7, 4],
            resource: 0x7000,
            sub: [2, 1, 0, 3, 1, 1],
            flags: 0,
        }
    );
    let g = G {
        sync: [0x80, 0x800],
        access: [0x10, 0x200],
    };
    assert_eq!(api::sanitize_global(g), g);
    assert_eq!(
        api::full(),
        G {
            sync: [1, 1],
            access: [0, 0]
        }
    );
}

/// The debug layer's hook: a null resource is ignored, one named twice is
/// one entry, at most 64 are named, and each gets at most 48 notes. (One
/// test: the hook's state is the process's.)
#[test]
fn the_debug_hook_names_and_caps_as_before() {
    // Resources no other test names.
    let base = 0x7a00_0000_0000usize;
    api::named_by_debug_layer(0);
    assert!(api::named().iter().all(|&(r, _)| r != 0));
    api::named_by_debug_layer(base);
    api::named_by_debug_layer(base);
    assert_eq!(api::named().iter().filter(|&&(r, _)| r == base).count(), 1);
    for _ in 0..60 {
        api::note_title_barrier(base);
    }
    let notes = |r: usize| api::named().iter().find(|e| e.0 == r).map(|e| e.1);
    assert_eq!(notes(base), Some(48));
    // A texture not named gets no entry from a note.
    api::note_title_barrier(base + 8);
    assert_eq!(notes(base + 8), None);
    for i in 1..100 {
        api::named_by_debug_layer(base + 16 * i);
    }
    assert_eq!(api::named().len(), 64);
    assert_eq!(notes(base + 16 * 99), None);
}

/// Diagnostics: the states each layout holds when uses are counted, the
/// names a global barrier is written with in the ops file, the dump's
/// wait, and the three ways a use is counted.
#[cfg(feature = "diagnostics")]
#[test]
fn diagnostic_tables_answer_as_before() {
    let mut d = Digest::new();
    for layout in layouts() {
        d.put(api::layout_holds(layout));
    }
    assert_eq!(d.0, 0xcb032787249c5cdd, "layout holds digest");
    let g = G {
        sync: [0x1000 | 0x200 | 0x40_0000, 0],
        access: [0x80 | 0x800, 0x8000_0000],
    };
    assert_eq!(
        api::text(g),
        "sync COPY|ALL_SHADING|0x400000>NONE access SHADER_RESOURCE|COPY_SOURCE>NO_ACCESS"
    );
    assert_eq!(api::text(api::full()), "sync ALL>ALL access COMMON>COMMON");
    assert_eq!(api::layout_name(u32::MAX), "UNDEFINED");
    assert_eq!(api::layout_name(31), "31");
    for compute in [false, true] {
        assert_eq!(
            api::wait_global(api::dump_wait(), compute),
            G {
                sync: [0x1, 0x200],
                access: [0, 0]
            }
        );
    }
    // The common state is held by the common layouts alone; a state with
    // bits by the layout's table; no layout said is the third class.
    assert_eq!(api::count_use(Some(0), 0, 9001), [1, 0, 0, 0, 0, 0, 0]);
    assert_eq!(api::count_use(Some(1), 0, 9002), [0, 1, 0, 0, 0, 0, 0]);
    assert_eq!(api::count_use(Some(18), 0, 9003), [1, 0, 0, 0, 0, 0, 0]);
    assert_eq!(api::count_use(Some(1), 0x80, 9004), [1, 0, 0, 0, 0, 0, 0]);
    assert_eq!(api::count_use(Some(4), 0x20, 9005), [1, 0, 0, 0, 0, 0, 0]);
    assert_eq!(api::count_use(Some(5), 0x10, 9006), [0, 1, 0, 0, 0, 0, 0]);
    assert_eq!(api::count_use(None, 0x80, 9007), [0, 0, 1, 0, 0, 0, 0]);
}

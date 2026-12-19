//! Edge placement and design-pixel scaling for retail uiSafezone. Keep native
//! measurement, user settings and input transforms. Only change arrangement
//! for HUD trees whose identities and geometry agree.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, ensure};
use pegasus_game::hooks::CallSite;

use crate::title_mem::{TitleImage, verify_call_site};

const RETAIL: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const ARRANGE: CallSite = CallSite {
    rva: 0x01F6_9E02,
    bytes: [0xE8, 0x99, 0xC3, 0x65, 0xFE],
};
// Only the final Viewbox arrange call. Leave both measurement calls intact.
const SCALE: CallSite = CallSite {
    rva: 0x012A_5051,
    bytes: [0xE8, 0xCA, 0x84, 0x51, 0xFF],
};
const SCALE_FN: usize = 0x007B_D520;
const VIEWBOX_PARAMS: usize = 0x0630_FF60;
const LAYOUT: usize = 0x005C_61A0;
const VISIT: usize = 0x022C_2A90;
const UI_WIDTH: usize = 0x092D_7924;
const UI_HEIGHT: usize = 0x092D_7928;

// Exact primary vtables. The +0x20 type accessors return case-sensitive
// class hashes. Panels share the +0x1A8 child walker (0x02A2C780).
const SAFEZONE: usize = 0x061A_16D0;
const VIEWBOX: usize = 0x0631_2440;
const PANEL: usize = 0x0631_0470;
const STACK: usize = 0x0631_AD00;
const RADAR: usize = 0x0619_EBA0;
const SUBTITLES: usize = 0x061A_4170;

type Layout = unsafe extern "system" fn(usize, *const Visitor);
type Visit = unsafe extern "system" fn(usize, usize, *const Rect);
type Scale = unsafe extern "system" fn(usize, *mut [f32; 2], *const [f32; 2], *const [f32; 2]);

#[repr(C)]
#[derive(Clone, Copy)]
struct Visitor {
    context: usize,
    invoke: usize,
    reserved: [usize; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Rect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

struct Hook {
    image: TitleImage,
    output: [u32; 2],
    mode: u32,
    layout: Layout,
    visit: Visit,
    scale: Scale,
}

static HOOK: OnceLock<Hook> = OnceLock::new();

pub(super) fn install(build_hash: &str, img: TitleImage, width: u32, height: u32) -> Result<()> {
    let mode = pegasus_hle::settings::hud_safeframe();
    if mode > 2 || !pegasus_game::settings::is_extended_output_size(width, height) {
        return Ok(());
    }
    let density = design_scale([width, height]) != 1.;
    if mode == 0 && !density {
        return Ok(());
    }
    ensure!(build_hash == RETAIL, "unsupported HUD layout build");
    // SAFETY: startup holds the mapped retail image. Verify the call, visitor
    // construction, layout reads, dispatch, forwarding thunk and position sink.
    unsafe {
        let checks: &[(usize, &[u8])] = &[
            (0x01F6_9DD0, b"\x48\x83\xec\x48\x48\x8d\x54\x24\x28\x48\x8d\x44\x24\x27\x4c\x8d\x05\xab\x8c\x35\0"),
            (0x01F6_9DEC, b"\x48\x89\x02\x4c\x89\x42\x08"),
            (LAYOUT, b"\x41\x57\x41\x56\x41\x55\x41\x54\x56\x57\x55\x53\x48\x81\xec\xd8\0\0\0"),
            (0x005C_624D, b"\xc5\xba\x59\x05\xab\x43\xb9\x05\xc5\xb2\x59\x0d\xa7\x43\xb9\x05\xc5\x7a\x5d\xd1"),
            (0x005C_6269, b"\xc5\xfa\x5c\x8f\xf0\x01\0\0\xc5\xfa\x5c\x87\xf4\x01\0\0"),
            (0x005C_6291, b"\x8b\x8f\x6c\x01\0\0\x48\x8b\x97\x70\x01\0\0\x49\x89\xd8\xe8\x2a\x01\0\0"),
            (0x005C_62A6, b"\x44\x8b\x68\x60\x49\x89\xc7\xc5\x78\x29\xf7\x41\x83\xfd\x03\x74\x06\xc4\xc1\x2a\x59\x7f\x48\x41\x8b\x6f\x64"),
            (0x005C_633A, b"\x48\x8b\x0e\x48\x8b\x46\x08\x48\x85\xc9\x74\x73\x4c\x89\xfa\x4d\x89\xf0\xff\xd0"),
            (0x005C_63D0, b"\x48\x63\xc1\x4c\x39\xc0\x76\x08\x44\x89\xc0\x48\x8b\x04\xc2\xc3"),
            (VISIT, b"\x48\x89\xd1\x4c\x89\xc2\xe9\xa5\x3c\x88\xfe"),
            (0x00B4_6740, b"\x56\x57\x55\x53\x48\x83\xec\x28\x80\xb9\x55\x01\0\0\x01"),
            // Four possible passes on the same view and rect, all at one stack depth.
            (0x00B4_678C, b"\x48\x89\xf1\x48\x89\xfa\xe8\x09\xed\xff\xff"),
            (0x00B4_67B5, b"\x48\x89\xf1\x48\x89\xfa\xe8\xe0\xec\xff\xff"),
            (0x00B4_67DE, b"\x48\x89\xf1\x48\x89\xfa\xe8\xb7\xec\xff\xff"),
            (0x00B4_681B, b"\x48\x89\xf1\x48\x89\xfa\xe8\x7a\xec\xff\xff"),
            (0x00B4_54A0, b"\x41\x57\x41\x56\x41\x54\x56\x57\x55\x53\x48\x83\xec\x30"),
            (0x00B4_54CA, b"\xc4\xc1\x7b\x10\x46\x08\x89\xc6\xc5\xfb\x11\x87\xa0\0\0\0"),
            (0x00B4_550A, b"\x4c\x8d\x74\x24\x20"),
            (0x00B4_5514, b"\x48\x8b\x07\x48\x89\xf9\x4c\x89\xf2\xff\x90\x38\x01\0\0"),
            (0x00B4_5560, b"\xc4\xc1\x7a\x10\x0e\xc4\xc1\x7a\x10\x56\x04\xe8\x40\0\0\0"),
            (0x00B4_5570, b"\x4c\x8d\x74\x24\x20"),
            (0x00B4_5710, b"\xc5\xfb\x10\x02\xc5\xfb\x11\x01\xc3"),
            (0x012A_4FB0, b"\x41\x56\x56\x57\x55\x53\x48\x81\xec\xb0\0\0\0"),
            (0x012A_4FDB, b"\x48\x89\xd7"),
            (0x012A_5026, b"\x4c\x8d\x4c\x24\x48\x4c\x8d\x74\x24\x40\x49\x89\xf8\x4c\x89\xf2"),
            (0x012A_5045, b"\xc4\xc1\x78\x13\x31\x48\x8b\x8b\xe8\0\0\0"),
            (0x012A_5056, b"\xc4\xc1\x7b\x10\x3e\x48\x8d\x54\x24\x70\x48\x89\xf1\xc5\xf8\x29\x3a\xe8\x34\x80\x51\xff"),
            (0x012A_50BB, b"\xc4\xc1\x7b\x10\x06\xc5\xfa\x16\xfe\xc5\xfb\x11\x07"),
            (SCALE_FN, b"\x41\x56\x56\x57\x53\x48\x81\xec\x98\0\0\0"),
            (0x007B_D547, b"\xc4\xe2\x79\x18\x35\x88\x99\x80\x05\x4c\x89\xcb\x4d\x89\xc6\x48\x89\xd6\xc5\xf8\x13\x32"),
            (0x007B_D760, b"\x48\x85\xc9\x74\x0c\x8b\x49\x1c\x31\xc0\x83\xf9\x04\x0f\x45\xc1\xc3"),
            (0x007B_D0A0, b"\xc5\xfb\x10\x02\xc5\xfb\x11\x81\x08\x01\0\0\xc3"),
        ];
        ensure!(verify_call_site(img, &ARRANGE), "HUD arrange call mismatch");
        ensure!(
            verify_call_site(img, &SCALE)
                && img.global_unaligned::<usize>(VIEWBOX + 0x138) == img.rva(0x012A_4FB0)
                && img.global_unaligned::<usize>(VIEWBOX_PARAMS + 0x20) == img.rva(0x02A3_D250),
            "HUD viewbox scale ABI mismatch"
        );
        for &(rva, bytes) in checks {
            ensure!(
                img.code_slice(rva, bytes.len()) == bytes,
                "HUD layout mismatch at {rva:X}"
            );
        }
        for (table, getter) in [
            (SAFEZONE, 0x022C_2A10),
            (VIEWBOX, 0x02A3_CD40),
            (PANEL, 0x02A2_C640),
            (STACK, 0x02A3_D340),
            (RADAR, 0x022C_62A0),
            (SUBTITLES, 0x022A_6050),
        ] {
            ensure!(
                img.global_unaligned::<usize>(table + 0x20) == img.rva(getter)
                    && img.global_unaligned::<usize>(table + 0x1a8) == img.rva(0x02A2_C780),
                "HUD type mismatch at {table:X}"
            );
        }
        ensure!(
            img.global_unaligned::<usize>(SAFEZONE + 0x138) == img.rva(0x01F6_9DD0),
            "HUD arrange slot mismatch"
        );
        let hook = Hook {
            image: img,
            output: [width, height],
            mode,
            layout: img.fn_at(LAYOUT),
            visit: img.fn_at(VISIT),
            scale: img.fn_at(SCALE_FN),
        };
        ensure!(HOOK.set(hook).is_ok(), "HUD layout already registered");
        if density {
            img.install_call_site(&SCALE, scale_viewbox as *const () as usize)?;
        }
        img.install_call_site(&ARRANGE, arrange as *const () as usize)?;
    }
    tracing::info!(width, height, mode, "safeframe: installed");
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Group {
    Radar,
    Edge,
    Captions,
}

#[derive(Clone, Copy)]
struct Placement {
    // Authored 3840x2160 units and alignment codes read by 0x005C62A6.
    size: [f32; 2],
    align: [u32; 2],
    group: Group,
}

const fn slot(w: f32, h: f32, x: u32, y: u32, group: Group) -> Placement {
    Placement {
        size: [w, h],
        align: [x, y],
        group,
    }
}

// Only fixed edge viewboxes of MV_HUD and HudBottomCenter. Center content,
// stretch, reticles, prompts and full-screen groups stay native.
const MAP_CORNER: Placement = slot(928., 704., 0, 2, Group::Radar);
const CAPTIONS: Placement = slot(1512., 704., 1, 2, Group::Captions);
const EDGES: [Placement; 6] = [
    slot(928., 1016., 2, 0, Group::Edge),
    slot(928., 1009., 2, 2, Group::Edge),
    slot(928., 930., 0, 0, Group::Edge),
    slot(1512., 704., 1, 0, Group::Edge),
    slot(1144., 648., 0, 1, Group::Edge),
    slot(1144., 616., 2, 1, Group::Edge),
];

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 0.01
}

fn design_scale([width, height]: [u32; 2]) -> f32 {
    (width as f32 / 3840.).min(height as f32 / 2160.)
}

fn position(extent: f32, size: f32, align: u32, span: f32) -> f32 {
    let margin = (extent - span) * 0.5;
    match align {
        0 => margin,
        1 => (extent - size) * 0.5,
        _ => extent - (margin + size),
    }
}

fn placed(
    mode: u32,
    output: [u32; 2],
    safe: [f32; 2],
    p: Placement,
    original: Rect,
) -> Option<Rect> {
    let [w, h] = output.map(|n| n as f32);
    if !pegasus_game::settings::is_extended_output_size(output[0], output[1])
        || !safe.iter().all(|v| (0.7..=1.0).contains(v))
    {
        return None;
    }
    let scale = design_scale(output);
    let native = [w * safe[0], h * safe[1]];
    let span = match mode {
        0 => native,
        1 => [3840. * scale * safe[0], 2160. * scale * safe[1]],
        2 => [w, native[1]],
        _ => return None,
    };
    let mut rect = original;
    for (i, (extent, size, pos)) in [(w, original.w, &mut rect.x), (h, original.h, &mut rect.y)]
        .into_iter()
        .enumerate()
    {
        let align = p.align[i];
        if align > 2
            || size <= 0.
            || size > span[i]
            || !close(size, p.size[i] * scale)
            || !close(*pos, position(extent, size, align, native[i]))
        {
            return None;
        }
        if align != 1 && !close(span[i], native[i]) {
            *pos = position(extent, size, align, span[i]);
        }
        if !(*pos >= 0. && *pos + size <= extent + 0.001) {
            return None;
        }
    }
    Some(rect)
}

// Match concrete widget paths, never a common panel name or edge size alone.
// Every intermediate node has the panel child array at +170, count at +16C.
// The tree is borrowed only while the UI thread synchronously arranges it.
const RADAR_PATH: &[usize] = &[PANEL, STACK, PANEL, PANEL, RADAR];
const CAPTION_PATH: &[usize] = &[PANEL, STACK, SUBTITLES];

#[derive(Clone, Copy, Debug, PartialEq)]
struct Target {
    view: usize,
    group: Group,
}

// SAFETY: node is a live, typed title panel in this layout call. No references
// into its child array may survive a call back into the title.
unsafe fn children(node: usize) -> Option<(usize, usize)> {
    let n = unsafe { TitleImage::read::<u32>(node + 0x16c) } as usize;
    let ptr = unsafe { TitleImage::read::<usize>(node + 0x170) };
    (n > 0 && n <= 16 && ptr != 0 && ptr.is_multiple_of(8)).then_some((ptr, n))
}

unsafe fn typed(img: TitleImage, node: usize, table: usize) -> bool {
    node != 0
        && node.is_multiple_of(8)
        && unsafe { TitleImage::read::<usize>(node) == img.rva(table) }
}

unsafe fn matches_slot(view: usize, p: Placement) -> bool {
    unsafe {
        TitleImage::read::<[f32; 2]>(view + 0x48) == p.size
            && TitleImage::read::<[u32; 2]>(view + 0x60) == p.align
    }
}

// Fixed path depth, bounded node count, no recursion through untyped pointers.
unsafe fn has_path(img: TitleImage, parent: usize, path: &[usize], budget: &mut usize) -> bool {
    let Some((&table, tail)) = path.split_first() else {
        return true;
    };
    let Some((list, n)) = (unsafe { children(parent) }) else {
        return false;
    };
    for i in 0..n {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        let child = unsafe { TitleImage::read::<usize>(list + 8 * i) };
        if unsafe { typed(img, child, table) && has_path(img, child, tail, budget) } {
            return true;
        }
    }
    false
}

unsafe fn identify(img: TitleImage, zone: usize) -> Option<Target> {
    if !unsafe { typed(img, zone, SAFEZONE) } {
        return None;
    }
    let (list, n) = unsafe { children(zone)? };
    let mut budget = 64;
    let mut found = None;
    for i in 0..n {
        let view = unsafe { TitleImage::read::<usize>(list + i * 8) };
        if !unsafe { typed(img, view, VIEWBOX) } {
            continue;
        }
        let (slot, path) = if n == 1 {
            (CAPTIONS, CAPTION_PATH)
        } else {
            (MAP_CORNER, RADAR_PATH)
        };
        if unsafe { matches_slot(view, slot) && has_path(img, view, path, &mut budget) } {
            if found.is_some() {
                return None;
            }
            found = Some(Target {
                view,
                group: slot.group,
            });
        }
    }
    found
}

struct Context<'a> {
    hook: &'a Hook,
    original: usize,
    target: Target,
    safe: [f32; 2],
}

// Win64: RCX = uiSafezone, RDX = four-word visitor on the caller's stack.
// 0x005C61FE saves RDX, 0x005C633A reads only its context and invoke words.
// Neither visitor nor rectangles escape this synchronous call.
unsafe extern "system" fn arrange(zone: usize, incoming: *const Visitor) {
    let Some(hook) = HOOK.get() else { return };
    let img = hook.image;
    // SAFETY: the only caller is the verified +138 method. The hook is published
    // before patching. Recursion gets an independent context on its own stack.
    unsafe {
        let visitor = incoming.read();
        if visitor.context != 0
            && visitor.invoke == img.rva(VISIT)
            && img.global_volatile::<u32>(UI_WIDTH) == hook.output[0]
            && img.global_volatile::<u32>(UI_HEIGHT) == hook.output[1]
            && let Some(target) = identify(img, zone)
        {
            let ctx = Context {
                hook,
                target,
                original: visitor.context,
                safe: TitleImage::read::<[f32; 2]>(zone + 0x1f0),
            };
            let wrapped = Visitor {
                context: std::ptr::from_ref(&ctx) as usize,
                invoke: visit as *const () as usize,
                ..visitor
            };
            (hook.layout)(zone, &wrapped);
        } else {
            (hook.layout)(zone, incoming);
        }
    }
}

unsafe fn placement(ctx: &Context<'_>, view: usize) -> Option<Placement> {
    // SAFETY: +5C634C passes the current live direct child as RDX.
    unsafe {
        if !typed(ctx.hook.image, view, VIEWBOX) || TitleImage::read::<u8>(view + 0x155) != 1 {
            return None;
        }
        if view == ctx.target.view {
            let slot = if ctx.target.group == Group::Radar {
                MAP_CORNER
            } else {
                CAPTIONS
            };
            return matches_slot(view, slot).then_some(slot);
        }
        if ctx.target.group == Group::Radar {
            return EDGES.into_iter().find(|&p| matches_slot(view, p));
        }
    }
    None
}

#[derive(Clone, Copy)]
struct Density {
    params: usize,
    authored: [f32; 2],
    slot: [f32; 2],
    scale: f32,
}

#[derive(Clone, Copy)]
struct Pending {
    density: Density,
    // Numeric identity only. Never read a previous pass's stack storage.
    out_addr: usize,
    calls: u8,
}

thread_local! {
    static PENDING: Cell<Option<Pending>> = const { Cell::new(None) };
}

fn with_density(density: Option<Density>, visit: impl FnOnce()) {
    // Also mask an outer scope while forwarding an unmatched nested visit.
    let previous = PENDING.replace(density.map(|density| Pending {
        density,
        out_addr: 0,
        calls: 0,
    }));
    visit();
    PENDING.set(previous);
}

unsafe fn density_for(
    img: TitleImage,
    view: usize,
    p: Placement,
    rect: Rect,
    scale: f32,
) -> Option<Density> {
    // The matched view is live until we enter the visitor. Only fixed RAW
    // axes, a concrete ViewboxParams, BOTH directions and DYNAMIC qualify.
    // Enum records: +630F810, +630FEE0 and +630FF40 respectively.
    unsafe {
        let params = TitleImage::read::<usize>(view + 0xe8);
        if scale == 1.
            || !typed(img, params, VIEWBOX_PARAMS)
            || TitleImage::read::<[u32; 2]>(view + 0x58) != [0, 0]
            || TitleImage::read::<[u32; 2]>(params + 0x18) != [0, 4]
        {
            return None;
        }
        Some(Density {
            params,
            authored: p.size,
            slot: [rect.w, rect.h],
            scale,
        })
    }
}

fn same_size(a: [f32; 2], b: [f32; 2]) -> bool {
    close(a[0], b[0]) && close(a[1], b[1])
}

impl Density {
    // The top-left grid is 864 x 864 plus 64 left and 56 top. Its box
    // intentionally leaves ten design pixels below the measured child.
    fn child_size(self) -> [f32; 2] {
        if self.authored == [928., 930.] {
            [928., 920.]
        } else {
            self.authored
        }
    }

    fn correction(
        self,
        available: [f32; 2],
        desired: [f32; 2],
        native: [f32; 2],
    ) -> Option<[f32; 2]> {
        // Fixed viewboxes may present their measured design size (+1FBD430)
        // or the already arranged size (+B45502). Never compound scaling.
        let child = self.child_size();
        if native == [1., 1.]
            && self.scale > 0.
            && self.scale < 1.
            && same_size(desired, child)
            && (same_size(available, child) || same_size(available, child.map(|v| v * self.scale)))
            && same_size(self.authored.map(|v| v * self.scale), self.slot)
        {
            Some([self.scale; 2])
        } else {
            None
        }
    }
}

// +12A5051 Win64 RCX=params, RDX=out, R8=available, R9=desired. Run the
// original first. The title uses the same result for the child's transform
// (+12A5067) and the composed viewbox size (+12A50A1..C4).
unsafe extern "system" fn scale_viewbox(
    params: usize,
    out: *mut [f32; 2],
    available: *const [f32; 2],
    desired: *const [f32; 2],
) {
    let Some(hook) = HOOK.get() else { return };
    unsafe { resolve_scale(hook.scale, params, out, available, desired) }
}

unsafe fn resolve_scale(
    native: Scale,
    params: usize,
    out: *mut [f32; 2],
    available: *const [f32; 2],
    desired: *const [f32; 2],
) {
    // SAFETY: at this single checked call site all three pairs are live,
    // disjoint and initialized by the caller or native resolver.
    unsafe {
        native(params, out, available, desired);
        let Some(mut pending) = PENDING.get() else {
            return;
        };
        // +B46740 may repeat +B454A0 after a child's size dirties its
        // parent. A nested Viewbox has a different frame, even with shared
        // params. Only the original frame can consume the remaining passes.
        if pending.out_addr != 0 && pending.out_addr != out.addr() {
            return;
        }
        let d = pending.density;
        // +B4550A/+B45570 both pass rsp+20 to +12A4FB0. Return address,
        // five pushes and B0 locals put it at rsp+100 vs out +40, desired +48.
        if d.params == params
            && out.addr().is_multiple_of(16)
            && desired.addr().checked_sub(out.addr()) == Some(8)
            && available.addr().checked_sub(out.addr()) == Some(0xc0)
            && let Some(pair) = d.correction(available.read(), desired.read(), out.read())
        {
            pending.out_addr = out.addr();
            pending.calls += 1;
            PENDING.set((pending.calls < 4).then_some(pending));
            out.write(pair);
            static SEEN: AtomicBool = AtomicBool::new(false);
            if d.authored == EDGES[0].size
                && !SEEN.load(Ordering::Relaxed)
                && !SEEN.swap(true, Ordering::Relaxed)
            {
                tracing::info!(
                    scale = d.scale,
                    width = d.slot[0],
                    height = d.slot[1],
                    "safeframe: top-right HUD density"
                );
            }
        } else {
            PENDING.set(None);
        }
    }
}

// +5C634C passes RCX=context, RDX=child, R8=&[x,y,width,height]. +22C2A90
// forwards the latter two to +B46740. The caller discards the return value.
unsafe extern "system" fn visit(context: usize, view: usize, rect: *const Rect) {
    // SAFETY: both stack frames are live; the original thunk consumes its
    // rectangle synchronously, copying size to +A0 and origin to +A8.
    unsafe {
        let ctx = &*(context as *const Context<'_>);
        let hook = ctx.hook;
        let original = rect.read();
        if let Some(p) = placement(ctx, view)
            && let Some(moved) = placed(hook.mode, hook.output, ctx.safe, p, original)
        {
            let density = density_for(hook.image, view, p, moved, design_scale(hook.output));
            let pass: *const Rect = if hook.mode == 0 { rect } else { &moved };
            with_density(density, || (hook.visit)(ctx.original, view, pass));
            // The visitor may invalidate this child. Never dereference it again.
            report(ctx, p.group, original, moved);
        } else {
            with_density(None, || (hook.visit)(ctx.original, view, rect));
        }
    }
}

fn report(ctx: &Context<'_>, group: Group, from: Rect, to: Rect) {
    static RADAR_SEEN: AtomicBool = AtomicBool::new(false);
    static EDGE_SEEN: AtomicBool = AtomicBool::new(false);
    static CAPTIONS_SEEN: AtomicBool = AtomicBool::new(false);
    let (label, seen) = match group {
        Group::Radar => ("radar", &RADAR_SEEN),
        Group::Edge => ("edge", &EDGE_SEEN),
        Group::Captions => ("captions", &CAPTIONS_SEEN),
    };
    if !seen.load(Ordering::Relaxed) && !seen.swap(true, Ordering::Relaxed) {
        tracing::info!(
            group = label,
            mode = ctx.hook.mode,
            safe_x = ctx.safe[0],
            safe_y = ctx.safe[1],
            x = to.x,
            y = to.y,
            dx = to.x - from.x,
            dy = to.y - from.y,
            width = to.w,
            height = to.h,
            "safeframe: HUD arranged"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn native(output: [u32; 2], p: Placement) -> Rect {
        let [w, h] = output.map(|n| n as f32);
        let s = (w / 3840.).min(h / 2160.);
        Rect {
            x: position(w, p.size[0] * s, p.align[0], 0.95 * w),
            y: position(h, p.size[1] * s, p.align[1], 0.95 * h),
            w: p.size[0] * s,
            h: p.size[1] * s,
        }
    }

    #[test]
    fn margins_and_scale() {
        let wide = [3440, 1440];
        let source = native(wide, MAP_CORNER);
        let fit = placed(1, wide, [0.95; 2], MAP_CORNER, source).unwrap();
        let full = placed(2, wide, [0.95; 2], MAP_CORNER, source).unwrap();
        assert!(close(source.x, 86.) && close(fit.x, 504.) && close(full.x, 0.));
        assert_eq!(fit.y, source.y);
        assert_eq!(full.y, source.y);
        let tall = [2560, 1600];
        let sub = native(tall, CAPTIONS);
        let moved = placed(1, tall, [0.95; 2], CAPTIONS, sub).unwrap();
        assert!(close(sub.y - moved.y, 76.));
        assert_eq!(sub.x, moved.x);
        for size in [
            [1920, 1200],
            [2560, 1600],
            [3840, 2400],
            [2560, 1080],
            [3440, 1440],
            [3840, 1600],
            [5120, 1440],
        ] {
            for slot in EDGES.into_iter().chain([CAPTIONS, MAP_CORNER]) {
                let r = native(size, slot);
                for mode in [1, 2] {
                    let out = placed(mode, size, [0.95; 2], slot, r).unwrap();
                    assert_eq!((r.w, r.h), (out.w, out.h));
                    assert!(out.x >= 0. && out.x + out.w <= size[0] as f32 + 0.001);
                    assert!(out.y >= 0. && out.y + out.h <= size[1] as f32 + 0.001);
                }
            }
        }
    }

    #[test]
    fn invalid_or_unmatched_stays_native() {
        for size in [[2560, 1440], [640, 480], [0, 0], [1080, 1920]] {
            assert!(placed(1, size, [0.95; 2], MAP_CORNER, native(size, MAP_CORNER)).is_none());
        }
        let size = [5120, 1440];
        let r = native(size, MAP_CORNER);
        for mode in [3, u32::MAX] {
            assert!(placed(mode, size, [0.95; 2], MAP_CORNER, r).is_none());
        }
        for span in [f32::NAN, 0.69, 1.1] {
            assert!(placed(1, size, [span, 0.95], MAP_CORNER, r).is_none());
        }
        for other in [
            Rect { x: r.x + 1., ..r },
            Rect { w: f32::NAN, ..r },
            Rect { h: 0., ..r },
        ] {
            assert!(placed(1, size, [0.95; 2], MAP_CORNER, other).is_none());
        }
    }

    // Synthetic panel fields only. No executable memory or live title calls.
    unsafe extern "system" fn unit_scale(
        _: usize,
        out: *mut [f32; 2],
        _: *const [f32; 2],
        _: *const [f32; 2],
    ) {
        unsafe { out.write([1.; 2]) }
    }

    #[test]
    fn auto_keeps_origin_and_density_matches_composed_bounds() {
        for size in [
            [1920, 1200],
            [2560, 1600],
            [3840, 2400],
            [2560, 1080],
            [3440, 1440],
            [3840, 1600],
            [5120, 1440],
        ] {
            let scale = design_scale(size);
            for p in EDGES.into_iter().chain([CAPTIONS, MAP_CORNER]) {
                let r = native(size, p);
                assert_eq!(placed(0, size, [0.95; 2], p, r), Some(r));
                let d = Density {
                    params: 1,
                    authored: p.size,
                    slot: [r.w, r.h],
                    scale,
                };
                let expected = (scale < 1.).then_some([scale; 2]);
                let child = d.child_size();
                for avail in [child, child.map(|v| v * scale)] {
                    assert_eq!(d.correction(avail, child, [1.; 2]), expected);
                }
                if p.size == [928., 930.] {
                    assert_eq!(child, [928., 920.]);
                    assert!(close(d.slot[1] - child[1] * scale, 10. * scale));
                    assert!(d.correction(child, p.size, [1.; 2]).is_none());
                }
                assert!(d.correction(child, child, [0.75; 2]).is_none());
                assert!(
                    d.correction(p.size, [p.size[0] + 2., p.size[1]], [1.; 2])
                        .is_none()
                );
                assert!(d.correction([f32::NAN; 2], p.size, [1.; 2]).is_none());
            }
        }
        assert!(close(70. * design_scale([3440, 1440]), 46.66667));
        assert!(close(70. * design_scale([2560, 1080]), 35.));
        assert!(
            placed(
                0,
                [2560, 1440],
                [1.; 2],
                MAP_CORNER,
                native([2560, 1440], MAP_CORNER)
            )
            .is_none()
        );
    }

    #[repr(align(8))]
    struct Node([u8; 0x200]);
    impl Node {
        fn set<T: Copy>(&mut self, offset: usize, value: T) {
            assert!(offset + size_of::<T>() <= self.0.len());
            unsafe {
                self.0
                    .as_mut_ptr()
                    .add(offset)
                    .cast::<T>()
                    .write_unaligned(value)
            }
        }
    }

    // Reproduce the three native slots without reading any title memory.
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct ScaleFrame {
        out: [f32; 2],
        desired: [f32; 2],
        padding: [u8; 0xb0],
        available: [f32; 2],
    }

    impl ScaleFrame {
        fn resolve(&mut self, params: usize) -> [f32; 2] {
            unsafe {
                resolve_scale(
                    unit_scale,
                    params,
                    &mut self.out,
                    &self.available,
                    &self.desired,
                );
            }
            self.out
        }
    }

    #[test]
    fn scale_retries_only_in_the_same_frame_and_visit() {
        let img = TitleImage::new(0x1_4000_0000);
        let mut params = Node([0; 0x200]);
        params.set(0, img.rva(VIEWBOX_PARAMS));
        params.set(0x18, [0u32, 4]);
        let id = params.0.as_ptr() as usize;
        let mut view = Node([0; 0x200]);
        view.set(0xe8, id);
        let addr = view.0.as_ptr() as usize;
        let p = EDGES[0];
        let r = native([3440, 1440], p);
        let scale = design_scale([3440, 1440]);
        let read = || unsafe { density_for(img, addr, p, r, scale) };
        let mut frame = ScaleFrame {
            out: [0.; 2],
            desired: p.size,
            padding: [0; 0xb0],
            available: p.size,
        };
        let mut nested = frame;
        assert_eq!(frame.resolve(id), [1.; 2]);
        with_density(read(), || {
            assert_eq!(frame.resolve(id), [scale; 2]);
            // A recursive call with identical params and dimensions cannot
            // take a retry. A nested direct visit gets its own budget.
            assert_eq!(nested.resolve(id), [1.; 2]);
            with_density(read(), || assert_eq!(nested.resolve(id), [scale; 2]));
            with_density(None, || assert_eq!(frame.resolve(id), [1.; 2]));
            assert_eq!(nested.resolve(id), [1.; 2]);
            frame.available = p.size.map(|v| v * scale);
            assert_eq!(frame.resolve(id), [scale; 2]);
            frame.available = p.size;
            assert_eq!(frame.resolve(id), [scale; 2]);
            assert_eq!(frame.resolve(id), [scale; 2]);
            assert_eq!(frame.resolve(id), [1.; 2]);
        });
        // A shorter visit must discard its unused retries.
        with_density(read(), || assert_eq!(frame.resolve(id), [scale; 2]));
        assert!(PENDING.get().is_none());
        assert_eq!(frame.resolve(id), [1.; 2]);
        with_density(read(), || {
            assert_eq!(frame.resolve(id + 8), [1.; 2]);
            assert_eq!(frame.resolve(id), [1.; 2]);
        });
        with_density(read(), || {
            assert_eq!(frame.resolve(id), [scale; 2]);
            frame.desired[0] += 1.;
            assert_eq!(frame.resolve(id), [1.; 2]);
            frame.desired = p.size;
            assert_eq!(frame.resolve(id), [1.; 2]);
        });
        with_density(read(), || {
            // Swapping the equal input pairs violates the checked ABI.
            unsafe {
                resolve_scale(
                    unit_scale,
                    id,
                    &mut frame.out,
                    &frame.desired,
                    &frame.available,
                );
            }
            assert_eq!(frame.out, [1.; 2]);
            assert_eq!(frame.resolve(id), [1.; 2]);
        });
        params.set(0x1c, 2u32);
        assert!(read().is_none());
        params.set(0x1c, 4u32);
        params.set(0, img.rva(PANEL));
        assert!(read().is_none());
    }

    #[test]
    fn only_active_verified_hud_visits_move_and_forward_once() {
        // The native thunk receives its own context and child back. Record
        // what it would have consumed, without touching the actual widget.
        unsafe extern "system" fn record(context: usize, child: usize, rect: *const Rect) {
            unsafe {
                let state = &mut *(context as *mut (usize, usize, Rect));
                state.0 += 1;
                state.1 = child;
                state.2 = rect.read();
            }
        }
        let hook = Hook {
            image: TitleImage::new(0x1_4000_0000),
            output: [3440, 1440],
            mode: 1,
            layout: arrange,
            visit: record,
            scale: unit_scale,
        };
        let r = native(hook.output, MAP_CORNER);
        let mut received = (0usize, 0usize, r);
        let mut node = Node([0; 0x200]);
        node.set(0, hook.image.rva(VIEWBOX));
        node.set(0x48, MAP_CORNER.size);
        node.set(0x60, MAP_CORNER.align);
        let view = node.0.as_mut_ptr() as usize;
        let ctx = Context {
            hook: &hook,
            original: std::ptr::from_mut(&mut received) as usize,
            target: Target {
                view,
                group: Group::Radar,
            },
            safe: [0.95; 2],
        };
        let addr = std::ptr::from_ref(&ctx) as usize;
        unsafe { visit(addr, view, &r) };
        assert_eq!(received, (1, view, r));
        node.set(0x155, 1u8);
        let before = node.0;
        unsafe { visit(addr, view, &r) };
        assert_eq!((received.0, received.1), (2, view));
        assert!(close(received.2.x - r.x, 418.));
        assert_eq!(received.2.y, r.y);
        assert_eq!(node.0, before);
        assert!(close(r.x, 86.));
        node.set(0x60, [3u32, 3]);
        unsafe { visit(addr, view, &r) };
        assert_eq!(received, (3, view, r));
    }

    #[test]
    fn exact_hud_paths_exclude_map_and_menu_lookalikes() {
        assert_eq!(size_of::<Visitor>(), 32);
        assert_eq!(size_of::<Rect>(), 16);
        let img = TitleImage::new(0x1_4000_0000);
        for (slot, path) in [(MAP_CORNER, RADAR_PATH), (CAPTIONS, CAPTION_PATH)] {
            let mut nodes: Vec<_> = (0..path.len() + 2).map(|_| Node([0; 0x200])).collect();
            let links: Vec<_> = nodes
                .iter_mut()
                .map(|n| n.0.as_mut_ptr() as usize)
                .collect();
            for (i, table) in [SAFEZONE, VIEWBOX]
                .into_iter()
                .chain(path.iter().copied())
                .enumerate()
            {
                nodes[i].set(0, img.rva(table));
                if i + 1 < links.len() {
                    nodes[i].set(0x16c, 1u32);
                    nodes[i].set(0x170, links.as_ptr().wrapping_add(i + 1) as usize);
                }
            }
            // An extra sibling distinguishes MV_HUD from the single caption group.
            let mut views = [links[1], 0];
            if slot.group == Group::Radar {
                nodes[0].set(0x16c, 2u32);
                nodes[0].set(0x170, views.as_mut_ptr() as usize);
            }
            nodes[1].set(0x48, slot.size);
            nodes[1].set(0x60, slot.align);
            let zone = links[0];
            let view = links[1];
            assert_eq!(
                unsafe { identify(img, zone) },
                Some(Target {
                    view,
                    group: slot.group
                })
            );
            nodes.last_mut().unwrap().set(0, img.rva(PANEL));
            assert_eq!(unsafe { identify(img, zone) }, None);
            nodes[0].set(0x16c, 17u32);
            assert_eq!(unsafe { identify(img, zone) }, None);
        }
    }
}

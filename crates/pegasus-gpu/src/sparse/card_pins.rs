//! Pins of the reserved buffers on the card, written against the code before its rewrite: the
//! mappings one batch of ranges puts where it says (read back through buffers placed over the
//! heaps), and the bookkeeping of spans taken, sent, idle, unmapped and of buffers that end.

use super::queue::{Op, update};
use super::registry::{WORK_WAITING, lock as registry};
use super::tier::of as tier;
use super::{IDLE_US, Purpose, Reserved, TILE, counts, send};
use core::fmt::Write;
use std::sync::atomic::Ordering;
use windows::Win32::Foundation::{CloseHandle as close_handle, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

/// Runs `lists` on `queue` and waits for them.
fn run(host: &crate::host::Host, queue: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>]) {
    // SAFETY: closed lists whose resources the caller holds through the wait.
    unsafe {
        let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let event = CreateEventW(None, false, false, None).unwrap();
        let submitted = lists;
        queue.ExecuteCommandLists(submitted);
        queue.Signal(&fence, 1).unwrap();
        fence.SetEventOnCompletion(1, event).unwrap();
        let waited = WaitForSingleObject(event, 10_000);
        close_handle(event).unwrap();
        assert_eq!(waited, WAIT_OBJECT_0);
        let removed = host.device.GetDeviceRemovedReason();
        assert!(removed.is_ok(), "{removed:?}");
    }
}

fn buffer_desc(width: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    }
}

fn readback(host: &crate::host::Host, width: u64) -> ID3D12Resource {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a buffer.
    unsafe {
        host.device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_READBACK,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc(width),
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut made,
            )
            .unwrap();
    }
    made.unwrap()
}

/// Each tile of a read-back buffer: the byte all of it holds, or `x` where it is mixed.
fn tiles_of(buffer: &ID3D12Resource, tiles: u64) -> String {
    let mut data = std::ptr::null_mut();
    // SAFETY: a read-back buffer of `tiles` tiles, its copies finished.
    let bytes = unsafe {
        buffer.Map(0, None, Some(&mut data)).unwrap();
        std::slice::from_raw_parts(data.cast::<u8>(), (tiles * TILE) as usize).to_vec()
    };
    // SAFETY: mapped above.
    unsafe { buffer.Unmap(0, None) };
    bytes
        .chunks(TILE as usize)
        .map(|t| {
            if t.iter().all(|&b| b == t[0]) {
                format!("{}", t[0])
            } else {
                "x".into()
            }
        })
        .collect::<Vec<_>>()
        .join(",")
}

#[test]
#[ignore = "requires a D3D12 adapter with tiled resources tier 2"]
fn one_batch_maps_each_range_to_its_heap_place_on_hardware() {
    const N: u64 = 8;
    let host = crate::host::host().expect("a D3D12 host");
    if tier(&host.device) < D3D12_TILED_RESOURCES_TIER_2.0 {
        eprintln!("no tiled resources tier 2 here: nothing to pin");
        return;
    }
    // SAFETY: plain creation of a queue, buffers and heaps.
    let (queue, reserved, heaps, views) = unsafe {
        let queue: ID3D12CommandQueue = host
            .device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .unwrap();
        let mut reserved: Option<ID3D12Resource> = None;
        host.device
            .CreateReservedResource(
                &buffer_desc(N * TILE),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut reserved,
            )
            .unwrap();
        let mut heaps = Vec::new();
        let mut views = Vec::new();
        for _ in 0..2 {
            let mut heap: Option<ID3D12Heap> = None;
            host.device
                .CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: N * TILE,
                        Properties: D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        Alignment: 0,
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                    },
                    &mut heap,
                )
                .unwrap();
            let heap = heap.unwrap();
            let mut view: Option<ID3D12Resource> = None;
            host.device
                .CreatePlacedResource(
                    &heap,
                    0,
                    &buffer_desc(N * TILE),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut view,
                )
                .unwrap();
            views.push(view.unwrap());
            heaps.push(heap.clone());
        }
        (queue, reserved.unwrap(), heaps, views)
    };
    let pattern: Vec<u8> = (0..N * TILE).map(|i| (i / TILE + 1) as u8).collect();
    let (source, data) = host
        .upload_buffer(crate::hostmem::HostPool::Upload, N * TILE)
        .expect("an upload buffer");
    // SAFETY: the upload buffer is mapped and holds N tiles.
    unsafe {
        std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, pattern.len());
        source.Unmap(0, None);
    }
    let op = |tile: u32, count: u32, heap: Option<(usize, u32)>| Op {
        place: heap.map(|(h, at)| (heaps[h].clone(), at)),
        resource: reserved.clone(),
        tiles: count,
        tile,
    };
    // Ranges of both heaps, out of order, one of two tiles.
    let mut ops = vec![
        op(6, 1, Some((1, 7))),
        op(0, 2, Some((0, 5))),
        op(3, 1, Some((1, 0))),
        op(4, 1, Some((0, 1))),
    ];
    update(&queue, &mut ops);
    let list = host.new_list().unwrap();
    // SAFETY: an open list; both buffers live through the run.
    unsafe {
        list.d3d_list()
            .CopyBufferRegion(&reserved, 0, &source, 0, N * TILE)
    };
    list.close();
    run(host, &queue, &[Some(list.raw_d3d_list().cast().unwrap())]);

    let backs: Vec<ID3D12Resource> = (0..3).map(|_| readback(host, N * TILE)).collect();
    let list = host.new_list().unwrap();
    // SAFETY: as above.
    unsafe {
        let cmd = list.d3d_list();
        cmd.CopyBufferRegion(&backs[0], 0, &reserved, 0, N * TILE);
        cmd.CopyBufferRegion(&backs[1], 0, &views[0], 0, N * TILE);
        cmd.CopyBufferRegion(&backs[2], 0, &views[1], 0, N * TILE);
    }
    list.close();
    run(host, &queue, &[Some(list.raw_d3d_list().cast().unwrap())]);
    assert_eq!(tiles_of(&backs[0], N), "1,2,0,4,5,0,7,0");
    assert_eq!(tiles_of(&backs[1], N), "0,5,0,0,0,1,2,0");
    assert_eq!(tiles_of(&backs[2], N), "4,0,0,0,0,0,0,7");

    // Two ranges to NULL in one batch: they read zeros from then on, the rest as before.
    let mut ops = vec![op(3, 1, None), op(0, 1, None)];
    update(&queue, &mut ops);
    let back = readback(host, N * TILE);
    let list = host.new_list().unwrap();
    // SAFETY: as above.
    unsafe {
        list.d3d_list()
            .CopyBufferRegion(&back, 0, &reserved, 0, N * TILE)
    };
    list.close();
    run(host, &queue, &[Some(list.raw_d3d_list().cast().unwrap())]);
    assert_eq!(tiles_of(&back, N), "0,2,0,0,5,0,7,0");
}

/// What the registry holds of buffer `id`, and the counts of `class`.
fn look(text: &mut String, label: &str, id: u64, class: Purpose) {
    let r = registry();
    let _ = write!(text, "\n{label}:");
    match r.buffers.get(&id) {
        Some(e) => {
            let _ = write!(text, " dead {}", e.ended);
            for (c, k) in &e.chunks {
                let _ = write!(
                    text,
                    " {c}:{}{}{}",
                    k.users,
                    if k.sent { "m" } else { "t" },
                    if k.idle_since.is_some() { "i" } else { "" }
                );
            }
        }
        None => {
            let _ = write!(text, " gone");
        }
    }
    let to_map: Vec<u32> = r
        .unsent
        .iter()
        .filter(|(b, _)| *b == id)
        .map(|&(_, c)| c)
        .collect();
    let idle: Vec<u32> = r
        .went_idle
        .iter()
        .filter(|(_, b, _)| *b == id)
        .map(|&(_, _, c)| c)
        .collect();
    let n = counts::of(class);
    let _ = write!(
        text,
        " to map {to_map:?} idle {idle:?} dead list {} pending {} | buffers {} reserved {:x} held {:x} mapped {} maps {} unmaps {}",
        r.ended.contains(&id),
        WORK_WAITING.load(Ordering::Relaxed),
        n.buffers.load(Ordering::Relaxed),
        n.reserved.load(Ordering::Relaxed),
        n.held.load(Ordering::Relaxed),
        n.mapped.load(Ordering::Relaxed),
        n.maps.swap(0, Ordering::Relaxed),
        n.unmaps.swap(0, Ordering::Relaxed),
    );
}

#[test]
#[ignore = "requires a D3D12 adapter with tiled resources tier 2"]
fn spans_are_mapped_idle_and_unmapped_through_send_on_hardware() {
    let host = crate::host::host().expect("a D3D12 host");
    if tier(&host.device) < D3D12_TILED_RESOURCES_TIER_2.0 {
        eprintln!("no tiled resources tier 2 here: nothing to pin");
        return;
    }
    let mut text = String::new();
    let state = D3D12_RESOURCE_STATE_COMMON;
    let _ = write!(
        text,
        "refused {} {} {}",
        Reserved::make(TILE, 0, state, Purpose::Geometry).is_none(),
        Reserved::make(TILE, TILE + 1, state, Purpose::Geometry).is_none(),
        Reserved::make(u64::MAX - 5, TILE, state, Purpose::Geometry).is_none(),
    );
    let chunk = 2 * TILE;
    let g = Reserved::make(5 * chunk - 100, chunk, state, Purpose::Geometry)
        .expect("a reserved buffer");
    let _ = write!(text, " width {:x}", g.width);
    let gid = g.id;
    let s1 = g.span(0, 0).unwrap();
    let s2 = g.span(chunk + 5, 2 * chunk).unwrap();
    let s3 = g.span(5 * chunk - 1, 99).unwrap();
    let _ = write!(
        text,
        " spans {:?} {:?} {:?} past the end {}",
        s1.held_chunks().1..=s1.held_chunks().2,
        s2.held_chunks().1..=s2.held_chunks().2,
        s3.held_chunks().1..=s3.held_chunks().2,
        g.span(5 * chunk, 1).is_none()
    );
    look(&mut text, "taken", gid, Purpose::Geometry);
    send(host);
    look(&mut text, "sent", gid, Purpose::Geometry);
    let s4 = g.span(1, 1).unwrap();
    drop(s1);
    drop(s2);
    look(&mut text, "two spans dropped", gid, Purpose::Geometry);
    send(host);
    look(
        &mut text,
        "sent before the idle time",
        gid,
        Purpose::Geometry,
    );
    let s5 = g.span(2 * chunk, 1).unwrap();
    look(&mut text, "chunk 2 used again", gid, Purpose::Geometry);
    std::thread::sleep(std::time::Duration::from_micros(IDLE_US + 100_000));
    send(host);
    look(
        &mut text,
        "sent after the idle time",
        gid,
        Purpose::Geometry,
    );
    drop(s5);

    // A buffer whose chunks were taken and let go before any send gives them back at once;
    // one that ends with chunks mapped has them mapped to NULL at the next send.
    let t = Reserved::make(3 * TILE, TILE, state, Purpose::Structures).expect("a reserved buffer");
    let tid = t.id;
    let whole = t.span(0, 3 * TILE).unwrap();
    look(&mut text, "structures taken", tid, Purpose::Structures);
    drop(whole);
    look(
        &mut text,
        "structures let go unsent",
        tid,
        Purpose::Structures,
    );
    let part = t.span(TILE, 1).unwrap();
    send(host);
    look(&mut text, "structures sent", tid, Purpose::Structures);
    drop(part);
    drop(t);
    look(&mut text, "structures ended", tid, Purpose::Structures);
    send(host);
    look(
        &mut text,
        "structures ended and sent",
        tid,
        Purpose::Structures,
    );

    drop(s3);
    drop(s4);
    drop(g);
    look(&mut text, "geometry ended", gid, Purpose::Geometry);
    send(host);
    look(&mut text, "geometry ended and sent", gid, Purpose::Geometry);
    // SAFETY: a plain query.
    unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
    let fnv = text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    assert_eq!(fnv, 7451921166333339838, "{text}");
}

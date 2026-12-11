//! Tests of the clamp: its tables and the shader's agreement with them,
//! that the shader compiles, and (with a D3D12 device) what it writes.

use super::*;

/// The clamp's shader writes as many parts as the layer executes.
#[test]
fn the_clamps_parts_are_the_layers() {
    let declared = SOURCE
        .lines()
        .map(str::trim_start)
        .find(|text| text.starts_with("static const uint SPLIT"))
        .expect("the shader's SPLIT");
    let parts: u32 = declared
        .split_once('=')
        .map(|(_, value)| value.trim().trim_end_matches(';').trim())
        .and_then(|value| value.parse().ok())
        .expect("a number");
    assert_eq!(parts, SPLIT);
}

/// The parts hold the largest records of [`OVER`] at a 3840x2160 scene:
/// the final gather's 8 groups for each 16x16 tile, and a group for each
/// 8x8 tile of the resolves.
#[test]
fn the_parts_hold_the_listed_records_at_a_2160p_scene() {
    let most = u64::from(SPLIT) * u64::from(PART);
    assert_eq!(most, 262_140);
    assert!(most >= 8 * (3840 / 16) * (2160 / 16));
    assert!(most >= (3840 / 8) * (2160 / 8));
    // Below the most groups the clamp lets one dispatch run (its GROUPS).
    assert!(most <= 1 << 20);
    assert_eq!(u64::from(SPLIT) * PART_BYTES, 48);
}

/// The lists are searched by halves.
#[test]
fn the_lists_of_programs_are_in_order() {
    assert!(OVER.windows(2).all(|w| w[0] < w[1]));
    assert!(BOUNDED.windows(2).all(|w| w[0].0 < w[1].0));
    assert!(OVER.iter().all(|h| bounded(h).is_none()));
}

/// The shader keeps the group-wide budget charge and compiles.
#[test]
fn the_shader_compiles_and_charges_once_per_group() {
    // One atomic per group for the record count and the changed count, not
    // one per record.
    for present in [
        "InterlockedAdd(budget[6], n, was)",
        "InterlockedAdd(budget[5], changed_count, was)",
        "if (c > BUDGET - total_cost) {\n                total_cost = BUDGET + 1u;\n                break;\n            }",
    ] {
        assert!(SOURCE.contains(present), "missing: {present}");
    }
    for absent in [
        "InterlockedAdd(budget[6], 1u",
        "InterlockedAdd(budget[5], 1u",
    ] {
        assert!(!SOURCE.contains(absent), "present: {absent}");
    }

    let text = SOURCE.as_bytes();
    let mut bytecode: Option<ID3DBlob> = None;
    let mut messages: Option<ID3DBlob> = None;
    // SAFETY: the static source and the literal names outlive the call.
    let compiled = unsafe {
        D3DCompile(
            text.as_ptr().cast(),
            text.len(),
            windows::core::PCSTR::null(),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut bytecode,
            Some(&mut messages),
        )
    };
    assert!(
        compiled.is_ok(),
        "indirect clamp shader failed to compile: {compiled:?}"
    );
    let program = bytecode.expect("compiled DXBC blob");
    // SAFETY: the blob is alive.
    assert!(!unsafe { blob_bytes(&program) }.is_empty());
}

/// The clamp run on a device over five layouts, its output read back from
/// mapped memory.
mod on_device {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::Interface;

    use super::super::{ClampPso, IN_PARTS, SOURCE, build, record_clamp};

    /// The shader against a reference text and against recorded digests.
    mod proof;

    /// A buffer the CPU writes and reads back and the shader reads and
    /// writes, zeroed, with its words mapped.
    struct Shared {
        buffer: ID3D12Resource,
        words: *mut u32,
    }

    impl Shared {
        fn new(device: &ID3D12Device, bytes: u64) -> Shared {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            let mut mapped = std::ptr::null_mut();
            // SAFETY: creation and mapping of a CPU-visible UAV buffer.
            unsafe {
                device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut made,
                    )
                    .expect("a committed buffer");
                let buffer = made.expect("a buffer");
                buffer.Map(0, None, Some(&mut mapped)).expect("Map failed");
                std::ptr::write_bytes(mapped.cast::<u8>(), 0, bytes as usize);
                Shared {
                    buffer,
                    words: mapped.cast(),
                }
            }
        }

        fn write(&self, word: usize, value: u32) {
            // SAFETY: tests index inside the buffer they sized.
            unsafe { *self.words.add(word) = value }
        }

        fn read(&self, word: usize) -> u32 {
            // SAFETY: as in `set`; read after the GPU finished.
            unsafe { *self.words.add(word) }
        }

        fn gpu_address(&self) -> u64 {
            // SAFETY: a live buffer.
            unsafe { self.buffer.GetGPUVirtualAddress() }
        }
    }

    /// One clamp's buffers: records in, records out, budget words.
    struct Case {
        records: Shared,
        out: Shared,
        budget: Shared,
    }

    impl Case {
        fn new(device: &ID3D12Device, record_bytes: u64) -> Case {
            Case {
                records: Shared::new(device, record_bytes),
                out: Shared::new(device, record_bytes),
                budget: Shared::new(device, 256),
            }
        }

        fn record(
            &self,
            clamp: &ClampPso,
            cmd: &ID3D12GraphicsCommandList,
            layout: (u32, u32, u32),
            flags: u32,
        ) -> bool {
            record_clamp(
                clamp,
                cmd,
                (&self.out.buffer, 0),
                self.budget.gpu_address(),
                (&self.records.buffer, 0),
                None,
                layout,
                flags,
            )
        }

        fn out_pair(&self, word: usize) -> (u32, u32) {
            (self.out.read(word), self.out.read(word + 1))
        }

        fn out_triple(&self, word: usize) -> (u32, u32, u32) {
            (
                self.out.read(word),
                self.out.read(word + 1),
                self.out.read(word + 2),
            )
        }
    }

    /// Runs `cmd` on a new direct queue of `device` and waits for it.
    fn run(device: &ID3D12Device, queue: &ID3D12CommandQueue, cmd: &ID3D12GraphicsCommandList) {
        // SAFETY: plain submission and fence wait.
        unsafe {
            cmd.Close().expect("Close");
            queue.ExecuteCommandLists(&[Some(cmd.cast().unwrap())]);
            let fence = device
                .CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
                .expect("a fence");
            let done = CreateEventW(None, false, false, None).expect("CreateEventW");
            queue.Signal(&fence, 1).expect("a signal");
            fence
                .SetEventOnCompletion(1, done)
                .expect("SetEventOnCompletion");
            WaitForSingleObject(done, INFINITE);
            let _ = CloseHandle(done);
        }
    }

    #[test]
    #[ignore = "needs a D3D12 device"]
    fn the_clamp_runs_bit_exact_on_a_device() {
        let mut found: Option<ID3D12Device> = None;
        // SAFETY: device creation on the default adapter.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut found) }
            .expect("a D3D12 device on the default adapter");
        let device = found.expect("D3D12 device");
        let clamp = build(&device, SOURCE).expect("compile clamp pipeline");

        // Draws over two groups: 70 records, the sixth a slot never filled
        // (2^24 vertices), the rest 100 vertices x 3 instances; the fast path.
        let draws = Case::new(&device, 4096);
        for i in 0..70usize {
            let (count, instances) = if i == 5 { (1 << 24, 1) } else { (100, 3) };
            draws.records.write(i * 4, count);
            draws.records.write(i * 4 + 1, instances);
            draws.records.write(i * 4 + 2, 7);
            draws.records.write(i * 4 + 3, 11);
        }

        // One group that meets a nearly full budget: the slow path, in lane
        // order. The fourth record is empty.
        let saturate = Case::new(&device, 256);
        for i in 0..4u32 {
            let (count, instances) = if i == 3 { (0, 0) } else { (500, 2) };
            let at = i as usize * 4;
            saturate.records.write(at, count);
            saturate.records.write(at + 1, instances);
            saturate.records.write(at + 2, i);
            saturate.records.write(at + 3, i + 10);
        }
        saturate.budget.write(0, (1u32 << 27) - 2_500);

        // One dispatch of 115,200 groups in x, written in parts.
        let parts = Case::new(&device, 256);
        for (word, value) in [115_200, 1, 1].into_iter().enumerate() {
            parts.records.write(word, value);
        }

        // Mesh dispatches (kind 10): 10 and 50 groups, then an unfilled slot.
        let mesh = Case::new(&device, 256);
        for (record, groups) in [10, 50, u32::MAX].into_iter().enumerate() {
            mesh.records.write(record * 3, groups);
            mesh.records.write(record * 3 + 1, 1);
            mesh.records.write(record * 3 + 2, 1);
        }

        // 64 draws of 2^26 instances each: the budget saturates after two.
        let wrap = Case::new(&device, 4096);
        for record in 0..64u32 {
            let at = record as usize * 4;
            wrap.records.write(at, 1);
            wrap.records.write(at + 1, 1u32 << 26);
            wrap.records.write(at + 2, record);
            wrap.records.write(at + 3, record + 1);
        }

        // SAFETY: plain creation of a direct queue and list.
        let (queue, cmd) = unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("a direct queue");
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("a command allocator");
            let cmd: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .expect("a command list");
            (queue, cmd)
        };
        assert!(draws.record(&clamp, &cmd, (0, 16, 70), 0));
        assert!(saturate.record(&clamp, &cmd, (0, 16, 4), 0));
        assert!(parts.record(&clamp, &cmd, (2, 12, 1), IN_PARTS));
        assert!(mesh.record(&clamp, &cmd, (10, 12, 3), 0));
        assert!(wrap.record(&clamp, &cmd, (0, 16, 64), 0));
        run(&device, &queue, &cmd);

        let words = |c: &Case, w: usize| c.budget.read(w);

        assert_eq!(
            (
                draws.out.read(0),
                draws.out.read(1),
                draws.out.read(2),
                draws.out.read(3)
            ),
            (100, 3, 7, 11)
        );
        assert_eq!(draws.out_pair(5 * 4), (0, 0));
        assert_eq!(draws.out_pair(69 * 4), (100, 3));
        assert_eq!(words(&draws, 0), 69 * 300);
        assert_eq!(
            words(&draws, 1),
            0,
            "non-mesh dispatch must not touch largest_asked"
        );
        assert_eq!(
            words(&draws, 2),
            0,
            "non-mesh dispatch must not touch all_asked"
        );
        assert_eq!(words(&draws, 5), 1, "only sentinel draw changed");
        assert_eq!(words(&draws, 6), 70, "all 70 draw records counted");

        assert_eq!(saturate.out_pair(0), (500, 2));
        assert_eq!(saturate.out_pair(4), (500, 2));
        assert_eq!(saturate.out_pair(8), (0, 0));
        assert_eq!(saturate.out_pair(12), (0, 0));
        assert_eq!(
            words(&saturate, 0),
            1u32 << 27,
            "budget should saturate cleanly"
        );
        assert_eq!(words(&saturate, 5), 1, "only record 2 overflowed");
        assert_eq!(words(&saturate, 6), 4, "all 4 records counted");

        assert_eq!(parts.out_triple(0), (65_535, 1, 1));
        assert_eq!(parts.out_triple(3), (49_665, 1, 1));
        assert_eq!(words(&parts, 0), 115_200 * 64);
        assert_eq!(words(&parts, 5), 0);
        assert_eq!(words(&parts, 6), 1);

        assert_eq!(mesh.out_triple(0), (10, 1, 1));
        assert_eq!(mesh.out_triple(3), (50, 1, 1));
        assert_eq!(mesh.out_triple(6), (0, 0, 0));
        assert_eq!(words(&mesh, 0), 60 * 128);
        assert_eq!(words(&mesh, 1), 50, "largest_asked = 50");
        assert_eq!(words(&mesh, 2), 60, "all_asked = 10 + 50");
        assert_eq!(words(&mesh, 5), 1, "1 mesh sentinel record changed");
        assert_eq!(words(&mesh, 6), 3, "all 3 mesh records counted");

        for record in 0..64usize {
            let want = if record < 2 { (1, 1u32 << 26) } else { (0, 0) };
            assert_eq!(
                wrap.out_pair(record * 4),
                want,
                "record {record} of 64 draws of 2^26 instances"
            );
        }
        assert_eq!(
            words(&wrap, 0),
            1u32 << 27,
            "budget must saturate at BUDGET"
        );
        assert_eq!(
            words(&wrap, 5),
            62,
            "records 2..64 (62 records) must be clamped"
        );
        assert_eq!(words(&wrap, 6), 64, "all 64 records counted");
    }
}

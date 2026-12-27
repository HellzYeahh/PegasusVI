//! Pins what the swap chain is made with: the format a presented texture is copied into, the
//! chain's and each present's flags with and without tearing, the size the overlay reads, the
//! states counted as writes, and the window checks. Written against the code before it moved out
//! of `host.rs`; the expected values are that code's.

use super::*;

/// Every format number the swap chain accepts, with the format it is copied into.
const ACCEPTED: [(i32, DXGI_FORMAT); 18] = [
    (9, DXGI_FORMAT_R16G16B16A16_FLOAT),
    (10, DXGI_FORMAT_R16G16B16A16_FLOAT),
    (11, DXGI_FORMAT_R16G16B16A16_FLOAT),
    (12, DXGI_FORMAT_R16G16B16A16_FLOAT),
    (13, DXGI_FORMAT_R16G16B16A16_FLOAT),
    (14, DXGI_FORMAT_R16G16B16A16_FLOAT),
    (23, DXGI_FORMAT_R10G10B10A2_UNORM),
    (24, DXGI_FORMAT_R10G10B10A2_UNORM),
    (25, DXGI_FORMAT_R10G10B10A2_UNORM),
    (27, DXGI_FORMAT_R8G8B8A8_UNORM),
    (28, DXGI_FORMAT_R8G8B8A8_UNORM),
    (29, DXGI_FORMAT_R8G8B8A8_UNORM),
    (30, DXGI_FORMAT_R8G8B8A8_UNORM),
    (31, DXGI_FORMAT_R8G8B8A8_UNORM),
    (32, DXGI_FORMAT_R8G8B8A8_UNORM),
    (87, DXGI_FORMAT_B8G8R8A8_UNORM),
    (90, DXGI_FORMAT_B8G8R8A8_UNORM),
    (91, DXGI_FORMAT_B8G8R8A8_UNORM),
];

#[test]
fn swap_format_per_format_number() {
    for number in -4..=300 {
        let wanted = ACCEPTED
            .iter()
            .find(|(accepted, _)| *accepted == number)
            .map(|(_, format)| *format);
        assert_eq!(swap_format(DXGI_FORMAT(number)), wanted, "format {number}");
    }
    assert_eq!(swap_format(DXGI_FORMAT(i32::MAX)), None);
    assert_eq!(swap_format(DXGI_FORMAT(i32::MIN)), None);
}

#[test]
fn chain_and_present_flags_follow_tearing_and_waitable() {
    // The only test that writes the switches; both are restored before exit.
    let before_tearing = TEARING.load(Ordering::Relaxed);
    let before_waitable = WAITABLE_SWAPCHAIN.load(Ordering::Relaxed);

    assert_eq!(swap_chain_flags_for(false, false).0, 0);
    assert_eq!(
        swap_chain_flags_for(false, true),
        DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT
    );
    assert_eq!(swap_chain_flags_for(false, true).0, 0x40);
    assert_eq!(
        swap_chain_flags_for(true, false),
        DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING
    );
    assert_eq!(swap_chain_flags_for(true, false).0, 0x800);
    assert_eq!(swap_chain_flags_for(true, true).0, 0x840);

    for (tearing, waitable, expected_chain, expected_present) in [
        (false, false, 0x0, 0x0),
        (false, true, 0x40, 0x0),
        (true, false, 0x800, 0x200),
        (true, true, 0x840, 0x200),
        (false, false, 0x0, 0x0),
    ] {
        TEARING.store(tearing, Ordering::Relaxed);
        WAITABLE_SWAPCHAIN.store(waitable, Ordering::Relaxed);
        let (chain, present) = (swap_chain_flags(), present_flags());
        assert_eq!(
            chain.0, expected_chain,
            "tearing={tearing}, waitable={waitable}"
        );
        assert_eq!(
            present.0, expected_present,
            "tearing={tearing}, waitable={waitable}"
        );
    }
    TEARING.store(before_tearing, Ordering::Relaxed);
    WAITABLE_SWAPCHAIN.store(before_waitable, Ordering::Relaxed);
}

#[test]
fn swap_chain_buffers_and_latency_scale_across_vram_and_fg() {
    assert_eq!(BUFFERS, 3);
    assert_eq!(MAX_SWAPCHAIN_LATENCY, 2);
    assert_eq!(PRESENT_BUFFERS_LOW_VRAM, 3);
    assert_eq!(PRESENT_BUFFERS_STANDARD, 3);
    // All swap-chain modes use 3 triple-buffered flip-discard buffers (zero FG bloat).
    assert_eq!(swap_chain_buffer_count(false, true), 3);
    assert_eq!(swap_chain_buffer_count(true, true), 3);
    assert_eq!(swap_chain_buffer_count(false, false), 3);
    assert_eq!(swap_chain_buffer_count(true, false), 3);
    // VSync defaults off with tearing VRR enabled when tearing is supported.
    assert!(!swap_chain_settings::vsync_enabled());
    assert_eq!(
        swap_chain_settings::present_sync_and_flags(false, true),
        (0, DXGI_PRESENT_ALLOW_TEARING)
    );
    assert_eq!(
        swap_chain_settings::present_sync_and_flags(false, false),
        (0, DXGI_PRESENT(0))
    );
    assert_eq!(
        swap_chain_settings::present_sync_and_flags(true, true),
        (1, DXGI_PRESENT(0))
    );
    assert_eq!(
        swap_chain_settings::present_sync_and_flags(true, false),
        (1, DXGI_PRESENT(0))
    );
    // Dedicated VRAM classifier still identifies <= 10 GiB cards cleanly.
    assert!(!swap_chain_is_low_vram(0, false));
    assert!(swap_chain_is_low_vram(0, true));
    assert!(swap_chain_is_low_vram(8 << 30, false));
    assert!(swap_chain_is_low_vram(10 << 30, false));
    assert!(!swap_chain_is_low_vram((10 << 30) + 1, false));
    assert!(!swap_chain_is_low_vram(12 << 30, false));
    assert!(!swap_chain_is_low_vram(32 << 30, false));
    assert!(swap_chain_is_low_vram(32 << 30, true));
    for (buffers, expected_lat) in [(3, 2), (4, 3), (5, 4), (6, 5)] {
        let lat = swap_chain_max_latency(buffers);
        assert_eq!(lat, expected_lat);
        assert!(lat < buffers);
    }
}

#[test]
fn present_size_reads_width_then_height() {
    // Only this test writes the size; it is put back as it was.
    let before = present_size();
    for (width, height) in [
        (0, 0),
        (2560, 1440),
        (3840, 2160),
        (1, u32::MAX),
        (u32::MAX, 7),
    ] {
        PRESENT_SIZE[0].store(width, Ordering::Relaxed);
        PRESENT_SIZE[1].store(height, Ordering::Relaxed);
        assert_eq!(present_size(), [width, height]);
    }
    PRESENT_SIZE[0].store(before[0], Ordering::Relaxed);
    PRESENT_SIZE[1].store(before[1], Ordering::Relaxed);
}

#[test]
fn write_states_are_the_writing_bits() {
    assert_eq!(WRITE_STATES, 0x00ca_151c);
    for bit in 0..32 {
        let state = 1u32 << bit;
        let reads = use_class(state) == TEXTURE_READ;
        assert_eq!(reads, WRITE_STATES & state == 0, "state bit {bit}");
    }
}

#[test]
fn window_checks_without_a_window() {
    assert!(!window_alive(HWND(std::ptr::null_mut())));
    assert!(!window_alive(HWND(0x7fff_fff0usize as *mut _)));
    // A test process shows no window of its own.
    assert_eq!(title_window(), None);
}

#[test]
fn compile_returns_bytecode_or_the_error() {
    use windows::core::s;
    let source = "RWStructuredBuffer<uint> o : register(u0);\n\
                  [numthreads(1, 1, 1)] void main(uint3 i : SV_DispatchThreadID) { o[i.x] = i.x; }\n";
    let code = compile(source, s!("main"), s!("cs_5_1")).expect("a plain compute shader compiles");
    assert_eq!(&code[..4], b"DXBC");
    // A missing entry point and broken text both fail.
    assert!(compile(source, s!("absent"), s!("cs_5_1")).is_err());
    assert!(compile("this is not HLSL", s!("main"), s!("cs_5_1")).is_err());
}

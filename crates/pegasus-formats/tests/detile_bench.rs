//! Throughput microbenchmarks for RDNA2/GFX10.3 texture tiling and detiling.
//!
//! Run with:
//! `cargo test --release -p pegasus-formats --test detile_bench -- --ignored --nocapture`

use std::hint;
use std::time::Instant;

use pegasus_formats::texture::{Desc as SurfaceDesc, Dimension, Layout, Swizzle};

const SAMPLE_PASSES: usize = 15;

#[derive(Clone, Copy)]
enum MipSelection {
    BaseOnly,
    FullChain,
    MaxWidth(u32),
}

struct BenchCase {
    title: &'static str,
    surface: SurfaceDesc,
    selection: MipSelection,
    batch_iters: usize,
}

fn tex2d(
    width: u32,
    height: u32,
    mips: u32,
    bpe: u32,
    block: u32,
    swizzle: Swizzle,
) -> SurfaceDesc {
    SurfaceDesc {
        dimension: Dimension::Tex2d,
        width,
        height,
        depth: 1,
        mips,
        element_bytes: bpe,
        block,
        samples: 1,
        swizzle,
    }
}

fn populate_pseudorandom(dst: &mut [u8], seed: u64) {
    let mut prng = seed;
    for chunk in dst.chunks_mut(8) {
        prng = prng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = prng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let word_bytes = (z ^ (z >> 31)).to_le_bytes();
        chunk.copy_from_slice(&word_bytes[..chunk.len()]);
    }
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    let idx = ((sorted.len().saturating_sub(1)) as f64 * q).round() as usize;
    sorted[idx]
}

fn format_quantiles(mut samples: [f64; SAMPLE_PASSES]) -> String {
    samples.sort_by(f64::total_cmp);
    format!(
        "{:9.2} ({:.2}-{:.2})",
        quantile(&samples, 0.5),
        quantile(&samples, 0.1),
        quantile(&samples, 0.9)
    )
}

#[test]
#[ignore = "benchmark"]
fn bench_detile_and_tile_medians() {
    let suite = [
        BenchCase {
            title: "4K BC7 64KB_S mip0",
            surface: tex2d(4096, 4096, 1, 16, 4, Swizzle::SW_64KB_S),
            selection: MipSelection::BaseOnly,
            batch_iters: 8,
        },
        BenchCase {
            title: "4K BC1 64KB_S mip0",
            surface: tex2d(4096, 4096, 1, 8, 4, Swizzle::SW_64KB_S),
            selection: MipSelection::BaseOnly,
            batch_iters: 16,
        },
        BenchCase {
            title: "2K RGBA8 64KB_S mip0",
            surface: tex2d(2048, 2048, 1, 4, 1, Swizzle::SW_64KB_S),
            selection: MipSelection::BaseOnly,
            batch_iters: 8,
        },
        BenchCase {
            title: "2K R8 64KB_S mip0",
            surface: tex2d(2048, 2048, 1, 1, 1, Swizzle::SW_64KB_S),
            selection: MipSelection::BaseOnly,
            batch_iters: 16,
        },
        BenchCase {
            title: "2K RGBA8 64KB_D mip0",
            surface: tex2d(2048, 2048, 1, 4, 1, Swizzle::SW_64KB_D),
            selection: MipSelection::BaseOnly,
            batch_iters: 8,
        },
        BenchCase {
            title: "1K BC7 4KB_S mip0",
            surface: tex2d(1024, 1024, 1, 16, 4, Swizzle::SW_4KB_S),
            selection: MipSelection::BaseOnly,
            batch_iters: 64,
        },
        BenchCase {
            title: "4K BC7 64KB_S all 13 mips",
            surface: tex2d(4096, 4096, 13, 16, 4, Swizzle::SW_64KB_S),
            selection: MipSelection::FullChain,
            batch_iters: 8,
        },
        BenchCase {
            title: "2K RGBA8 64KB_S all 12 mips",
            surface: tex2d(2048, 2048, 12, 4, 1, Swizzle::SW_64KB_S),
            selection: MipSelection::FullChain,
            batch_iters: 8,
        },
        BenchCase {
            title: "4K BC7 64KB_S mips <=64 wide",
            surface: tex2d(4096, 4096, 13, 16, 4, Swizzle::SW_64KB_S),
            selection: MipSelection::MaxWidth(64),
            batch_iters: 2000,
        },
        BenchCase {
            title: "2K RGBA8 64KB_S mips <=128 wide",
            surface: tex2d(2048, 2048, 12, 4, 1, Swizzle::SW_64KB_S),
            selection: MipSelection::MaxWidth(128),
            batch_iters: 2000,
        },
        BenchCase {
            title: "256 RGBA8 64KB_S all 9 mips",
            surface: tex2d(256, 256, 9, 4, 1, Swizzle::SW_64KB_S),
            selection: MipSelection::FullChain,
            batch_iters: 2000,
        },
        BenchCase {
            title: "256 BC7 4KB_S all 7 mips",
            surface: tex2d(256, 256, 7, 16, 4, Swizzle::SW_4KB_S),
            selection: MipSelection::FullChain,
            batch_iters: 2000,
        },
    ];

    eprintln!(
        "{:<34} {:>28} {:>28}",
        "workload", "detile us med (p10-p90)", "tile us med (p10-p90)"
    );
    for case in &suite {
        let geom = Layout::new(&case.surface).expect("benchmark layout");
        let mut swizzled = vec![0u8; geom.size as usize];
        populate_pseudorandom(&mut swizzled, 0xA5A5_1234_5678_9ABC);

        let mut staging: Vec<(u32, usize, usize, Vec<u8>)> = Vec::new();
        for (mip_idx, mip_info) in geom.mips.iter().enumerate() {
            let include = match case.selection {
                MipSelection::BaseOnly => mip_idx == 0,
                MipSelection::FullChain => true,
                MipSelection::MaxWidth(cap) => mip_info.width <= cap,
            };
            if include {
                let stride = (mip_info.width as usize * case.surface.element_bytes as usize)
                    .next_multiple_of(256);
                let slice_bytes = stride * mip_info.height as usize;
                staging.push((mip_idx as u32, stride, slice_bytes, vec![0u8; slice_bytes]));
            }
        }
        assert!(!staging.is_empty(), "case {} selected 0 mips", case.title);

        let mut detile_us = [0.0f64; SAMPLE_PASSES];
        let mut tile_us = [0.0f64; SAMPLE_PASSES];
        for pass in 0..SAMPLE_PASSES {
            let start = Instant::now();
            for _ in 0..case.batch_iters {
                for (level, stride, slice_bytes, dst_buf) in &mut staging {
                    geom.detile(
                        hint::black_box(&swizzled),
                        *level,
                        0,
                        hint::black_box(dst_buf),
                        *stride,
                        *slice_bytes,
                    )
                    .unwrap();
                }
            }
            detile_us[pass] = start.elapsed().as_secs_f64() * 1e6 / case.batch_iters as f64;

            let start = Instant::now();
            for _ in 0..case.batch_iters {
                for (level, stride, slice_bytes, src_buf) in &staging {
                    geom.tile(
                        hint::black_box(&mut swizzled),
                        *level,
                        0,
                        hint::black_box(src_buf),
                        *stride,
                        *slice_bytes,
                    )
                    .unwrap();
                }
            }
            tile_us[pass] = start.elapsed().as_secs_f64() * 1e6 / case.batch_iters as f64;
        }
        eprintln!(
            "{:<34} {:>28} {:>28}",
            case.title,
            format_quantiles(detile_us),
            format_quantiles(tile_us)
        );
    }
}

#[test]
#[ignore = "benchmark"]
fn bench_detile_per_mip_latency() {
    let profiles = [
        (
            "2K RGBA8 64KB_S",
            tex2d(2048, 2048, 12, 4, 1, Swizzle::SW_64KB_S),
        ),
        (
            "4K BC7 64KB_S",
            tex2d(4096, 4096, 13, 16, 4, Swizzle::SW_64KB_S),
        ),
    ];
    for (name, surface) in profiles {
        let geom = Layout::new(&surface).expect("valid surface");
        let mut swizzled = vec![0u8; geom.size as usize];
        populate_pseudorandom(&mut swizzled, 0xCAFE_BABE_1337_0001);

        for (level, mip_info) in geom.mips.iter().enumerate() {
            if mip_info.width > 256 {
                continue;
            }
            let stride =
                (mip_info.width as usize * surface.element_bytes as usize).next_multiple_of(256);
            let slice_bytes = stride * mip_info.height as usize;
            let mut linear_out = vec![0u8; slice_bytes];
            let reps = 20_000usize;
            let mut ns_samples = [0.0f64; SAMPLE_PASSES];
            for sample in &mut ns_samples {
                let start = Instant::now();
                for _ in 0..reps {
                    geom.detile(
                        hint::black_box(&swizzled),
                        level as u32,
                        0,
                        hint::black_box(&mut linear_out),
                        stride,
                        slice_bytes,
                    )
                    .unwrap();
                }
                *sample = start.elapsed().as_secs_f64() * 1e9 / reps as f64;
            }
            ns_samples.sort_by(f64::total_cmp);
            eprintln!(
                "{name} mip {level:2} {:4}x{:<4} detile {:8.1} ns",
                mip_info.width,
                mip_info.height,
                quantile(&ns_samples, 0.5)
            );
        }
    }
}

//! Offline corpus X-ray profiler for real title shaders stored in `created-shaders.bin`.
//! Run with: `cargo test --offline -p pegasus-shader --release corpus_xray -- --ignored --nocapture`

use std::collections::HashMap;
use std::path::Path;

use crate::emit::{set_host_max_wave, set_host_nvidia, shader, translate, validator::Validator};
use crate::{Container, HwStage, native_programs};

/// Top translated shaders from Scene A & Scene B (`CARD_TIMES=1`), with combined GPU ms weight.
const HOT_SHADERS: &[(&str, f64, &str)] = &[
    // Compute hotspots
    ("8bbcbda6008eaa37", 0.553, "CS_Gather_Classified_2"),
    ("915ed81ea580a276", 0.448, "CS_Gather_Classified_3"),
    ("c7feccae4e01e454", 0.409, "CS_Gather_Classified_0"),
    ("34fb51b8a0312e82", 0.303, "CS_ScreenProbes_TemporalResolve"),
    ("2dc364df5d3278b8", 0.231, "CS_FinalGather_0_1_1_0"),
    ("65de113e23fa4fdd", 0.225, "CS_ShadowRenderTiledMisc"),
    ("940c2635dc1312f4", 0.205, "CS_FinalGather_1_1_1_0"),
    ("31d703207b51549a", 0.177, "CS_ShadowRenderTiledMiscAlpha"),
    ("240cb516c1af0bc3", 0.170, "CS_ShadowRenderTiledMiscHair"),
    (
        "1d44a723bdebbf27",
        0.164,
        "CS_ShadowRenderTiledMiscHairAlpha",
    ),
    ("ef05293f6107fc99", 0.157, "CS_DensityShadowMapCheckerboard"),
    ("b74ef432b1989b12", 0.153, "CS_RaytracingResolve_a26571a0"),
    ("f0c91b4d2578f5bf", 0.150, "CS_GenerateMaterialMasks"),
    ("5a51983c7d66607b", 0.148, "CS_IrradianceCache_ShadeVerify"),
    (
        "6f225b641c5b0708",
        0.138,
        "CS_TransmissionVolumetrics_LocalLights",
    ),
    ("3b471c122be79b3e", 0.138, "CS_BatchCullMeshlets"),
    ("a5dcdb5ab74beaeb", 0.135, "CS_RaytracingResolve_a463d683"),
    (
        "47608b6c13152cd1",
        0.118,
        "CS_GenerateShadowMasksCheckerboard",
    ),
    // Pixel & Mesh hotspots (Scene A + B)
    ("6539386abadf88c7", 0.268, "PS_PropFoliageDeferred_33e09f97"),
    ("89a622617919c92a", 0.268, "MSNC_PropFoliageSkinDeferred"),
    ("64ea0f3428db6a24", 0.229, "PS_PropFoliageDeferred_490a951c"),
    ("adc5c689b0552cc2", 0.229, "MS_PropFoliageDeferred"),
    ("3084ebdc38f9b9ec", 0.226, "PS_CascadeShadows_texture"),
    ("ff2afa5e9a460ff0", 0.226, "MSNC_CascadeShadows_skinned"),
    ("d9fcb8a4425fc59b", 0.182, "PS_DeferredTexturedStdNC"),
    ("df4b2c7798c14c90", 0.182, "MS_TransformTerrainNormalTint"),
    ("02ff12078399abd9", 0.181, "PS_TexturedDeferred_11edf958"),
    ("56a84ca73fca9a9c", 0.181, "MST_TerrainTransform"),
    ("b0e293b1b8fa5a77", 0.179, "PS_DeferredTextured_a9c57b97"),
    ("fe660f2d6d57de76", 0.179, "MSNC_TransformSkinD"),
    ("43e24028d4a1faef", 0.168, "PS_DeferredTextured_c5fd36bb"),
    ("b7a81f5b96f4ca93", 0.168, "MS_TransformD_c5fd36bb"),
    ("9b330a4c15bc3e97", 0.172, "MSNC_CascadeShadows_depthOnly"),
    ("47ec43235084505f", 0.154, "PS_DeferredTextured_942fcba4"),
    ("903776ba469c8bac", 0.154, "MS_TransformD_942fcba4"),
    ("1cd9bc634417a981", 0.137, "TL_PS_PBR_MATERIAL_STANDARD"),
    ("48e74d16cbfa45e3", 0.135, "TL_PS_NoDir_PBR_STANDARD"),
    ("26319e68357cef57", 0.183, "PS_DeferredTextured_aa5a1a1b"),
    ("bad29c92addfa881", 0.183, "MS_Transform_0c91b99b"),
    ("cf7742ebb4352857", 0.127, "MST_CascadeShadows_PNTri"),
    ("19acd330dacc8f32", 0.119, "PS_VehicleDeferred"),
    ("0a2ea81ca59d6510", 0.119, "MSR_VehicleTransformSkinD"),
];

fn load_hot_containers(path: &Path) -> HashMap<String, Vec<u8>> {
    let want: std::collections::HashSet<&str> = HOT_SHADERS.iter().map(|&(h, _, _)| h).collect();
    let bytes = std::fs::read(path).expect("read created-shaders.bin");
    assert!(bytes.starts_with(b"VICPSHD1"), "bad magic");
    let mut rest = &bytes[8..];
    let mut found = HashMap::new();
    while let Some((hdr, after_hdr)) = rest.split_at_checked(4) {
        let len = u32::from_le_bytes(hdr.try_into().unwrap()) as usize;
        let Some((slice, tail)) = after_hdr.split_at_checked(len) else {
            break;
        };
        rest = tail;
        let hash = blake3::hash(slice).to_hex()[..16].to_owned();
        if want.contains(hash.as_str()) {
            found.insert(hash, slice.to_vec());
        }
    }
    found
}

#[test]
#[ignore = "offline hot-shader corpus profiler"]
fn corpus_xray_hot_shaders() {
    set_host_nvidia(true);
    set_host_max_wave(32);

    let bin_path = std::env::var("PEGASUS_CORPUS_BIN")
        .unwrap_or_else(|_| r"cache\pipelines\created-shaders.bin".to_owned());
    let bin = Path::new(&bin_path);
    let containers = load_hot_containers(bin);
    println!(
        "Loaded {}/{} hot title shaders from created-shaders.bin",
        containers.len(),
        HOT_SHADERS.len()
    );

    let mut val = Validator::default_path().and_then(|p| Validator::load(Some(&p)).ok());

    let mut total_gfx10 = 0usize;
    let mut total_dxil = 0usize;
    let mut total_dxil_ff = 0usize;
    let mut agg_opp = crate::emit::bitcode::OpportunityStats::default();
    let mut weighted_gfx10: HashMap<String, f64> = HashMap::new();
    let mut weighted_dxil: HashMap<String, f64> = HashMap::new();
    let mut raw_gfx10: HashMap<String, usize> = HashMap::new();
    let mut raw_dxil: HashMap<String, usize> = HashMap::new();
    let mut val_ok = 0usize;
    let mut val_fail = 0usize;

    println!(
        "{:<16} {:<4} {:>5} {:>6} {:>7} {:>5} {:>5} {:>5} {:>5} {:>5} {:>5}  name",
        "hash", "stg", "ms/f", "gfx10", "dxil", "ratio", "f16", "pk16", "lF16", "rawL", "sel"
    );

    for &(hash, ms, name) in HOT_SHADERS {
        let Some(bytes) = containers.get(hash) else {
            println!("{hash:<16} MISSING");
            continue;
        };
        let c = Container::parse(bytes).expect("parse container");
        let dxil_part = c.part(crate::FourCC::DXIL).expect("dxil part");
        let nat = native_programs(dxil_part.data)
            .expect("native")
            .into_iter()
            .find(|p| {
                matches!(
                    p.stage,
                    HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
                )
            })
            .expect("stage");

        let mut gfx_count = 0usize;
        let mut f16_cnt = 0usize;
        let mut pk16_cnt = 0usize;
        for inst in crate::gfx10::decode(&nat.code).unwrap_or_default() {
            let op = inst.name().unwrap_or("?");
            gfx_count += 1;
            *raw_gfx10.entry(op.to_owned()).or_insert(0) += 1;
            *weighted_gfx10.entry(op.to_owned()).or_insert(0.0) += ms;
            if op.contains("_f16") || op.contains("f16_") {
                f16_cnt += 1;
            }
            if op.contains("_pk_") || op.contains("_pkrtz_") {
                pk16_cnt += 1;
            }
        }

        let (res, (dxil_count, dxil_map), opp) = shader::capturing_op_stats(|| translate(bytes));
        agg_opp.select_legacy_mul += opp.select_legacy_mul;
        agg_opp.select_legacy_mul_one_sided += opp.select_legacy_mul_one_sided;
        agg_opp.select_other_f32 += opp.select_other_f32;
        agg_opp.select_i32_bounds_or_ucmp += opp.select_i32_bounds_or_ucmp;
        agg_opp.select_i32_fcmp += opp.select_i32_fcmp;
        agg_opp.select_i32_eq_ne += opp.select_i32_eq_ne;
        agg_opp.select_i32_scmp += opp.select_i32_scmp;
        agg_opp.select_i32_logic += opp.select_i32_logic;
        agg_opp.select_i32_other += opp.select_i32_other;
        agg_opp.rawload_shrinkable += opp.rawload_shrinkable;
        agg_opp.rawload_wasted_lanes += opp.rawload_wasted_lanes;
        agg_opp.adjacent_m1_rawloads += opp.adjacent_m1_rawloads;
        agg_opp.dup_rawload_same_const_off += opp.dup_rawload_same_const_off;
        agg_opp.heap_handles += opp.heap_handles;
        agg_opp.dup_heap_handles += opp.dup_heap_handles;
        agg_opp.nonuniform_heap_handles += opp.nonuniform_heap_handles;
        agg_opp.annotate_handles += opp.annotate_handles;
        agg_opp.dup_annotate_handles += opp.dup_annotate_handles;
        agg_opp.umin_buf_limit += opp.umin_buf_limit;
        agg_opp.umin_heap_limit += opp.umin_heap_limit;
        agg_opp.umin_title_limit += opp.umin_title_limit;
        agg_opp.umin_other_const += opp.umin_other_const;
        agg_opp.umin_dynamic += opp.umin_dynamic;
        agg_opp.lshr_shl_same_k += opp.lshr_shl_same_k;
        agg_opp.shl_lshr_same_k += opp.shl_lshr_same_k;
        agg_opp.add_add_const += opp.add_add_const;
        agg_opp.and_and_const += opp.and_and_const;
        agg_opp.bitcast_of_phi_or_select += opp.bitcast_of_phi_or_select;

        let prev_hf = crate::emit::lower::set_test_host_float_bits(Some(0x3FF));
        let (_, (dxil_ff, _), _) = shader::capturing_op_stats(|| translate(bytes));
        crate::emit::lower::set_test_host_float_bits(prev_hf);
        total_dxil_ff += dxil_ff;
        let mut host = match res {
            Ok(compiled) => compiled,
            Err(err) => {
                println!("{hash:<16} ERR: {err}");
                continue;
            }
        };
        if let Some(v) = &mut val {
            match v.validate(&mut host.dxil) {
                Ok(_) => val_ok += 1,
                Err(e) => {
                    val_fail += 1;
                    println!("  [VAL FAIL] {hash} {name}: {e}");
                }
            }
        }

        total_gfx10 += gfx_count;
        total_dxil += dxil_count;
        for (k, &v) in &dxil_map {
            *raw_dxil.entry(k.clone()).or_insert(0) += v;
            *weighted_dxil.entry(k.clone()).or_insert(0.0) += (v as f64) * ms;
        }

        let lf16 = dxil_map
            .get("call:dx.op.legacyF16ToF32#131")
            .copied()
            .unwrap_or(0);
        let raw_l: usize = dxil_map
            .iter()
            .filter(|(k, _)| k.starts_with("call:dx.op.rawBufferLoad"))
            .map(|(_, &v)| v)
            .sum();
        let sel: usize = dxil_map
            .iter()
            .filter(|(k, _)| k.starts_with("select"))
            .map(|(_, &v)| v)
            .sum();
        let stg = match nat.stage {
            HwStage::Cs => "CS",
            HwStage::Ps => "PS",
            HwStage::Ms => "MS",
            HwStage::Vs => "VS",
            other => {
                let _ = other;
                "?"
            }
        };
        let ratio = if gfx_count > 0 {
            dxil_count as f64 / gfx_count as f64
        } else {
            0.0
        };
        println!(
            "{hash:<16} {stg:<4} {ms:5.3} {gfx_count:6} {dxil_count:7} {ratio:5.2} {f16_cnt:5} {pk16_cnt:5} {lf16:5} {raw_l:5} {sel:5}  {name}"
        );
    }

    println!(
        "\nTOTAL: gfx10={total_gfx10}, dxil(0xF7)={total_dxil} ({:.2}x), dxil(0xFF)={total_dxil_ff} ({:.2}x, delta={} / -{:.1}%), dxil.dll validated={val_ok} ok / {val_fail} fail",
        total_dxil as f64 / total_gfx10.max(1) as f64,
        total_dxil_ff as f64 / total_gfx10.max(1) as f64,
        total_dxil as isize - total_dxil_ff as isize,
        100.0 * (total_dxil.saturating_sub(total_dxil_ff)) as f64 / total_dxil.max(1) as f64,
    );
    println!("\n=== Exact Opportunity Breakdown (0xF7 across 42 hot shaders) ===\n{agg_opp:#?}");

    let mut top_gfx: Vec<_> = weighted_gfx10.into_iter().collect();
    top_gfx.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    println!("\n=== Top-30 RDNA2 Opcodes (weighted by GPU ms/f) ===");
    for (i, (op, w)) in top_gfx.iter().take(30).enumerate() {
        let cnt = raw_gfx10[op];
        println!(
            "{:2}. {:<34} count={:6}  ms_weight={:8.1}",
            i + 1,
            op,
            cnt,
            w
        );
    }

    let mut top_dxil: Vec<_> = weighted_dxil.into_iter().collect();
    top_dxil.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    println!("\n=== Top-35 Emitted DXIL Ops (weighted by GPU ms/f) ===");
    for (i, (op, w)) in top_dxil.iter().take(35).enumerate() {
        let cnt = raw_dxil[op];
        println!(
            "{:2}. {:<44} count={:6}  ms_weight={:8.1}",
            i + 1,
            op,
            cnt,
            w
        );
    }
}

#[test]
#[ignore = "offline full created-shaders.bin Direct Iron + t253 + dxil.dll validation audit"]
fn corpus_direct_iron_audit() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::emit::{PromotedKind, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, translate_baseline};

    set_host_nvidia(true);
    set_host_max_wave(32);

    let bin_path = std::env::var("PEGASUS_CORPUS_BIN")
        .unwrap_or_else(|_| r"cache\pipelines\created-shaders.bin".to_owned());
    let bytes = std::fs::read(&bin_path).expect("read created-shaders.bin");
    assert!(bytes.starts_with(b"VICPSHD1"), "bad magic");

    let mut slices: Vec<&[u8]> = Vec::new();
    let mut rest = &bytes[8..];
    while let Some((hdr, after_hdr)) = rest.split_at_checked(4) {
        let len = u32::from_le_bytes(hdr.try_into().unwrap()) as usize;
        let Some((slice, tail)) = after_hdr.split_at_checked(len) else {
            break;
        };
        rest = tail;
        slices.push(slice);
    }
    let total_corpus = slices.len();
    println!("Loaded {total_corpus} total containers from {bin_path}");

    let next_idx = AtomicUsize::new(0);
    let translated_ok = AtomicUsize::new(0);
    let translated_err = AtomicUsize::new(0);
    let val_ok = AtomicUsize::new(0);
    let val_fail = AtomicUsize::new(0);
    let val_fail_new = AtomicUsize::new(0);

    let gfx_total = AtomicUsize::new(0);
    let gfx_promoted_shaders = AtomicUsize::new(0);
    let gfx_promoted_bindings = AtomicUsize::new(0);
    let gfx_dropped_t252 = AtomicUsize::new(0);
    let gfx_over_32_dw_stage = AtomicUsize::new(0);
    let gfx_raw_srv_hist = [
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
    ];

    let cs_total = AtomicUsize::new(0);
    let cs_promoted_cbv_shaders = AtomicUsize::new(0);
    let cs_strides_no_heap_write = AtomicUsize::new(0);
    let cs_heap_write = AtomicUsize::new(0);

    let has_t253_all = AtomicUsize::new(0);
    let no_t253_all = AtomicUsize::new(0);
    let has_t253_gfx = AtomicUsize::new(0);
    let no_t253_gfx = AtomicUsize::new(0);

    let fail_samples = std::sync::Mutex::new(Vec::<String>::new());
    let val_path = Validator::default_path();

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(12))
        .unwrap_or(8);

    std::thread::scope(|scope| {
        for _ in 0..n_threads {
            let slices_ref = &slices;
            let next_ref = &next_idx;
            let val_path_ref = &val_path;
            let fail_ref = &fail_samples;

            let translated_ok = &translated_ok;
            let translated_err = &translated_err;
            let val_ok = &val_ok;
            let val_fail = &val_fail;
            let val_fail_new = &val_fail_new;
            let gfx_total = &gfx_total;
            let gfx_promoted_shaders = &gfx_promoted_shaders;
            let gfx_promoted_bindings = &gfx_promoted_bindings;
            let gfx_dropped_t252 = &gfx_dropped_t252;
            let gfx_over_32_dw_stage = &gfx_over_32_dw_stage;
            let gfx_raw_srv_hist = &gfx_raw_srv_hist;
            let cs_total = &cs_total;
            let cs_promoted_cbv_shaders = &cs_promoted_cbv_shaders;
            let cs_strides_no_heap_write = &cs_strides_no_heap_write;
            let cs_heap_write = &cs_heap_write;
            let has_t253_all = &has_t253_all;
            let no_t253_all = &no_t253_all;
            let has_t253_gfx = &has_t253_gfx;
            let no_t253_gfx = &no_t253_gfx;

            scope.spawn(move || {
                let mut validator = val_path_ref
                    .as_deref()
                    .and_then(|p| Validator::load(Some(p)).ok());
                loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= slices_ref.len() {
                        break;
                    }
                    let slice = slices_ref[i];
                    let mut host = match translate(slice) {
                        Ok(h) => {
                            translated_ok.fetch_add(1, Ordering::Relaxed);
                            h
                        }
                        Err(_) => {
                            translated_err.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                    };
                    if let Some(v) = &mut validator {
                        match v.validate(&mut host.dxil) {
                            Ok(_) => {
                                val_ok.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(e) => {
                                val_fail.fetch_add(1, Ordering::Relaxed);
                                // Check whether baseline also fails or if this is a NEW Direct Iron failure.
                                let base_ok = translate_baseline(slice)
                                    .ok()
                                    .is_some_and(|mut bh| v.validate(&mut bh.dxil).is_ok());
                                if base_ok {
                                    val_fail_new.fetch_add(1, Ordering::Relaxed);
                                    let hash = blake3::hash(slice).to_hex()[..16].to_owned();
                                    let mut g = fail_ref.lock().unwrap();
                                    if g.len() < 20 {
                                        g.push(format!("{hash} {:?}: {e}", host.stage));
                                    }
                                }
                            }
                        }
                    }

                    let has_shifts = host.root_srvs.contains(&SLOT_SHIFTS);
                    if has_shifts {
                        has_t253_all.fetch_add(1, Ordering::Relaxed);
                    } else {
                        no_t253_all.fetch_add(1, Ordering::Relaxed);
                    }

                    if host.stage == HwStage::Cs {
                        cs_total.fetch_add(1, Ordering::Relaxed);
                        if host.promoted.iter().any(|b| b.kind == PromotedKind::Cbv) {
                            cs_promoted_cbv_shaders.fetch_add(1, Ordering::Relaxed);
                        }
                        if host.writes_resource_heap {
                            cs_heap_write.fetch_add(1, Ordering::Relaxed);
                        } else if host.root_srvs.contains(&SLOT_STRIDES) {
                            cs_strides_no_heap_write.fetch_add(1, Ordering::Relaxed);
                        }
                    } else {
                        gfx_total.fetch_add(1, Ordering::Relaxed);
                        if has_shifts {
                            has_t253_gfx.fetch_add(1, Ordering::Relaxed);
                        } else {
                            no_t253_gfx.fetch_add(1, Ordering::Relaxed);
                        }
                        let raw_cnt = host
                            .promoted
                            .iter()
                            .filter(|b| b.kind == PromotedKind::RawCbvSrv)
                            .count();
                        gfx_raw_srv_hist[raw_cnt.min(6)].fetch_add(1, Ordering::Relaxed);
                        if raw_cnt > 0 {
                            gfx_promoted_shaders.fetch_add(1, Ordering::Relaxed);
                            gfx_promoted_bindings.fetch_add(raw_cnt, Ordering::Relaxed);
                            if !host.root_srvs.contains(&SLOT_TABLES) {
                                gfx_dropped_t252.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        let stage_dw = host.user_data_dwords()
                            + 2 * host.root_cbvs.len() as u32
                            + host
                                .root_srvs
                                .iter()
                                .map(|&r| if r == SLOT_TABLES { 1u32 } else { 2u32 })
                                .sum::<u32>()
                            + host.root_uavs.len() as u32
                            + 2 * raw_cnt as u32;
                        if stage_dw > 32 {
                            gfx_over_32_dw_stage.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });

    let tok = translated_ok.load(Ordering::Relaxed);
    let terr = translated_err.load(Ordering::Relaxed);
    let vok = val_ok.load(Ordering::Relaxed);
    let vfail = val_fail.load(Ordering::Relaxed);
    let vnew = val_fail_new.load(Ordering::Relaxed);
    let gt = gfx_total.load(Ordering::Relaxed);
    let gps = gfx_promoted_shaders.load(Ordering::Relaxed);
    let gpb = gfx_promoted_bindings.load(Ordering::Relaxed);
    let gd252 = gfx_dropped_t252.load(Ordering::Relaxed);
    let g32 = gfx_over_32_dw_stage.load(Ordering::Relaxed);
    let ct = cs_total.load(Ordering::Relaxed);
    let cpc = cs_promoted_cbv_shaders.load(Ordering::Relaxed);
    let cs_snhw = cs_strides_no_heap_write.load(Ordering::Relaxed);
    let cs_hw = cs_heap_write.load(Ordering::Relaxed);
    let t253_all = has_t253_all.load(Ordering::Relaxed);
    let no253_all = no_t253_all.load(Ordering::Relaxed);
    let t253_gfx = has_t253_gfx.load(Ordering::Relaxed);
    let no253_gfx = no_t253_gfx.load(Ordering::Relaxed);

    println!("\n=== FULL CORPUS DIRECT IRON AUDIT ({total_corpus} containers) ===");
    println!("Translated: {tok} ok / {terr} unsupported");
    println!("dxil.dll  : {vok} PASS / {vfail} total fail / {vnew} NEW Direct Iron regressions");
    println!(
        "Graphics  : {gt} shaders | {gps} ({:.1}%) promoted RawCbvSrv ({gpb} bindings total) | {gd252} dropped t252 | {g32} stages > 32 DW",
        100.0 * gps as f64 / gt.max(1) as f64
    );
    println!(
        "Gfx RawCbvSrv hist [0..=6]: {:?}",
        gfx_raw_srv_hist.map(|c| c.load(Ordering::Relaxed))
    );
    println!(
        "Compute   : {ct} shaders | {cpc} promoted Cbv | writes_resource_heap={cs_hw} | t255_strides_without_heap_write={cs_snhw}"
    );
    println!(
        "t253 (SLOT_SHIFTS): ALL kept={t253_all} / elided={no253_all} ({:.1}% t253-free) | GFX kept={t253_gfx} / elided={no253_gfx} ({:.1}% t253-free)",
        100.0 * no253_all as f64 / tok.max(1) as f64,
        100.0 * no253_gfx as f64 / gt.max(1) as f64,
    );
    let fails = fail_samples.lock().unwrap();
    for line in fails.iter() {
        println!("  [NEW VAL FAIL] {line}");
    }
    assert_eq!(
        vnew, 0,
        "Direct Iron introduced NEW dxil.dll validation failures!"
    );
}

#[test]
#[ignore = "offline full created-shaders.bin AMD Wave64+2M vs NVIDIA Wave32+1M dxil.dll audit"]
fn corpus_wave64_amd_audit() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    const TARGETS: &[&str] = &[
        "b22a16a178976e1b",
        "a26a38d61f256901",
        "6871d6e4b3ac9a10",
        "926c46bab3b86bd6",
    ];

    let bin_path = std::env::var("PEGASUS_CORPUS_BIN")
        .unwrap_or_else(|_| r"cache\pipelines\created-shaders.bin".to_owned());
    let bytes = std::fs::read(&bin_path).expect("read created-shaders.bin");
    assert!(bytes.starts_with(b"VICPSHD1"), "bad magic");

    let mut slices: Vec<(String, &[u8])> = Vec::new();
    let mut rest = &bytes[8..];
    while let Some((hdr, after_hdr)) = rest.split_at_checked(4) {
        let len = u32::from_le_bytes(hdr.try_into().unwrap()) as usize;
        let Some((slice, tail)) = after_hdr.split_at_checked(len) else {
            break;
        };
        rest = tail;
        let hash = blake3::hash(slice).to_hex()[..16].to_owned();
        slices.push((hash, slice));
    }
    let total_corpus = slices.len();
    println!("Loaded {total_corpus} total containers from {bin_path}");

    let val_path = Validator::default_path().expect("Validator::default_path must resolve");
    println!("Using validator: {}", val_path.display());

    let run_mode = |label: &str, nvidia: bool, max_wave: u32, heap_size: u32| {
        set_host_nvidia(nvidia);
        set_host_max_wave(max_wave);
        crate::emit::set_host_native_16bit(true);
        crate::emit::set_view_heap_limit(heap_size - 1);
        let title_end = heap_size.saturating_sub(131_072 + 262_144 + 2);
        crate::emit::set_view_title_limit(title_end);

        println!(
            "\n=== MODE {label}: nvidia={nvidia} max_wave={max_wave} heap={heap_size} title_end={title_end} ==="
        );

        // First inspect the 4 target hashes sequentially with full details.
        for &target in TARGETS {
            if let Some((_, slice)) = slices.iter().find(|(h, _)| h == target) {
                let mut validator = Validator::load(Some(&val_path)).expect("load validator");
                let c = Container::parse(slice).expect("parse");
                let dxil_part = c.part(crate::FourCC::DXIL).expect("dxil");
                let nats = native_programs(dxil_part.data).expect("native");
                let stages: Vec<String> = nats
                    .iter()
                    .map(|p| {
                        format!(
                            "{:?}(w64={},code={}B,vgprs={})",
                            p.stage,
                            p.wave64,
                            p.code.len(),
                            p.vgprs
                        )
                    })
                    .collect();
                match translate(slice) {
                    Ok(mut h) => match validator.validate(&mut h.dxil) {
                        Ok(()) => println!(
                            "  [TARGET PASS] {target} stages={stages:?} stage={:?} dxil={}B",
                            h.stage,
                            h.dxil.len()
                        ),
                        Err(e) => println!(
                            "  [TARGET VAL_FAIL] {target} stages={stages:?} stage={:?}: {e}",
                            h.stage
                        ),
                    },
                    Err(e) => println!("  [TARGET TRANS_ERR] {target} stages={stages:?}: {e}"),
                }
            } else {
                println!("  [TARGET MISSING] {target}");
            }
        }

        if std::env::var("PEGASUS_WAVE64_TARGETS_ONLY").is_ok_and(|v| v == "1") {
            return;
        }

        let next_idx = AtomicUsize::new(0);
        let trans_ok = AtomicUsize::new(0);
        let trans_err = AtomicUsize::new(0);
        let val_ok = AtomicUsize::new(0);
        let val_fail = AtomicUsize::new(0);
        let trans_errs = std::sync::Mutex::new(Vec::<String>::new());
        let val_fails = std::sync::Mutex::new(Vec::<String>::new());

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().min(12))
            .unwrap_or(8);

        std::thread::scope(|scope| {
            for _ in 0..n_threads {
                let slices_ref = &slices;
                let next_ref = &next_idx;
                let val_path_ref = &val_path;
                let trans_ok = &trans_ok;
                let trans_err = &trans_err;
                let val_ok = &val_ok;
                let val_fail = &val_fail;
                let trans_errs = &trans_errs;
                let val_fails = &val_fails;
                scope.spawn(move || {
                    let mut validator =
                        Validator::load(Some(val_path_ref)).expect("load validator");
                    loop {
                        let i = next_ref.fetch_add(1, Ordering::Relaxed);
                        if i >= slices_ref.len() {
                            break;
                        }
                        let (ref hash, slice) = slices_ref[i];
                        let mut host = match translate(slice) {
                            Ok(h) => {
                                trans_ok.fetch_add(1, Ordering::Relaxed);
                                h
                            }
                            Err(e) => {
                                trans_err.fetch_add(1, Ordering::Relaxed);
                                trans_errs.lock().unwrap().push(format!("{hash}: {e}"));
                                continue;
                            }
                        };
                        match validator.validate(&mut host.dxil) {
                            Ok(()) => {
                                val_ok.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(e) => {
                                val_fail.fetch_add(1, Ordering::Relaxed);
                                val_fails
                                    .lock()
                                    .unwrap()
                                    .push(format!("{hash} {:?}: {e}", host.stage));
                            }
                        }
                    }
                });
            }
        });

        let tok = trans_ok.load(Ordering::Relaxed);
        let terr = trans_err.load(Ordering::Relaxed);
        let vok = val_ok.load(Ordering::Relaxed);
        let vfail = val_fail.load(Ordering::Relaxed);
        println!(
            "SUMMARY [{label}]: total={total_corpus} | translated={tok} err={terr} | dxil.dll PASS={vok} FAIL={vfail}"
        );
        let mut te = trans_errs.into_inner().unwrap();
        te.sort();
        for line in te.iter().take(50) {
            println!("  [TRANS_ERR] {line}");
        }
        let mut vf = val_fails.into_inner().unwrap();
        vf.sort();
        for line in vf.iter().take(50) {
            println!("  [VAL_FAIL]  {line}");
        }
    };

    run_mode("AMD_WAVE64_2M", false, 64, 2_097_152);
    if std::env::var("PEGASUS_WAVE64_SKIP_W32").is_err() {
        run_mode("NV_WAVE32_1M", true, 32, 1_000_000);
    }
}

/// Pass 24B Top-13 Tray 12 hot-shader forensic DXIL profiler & dual-mode validator.
const P24B_TOP13: &[(&str, &str, &str)] = &[
    ("5d31643ffcd84085", "CS", "#1 CS_Gather_Classified_27"),
    ("e5008781a83e9e6d", "CS", "#2 CS_Gather_Classified_26"),
    ("8bbcbda6008eaa37", "CS", "#6 CS_Gather_Classified_2"),
    ("2561af9577c47289", "CS", "#3 ptfx_CS_lightAtlas_Sprite"),
    ("3b8e20bfbc47af72", "PS", "#5 PS_VehicleLiveryOff"),
    ("2af15279e972b948", "PS", "#30 PS_VehicleLiveryOff_NoDef"),
    ("674e860f9713b8ce", "MS", "#7 MSR_VS_TransformSkinD"),
    ("dbbc6ccc56963935", "MS", "#29 MS_VS_TransformSkinD"),
    (
        "13f18b271bfdaca6",
        "CS",
        "#8 CS_GatherRaymarchedLocalLights28",
    ),
    ("19acd330dacc8f32", "PS", "#9 PS_VehicleLiveryDetailOff"),
    ("adc5c689b0552cc2", "MS", "#10 MS_VS_PropFoliageDeferred"),
    ("89a622617919c92a", "MS", "#12 MSNC_VS_PropFoliageSkin"),
    ("a53a7977fe762268", "CS", "#19 CS_IrradianceCache_Shade"),
];

#[test]
#[ignore = "Pass 24B Top-13 Tray 12 forensic DXIL & liveness profiler"]
fn p24b_xray_top13() {
    use std::collections::{BTreeMap, HashSet};

    set_host_nvidia(true);
    set_host_max_wave(32);
    crate::emit::set_host_native_16bit(true);
    crate::emit::set_view_heap_limit(999_999);
    crate::emit::set_view_title_limit(1_000_000 - (131_072 + 262_144 + 2));

    let bin_path = std::env::var("PEGASUS_CORPUS_BIN")
        .expect("set PEGASUS_CORPUS_BIN to a created-shaders.bin corpus file");
    let bytes = std::fs::read(&bin_path).expect("read created-shaders.bin");
    assert!(bytes.starts_with(b"VICPSHD1"), "bad magic");

    let want: HashSet<&str> = P24B_TOP13.iter().map(|&(h, _, _)| h).collect();
    let mut containers: HashMap<String, Vec<u8>> = HashMap::new();
    let mut rest = &bytes[8..];
    while let Some((hdr, after_hdr)) = rest.split_at_checked(4) {
        let len = u32::from_le_bytes(hdr.try_into().unwrap()) as usize;
        let Some((slice, tail)) = after_hdr.split_at_checked(len) else {
            break;
        };
        rest = tail;
        let hash = blake3::hash(slice).to_hex()[..16].to_owned();
        if want.contains(hash.as_str()) {
            containers.insert(hash, slice.to_vec());
        }
    }
    println!(
        "Loaded {}/{} P24B Top-13 shaders from {bin_path}",
        containers.len(),
        P24B_TOP13.len()
    );

    let mut val = Validator::default_path().and_then(|p| Validator::load(Some(&p)).ok());
    let mut agg_umin: BTreeMap<String, usize> = BTreeMap::new();
    let mut agg_wrap: BTreeMap<String, usize> = BTreeMap::new();
    let mut agg_adj: BTreeMap<String, usize> = BTreeMap::new();
    let mut agg_bc: BTreeMap<String, usize> = BTreeMap::new();
    let mut agg_wave: BTreeMap<String, usize> = BTreeMap::new();

    println!(
        "{:<16} {:<3} {:>6} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4}  name",
        "hash",
        "stg",
        "insts",
        "raw",
        "t252",
        "t253",
        "hcbv",
        "hsrv",
        "adj",
        "cbuf",
        "c_s2",
        "hnd",
        "ann",
        "sel",
        "bc",
        "phi",
        "umin",
        "wave",
        "pkLv",
        "pkLp"
    );

    let mut sum_insts = 0usize;
    let mut sum_raw = 0usize;
    let mut sum_cbuf = 0usize;
    let mut sum_hnd = 0usize;
    let mut sum_sel = 0usize;
    let mut sum_bc = 0usize;
    let mut sum_umin = 0usize;
    let mut sum_pk_all = 0usize;
    let mut sum_pk_loop = 0usize;
    let mut val_ok = 0usize;
    let mut val_fail = 0usize;

    for &(hash, stg, name) in P24B_TOP13 {
        let Some(slice) = containers.get(hash) else {
            println!("{hash:<16} {stg:<3} MISSING  {name}");
            continue;
        };
        let (res, d) = shader::capturing_p24_diag(|| translate(slice));
        let mut host = match res {
            Ok(h) => h,
            Err(e) => {
                println!("{hash:<16} {stg:<3} ERR: {e}  {name}");
                continue;
            }
        };
        if let Some(v) = &mut val {
            match v.validate(&mut host.dxil) {
                Ok(()) => val_ok += 1,
                Err(e) => {
                    val_fail += 1;
                    println!("  [VAL FAIL] {hash}: {e}");
                }
            }
        }
        sum_insts += d.total_insts;
        sum_raw += d.raw_total;
        sum_cbuf += d.cbuf_total;
        sum_hnd += d.heap_handles;
        sum_sel += d.selects_total;
        sum_bc += d.bitcasts_total;
        sum_umin += d.umin_total;
        sum_pk_all += d.peak_live_all;
        sum_pk_loop += d.peak_live_loop;

        println!(
            "{hash:<16} {stg:<3} {:>6} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4}  {name}",
            d.total_insts,
            d.raw_total,
            d.raw_t252,
            d.raw_t253,
            d.raw_heap_inline,
            d.raw_heap_other,
            d.raw_adj_same_blk,
            d.cbuf_total,
            d.cbuf_space2,
            d.heap_handles,
            d.annotate_handles,
            d.selects_total,
            d.bitcasts_total,
            d.phis_total,
            d.umin_total,
            d.wave_ops,
            d.peak_live_all,
            d.peak_live_loop,
        );

        let static_cbvs = host.constant_reads.iter().filter(|r| r.3 == 0).count();
        let dyn_cbvs = host.constant_reads.iter().filter(|r| r.3 > 0).count();
        println!(
            "    promoted={} (static_cbv_tables={static_cbvs}, dyn_cbv_tables={dyn_cbvs}) | raw_masks(1,3,7,15)={:?} dup_raw={} dup_cbuf={} dup_hnd={} nonunif_hnd={}",
            host.promoted.len(),
            d.raw_masks,
            d.raw_dup_same_key,
            d.cbuf_dup_same_key,
            d.heap_handles_dup,
            d.heap_handles_nonunif,
        );
        println!(
            "    sel(lm2={}, lm1={}, wrap={}, inheap={}, f32={}, i32={}, i1={}) | bc(rawExt={}, phiSel={}) | umin(buf={}, heap={}, title={}, oth={}) | pkMem={}",
            d.select_legmul2,
            d.select_legmul1,
            d.select_shift_wrap,
            d.select_in_heap,
            d.select_other_f32,
            d.select_other_i32,
            d.select_i1,
            d.bitcast_of_raw_extract,
            d.bitcast_of_phi_sel,
            d.umin_buf_limit,
            d.umin_heap_limit,
            d.umin_title_limit,
            d.umin_other,
            d.peak_live_mem,
        );
        let mut cats: Vec<_> = d.peak_live_cats.iter().collect();
        cats.sort_by(|a, b| b.1.cmp(a.1));
        let top_cats: Vec<String> = cats
            .iter()
            .take(8)
            .map(|(k, v)| format!("{k}:{v}"))
            .collect();
        println!(
            "    peak_live({}) top: {}",
            d.peak_live_all,
            top_cats.join(", ")
        );

        for (k, v) in d.umin_buf_feeders {
            *agg_umin.entry(k).or_insert(0) += v;
        }
        for (k, v) in d.wrap_iult_feeders {
            *agg_wrap.entry(k).or_insert(0) += v;
        }
        for (k, v) in d.adj_raw_kinds {
            *agg_adj.entry(k).or_insert(0) += v;
        }
        for (k, v) in d.bitcast_consumers {
            *agg_bc.entry(k).or_insert(0) += v;
        }
        for (k, v) in d.wave_op_kinds {
            *agg_wave.entry(k).or_insert(0) += v;
        }
    }

    println!(
        "\nTOTALS(13): insts={sum_insts} raw={sum_raw} cbuf={sum_cbuf} hnd={sum_hnd} sel={sum_sel} bc={sum_bc} umin={sum_umin} sum_pkLv={sum_pk_all} sum_pkLp={sum_pk_loop} | dxil.dll PASS={val_ok} FAIL={val_fail}"
    );
    let dump_top = |title: &str, m: BTreeMap<String, usize>, limit: usize| {
        let mut v: Vec<_> = m.into_iter().collect();
        v.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
        println!("\n=== {title} ===");
        for (k, c) in v.into_iter().take(limit) {
            println!("  {c:5}  {k}");
        }
    };
    dump_top("UMin(0x7FFF_FFC0) Feeders", agg_umin, 15);
    dump_top("Shifted Wrap IULT Feeders", agg_wrap, 15);
    dump_top(
        "Adjacent Same-Block RawBufferLoads by Handle Kind",
        agg_adj,
        10,
    );
    dump_top("Top Bitcast Chains (src -> consumer)", agg_bc, 20);
    dump_top("Wave/Quad Ops", agg_wave, 15);
    assert_eq!(val_fail, 0, "dxil.dll validation failed!");
}

const TRAY12_TOP60: &[&str] = &[
    "5d31643ffcd84085",
    "e5008781a83e9e6d",
    "2561af9577c47289",
    "25ebc92075b62822",
    "3b8e20bfbc47af72",
    "8bbcbda6008eaa37",
    "674e860f9713b8ce",
    "13f18b271bfdaca6",
    "19acd330dacc8f32",
    "adc5c689b0552cc2",
    "64ea0f3428db6a24",
    "89a622617919c92a",
    "6539386abadf88c7",
    "48e74d16cbfa45e3",
    "0a2ea81ca59d6510",
    "2edbd011d7110758",
    "df4b2c7798c14c90",
    "d9fcb8a4425fc59b",
    "a53a7977fe762268",
    "321d411b20a35ef9",
    "4e1ca5001eccbd27",
    "f5257487f2945fdb",
    "da22b2adfd4f76d3",
    "d4f7cbbbf181e452",
    "903776ba469c8bac",
    "47ec43235084505f",
    "7affbd5bbaa830f3",
    "1cd9bc634417a981",
    "dbbc6ccc56963935",
    "2af15279e972b948",
    "fe660f2d6d57de76",
    "b0e293b1b8fa5a77",
    "2620618869072a85",
    "9b330a4c15bc3e97",
    "910b4be059bfb28f",
    "bff8660bf8e29c26",
    "29f7805ffefc2e63",
    "8c8f0165ddd5199d",
    "4cde906781d9b043",
    "2dc364df5d3278b8",
    "969c1cef8b783b39",
    "940c2635dc1312f4",
    "55679a0547649d0b",
    "2fe078146e7045ff",
    "5a51983c7d66607b",
    "02384a60fda6f2d0",
    "ffd9788ba9fec033",
    "6d7fe7745ab9c6d8",
    "31d703207b51549a",
    "240cb516c1af0bc3",
    "2bf91065944bcff4",
    "5dc3b25986622949",
    "71883e40620a567a",
    "47608b6c13152cd1",
    "4fb416369fc50b6e",
    "9cfd9c092e1d5a97",
    "5b6eed17c131f881",
    "ba8d7e9186d13c60",
    "3b471c122be79b3e",
    "f0c91b4d2578f5bf",
];

#[test]
#[ignore = "Pass 24B mandatory dual-mode Wave32 (1M) + Wave64 (2M) dxil.dll validation on Tray 12 Top-60 + BEFORE/AFTER table"]
fn p24b_validate_tray12_dual_mode() {
    use std::collections::HashSet;
    let want: HashSet<&str> = TRAY12_TOP60.iter().copied().collect();
    let bin_path = std::env::var("PEGASUS_CORPUS_BIN")
        .expect("set PEGASUS_CORPUS_BIN to a created-shaders.bin corpus file");
    let bytes = std::fs::read(&bin_path).expect("read corpus");
    let mut map = HashMap::new();
    let mut rest = &bytes[8..];
    while let Some((hdr, after)) = rest.split_at_checked(4) {
        let len = u32::from_le_bytes(hdr.try_into().unwrap()) as usize;
        let Some((slice, tail)) = after.split_at_checked(len) else {
            break;
        };
        rest = tail;
        let h = blake3::hash(slice).to_hex()[..16].to_owned();
        if want.contains(h.as_str()) {
            map.insert(h, slice.to_vec());
        }
    }
    println!(
        "Loaded {}/{} Tray-12 Top-60 shaders",
        map.len(),
        TRAY12_TOP60.len()
    );
    assert!(
        map.len() >= 55,
        "expected almost all Tray-12 Top-60 in corpus"
    );

    let val_path = Validator::default_path().expect("dxil.dll must exist");
    let mut validator = Validator::load(Some(&val_path)).expect("load dxil.dll");

    // 1. Wave32 (1M NVIDIA RTX 5090): BEFORE (0x00) vs AFTER (0x7F) table on Top-13 + validate all 60!
    set_host_nvidia(true);
    set_host_max_wave(32);
    crate::emit::set_host_native_16bit(true);
    crate::emit::set_view_heap_limit(999_999);
    crate::emit::set_view_title_limit(1_000_000 - (131_072 + 262_144 + 2));

    println!("\n=== Wave32 (1M) Top-13 BEFORE (P24=0x00) vs AFTER (P24=0x7F) ===");
    println!(
        "{:<16} {:<3} | {:>6}->{:<6} {:>4}->{:<4} {:>4}->{:<4} {:>4}->{:<4} {:>5}->{:<5} {:>5}->{:<5} {:>4}->{:<4} {:>4}->{:<4} {:>4}->{:<4} {:>4}->{:<4} | name",
        "hash",
        "stg",
        "instB",
        "instA",
        "rawB",
        "rawA",
        "cbB",
        "cbA",
        "hndB",
        "hndA",
        "selB",
        "selA",
        "bcB",
        "bcA",
        "umB",
        "umA",
        "wvB",
        "wvA",
        "pkB",
        "pkA",
        "lpB",
        "lpA"
    );
    let mut tot_b = [0usize; 10];
    let mut tot_a = [0usize; 10];
    for &(hash, stg, name) in P24B_TOP13 {
        let slice = &map[hash];
        let (_, b) = super::with_p24_opt(0, || shader::capturing_p24_diag(|| translate(slice)));
        let (res_a, a) = super::with_p24_opt(super::P24_ALL, || {
            shader::capturing_p24_diag(|| translate(slice))
        });
        let mut host = res_a.expect("translate");
        validator.validate(&mut host.dxil).unwrap_or_else(|e| {
            panic!("Wave32 dxil.dll FAIL on Top-13 {hash} ({name}): {e:?}");
        });
        let bv = [
            b.total_insts,
            b.raw_total,
            b.cbuf_total,
            b.heap_handles,
            b.selects_total,
            b.bitcasts_total,
            b.umin_total,
            b.wave_ops,
            b.peak_live_all,
            b.peak_live_loop,
        ];
        let av = [
            a.total_insts,
            a.raw_total,
            a.cbuf_total,
            a.heap_handles,
            a.selects_total,
            a.bitcasts_total,
            a.umin_total,
            a.wave_ops,
            a.peak_live_all,
            a.peak_live_loop,
        ];
        for i in 0..10 {
            tot_b[i] += bv[i];
            tot_a[i] += av[i];
        }
        println!(
            "{hash:<16} {stg:<3} | {:>6}->{:<6} {:>4}->{:<4} {:>4}->{:<4} {:>4}->{:<4} {:>5}->{:<5} {:>5}->{:<5} {:>4}->{:<4} {:>4}->{:<4} {:>4}->{:<4} {:>4}->{:<4} | {name}",
            bv[0],
            av[0],
            bv[1],
            av[1],
            bv[2],
            av[2],
            bv[3],
            av[3],
            bv[4],
            av[4],
            bv[5],
            av[5],
            bv[6],
            av[6],
            bv[7],
            av[7],
            bv[8],
            av[8],
            bv[9],
            av[9],
        );
    }
    println!(
        "{:<16} {:<3} | {:>6}->{:<6} {:>4}->{:<4} {:>4}->{:<4} {:>4}->{:<4} {:>5}->{:<5} {:>5}->{:<5} {:>4}->{:<4} {:>4}->{:<4} {:>4}->{:<4} {:>4}->{:<4} | TOTAL(13)",
        "TOTALS",
        "---",
        tot_b[0],
        tot_a[0],
        tot_b[1],
        tot_a[1],
        tot_b[2],
        tot_a[2],
        tot_b[3],
        tot_a[3],
        tot_b[4],
        tot_a[4],
        tot_b[5],
        tot_a[5],
        tot_b[6],
        tot_a[6],
        tot_b[7],
        tot_a[7],
        tot_b[8],
        tot_a[8],
        tot_b[9],
        tot_a[9],
    );

    let mut w32_pass = 0usize;
    let mut w32_fail = 0usize;
    let mut w32_skip = 0usize;
    super::with_p24_opt(super::P24_ALL, || {
        for &hash in TRAY12_TOP60 {
            let Some(slice) = map.get(hash) else {
                continue;
            };
            match translate(slice) {
                Ok(mut host) => match validator.validate(&mut host.dxil) {
                    Ok(_) => w32_pass += 1,
                    Err(e) => {
                        w32_fail += 1;
                        eprintln!("Wave32(1M) FAIL {hash}: {e:?}");
                    }
                },
                Err(e) => {
                    w32_skip += 1;
                    eprintln!("Wave32(1M) translate err {hash}: {e:?}");
                }
            }
        }
    });
    println!(
        "Wave32 (1M NVIDIA) Tray-12 Top-60: PASS={w32_pass} FAIL={w32_fail} translate_err={w32_skip}"
    );

    // 2. Wave64 (2M `heap-2097152` AMD RDNA 2/3/4 / RADV): validate all 60!
    set_host_nvidia(false);
    set_host_max_wave(64);
    crate::emit::set_host_native_16bit(true);
    crate::emit::set_view_heap_limit(2_097_151);
    crate::emit::set_view_title_limit(2_097_152 - (131_072 + 262_144 + 2));

    let mut w64_pass = 0usize;
    let mut w64_fail = 0usize;
    let mut w64_skip = 0usize;
    super::with_p24_opt(super::P24_ALL, || {
        for &hash in TRAY12_TOP60 {
            let Some(slice) = map.get(hash) else {
                continue;
            };
            match translate(slice) {
                Ok(mut host) => match validator.validate(&mut host.dxil) {
                    Ok(_) => w64_pass += 1,
                    Err(e) => {
                        w64_fail += 1;
                        eprintln!("Wave64(2M) FAIL {hash}: {e:?}");
                    }
                },
                Err(e) => {
                    w64_skip += 1;
                    eprintln!("Wave64(2M) translate err {hash}: {e:?}");
                }
            }
        }
    });
    println!(
        "Wave64 (2M AMD/RADV) Tray-12 Top-60: PASS={w64_pass} FAIL={w64_fail} translate_err={w64_skip}"
    );

    // 3. Wave32 (2M `heap-2097152` AMD RDNA 2/3/4 Wave32): validate all 60!
    set_host_nvidia(false);
    set_host_max_wave(32);
    crate::emit::set_host_native_16bit(true);
    crate::emit::set_view_heap_limit(2_097_151);
    crate::emit::set_view_title_limit(2_097_152 - (131_072 + 262_144 + 2));

    let mut amd_w32_pass = 0usize;
    let mut amd_w32_fail = 0usize;
    let mut amd_w32_skip = 0usize;
    super::with_p24_opt(super::P24_ALL, || {
        for &hash in TRAY12_TOP60 {
            let Some(slice) = map.get(hash) else {
                continue;
            };
            match translate(slice) {
                Ok(mut host) => match validator.validate(&mut host.dxil) {
                    Ok(_) => amd_w32_pass += 1,
                    Err(e) => {
                        amd_w32_fail += 1;
                        eprintln!("AMD Wave32(2M) FAIL {hash}: {e:?}");
                    }
                },
                Err(e) => {
                    amd_w32_skip += 1;
                    eprintln!("AMD Wave32(2M) translate err {hash}: {e:?}");
                }
            }
        }
    });
    println!(
        "Wave32 (2M AMD) Tray-12 Top-60: PASS={amd_w32_pass} FAIL={amd_w32_fail} translate_err={amd_w32_skip}"
    );

    assert_eq!(w32_fail, 0, "Wave32 (1M) dxil.dll validation failures!");
    assert_eq!(w64_fail, 0, "Wave64 (2M) dxil.dll validation failures!");
    assert_eq!(
        amd_w32_fail, 0,
        "AMD Wave32 (2M) dxil.dll validation failures!"
    );
    assert_eq!(w32_skip, 0, "Wave32 (1M) translate errors!");
    assert_eq!(w64_skip, 0, "Wave64 (2M) translate errors!");
    assert_eq!(amd_w32_skip, 0, "AMD Wave32 (2M) translate errors!");
}

#[test]
#[ignore = "Pass 24B per-bit ablation table on Top-13 hot shaders"]
fn p24b_ablation_top13() {
    use std::collections::HashSet;
    set_host_nvidia(true);
    set_host_max_wave(32);
    crate::emit::set_host_native_16bit(true);
    crate::emit::set_view_heap_limit(999_999);
    crate::emit::set_view_title_limit(1_000_000 - (131_072 + 262_144 + 2));

    let want: HashSet<&str> = P24B_TOP13.iter().map(|&(h, _, _)| h).collect();
    let bin_path = std::env::var("PEGASUS_CORPUS_BIN")
        .expect("set PEGASUS_CORPUS_BIN to a created-shaders.bin corpus file");
    let bytes = std::fs::read(&bin_path).expect("read");
    let mut map = HashMap::new();
    let mut rest = &bytes[8..];
    while let Some((hdr, after)) = rest.split_at_checked(4) {
        let len = u32::from_le_bytes(hdr.try_into().unwrap()) as usize;
        let Some((slice, tail)) = after.split_at_checked(len) else {
            break;
        };
        rest = tail;
        let h = blake3::hash(slice).to_hex()[..16].to_owned();
        if want.contains(h.as_str()) {
            map.insert(h, slice.to_vec());
        }
    }

    let configs: &[(&str, u32)] = &[
        ("0x00 BASELINE", 0x00),
        ("0x01 T252_BOUNDS", super::P24_T252_BOUNDS),
        ("0x02 RAW_COALESCE", super::P24_RAW_COALESCE),
        (
            "0x03 T252+COALESCE",
            super::P24_T252_BOUNDS | super::P24_RAW_COALESCE,
        ),
        ("0x04 BOOL_SELECT", super::P24_BOOL_SELECT),
        ("0x08 BITCAST_DIET", super::P24_BITCAST_DIET),
        ("0x10 CBUF_HOIST", super::P24_CBUF_HOIST),
        ("0x20 VGPR_DIET_V2", super::P24_VGPR_DIET_V2),
        ("0x40 CS_CBVS_8", super::P24_CS_CBVS_8),
        ("0x6F ALL-NO-CBUF", super::P24_ALL & !super::P24_CBUF_HOIST),
        ("0x7F ALL", super::P24_ALL),
    ];

    println!(
        "{:<18} {:>7} {:>5} {:>5} {:>5} {:>6} {:>6} {:>5} {:>5} {:>6} {:>6} | #1pk #2pk #3pk #5pk #8pk #9pk #12p #19p",
        "config", "insts", "raw", "cbuf", "hnd", "sel", "bc", "umin", "wave", "pkLv", "pkLp"
    );
    for &(label, mask) in configs {
        let (
            mut insts,
            mut raw,
            mut cbuf,
            mut hnd,
            mut sel,
            mut bc,
            mut umin,
            mut wave,
            mut pk_all,
            mut pk_lp,
        ) = (0usize, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        let mut pks = [0usize; 13];
        super::with_p24_opt(mask, || {
            for (idx, &(hash, _, _)) in P24B_TOP13.iter().enumerate() {
                let slice = &map[hash];
                let (_, d) = shader::capturing_p24_diag(|| translate(slice));
                insts += d.total_insts;
                raw += d.raw_total;
                cbuf += d.cbuf_total;
                hnd += d.heap_handles;
                sel += d.selects_total;
                bc += d.bitcasts_total;
                umin += d.umin_total;
                wave += d.wave_ops;
                pk_all += d.peak_live_all;
                pk_lp += d.peak_live_loop;
                pks[idx] = d.peak_live_all;
            }
        });
        println!(
            "{label:<18} {insts:>7} {raw:>5} {cbuf:>5} {hnd:>5} {sel:>6} {bc:>6} {umin:>5} {wave:>5} {pk_all:>6} {pk_lp:>6} | {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4}",
            pks[0], pks[1], pks[3], pks[4], pks[8], pks[9], pks[11], pks[12]
        );
    }
}
